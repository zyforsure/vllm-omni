#!/usr/bin/env python3
"""Time every INT8 tile candidate on the four Vidu S3 Mini production shapes.

The shapes come from the avatar-mini/editing-mini quantized checkpoints:
    N=12288 K=4096  G=64   backbone qkv        (48 layers)
    N= 4096 K=4096  G=64   backbone out proj   (48 layers)
    N=21760 K=4096  G=128  backbone mlp fc1    (71 layers)
    N= 4096 K=10880 G=64   backbone mlp fc2, reached through swiglu_int8_linear

Mini never sets autotune_int8 (dense_refiner.enable_int8_autotune is Pro-only),
so every one of those calls lands on the static _int8_tile() branch, which has no
(8, 0) case and therefore falls through to the two-stage generic tail.
"""

import argparse
import hashlib
import json
import subprocess
import sys

import torch
import triton

from vllm_omni.diffusion.models.vidu_s3.kernels import gemm

SHAPES = [
    ("BB_QKV", "int8_linear", 12288, 4096, 64),
    ("BB_PROJ", "int8_linear", 4096, 4096, 64),
    ("BB_FC1", "int8_linear", 21760, 4096, 128),
    ("BB_FC2_SWIGLU", "swiglu_int8_linear", 4096, 10880, 64),
]

# (BLOCK_M, BLOCK_N, warps, stages). The first three are what SM80 selects today;
# the next three are _INT8_TILES_BY_CAPABILITY[(8, 0)], which only the Pro
# autotune path can reach; the rest probe the stage count on its own.
CANDIDATES = [
    (16, 64, 4, 2),
    (64, 128, 4, 2),
    (128, 128, 8, 2),
    (128, 64, 4, 3),
    (64, 128, 4, 3),
    (64, 64, 4, 4),
    (16, 64, 4, 3),
    (64, 64, 4, 3),
    (128, 64, 4, 4),
]


def sha(tensor):
    return hashlib.sha256(tensor.detach().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def git_sha(path):
    try:
        return subprocess.run(
            ["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return "unknown"


def gpu_util(index):
    try:
        out = subprocess.run(
            [
                "nvidia-smi", "-i", str(index),
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        util, used = (int(v) for v in out.split(", "))
        return util, used
    except Exception:
        return None, None


def eager_reference(flat, weight, weight_scale, group_size, swiglu):
    """Dequantize what the kernel's own quantizer produced, then use a torch matmul."""
    m, width = flat.shape
    n, k = weight.shape
    groups = k // group_size
    # int8_linear restores the ambient device on exit, so the quantizer launch below
    # needs the tensor's device to be current or Triton picks the wrong stream.
    with torch.cuda.device(flat.device):
        if swiglu:
            q, s = gemm._swiglu_quantize_rows(flat, group_size, cast_intermediate=True)
        else:
            q, s = gemm._quantize_rows(flat, group_size)
    act = (q.float().view(m, groups, group_size) * s.float().unsqueeze(-1)).view(m, k)
    w = (weight.float().view(n, groups, group_size) * weight_scale.float().unsqueeze(-1)).view(n, k)
    return (act @ w.t()).to(flat.dtype)


def run_one(kind, m, n, k, group_size, device, tile, rounds, quantiles):
    torch.manual_seed(42)
    weight = torch.randint(-127, 128, (n, k), device=device, dtype=torch.int8)
    weight_scale = (torch.rand((n, k // group_size), device=device) * 0.02 + 0.001).float()
    width = 2 * k if kind == "swiglu_int8_linear" else k
    x = torch.randn((m, width), device=device, dtype=torch.bfloat16)
    call = gemm.swiglu_int8_linear if kind == "swiglu_int8_linear" else gemm.int8_linear

    block_k = max(32, triton.next_power_of_2(group_size))
    bm, bn, warps, stages = tile
    original = gemm._int8_tile
    gemm._int8_tile = lambda *_a, **_kw: (bm, bn, block_k, warps, stages)
    try:
        out = call(x, weight, weight_scale)
        digest = sha(out)
        times = []
        for _ in range(rounds):
            times.append(
                triton.testing.do_bench(
                    lambda: call(x, weight, weight_scale),
                    warmup=25,
                    rep=100,
                    quantiles=quantiles,
                )[0]
            )
        times.sort()
        p50 = times[len(times) // 2]
    finally:
        gemm._int8_tile = original

    ref = eager_reference(x, weight, weight_scale, group_size, kind == "swiglu_int8_linear")
    diff = (out.float() - ref.float()).pow(2).mean().sqrt()
    denom = ref.float().pow(2).mean().sqrt().clamp_min(1e-12)
    return {
        "tile": list(tile),
        # do_bench already returns milliseconds; multiplying again would inflate every
        # figure by 1000x (131 us reads as 131 ms, and 98 TOPS reads as 0.1 TOPS).
        "p50_ms": round(p50, 5),
        "rounds_ms": [round(t, 5) for t in times],
        "sha256": digest,
        "rel_l2": round(float(diff / denom), 8),
        "tops": round(2 * m * n * k / (p50 * 1e-3) / 1e12, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--m-values", default="128,256,512,768,1024,1152,1536,2048,4096")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--json", default="/work/logs/int8_sm80_tiles.json")
    ap.add_argument("--repo", default="/work/repo/vllm-omni")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    m_values = [int(v) for v in args.m_values.split(",") if v.strip()]
    quantiles = [0.5, 0.2, 0.8]

    util0, used0 = gpu_util(args.gpu)
    props = torch.cuda.get_device_properties(device)
    print(f"# SM80 INT8 tile microbench")
    print(f"gpu={props.name} capability={props.major}.{props.minor} sm_count={props.multi_processor_count}")
    print(f"torch={torch.__version__} triton={triton.__version__} vllm_omni_commit={git_sha(args.repo)}")
    print(f"contention_at_start util={util0}% used={used0}MiB")
    if util0 is not None and util0 > 5:
        print(f"WARNING: card is {util0}% busy; timings below are NOT clean-window evidence")

    results = []
    for name, kind, n, k, g in SHAPES:
        for m in m_values:
            static = gemm._int8_tile(m, n, g, device)
            row = {
                "shape": name, "kernel": kind, "m": m, "n": n, "k": k, "group_size": g,
                "static_tile_today": list(static),
                "candidates": [],
            }
            digests = set()
            for tile in CANDIDATES:
                try:
                    r = run_one(kind, m, n, k, g, device, tile, args.rounds, quantiles)
                except torch.cuda.OutOfMemoryError:
                    r = {"tile": list(tile), "error": "oom"}
                    torch.cuda.empty_cache()
                except Exception as exc:  # a tile that cannot compile is a result, not a crash
                    import traceback

                    r = {
                        "tile": list(tile),
                        "error": f"{type(exc).__name__}: {exc}"[:200],
                        "traceback": traceback.format_exc()[-1200:],
                    }
                row["candidates"].append(r)
                if "sha256" in r:
                    digests.add(r["sha256"])
            row["bit_exact_across_tiles"] = len(digests) == 1
            row["worst_rel_l2"] = max(
                (c.get("rel_l2", 0.0) for c in row["candidates"] if "rel_l2" in c), default=None
            )
            ok = [c for c in row["candidates"] if "p50_ms" in c]
            if ok:
                best = min(ok, key=lambda c: c["p50_ms"])
                row["best_tile"] = best["tile"]
                row["best_p50_ms"] = best["p50_ms"]
                row["speedup_vs_static"] = round(
                    next(c["p50_ms"] for c in ok
                         if c["tile"] == [static[0], static[1], static[3], static[4]]) / best["p50_ms"], 4
                ) if [static[0], static[1], static[3], static[4]] in [c["tile"] for c in ok] else None
            results.append(row)
            print(
                f"{name:14s} M={m:5d} static={static[0]}x{static[1]}w{static[3]}s{static[4]} "
                f"best={row.get('best_tile')} {row.get('best_p50_ms')}ms "
                f"speedup={row.get('speedup_vs_static')} bit_exact={row['bit_exact_across_tiles']} "
                f"rel_l2={row['worst_rel_l2']}",
                flush=True,
            )

    util1, used1 = gpu_util(args.gpu)
    print(f"contention_at_end util={util1}% used={used1}MiB")

    payload = {
        "gpu": props.name,
        "capability": [props.major, props.minor],
        "torch": torch.__version__,
        "triton": triton.__version__,
        "vllm_omni_commit": git_sha(args.repo),
        "contention": {"start": [util0, used0], "end": [util1, used1]},
        "rounds": args.rounds,
        "rows": results,
    }
    with open(args.json, "w") as fh:
        json.dump(payload, fh, indent=1)
    print(f"wrote {args.json}")

    print("\n## markdown")
    print("| shape | M | static tile | static ms | best tile | best ms | speedup | bit-exact | rel_l2 |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in results:
        s = row["static_tile_today"]
        static_ms = next(
            (c["p50_ms"] for c in row["candidates"]
             if c.get("tile") == [s[0], s[1], s[3], s[4]] and "p50_ms" in c),
            None,
        )
        print(
            f"| {row['shape']} | {row['m']} | {s[0]}x{s[1]} w{s[3]} s{s[4]} | {static_ms} "
            f"| {'x'.join(str(v) for v in row.get('best_tile', []))} | {row.get('best_p50_ms')} "
            f"| {row.get('speedup_vs_static')} | {row['bit_exact_across_tiles']} | {row['worst_rel_l2']} |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Build the recipe's Results section from the bench.sh logs.

Parses every `=== arm=` block, keeps the LAST block per (arm, variant) so the
1-repeat smoke run is superseded by the 3-repeat measurement, and emits markdown.
Nothing here estimates a number: anything not present in the logs is left out.
"""

import json
import re
import statistics
import sys

ARM_RE = re.compile(r"^=== arm=(\S+) variant=(\S+) gpu=(\d+) frames=(\d+) repeats=(\d+)")
RUN_RE = re.compile(r"^run (\d+) rc=(\d+) wall=([\d.]+)s")
SUM_RE = re.compile(
    r"^=== SUMMARY arm=(\S+) variant=(\S+) gpu=(\d+) frames=(\d+) idle_mib=(\d+) peak_mib=(\d+)"
)
PSNR_RE = re.compile(r"average:([\d.]+|inf)")
FRAMES_RE = re.compile(r'"nb_read_frames":\s*"(\d+)"')
WIDTH_RE = re.compile(r'"width":\s*(\d+)')
HEIGHT_RE = re.compile(r'"height":\s*(\d+)')
RATE_RE = re.compile(r'"sample_rate":\s*"(\d+)"')

ORDER = [
    ("base", "avatar-mini"),
    ("base", "editing-mini"),
    ("no-cond-cache", "avatar-mini"),
    ("no-cond-cache", "editing-mini"),
    ("no-resident", "avatar-mini"),
    ("no-resident", "editing-mini"),
    ("refiner-graph", "avatar-mini"),
    ("refiner-graph", "editing-mini"),
    ("avatar-graph", "avatar-mini"),
    ("sm80-tile", "avatar-mini"),
    ("no-stream-mp4", "avatar-mini"),
    ("pre-int8-kernels", "avatar-mini"),
]

LABEL = {
    "base": "base (recipe defaults)",
    "no-cond-cache": "`conditioning_cache_size: 0`",
    "no-resident": "`keep_models_resident: false`",
    "refiner-graph": "`refiner_cuda_graph: true`",
    "avatar-graph": "`avatar_cuda_graph: true`",
    "sm80-tile": "SM80 INT8 tile branch",
    "no-stream-mp4": "`BufferedMP4Encoder` instead of `ChunkedMP4Encoder`",
    "pre-int8-kernels": "checkout before #11949",
}


def psnr_cell(v):
    if v is None:
        return '—'
    return 'inf (bit-identical)' if v == float('inf') else f'{v:.2f} dB'


def parse(paths):
    blocks = {}
    for path in paths:
        try:
            lines = open(path, errors="replace").read().splitlines()
        except OSError:
            continue
        cur = None
        for line in lines:
            m = ARM_RE.match(line)
            if m:
                cur = {"arm": m.group(1), "variant": m.group(2), "gpu": int(m.group(3)),
                       "frames": int(m.group(4)), "repeats": int(m.group(5)),
                       "walls": [], "rcs": [], "psnr": None, "nb_frames": set(),
                       "width": set(), "height": set(), "sample_rate": set()}
                blocks[(cur["arm"], cur["variant"])] = cur
                continue
            if cur is None:
                continue
            m = RUN_RE.match(line)
            if m:
                cur["rcs"].append(int(m.group(2)))
                cur["walls"].append(float(m.group(3)))
                continue
            m = SUM_RE.match(line)
            if m and m.group(1) == cur["arm"] and m.group(2) == cur["variant"]:
                cur["idle_mib"] = int(m.group(5))
                cur["peak_mib"] = int(m.group(6))
                continue
            m = PSNR_RE.search(line)
            if m and "psnr" in line.lower():
                cur["psnr"] = float(m.group(1))
                continue
            for key, rx in (("nb_frames", FRAMES_RE), ("width", WIDTH_RE),
                            ("height", HEIGHT_RE), ("sample_rate", RATE_RE)):
                m = rx.search(line)
                if m:
                    cur[key].add(m.group(1))
    return blocks


def main():
    blocks = parse(sys.argv[1:])
    missing = [k for k in ORDER if k not in blocks]
    rows = []
    for arm, variant in ORDER:
        b = blocks.get((arm, variant))
        if not b or not b.get("walls") or "peak_mib" not in b:
            continue
        walls = sorted(b["walls"])
        ok = all(rc == 0 for rc in b["rcs"])
        peak_gib = round((b["peak_mib"] - b.get("idle_mib", 0)) / 1024, 2)
        rows.append(
            f"| {LABEL[arm]} | `{variant}` | {b['frames']} | {len(walls)} "
            f"| {statistics.median(walls):.2f} | {walls[0]:.2f}–{walls[-1]:.2f} "
            f"| {peak_gib:.2f} | {'ok' if ok else 'FAILED'} "
            f"| {psnr_cell(b['psnr'])} |"
        )

    print("| Arm | Variant | Frames | Timed runs | Median wall (s) | Spread (s) "
          "| Peak over idle (GiB) | Exit | PSNR vs base |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    print("\n".join(rows))
    print()
    print("<!-- missing arms:", ", ".join(f"{a}/{v}" for a, v in missing), "-->")
    print("<!-- probe:", sorted({(x, tuple(sorted(b['width'])), tuple(sorted(b['height'])),
                                  tuple(sorted(b['nb_frames'])), tuple(sorted(b['sample_rate'])))
                                 for b in blocks.values()
                                 for x in [b['variant']] if b.get('nb_frames')}), "-->")
    raw = {f"{a}/{v}": {k: (sorted(x) if isinstance(x, set) else x)
                        for k, x in b.items()} for (a, v), b in blocks.items()}
    json.dump(raw, open("arms_results.json", "w"), indent=1, sort_keys=True)
    print("<!-- wrote arms_results.json -->", file=sys.stderr)


if __name__ == "__main__":
    main()

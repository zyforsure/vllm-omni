# Evidence for PR #12566 (Vidu S3 SM80 INT8 tile branch)

Raw artifacts behind the tables in
https://github.com/vllm-project/vllm-omni/pull/12566. Nothing here is part of
that PR's diff; this branch exists so a reviewer can check the numbers rather
than take the body's word for them.

| File | What it is |
| --- | --- |
| `int8_sm80_prod.json` | The 44-row production sweep at vLLM-Omni `81a9097`. Each row carries `shape, kernel, m, n, k, group_size, static_tile_today` and a `candidates[]` list with `tile, p50_ms, rounds_ms, sha256, rel_l2, tops`. |
| `int8_sm80_clean.json` | The earlier 36-row clean-card sweep at `6d88ba7`. |
| `bench_int8_sm80.py` | The sweep harness. `:166` records the unpatched selection as `static_tile_today`; `:106` monkeypatches `_int8_tile` to force each candidate, so the sweep does not depend on the patch text. |
| `sm80-int8-tile.patch` | What the end-to-end `sm80-tile` arms actually applied. It appends a second `if capability == (8, 0) and group_size in (64, 128)` block rather than widening the SM89 guard; the two forms select the same tile for every input. |
| `bench.sh`, `bench_v2.sh` | The ablation runners. `bench_v2.sh:21` is `OUT=/work/out/$ARM-$VARIANT`, which is why `run_final`'s closing leg overwrote its opening leg. Git work is gated behind `if [ -n "$CODE_AB" ]` (`:97-113`) and the post-arm restore (`:201-214`); `restored <sha>` names the restore target, not the revision the arm ran at. |
| `arms_results.json` | Per-arm walls and peak memory for the ablation window. |
| `run_all_gpu4.log`, `run_arms_gpu4.log`, `run_final.log` | The three non-overlapping harness windows the body cites by line. |
| `logs-server/env-and-digests.txt` | Environment capture, the cuDNN preload trap, the per-arm revision map, and SHA-256 of all 54 rendered MP4s. |

## Rendered MP4s

The playable rendered MP4s of the arms this PR compares are published here.
They are AI-generated Vidu S3 renders (not recordings of a real person), 37
frames, 24 fps. Digests match the recorded originals in
`logs-server/env-and-digests.txt` byte for byte — nothing was re-encoded.

| Path | Arm | SHA-256 |
| --- | --- | --- |
| `base-avatar-mini/run1.mp4` | avatar-mini base (768x1376, 1.58 s) | `8435be…79cefb` |
| `sm80-tile-avatar-mini/run1.mp4` | avatar-mini sm80-tile (768x1376, 1.58 s) | `8435be…79cefb` |
| `pre-int8-kernels-avatar-mini/run1.mp4` | avatar-mini pre-#11949 checkout (768x1376, 1.58 s) | `20b3f4…188eb` |
| `no-stream-mp4-avatar-mini/run1.mp4` | avatar-mini no-stream leg | `8435be…79cefb` |
| `refiner-graph-avatar-mini/run1.mp4` | avatar-mini refiner-graph leg | `8435be…79cefb` |
| `base-editing-mini/run1.mp4` | editing-mini base (832x1248, 1.54 s) | `a44ff5…931271` |

The two remaining arms in the digest list (`no-cond-cache`, `no-resident`) are
configuration legs of the companion `[Hardware]` PR's ablation, not of this
PR's tile comparison; their server logs are in `logs-server/` and their
renders stay on the benchmark machine.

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

## Not included

The rendered MP4s are deliberately absent. They are model output showing a
human face, and they are not being published to a public repository without
that being asked for explicitly. Their SHA-256 digests are in
`logs-server/env-and-digests.txt`. Ask and they will be supplied.

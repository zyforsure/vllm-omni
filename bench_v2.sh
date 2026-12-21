#!/usr/bin/env bash
# Run one Vidu-S3 Mini ablation arm and emit a summary line.
# Outputs are per arm AND per variant: a shared /work/out/$ARM directory lets the
# editing-mini leg overwrite the avatar-mini MP4s, which silently breaks the PSNR
# comparison (mismatched dimensions) and loses the playable artifacts.
#
#   bench.sh <arm> [variant] [gpu] [frames] [repeats]
#   DRYRUN=1 bench.sh <arm> ...   # config generation and path checks only
#
# One arm = one change against `base`. Nothing else moves between arms.
set -uo pipefail

ARM=${1:?usage: bench.sh <arm> [variant] [gpu] [frames] [repeats]}
VARIANT=${2:-avatar-mini}
GPU=${3:-0}
FRAMES=${4:-37}
REPEATS=${5:-3}
PORT=${PORT:-8091}

BASE_CFG=/work/repo/vllm-omni/vllm_omni/deploy/vidu_s3_mini_realtime.yaml
OUT=/work/out/$ARM-$VARIANT
LOGS=/work/logs
mkdir -p /work/cfg "$OUT" "$LOGS" /work/media
[ -f /work/scripts/env.sh ] && source /work/scripts/env.sh
# env.sh exports an LD_PRELOAD for the pinned cuDNN runtime; if that install did
# not land, every python call would die on a missing .so.
if [ -n "${LD_PRELOAD:-}" ] && [ ! -e "${LD_PRELOAD%%:*}" ]; then
  echo "warn: LD_PRELOAD target ${LD_PRELOAD%%:*} missing; unsetting"
  unset LD_PRELOAD
fi

# ------------------------------------------------------- per-arm overrides ---
# Dotted paths are applied to stages[0]. A leading "!" prefix means "also run
# against a second checkout" (code A/B for the arms that have no config flag).
# Indexed, not associative: `declare -A` parses each "path=value" element as a
# subscript assignment, so "${OVERRIDES[@]}" expands to the value alone and the
# config generator dies with "not enough values to unpack".
declare -a OVERRIDES
CODE_AB=""
case "$ARM" in
  base)            OVERRIDES=() ;;
  no-resident)     OVERRIDES=("model_config.keep_models_resident=false") ;;
  no-cond-cache)   OVERRIDES=("model_config.conditioning_cache_size=0") ;;
  refiner-graph)   OVERRIDES=("model_config.refiner_cuda_graph=true") ;;
  avatar-graph)    OVERRIDES=("model_config.avatar_cuda_graph=true") ;;
  ulysses8)        OVERRIDES=("devices=0,1,2,3,4,5,6,7"
                             "parallel_config.ulysses_degree=8"
                             "parallel_config.vae_patch_parallel_size=8") ;;
  no-stream-mp4)   CODE_AB="buffered_mp4" ;;   # ChunkedMP4Encoder -> BufferedMP4Encoder
  pre-int8-kernels) CODE_AB="d1386b2338^" ;;   # checkout before #11949
  sm80-tile)       CODE_AB="sm80_tile_patch" ;;  # three-stage SM80 branch in _int8_tile
  *) echo "unknown arm: $ARM" >&2; exit 2 ;;
esac

CFG=/work/cfg/$ARM-$VARIANT.yaml
python3 - "$BASE_CFG" "$CFG" "$VARIANT" "$GPU" "${OVERRIDES[@]}" <<'PY'
import sys, yaml
src, dst, variant, gpu = sys.argv[1:5]
cfg = yaml.safe_load(open(src))
stage = cfg["stages"][0]
stage["model_config"]["model_variant"] = variant
for item in sys.argv[5:]:
    path, value = item.split("=", 1)
    node = stage
    keys = path.split(".")
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    leaf = keys[-1]
    node[leaf] = yaml.safe_load(value)
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False)
print("wrote", dst)
PY
# the helper above cannot see $ARM; fix the device pinning in one explicit step
if [ "$ARM" != "ulysses8" ]; then
  python3 - "$CFG" "$GPU" <<'PY'
import sys, yaml
p, gpu = sys.argv[1], sys.argv[2]
cfg = yaml.safe_load(open(p)); cfg["stages"][0]["devices"] = str(gpu)
yaml.safe_dump(cfg, open(p, "w"), sort_keys=False)
PY
fi
echo "=== arm=$ARM variant=$VARIANT gpu=$GPU frames=$FRAMES repeats=$REPEATS"
cat "$CFG"

if [ "${DRYRUN:-0}" = "1" ]; then
  echo "=== DRYRUN: checks"
  echo "weights: ${VIDU_S3_ROOT:-unset} -> $(ls -d "${VIDU_S3_ROOT:-/nonexistent}" 2>/dev/null || echo MISSING)"
  echo "assets:  ${VIDU_S3_ASSETS:-unset} -> $(ls "${VIDU_S3_ASSETS:-/nonexistent}" 2>/dev/null | head -5 | tr '\n' ' ')"
  command -v ffmpeg ffprobe vllm python >/dev/null && echo "binaries: ok" || echo "binaries: MISSING"
  python -c 'import torch,yaml;print("torch",torch.__version__)' 2>&1 | tail -1
  [ -n "$CODE_AB" ] && echo "code A/B requested: $CODE_AB"
  exit 0
fi

# -------------------------------------------------------------- code A/B ----
REPO=/work/repo/vllm-omni
if [ -n "$CODE_AB" ]; then
  case "$CODE_AB" in
    buffered_mp4)
      F=vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py
      cp "$REPO/$F" "$REPO/$F.orig"
      sed -i 's/encoder = ChunkedMP4Encoder(/encoder = BufferedMP4Encoder(/' "$REPO/$F"
      grep -n "encoder = .*MP4Encoder(" "$REPO/$F"
      ;;
    sm80_tile_patch)
      git -C "$REPO" apply /work/patches/sm80-int8-tile.patch
      grep -n "capability == (8, 0)" "$REPO/vllm_omni/diffusion/models/vidu_s3/kernels/gemm.py"
      ;;
    *)
      git -C "$REPO" fetch --depth 2 origin "$CODE_AB" 2>/dev/null || \
        git -C "$REPO" fetch --unshallow origin
      git -C "$REPO" checkout -q "$(git -C "$REPO" rev-parse "$CODE_AB")"
      echo "checked out $(git -C "$REPO" rev-parse --short HEAD)"
      ;;
  esac
fi

# ----------------------------------------------------------------- assets ---
# The server resolves symlinks before the --allowed-local-media-path containment
# check, so serving a directory of symlinks makes every session.start fail with
# "Local media path is outside --allowed-local-media-path". Point the flag at the
# asset checkout itself.
MEDIA="${VIDU_S3_ASSETS:-/work/repo/vidu-assets/assets}"
ls "$MEDIA" | head

# ----------------------------------------------------------------- server ---
SERVER_LOG=$LOGS/$ARM-server.log
MEM_CSV=$LOGS/$ARM-mem.csv
IDLE=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
echo "idle MiB on GPU $GPU: $IDLE"

CUDA_VISIBLE_DEVICES=$GPU vllm serve "$VIDU_S3_ROOT" --omni \
  --served-model-name vidu-s3-mini --host 127.0.0.1 --port "$PORT" \
  --deploy-config "$CFG" --allowed-local-media-path "$MEDIA" \
  --stage-init-timeout 900 --init-timeout 1200 > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID $SAMPLER_PID 2>/dev/null; wait 2>/dev/null' EXIT

nvidia-smi -i "$GPU" --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 200 > "$MEM_CSV" 2>&1 &
SAMPLER_PID=$!

echo "waiting for server (pid $SERVER_PID)..."
for i in $(seq 1 600); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then echo "ready after ${i}s"; break; fi
  kill -0 $SERVER_PID 2>/dev/null || { echo "server died; tail:"; tail -30 "$SERVER_LOG"; exit 1; }
  sleep 1
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "server never became ready"; tail -40 "$SERVER_LOG"; exit 1; }

# ------------------------------------------------------------------ runs ----
CLIENT=examples/online_serving/streaming_video_generation/streaming_video_client.py
if [ "$VARIANT" = "avatar-mini" ]; then
  W=768; H=1376
  PROMPT='The person looks toward the camera and speaks naturally with small head movements.'
  EXTRA="{\"image_path\":\"$MEDIA/avatar_example_image.png\",\"audio_path\":\"$MEDIA/avatar_example_audio.wav\",\"backbone_resolution\":\"512\"}"
else
  W=832; H=1248
  PROMPT="$(cat "$MEDIA/editing_example_prompt.txt")"
  EXTRA="{\"video_path\":\"$MEDIA/editing_example_source.mp4\",\"reference_image_paths\":[\"$MEDIA/editing_example_subject.webp\",\"$MEDIA/editing_example_background.png\"],\"backbone_resolution\":\"512\"}"
fi

cd "$REPO"
for i in $(seq 1 "$REPEATS"); do
  START=$(date +%s.%N)
  python "$CLIENT" --host 127.0.0.1 --port "$PORT" \
    --model vidu-s3-mini --no-helios-distilled-preset \
    --fps 24 --num-frames "$FRAMES" --width "$W" --height "$H" --seed 42 \
    --prompt "$PROMPT" \
    --extra-params "$EXTRA" --output "$OUT/run$i.mp4" > "$LOGS/$ARM-client-$i.log" 2>&1
  RC=$?
  END=$(date +%s.%N)
  printf 'run %d rc=%d wall=%.2fs\n' "$i" "$RC" "$(python3 -c "print($END - $START)")"
  [ $RC -ne 0 ] && tail -20 "$LOGS/$ARM-client-$i.log"
done

# ------------------------------------------------------------- verification --
for v in "$OUT"/*.mp4; do
  echo "--- $(basename "$v")"
  ffprobe -v error -count_frames \
    -show_entries stream=codec_type,width,height,avg_frame_rate,nb_read_frames,sample_rate \
    -of json "$v"
done

if [ "$ARM" != base ] && ls /work/out/base-$VARIANT/run1.mp4 >/dev/null 2>&1; then
  echo "--- PSNR vs base"
  ffmpeg -hide_banner -i "$OUT/run1.mp4" -i /work/out/base-$VARIANT/run1.mp4 \
    -lavfi psnr -f null - 2>&1 | grep -i "psnr" | tail -2
fi

PEAK=$(cut -d, -f2 "$MEM_CSV" | tr -dc '0-9\n' | sort -n | tail -1)
echo "=== SUMMARY arm=$ARM variant=$VARIANT gpu=$GPU frames=$FRAMES idle_mib=$IDLE peak_mib=$PEAK"
python3 - "$ARM" "$VARIANT" "$GPU" "$FRAMES" "$IDLE" "$PEAK" <<'PY'
import json, sys
arm, variant, gpu, frames, idle, peak = sys.argv[1:7]
print(json.dumps({"arm": arm, "variant": variant, "gpu": int(gpu), "frames": int(frames),
                  "idle_mib": int(idle), "peak_mib": int(peak),
                  "peak_over_idle_gib": round((int(peak) - int(idle)) / 1024, 2)}))
PY

# restore any code A/B before the next arm
if [ -n "$CODE_AB" ]; then
  case "$CODE_AB" in
    sm80_tile_patch)
      # Reverse-apply instead of checking out main: the tree is otherwise clean and
      # a checkout would also discard the .orig restore the other arms rely on.
      git -C "$REPO" apply -R /work/patches/sm80-int8-tile.patch && echo "patch reverted"
      git -C "$REPO" status --porcelain
      ;;
    *)
      [ -f "$REPO/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py.orig" ] && \
        mv "$REPO/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py.orig" \
           "$REPO/vllm_omni/diffusion/models/vidu_s3/pipeline_vidu_s3.py"
      git -C "$REPO" checkout -q main 2>/dev/null; git -C "$REPO" fetch --depth 1 origin main -q
      git -C "$REPO" checkout -q FETCH_HEAD; echo "restored $(git -C "$REPO" rev-parse --short HEAD)"
      ;;
  esac
fi

# bench.sh must not inherit the exit status of the trailing code-A/B test.
exit 0

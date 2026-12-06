#!/usr/bin/env bash
# Evaluate one .ninfer DSpine draft on :5802 with the production serve config.
# Usage: run_r3_eval.sh <draft-file> <label> [MODE]
#   MODE=FULL   probes + speedbench + bench_sweep (default)
#   MODE=SWE    bench_sweep only
#   MODE=QUICK  probes + bench_sweep
set -uo pipefail

MODEL_FILE="${1:?usage: run_r3_eval.sh <model-file> <label> [MODE]}"
LABEL="${2:?usage: run_r3_eval.sh <model-file> <label> [MODE]}"
MODE="${3:-FULL}"
PORT=5802
NAME="bonsai-eval"
BASE="http://127.0.0.1:${PORT}"
IMG="ghcr.1ms.run/iamwavecut/ninfer-all:cuda13.4"
OUTROOT="${HOME}/eval/r3_eval_2026-11-29"
PY="${HOME}/eval/venv312/bin/python"

mkdir -p "$OUTROOT"
LOG="$OUTROOT/${LABEL}.container.log"

echo "=== [1/5] freeing GPU (stop production container) ==="
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker rm -f bonsai-27b >/dev/null 2>&1 || true
sleep 2
nvidia-smi --query-gpu=memory.used --format=csv,noheader

echo "=== [2/5] starting $MODEL_FILE on :$PORT ==="
docker run -d --name "$NAME" --init --rm \
  --device=/dev/nvidia0 --device=/dev/nvidiactl \
  --device=/dev/nvidia-uvm --device=/dev/nvidia-uvm-tools \
  -v /usr/lib/x86_64-linux-gnu/libcuda.so.1:/usr/lib/x86_64-linux-gnu/libcuda.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1:/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.1:/usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.1:ro \
  -v /usr/bin/nvidia-smi:/usr/bin/nvidia-smi:ro \
  -v ${HOME}/ninfer25:/models/v25:ro \
  -v ${HOME}/ninfer-dspine:/models/dspine:ro \
  -v ${HOME}/ninfer/host.ini:/etc/ninfer-host.ini:ro \
  -v ${HOME}/ninfer25/ninfer-25.ini:/etc/ninfer-25.ini:ro \
  -p "${PORT}:8080" \
  -e NINFER_IMAGE_ARCH=multi \
  "$IMG" \
  serve \
    --config /opt/ninfer/configs/bonsai2-27b-12gb.ini \
    --config /etc/ninfer-host.ini \
    --config /etc/ninfer-25.ini \
    --model-id bonsai-27b \
    --kv-dtype rk4v4-e8 \
    --spec dspine --draft-model "/models/dspine/${MODEL_FILE}" --draft-tokens 7 --adaptive-mtp \
    --max-context 116000 --kv-capacity 116000 \
    --host-kv-mib 2048 --host-state-slots 2 --device-state-slots 0 \
    --default-thinking-budget 8192 \
    --temperature 1.0 --top-p 0.95 --top-k 20 \
    --min-p 0.0 --presence-penalty 0.0 \
    --reasoning-loop conclude > /dev/null

for i in $(seq 1 90); do
  if docker logs "$NAME" 2>&1 | grep -q "engine ready"; then echo "engine ready after $((i*10))s"; break; fi
  if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then echo "CONTAINER DIED"; docker logs "$NAME" 2>&1 | tail -20; exit 1; fi
  sleep 10
done
docker logs "$NAME" > "$LOG" 2>&1
grep -E "engine ready|capacity" "$LOG" | tail -3

if [ "$MODE" != "SWE" ]; then
  echo "=== [3/5] unseen SWE tool probes ==="
  "$PY" ${HOME}/eval/swe-traces/probe_unseen.py \
    "${LABEL}_unseen" "$BASE" \
    --probes ${HOME}/eval/swe-traces/eval_tool_probes_unseen.json \
    --out-dir ${HOME}/eval/swe-traces/out_tool_probes \
    --model bonsai-27b 2>&1 | tee "$OUTROOT/${LABEL}_probes.log" | tail -12
else
  echo "=== [3/5] probes skipped (MODE=SWE) ==="
fi

if [ "$MODE" = "FULL" ]; then
  echo "=== [4/5] SPEED-Bench qualitative_s60_c1 ==="
  BASE_URL="$BASE" MODEL=bonsai-27b OUT_DIR="$OUTROOT/${LABEL}_speedbench" \
    bash ${HOME}/eval/run_speedbench_aiperf.sh qualitative_s60 1 2>&1 | tail -12
else
  echo "=== [4/5] speedbench skipped (MODE=$MODE) ==="
fi

echo "=== [5/5] bench_sweep 5 prompts (draft=7) ==="
rm -rf "$OUTROOT/${LABEL}_bench_sweep"
"$PY" ${HOME}/eval/swe-traces/bench_sweep.py \
  --base-url "$BASE" --model bonsai-27b --draft 7 \
  --out "$OUTROOT/${LABEL}_bench_sweep" 2>&1 | tail -8

echo "=== done $LABEL; stopping container ==="
docker stop -t 15 "$NAME" >/dev/null 2>&1 || true

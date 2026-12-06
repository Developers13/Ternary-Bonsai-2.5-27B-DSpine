#!/usr/bin/env bash
# SPEED-Bench qualitative_s60 + bench_sweep for one DSpine draft; restores prod.
set -uo pipefail
MODEL_FILE="${1:?usage: run_5l_eval.sh <draft> <label>}"
LABEL="${2:?usage: run_5l_eval.sh <draft> <label>}"
PORT=5802
NAME="bonsai-eval"
BASE="http://127.0.0.1:${PORT}"
IMG="ghcr.1ms.run/iamwavecut/ninfer-all:cuda13.4"
OUTROOT="${HOME}/eval/5l_lsq_2026-12-04"
PY="${HOME}/eval/venv312/bin/python"
mkdir -p "$OUTROOT"

echo "=== [1/4] stop containers ==="
docker rm -f "$NAME" bonsai-27b >/dev/null 2>&1 || true
sleep 2

echo "=== [2/4] start $MODEL_FILE on :$PORT ==="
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
  "$IMG" serve \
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
docker logs "$NAME" > "$OUTROOT/${LABEL}.container.log" 2>&1
grep -E "engine ready|capacity" "$OUTROOT/${LABEL}.container.log" | tail -3

echo "=== [3/4] SPEED-Bench qualitative_s60 ==="
BASE_URL="$BASE" MODEL=bonsai-27b OUT_DIR="$OUTROOT/${LABEL}_speedbench" \
  bash ${HOME}/eval/run_speedbench_aiperf.sh qualitative_s60 1 2>&1 | tail -10

echo "=== [4/4] bench_sweep (draft=7) ==="
rm -rf "$OUTROOT/${LABEL}_bench_sweep"
"$PY" ${HOME}/eval/swe-traces/bench_sweep.py \
  --base-url "$BASE" --model bonsai-27b --draft 7 \
  --out "$OUTROOT/${LABEL}_bench_sweep" 2>&1 | tail -8

echo "=== stopping container; restoring prod ==="
docker stop -t 15 "$NAME" >/dev/null 2>&1 || true
sleep 3
setsid bash ${HOME}/bin/ninfer-bonsai-27b-prod.sh > "$OUTROOT/prod_restore_${LABEL}.log" 2>&1 < /dev/null &
sleep 25
curl -s -m 5 http://127.0.0.1:5800/v1/models >/dev/null && echo PROD_OK || echo PROD_NOT_READY
echo ALL_DONE_${LABEL}

#!/usr/bin/env bash
# Serve one DSpine .ninfer draft on :5802 and run dev_eval + longctx_dev with a fixed nonce.
# Usage: eval_r4_model.sh <draft-path-relative-to-/models/dspine> <label-prefix> [seed]
set -uo pipefail

MODEL_REL="${1:?usage: eval_r4_model.sh <draft-rel> <label> [seed]}"
LABEL="${2:?usage: eval_r4_model.sh <draft-rel> <label> [seed]}"
SEED="${3:-20261205}"
PORT=5802
NAME="bonsai-eval"
IMG="ghcr.1ms.run/iamwavecut/ninfer-all:cuda13.4"
OUTROOT="${HOME}/eval/r4_pipeline/eval_results"
PY="${HOME}/eval/venv312/bin/python"
SUITES=("dev_eval" "longctx_dev")

mkdir -p "$OUTROOT"
LOG="$OUTROOT/${LABEL}.container.log"

echo "=== freeing :$PORT ==="
docker rm -f "$NAME" >/dev/null 2>&1 || true
sleep 2

echo "=== starting $MODEL_REL on :$PORT ==="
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
    --spec dspine --draft-model "/models/dspine/${MODEL_REL}" --draft-tokens 7 --adaptive-mtp \
    --max-context 116000 --kv-capacity 116000 \
    --host-kv-mib 2048 --host-state-slots 2 --device-state-slots 0 \
    --default-thinking-budget 8192 \
    --temperature 1.0 --top-p 0.95 --top-k 20 \
    --min-p 0.0 --presence-penalty 0.0 \
    --reasoning-loop conclude > /dev/null

READY=0
for i in $(seq 1 120); do
  if docker logs "$NAME" 2>&1 | grep -q "engine ready"; then
    echo "engine ready after $((i*10))s"; READY=1; break
  fi
  if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "CONTAINER_DIED"; docker logs "$NAME" 2>&1 | tail -30; exit 1
  fi
  sleep 10
done
[ "$READY" = "1" ] || { echo "ENGINE_NOT_READY"; docker logs "$NAME" 2>&1 | tail -30; docker rm -f "$NAME" >/dev/null 2>&1; exit 1; }
docker logs "$NAME" > "$LOG" 2>&1

for SUITE in "${SUITES[@]}"; do
  echo "=== eval $LABEL $SUITE $(date -u +%FT%TZ) ==="
  "$PY" -u ${HOME}/eval/r4_pipeline/eval_r4.py \
    --base-url "http://127.0.0.1:${PORT}" \
    --model bonsai-27b \
    --suite "${HOME}/eval/r4_pipeline/eval_frozen/${SUITE}.jsonl" \
    --out-dir "$OUTROOT" \
    --label "${LABEL}_det_${SUITE}" \
    --nonce-mode deterministic --nonce-seed "$SEED" || echo "EVAL_FAILED $SUITE"
done

echo "=== stopping $NAME ==="
docker stop -t 15 "$NAME" >/dev/null 2>&1 || true
docker rm -f "$NAME" >/dev/null 2>&1 || true
echo "EVAL_DONE $LABEL"
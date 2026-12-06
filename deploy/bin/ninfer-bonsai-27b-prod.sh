#!/usr/bin/env bash
# Restore the production bonsai-27b serve (port 5800) exactly as it ran on 2026-12-01.
set -uo pipefail
IMG="ghcr.1ms.run/iamwavecut/ninfer-all:cuda13.4"
docker rm -f bonsai-27b >/dev/null 2>&1 || true
exec docker run --name bonsai-27b --init --rm \
  --device=/dev/nvidia0 --device=/dev/nvidiactl --device=/dev/nvidia-uvm --device=/dev/nvidia-uvm-tools \
  -v /usr/lib/x86_64-linux-gnu/libcuda.so.1:/usr/lib/x86_64-linux-gnu/libcuda.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1:/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.1:/usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.1:ro \
  -v /usr/bin/nvidia-smi:/usr/bin/nvidia-smi:ro \
  -v ${HOME}/ninfer25:/models/v25:ro \
  -v ${HOME}/ninfer-dspine:/models/dspine:ro \
  -v ${HOME}/ninfer/host.ini:/etc/ninfer-host.ini:ro \
  -v ${HOME}/ninfer25/ninfer-25.ini:/etc/ninfer-25.ini:ro \
  -p 5800:8080 \
  -e NINFER_IMAGE_ARCH=multi \
  "$IMG" serve \
    --config /opt/ninfer/configs/bonsai2-27b-12gb.ini \
    --config /etc/ninfer-host.ini \
    --config /etc/ninfer-25.ini \
    --model-id bonsai-27b \
    --kv-dtype rk4v4-e8 \
    --spec dspine \
    --draft-model /models/dspine/5l_lsq_20261204/gdn32/q4mid.ninfer \
    --draft-tokens 7 --adaptive-mtp \
    --max-context 116000 --kv-capacity 116000 \
    --host-kv-mib 2048 --host-state-slots 2 --device-state-slots 0 \
    --default-thinking-budget 8192 \
    --temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 \
    --reasoning-loop conclude

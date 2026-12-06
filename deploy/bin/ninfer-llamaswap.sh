#!/usr/bin/env bash
# llama-swap docker wrapper for NInfer.
# Model: Ternary Bonsai 2.5 27B PTQ1_0 (Ninfer v3 artifact, MTP draft head).
# Invoked by llama-swap as:  ninfer-llamaswap.sh <port> <container-name>
#
# Why a wrapper instead of a raw `docker run` in config.yaml:
#   - 12 GB card, one model only: a leftover container steals ~12.6 GB of host RAM
#     and the next `docker run --name X` fails with "name already in use".
#   - Docker is used without nvidia-container-toolkit (its repo is unreachable from
#     this host at usable speed), so the driver libs are bind-mounted by hand.
#
# 2026-11-26 production cutover: Swift-Bonsai-2 (cuda12.9 / DFlash2 / min_p .05)
#   -> Bonsai 2.5 (cuda13.4 / MTP 3 / min_p .0, official thinking sampling).
#   External contract unchanged: llama-swap :9998, model id "bonsai-27b",
#   port ${PORT} (5800), 116K context, 2048 MiB host KV, budget 8192.
#   The --model-id flag overrides the ini's bonsai2.5-27b (same trick the old
#   Swift launcher used to override swift.ini's "swift-27b").
#   Old Swift launcher kept as ninfer-llamaswap.sh.bak-pre25-*.
set -uo pipefail

PORT="${1:?usage: ninfer-llamaswap.sh <port> <container-name>}"
NAME="${2:?usage: ninfer-llamaswap.sh <port> <container-name>}"

IMG="ghcr.1ms.run/iamwavecut/ninfer-all:cuda13.4"
DIR="${HOME}/ninfer25"

# A crashed/SIGKILLed llama-swap leaves the container behind; --rm does not cover that.
docker rm -f "$NAME" >/dev/null 2>&1 || true

exec docker run --name "$NAME" --init --rm \
  --device=/dev/nvidia0 --device=/dev/nvidiactl \
  --device=/dev/nvidia-uvm --device=/dev/nvidia-uvm-tools \
  -v /usr/lib/x86_64-linux-gnu/libcuda.so.1:/usr/lib/x86_64-linux-gnu/libcuda.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1:/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.1:/usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.1:ro \
  -v /usr/bin/nvidia-smi:/usr/bin/nvidia-smi:ro \
  -v "${DIR}:/models/v25:ro" \
  -v ${HOME}/ninfer-dspine:/models/dspine:ro \
  -v ${HOME}/ninfer/host.ini:/etc/ninfer-host.ini:ro \
  -v "${DIR}/ninfer-25.ini:/etc/ninfer-25.ini:ro" \
  -p "${PORT}:8080" \
  -e NINFER_IMAGE_ARCH=multi \
  "$IMG" \
  serve \
    --config /opt/ninfer/configs/bonsai2-27b-12gb.ini \
    --config /etc/ninfer-host.ini \
    --config /etc/ninfer-25.ini \
    --model-id bonsai-27b \
    --kv-dtype rk4v4-e8 \
    --spec dspine --draft-model /models/dspine/5l_lsq_20261204/gdn32/q4mid.ninfer --draft-tokens 7 --adaptive-mtp \
    --max-context 116000 --kv-capacity 116000 \
    --host-kv-mib 2048 --host-state-slots 2 --device-state-slots 0 \
    --default-thinking-budget 8192 \
    --temperature 1.0 --top-p 0.95 --top-k 20 \
    --min-p 0.0 --presence-penalty 0.0 \
    --reasoning-loop conclude

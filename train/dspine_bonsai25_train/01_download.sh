#!/usr/bin/env bash
set -euo pipefail

export PATH="/root/miniconda3/bin:/usr/local/cuda/bin:$PATH"

# Run this on AutoDL in 无卡模式 (CPU-only) to avoid wasting GPU hours on network I/O.
# Uses ModelScope for Bonsai 2.5 PTQ1_0 GGUF + Qwen3.8-27B config/tokenizer,
# hf-mirror.com for tencent/Qwen3.8-27B-DSpine-b16 (not hosted on ModelScope),
# gh-proxy.com for ninfer-all tools, and Tsinghua PyPI for Python packages.

WORK_ROOT="${WORK_ROOT:-/root/autodl-tmp/dspine_work}"
mkdir -p "$WORK_ROOT"/{downloads,models/qwen38_base,models/dspine_init,models/bonsai25_bf16,data,outputs}

echo "[1/5] Checking aria2c & git..."
if ! command -v aria2c >/dev/null 2>&1; then
  apt-get update && apt-get install -y aria2 git
fi

ARIA="aria2c -x 8 -s 8 -k 1M --continue=true --auto-file-renaming=false --console-log-level=warn --summary-interval=15"

echo "[2/5] Downloading Ternary-Bonsai-2.5-27B-PTQ1_0.gguf (5.58 GiB) from ModelScope..."
$ARIA \
  -d "$WORK_ROOT/downloads" \
  -o "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf" \
  "https://modelscope.cn/models/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/master/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"

echo "929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe  $WORK_ROOT/downloads/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf" | sha256sum -c -

echo "[3/5] Downloading Qwen3.8-27B config & tokenizer files from ModelScope..."
for f in config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt chat_template.jinja; do
  $ARIA \
    -d "$WORK_ROOT/models/qwen38_base" \
    -o "$f" \
    "https://modelscope.cn/models/Qwen/Qwen3.8-27B/resolve/master/$f"
done

echo "[4/5] Downloading tencent/Qwen3.8-27B-DSpine-b16 (rev 5f54174d301dbca65d9aa4448dc47e56732d9a12, 3.77 GiB) from hf-mirror..."
DSPINE_REV="5f54174d301dbca65d9aa4448dc47e56732d9a12"
for f in config.json model.safetensors; do
  $ARIA \
    -d "$WORK_ROOT/models/dspine_init" \
    -o "$f" \
    "https://hf-mirror.com/tencent/Qwen3.8-27B-DSpine-b16/resolve/$DSPINE_REV/$f"
done

echo "ac90f1df842ea66b23e4224f3e86624add547526f689ffe9e9c6b7a5937116b1  $WORK_ROOT/models/dspine_init/model.safetensors" | sha256sum -c -

echo "[5/5] Sparse-cloning ninfer-all/tools via gh-proxy & setting up venv (preserving system torch)..."
if [ ! -d "$WORK_ROOT/ninfer-all/.git" ]; then
  git clone --filter=blob:none --sparse \
    "https://gh-proxy.com/https://github.com/iamwavecut/ninfer-all.git" \
    "$WORK_ROOT/ninfer-all"
  git -C "$WORK_ROOT/ninfer-all" sparse-checkout set tools
fi

if [ ! -d "$WORK_ROOT/venv" ]; then
  python3 -m venv --system-site-packages "$WORK_ROOT/venv"
fi

# Never reinstall torch/torchvision/torchaudio so we keep the image's cu130 sm_120 build intact.
"$WORK_ROOT/venv/bin/pip" install --no-cache-dir \
  -i https://pypi.tuna.tsinghua.edu.cn/simple \
  "transformers>=5.0.0" safetensors accelerate pyarrow tqdm bitsandbytes

echo "Done! Workspace ready at: $WORK_ROOT"

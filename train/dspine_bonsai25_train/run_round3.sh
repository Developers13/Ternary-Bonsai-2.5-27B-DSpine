#!/usr/bin/env bash
# AutoDL 6000D Round 3 DSpine distillation:
#   max_seq_len=4096, Spec-AUF prefix weighting, Top-20 KL, rep_prob annealing,
#   MLP STE Q4 QAT, export validation, and grouped_search Q4mid + Q8 .ninfer v3 conversion.
set -euo pipefail

WORK="/root/autodl-tmp/dspine_work"
PY="$WORK/venv/bin/python3"
INIT="${INIT:-$WORK/outputs/bonsai25_dspine_r2_cont/best}"
DATA="${DATA:-$WORK/data/train_mix_r3.jsonl}"
if [ ! -f "$DATA" ] && [ -f "${DATA}.gz" ]; then
  DATA="${DATA}.gz"
fi
OUT="${OUT:-$WORK/outputs/bonsai25_dspine_r3}"
LOG="${LOG:-$WORK/train_r3.log}"
NUM_ANCHORS="${NUM_ANCHORS:-96}"
VOCAB_CHUNK="${VOCAB_CHUNK:-16}"
SMOKE_TEST="${SMOKE_TEST:-1}"

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ "$SMOKE_TEST" = "1" ]; then
  echo "=== [0/4] 6000D VRAM smoke test (max_seq_len=4096, QAT immediate, 1 opt step) ==="
  "$PY" -u "$WORK/scripts_r3/03_train_dspine.py" \
    --teacher-dir "$WORK/models/bonsai25_bf16" \
    --dspine-init "$INIT" \
    --data "$DATA" \
    --out-dir "$OUT/_vram_smoke" \
    --epochs 1 \
    --max-seq-len 4096 \
    --vocab-chunk-size "$VOCAB_CHUNK" \
    --num-anchors "$NUM_ANCHORS" \
    --asst-anchor-frac 0.85 \
    --grad-accum 4 \
    --lr 1e-6 \
    --rep-prob 0.15 \
    --spec-auf-floor 0.45 \
    --topk-kl-weight 0.25 \
    --topk-kl-k 20 \
    --qat-mlp \
    --qat-start-ratio 0.0 \
    --eval-every 0 \
    --save-every 0 \
    --val-samples 8 \
    --max-opt-steps 1 \
    --longest-first \
    --adam8bit \
    --grad-ckpt
  rm -rf "$OUT/_vram_smoke"
fi

echo "=== [1/4] Training Round 3 DSpine from $INIT (max_seq_len=4096, anchors=$NUM_ANCHORS, chunk=$VOCAB_CHUNK, QAT MLP) ==="
"$PY" -u "$WORK/scripts_r3/03_train_dspine.py" \
  --teacher-dir "$WORK/models/bonsai25_bf16" \
  --dspine-init "$INIT" \
  --data "$DATA" \
  --out-dir "$OUT" \
  --epochs 2 \
  --max-seq-len 4096 \
  --vocab-chunk-size "$VOCAB_CHUNK" \
  --num-anchors "$NUM_ANCHORS" \
  --asst-anchor-frac 0.85 \
  --grad-accum 8 \
  --lr 2e-5 \
  --warmup-ratio 0.04 \
  --align-warmup-ratio 0.0 \
  --rep-prob 0.15 \
  --spec-auf-floor 0.45 \
  --topk-kl-weight 0.25 \
  --topk-kl-k 20 \
  --qat-mlp \
  --qat-start-ratio 0.65 \
  --eval-every 50 \
  --save-every 200 \
  --val-samples 64 \
  --adam8bit \
  --grad-ckpt \
  2>&1 | tee "$LOG"

CKPT="$OUT/best"
if [ ! -f "$CKPT/model.safetensors" ]; then
  CKPT="$OUT/final"
fi

echo "=== [2/4] Validating BF16 $CKPT ==="
"$PY" "$WORK/scripts_r3/04_validate_export.py" \
  --ninfer-tools "$WORK/ninfer-all" \
  --dspine-dir "$CKPT"

echo "=== [3/4] Converting BF16 $CKPT -> r3-q4mid-gs & r3-q8 .ninfer v3 ==="
PYTHONPATH="$WORK/ninfer-all" "$PY" -m tools.convert \
  --model "$CKPT" \
  --recipe dspine_q8 \
  --override "$WORK/scripts_r3/dspine_q4mid_gs_override.py" \
  --device cpu \
  --out "$WORK/outputs/Bonsai-2.5-27B-DSpine-r3-q4mid-gs-ninfer-v3.ninfer"

PYTHONPATH="$WORK/ninfer-all" "$PY" -m tools.convert \
  --model "$CKPT" \
  --recipe dspine_q8 \
  --device cpu \
  --out "$WORK/outputs/Bonsai-2.5-27B-DSpine-r3-q8-ninfer-v3.ninfer"

ARTIFACTS=(
  "$WORK/outputs/Bonsai-2.5-27B-DSpine-r3-q4mid-gs-ninfer-v3.ninfer"
  "$WORK/outputs/Bonsai-2.5-27B-DSpine-r3-q8-ninfer-v3.ninfer"
)

QAT_CKPT="$OUT/best_qat"
if [ -f "$QAT_CKPT/model.safetensors" ]; then
  echo "=== [4/4] Validating & converting QAT $QAT_CKPT -> r3-qat-q4mid-gs .ninfer v3 ==="
  "$PY" "$WORK/scripts_r3/04_validate_export.py" \
    --ninfer-tools "$WORK/ninfer-all" \
    --dspine-dir "$QAT_CKPT"
  PYTHONPATH="$WORK/ninfer-all" "$PY" -m tools.convert \
    --model "$QAT_CKPT" \
    --recipe dspine_q8 \
    --override "$WORK/scripts_r3/dspine_q4mid_gs_override.py" \
    --device cpu \
    --out "$WORK/outputs/Bonsai-2.5-27B-DSpine-r3-qat-q4mid-gs-ninfer-v3.ninfer"
  ARTIFACTS+=("$WORK/outputs/Bonsai-2.5-27B-DSpine-r3-qat-q4mid-gs-ninfer-v3.ninfer")
fi

sha256sum "${ARTIFACTS[@]}" | tee "$WORK/outputs/r3_SHA256SUMS"

echo "=== Round 3 complete! ==="

#!/usr/bin/env bash
set -euo pipefail
T=${HOME}/Documents/devin-workspace/dspine_bonsai25_train/ternary_teacher
NIN=${HOME}/eval/ninfer-all-src
PY=${HOME}/eval/venv_convert/bin/python
R=${HOME}/ninfer-dspine/r4_ab
mkdir -p "$R"

for arm in arm_a arm_b; do
  SRC=${HOME}/eval/r4_outputs/$arm/final
  OUT=$R/$arm
  mkdir -p "$OUT"
  echo "=== [$arm] bake start $(date -u +%FT%TZ) ==="
  $PY "$T/lsq_qat.py" --src "$SRC" --dst "$OUT/q4mid_baked"
  echo "=== [$arm] validate $(date -u +%FT%TZ) ==="
  $PY ${HOME}/Documents/devin-workspace/dspine_bonsai25_train/04_validate_export.py \
    --ninfer-tools "$NIN" --dspine-dir "$OUT/q4mid_baked"
  echo "=== [$arm] convert $(date -u +%FT%TZ) ==="
  LSQ_SCALES="$OUT/q4mid_baked/lsq_scales.safetensors" PYTHONPATH="$NIN" \
    $PY -m tools.convert \
      --model "$OUT/q4mid_baked" --recipe dspine_q8 \
      --override "$T/dspine_lsq_q4mid_override.py" \
      --device cpu \
      --out "$OUT/Bonsai-2.5-27B-DSpine-r4-${arm}-q4mid-gs-ninfer-v3.ninfer"
  ls -la "$OUT"
done
echo "EXPORT_ALL_DONE $(date -u +%FT%TZ)"
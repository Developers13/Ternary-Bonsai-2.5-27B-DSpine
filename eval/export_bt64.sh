#!/bin/bash
set -euo pipefail
W=${HOME}/ninfer-dspine/5l_lsq_20261204
T=${HOME}/Documents/devin-workspace/dspine_bonsai25_train/ternary_teacher
NIN=${HOME}/eval/ninfer-all-src
PY=${HOME}/eval/venv_convert/bin/python
SRC=$W/bt64_final
OUT=$W/bt64_export
mkdir -p "$OUT"
echo "[1/3] bake"
$PY $T/lsq_qat.py --src "$SRC" --dst "$OUT/q4mid_baked"
echo "[2/3] validate baked"
$PY ${HOME}/Documents/devin-workspace/dspine_bonsai25_train/04_validate_export.py --ninfer-tools "$NIN" --dspine-dir "$OUT/q4mid_baked"
echo "[3/3] convert"
LSQ_SCALES="$OUT/q4mid_baked/lsq_scales.safetensors" PYTHONPATH="$NIN" $PY -m tools.convert \
  --model "$OUT/q4mid_baked" --recipe dspine_q8 --override "$T/dspine_lsq_q4mid_override.py" \
  --device cpu --out "$OUT/Bonsai-2.5-27B-DSpine-5l-lsq-q4mid-gs-ninfer-v3.ninfer"
ls -la "$OUT"
echo EXPORT_DONE

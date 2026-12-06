#!/usr/bin/env bash
# 5-Layer DSpine QAT with LSQ learnable scales (compressed ternary Teacher).
#
# Starts from the pre-QAT 5-layer best checkpoint and runs a QAT-only
# continuation (--qat-start-ratio 0).  The LSQ overlay (ternary_teacher/lsq_qat.py)
# replaces the red-line amax scale with per-(row, 64-group) log-scales that are
# trained by their own AdamW (LSQ_ALPHA_LR / LSQ_ALPHA_STEPS).  The red-line
# trainer file is untouched; 06_*.py patches the loaded module object.
#
#   Step 1: 3-step 4K VRAM smoke at the production grad-accum (Adam moments
#           resident) -> asserts main_steps == alpha_steps == SMOKE_STEPS via
#           lsq_progress.json and prints peak allocated/reserved/free/headroom
#   Step 2: LSQ-QAT continuation (STEPS optimizer steps; asserts completion
#           via lsq_progress.json -- --max-opt-steps is a cap, not a promise)
#   Step 3: export: q4mid-gs from LSQ-baked weights (learned scales stored
#           verbatim), q8 from the *master* weights with _lsq_* stripped
#           (independent Q8 control from final/; fresh best_qat exports Q4 only
#           by convention to save disk/time).  Staging dirs are cleaned up
#           after conversion unless KEEP_EXPORT_STAGE=1.
#
# Memory notes for 32 GiB cards: the 5L draft adds ~0.65B params over 3L
# (~3.7 GiB active weights/grads/8-bit moments), the SDPA repeat-KV path
# materialises [N,H,T,S] K+V (~2.5 GiB at 40 anchors / 4K), and the LSQ
# backward saves one fp32 [n, g, 64] x/q pair per MLP projection being
# recomputed under grad-checkpoint.  Defaults there are therefore 32 anchors /
# chunk 4; 40/8 and 64/12 are opt-in tiers to be validated with the smoke.
set -euo pipefail

WORK="${WORK:-/root/autodl-tmp/dspine_work}"
PY="${PY:-$WORK/venv/bin/python3}"
TERNARY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_DIR="$(cd "$TERNARY_DIR/.." && pwd)"

PACKED_TEACHER="${PACKED_TEACHER:-$WORK/models/ternary_teacher_packed}"
INIT="${INIT:-$WORK/outputs/bonsai25_dspine_r3/best}"
DATA="${DATA:-$WORK/data/train_mix_r3.jsonl.gz}"
OUT="${OUT:-$WORK/outputs/bonsai25_dspine_r3_lsq}"
LOG="${LOG:-$WORK/train_5l_lsq.log}"
NINFER_TOOLS="${NINFER_TOOLS:-$WORK/ninfer-all}"

STEPS="${STEPS:-600}"
EPOCHS="${EPOCHS:-2}"   # 1 epoch of train_mix_r3 yields ~589 opt steps; --max-opt-steps caps, never fills
LR="${LR:-3e-5}"
LSQ_ALPHA_LR="${LSQ_ALPHA_LR:-5e-3}"
LSQ_ALPHA_STEPS="${LSQ_ALPHA_STEPS:-$STEPS}"
SMOKE_TEST="${SMOKE_TEST:-1}"
SMOKE_STEPS="${SMOKE_STEPS:-3}"
SKIP_SMOKE="${SKIP_SMOKE:-0}"
SKIP_EXPORT="${SKIP_EXPORT:-0}"
KEEP_EXPORT_STAGE="${KEEP_EXPORT_STAGE:-0}"
TEACHER_ROW_CHUNK="${TEACHER_ROW_CHUNK:-0}"
LABEL="${LABEL:-5l-lsq}"
ALLOW_NATIVE_ADAMW="${ALLOW_NATIVE_ADAMW:-0}"
ALLOW_LOW_DISK="${ALLOW_LOW_DISK:-0}"

if [ ! -f "$INIT/model.safetensors" ]; then
  echo "missing pre-QAT 5L checkpoint: $INIT/model.safetensors" >&2
  exit 1
fi
if [ ! -f "$DATA" ] && [ -f "${DATA}.gz" ]; then
  DATA="${DATA}.gz"
fi

ACCEL_INFO="$(PYTHONPATH="$TERNARY_DIR${PYTHONPATH:+:$PYTHONPATH}" "$PY" -c \
  'import musa_compat as mc; print(mc.accelerator_summary())' 2>/dev/null || echo "cpu 0")"
read -r BACKEND VRAM_GIB <<< "$ACCEL_INFO"
case "$VRAM_GIB" in ''|*[!0-9]*) VRAM_GIB=0 ;; esac
if [ -z "${NUM_ANCHORS:-}" ]; then
  if [ "$VRAM_GIB" -ge 70 ]; then NUM_ANCHORS=80
  elif [ "$VRAM_GIB" -ge 45 ]; then NUM_ANCHORS=64
  else NUM_ANCHORS=32
  fi
fi
if [ -z "${VOCAB_CHUNK:-}" ]; then
  if [ "$VRAM_GIB" -ge 45 ]; then VOCAB_CHUNK=12
  elif [ "$VRAM_GIB" -ge 29 ]; then VOCAB_CHUNK=4
  else VOCAB_CHUNK=4
  fi
fi

# AdamW8bit is part of the measured memory budget; do not fall back silently.
ADAM8BIT_ARG="--adam8bit"
if [ "$BACKEND" = "musa" ]; then
  ADAM8BIT_ARG=""
elif [ "$BACKEND" = "cuda" ]; then
  if ! "$PY" -c 'import bitsandbytes' >/dev/null 2>&1; then
    if [ "$ALLOW_NATIVE_ADAMW" = "1" ]; then
      echo "=== WARN: bitsandbytes missing -> native AdamW (ALLOW_NATIVE_ADAMW=1); memory budget changes ==="
      ADAM8BIT_ARG=""
    else
      echo "ERROR: bitsandbytes is required for the 5L memory budget on CUDA." >&2
      echo "       install it, or set ALLOW_NATIVE_ADAMW=1 to accept native AdamW." >&2
      exit 1
    fi
  fi
fi

export PYTHONUNBUFFERED=1
if [ "$BACKEND" = "musa" ]; then
  # Same rationale as run_3layer_ternary.sh: FLA's Triton autotune churns the
  # allocator and backward OOMs without expandable segments on the S4000.
  unset PYTORCH_CUDA_ALLOC_CONF
  export PYTORCH_MUSA_ALLOC_CONF="${PYTORCH_MUSA_ALLOC_CONF:-expandable_segments:True}"
else
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fi

if [ "$VRAM_GIB" -ge 70 ]; then
  VAL_SAMPLES="${VAL_SAMPLES:-64}"
else
  VAL_SAMPLES="${VAL_SAMPLES:-0}"
  echo "=== ${VRAM_GIB}GiB < 70: val-samples=0 (eval needs ~76GiB); export uses final/ ==="
fi

# Check free space on the actual $OUT filesystem (walking up to the deepest existing ancestor).
DISK_DIR="$OUT"
while [ ! -d "$DISK_DIR" ] && [ "$DISK_DIR" != "/" ] && [ "$DISK_DIR" != "." ]; do
  DISK_DIR="$(dirname "$DISK_DIR")"
done
[ -d "$DISK_DIR" ] || DISK_DIR="."
AVAIL_GB="$(df -BG --output=avail "$DISK_DIR" 2>/dev/null | tail -n 1 | tr -dc '0-9')"
case "$AVAIL_GB" in ''|*[!0-9]*) AVAIL_GB=999999 ;; esac

# Each 5L checkpoint is ~3.8 GiB (~4.05 GB). Account for periodic checkpoints,
# pre_qat_last, final, optional best_qat, export staging, .ninfer outputs, and margin.
BEST_QAT_GB=0
[ "${VAL_SAMPLES:-0}" -gt 0 ] && BEST_QAT_GB=4
EXPORT_GB=0
if [ "$SKIP_EXPORT" != "1" ]; then
  STAGE_GB=4
  if [ "$KEEP_EXPORT_STAGE" = "1" ]; then
    STAGE_GB=8
    [ "${VAL_SAMPLES:-0}" -gt 0 ] && STAGE_GB=12
  fi
  NINFER_GB=4
  [ "${VAL_SAMPLES:-0}" -gt 0 ] && NINFER_GB=6
  EXPORT_GB=$(( STAGE_GB + NINFER_GB ))
fi
if [ -n "${SAVE_EVERY:-}" ]; then
  SAVE_EVERY_WAS_SET=1
else
  SAVE_EVERY=150
  SAVE_EVERY_WAS_SET=""
fi
if [ -z "$SAVE_EVERY_WAS_SET" ] && [ "$SAVE_EVERY" -gt 0 ]; then
  N_PERIODIC=$(( STEPS / SAVE_EVERY ))
  NEED_PERIODIC_GB=$(( N_PERIODIC * 4 + 8 + BEST_QAT_GB + EXPORT_GB + 6 ))
  if [ "$AVAIL_GB" -lt "$NEED_PERIODIC_GB" ]; then
    SAVE_EVERY=0
    echo "=== Low disk: ${AVAIL_GB}GiB free on $DISK_DIR (< ${NEED_PERIODIC_GB}GiB needed for periodic ckpts) -> SAVE_EVERY=0 (final/pre_qat_last only) ==="
  fi
fi

# Minimum disk requirement for the effective options (fail early unless ALLOW_LOW_DISK=1).
EFF_PERIODIC_GB=0
if [ "$SAVE_EVERY" -gt 0 ]; then
  EFF_PERIODIC_GB=$(( (STEPS / SAVE_EVERY) * 4 ))
fi
MIN_DISK_GB=$(( EFF_PERIODIC_GB + 8 + BEST_QAT_GB + EXPORT_GB + 2 ))
if [ "$AVAIL_GB" -lt "$MIN_DISK_GB" ]; then
  if [ "$ALLOW_LOW_DISK" = "1" ]; then
    echo "=== WARN: ${AVAIL_GB}GiB free on $DISK_DIR < minimum ${MIN_DISK_GB}GiB (ALLOW_LOW_DISK=1) ===" >&2
  else
    echo "ERROR: insufficient disk on $DISK_DIR: ${AVAIL_GB}GiB free < ${MIN_DISK_GB}GiB minimum for current options" >&2
    echo "       (SAVE_EVERY=$SAVE_EVERY VAL_SAMPLES=$VAL_SAMPLES SKIP_EXPORT=$SKIP_EXPORT KEEP_EXPORT_STAGE=$KEEP_EXPORT_STAGE)." >&2
    echo "       free space, change OUT/options, or set ALLOW_LOW_DISK=1 to override." >&2
    exit 1
  fi
fi

mkdir -p "$OUT"
echo "=== backend=${BACKEND} VRAM=${VRAM_GIB}GiB anchors=${NUM_ANCHORS} chunk=${VOCAB_CHUNK} steps=${STEPS} epochs=${EPOCHS} adam=${ADAM8BIT_ARG:-native} ==="
echo "=== LSQ: alpha_lr=${LSQ_ALPHA_LR} alpha_steps=${LSQ_ALPHA_STEPS} ==="
{
  echo "backend=$BACKEND vram_gib=$VRAM_GIB"
  echo "init=$INIT"
  echo "data=$DATA"
  echo "steps=$STEPS epochs=$EPOCHS lr=$LR anchors=$NUM_ANCHORS chunk=$VOCAB_CHUNK"
  echo "adam8bit=${ADAM8BIT_ARG:-native_musaw}"
  echo "lsq_alpha_lr=$LSQ_ALPHA_LR lsq_alpha_steps=$LSQ_ALPHA_STEPS"
  echo "red_line_sha256:"
  ( cd "$TRAIN_DIR" && sha256sum 03_train_dspine.py dspine_3layer_prune/03_train_dspine_3l.py )
} > "$OUT/lsq_run.env"

COMMON=(
  --teacher-dir "$PACKED_TEACHER"
  --teacher-row-chunk "$TEACHER_ROW_CHUNK"
  --dspine-init "$INIT"
  --data "$DATA"
  --max-seq-len 4096
  --vocab-chunk-size "$VOCAB_CHUNK"
  --num-anchors "$NUM_ANCHORS"
  --asst-anchor-frac 0.85
  --rep-prob 0.0
  --spec-auf-floor 0.45
  --topk-kl-weight 0.25
  --topk-kl-k 20
  --qat-mlp
  --qat-start-ratio 0
  --grad-ckpt
)

if [ "$SMOKE_TEST" = "1" ] && [ "$SKIP_SMOKE" != "1" ]; then
  echo "=== [1/3] LSQ-QAT VRAM smoke: ${SMOKE_STEPS} opt steps x grad_accum 8 @4K (moments resident) ==="
  rm -rf "$OUT/_vram_smoke"
  set +e
  "$PY" -u "$TERNARY_DIR/06_train_dspine_5l_ternary_lsq.py" \
    "${COMMON[@]}" \
    --epochs 1 \
    --grad-accum 8 \
    --lr 1e-6 \
    --eval-every 0 \
    --save-every 0 \
    --val-samples 0 \
    --max-opt-steps "$SMOKE_STEPS" \
    --longest-first \
    --out-dir "$OUT/_vram_smoke" \
    ${ADAM8BIT_ARG:+$ADAM8BIT_ARG} 2>&1 | tee "$OUT/smoke_lsq.log" | tail -25
  SMOKE_RC=${PIPESTATUS[0]}
  set -e
  SMOKE_PROGRESS="$OUT/_vram_smoke/lsq_progress.json"
  SMOKE_CHECK=""
  SMOKE_CHECK_RC=1
  if [ "$SMOKE_RC" -eq 0 ] && [ -f "$SMOKE_PROGRESS" ]; then
    set +e
    SMOKE_CHECK="$(PYTHONPATH="$TERNARY_DIR${PYTHONPATH:+:$PYTHONPATH}" "$PY" - "$SMOKE_PROGRESS" "$SMOKE_STEPS" "$BACKEND" <<'PYEOF'
import json, sys
import lsq_qat as lq
p = json.load(open(sys.argv[1]))
target = int(sys.argv[2])
backend = sys.argv[3]
m, a = int(p.get("main_steps", 0)), int(p.get("alpha_steps", 0))
v = p.get("vram")
v_ok = isinstance(v, dict)
if v_ok and backend != "cpu":
    alloc = v.get("peak_alloc_gib")
    res = v.get("peak_reserved_gib")
    tot = v.get("total_gib")
    v_ok = (
        isinstance(alloc, (int, float)) and alloc > 0
        and isinstance(res, (int, float)) and res > 0
        and isinstance(tot, (int, float)) and tot > 0
    )
elif v_ok:
    v_ok = "peak_alloc_gib" in v
print(f"main_steps={m} alpha_steps={a} vram_ok={int(v_ok)} {lq.format_vram_stats(v if isinstance(v, dict) else {})}")
sys.exit(0 if (m == target and a == target and v_ok) else 2)
PYEOF
)"
    SMOKE_CHECK_RC=$?
    set -e
  fi
  grep -E 'peak_vram' "$OUT/smoke_lsq.log" | tail -4 || true
  rm -rf "$OUT/_vram_smoke"
  if [ "$SMOKE_RC" -ne 0 ]; then
    echo "ERROR: smoke failed (rc=$SMOKE_RC); see $OUT/smoke_lsq.log" >&2
    exit 1
  fi
  if [ "$SMOKE_CHECK_RC" -ne 0 ] || [ -z "$SMOKE_CHECK" ]; then
    echo "ERROR: smoke failed step/telemetry check for ${SMOKE_STEPS} steps (${SMOKE_CHECK:-missing lsq_progress.json}); see $OUT/smoke_lsq.log" >&2
    exit 1
  fi
  echo "=== smoke verified (OOM gate; headroom excludes CUDA ctx/other procs): $SMOKE_CHECK ==="
fi

START_TS="$(date +%s)"
rm -f "$OUT/lsq_progress.json"
echo "=== [2/3] LSQ-QAT continuation from $INIT ==="
LSQ_ALPHA_LR="$LSQ_ALPHA_LR" LSQ_ALPHA_STEPS="$LSQ_ALPHA_STEPS" \
"$PY" -u "$TERNARY_DIR/06_train_dspine_5l_ternary_lsq.py" \
  "${COMMON[@]}" \
  --epochs "$EPOCHS" \
  --grad-accum 8 \
  --lr "$LR" \
  --warmup-ratio 0.02 \
  --align-warmup-ratio 0.0 \
  --eval-every 0 \
  --save-every "$SAVE_EVERY" \
  --val-samples "$VAL_SAMPLES" \
  --max-opt-steps "$STEPS" \
  --out-dir "$OUT" \
  ${ADAM8BIT_ARG:+$ADAM8BIT_ARG} \
  2>&1 | tee -a "$LOG"

PROGRESS="$OUT/lsq_progress.json"
if [ ! -f "$PROGRESS" ]; then
  echo "ERROR: no LSQ progress file at $PROGRESS; cannot prove the run reached $STEPS steps" >&2
  exit 1
fi
MAIN_STEPS="$("$PY" -c "import json;print(json.load(open('$PROGRESS'))['main_steps'])")"
ALPHA_STEPS="$("$PY" -c "import json;print(json.load(open('$PROGRESS'))['alpha_steps'])")"
echo "=== completion: main_steps=$MAIN_STEPS alpha_steps=$ALPHA_STEPS target=$STEPS ==="
if [ "$MAIN_STEPS" -lt "$STEPS" ] || [ "$ALPHA_STEPS" -lt "$STEPS" ]; then
  echo "ERROR: run stopped at $MAIN_STEPS optimizer steps (alpha $ALPHA_STEPS), target $STEPS." >&2
  echo "       Add epochs (EPOCHS=$EPOCHS) or lower STEPS; do not export a short run silently." >&2
  exit 1
fi

if [ "$SKIP_EXPORT" = "1" ]; then
  echo "=== [3/3] export skipped ==="
  exit 0
fi

fresh () { [ -f "$1" ] && [ "$(stat -c %Y "$1")" -ge "$START_TS" ]; }

if ! fresh "$OUT/final/model.safetensors"; then
  echo "ERROR: $OUT/final/model.safetensors was not written by this run (stale OUT dir?)" >&2
  exit 1
fi

_finish_export_stage () {
  local stage_dir="$1" out_file="$2"
  if [ "$KEEP_EXPORT_STAGE" != "1" ]; then
    rm -rf "$stage_dir"
    rmdir "$OUT/_export" 2>/dev/null || true
  fi
  ARTIFACTS+=("$out_file")
}

bake_q4mid () {
  local src="$1" tag="$2"
  local baked="$OUT/_export/${tag}_baked"
  local out_file="Bonsai-2.5-27B-DSpine-${tag}-q4mid-gs-ninfer-v3.ninfer"
  echo "=== bake: $src -> $baked ==="
  rm -rf "$baked"
  "$PY" "$TERNARY_DIR/lsq_qat.py" --src "$src" --dst "$baked"
  "$PY" "$TRAIN_DIR/04_validate_export.py" \
    --ninfer-tools "$NINFER_TOOLS" --dspine-dir "$baked"
  LSQ_SCALES="$baked/lsq_scales.safetensors" PYTHONPATH="$NINFER_TOOLS" "$PY" -m tools.convert \
    --model "$baked" \
    --recipe dspine_q8 \
    --override "$TERNARY_DIR/dspine_lsq_q4mid_override.py" \
    --device cpu \
    --out "$OUT/$out_file"
  _finish_export_stage "$baked" "$out_file"
}

q8_from_master () {
  local src="$1" tag="$2"
  local strip="$OUT/_export/${tag}_strip"
  local out_file="Bonsai-2.5-27B-DSpine-${tag}-q8-ninfer-v3.ninfer"
  echo "=== strip _lsq_* (Q8 from master weights): $src -> $strip ==="
  rm -rf "$strip"
  "$PY" "$TERNARY_DIR/lsq_qat.py" --src "$src" --dst "$strip" --strip-only
  "$PY" "$TRAIN_DIR/04_validate_export.py" --ninfer-tools "$NINFER_TOOLS" --dspine-dir "$strip"
  PYTHONPATH="$NINFER_TOOLS" "$PY" -m tools.convert \
    --model "$strip" \
    --recipe dspine_q8 \
    --device cpu \
    --out "$OUT/$out_file"
  _finish_export_stage "$strip" "$out_file"
}

ARTIFACTS=()
echo "=== [3/3] exporting $OUT/final ==="
bake_q4mid "$OUT/final" "$LABEL"
q8_from_master "$OUT/final" "$LABEL"
if fresh "$OUT/best_qat/model.safetensors"; then
  # Intentional convention: fresh best_qat exports Q4 only to save disk/time;
  # the independent Q8 control is exported from final/.
  echo "=== exporting fresh $OUT/best_qat (Q4 only by convention; Q8 control comes from final/) ==="
  bake_q4mid "$OUT/best_qat" "${LABEL}-bestqat"
else
  echo "=== best_qat absent or stale; not exported ==="
fi

( cd "$OUT" && sha256sum "${ARTIFACTS[@]}" > "${LABEL}_SHA256SUMS" && cat "${LABEL}_SHA256SUMS" )
echo "=== DONE ==="

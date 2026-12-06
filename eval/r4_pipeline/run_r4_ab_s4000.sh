#!/usr/bin/env bash
# Round 4 S4000 A/B short-run launcher (100 opt steps each, warm-started from bt64_final).
# Aligned with run_5l_lsq.sh (bt64_final baseline) + R4 strict invariants:
#   - Portable $WORK / $DSPINE_TERNARY_DIR / $DSPINE_R4_TRAINER + upfront SHA-256 self-check
#   - Identical loss hyperparams across Arm A and Arm B: --align-warmup-ratio 0.0 --rep-prob 0.0
#   - 2-step single-card gate with --longest-first, finite loss/ce/cov check, non-finite scale rejection, and cleanup of _gate
#   - Fresh $OUT check, dynamic checkpoint tag verification, real reload (_lsq_ready + 15 rho) & bake_lsq_export verification
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${WORK:-/root/autodl-tmp/dspine_work}"
PY="${PY:-$WORK/venv/bin/python3}"
R4_DIR="${R4_DIR:-$SCRIPT_DIR}"
export DSPINE_TERNARY_DIR="${DSPINE_TERNARY_DIR:-$WORK/ternary_teacher}"
export DSPINE_R4_TRAINER="${DSPINE_R4_TRAINER:-$R4_DIR/03_train_dspine_r4.py}"
PACKED_TEACHER="${PACKED_TEACHER:-$WORK/models/ternary_teacher_packed}"
INIT="${INIT:-$WORK/models/bt64_final}"
OUT_ROOT="${OUT_ROOT:-$WORK/outputs/bonsai25_dspine_r4_ab}"

STEPS="${STEPS:-100}"
SAVE_EVERY="${SAVE_EVERY:-50}"
LR="${LR:-3e-5}"
LSQ_ALPHA_LR="${LSQ_ALPHA_LR:-2e-3}"
LSQ_WARMUP_RATIO="${LSQ_WARMUP_RATIO:-0.05}"
NUM_ANCHORS="${NUM_ANCHORS:-64}"
VOCAB_CHUNK="${VOCAB_CHUNK:-12}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
TEACHER_ROW_CHUNK="${TEACHER_ROW_CHUNK:-0}"
ALLOW_EXISTING_OUT="${ALLOW_EXISTING_OUT:-0}"
KEEP_GATE_CKPT="${KEEP_GATE_CKPT:-0}"
KEEP_VERIFY_BAKE="${KEEP_VERIFY_BAKE:-0}"

export DSPINE_GDN_CHUNK="${DSPINE_GDN_CHUNK:-32}"
export PYTORCH_MUSA_ALLOC_CONF="${PYTORCH_MUSA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1

echo "=== [0/3] Verify entry wrapper, paths, and red-line SHA-256 ==="
"$PY" "$R4_DIR/06_train_r4_ternary_lsq.py" --self-check
BACKEND="$("$PY" -c "import sys; sys.path.insert(0, '$DSPINE_TERNARY_DIR'); import musa_compat as mc; print(mc.setup_accelerator(verbose=False))")"
echo "=== Accelerator backend: $BACKEND ==="

verify_lsq_ckpt () {
  local CKPT_DIR="$1"
  local DO_BAKE="$2"
  local BAKE_TMP="$3"
  "$PY" - "$CKPT_DIR" "$DSPINE_TERNARY_DIR" "$DSPINE_R4_TRAINER" "$DO_BAKE" "$BAKE_TMP" <<'PYEOF'
import importlib.util, json, pathlib, shutil, sys
import torch
from safetensors.torch import load_file

ckpt_dir = pathlib.Path(sys.argv[1])
ternary_dir = sys.argv[2]
r4_trainer = sys.argv[3]
do_bake = sys.argv[4] == "1"
bake_tmp = pathlib.Path(sys.argv[5])

assert (ckpt_dir / "model.safetensors").is_file(), f"missing {ckpt_dir}/model.safetensors"
assert (ckpt_dir / "config.json").is_file(), f"missing {ckpt_dir}/config.json"

sys.path.insert(0, ternary_dir)
import lsq_qat as lq

spec = importlib.util.spec_from_file_location("r4_reload_chk", r4_trainer)
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)
lq.install(trainer, lq.LsqConfig(verbose=False))

cfg = json.loads((ckpt_dir / "config.json").read_text())
sd = load_file(str(ckpt_dir / "model.safetensors"))
for k, v in sd.items():
    if v.is_floating_point():
        assert torch.isfinite(v).all(), f"{ckpt_dir}: non-finite tensor {k}"

draft = trainer.DSpineTrainModel(cfg)
res = draft.load_state_dict(sd, strict=False)
assert not res.missing_keys and not res.unexpected_keys, f"reload mismatch: {res}"

n_layers = int(cfg["num_hidden_layers"])
readies = [int(draft.layers[i].mlp._lsq_ready.item()) for i in range(n_layers)]
assert all(r == 1 for r in readies), f"LSQ not ready: {readies}"
alphas = [p for _, p in draft.named_parameters() if getattr(p, "_lsq_alpha", False)]
assert len(alphas) == 3 * n_layers, f"expected {3 * n_layers} alpha groups, got {len(alphas)}"
assert all(torch.isfinite(a).all() for a in alphas), "non-finite alpha scale"
print(f"[CKPT_OK] {ckpt_dir.name}: layers={n_layers}, ready={readies}, alphas={len(alphas)}, all finite")

if do_bake:
    if bake_tmp.exists():
        shutil.rmtree(bake_tmp)
    stats = lq.bake_lsq_export(ckpt_dir, bake_tmp)
    print(f"[BAKE_OK] {ckpt_dir.name} -> {stats}")
PYEOF
}

verify_gate_logs () {
  local GATE_LOG="$1"
  local GATE_PROG="$2"
  local BACKEND_NAME="$3"
  "$PY" - "$GATE_LOG" "$GATE_PROG" "$BACKEND_NAME" <<'PYEOF'
import json, math, pathlib, re, sys

log_txt = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
prog = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))
backend = sys.argv[3]

assert prog.get("main_steps") == 2 and prog.get("alpha_steps") == 2, f"gate steps mismatch: {prog}"
assert "WARNING: non-finite scale" not in log_txt, "gate logged non-finite LSQ scale warning!"
if backend == "musa":
    assert "GDN chunk_size -> 32" in log_txt, "MUSA gate missing GDN chunk_size -> 32 confirmation!"

step_matches = re.findall(r"step=(\d+)/\d+\s+loss=(\S+)\s+ce=(\S+)\s+cov=(\S+)", log_txt)
by_step = {}
for st, l_s, c_s, v_s in step_matches:
    st_i = int(st)
    vals = [float(l_s), float(c_s), float(v_s)]
    assert all(math.isfinite(x) for x in vals), f"non-finite metric at step {st_i}: {vals}"
    by_step[st_i] = vals
assert 1 in by_step and 2 in by_step, f"missing step 1/2 logs in gate: {by_step}"

vols = [json.loads(line.split("[R4_VOLUME] ", 1)[1]) for line in log_txt.splitlines() if "[R4_VOLUME] " in line]
assert [v["opt_step"] for v in vols] == [1, 2], f"unexpected [R4_VOLUME] steps: {vols}"
for v in vols:
    for dom, d in v["by_domain"].items():
        assert d["starts"] > 0 and d["positions"] == 15 * d["starts"], f"bad R4_VOLUME: {dom}={d}"

print(f"[GATE_OK] step1={by_step[1]} step2={by_step[2]} prog={prog}")
PYEOF
}

run_arm () {
  local ARM="$1"
  local DATA="$2"
  local OUT="$OUT_ROOT/$ARM"
  if [ -d "$OUT" ] && [ "$ALLOW_EXISTING_OUT" != "1" ]; then
    if ls "$OUT"/step_* "$OUT"/final >/dev/null 2>&1; then
      echo "ERROR: $OUT already contains checkpoints (set ALLOW_EXISTING_OUT=1 or use a fresh OUT_ROOT)." >&2
      exit 1
    fi
  fi
  mkdir -p "$OUT"

  local DISK_AVAIL_GB
  DISK_AVAIL_GB="$(df -BG --output=avail "$OUT" 2>/dev/null | tail -n 1 | tr -dc '0-9' || echo 999)"
  if [ "${DISK_AVAIL_GB:-999}" -lt 24 ]; then
    echo "ERROR: low disk on $OUT (${DISK_AVAIL_GB}GiB free < 24GiB required for gate + checkpoints)." >&2
    exit 1
  fi

  local COMMON_ARGS=(
    --teacher-dir "$PACKED_TEACHER"
    --teacher-row-chunk "$TEACHER_ROW_CHUNK"
    --dspine-init "$INIT"
    --data "$DATA"
    --max-seq-len 4096
    --vocab-chunk-size "$VOCAB_CHUNK"
    --num-anchors "$NUM_ANCHORS"
    --asst-anchor-frac 1.0
    --grad-accum "$GRAD_ACCUM"
    --lr "$LR"
    --warmup-ratio "$LSQ_WARMUP_RATIO"
    --align-warmup-ratio 0.0
    --rep-prob 0.0
    --spec-auf-floor 0.45
    --topk-kl-weight 0.25
    --topk-kl-k 20
    --qat-mlp
    --qat-start-ratio 0
    --eval-every 0
    --val-samples 0
    --grad-ckpt
    --seed 20261205
  )

  echo "=== [$ARM] 2-step gate (--longest-first) ==="
  rm -rf "$OUT/_gate" "$OUT/_gate_lsq_progress.json"
  LSQ_QAT_START=0 LSQ_TOTAL_STEPS=2 LSQ_WARMUP_RATIO="$LSQ_WARMUP_RATIO" \
    LSQ_ALPHA_LR="$LSQ_ALPHA_LR" LSQ_ALPHA_STEPS=2 \
    LSQ_PROGRESS_FILE="$OUT/_gate_lsq_progress.json" \
    "$PY" -u "$R4_DIR/06_train_r4_ternary_lsq.py" \
      "${COMMON_ARGS[@]}" \
      --out-dir "$OUT/_gate" \
      --epochs 1 \
      --save-every 0 \
      --longest-first \
      --max-opt-steps 2 2>&1 | tee "$OUT/gate.log"

  verify_gate_logs "$OUT/gate.log" "$OUT/_gate_lsq_progress.json" "$BACKEND"
  verify_lsq_ckpt "$OUT/_gate/final" 0 "$OUT/_gate/_verify_bake"
  if [ "$KEEP_GATE_CKPT" != "1" ]; then
    rm -rf "$OUT/_gate"
    echo "=== [$ARM] cleaned temporary gate checkpoints ==="
  fi

  echo "=== [$ARM] ${STEPS}-step A/B run ==="
  rm -f "$OUT/lsq_progress.json"
  LSQ_QAT_START=0 LSQ_TOTAL_STEPS="$STEPS" LSQ_WARMUP_RATIO="$LSQ_WARMUP_RATIO" \
    LSQ_ALPHA_LR="$LSQ_ALPHA_LR" LSQ_ALPHA_STEPS="$STEPS" \
    LSQ_PROGRESS_FILE="$OUT/lsq_progress.json" \
    "$PY" -u "$R4_DIR/06_train_r4_ternary_lsq.py" \
      "${COMMON_ARGS[@]}" \
      --out-dir "$OUT" \
      --epochs 2 \
      --save-every "$SAVE_EVERY" \
      --max-opt-steps "$STEPS" 2>&1 | tee "$OUT/train.log"

  echo "=== [$ARM] verify progress, [R4_VOLUME], reload, and bake_lsq_export ==="
  "$PY" - "$OUT" "$STEPS" "$SAVE_EVERY" <<'PYEOF'
import collections, json, pathlib, sys
out = pathlib.Path(sys.argv[1])
steps = int(sys.argv[2])
save_every = int(sys.argv[3])
prog = json.loads((out / "lsq_progress.json").read_text())
assert prog["main_steps"] == steps and prog["alpha_steps"] == steps, f"incomplete: {prog}"
tot_starts = collections.Counter()
tot_pos = collections.Counter()
n_vol = 0
for line in (out / "train.log").read_text(encoding="utf-8", errors="replace").splitlines():
    if "[R4_VOLUME] " in line:
        n_vol += 1
        d = json.loads(line.split("[R4_VOLUME] ", 1)[1])
        for dom, vals in d["by_domain"].items():
            tot_starts[dom] += vals["starts"]
            tot_pos[dom] += vals["positions"]
assert n_vol == steps, f"expected {steps} [R4_VOLUME] lines, got {n_vol}"
all_s = sum(tot_starts.values())
shares = {dom: round(tot_starts[dom] * 100.0 / max(1, all_s), 2) for dom in sorted(tot_starts)}
print(f"[VOLUME_SUMMARY] steps={n_vol} total_starts={all_s} total_pos={sum(tot_pos.values())} shares={shares}")
PYEOF

  local TAGS=()
  if [ "$SAVE_EVERY" -gt 0 ]; then
    local S="$SAVE_EVERY"
    while [ "$S" -le "$STEPS" ]; do
      TAGS+=("step_${S}")
      S=$(( S + SAVE_EVERY ))
    done
  fi
  TAGS+=("final")
  for TAG in "${TAGS[@]}"; do
    local DO_BAKE=0
    [ "$TAG" = "final" ] && DO_BAKE=1
    verify_lsq_ckpt "$OUT/$TAG" "$DO_BAKE" "$OUT/_verify_bake"
  done
  if [ "$KEEP_VERIFY_BAKE" != "1" ]; then
    rm -rf "$OUT/_verify_bake"
  fi
  echo "=== [$ARM] ALL_CHECKS_PASSED ==="
}

run_arm arm_a "$R4_DIR/mixes/arm_a_r3_replay.jsonl.gz"
run_arm arm_b "$R4_DIR/mixes/arm_b_r4_balanced.jsonl.gz"

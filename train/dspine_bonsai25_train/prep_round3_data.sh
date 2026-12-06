#!/usr/bin/env bash
# Generate local Round 3 T=1.0 on-policy rollouts on .102 (r2-q4mid-gs via :9998)
# and assemble train_mix_r3.jsonl.gz at max_tokens=4096 with zero benchmark leakage.
set -euo pipefail

PY="${HOME}/eval/venv312/bin/python"
SCRIPTS="${HOME}/Documents/devin-workspace/dspine_bonsai25_train"
SCRATCH="${HOME}/.gemini/antigravity/brain/3ff25c8b-dcc2-45d6-9020-eaa1f3125829/scratch"

PB_TASKS="${PB_TASKS:-2000}"
SWE_TASKS="${SWE_TASKS:-900}"

echo "=== [1/3] Generating on-policy SWE tool-call trajectories (T=1.0, max=$SWE_TASKS) ==="
"$PY" -u "$SCRIPTS/07_gen_round3_onpolicy.py" \
  --mode swe_onpolicy \
  --max-tasks "$SWE_TASKS" \
  --swe-prefixes-per-row 2 \
  --max-tokens 1024 \
  --out "$SCRATCH/onpolicy_r3_swe.jsonl"

echo "=== [2/3] Generating long Open-PerfectBlend on-policy trajectories (T=1.0, max=$PB_TASKS, max_tokens=3584) ==="
"$PY" -u "$SCRIPTS/07_gen_round3_onpolicy.py" \
  --mode pb_long \
  --max-tasks "$PB_TASKS" \
  --max-tokens 3584 \
  --out "$SCRATCH/onpolicy_r3_pb.jsonl"

echo "=== [3/3] Packing train_mix_r3.jsonl.gz (max_tokens=4096, min_general>=450 with per-kind overrides, zero-leakage) ==="
"$PY" -u "$SCRIPTS/08_build_round3_data.py" \
  --onpolicy \
    "$SCRATCH/onpolicy_train.jsonl" \
    "$SCRATCH/onpolicy_perfectblend.jsonl" \
    "$SCRATCH/onpolicy_r3_pb.jsonl" \
  --swe-onpolicy "$SCRATCH/onpolicy_r3_swe.jsonl" \
  --swe "$SCRATCH/swe600.jsonl" \
  --out "$SCRATCH/train_mix_r3.jsonl.gz" \
  --max-tokens 4096 \
  --min-general-tokens 450 \
  --min-general-tokens-per-kind pb3_math=250 pb3_autoif=300 pb3_ultrafeedback=300 \
  --max-per-prompt 3 \
  --windows-per-swe 2 \
  --swe-ratio-cap 0.65

ls -lh "$SCRATCH/onpolicy_r3_swe.jsonl" "$SCRATCH/onpolicy_r3_pb.jsonl" "$SCRATCH/train_mix_r3.jsonl.gz" "$SCRATCH/train_mix_r3.jsonl" "$SCRATCH/train_mix_r3.jsonl.manifest.json"
echo "=== Round 3 data preparation complete: $(date) ==="

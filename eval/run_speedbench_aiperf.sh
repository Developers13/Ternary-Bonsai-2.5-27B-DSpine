#!/usr/bin/env bash
# Run NVIDIA AIPerf against SPEED-Bench prepared JSONL on .102 (:9998 or :5802).
set -euo pipefail

AIPERF="${HOME}/eval/venv312/bin/aiperf"
TOK="${HOME}/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
SPLIT="${1:-qualitative_s60}"
CONC="${2:-1}"
BASE_URL="${BASE_URL:-http://127.0.0.1:9998}"
MODEL="${MODEL:-bonsai-27b}"
MAX_TOKENS="${MAX_TOKENS:-1024}"
OUT_DIR="${OUT_DIR:-${HOME}/eval/out_speedbench/${SPLIT}_c${CONC}}"

WARMUP="${WARMUP:-1}"

case "$SPLIT" in
  qualitative|qualitative_s*)   DTYPE="speed_bench_qualitative" ;;
  throughput_1k*)               DTYPE="speed_bench_throughput_1k" ;;
  throughput_2k*)               DTYPE="speed_bench_throughput_2k" ;;
  throughput_8k*)               DTYPE="speed_bench_throughput_8k" ;;
  throughput_16k*)              DTYPE="speed_bench_throughput_16k" ;;
  throughput_32k*)              DTYPE="speed_bench_throughput_32k" ;;
  throughput_100k*)             DTYPE="speed_bench_throughput_100k" ;;
  *) echo "Unknown split: $SPLIT" >&2; exit 1 ;;
esac

INPUT_FILE="${HOME}/eval/SPEED-Bench/prepared/${SPLIT}.jsonl"
[ -f "$INPUT_FILE" ] || { echo "Missing $INPUT_FILE" >&2; exit 1; }

AUTH_ARGS=()
if [ "$BASE_URL" = "http://127.0.0.1:9998" ] || [ "$BASE_URL" = "http://localhost:9998" ]; then
  KEY=$(grep -m1 "Authorization: Bearer" ${HOME}/eval/swe-traces/run_draft_sweep.sh | sed 's/.*Authorization: Bearer \([^"]*\).*/\1/')
  [ -n "$KEY" ] && AUTH_ARGS=(--api-key "$KEY")
fi

mkdir -p "$OUT_DIR"
EXTRA_JSON=$(printf '{"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0.0,"presence_penalty":0.0,"max_tokens":%d}' "$MAX_TOKENS")

"$AIPERF" profile \
  --model "$MODEL" \
  --url "$BASE_URL" \
  --endpoint-type chat \
  --streaming \
  --tokenizer "$TOK" \
  --use-server-token-count \
  --custom-dataset-type "$DTYPE" \
  --input-file "$INPUT_FILE" \
  --concurrency "$CONC" \
  --warmup-request-count "$WARMUP" \
  --extra-inputs "$EXTRA_JSON" \
  --output-artifact-dir "$OUT_DIR" \
  --ui-type simple \
  "${AUTH_ARGS[@]}"

"$AIPERF" speed-bench-report "$OUT_DIR" --output "$OUT_DIR/speed_bench_report.csv" --metric throughput

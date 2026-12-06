#!/usr/bin/env bash
# Draft-token sweep on the Bonsai 2.5 artifact. Historical refbench `accept`
# prompts (prose/code/reason/ru/list) with production sampling; thinking is OFF
# for all kinds except `reason` (ON, budget 8192). Fresh output dir v2 so the
# interrupted first attempt's logs remain untouched.
#
# The production container is stopped for the duration (12 GB card = one model)
# and restored at the end by hitting :9998, which makes llama-swap re-launch
# bonsai-27b via the current wrapper (draft 3).
set -uo pipefail

TOK=${HOME}/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0/tokenizer.json
BENCH=${HOME}/eval/swe-traces/bench_sweep.py
ROOT=${HOME}/eval/swe-traces/out_draft_sweep2
NAME=bonsai-27b-bench
PORT=5802

mkdir -p "$ROOT"
exec > >(tee "$ROOT/driver.log") 2>&1

echo "=== stop production container to free VRAM ==="
docker rm -f bonsai-27b >/dev/null 2>&1 || true
sleep 2

for D in 1 2 3 5; do
    echo
    echo "======== draft = $D ========"
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    MIN_P=0.0 CTX=116000 SPEC=mtp DRAFT="$D" BUDGET=8192 \
        bash ${HOME}/bin/ninfer-25.sh "$PORT" "$NAME" \
        >"$ROOT/serve_d$D.log" 2>&1 &
    SRV=$!

    # wait for readiness
    ok=0
    for i in $(seq 1 40); do
        sleep 2
        # direct ninfer /v1/models has status.args before status.value,
        # so parse JSON instead of matching a literal prefix.
        if curl -s --max-time 5 "http://127.0.0.1:$PORT/v1/models" | \
           python3 -c 'import sys,json; d=json.load(sys.stdin); sys.exit(0 if d["data"][0]["status"]["value"]=="loaded" else 1)' \
           2>/dev/null; then
            ok=1
            break
        fi
        if ! kill -0 $SRV 2>/dev/null; then
            echo "server exited early; log tail:"
            tail -20 "$ROOT/serve_d$D.log"
            break
        fi
    done
    if [ "$ok" -ne 1 ]; then
        echo "draft $D: server not ready, skipping"
    else
        echo "draft $D: ready"
        python3 -u "$BENCH" \
            --base-url "http://127.0.0.1:$PORT/v1" \
            --model bonsai2.5-27b \
            --draft "$D" \
            --out "$ROOT/d$D" \
            --max-tokens 1024
    fi

    docker rm -f "$NAME" >/dev/null 2>&1 || true
    kill $SRV 2>/dev/null || true
    wait $SRV 2>/dev/null || true
    sleep 2
done

echo
echo "=== restore production via :9998 ==="
docker rm -f "$NAME" >/dev/null 2>&1 || true
sleep 3
for i in $(seq 1 8); do
    curl -s --max-time 120 http://127.0.0.1:9998/v1/chat/completions \
        -H "Content-Type: application/json" \
        -H "Authorization: Bearer ${BONSAI_API_KEY:-REDACTED_API_KEY}" \
        -d '{"model":"bonsai-27b","messages":[{"role":"user","content":"hi"}],"max_tokens":16}' \
        | head -c 200
    echo
    if docker ps --format '{{.Names}}' | grep -qx bonsai-27b; then
        echo "production restored"
        break
    fi
    sleep 5
done

echo "=== final state ==="
docker ps --format '{{.Names}} {{.Status}} {{.Ports}}'
nvidia-smi --query-gpu=memory.used --format=csv,noheader
echo "=== sweep done ==="

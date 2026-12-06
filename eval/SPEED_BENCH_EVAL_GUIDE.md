# `.102` Bonsai 2.5 DSpine 速度与投机评测指南（Agent 必读）

> **适用环境**：`<USER>@<EVAL_HOST>`（RTX 4070 12 GB，Ubuntu 26.04.1，Docker 镜像 `ghcr.1ms.run/iamwavecut/ninfer-all:cuda13.4`）
> **评测 Python 环境**：`~/eval/venv312/bin/python`（含 `aiperf` CLI：`~/eval/venv312/bin/aiperf`）
> **生产对照口径**：`CTX=116000`、`kv-dtype=rk4v4-e8`、`--spec dspine --draft-tokens 7 --adaptive-mtp`、`temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0`、`default-thinking-budget=8192`

---

## 1. 硬性操作纪律（跑任何评测前必看）

1. **12 GB 显存单模型互斥**：RTX 4070 12 GB 无法同时加载两个 27B 实例（116K 上下文约占 `10.6 GiB`）。
   - 启动 `:5802` 评测容器（`bonsai-eval`）前**必须先停止生产容器 `bonsai-27b`**，并跑 `nvidia-smi` 确认无其他占显存进程（例如 `ForgeMiner`）。
   - 评测完成后**必须停掉 `bonsai-eval` 并恢复生产容器**（执行 `~/bin/ninfer-bonsai-27b-prod.sh`，或带 Bearer token 请求 `http://127.0.0.1:9998/v1/models` 触发 `llama-swap` 拉起）。
2. **禁止硬编码凭据**：若需访问 `:9998`（`llama-swap`），从 `/etc/llama-swap/config/config.yaml` 或 `~/eval/swe-traces/run_draft_sweep.sh` 读取 `Authorization: Bearer ...`，不要把 token 写进新报告或新脚本。
3. **采样口径必须完全一致**：所有对比实验一律使用生产采样参数（`T=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0`），不能和早期的 `greedy` 或 `min_p=0.05` 口径混比。
4. **Q8 vs Q4 的 `--adaptive-mtp` 差异**：Q4 混合精度（`q4mid-gs`、`1.61 GiB`）在 `116K` 下约留 `1.21 GiB` 空闲显存，**可开启 `--adaptive-mtp`**；5 层 Q8（`2.27 GiB`）显存不足，需设 `ADAPTIVE_MTP=0` 去掉 `--adaptive-mtp`。
5. **多轮与噪声控制**：单次 5 题 `bench_sweep.py` 的单格噪声可达 `~13 pp`，**绝不能用单轮 `bench_sweep` 下结论**；SWE 未见探针需跑 **3 轮均值**，综合吞吐以 `SPEED-Bench qualitative_s60` 为主裁决。

---

## 2. 评测套件总览

| 评测维度 | 工具 / 脚本 | 数据集 / 样本 | 关键指标 |
|---|---|---|---|
| **全场景综合吞吐（主裁决）** | `~/eval/run_speedbench_aiperf.sh`（NVIDIA AIPerf） | `SPEED-Bench/prepared/qualitative_s60.jsonl`（58 对话 / 80 请求，覆盖 10 类） | `Output Token Throughput (tok/s)`、`Active Decode Throughput`、`ITL (ms)`、`TTFT` |
| **长上下文分段吞吐** | `~/eval/run_speedbench_aiperf.sh` | `throughput_{1k,2k,8k,8k_s20,16k,32k,32k_s10,100k}.jsonl` | 不同输入长度下的 Prefill / Decode / E2E 吞吐 |
| **SWE 工具调用探针（3 轮均值）** | `~/eval/swe-traces/probe_unseen.py`（封装：`~/eval/probe_repeat.sh`） | `~/eval/swe-traces/eval_tool_probes_unseen.json`（6 条未见 SWE 探针） | 3 轮平均 `acceptance`、平均 `decode_tps`、`<tool_call>` / `n_tool_calls` |
| **5 类输出形态单项探测** | `~/eval/swe-traces/bench_sweep.py` | 内置 5 题：`prose`、`code`、`reason`、`ru`、`list` | 每类 `decode_tps`、`acceptance`、`tokens_per_round`（注意需多轮看趋势） |

---

## 3. 一键全流程脚本（推荐入口）

### 3.1 SPEED-Bench + 5 类单项探测（`run_5l_eval.sh`）
适用于快速对比单个 `.ninfer` 草稿模型并自动恢复生产：
```bash
# 用法: bash ~/eval/run_5l_eval.sh <相对 ~/ninfer-dspine/ 的模型路径> <标签>
bash ~/eval/run_5l_eval.sh 5l_lsq_20261204/gdn32/q4mid.ninfer gdn32_q4mid
```
脚本会自动执行：停 `bonsai-27b` → 用 `:5802` 拉起待测草稿 → 跑 `SPEED-Bench qualitative_s60`（并发 1）→ 跑 `bench_sweep.py`（5 题 `prose/code/reason/ru/list`）→ 停容器并用 `~/bin/ninfer-bonsai-27b-prod.sh` 恢复生产。输出保存在 `~/eval/5l_lsq_2026-12-04/`。

### 3.2 完整 3 项（SWE 探针 + SPEED-Bench + `bench_sweep`：`run_r3_eval.sh`）
```bash
# MODE: FULL (默认: probes + speedbench + bench_sweep) | QUICK (probes + bench_sweep) | SWE (仅 bench_sweep)
bash ~/eval/run_r3_eval.sh Bonsai-2.5-27B-DSpine-r3-qat-q4mid-gs-ninfer-v3.ninfer r3_qat_q4mid_gs FULL
# Q8 草稿模型显存不够开 adaptive-mtp，需加 ADAPTIVE_MTP=0：
ADAPTIVE_MTP=0 bash ~/eval/run_r3_eval.sh Bonsai-2.5-27B-DSpine-r3-q8-ninfer-v3.ninfer r3_q8 FULL
```
⚠️ 注意：`run_r3_eval.sh` 结束后会停掉 `bonsai-eval`，**不会自动恢复生产**，跑完请手动执行恢复生产命令或通过 `~/bin/ninfer-bonsai-27b-prod.sh` 拉起。

---

## 4. 分项手动用法与细节说明

### 4.1 使用 NVIDIA AIPerf 跑 SPEED-Bench

**预处理好的数据集**（`~/eval/SPEED-Bench/prepared/`，由 `~/eval/prepare_speedbench_jsonl.py` 从 parquet 过滤占位符生成）：
- `qualitative_s60.jsonl`：**58 条对话 / 80 请求**，10 类均衡抽样（`coding: 6, humanities: 6, math: 6, multilingual: 6, qa: 6, rag: 6, reasoning: 4, roleplay: 6, stem: 6, writing: 6`）—— **日常 A/B 对比首选**。
- `qualitative.jsonl`：全量 **386 条对话**（`coding: 70, qa: 80, writing: 80, rag: 63, multilingual: 47, math: 18, roleplay: 10, humanities: 8, stem: 6, reasoning: 4`）。
- 长上下文吞吐：`throughput_1k.jsonl` (893)、`throughput_2k.jsonl` (897)、`throughput_8k.jsonl` (800 / `throughput_8k_s20.jsonl` 20 条)、`throughput_32k.jsonl` (840 / `throughput_32k_s10.jsonl` 10 条)、`throughput_100k.jsonl` (228)。

**运行命令**（以直连 `:5802` 为例）：
```bash
BASE_URL="http://127.0.0.1:5802" \
MODEL="bonsai-27b" \
OUT_DIR="~/eval/my_eval/qualitative_s60" \
MAX_TOKENS=1024 \
WARMUP=1 \
bash ~/eval/run_speedbench_aiperf.sh qualitative_s60 1
```
- 第 1 参数为 split 名（映射 `--custom-dataset-type`：如 `qualitative_s60` → `speed_bench_qualitative`，`throughput_32k_s10` → `speed_bench_throughput_32k`）。
- 第 2 参数为并发数 `CONC`（单卡 12 GB 评测默认 `1`）。
- 若指向 `:9998`（`llama-swap`），脚本会自动从 `~/eval/swe-traces/run_draft_sweep.sh` 提取 Bearer token。
- 使用的 tokenizer 为本地缓存：`~/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0`。

**如何读输出产物**（在 `$OUT_DIR/` 下）：
- `speed_bench_report.csv`：`aiperf speed-bench-report` 汇总的端到端吞吐（`Output Token Throughput (tokens/sec)`，如 `107.57`）。
- `profile_export_console.txt`：完整控制台报表，重点核对：
  - `Effective Decode Throughput` / `Active Decode Throughput`（`avg / p50 / p90`）
  - `Inter Token Latency (ms)`（ITL `avg / p50`）
  - `Time to First Token (ms)`（TTFT）
  - `Request Error Rate (%)`（必须为 `0.00`）
  - `Usage Completion Tokens` / `Usage Reasoning Tokens` / `Conversations Ended on Truncation`（注意：若输出长度显著变短导致 `Output Token Throughput` 虚高，需同时对照 `Active Decode`、`ITL` 和 `Output Sequence Length`！）。
- `profile_export.jsonl` / `profile_export_aiperf.json` / `inputs.json`：逐请求明细，可用于按 `category` 分组统计。

---

### 4.2 运行 5 类单项速度探测（`prose` / `code` / `reason` / `ru` / `list`）

脚本：`~/eval/swe-traces/bench_sweep.py`
```bash
~/eval/venv312/bin/python ~/eval/swe-traces/bench_sweep.py \
  --base-url http://127.0.0.1:5802 \
  --model bonsai-27b \
  --draft 7 \
  --max-tokens 1024 \
  --out ~/eval/my_eval/bench_sweep
```
**内置 5 类 Prompt 口径与 thinking 开关**：
- `prose`（英文长文 ~600 词）：`enable_thinking=False`
- `code`（带单元测试的线程安全 TTL LRU Cache）：`enable_thinking=False`
- `reason`（相向火车应用题逐步推理与验算）：**`enable_thinking=True`**
- `ru`（俄语 500 词解释投机解码）：`enable_thinking=False`
- `list`（40 个厨房用品及一句话描述）：`enable_thinking=False`

每次请求均会注入随机 8 位十六进制 nonce（`[xxxxxxxx]`）防止服务端 prefix cache 复用，结果追加写入 `$OUT/accept.jsonl`，字段包括 `decode_tps`、`acceptance`、`tokens_per_round`、`prefill_tps`、`completion_tokens`、`reasoning_tokens`、`finish`。
> 详细读法参考：`~/eval/swe-traces/out_draft_sweep2/REPORT-draft-sweep.md`。因每次仅测 5 条且为 `T=1.0` 采样，存在较高单题方差，须多轮观察或以 `SPEED-Bench qualitative_s60` 佐证。

---

### 4.3 运行 SWE 工具调用探针（6 条未见探针，建议 3 轮均值）

- 探针数据：`~/eval/swe-traces/eval_tool_probes_unseen.json`，共 **6 条**未见轨迹切片：
  `unseen_claudecode_0`、`unseen_claudecode_1`、`unseen_openhands_0`、`unseen_openhands_1`、`unseen_ms_scale_res0_0`、`unseen_ms_scale_res0_1`。
- 评测脚本：`~/eval/swe-traces/probe_unseen.py`（自动把 Anthropic `input_schema` 工具格式转为 OpenAI `function` 格式，开启 `enable_thinking=True`，`max_tokens=512`）。

**单轮运行**：
```bash
~/eval/venv312/bin/python ~/eval/swe-traces/probe_unseen.py \
  my_label http://127.0.0.1:5802 \
  --probes ~/eval/swe-traces/eval_tool_probes_unseen.json \
  --out-dir ~/eval/my_eval/probes \
  --model bonsai-27b
```
**一键 3 轮重复（推荐）**：
```bash
bash ~/eval/probe_repeat.sh <相对 ~/ninfer-dspine/ 的模型文件> <标签> 3
```
输出关注：每轮 `AVG <label>_rep{1,2,3}: n=6 tps=... acc=...` 的 3 轮均值，以及各探针 `has_tool_call_tag` / `n_tool_calls` 是否正常触发工具调用。

---

## 5. 标准容器启动与生产恢复模板

**启动 `:5802` 评测容器（手动）**：
```bash
docker rm -f bonsai-eval bonsai-27b >/dev/null 2>&1 || true
sleep 2
docker run -d --name bonsai-eval --init --rm \
  --device=/dev/nvidia0 --device=/dev/nvidiactl \
  --device=/dev/nvidia-uvm --device=/dev/nvidia-uvm-tools \
  -v /usr/lib/x86_64-linux-gnu/libcuda.so.1:/usr/lib/x86_64-linux-gnu/libcuda.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1:/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1:ro \
  -v /usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.1:/usr/lib/x86_64-linux-gnu/libnvidia-ptxjitcompiler.so.1:ro \
  -v /usr/bin/nvidia-smi:/usr/bin/nvidia-smi:ro \
  -v ~/ninfer25:/models/v25:ro \
  -v ~/ninfer-dspine:/models/dspine:ro \
  -v ~/ninfer/host.ini:/etc/ninfer-host.ini:ro \
  -v ~/ninfer25/ninfer-25.ini:/etc/ninfer-25.ini:ro \
  -p 5802:8080 -e NINFER_IMAGE_ARCH=multi \
  ghcr.1ms.run/iamwavecut/ninfer-all:cuda13.4 serve \
    --config /opt/ninfer/configs/bonsai2-27b-12gb.ini \
    --config /etc/ninfer-host.ini --config /etc/ninfer-25.ini \
    --model-id bonsai-27b --kv-dtype rk4v4-e8 \
    --spec dspine --draft-model "/models/dspine/<DRAFT_FILE>" --draft-tokens 7 --adaptive-mtp \
    --max-context 116000 --kv-capacity 116000 \
    --host-kv-mib 2048 --host-state-slots 2 --device-state-slots 0 \
    --default-thinking-budget 8192 \
    --temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 \
    --reasoning-loop conclude
```
等待日志出现 `engine ready`，并记录 `free` 显存余量。

**恢复生产容器**：
```bash
docker stop -t 15 bonsai-eval >/dev/null 2>&1 || true
setsid bash ~/bin/ninfer-bonsai-27b-prod.sh > /tmp/prod_restore.log 2>&1 < /dev/null &
```

---

## 6. 最终评测数据汇总与报告格式规范（对齐 `~/hf_release_bonsai25_dspine/README.md`）

每次完成新草稿模型的完整评测后，整理输出与汇报数据时**必须对齐 `~/hf_release_bonsai25_dspine/README.md` 的指标口径与表格结构**，确保历史模型、基线与新候选之间可直接横向对比。

### 6.1 口径对齐与自动提取脚本（重要）

> [!IMPORTANT]
> **区分 AIPerf 两个相似字段（切勿混用同一列）：**
> - `output_token_throughput_per_user`（单请求输出吞吐，含 `avg / p50 / p90`）：这是 `hf_release_bonsai25_dspine/README.md` 中 **Active Decode Mean (`tok/s/user`)** 以及 **10 类分项 Active Decode** 的真实统计口径（如 `r2_q4mid_gs` 为 `123.69`、`gdn32` 为 `126.93`）。
> - `active_decode_throughput_per_user`（新版 AIPerf 额外输出，微秒级 chunk 窗口瞬时吞吐，含极端高值与 `0`）：在 `gdn32` 上为 `112.19`、`r2_q4mid_gs` 上为 `108.70`。若要引用它，必须单独标注 `AIPerf Chunk Active Decode`，**禁止**与旧表中的 `124.40 / 123.69` 混排在同一列。

将 `<SPEED_DIR>` 替换为实际 `aiperf` 输出目录（如 `~/eval/5l_lsq_2026-12-04/gdn32_q4mid_speedbench`），运行下面已验证的 Python 脚本一次提取全部 SPEED-Bench 汇报指标与 10 分类明细：

```bash
python3 - <<'PY' ~/eval/5l_lsq_2026-12-04/gdn32_q4mid_speedbench
import json, sys
from collections import defaultdict
from pathlib import Path

d = Path(sys.argv[1])
a = json.loads((d / "profile_export_aiperf.json").read_text(encoding="utf-8"))
cats = defaultdict(list)
for line in (d / "profile_export.jsonl").open(encoding="utf-8"):
    rec = json.loads(line)
    m = rec.get("metadata", {})
    if m.get("benchmark_phase") == "profiling":
        cats[m.get("source_kind", "unknown")].append(rec.get("metrics", {}))

u, f_u, itl = a["output_token_throughput_per_user"], a["full_response_output_token_throughput_per_user"], a["inter_token_latency"]
print(f"Wall={a['benchmark_duration']['avg']:.2f}s | Client={a['output_token_throughput']['avg']:.2f} tok/s")
print(f"ActiveDecode(out_u) avg/p50/p90 = {u['avg']:.2f} / {u['p50']:.2f} / {u['p90']:.2f}")
print(f"FullRespDecode avg = {f_u['avg']:.2f} | ITL avg/p50 = {itl['avg']:.2f} / {itl['p50']:.2f} ms")
if "active_decode_throughput_per_user" in a:
    ad = a["active_decode_throughput_per_user"]
    print(f"ChunkActiveDecode avg/p50/p90 = {ad['avg']:.2f} / {ad['p50']:.2f} / {ad['p90']:.2f}")
order = ["math", "humanities", "multilingual", "qa", "stem", "roleplay", "writing", "rag", "reasoning", "coding"]
for k in order:
    vals = [x["output_token_throughput_per_user"]["value"] for x in cats.get(k, []) if "output_token_throughput_per_user" in x]
    print(f"  {k:13s} (n={len(vals):2d}): {sum(vals)/len(vals):.1f}" if vals else f"  {k:13s}: -")
PY
```

### 6.2 各指标文件来源映射

| 汇报指标 | 来源文件 / 日志字段 |
|---|---|
| `Total Wall Time (s)` | `profile_export_aiperf.json` → `benchmark_duration.avg` |
| `Client Throughput (tok/s)` | `speed_bench_report.csv` (`Overall`) 或 `profile_export_aiperf.json` → `output_token_throughput.avg` |
| `Active Decode avg / p50 / p90` | `profile_export_aiperf.json` → `output_token_throughput_per_user.{avg,p50,p90}` |
| `Full-Resp Decode Mean` | `profile_export_aiperf.json` → `full_response_output_token_throughput_per_user.avg` |
| `Inter-Token Latency mean / p50 (ms)` | `profile_export_aiperf.json` → `inter_token_latency.{avg,p50}` |
| 10 类 `Per-category Active Decode` | `profile_export.jsonl` 过滤 `metadata.benchmark_phase == "profiling"` 按 `metadata.source_kind` 对 `metrics.output_token_throughput_per_user.value` 求均值 |
| `Free VRAM at CTX=116000` / `Drafter VRAM` | `docker logs bonsai-eval 2>&1 \| grep -iE 'draft|capacity|free'` |
| `Unseen SWE (n=6)` `decode_tps` / `accept%` | `probe_repeat.sh` 3 轮汇总日志中 `probe_unseen.py` 的 `TOTAL` 行（报告 3 轮均值，可附 min–max 区间） |
| `T=0` `General (n=5)` / `Unseen SWE (n=6)` 分解 (`Decode / τ / Acc`, `ms/rnd`) | 可选消融：`bench_sweep.py --temperature 0.0`（`accept.jsonl`）与 `probe_unseen.py --temperature 0.0`；`ms/rnd ≈ 1000 * τ / decode_tps` 或日志实测轮均耗时 |

### 6.3 最终报告标准结构模板

最终整理报告需包含以下 4 个部分（字段名与单位与 `hf_release_bonsai25_dspine/README.md` 保持一致）：

1. **SPEED-Bench `qualitative_s60` 主对比表 + 10 分类分解**

```markdown
### 1. SPEED-Bench qualitative_s60 (60 conversations / 80 requests, max_tokens=1024, T=1.0, rk4v4-e8)

| Metric | Baseline (`r2-q4mid-gs`) | Candidate | Candidate vs Baseline |
|---|---:|---:|---:|
| Client Throughput (`tok/s`) | 104.30 | — | — |
| Active Decode Mean (`tok/s/user`) | 123.69 | — | — |
| Full-Resp Decode Mean (`tok/s/user`) | 123.44 | — | — |
| Inter-Token Latency mean / p50 (`ms`) | 8.61 / 8.31 | — / — | — |
| Free VRAM at `CTX=116000` (`12 GB` GPU) | 1.21 GiB | — | — |

Per-category Active Decode (`tok/s/user`, profiling phase):
- `math`: Baseline → Candidate (`±x.x%`)
- `humanities`: Baseline → Candidate (`±x.x%`)
- `multilingual`: Baseline → Candidate (`±x.x%`)
- `qa`: Baseline → Candidate (`±x.x%`)
- `stem`: Baseline → Candidate (`±x.x%`)
- `roleplay`: Baseline → Candidate (`±x.x%`)
- `writing`: Baseline → Candidate (`±x.x%`)
- `rag`: Baseline → Candidate (`±x.x%`)
- `reasoning`: Baseline → Candidate (`±x.x%`)
- `coding`: Baseline → Candidate (`±x.x%`)
```

2. **Agentic SWE Tool-Calling Probes（3 轮独立重复均值）**

```markdown
### 2. Agentic SWE Tool-Calling Probes (`d7 --adaptive-mtp`, `T=1.0`)

- **6-probe Unseen SWE set** (`claudecode`, `openhands`, `ms_scale_res0`, 3-run mean):
  - Baseline (`r2-q4mid-gs`): `221.9 tok/s` (`81.9%` accept)
  - Candidate: **`— tok/s`** (`—%` accept, runs: r1 / r2 / r3)
```

3. **跨配置 / 消融总表（以及可选 `T=0` 确定性分解）**

```markdown
### 3. SPEED-Bench qualitative_s60 & Runtime Flag Summary (`T=1.0`, `rk4v4-e8`)

| Config | Total Wall Time | Client Throughput | Active Decode avg / p50 / p90 | ITL avg / p50 | `coding` / `reasoning` / `math` / `rag` | Unseen SWE (`n=6`, T=1.0) |
|---|---:|---:|---:|---|---|---:|
| `r2-q4mid-gs` `d7 --adaptive-mtp` | 501.54 s | 104.30 | 123.69 / 120.28 / 164.52 | 8.61 / 8.31 ms | 122.6 / 117.6 / 166.3 / 162.0 | 221.9 (`81.9%`) |
| Candidate `d7 --adaptive-mtp` | — s | — | — / — / — | — / — ms | — / — / — / — | — (`—%`) |
```

*(若同时测了 `T=0` 确定性量化/权重保真度消融，补一张与 `README.md` §2 同结构的表：`Variant | Drafter VRAM (free @116K) | General (n=5) Decode / τ / Acc | General ms/rnd | Unseen SWE (n=6) Decode / τ / Acc | SWE ms/rnd`。）*

4. **结论要点、复现命令与产物校验**
- **Key Findings**：总结核心结论（吞吐与 ITL 改善、重点分类涨跌、SWE `n=6` 采样随机性说明、是否存在异常）。
- **Usage (`ninfer-serve`)**：列出完整可复现启动命令与参数（**不要写入 Bearer Token**）。
- **Artifacts & SHA256**：列出候选模型文件路径、`ls -lh` 大小与 `sha256sum`。

---

## 7. 已验证参考基线（`.102`, `rk4v4-e8`, `d7 --adaptive-mtp`, `CTX=116000`, `T=1.0`）

下表已统一按 `output_token_throughput_per_user` 对齐为 `README.md` 同口径 `Active Decode`：

| 草稿模型 | Unseen SWE (3轮均值) | Client / Wall Time | Active Decode avg / p50 / p90 | ITL avg / p50 | `coding` / `reasoning` / `math` / `rag` |
|---|---:|---:|---:|---|---|
| `Bonsai-2.5-27B-DSpine-r2-q4mid-gs-ninfer-v3.ninfer`（现生产） | `221.9` (`81.9%`) | `104.30` / `501.54 s` | `123.69 / 120.28 / 164.52` | `8.61 / 8.31 ms` | `122.6 / 117.6 / 166.3 / 162.0` |
| `Bonsai-2.5-27B-DSpine-r3-q4mid-gs-ninfer-v3.ninfer` | `222.3` (`81.8%`) | `106.24` / `474.49 s` | `123.05 / 114.98 / 166.66` | `8.57 / 8.70 ms` | `118.5 / 113.0 / 159.3 / 155.0` |
| `Bonsai-2.5-27B-DSpine-r3-qat-q4mid-gs-ninfer-v3.ninfer` | **`234.8`** (**`87.5%`**) | `104.49` / `488.11 s` | `122.03 / 116.89 / 170.32` | `8.71 / 8.56 ms` | `124.6 / **122.6** / **167.9** / 149.0` |
| `5l_lsq_20261204/gdn32/q4mid.ninfer`（12-04 新测，待补探针） | *待补测* | **`107.57`** / `493.02 s` | **`126.93`** / `121.87` / **`177.48`** | **`8.41`** / `8.21 ms` | `128.2 / 117.9 / 167.6 / **169.8**` |
| `5l_lsq_20261204/bt64/q4mid.ninfer`（12-04 新测，待补探针） | *待补测* | `106.72` / `499.03 s` | `125.78` / **`123.54`** / `171.90` | `8.46` / **`8.09 ms`** | **`131.0`** / `117.8` / `166.8` / `165.7` |

*(注：旧单次对照 `r2-q4mid-gs` 另有一轮历史记录为 `Wall=477.01s, Client=105.28, ActiveDecode=124.40/121.85`；在 `11-29` 同机同脚本复测中为 `104.30 / 123.69`。`ChunkActiveDecode` 口径：`r2_q4mid_gs=108.70`, `gdn32=112.19`, `bt64=111.37`。)*


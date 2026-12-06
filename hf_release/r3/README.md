---
license: apache-2.0
language:
  - en
  - zh
  - ru
pipeline_tag: text-generation
inference: false
library_name: ninfer
base_model:
  - tencent/Qwen3.8-27B-DSpine-b16
  - prism-ml/Ternary-Bonsai-2.5-27B-GGUF
base_model_relation: quantized
datasets:
  - mlabonne/open-perfectblend
tags:
  - ninfer
  - dspine
  - speculative-decoding
  - draft-model
  - ternary
  - bonsai
  - qwen3.8
  - agentic
---

# 🌲 Ternary-Bonsai-2.5-27B DSpine Speculative Drafters (NInfer v3)

> 🎉 **Update (2026-12-06): Round 3 (`r3-q4mid`) is live and now the recommended default!**
> This release packs a 5-layer DSpine trained at `max_seq_len=4096` using Spec-AUF loss truncation, Top-20 KL distillation, and 600 steps of LSQ QAT (per-row group-64 learnable scales across all 15 MLP projections) against the ternary teacher (`lsq_r3_600_gdn32`). Earlier Round 2 checkpoints are still available below if you need them.

These are speculative-decoding DSpine draft models fine-tuned specifically for **PrismML Ternary Bonsai 2.5 27B** (`PTQ1_0`), packaged as ready-to-run [NInfer-all](https://github.com/iamwavecut/ninfer-all) **v3** (`.ninfer`) files.

### 💡 Why build a dedicated drafter?

Because Ternary Bonsai 2.5 27B uses `1.75` bpw ternary weights in a blockwise Hadamard basis, its internal activations drift noticeably from dense `Qwen/Qwen3.8-27B`. If you drop in `tencent/Qwen3.8-27B-DSpine-b16` zero-shot, acceptance on general text falls to `12.9–19.0%`—and the Q8 drafter eats `2.27 GiB` of VRAM, leaving too little headroom to run `--adaptive-mtp` alongside a `116K` KV cache on 12 GB GPUs.

By distilling directly onto Bonsai 2.5 27B at `4K` context with LSQ QAT and a selective Q4/Q8 mixed-quant layout (`q4mid`), you get **`116K` context + `--adaptive-mtp` comfortably on a 12 GB card (like an RTX 4070)** along with some serious speedups:

- 🚀 **+7.5% overall decode throughput** vs. Bonsai 2.5's built-in MTP3 on 60-conversation `SPEED-Bench` (`107.57` vs `100.04 tok/s`), including **+10.0% on coding**
- ⚡ **`228.09 tok/s`** on 3-probe SWE tool calling with `--draft-tokens 7` (**+58.3%** over MTP3's `144.1 tok/s`)—or push it to **`268.88 tok/s` (+86.6% vs. MTP3)** with `--draft-tokens 11 --adaptive-mtp`
- 📏 **`111.10 tok/s` (`3.593 tok/round`)** sustained even past **`100K+` context**

## 🎬 Real-Time Demo (1× Speed on RTX 4070 12 GB)

Here's an unedited, real-time 1× screen recording running on a single **12 GB RTX 4070** (`Ternary-Bonsai-2.5-27B-PTQ1_0` + `DSpine`, `--kv-dtype rk4v4-e8 --draft-tokens 7 --adaptive-mtp`, `CTX=116000`). It cranks out **5,481 tokens in 35s (`154.63 tok/s`)**, peaking at **`157.7 tok/s`** during reasoning and Python coding *(recorded with Round 2 `r2-q4mid`)*.

<video controls muted loop playsinline width="100%" src="https://huggingface.co/Developers13/Ternary-Bonsai-2.5-27B-DSpine-NInfer-v3/resolve/main/assets/demo_4070.mp4"></video>

*(If the embedded player doesn't load, grab the direct file here: [assets/demo_4070.mp4](./assets/demo_4070.mp4))*

## 📦 Included Files

| File | Disk Size | Runtime Weight VRAM | Quantization Layout | SHA256 |
|---|---:|---:|---|---|
| ⭐ **`Bonsai-2.5-27B-DSpine-r3-q4mid-ninfer-v3.ninfer`** *(Recommended)* | 1.61 GiB | **1.61 GiB** | **Round 3 (`lsq_r3_600_gdn32`)**: 5L LSQ QAT + baked grouped-search scales; `/mlp/{gate,up,down}` → `q4_g64_fp16`; `/feature_projection`, `/attention/query (+2)`, `/attention/output` → `q8_g32_fp16`; norms/bridges → `bf16` | `ddbeada83947d4429bfce9b37f8c1125a96bb9b74bb4fee36ea30c98325e5784` |
| `Bonsai-2.5-27B-DSpine-r2-q4mid-ninfer-v3.ninfer` | 1.61 GiB | 1.61 GiB | Round 2 `grouped_absmax` Q4/Q8 split (`q4_g64_fp16` MLP, `q8_g32_fp16` attn/proj, `bf16` bridges) | `e9e67177bd0bde1e81399d0dc366d2d2b27a975093681ee685c109a848515da0` |
| `Bonsai-2.5-27B-DSpine-r2-q4-ninfer-v3.ninfer` | 1.49 GiB | 1.49 GiB | Round 2: `/feature_projection`, `/attention/output`, `/mlp/{gate,up,down}` → `q4_g64_fp16`; `/attention/query (+2)` → `q8_g32_fp16`; `bridge/*` → `bf16` | `e4122589f90664a8ec808439efdd4790d3631b704109ba4fa560de4bc0543d07` |
| `Bonsai-2.5-27B-DSpine-r2-q8-ninfer-v3.ninfer` | 2.27 GiB | 2.27 GiB | Round 2 stock `dspine_q8` (`q8_g32_fp16` + `bf16` bridges) — best suited for `>=16 GB` GPUs | `903858fa4f83a35e11fe5bc12d8e33650fd4b6d670005b1b3bb7d559433d2503` |

Double-check your downloads with:

```bash
sha256sum -c SHA256SUMS
```

## 📊 Benchmarks

Everything below was measured on a single **12 GB RTX 4070** running `Ternary-Bonsai-2.5-27B-PTQ1_0` at `CTX=116000` (`116,032` tokens), `kv-dtype=rk4v4-e8`, `--draft-tokens 7 --adaptive-mtp` (unless marked `--draft-tokens 11` or `T=0.0`), with `temperature=1.0`, `top_p=0.95`, `top_k=20`, and `min_p=0.0`.

### 1. `SPEED-Bench qualitative_s60` (58 conversations / 80 profiling requests, `max_tokens=1024`)

| Metric | Built-in MTP3 (`d3`) | Round 2 `r2-q4` | Round 2 `r2-q4mid` | **Round 3 `r3-q4mid` (LSQ)** | **R3 vs. MTP3** |
|---|---:|---:|---:|---:|---:|
| Client Throughput (`tok/s`) | 100.04 | 101.40 | 104.11 | **107.57** | **+7.5%** |
| Active Decode Mean (`tok/s/user`) | 118.21 | 120.23 | 123.37 | **126.93** (`p50 121.87`, `p90 177.48`) | **+7.4%** |
| Full-Resp Decode Mean (`tok/s/user`) | 117.75 | 119.93 | 123.03 | **126.65** | **+7.6%** |
| Inter-Token Latency mean / p50 (`ms`) | 9.00 / 8.84 | 8.85 / 8.93 | 8.64 / 8.69 | **8.41 / 8.21** | **-6.6%** |
| Total Wall Time (`s`) | 517.64 | — | 505.21 | **493.02** | **-4.8%** |
| Free VRAM at `CTX=116000` (`12 GB` GPU) | 1.33 GiB (R1 Q4 eq.) | 1.33 GiB | 1.21 GiB | **1.21 GiB** | — |

**Per-category breakdown** (`output_token_throughput_per_user`, `tok/s/user` during profiling; MTP3 → R2 `r2-q4mid` → **R3 `r3-q4mid`**):

- `math`: `145.8` → `166.3` → **`167.6`** (**+15.0%** vs. MTP3)
- `qa`: `105.7` → `111.3` → **`116.8`** (**+10.5%** vs. MTP3)
- `coding`: `116.5` → `112.3` → **`128.2`** (**+10.0%** vs. MTP3, **+14.2%** vs. `r2-q4mid`)
- `rag`: `157.2` → `158.6` → **`169.8`** (**+8.0%** vs. MTP3)
- `humanities`: `86.3` → `95.4` → **`93.2`** (**+8.0%** vs. MTP3)
- `stem`: `97.8` → `102.2` → **`103.4`** (**+5.7%** vs. MTP3)
- `roleplay`: `90.7` → `93.1` → **`95.4`** (**+5.2%** vs. MTP3)
- `writing`: `110.0` → `111.1` → **`114.4`** (**+4.0%** vs. MTP3)
- `multilingual`: `128.3` → `135.7` → **`130.2`** (**+1.5%** vs. MTP3)
- `reasoning`: `118.4` → `116.1` → **`117.9`** (`-0.4%` vs. MTP3)

### 2. Agentic SWE Tool-Calling Probes (`T=1.0`, `enable_thinking=true`)

This is where DSpine really shines. On repetitive, structured tool calls, throughput jumps dramatically:

- **3-probe SWE set** (`probe_tools.py`, native `<tool_call>`):
  - Built-in **MTP3 (`d3`)**: `144.1 tok/s` (`82.2%` accept)
  - **DSpine R2 `r2-q4mid` (`d7 --adaptive-mtp`)**: `212.30 tok/s` (`79.6%` accept, `+47%` vs. MTP3)
  - **DSpine R3 `r3-q4mid` (`d7 --adaptive-mtp`, 3-run mean, 9 calls)**: **`228.09 tok/s` (`85.93%` accept, +58.3% vs. MTP3; runs: `216.06 / 228.54 / 239.68`)**
  - **DSpine R3 `r3-q4mid` (`d11 --adaptive-mtp`, 3-run mean, 9 calls)**: **`268.88 tok/s` (`79.36%` accept, +86.6% vs. MTP3, +17.9% vs. `d7`; runs: `248.78 / 273.72 / 284.13`, single-probe peak `321.73 tok/s`)**
- **6-probe Unseen SWE set** (`claudecode`, `openhands`, `ms_scale_res0`):
  - **DSpine R2 `r2-q4`**: `222.40 tok/s` (`79.6%` accept)
  - **DSpine R2 `r2-q4mid`**: `213.22 tok/s` (`77.2%` accept)
  - **DSpine R2 `r2-q4mid-gs`** (3-run mean): `221.9 tok/s` (`81.9%` accept)
  - **DSpine R3 `r3-q4mid` (`d7 --adaptive-mtp`, 3-run mean, 18 calls)**: **`223.27 tok/s` (`82.87%` accept; runs: `220.63 / 218.49 / 230.68`)**
  - **DSpine R3 `r3-q4mid` (`d11 --adaptive-mtp`, 3-run mean, 18 calls)**: **`260.17 tok/s` (`73.55%` accept, +16.5% vs. `d7`; runs: `264.15 / 246.42 / 269.94`, single-probe peak `316.10 tok/s`)**

### 3. Greedy (`T=0.0`) Breakdown: `τ` vs. Per-Round Cost (`d7 --adaptive-mtp`, `rk4v4-e8`)

| Variant | Drafter VRAM (`free @116K`) | General (`n=5`) Decode / `τ` / Acc | General `ms/rnd` | Unseen SWE (`n=6`) Decode / `τ` / Acc | SWE `ms/rnd` |
|---|---:|---|---:|---|---:|
| `r2-q4mid` (`absmax`) | 1.61 GiB (`1.21 GiB`) | 112.73 / 3.158 / 37.83% | 27.70 ms | 223.85 / 7.060 / 82.70% | 31.26 ms |
| `r2-q4mid-gs` (`grouped_search`, internal) | 1.61 GiB (`1.21 GiB`) | **116.57** / **3.260** / **40.99%** | 27.58 ms | 221.71 / 6.829 / 83.63% | **30.53 ms** |
| `r2-q8` (`CTX=64K` upper bound) | 2.27 GiB (`1.39 GiB @64K`) | 110.65 / 3.274 / 38.39% | 29.29 ms | 209.57 / 6.765 / 80.99% | 32.00 ms |
| **`r3-q4mid` (5L LSQ QAT)** | 1.61 GiB (`1.21 GiB`) | 112.40 / 3.147 / 39.59% | **27.46 ms** | **228.95** / **8.017** / **86.20%** | 34.73 ms |

Under deterministic greedy decoding (`T=0.0`), **`r3-q4mid`** pushes Unseen SWE mean `τ` all the way to **`8.017` tokens/round** (`+0.96–1.19` over Round 2, `86.20%` acceptance), hitting `58.35%` (`τ=4.971`, `170.27 tok/s`) on `code` and `50.22%` (`τ=4.452`, `152.14 tok/s`) on `reason`.

### 4. Round 3 Multi-Domain & Long-Context Checks (`T=1.0`, `max_tokens=1024`)

- **Frozen 6-domain `dev_eval` (`n=190`)**:
  - `agent` (`n=40`): `acc=0.8366`, `tpr=7.325`, **`226.79 tok/s`**
  - `math` (`n=35`): `acc=0.4623`, `tpr=4.068`, **`149.27 tok/s`**
  - `reasoning` (`n=35`): `acc=0.4214`, `tpr=3.544`, **`127.24 tok/s`**
  - `code` (`n=35`): `acc=0.4085`, `tpr=3.507`, **`123.72 tok/s`**
  - `writing` (`n=30`): `acc=0.3186`, `tpr=2.563`, **`94.67 tok/s`**
  - `roleplay` (`n=15`): `acc=0.2929`, `tpr=2.189`, **`76.33 tok/s`**
- **Frozen `SPEED-Bench` Long-Context (`8K–100K`, `max_tokens=1024`, deterministic nonce)**:
  - `throughput_8k` (`n=6`, avg `8,511` tok): `acc=0.3821`, `tpr=2.657`, **`96.19 tok/s`** (`prefill 1552.2 tok/s`)
  - `throughput_16k` (`n=6`, avg `17,148` tok): `acc=0.4014`, `tpr=2.968`, **`108.37 tok/s`** (`prefill 1517.8 tok/s`)
  - `throughput_32k` (`n=6`, avg `33,425` tok): `acc=0.4209`, `tpr=2.634`, **`94.17 tok/s`** (`prefill 1439.5 tok/s`)
  - `throughput_100k` (`n=5`, avg `106,660` tok): `acc=0.4836`, **`tpr=3.593`**, **`111.10 tok/s`** (`prefill 1147.2 tok/s`)

### 5. Tuning Draft Length: `--draft-tokens 7` vs. `11` (`--adaptive-mtp`, `CTX=116000`)

When `--adaptive-mtp` is turned on, `--draft-tokens` acts as a baseline budget that scales dynamically based on how confident the drafter is. Bumping it from `7` to `11` lets the controller stretch up to `22.00` drafts/round (`22.25` tok/round, single-item peak **`318.08 tok/s`**) on predictable SWE and agent workflows, while automatically dialing back on higher-entropy code (`6.82` dr/rnd) and reasoning (`6.44` dr/rnd). All pairs below use identical seeds on `r3-q4mid` at `CTX=116,032`, `rk4v4-e8`, `T=1.0`:

| Benchmark (`CTX=116032`, `rk4v4-e8`) | `--draft-tokens 7 --adaptive-mtp` | `--draft-tokens 11 --adaptive-mtp` | Delta / Paired 95% CI |
|---|---:|---:|---|
| `dev_eval agent` (`n=40`) | `226.79 tok/s` (med `227.38`), `7.325` micro tpr (`83.66%`, `7.56` dr/rnd) | **`268.11 tok/s`** (med **`275.70`**), **`10.526`** micro tpr (`74.32%`, **`12.82`** dr/rnd) | **`+41.32 tok/s` (+18.2%)**, 95% CI `[+30.39, +51.79]`, wins **`35/40`** (`+4.373` mean tpr) |
| `dev_eval code` (`n=35`) | `123.72 tok/s` (med `120.78`), `3.507` micro tpr (`40.85%`, `6.14` dr/rnd) | `123.36 tok/s` (med **`123.89`**), **`3.614`** micro tpr (`38.35%`, `6.82` dr/rnd) | `-0.36 tok/s` (-0.3%), 95% CI `[-4.40, +3.59]`, wins `17/35` |
| `dev_eval reasoning` (`n=35`) | `127.24 tok/s` (med `128.53`), `3.544` micro tpr (`42.14%`, `6.04` dr/rnd) | `124.18 tok/s` (med `124.04`), `3.566` micro tpr (`39.81%`, `6.44` dr/rnd) | `-3.06 tok/s` (-2.4%), 95% CI `[-7.02, +0.80]`, wins `15/35` |
| `3-probe SWE` (3 repeats, 9 calls) | `228.09 tok/s` (`85.93%`) | **`268.88 tok/s`** (`79.36%`, peak `321.73`) | **`+40.79 tok/s` (+17.9%)** |
| `6-probe Unseen SWE` (3 repeats, 18 calls) | `223.27 tok/s` (`82.87%`) | **`260.17 tok/s`** (`73.55%`, peak `316.10`) | **`+36.90 tok/s` (+16.5%)** |
| 12 GB RTX 4070 Free VRAM | `1.21 GiB` (`runtime 3.93 GiB`) | `1.20 GiB` (`runtime 3.94 GiB`) | `-0.01 GiB` (safe for `116K`) |

> 🎯 **Quick rule of thumb:** Stick with `--draft-tokens 7 --adaptive-mtp` for everyday mixed use. If you mostly run **SWE, agentic loops, or coding**, flip it to **`--draft-tokens 11 --adaptive-mtp`**—you'll get a **+16.5–18.2%** boost on agentic tasks, basically zero regression on general code, and it only costs `0.01 GiB` extra VRAM (still leaving **`1.20 GiB` free at `116K`**).

### 6. Why `q4mid` Beats Plain `q4` (and `q5`)

Keeping the sensitive layers in **Q8**—specifically `/feature_projection` (which maps the 5 target-layer hidden states into DSpine), `/attention/query (+2)`, and `/attention/output`—while quantizing `/mlp/{gate,up,down}` to **Q4** costs just **`0.12 GiB`** (`1.49` → `1.61 GiB`). You still keep `1.21 GiB` of free VRAM on a 12 GB RTX 4070 at `116K` context, dodge Q5's `+0.8–0.9 ms/round` unpacking penalty, and get noticeably higher acceptance across math, coding, RAG, and agentic tool calls.

## 🛠️ Quick Start (NInfer-all)

You'll need [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) (`master` with DSpine support, e.g. `ghcr.io/iamwavecut/ninfer-all:cuda13.4`) and the target model [WaveCut/Ternary-Bonsai-2.5-27B-PTQ1_0-NInfer-v3](https://huggingface.co/WaveCut/Ternary-Bonsai-2.5-27B-PTQ1_0-NInfer-v3) (or `PQ2_0`).

```bash
ninfer-serve /models/Ternary-Bonsai-2.5-27B-PTQ1_0-ninfer-v3.ninfer \
  --model-id bonsai-27b \
  --kv-dtype rk4v4-e8 \
  --spec dspine \
  --draft-model /models/Bonsai-2.5-27B-DSpine-r3-q4mid-ninfer-v3.ninfer \
  --draft-tokens 7 \
  --adaptive-mtp \
  --max-context 116000 --kv-capacity 116000 \
  --host-kv-mib 2048 --host-state-slots 2 --device-state-slots 0 \
  --default-thinking-budget 8192 \
  --temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 \
  --reasoning-loop conclude
```

💡 **Pro tip:** Doing mostly **SWE / Agent / Coding** work? Swap `--draft-tokens 7` for **`--draft-tokens 11`** (keep `--adaptive-mtp` on) to hit **`268+ tok/s`** on agentic/SWE decode with **`1.20 GiB` free VRAM** at `116K` on 12 GB cards. *(And if you're on a `>=16 GB` GPU with VRAM to spare, `Bonsai-2.5-27B-DSpine-r2-q8-ninfer-v3.ninfer` is also an option.)*

## 🧠 Training Notes

- **Target model:** `Ternary-Bonsai-2.5-27B-PTQ1_0` (`target_layer_ids = [1, 16, 31, 46, 61]`)
- **Draft architecture:** `DSpineDraftModel` initialized from `tencent/Qwen3.8-27B-DSpine-b16` (5 layers, `hidden_size=5120`, `intermediate_size=17408`, `32/8` GQA heads, `sliding_window=8192`, `code_size=1024`, `rank=512`, `block_size=16`, `2.03B` params)
- **Stage 1 — Round 3 Pre-QAT + STE (`bonsai25_dspine_r3`, `max_seq_len=4096`):**
  - 1,164 steps (2 epochs) with Spec-AUF prefix weighting (`spec_auf_floor=0.45`), Top-20 KL distillation (`weight=0.25`), `asst_anchor_frac=0.85`, `rep_prob=0.15`, and STE MLP QAT (`qat_start_ratio=0.65`).
  - Final R3 BF16/STE validation (`step=final`): `val_asst_ce=3.3437`, `val_asst_acc=0.4386`, `val_asst_accept=6.1450`, `val_cov16=0.5424` *(a solid jump over Round 2 `step=320`: `val_asst_ce=4.4890`, `val_asst_acc=0.3118`, `val_asst_accept=4.3932`, `val_cov16=0.4979`)*.
- **Stage 2 — 5-Layer LSQ-QAT Continuation (`lsq_r3_600_gdn32` → `r3-q4mid`):**
  - Resumed from the R3 checkpoint for 600 optimizer steps (`max_seq_len=4096`, `lr=3e-5`) against the packed ternary teacher (`GDN BT=32`) with learnable per-(row, group-64) LSQ log-scales (`alpha_lr=5e-3`) on all 15 MLP projections, then baked straight into `q4_g64_fp16` inside `Bonsai-2.5-27B-DSpine-r3-q4mid-ninfer-v3.ninfer`.

## 🙏 Credits & License

- **DSpine Architecture & Base Drafter:** Tencent (`tencent/Qwen3.8-27B-DSpine-b16`, Zhang et al., *"Draft in Parallel, Condition Through Depth: Adjacent Causal Injection for Speculative Decoding"*, [arXiv:2609.36173](https://arxiv.org/abs/2609.36173))
- **Target Model:** PrismML (`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`, derived from `Qwen/Qwen3.8-27B`)
- **Inference Runtime:** [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) / [Neroued/ninfer](https://github.com/Neroued/ninfer)
- **License:** Apache-2.0 (see `LICENSE`)

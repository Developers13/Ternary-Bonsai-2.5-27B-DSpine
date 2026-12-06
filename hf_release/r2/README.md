---
license: apache-2.0
base_model:
  - tencent/Qwen3.8-27B-DSpine-b16
  - prism-ml/Ternary-Bonsai-2.5-27B-GGUF
base_model_relation: quantized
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

# Ternary-Bonsai-2.5-27B DSpine Speculative Drafters (NInfer v3)

> **Status:** Round 2 checkpoints are production-ready on 12 GB+ GPUs. **Round 3 is actively in development** (`max_seq_len=4096`, Spec-AUF loss truncation, expanded `T=1.0` on-policy SWE + general data, and MLP QAT).

Speculative-decoding DSpine drafters fine-tuned specifically against **PrismML Ternary Bonsai 2.5 27B** (`PTQ1_0`), converted into [NInfer-all](https://github.com/iamwavecut/ninfer-all) **v3** artifacts (`.ninfer`).

Because Ternary Bonsai 2.5 27B (`1.75` bpw ternary weights in a blockwise Hadamard basis) has activation distribution shift relative to dense `Qwen/Qwen3.8-27B`, loading `tencent/Qwen3.8-27B-DSpine-b16` zero-shot drops acceptance on general text (`12.9–19.0%`) and requires `2.27 GiB` (Q8) of drafter VRAM—too large to enable `--adaptive-mtp` alongside a `116K` KV cache on 12 GB GPUs.

Distilling from `tencent/Qwen3.8-27B-DSpine-b16` onto unpacked Bonsai 2.5 27B across on-policy generations + SWE tool-calling trajectories, followed by selective Q4/Q8 mixed quantization (`q4mid`), unlocks **`116K` context + `--adaptive-mtp` on 12 GB cards (RTX 4070)** with **+4.4% overall decode speedup** over Bonsai 2.5's built-in MTP3 on 60-prompt `SPEED-Bench` and **`212.3 tok/s` (+47% over MTP3's `144.1 tok/s`)** on SWE tool-call probes.

---

## Demo (Real-Time 1× on RTX 4070 12 GB)

Real-time 1× screen recording on a single **12 GB RTX 4070** (`Ternary-Bonsai-2.5-27B-PTQ1_0` + `DSpine r2-q4mid`, `--kv-dtype rk4v4-e8 --draft-tokens 7 --adaptive-mtp`, `CTX=116000`): **5,481 tokens generated in 35s (`154.63 tok/s`)**, peaking at **`157.7 tok/s`** during reasoning and Python coding.

<video controls muted loop playsinline width="100%" src="https://huggingface.co/Developers13/Ternary-Bonsai-2.5-27B-DSpine-NInfer-v3/resolve/main/assets/demo_4070.mp4"></video>

*(Fallback link: [assets/demo_4070.mp4](./assets/demo_4070.mp4))*

---

## Artifacts Included

| File | Disk Size | Runtime Weight VRAM | Quantization Layout | SHA256 |
|---|---:|---:|---|---|
| **`Bonsai-2.5-27B-DSpine-r2-q4mid-gs-ninfer-v3.ninfer`** *(Recommended)* | 1.7 GiB | **1.61 GiB** | Same Q4/Q8 split as `q4mid`, upgraded with `grouped_search(negative_scales=True)` across all projections | `4fcfb1e36d528407fc5232db506a0f718a04a4a52f74bbe549413506b65ab55f` |
| `Bonsai-2.5-27B-DSpine-r2-q4mid-ninfer-v3.ninfer` | 1.7 GiB | 1.61 GiB | `/mlp/{gate,up,down}` → `q4_g64_fp16`; `/feature_projection`, `/attention/query (+2)`, `/attention/output` → `q8_g32_fp16`; `bridge/*` → `bf16` (`grouped_absmax`) | `e9e67177bd0bde1e81399d0dc366d2d2b27a975093681ee685c109a848515da0` |
| `Bonsai-2.5-27B-DSpine-r2-q4-ninfer-v3.ninfer` | 1.5 GiB | 1.49 GiB | `/feature_projection`, `/attention/output`, `/mlp/{gate,up,down}` → `q4_g64_fp16`; `/attention/query (+2)` → `q8_g32_fp16`; `bridge/*` → `bf16` | `e4122589f90664a8ec808439efdd4790d3631b704109ba4fa560de4bc0543d07` |
| `Bonsai-2.5-27B-DSpine-r2-q8-ninfer-v3.ninfer` | 2.3 GiB | 2.27 GiB | Stock `dspine_q8` (`q8_g32_fp16` + `bf16` bridges) — for `>=16 GB` GPUs | `903858fa4f83a35e11fe5bc12d8e33650fd4b6d670005b1b3bb7d559433d2503` |

Verify integrity after download:

```bash
sha256sum -c SHA256SUMS
```

---

## Benchmarks (RTX 4070 12 GB, Target `Ternary-Bonsai-2.5-27B-PTQ1_0`)

All measurements below run `CTX=116000`, `kv-dtype=rk4v4-e8` (or `rk4v4` where noted), `--draft-tokens 7 --adaptive-mtp`, `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`.

### 1. `SPEED-Bench qualitative_s60` (60 conversations / 78–80 requests, `max_tokens=1024`)

| Metric | Built-in MTP3 / R1 Q4 | Round 2 `r2-q4` | **Round 2 `r2-q4mid`** | `r2-q4mid` vs R1 Q4 |
|---|---:|---:|---:|---:|
| Client Throughput (`tok/s`) | 100.04 | 101.40 | **104.11** | **+4.1%** |
| Active Decode Mean (`tok/s/user`) | 118.21 | 120.23 | **123.37** | **+4.4%** |
| Full-Resp Decode Mean (`tok/s/user`) | 117.75 | 119.93 | **123.03** | **+4.5%** |
| Inter-Token Latency mean / p50 (`ms`) | 9.00 / 8.84 | 8.85 / 8.93 | **8.64 / 8.69** | **-4.0%** |
| Free VRAM at `CTX=116000` (`12 GB` GPU) | 1.33 GiB (R1 Q4) | 1.33 GiB | **1.21 GiB** | `-0.12 GiB` |

Per-category Active Decode (`tok/s/user`, profiling phase):
- `math`: `145.8` → **`166.3`** (`+14.1%`)
- `humanities`: `86.3` → **`95.4`** (`+10.6%`)
- `multilingual`: `128.3` → **`135.7`** (`+5.7%`)
- `qa`: `105.7` → **`111.3`** (`+5.3%`)
- `stem`: `97.8` → **`102.2`** (`+4.5%`)
- `roleplay`: `90.7` → **`93.1`** (`+2.7%`)
- `writing`: `110.0` → **`111.1`** (`+1.1%`)
- `rag`: `157.2` → **`158.6`** (`+0.9%`)
- `reasoning`: `118.4` vs `116.1` (`-1.9%`)
- `coding`: `116.5` vs `112.3` (`-3.6%`)

### 2. Agentic SWE Tool-Calling Probes

- **3-probe SWE set** (`probe_tools.py`, native `<tool_call>` with `enable_thinking=true`):
  - Built-in **MTP3 (`d3`)**: `144.1 tok/s` (`82.2%` accept)
  - **DSpine R2 `r2-q4mid` (`d7 --adaptive-mtp`)**: **`212.30 tok/s`** (`79.6%` accept, **+47%** vs MTP3)
- **6-probe Unseen SWE set** (`claudecode`, `openhands`, `ms_scale_res0`, 1-shot `T=1.0`):
  - **DSpine R2 `r2-q4` (`d7 --adaptive-mtp`)**: **`222.40 tok/s`** (`79.6%` accept)
  - **DSpine R2 `r2-q4mid` (`d7 --adaptive-mtp`)**: **`213.22 tok/s`** (`77.2%` accept)

### 3. Why `q4mid` Beats Plain `q4`

Keeping `/feature_projection` (which maps the 5 target-layer hidden states into DSpine), `/attention/query (+2)`, and `/attention/output` in **Q8** while quantizing only `/mlp/{gate,up,down}` to **Q4** adds just **`0.12 GiB`** (`1.49 GiB` → `1.61 GiB`), preserves `1.21 GiB` free VRAM on a 12 GB RTX 4070 at `116K` context, and significantly improves speculative acceptance on math, humanities, multilingual, and agentic tool trajectories.

---

## Quantization Fidelity, Unpacking Overhead & Runtime Ablations (`r2-q4mid-gs`)

Because speculative verification is lossless with respect to the target model, `ninfer-perplexity` does not vary across drafters. Instead, we decompose drafter quantization trade-offs into **weight reconstruction SNR**, **deterministic `T=0` `τ` (accepted tokens/round) vs `ms/round`**, and **60-conversation `SPEED-Bench` (`T=1.0`)**.

### 1. Weight Reconstruction Fidelity (Layer 0 MLP vs BF16 Checkpoint)

| Quantization | `gate_up` (`34816×5120`) rel L2 / SNR | `down` (`5120×17408`) rel L2 / SNR |
|---|---:|---:|
| `Q4` (`grouped_absmax`, `q4_g64_fp16`) | 10.974% / 19.19 dB | 11.247% / 18.98 dB |
| **`Q4` (`grouped_search`, `negative_scales=True`)** | **9.140% / 20.78 dB** | **9.367% / 20.57 dB** |
| `Q5` (`grouped_search`, `q5_g64_fp16`) | 4.605% / 26.74 dB | 4.727% / 26.51 dB |
| `Q8` (`grouped_absmax`, `q8_g32_fp16`) | 0.544% / 45.29 dB | 0.554% / 45.14 dB |

### 2. Deterministic Greedy (`T=0`) Decomposition: `τ` vs Per-Round Cost (`d7 --adaptive-mtp`, `rk4v4-e8`)

| Variant | Drafter VRAM (`free @116K`) | General (`n=5`) Decode / `τ` / Acc | General `ms/rnd` | Unseen SWE (`n=6`) Decode / `τ` / Acc | SWE `ms/rnd` |
|---|---:|---|---:|---|---:|
| `r2-q4mid` (`absmax`) | 1.61 GiB (`1.21 GiB`) | 112.73 / 3.158 / 37.83% | 27.70 ms | **223.85** / **7.060** / 82.70% | 31.26 ms |
| **`r2-q4mid-gs`** (`grouped_search`) | 1.61 GiB (`1.21 GiB`) | **116.57** / **3.260** / **40.99%** | **27.58 ms** | 221.71 / 6.829 / **83.63%** | **30.53 ms** |
| `r2-q5mid-gs` (Q5 MLP, internal baseline) | 1.76 GiB (`1.05 GiB`) | 112.57 / 3.248 / 40.44% | 28.46 ms (`+0.88`) | 206.76 / 6.540 / 81.56% | 31.36 ms (`+0.83`) |
| `r2-q8` (`CTX=64K` upper bound) | 2.27 GiB (`1.39 GiB @64K`) | 110.65 / 3.274 / 38.39% | 29.29 ms (`+1.71`) | 209.57 / 6.765 / 80.99% | 32.00 ms (`+1.47`) |

- **Key finding (`Q4-GS` beats `Q5`)**: Upgrading `grouped_absmax` → `grouped_search(negative_scales=True)` cuts Q4 relative L2 reconstruction error by ~`17%` (`+1.59 dB` SNR) at **zero** extra VRAM and **zero** kernel overhead (`27.58 ms/rnd`), already matching `Q8`'s greedy `τ` (`3.260` vs `3.274`). In contrast, `Q5` adds `+0.83–0.88 ms/round` of 5-bit unpacking and alignment overhead without improving `τ`, making it slower than `r2-q4mid-gs`.

### 3. `r2-q4mid-gs` on `SPEED-Bench qualitative_s60` & Runtime Flag Trade-offs (`T=1.0`, `rk4v4-e8`)

| Config | Total Wall Time | Client Throughput | Active Decode avg / p50 / p90 | ITL avg / p50 | `coding` / `reasoning` / `math` / `rag` | Unseen SWE (`n=6`, T=1.0) |
|---|---:|---:|---:|---|---|---:|
| `r2-q4mid` `d7 --adaptive-mtp` | 505.21 s | 104.11 | 123.37 / 115.02 / 167.30 | 8.64 / 8.69 ms | 112.3 / 116.1 / **166.3** / 158.6 | 213.22 (`77.2%`) |
| **`r2-q4mid-gs` `d7 --adaptive-mtp`** | **477.01 s** | **105.28** | **124.40 / 121.85** / 172.14 | **8.56 / 8.21** ms | 123.5 / 119.7 / 156.4 / **166.6** | — |
| `r2-q4mid` `d7 --adaptive-mtp --full-draft-head` | — | 104.44 | 122.51 / 115.95 / **172.76** | 8.70 / 8.62 ms | **125.1** / **120.7** / 165.6 / 159.0 | 216.13 (`79.0%`) |
| `r2-q4mid` `d11 --adaptive-mtp` | — | 105.02 | 119.95 / 114.88 / 159.11 | 8.75 / 8.70 ms | 124.0 / 115.3 / 151.8 / 149.7 | **263.31** (`74.5%`) |

- **`r2-q4mid-gs` (`d7 --adaptive-mtp`)** sets a new overall record on 60 conversations: **477.01s wall time** (`-5.6%`), **105.28 tok/s** client throughput (**+5.2%** over R1 Q4), **124.40 tok/s** Active Decode (`p50 121.85`, `+6.8 tok/s` over `q4mid`), and **8.21 ms** median ITL, with `coding` jumping `+9.9%` (`112.3 → 123.5`).
- Adding **`--full-draft-head`** (248K full output head instead of the 131K proposal head) is a strong option for coding-heavy workloads (`125.1 tok/s` coding, `120.7` reasoning, `79.0%` unseen SWE acceptance); **`--draft-tokens 11 --adaptive-mtp`** maximizes pure SWE/agentic tool-calling throughput (**`263.31 tok/s`** unseen / `254.68 tok/s` seen) at a 6–9% cost on math/rag.

---

## Usage (NInfer-all)

Requires [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) (`master` with DSpine support, e.g. `ghcr.io/iamwavecut/ninfer-all:cuda13.4`) alongside [WaveCut/Ternary-Bonsai-2.5-27B-PTQ1_0-NInfer-v3](https://huggingface.co/WaveCut/Ternary-Bonsai-2.5-27B-PTQ1_0-NInfer-v3) (or `PQ2_0`).

```bash
ninfer-serve /models/Ternary-Bonsai-2.5-27B-PTQ1_0-ninfer-v3.ninfer \
  --model-id bonsai-27b \
  --kv-dtype rk4v4-e8 \
  --spec dspine \
  --draft-model /models/Bonsai-2.5-27B-DSpine-r2-q4mid-gs-ninfer-v3.ninfer \
  --draft-tokens 7 \
  --adaptive-mtp \
  --max-context 116000 --kv-capacity 116000 \
  --host-kv-mib 2048 --host-state-slots 2 --device-state-slots 0 \
  --default-thinking-budget 8192 \
  --temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 \
  --reasoning-loop conclude
```

*(If running on `>=16 GB` GPUs without tight VRAM constraints, `Bonsai-2.5-27B-DSpine-r2-q8-ninfer-v3.ninfer` can also be used with `--draft-tokens 7` or `11`.)*

---

## Training Summary

- **Target model**: `Ternary-Bonsai-2.5-27B-PTQ1_0` unpacked to BF16 (`target_layer_ids = [1, 16, 31, 46, 61]`)
- **Draft initialization**: `tencent/Qwen3.8-27B-DSpine-b16` (5 layers, `code_size=1024`, `rank=512`, `block_size=16`, `2.03B` params)
- **Objective**: SpecForge PR #1038-aligned unnormalized `pos_weights = exp(-pos / 7.0)` + `0.85` assistant-anchor sampling + layer cosine alignment
- **Round 2 Corpus (`2,865` sequences, zero-leakage filtered)**:
  - On-policy Bonsai 2.5 generations (`1,440` long/general/code/reasoning/ru/list prompts + `800` deduplicated non-math `mlabonne/open-perfectblend` prompts)
  - Tool-calling SWE agent trajectories (`<tool_call>` JSON normalization fixed for Qwen3.8 Jinja template)
- **Final Validation (`step=320` in Round 2 continuation)**: `val_asst_ce=4.4890`, `val_asst_acc=0.3118`, `val_asst_accept=4.3932`, `val_cov16=0.4979`.

---

## Credits & License

- **DSpine Architecture & Base Drafter**: Tencent (`tencent/Qwen3.8-27B-DSpine-b16`, Zhang et al., *"Draft in Parallel, Condition Through Depth: Adjacent Causal Injection for Speculative Decoding"*, [arXiv:2609.36173](https://arxiv.org/abs/2609.36173))
- **Target Model**: PrismML (`prism-ml/Ternary-Bonsai-2.5-27B-GGUF`, derived from `Qwen/Qwen3.8-27B`)
- **Inference Runtime**: [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) / [Neroued/ninfer](https://github.com/Neroued/ninfer)
- **License**: Apache-2.0 (see `LICENSE`)

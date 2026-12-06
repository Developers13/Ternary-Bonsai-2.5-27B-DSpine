# DSpine R4 Phase 5 评测报告（R3 vs Arm A vs Arm B）

- 日期：2026-12-06（CST）
- 评测机：`.102` RTX 4070 12GB，同时只跑一个服务
- 结论快照：**Arm B ≈ R3（无扩展价值）；Arm A 明显弱于 B，且 16k 长上下文退化；不扩 600 步、不做 Arm C**

## 1. 评测设置

| 项 | 值 |
|---|---|
| 服务 | ninfer docker（`ghcr.1ms.run/iamwavecut/ninfer-all:cuda13.4`），端口 5802 |
| KV / 投机 | `rk4v4-e8`，`--spec dspine --draft-tokens 7 --adaptive-mtp` |
| 上下文 | max-context / kv-capacity 116000，thinking budget 8192 |
| 采样 | T=1.0，top_p 0.95，top_k 20，min_p 0，presence_penalty 0 |
| 生成长度 | 1024 tokens（dev 的 agent 域 512） |
| 去相关 | deterministic nonce = `sha256(seed:id)[:8]` 注入首条 user 消息，seed 20261205 |
| 统计 | 每个 id 先对两轮取均值，再做 paired bootstrap（5000 次，95% CI） |

模型：

- **R3**：`5l_lsq_20261204/bt64_export/Bonsai-2.5-27B-DSpine-5l-lsq-q4mid-gs-ninfer-v3.ninfer`
- **Arm A**：`r4_ab/arm_a/Bonsai-2.5-27B-DSpine-r4-arm_a-q4mid-gs-ninfer-v3.ninfer`
- **Arm B**：`r4_ab/arm_b/Bonsai-2.5-27B-DSpine-r4-arm_b-q4mid-gs-ninfer-v3.ninfer`

套件（冻结在 `.102:~/eval/r4_pipeline/eval_frozen/`）：

- `dev_eval` n=190：agent 40、code 35、math 35、reasoning 35、roleplay 15、writing 30
- `longctx_dev` n=18：throughput_8k / 16k / 32k 各 6
- `longctx_dev_100k` n=6（本次新增）：SPEED-Bench 官方 100k split，79k–96k tokens/条

两轮交错顺序：Round 1 = R3 → A → B；Round 2 = B → A → R3。每轮均为完整 dev_eval + longctx_dev。

## 2. 两轮 dev_eval 均值

每格为 `acceptance / tokens_per_round / decode_tps`（两轮平均）。

| domain | n | R3 | Arm A | Arm B |
|---|---:|---|---|---|
| agent | 40 | 0.839 / 7.449 / 224.8 | 0.842 / 7.267 / 227.1 | 0.842 / 7.176 / 228.6 |
| code | 35 | 0.410 / 3.603 / 126.9 | 0.405 / 3.525 / 124.5 | 0.417 / 3.599 / 127.5 |
| math | 35 | 0.460 / 4.100 / 152.5 | 0.454 / 4.006 / 151.2 | 0.456 / 4.086 / 151.2 |
| reasoning | 35 | 0.412 / 3.512 / 126.6 | 0.409 / 3.622 / 128.9 | 0.414 / 3.565 / 127.4 |
| roleplay | 15 | 0.327 / 2.236 / 79.0 | 0.333 / 2.244 / 80.4 | 0.347 / 2.211 / 80.5 |
| writing | 30 | 0.340 / 2.591 / 96.5 | 0.354 / 2.550 / 96.6 | 0.343 / 2.613 / 97.8 |

## 3. 两轮 longctx_dev 均值（8k/16k/32k）

| domain | n | R3 acc/tpr/tps | Arm A acc/tpr/tps | Arm B acc/tpr/tps |
|---|---:|---|---|---|
| throughput_8k | 6 | 0.376 / 2.729 / 101.2 | 0.368 / 2.693 / 99.5 | 0.353 / 2.839 / 102.3 |
| throughput_16k | 6 | 0.439 / 3.160 / 115.3 | 0.399 / 3.019 / 107.6 | 0.448 / 3.090 / 113.1 |
| throughput_32k | 6 | 0.398 / 2.507 / 89.4 | 0.383 / 2.453 / 89.2 | 0.369 / 2.538 / 90.4 |

## 4. 配对分析（两轮均值，5000×bootstrap，95% CI）

比较方向：Δ = 后者 − 前者。`P(win)` 为单 id 胜率。

### 4.1 B − R3

| domain | metric | n | mean | 95% CI |
|---|---|---:|---:|---|
| agent | tokens_per_round | 40 | −0.312 | [−0.619, −0.004] |
| agent | decode_tps | 40 | +3.86 | [−2.23, +10.29] |
| agent | acceptance | 40 | +0.009 | [−0.017, +0.037] |
| code | tokens_per_round | 35 | +0.002 | [−0.087, +0.090] |
| math | tokens_per_round | 35 | −0.017 | [−0.118, +0.089] |
| reasoning | tokens_per_round | 35 | +0.022 | [−0.066, +0.107] |
| roleplay | tokens_per_round | 15 | +0.034 | [−0.074, +0.169] |
| writing | tokens_per_round | 30 | +0.051 | [−0.016, +0.126] |
| throughput_8k | tokens_per_round | 6 | +0.073 | [−0.101, +0.222] |
| throughput_16k | tokens_per_round | 6 | −0.095 | [−0.308, +0.104] |
| throughput_32k | tokens_per_round | 6 | +0.066 | [−0.149, +0.282] |

→ 唯一边界显著的只有 **agent tpr 小幅退步（−0.31）**；其余全部跨 0。

### 4.2 B − A

| domain | metric | n | mean | 95% CI |
|---|---|---:|---:|---|
| code | acceptance | 35 | +0.014 | [+0.001, +0.027] |
| code | tokens_per_round | 35 | +0.086 | [−0.024, +0.205] |
| reasoning | tokens_per_round | 35 | −0.064 | [−0.161, +0.034] |
| writing | tokens_per_round | 30 | +0.082 | [−0.004, +0.165] |
| throughput_8k | tokens_per_round | 6 | +0.126 | [+0.045, +0.208] |
| throughput_16k | tokens_per_round | 6 | +0.134 | [−0.086, +0.373] |
| throughput_16k | acceptance | 6 | +0.047 | [+0.031, +0.065] |
| throughput_16k | decode_tps | 6 | +5.49 | [+0.11, +12.14] |
| throughput_32k | acceptance | 6 | −0.030 | [−0.069, +0.019] |

→ B 在 code acceptance、8k tpr、16k acceptance/tps 上稳定优于 A；A 仅在 reasoning tpr 上有非显著趋势优势。

### 4.3 A − R3（摘要）

| domain | metric | mean | 95% CI |
|---|---|---:|---|
| agent | tokens_per_round | −0.267 | [−0.575, +0.060] |
| code | tokens_per_round | −0.083 | [−0.184, +0.016] |
| reasoning | tokens_per_round | +0.085 | [−0.006, +0.169] |
| throughput_16k | tokens_per_round | −0.228 | [−0.646, +0.078] |
| throughput_16k | acceptance | −0.048 | [−0.090, −0.011] |

→ A 的 16k acceptance 退化显著，是三个模型里唯一稳定的长上下文负信号。

## 5. 100k 单轮（n=5 有效）

6 条样本中 `throughput_100k_86bc68b7…` 在三个模型上均返回 HTTP 400（数据侧问题，与模型无关），有效 n=5。prompt_tokens 均值 106,660，生成长度 1024。

| 指标 | R3 | Arm A | Arm B |
|---|---:|---:|---:|
| acceptance | 0.500 | 0.501 | 0.483 |
| tokens_per_round | 3.434 | 3.429 | 3.459 |
| decode_tps | 110.33 | 107.50 | 106.68 |
| prefill_tps | 1147.3 | 1147.6 | 1148.7 |
| wall_s / req | 103.5 | 103.5 | 103.4 |

配对 Δ（n=5）：

| 对比 | tpr | decode_tps | acceptance |
|---|---|---|---|
| B − R3 | −0.141 [−0.748, +0.225] | −3.65 [−18.0, +5.0] | −0.026 [−0.095, +0.030] |
| B − A | −0.034 [−0.291, +0.180] | −0.82 [−6.6, +4.4] | −0.013 [−0.041, +0.016] |
| A − R3 | −0.107 [−0.520, +0.270] | −2.83 [−13.2, +6.3] | −0.012 [−0.072, +0.035] |

→ 100k 下三者全部持平，CI 很宽。均值上 B 的 tpr 劣势由单个 id `…4de9f36a`（R3 5.22 vs B 3.88）主导；其余 4 条互有胜负。prefill/decode 吞吐与 32k 档接近，未出现长上下文性能塌陷。

## 6. 结论与决策

1. **Arm B 相对 R3 没有净收益**：dev 六域基本持平，唯一边界显著项是 agent tpr −0.31；长上下文 8k/16k/32k/100k 全部持平。
2. **Arm A 可以放弃**：相对 B 在 code、8k、16k 处于劣势；相对 R3 在 16k acceptance 有显著退化（−0.048），且 code/agent 偏弱。
3. **第一轮观察到的 B 在 16k 的 −0.34 tpr “退化”是噪声**：两轮平均后为 −0.095 [−0.308, +0.104]。这也验证了小样本长上下文桶必须两轮交错取均值。
4. 按 guide §7：**不扩展到 600 步，不做 Arm C**。若未来仍想追 agent 一项，唯一有依据的单变量是 γ 10–12 或 spec_auf_floor，属于新一轮实验，需另行立项。

## 7. 产物位置

`.102:~/eval/r4_pipeline/eval_results/`：

- 两轮 JSONL/CSV：`{r3_bt64,arm_a_s100,arm_b_s100}[_r2]_det_{dev_eval,longctx_dev}.jsonl`
- 100k：`{r3_bt64,arm_a_s100,arm_b_s100}_det_longctx_dev_100k.jsonl` + `_summary.csv`
- 配对结果：`paired_delta.csv`（第一轮）、`paired_delta_2round.csv`（两轮合并）
- 新增套件：`eval_frozen/longctx_dev_100k.jsonl`，生成脚本 `make_100k_mix.py`

本地工作区同步：`paired_delta_2round.csv`、`eval_r4_100k.sh`、`eval_100k_chain.sh`、`make_100k_mix.py`。
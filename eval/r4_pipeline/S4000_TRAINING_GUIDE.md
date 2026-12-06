# DSpine Round 4 上卡训练指南（S4000 执行与交接手册）

> **生成日期**：2026-12-05  
> **当前阶段**：Phase 1–4 已在 `.102` 全部完成并验证；**下一步即上 MTT S4000 执行 Phase 5（Arm A vs Arm B 100 步短跑与后续决策）**。  
> **交接对象**：负责 S4000 租卡同步、100 步 A/B 训练、导出与 `.102` 配对评测的下一位 Agent / 用户。  
> **前置参考文档**（本地工作区）：
> - [dspine_round4_roadmap.md](<LOCAL_DOC>)（总路线图与数据配比规范）
> - [dspine_r4_pipeline_diff.md](<LOCAL_DOC>)（R3 → R4 全管线精确 Diff 与 SHA-256 清单）
> - [dspine_round4_training_guide.md](<LOCAL_DOC>)（实验纪律、统计判据与单变量决策表）
> - [musa_gdn_fla_guide.md](<LOCAL_DOC>)（MTT S4000 上的 GDN/FLA/SDPA 约束与排障经验）

---

## 1. 当前任务目标与基线

- **主攻目标**：提高 **`code` / `agent` / `reasoning`** 在 **`pos > 4`**（生产配置 `--draft-tokens 7` 下的 `pos 5–7`，兼顾 `pos 8–15` 诊断）的接受率与实际解码速度（tokens/round & Active Decode tok/s）；`writing` / `roleplay` 仅保留护栏配额，要求不发生显著退化。
- **热启动基线权重**：`bt64_final`（5L LSQ QAT 600 步最终权重，已含 `_lsq_ready=1` 与 15 组 `_lsq_rho_*` 尺度）。
- **实验臂设置**（同基线权重、同损失超参、仅改语料）：
  - **Arm A（旧配方对照）**：`arm_a_r3_replay.jsonl.gz`（4,719 行 / 300,676 `cap64` anchors；`agent 42.9% / general 35.7% / reasoning_math 12.4% / code 9.0%`）
  - **Arm B（R4 均衡配比）**：`arm_b_r4_balanced.jsonl.gz`（2,403 行 / 152,756 `cap64` anchors；`code 29.82% / reasoning_math 25.07% / agent 20.03% / general 15.05% / guardrail 10.02%`）
  - 前 100 个 optimizer step（800 条序列）实际监督量实测对齐：**Arm A = `50,851` anchors** vs **Arm B = `50,904` anchors**（`dead=0`）。

---

## 2. `.102` 已就绪资产清单与 SHA-256

所有文件均已放置在 `<USER>@<EVAL_HOST>`，红线文件**零修改**：

| 资产 | `.102` 绝对路径 | 体积 | 关键 SHA-256（传输后必校验） |
|---|---|---|---|
| **压缩三值 Teacher** | `~/Documents/devin-workspace/models/ternary_teacher_packed/` | `11G` | 整目录同步 |
| **热启动基线 `bt64_final`** | `~/ninfer-dspine/5l_lsq_20261204/bt64_final/` | `3.9G` | `model.safetensors`: `0dde5c7b8a6c1c33e6c7e22db47f1eb1b02ef5bebd80dc86209449828ed49b38` |
| **三值/LSQ/MUSA 库** | `~/Documents/devin-workspace/dspine_bonsai25_train/ternary_teacher/` | `760K` | `06_train_dspine_5l_ternary_lsq.py`: `e0d537a2...`<br>`lsq_qat.py`: `b64b9243...`<br>`musa_compat.py`: `2a77d880...`<br>`teacher_factory.py`: `7e0061c2...` |
| **R4 红线 Trainer** | `~/eval/r4_teacher_72dfdda7/03_train_dspine_r4.py` | `55K` | `89ed90e2908e3b009e3eb9efae9c02c5205f88256d321f2eae541cb968f6d1bc` |
| **Arm A 训练集** | `~/eval/r4_pipeline/mixes/arm_a_r3_replay.jsonl.gz` | `11M` | `4c0e47a96822cd66c01519addd2712533a189d83832fc5fe565313cdd5a02d0a` |
| **Arm B 训练集** | `~/eval/r4_pipeline/mixes/arm_b_r4_balanced.jsonl.gz` | `5.7M` | `c2b644b10ec9fd08f9a899caa1d1865d4fe2bb93c705344216c1ab050cf8d8ac` |
| **R4 入口与启动脚本** | `~/eval/r4_pipeline/{06_train_r4_ternary_lsq.py,run_r4_ab_s4000.sh}` | `4.5K` | `06_train_r4_ternary_lsq.py`: `3b89c52a...`<br>`run_r4_ab_s4000.sh`: `212d759f...` |
| **冻结评测与脚本** | `~/eval/r4_pipeline/{eval_frozen/,eval_r4.py}` | `5.3M` | `dev_eval.jsonl`: `6c166415...`<br>`blind_eval.jsonl`: `87d57756...` |
| **导出校验脚本（可选）** | `~/Documents/devin-workspace/dspine_bonsai25_train/04_validate_export.py` | `1.5K` | 用于导出校验 |

> **传输节省提示**：同步 `~/eval/r4_pipeline/` 上 S4000 时，**不需要传 `sources_train/`（401M）和 `sources_eval/`（4.5M）**，只传脚本、`mixes/` 和 `eval_frozen/` 即可（总共约 18 MB 代码/数据 + 15 GB 模型/基线权重）。

---

## 3. S4000 环境准备与上传

### 3.1 硬件与环境注意事项（来自 `musa_gdn_fla_guide.md`）
1. S4000 为 48 GB 显存，**没有 `musa-smi` 与 venv**（AutoDL 镜像使用系统 `python3`），查显存使用 `torch.musa.mem_get_info()`。
2. 确认已安装依赖：`torch_musa`、`triton`、`fla-core==0.3.2`、`transformers`、`safetensors`。**不要安装** `causal-conv1d` / `flash-attn` / `mamba-ssm` / `bitsandbytes`。
3. **无卡模式 cgroup 内存仅 2 GB**：不要在无卡模式下加载 4 GB 级权重做合并/转换（会被 OOM 杀），也不要在无卡模式跑校验。
4. **大文件传输**：AutoDL 6006/6008 SSH 代理直传大文件较慢（~25–40 KB/s），建议 `ternary_teacher_packed/`（11 GB）与 `bt64_final/`（3.9 GB）走 ModelScope 私有中转 + `--use-cache`，**传完务必逐个核对 SHA-256**；小文件（`ternary_teacher/`、`03_train_dspine_r4.py`、`r4_pipeline` 脚本与 `mixes/`）可直接 `scp`/`tar+base64`（注意不要把上传和后台启动放同一条 `ssh` 命令里）。

### 3.2 S4000 建议目录布局（`$WORK=/root/autodl-tmp/dspine_work`）

建议保证 `$WORK` 所在盘至少有 **45 GB 以上可用空间**（15 GB 模型/数据 + Arm A/B 各约 12 GB checkpoint + 余量）：

```text
/root/autodl-tmp/dspine_work/
├── models/
│   ├── ternary_teacher_packed/      # 来自 .102 (11G)
│   └── bt64_final/                  # 来自 .102 (3.9G)
├── ternary_teacher/                 # 来自 .102 (760K)
└── r4_pipeline/
    ├── 03_train_dspine_r4.py        # 放在此路径即无需额外设 DSPINE_R4_TRAINER
    ├── 06_train_r4_ternary_lsq.py
    ├── run_r4_ab_s4000.sh
    └── mixes/
        ├── arm_a_r3_replay.jsonl.gz
        └── arm_b_r4_balanced.jsonl.gz
```

---

## 4. 上卡启动前必跑的 3 项自检

在 S4000 上进入 `$WORK` 后，依次执行：

```bash
export WORK=/root/autodl-tmp/dspine_work
export DSPINE_TERNARY_DIR="$WORK/ternary_teacher"
export DSPINE_R4_TRAINER="$WORK/r4_pipeline/03_train_dspine_r4.py"

# 1) 校验核心资产 SHA-256（必全匹配）
sha256sum \
  "$WORK/models/bt64_final/model.safetensors" \
  "$WORK/r4_pipeline/03_train_dspine_r4.py" \
  "$WORK/r4_pipeline/06_train_r4_ternary_lsq.py" \
  "$WORK/r4_pipeline/run_r4_ab_s4000.sh" \
  "$WORK/r4_pipeline/mixes/arm_a_r3_replay.jsonl.gz" \
  "$WORK/r4_pipeline/mixes/arm_b_r4_balanced.jsonl.gz"

# 2) 验证入口解析与红线 SHA 锁定
python3 "$WORK/r4_pipeline/06_train_r4_ternary_lsq.py" --self-check
# 期望输出: [entry_r4] SELF_CHECK_OK

# 3) 验证 MUSA / FLA GDN / SDPA M8 真机回归
python3 -c "import torch, torch_musa, fla.ops.gated_delta_rule.chunk as fch; print('musa:', torch.musa.is_available(), 'free_gib:', round(torch.musa.mem_get_info()[0]/1024**3, 2), 'gdn:', fch.chunk_gated_delta_rule)"
PYTHONPATH="$WORK/ternary_teacher" python3 "$WORK/ternary_teacher/test_musa_compat.py"
```

---

## 5. 执行 Arm A vs Arm B 100 步短跑

确认上面 3 项自检全部通过后，使用 `nohup` 在后台顺序运行 `run_r4_ab_s4000.sh`（避免 SSH 断开中断训练；**不要并发跑两臂抢同一张卡**）：

```bash
export WORK=/root/autodl-tmp/dspine_work
export PY=python3
export DSPINE_GDN_CHUNK=32

# 默认配置: STEPS=100 SAVE_EVERY=50 LR=3e-5 LSQ_ALPHA_LR=2e-3 LSQ_WARMUP_RATIO=0.05
# NUM_ANCHORS=64 VOCAB_CHUNK=12 GRAD_ACCUM=8 (S4000 48G 同 run_5l_lsq.sh 口径)
nohup bash "$WORK/r4_pipeline/run_r4_ab_s4000.sh" > "$WORK/r4_ab_run.log" 2>&1 < /dev/null &
```

### 脚本内置门禁说明（无需人工额外补脚本）
1. **对等损失配置**：两臂均锁定 `--align-warmup-ratio 0.0`、`--rep-prob 0.0`、`--teacher-row-chunk 0`、`--asst-anchor-frac 1.0`、`--spec-auf-floor 0.45`、`--topk-kl-weight 0.25`、`--topk-kl-k 20`，只差语料。
2. **2 步 Gate 自动拦截（`--longest-first`）**：
   - 自动验证 `[musa_compat] GDN chunk_size -> 32`、teacher RoPE 与前向/反向有限；
   - 自动拦截 `[LSQ] WARNING: non-finite scale` 与任何 `NaN`/`Inf`；
   - 核对 `main_steps == alpha_steps == 2` 及 2 步 `[R4_VOLUME]`（`positions == 15 * starts`）；
   - 验证 `_gate/final` 可重载后自动删除 `_gate/` 释放 ~7.6 GB。
3. **100 步训练与产物自检**：
   - 校验 `lsq_progress.json` 确达 `100` 步且 `alpha_steps == 100`；
   - 汇总 `train.log` 全部 100 条 `[R4_VOLUME]`，打印两臂**实际进 loss 的分域 `starts` 与 `positions` 占比**；
   - 对 `step_50`、`step_100`、`final` 逐个重载校验 `_lsq_ready == [1,1,1,1,1]`、15 组 `_lsq_rho_*` 有限、全张量有限，并对 `final` 跑通一次 `lsq_qat.bake_lsq_export`。

> **显存退避提示**：如果 2 步 `--longest-first` gate 在 S4000 48G 上出现 OOM（此前 `run_5l_lsq.sh` 在 48G 上跑通的是 `64/12`），可把 `NUM_ANCHORS=48 VOCAB_CHUNK=8` 作为备选档，**但 A/B 两臂必须使用同一档位**。

---

## 6. 产出回传、导出与 `.102` 严格配对评测

### 6.1 回传与导出（推荐拉回 `.102` 本地 14GB 内存做，或 S4000 有卡模式做）
100 步跑完确认 `ALL_CHECKS_PASSED` 后，将以下目录/日志拉回 `.102`（其余中间文件可留 S4000 或确认后清理，记得停止 S4000 计费！）：
- `$WORK/outputs/bonsai25_dspine_r4_ab/arm_a/{step_50,step_100,final,train.log,gate.log,lsq_progress.json}`
- `$WORK/outputs/bonsai25_dspine_r4_ab/arm_b/{step_50,step_100,final,train.log,gate.log,lsq_progress.json}`

在 `.102` 上按 `~/eval/export_bt64.sh` 同款流程导出 `.ninfer`（先测 `final`，必要时补导 `step_50` 看趋势）：

```bash
T=~/Documents/devin-workspace/dspine_bonsai25_train/ternary_teacher
NIN=~/eval/ninfer-all-src
PY=~/eval/venv_convert/bin/python

# 对 arm_a/final 与 arm_b/final 各自执行:
$PY "$T/lsq_qat.py" --src "$SRC" --dst "$OUT/q4mid_baked"
$PY ~/Documents/devin-workspace/dspine_bonsai25_train/04_validate_export.py --ninfer-tools "$NIN" --dspine-dir "$OUT/q4mid_baked"
LSQ_SCALES="$OUT/q4mid_baked/lsq_scales.safetensors" PYTHONPATH="$NIN" $PY -m tools.convert \
  --model "$OUT/q4mid_baked" --recipe dspine_q8 --override "$T/dspine_lsq_q4mid_override.py" \
  --device cpu --out "$OUT/Bonsai-2.5-27B-DSpine-${TAG}-q4mid-gs-ninfer-v3.ninfer"
```

### 6.2 `.102` 严格配对评测（先停占用 GPU 的其他进程确保 ≥11 GiB 空闲显存）
- **注意同口径**：此前跑的 `r3_gdn32_dev_eval` 使用了随机 UUID；为了使 **R3 基线 / Arm A / Arm B 收到逐字节完全相同的 prompt**，请对三者使用同一固定 `--nonce-mode deterministic --nonce-seed 20261205`（或统一新种子）顺序评测，并在切换模型时重启/重建容器以清 KV 缓存：

```bash
# 仅跑开发评测集 dev_eval.jsonl（190条）+ longctx_dev.jsonl（18条）
# 盲测集 blind_eval.jsonl / longctx_blind.jsonl 留待最终决策一次性运行！
~/eval/venv312/bin/python -u ~/eval/r4_pipeline/eval_r4.py \
  --base-url http://127.0.0.1:5802 \
  --model bonsai-27b \
  --suite ~/eval/r4_pipeline/eval_frozen/dev_eval.jsonl \
  --out-dir ~/eval/r4_pipeline/eval_results \
  --label "<r3_bt64|arm_a_s100|arm_b_s100>_det_dev" \
  --nonce-mode deterministic --nonce-seed 20261205
```

- 按独立 `id` / `prompt_family` 计算逐域配对指标（重点看 `code` / `reasoning` / `math` / `agent` 的 `tokens_per_round` 与 `decode_tps`，以及 `writing` / `roleplay` / `8k-32k` 是否守住退化下界），建议每臂多轮交错（至少 2–3 轮重复取单侧 95% 配对置信区间）。

---

## 7. 后续决策树（Arm B 跑完之后怎么走）

1. **Arm B 明确跑赢 Arm A 与 R3**：`code` / `agent` / `reasoning`（或 `math`）线上 `tokens_per_round` 与 `decode_tps` 提升明显，且护栏域（`writing` / `roleplay` / `longctx`）无确认退化 →
   - 可以扩展到完整预算（如 Arm B 2 epochs ≈ **601 步**，用新目录 + `--max-opt-steps 600` 跑满），再用 `blind_eval.jsonl` + `longctx_blind.jsonl` 做唯一一次最终盲测验收。
2. **Arm B 比 Arm A 好，但 `pos 5–7` 提升还不够（或总收益未达目标）**：
   - 先在 S4000 上用 `~/eval/ceiling/ceiling_eval_9a57365bfa7e.py` 对 `code / agent / reasoning` 离线轨迹做逐位（`s=1..15`）截断 $\Sigma\min$ 与候选覆盖率 `mass` 诊断；
   - 若确认 `pos 1–3` 已稳、候选覆盖率正常而 `pos 5–7` 受静态 `exp(-(s-1)/7.0)` 早位梯度压制，再单起 **Arm C 单变量实验**（仅放宽 $\gamma$ 至 `10.0–12.0` 或微调 `spec_auf_floor`，与胜出配方同数据、同 100 步预算对比）。
3. **Arm A 与 Arm B 均无收益甚至退化**：
   - 停止扩训，排查热启动 `LR=3e-5` / `alpha_lr=2e-3` 是否过冲或不足、以及 `[R4_VOLUME]` 实际各域样本数与导出是否一致。

---

## 8. S4000 常见故障速查

- **遇到 `loss=nan`**：先按 `musa_gdn_fla_guide.md` §5.4 检查首个非有限模块——若在 RoPE/embedding，查 `teacher_factory.py` SHA 是否为 `7e0061c2`（`inv_freq` 应在 `1.658e-7..1.0`）；若在 attention 梯度，查 SDPA 守卫 `B<=16` 分块与 `D256` math。
- **`CheckpointError: forward 80 vs recompute 76`**：`06_train_dspine_5l_ternary_lsq.py` 已内置 `B=16 / Lq=16 / Lk=4112 / D=128` warmup；若修改了 `NUM_ANCHORS` 或 `max_seq_len` 导致触发，检查日志 warmup 形状是否一致。
- **MUSA 补丁未生效**：检查 gate 日志必须有 `[musa_compat] GDN chunk_size -> 32`；确认未误设 `DSPINE_GDN_CHUNK=64`。
- **`[LSQ] WARNING: non-finite scale`**：已由 `run_r4_ab_s4000.sh` gate 强制拦截，出现即停跑排查 LR 或数值输入，不要强行放行。


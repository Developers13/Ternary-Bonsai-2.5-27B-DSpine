# Bonsai 2.5 draft 档位 × 输出类型 decode 速度（.102, 2026-11-26）

## 条件

- 模型：`~/ninfer25/Ternary-Bonsai-2.5-27B-PTQ1_0-ninfer-v3.ninfer`，CUDA 13.4 镜像，MTP draft 1/2/3/5，CTX/KV 116000，host-KV 2048 MiB，budget 8192。
- 采样：生产参数 temp 1.0 / top_p .95 / top_k 20 / min_p 0.0 / presence 0。`chat_template_kwargs.enable_thinking=false` 用于 prose/code/ru/list；`true` 仅用于 reason。
- Prompt：refbench `accept` 同款 5 类；每格单次请求，max_tokens 1024（code/reason 多为 length 截尾）。decode_tps 来自响应 `timings.predicted_ms`。
- 测试期间生产容器停掉，结束后由 :9998 自动恢复（当前 wrapper 为 draft 3）。

## decode tok/s（括号为 draft 接受率）

| 输出类型 | thinking | d1 | d2 | d3 | d5 |
|---|---|---:|---:|---:|---:|
| prose | 关 | 79.0 (66%) | 86.7 (48%) | **90.6 (39%)** | 89.0 (28%) |
| code | 关 | 88.2 (83%) | 113.1 (77%) | 138.2 (72%) | **138.3 (54%)** |
| reason | **开** | 93.1 (82%) | 110.2 (71%) | **126.4 (65%)** | 114.5 (42%) |
| ru | 关 | 75.0 (59%) | 84.1 (45%) | **87.0 (36%)** | 82.0 (25%) |
| list | 关 | **101.1 (76%)** | 90.7 (53%) | 87.0 (36%) | 91.4 (30%) |

## 读法

- 当前生产的 d3 在高价值负载上几乎是最优：prose 90.6、code 138.2、reason 126.4、ru 87.0 均为各档最高或并列最高；只有 list 在 d1 更快（101 vs 87），但 list 是短 answer 场景，绝对差异 14 tok/s。
- d5 只在中低熵的 code 上追平 d3（138.3 vs 138.2），接受率从 72% 掉到 54%；prose/ru/reason 都变慢，与 11-13 在 Bonsai 2 base 上观察到的「MTP 加 draft 数反而变差」一致。当前 2.5 的 MTP head 继续支持 d3 的选择。
- 接受率随 draft 增大单调下降；d3 是一个平衡点（prose/ru 仍保留 36–39% 接受，code/reason 65–72%）。
- 每格只有一个样本，单题方差不为零；结论用于档位选择，不作为绝对性能基准。与 11-13 那张表口径不同（那次 Bonsai 2 base / greedy / thinking off / 112K；这次 2.5 / 生产采样 / 116K / reason 开 thinking），不可直接逐格对比。

原始逐请求数据：`~/eval/swe-traces/out_draft_sweep2/d{1,2,3,5}/accept.jsonl`；driver 日志：`driver.log`。

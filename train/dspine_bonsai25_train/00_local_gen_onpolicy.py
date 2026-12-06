#!/usr/bin/env python3
"""Generate on-policy Bonsai 2.5 27B distillation trajectories on .102.

Run locally against llama-swap (:9998) or ninfer (:5800) so the cloud 6000D GPU
does not waste rental hours on autoregressive rollout generation.
Uses the exact production sampling parameters:
  temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import urllib.request
from pathlib import Path

GENERAL_PROMPTS = [
    # Non-thinking prose / essays / explanations (targets the 12.9% prose acceptance gap)
    ("prose", False, "Write a comprehensive technical overview of how modern SSD controllers manage wear leveling, garbage collection, and write amplification."),
    ("prose", False, "请用通俗但严谨的中文，详细介绍 HTTP/2 多路复用与 HTTP/3 QUIC 在队头阻塞问题上的本质差异，不少于 700 字。"),
    ("prose", False, "Write a 600-word essay on the transition from mechanical to quartz watches and its impact on Swiss watchmaking."),
    ("prose", False, "请从内存对齐、缓存行伪共享和分支预测三个角度，写一篇面向 C++ 工程师的性能调优短文。"),
    ("prose", False, "Explain how Raft consensus handles leader election, log replication, and split-brain prevention in clear structured prose."),
    ("prose", False, "请写一篇关于宋代活字印刷与雕版印刷工艺对比、成本分析及传播影响的科普文章，约 800 字。"),
    # Non-thinking structured lists / Russian / multilingual
    ("list", False, "List 35 common Linux diagnostic CLI tools, grouped by CPU, memory, disk, and network, each with a concise one-line example."),
    ("list", False, "列出 30 个常见的 SQL 性能反模式，每条用一句话说明原因和改写方向。"),
    ("ru", False, "Подробно объясни, как работают B-деревья и LSM-деревья в современных базах данных и в чём их компромиссы по записи и чтению."),
    ("ru", False, "Напиши развернутое руководство по профилированию Python-приложений: cProfile, py-spy, tracemalloc и типичные узкие места."),
    # Non-thinking code
    ("code", False, "Implement a clean, dependency-free Python async rate limiter using a token bucket with per-key state and unit tests."),
    ("code", False, "Write a complete Rust module implementing a lock-free SPSC ring buffer using std::sync::atomic with tests."),
    ("code", False, "用 Go 实现一个支持超时取消、并发上限控制和错误聚合的简易 worker pool，并附带表驱动单元测试。"),
    ("code", False, "Write a TypeScript module for validating and normalizing JSON Schema subsets with detailed error paths."),
    # Thinking reasoning & math & debugging
    ("reason", True, "A cache has 4 ways, 64 sets, and 64-byte lines. Given a 32-bit physical address, derive the tag, index, and offset bit ranges, then trace a sequence of accesses with conflicts."),
    ("reason", True, "证明：对于任意正整数 n，若 n 个整数之和能被 6 整除，则它们的立方和也能被 6 整除。请给出完整推导并验证边界情况。"),
    ("reason", True, "Design a lock-free concurrent hash map resize protocol and carefully analyze the ABA / memory reclamation edge cases."),
    ("reason", True, "一个有向无环图有 10 个节点，请设计算法统计从源点 s 到汇点 t 的路径长度模 3 余数为 0 的路径总数，并证明正确性。"),
]

# Long-form diverse prompts (~1,200-2,048 tokens) to boost long-sequence prose/ru/list/code/reason acceptance.
LONG_PROMPTS = [
    # Long prose (English & Chinese, non-thinking)
    ("prose", False, "Write a thorough, 1,200-word systems engineering deep dive on PostgreSQL MVCC, transaction wraparound, visibility maps, HOT updates, and VACUUM tuning under write-heavy OLTP workloads."),
    ("prose", False, "请写一篇不少于 1,500 字的深度技术长文，系统剖析 Linux io_uring 与 epoll 在高并发网络/存储 I/O 场景下的架构差异、零拷贝提交队列环机制、SQPOLL 适用边界以及常见踩坑点。"),
    ("prose", False, "Write a comprehensive 1,200-word architectural essay comparing B-trees, B+-trees, LSM-trees, and Bw-trees for modern NVMe SSD storage engines, including write amplification, tail latency, and compaction trade-offs."),
    ("prose", False, "请以严谨通顺的中文撰写一篇约 1,500 字的科普与工程结合的长文，详解现代 GPU 显存层级结构（HBM、L2、Shared Memory、Tensor Core 寄存器）以及 W4A16/Q4/INT8 量化算子的带宽瓶颈本质。"),
    ("prose", False, "Write a detailed 1,200-word engineering postmortem and design guide on idempotency keys, outbox pattern, distributed sagas, and exactly-once semantics in high-throughput payment clearing systems."),
    ("prose", False, "请写一篇不少于 1,400 字的长文，对比分析编译器后端 SSA 静态单赋值形式、线性扫描寄存器分配（Linear Scan）与图着色寄存器分配（Graph Coloring）在 JIT 与 AOT 编译器中的权衡取舍。"),
    ("prose", False, "Write a 1,200-word history and technical analysis of speculative execution in modern superscalar CPUs and speculative decoding in LLMs—explaining branch predictors, rollback costs, tree verification, and acceptance dynamics."),
    ("prose", False, "请撰写一篇不少于 1,400 字的中文架构长文，详细阐述大型搜索引擎倒排索引的构建、SkipList/RoaringBitmap 求交集、BM25 打分与分段合并（Segment Merge）原理。"),
    ("prose", False, "Write a 1,200-word essay examining why TCP experiences head-of-line blocking, how QUIC and HTTP/3 redesign stream multiplexing over UDP, and how connection migration and 0-RTT handshakes behave across NATs."),
    ("prose", False, "请写一篇不少于 1,400 字的专题长文，分析中国古代印刷术从雕版、泥活字到木活字与铜活字演变过程中的材料、排版成本与文化传播制约因素。"),
    ("prose", False, "Write a comprehensive 1,200-word explanation of Transformer KV-cache memory layout, GQA/MQA, PagedAttention, quantized KV cache (K4V4/K2V4), and prefix caching in multi-turn agent serving."),
    ("prose", False, "请撰写一篇不少于 1,400 字的技术长文，介绍现代分布式日志系统（如 Raft Log、Kafka Partition）如何利用顺序写、Page Cache、sendfile 与 ISR 副本机制兼顾高吞吐与强持久性。"),
    # Long Russian guides (non-thinking)
    ("ru", False, "Напиши подробное техническое руководство объёмом около 1,000 слов об устройстве eBPF и XDP в ядре Linux: этапы верификации байт-кода, карты (maps), кольцевые буферы, обход сетевого стека и типичные сценарии балансировки нагрузки."),
    ("ru", False, "Подробно, в 1,000 слов, объясни внутреннее устройство планировщика запросов и VACUUM в PostgreSQL: статистика гистограмм, выбор join-стратегий (Nested Loop, Hash, Merge), visibility map и причины bloat."),
    ("ru", False, "Напиши развёрнутую статью (~1,000 слов) про устройство современных аллокаторов памяти jemalloc и mimalloc: size classes, thread-local кэши, борьба с фрагментацией и false sharing."),
    ("ru", False, "Подробно разбери устройство консенсуса Raft (~1,000 слов): выборы лидера, термы, условия безопасности лога, split-brain при сетевых разделениях, pre-vote и snapshot compaction."),
    ("ru", False, "Напиши подробное руководство (~1,000 слов) по асинхронному рантайму в Python (asyncio) и Rust (Tokio): цикл событий, кооперативная многозадачность, backpressure, отмена задач и диагностика блокировок."),
    ("ru", False, "Подробно объясни устройство cgroups v2 и планировщика CFS/EEVDF в Linux (~1,000 слов): как Kubernetes управляет CPU throttling, memory.high, OOM-киллером и изоляцией контейнеров."),
    # Long structured lists (non-thinking)
    ("list", False, "Provide a detailed checklist of 50 Linux sysctl kernel parameters and networking/VM knobs for production servers, grouped by TCP, sockets, virtual memory, filesystem, and security, with a concise explanation for each."),
    ("list", False, "列出 50 个高并发后端与数据库生产事故排查检查项，按连接池、锁与事务、缓存击穿、GC/内存泄漏、磁盘 I/O 与网络抖动分组，每项写明症状特征与定位命令/指标。"),
    ("list", False, "List 50 practical PostgreSQL, SQLite, and DuckDB query optimization patterns and anti-patterns, each with a one-sentence explanation and concrete fix."),
    ("list", False, "整理 50 个日常高频使用的 git、ripgrep、jq、awk、tmux 与 ss 命令行实战技巧，按代码检索、历史排障、文本处理、终端复用与网络诊断分类，每条附一条可直接执行的命令和简短说明。"),
    ("list", False, "List 45 critical HTTP/TLS/OAuth2/API security hardening rules, grouped by transport, authentication, authorization, input validation, and headers, with a concrete mitigation note per item."),
    ("list", False, "列出 45 个常见 Python 与 Rust 性能陷阱及对应优化习惯写法，每条包含反例成因与推荐做法。"),
    # Long code & architecture (non-thinking)
    ("code", False, "Write a complete, production-style Python module implementing a persistent write-ahead log (WAL) with CRC32 framing, segment rotation, recovery replay, compaction, and comprehensive unittest coverage."),
    ("code", False, "Write a complete Rust module implementing an async-free concurrent LRU+LFU hybrid cache (W-TinyLFU approximation with Count-Min Sketch and sharded locks) plus thorough unit tests."),
    ("code", False, "用 Go 实现一个完整的轻量级嵌入式 HTTP/1.1 反向代理与熔断器（支持健康检查、指数退避重试、滑动窗口熔断统计、优雅关闭），并附上完整的单元测试。"),
    ("code", False, "Write a complete C++20 single-header thread-safe bounded MPMC lock-free queue using sequence numbers per slot, memory_order annotations, and a multi-threaded stress test."),
    # Long thinking reasoning
    ("reason", True, "Design a crash-consistent copy-on-write B+Tree on top of a 4KB block device with atomic superblock flipping, free-space bitmap tracking across crashes, and prove why no reachable page is overwritten before commit."),
    ("reason", True, "给定一个带权有向图，每条边有耗时和费用两个属性，总预算为 B。请严格分析求最小耗时路径的算法复杂度、状态剪枝（Pareto frontier）正确性证明及边界条件。"),
    ("reason", True, "Carefully design a distributed lease manager using Fencing Tokens and clock-drift-bounded leases; prove safety under arbitrary process pauses, packet delays, and clock skew up to epsilon."),
    ("reason", True, "分析在 Speculative Decoding 中，当草稿长度 d=7 且接受概率随位置呈非齐次衰减时，自适应截断阈值（adaptive draft length）如何影响单轮期望接受长度与验证前向开销之比。"),
]


def load_parquet_prompts(parquet_path: Path, max_samples: int, seed: int) -> list[dict]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet_path)
    rng = random.Random(seed)
    items: list[dict] = []
    for rg in range(pf.num_row_groups):
        table = pf.read_row_group(rg, columns=["messages", "tools", "resolved"])
        rows = table.to_pylist()
        for row in rows:
            if row.get("resolved") != 1:
                continue
            msgs = row.get("messages") or []
            # Collect valid conversation prefixes ending at a user or tool message.
            clean_msgs = []
            pending_ids: list[str] = []
            for m in msgs:
                entry = {"role": m["role"], "content": m.get("content") or ""}
                if m.get("tool_calls"):
                    entry["tool_calls"] = m["tool_calls"]
                    pending_ids.extend(tc.get("id") or f"call_{i}" for i, tc in enumerate(m["tool_calls"]))
                if m.get("tool_call_id") is not None:
                    entry["tool_call_id"] = str(m["tool_call_id"])
                elif m["role"] == "tool":
                    entry["tool_call_id"] = pending_ids.pop(0) if pending_ids else "call_0"
                if m.get("name"):
                    entry["name"] = m["name"]
                clean_msgs.append(entry)
                if m["role"] in ("user", "tool") and len(clean_msgs) >= 2:
                    items.append({
                        "kind": "swe_prefix",
                        "thinking": True,
                        "messages": list(clean_msgs),
                        "tools": row.get("tools"),
                    })
                    if len(clean_msgs) > 6:
                        break
    rng.shuffle(items)
    return items[:max_samples]


def chat_completion(
    url: str,
    api_key: str | None,
    model: str,
    messages: list[dict],
    tools: list[str] | None,
    thinking: bool,
    max_tokens: int,
    timeout: float,
) -> dict:
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "chat_template_kwargs": {"enable_thinking": bool(thinking)},
    }
    if tools:
        parsed_tools = []
        for t in tools:
            parsed_tools.append(json.loads(t) if isinstance(t, str) else t)
        if parsed_tools:
            body["tools"] = parsed_tools

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:9998/v1")
    ap.add_argument("--api-key", default=os.environ.get("BONSAI_API_KEY", ""))
    ap.add_argument("--model", default="bonsai-27b")
    ap.add_argument("--parquet", default=os.path.expanduser("~/eval/swe-traces/raw/ms_scale_21.parquet"))
    ap.add_argument("--out", default="onpolicy_train.jsonl")
    ap.add_argument("--num-general-repeats", type=int, default=40, help="Repeats of built-in diverse prompts")
    ap.add_argument("--num-long-repeats", type=int, default=12, help="Repeats of long-form multi-topic prompts")
    ap.add_argument("--num-swe", type=int, default=800, help="Number of SWE prefix rollouts")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tasks: list[dict] = []
    for rep in range(args.num_general_repeats):
        for idx, (kind, thinking, prompt) in enumerate(GENERAL_PROMPTS):
            # Vary subtle phrasing/topic constraints across repeats so responses stay diverse.
            suffix = "" if rep == 0 else f"\n(Focus on variant #{rep}, include concrete examples and edge cases.)"
            tasks.append({
                "id": f"gen_{rep}_{idx}_{kind}",
                "kind": kind,
                "thinking": thinking,
                "messages": [{"role": "user", "content": prompt + suffix}],
                "tools": None,
            })

    for rep in range(args.num_long_repeats):
        for idx, (kind, thinking, prompt) in enumerate(LONG_PROMPTS):
            suffix = "" if rep == 0 else f"\n(Provide a distinct deep-dive angle #{rep} with concrete examples, trade-offs, and detailed structured prose.)"
            tasks.append({
                "id": f"long_{rep}_{idx}_{kind}",
                "kind": kind,
                "thinking": thinking,
                "messages": [{"role": "user", "content": prompt + suffix}],
                "tools": None,
            })

    pq_path = Path(args.parquet)
    if pq_path.exists() and args.num_swe > 0:
        swe_items = load_parquet_prompts(pq_path, args.num_swe, args.seed)
        for i, item in enumerate(swe_items):
            item["id"] = f"swe_{i}"
            tasks.append(item)

    rng = random.Random(args.seed)
    rng.shuffle(tasks)

    out_path = Path(args.out)
    done_ids: set[str] = set()
    if out_path.exists():
        with out_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_ids.add(json.loads(line)["id"])
        print(f"Resuming: {len(done_ids)} already written to {out_path}")

    remaining = [t for t in tasks if t["id"] not in done_ids]
    print(f"Total tasks: {len(tasks)}, remaining: {len(remaining)}")

    t0 = time.time()
    ok = 0
    with out_path.open("a", encoding="utf-8") as fout:
        for idx, task in enumerate(remaining, 1):
            try:
                resp = chat_completion(
                    args.base_url,
                    args.api_key or None,
                    args.model,
                    task["messages"],
                    task.get("tools"),
                    task["thinking"],
                    args.max_tokens,
                    args.timeout,
                )
                choice = (resp.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or ""
                tool_calls = msg.get("tool_calls")
                assistant_text = f"<think>\n{reasoning}\n</think>\n{content}" if reasoning else content
                assistant_msg: dict = {"role": "assistant", "content": assistant_text}
                if tool_calls:
                    assistant_msg["tool_calls"] = tool_calls
                record = {
                    "id": task["id"],
                    "kind": task["kind"],
                    "thinking": task["thinking"],
                    "messages": task["messages"] + [assistant_msg],
                }
                if task.get("tools"):
                    record["tools"] = task["tools"]
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                fout.flush()
                ok += 1
                if idx % 20 == 0 or idx == len(remaining):
                    dt = time.time() - t0
                    print(f"[{idx}/{len(remaining)}] ok={ok}, elapsed={dt:.1f}s", flush=True)
            except Exception as exc:
                print(f"[{idx}/{len(remaining)}] ERROR {task['id']}: {exc}", flush=True)


if __name__ == "__main__":
    main()

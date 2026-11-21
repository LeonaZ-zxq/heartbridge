#!/usr/bin/env python3
"""在干净的 test 集上跑完所有后端，产出 docs/EVALUATION.md §5.4 的表格。

    python scripts/report_test_set.py            # 只打印
    python scripts/report_test_set.py --write    # 同时写进 docs/EVALUATION.md

为什么单独写一个脚本，而不是让人跑三遍 eval_retrieval.py 再手抄数字：
**手抄是数字开始打架的地方。** 这个仓库刚修过一轮 README 和 EVALUATION.md
对不上的问题（83 vs 199 tests、30 vs 101 cards、41 vs 61 cases），
根因都是同一个——数字由人从一处搬到另一处。能生成就不要手抄。

第一次运行会下载两个模型（bge-small-zh-v1.5 约 95MB，
bge-reranker-base 约 1.1GB），需要几分钟和能访问 huggingface.co 的网络。

⚠️ 这个脚本只**报告** test 集。不要用它的输出去选后端或调超参——
那会让这份集合失效，见 docs/EVALUATION.md §5.3。
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.config import CONFIG  # noqa: E402
from core.knowledge.evaluator import evaluate, load_eval_set  # noqa: E402
from core.knowledge.retrieval import build_retriever  # noqa: E402
from core.knowledge.schema import load_cards  # noqa: E402

BEGIN = "<!-- RESULTS:BEGIN"
END = "<!-- RESULTS:END -->"


def _latency(r, queries, k, repeats=10) -> tuple[float, float]:
    """返回 (p50, p95)，单位毫秒。

    先跑一次预热：不预热的话第一条查询会把权重加载的时间算进去，
    测出来的是冷启动，不是检索。
    """
    r.search(queries[0]["q"], k=k)
    times = []
    for item in queries:
        for _ in range(repeats):
            t0 = time.perf_counter()
            r.search(item["q"], k=k)
            times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return times[len(times) // 2], times[min(int(len(times) * 0.95), len(times) - 1)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="把结果写进 docs/EVALUATION.md §5.4")
    ap.add_argument("--repeats", type=int, default=10, help="每条查询重复多少次测延迟")
    args = ap.parse_args()

    cards = load_cards(CONFIG.cards_dir)
    qs = load_eval_set(ROOT / "tests/fixtures/retrieval_test.json")
    print(f"知识库 {len(cards)} 张卡 | test 集 {len(qs)} 条查询\n")

    rows: list[str] = []
    lat_rows: list[str] = []
    notes: list[str] = []

    # ---- 召回质量 ----
    for backend in ("bm25", "dense", "rerank"):
        try:
            r = build_retriever(cards, backend=backend)
            res = evaluate(r, qs, k=3)
        except Exception as exc:                      # noqa: BLE001
            print(f"  ✗ {backend}: {type(exc).__name__}: {exc}")
            notes.append(f"`{backend}` 未能运行：{type(exc).__name__}")
            continue
        print(f"  ✓ {res.summary()}")
        rows.append(f"| {backend} | {res.recall_at_1:.1%} | "
                    f"{res.recall_at_3:.1%} | {res.mrr:.3f} |")

    # ---- 精确 vs 近似：召回与延迟 ----
    for index in ("numpy", "flat", "hnsw"):
        cfg = replace(CONFIG, dense_index=index)
        try:
            r = build_retriever(cards, backend="dense", cfg=cfg)
            res = evaluate(r, qs, k=3)
            p50, p95 = _latency(r, qs, 3, args.repeats)
        except Exception as exc:                      # noqa: BLE001
            print(f"  ✗ dense/{index}: {type(exc).__name__}: {exc}")
            notes.append(f"`dense/{index}` 未能运行：{type(exc).__name__}"
                         + ("（需要 faiss-cpu）" if index != "numpy" else ""))
            continue
        print(f"  ✓ dense/{index}: R@3={res.recall_at_3:.1%} p50={p50:.2f}ms p95={p95:.2f}ms")
        lat_rows.append(f"| dense / {index} | {res.recall_at_3:.1%} | "
                        f"{p50:.2f} ms | {p95:.2f} ms |")

    # ---- 组装 markdown ----
    out = ["Measured on the clean set, 101 cards, k=3.", "",
           "| Backend | Recall@1 | Recall@3 | MRR |", "|---|---|---|---|", *rows]
    if lat_rows:
        out += ["", "Exact versus approximate vector search "
                    f"(latency over {len(qs)}×{args.repeats} queries):", "",
                "| Index | Recall@3 | p50 | p95 |", "|---|---|---|---|", *lat_rows,
                "",
                "`numpy` and `flat` are both exact, so any difference in Recall@3 "
                "between them is a bug, not a trade-off. `hnsw` is the only row "
                "allowed to lose recall, and at 101 cards it is buying a latency "
                "saving the corpus does not need."]
    if notes:
        out += ["", "> Not run: " + "；".join(notes)]
    block = "\n".join(out)

    print("\n" + "=" * 60 + "\n" + block + "\n" + "=" * 60)

    if args.write:
        p = ROOT / "docs/EVALUATION.md"
        s = io.open(p, encoding="utf-8").read()
        pat = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END), re.S)
        if not pat.search(s):
            print("\n✗ 在 docs/EVALUATION.md 里找不到 RESULTS 标记，没有写入。")
            return 1
        marker = s[s.index(BEGIN):s.index("-->", s.index(BEGIN)) + 3]
        io.open(p, "w", encoding="utf-8").write(
            pat.sub(lambda _: f"{marker}\n{block}\n{END}", s, count=1))
        print("\n✓ 已写进 docs/EVALUATION.md §5.4")
        print("  检查一遍再提交：git diff docs/EVALUATION.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

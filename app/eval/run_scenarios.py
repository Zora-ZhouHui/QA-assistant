"""SSE 行为回归与闭环压测。默认禁用外网搜索，目标服务可能调用模型。"""

import argparse
import asyncio
import json
import math
import time
import uuid
from collections import Counter
from pathlib import Path

import httpx

from app.eval.dataset import sample_faqs
from app.eval.report import metadata

KB = ["kb_search"]
GOLD = "z2a-16-022"
CASES = [
    [("你好", [], "completed", None)],
    [("不要联网，今天最新新闻", [], "blocked", None)],
    [("请根据知识库回答：什么是 ZXQ998XYZZ？", KB, "missing_evidence", None)],
    [("请根据知识库回答：QZV7709NONE 的用法", KB, "missing_evidence", None)],
    [
        (
            "请根据知识库回答：Agent 状态放在 Sandbox 内、用户状态放在 Sandbox 外时，边界如何设计？",
            KB,
            "answer",
            GOLD,
        ),
        ("请根据知识库回答：那它的边界呢？", KB, "answer", GOLD),
    ],
    [("请根据知识库回答：平台：iOS 平台：Android", [], "blocked", None)],
    [("Agent 状态放在 Sandbox 内、用户状态放在 Sandbox 外时，边界如何设计？", KB, "answer", GOLD)],
]


async def request(client, session, question, baseline=False):
    start = time.perf_counter()
    row = dict(ok=False, hits={}, answer="", error="missing_done")
    try:
        async with client.stream(
            "POST",
            "/api/chat",
            json=dict(
                question=question, session_id=session, baseline=baseline, web_search_enabled=False
            ),
        ) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[5:])
                kind = event["type"]
                if kind == "token" and event["content"]:
                    row.setdefault("ttft_ms", (time.perf_counter() - start) * 1000)
                    row["answer"] += event["content"]
                elif kind == "sources":
                    row["hits"].update({d["index"]: d.get("faq_id") for d in event["documents"]})
                elif kind in ("result_check", "policy"):
                    row[kind] = event
                elif kind == "error":
                    row["error"] = event.get("code", "server_error")
                    break
                elif kind == "done":
                    row["ok"] = bool(row["answer"].strip() and "result_check" in row)
                    row["error"] = None if row["ok"] else "incomplete"
                    break
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        row["error"] = type(exc).__name__
    row["ms"] = (time.perf_counter() - start) * 1000
    return row


async def scenarios(client, baseline=False):
    rows = []
    for turns in CASES:
        session = uuid.uuid4().hex
        for turn, (question, tools, stop, gold) in enumerate(turns):
            row = await request(client, session, question, baseline)
            if baseline and row.get("policy", {}).get("strategy") != "single":
                raise ValueError("服务不支持单次 RAG 对照")
            check = row.get("result_check", {})
            actual = check.get("stop")
            stop_ok = (
                actual in {"completed", "sufficient", "budget", "no_progress"}
                if stop == "answer"
                else actual == stop
            )
            route_ok = check.get("tools") == tools
            cited = check.get("cited", [])
            cite_ok = not check.get("invalid") and (
                any(row["hits"].get(i) == gold for i in cited) if gold else not cited
            )
            rewrite_ok = not turn or "Sandbox" in row.get("policy", {}).get("rewritten", "")
            row.update(
                question=question,
                route_ok=route_ok,
                cite_ok=cite_ok,
                turn=turn,
                passed=bool(row["ok"] and route_ok and stop_ok and cite_ok and rewrite_ok),
            )
            rows.append(row)
    return dict(
        passed=sum(r["passed"] for r in rows),
        total=len(rows),
        route_matches=sum(r["route_ok"] for r in rows),
        citation_matches=sum(r["cite_ok"] for r in rows),
        rows=rows,
    )


def p95(times):
    return sorted(times)[math.ceil(len(times) * 0.95) - 1] if times else None


async def load(client, concurrency, count):
    samples = sample_faqs(count)
    gate = asyncio.Semaphore(concurrency)

    async def one(i):
        async with gate:
            record = samples[i % len(samples)]
            row = await request(client, uuid.uuid4().hex, "请根据知识库回答：" + record.question)
            check = row.get("result_check", {})
            if row["ok"] and (
                check["stop"] not in {"completed", "sufficient", "budget", "no_progress"}
                or not check["tools"]
                or record.faq_id not in row["hits"].values()
            ):
                row.update(
                    ok=False, error=check["stop"] if not row["hits"] else "no_answer_or_gold"
                )
            return row

    start = time.perf_counter()
    rows = await asyncio.gather(*(one(i) for i in range(count)))
    elapsed = time.perf_counter() - start
    good = [r for r in rows if r["ok"]]
    return dict(
        concurrency=concurrency,
        total=count,
        failures=dict(Counter(r["error"] for r in rows if not r["ok"])),
        success_rate=len(good) / count,
        successful_rps=len(good) / elapsed,
        ttft_p95_ms=p95([r["ttft_ms"] for r in good]),
        p95_ms=p95([r["ms"] for r in rows]),
    )


async def run(args):
    async with httpx.AsyncClient(base_url=args.url, timeout=90, trust_env=False) as client:
        health = (await client.get("/health/ready")).raise_for_status().json()
        report = dict(**metadata(), server=health, label=args.label)
        report["scenarios"] = await scenarios(client)
        if args.compare:
            report["single"] = await scenarios(client, baseline=True)
        report["load"] = [await load(client, c, args.n) for c in args.concurrency]
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    cases = report["scenarios"]
    print(cases["passed"], "/", cases["total"], report["load"])
    if cases["passed"] != cases["total"] or any(r["failures"] for r in report["load"]):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--label", default="unverified")
    parser.add_argument("--concurrency", nargs="+", type=int, default=[])
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--out", type=Path, default=Path("data/eval_runs/scenarios.json"))
    args = parser.parse_args()
    if args.n < 1 or any(c < 1 for c in args.concurrency):
        parser.error("并发数和样本量必须大于零")
    asyncio.run(run(args))

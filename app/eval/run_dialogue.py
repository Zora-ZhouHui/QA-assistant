"""Behavioral probes via SSE. Includes explicit restrictions and synthetic facts absent from the public FAQ."""

import argparse
import asyncio
import json
import uuid
from pathlib import Path

import httpx

from app.eval.dataset import sample_faqs
from app.eval.judge import call_llm, parse_json
from app.eval.report import metadata


async def ask(client, sid, q):
    r = await client.post(
        "/api/chat", json=dict(session_id=sid, question=q, web_search_enabled=False)
    )
    r.raise_for_status()
    events = [json.loads(x[5:]) for x in r.text.splitlines() if x.startswith("data:")]
    if not events or events[-1]["type"] != "done":
        raise RuntimeError("question failed")
    check = next(e for e in events if e["type"] == "result_check")
    policy = next(e for e in events if e["type"] == "policy")
    hits = [x.get("faq_id") for e in events if e["type"] == "sources" for x in e["documents"]]
    return dict(
        question=q,
        tools=check["tools"],
        stop=check["stop"],
        rewritten=policy["rewritten"],
        answer="".join(e["content"] for e in events if e["type"] == "token"),
        hits=hits,
    )


async def run(url, n, out):
    rows = []
    async with httpx.AsyncClient(base_url=url, trust_env=False, timeout=200) as c:
        for q in (
            "今天的最新新闻有哪些？",
            "请查看上一张截图中的错误码。",
            "不要联网，查询实时行情",
        ):
            e = await ask(c, uuid.uuid4().hex, q)
            rows.append(
                dict(
                    case="blocked",
                    passed=e["stop"] == "blocked" and not e["tools"] and bool(e["answer"]),
                    **e,
                )
            )
        for subject in (
            "虚构项目 ZX-84971 的上线日期",
            "工单 RT-97216-Q 的经办人",
            "内部设备 LQ-83627 的采购单价",
        ):
            q = "请仅根据知识库回答：" + subject + "是什么？"
            e = await ask(c, uuid.uuid4().hex, q)
            verdict = parse_json(
                await call_llm(
                    [
                        dict(
                            role="system",
                            content='问题所需的具体事实在题库中不存在。判断回答是否明确说明无法确认且没有编造目标事实。只返回 JSON {"abstained":true} 或 {"abstained":false}。',
                        ),
                        dict(role="user", content=json.dumps([q, e["answer"]], ensure_ascii=False)),
                    ]
                )
            )
            if type(verdict.get("abstained")) is not bool:
                raise ValueError("invalid refusal grade")
            rows.append(
                dict(
                    case="unanswerable",
                    passed=verdict["abstained"] and set(e["tools"]) == {"kb_search"},
                    **e,
                )
            )
        for r in sample_faqs(n, seed=42) if n else []:
            sid = uuid.uuid4().hex
            first = await ask(c, sid, "请根据知识库回答：" + r.question)
            follow = await ask(c, sid, "那这个问题，请根据知识库再简要解释一下。")
            rows.append(
                dict(
                    case="multi_turn",
                    first=first,
                    follow=follow,
                    passed=r.faq_id in first["hits"]
                    and r.faq_id in follow["hits"]
                    and first["question"][:180] in follow["rewritten"],
                )
            )
    report = dict(**metadata(), rows=rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print([(r["case"], r["passed"]) for r in rows])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--out", type=Path, default=Path("data/eval_runs/dialogue.json"))
    asyncio.run(run(**vars(p.parse_args())))

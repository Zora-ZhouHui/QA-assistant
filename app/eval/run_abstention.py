"""离线检验纯 BM25 准入。只衡量证据放行，不能推导答案正确性。"""

import asyncio
import json
from pathlib import Path
from unittest.mock import patch

from app.agent.tools.kb_search import run_kb_search
from app.config import settings
from app.eval.dataset import sample_faqs
from app.eval.report import metadata
from app.services.retrieval.faq_bm25 import faq_index

UNKNOWN = [
    "什么是ZXQ998XYZZ？",
    "QZV7709NONE 的用法",
    "公司的食堂什么时候开门",
    "今天内部班车时刻表",
    "XR8990 怎么配置",
    "Roma DSL 的组件颜色属性如何设置",
    "本周五会议室预订情况",
    "海王星有多少颗卫星",
    "年假审批找谁",
    "蓝鲸的寿命是多少",
]


async def evaluate_group(samples):
    rows = []
    for query, gold in samples:
        before = faq_index().search(query, 4)
        result = await run_kb_search(json.dumps({"query": query}), top_k=4)
        if result.get("error") == "unavailable":
            raise RuntimeError("检索服务不可用")
        rows.append(
            dict(
                query=query,
                gold=gold,
                needs_check=any(hit.get("requires_assessment") for hit in result["kb_results"]),
                raw_hits=[r["faq_id"] for r in before],
                hits=[r["faq_id"] for r in result["kb_results"]],
            )
        )
    positive = [r for r in rows if r["gold"]]
    negative = [r for r in rows if not r["gold"]]
    summary = dict(
        known=len(positive),
        raw_gold_hits=sum(r["gold"] in r["raw_hits"] for r in positive),
        needs_check=sum(r["needs_check"] for r in rows),
        false_rejects=sum(not r["hits"] for r in positive),
        gold_hits=sum(r["gold"] in r["hits"] for r in positive),
        unknown=len(negative),
        raw_accepts=sum(bool(r["raw_hits"]) for r in negative),
        false_accepts=sum(bool(r["hits"]) for r in negative),
    )
    return dict(summary=summary, rows=rows)


async def evaluate():
    fixtures = Path(__file__).parent / "fixtures"
    l4 = json.loads((fixtures / "l4_100.json").read_text("utf8"))
    controls = json.loads((fixtures / "routing_controls.json").read_text("utf8"))
    original = await evaluate_group(
        [(r.question, r.faq_id) for r in sample_faqs(50)] + [(q, None) for q in UNKNOWN]
    )
    return dict(
        **metadata(),
        mode="bm25",
        min_bm25=settings.min_bm25,
        min_term_coverage=settings.min_term_coverage,
        **original,
        l4=await evaluate_group([(r["query"], r["faq_id"]) for r in l4]),
        outside=await evaluate_group([(q, None) for q in controls["outside"]]),
    )


if __name__ == "__main__":
    with patch.object(settings, "retrieval_mode", "bm25"):
        report = asyncio.run(evaluate())
    out = Path("data/eval_runs/abstention.json")
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    print(report["summary"], report["l4"]["summary"], report["outside"]["summary"])

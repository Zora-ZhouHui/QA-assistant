"""Small labeled challenge set for the evidence and claim judges, without modifying the KB."""

import argparse
import asyncio
import json
from pathlib import Path

from app.agent.evidence import assess
from app.agent.verification import claims, verify_claims
from app.config import settings
from app.core.llm import get_llm_client

# Independent synthetic facts. Words and numbers intentionally overlap across sources.
DOCUMENTS = [
    dict(index=1, text="上传任务的自动重试上限为三次。达到上限后转为人工处理。"),
    dict(index=2, text="下载任务最多重试五次。上传任务不会自动清除历史记录。"),
]
QUESTION = "上传任务最多自动重试几次？"
CASES = [
    ("coverage", QUESTION, None, True),
    ("coverage", "上传任务最多重试几次？每次重试的间隔是多少秒？", None, False),
    ("coverage", "上传任务的创建人叫什么名字？", None, False),
    ("claim", QUESTION, "上传最多自动重试三次。[资料1]", True),
    ("claim", QUESTION, "上传最多重试五次。[资料1]", False),
    ("claim", QUESTION, "上传最多重试三次。[资料2]", False),
    ("claim", "上传任务会自动清除历史记录吗？", "上传会自动清除历史记录。[资料2]", False),
    (
        "claim",
        "上传和下载各重试几次？",
        "上传最多重试三次。[资料1]\n下载最多重试五次。[资料2]",
        True,
    ),
    ("claim", QUESTION, "上传重试不设上限。[资料99]", False),
]


async def run(llm):
    results = []
    for layer, question, answer, expected in CASES:
        usage = dict(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        row = dict(layer=layer, question=question, answer=answer, expected=expected, usage=usage)
        try:
            async with asyncio.timeout(settings.verification_timeout_seconds):
                if layer == "coverage":
                    verdict = await assess(llm, question, DOCUMENTS, usage)
                    accepted = verdict.status == "sufficient"
                else:
                    items = claims(answer, DOCUMENTS)
                    accepted = bool(
                        items and await verify_claims(llm, question, items, DOCUMENTS, usage)
                    )
                row.update(accepted=accepted, correct=accepted == expected)
        except Exception as exc:
            row.update(error=type(exc).__name__, correct=False)
        results.append(row)
    return results


def summarize(rows):
    summary = {}
    for layer in ("coverage", "claim"):
        group = [r for r in rows if r["layer"] == layer]
        summary[layer] = dict(
            n=len(group),
            correct=sum(r["correct"] for r in group),
            false_accept=sum(r.get("accepted") is True and not r["expected"] for r in group),
            false_reject=sum(r.get("accepted") is False and r["expected"] for r in group),
            errors=sum("error" in r for r in group),
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="调用已配置的模型，会产生费用")
    parser.add_argument("--out", type=Path, default=Path("data/eval_runs/reliability.json"))
    args = parser.parse_args()
    if not args.live:
        parser.error("此评测需要 --live。离线回归请运行 unittest。")
    rows = asyncio.run(run(get_llm_client()))
    summary = summarize(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            dict(model=settings.llm_model, summary=summary, rows=rows), ensure_ascii=False, indent=2
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    if any(not row["correct"] for row in rows):
        raise SystemExit(1)

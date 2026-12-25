"""Resumable L4-only set builder. Never replace missing rewrites with originals."""

import argparse
import asyncio
import json
from pathlib import Path

from app.core.llm import get_llm_client
from app.eval.build_retrieval_set import _HARD_PARAPHRASE_PROMPT, _rewrite_one
from app.eval.dataset import sample_faqs


async def build(n, seed, out):
    records = sample_faqs(n, seed)
    client = get_llm_client()
    sem = asyncio.Semaphore(4)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = {r["faq_id"]: r for r in json.loads(out.read_text())} if out.exists() else {}
    if not rows.keys() <= {r.faq_id for r in records}:
        raise ValueError("请选择新的输出文件")

    async def one(r):
        if r.faq_id in rows and rows[r.faq_id]["question"] == r.question:
            return
        q = await _rewrite_one(client, r.question, _HARD_PARAPHRASE_PROMPT, sem)
        if not q or q == r.question:
            raise ValueError("改写失败")
        rows[r.faq_id] = dict(
            faq_id=r.faq_id, source=r.source, question=r.question, query=q, level="L4", negatives=[]
        )
        tmp = out.with_suffix(".partial")
        tmp.write_text(
            json.dumps(
                [rows[x.faq_id] for x in records if x.faq_id in rows], ensure_ascii=False, indent=2
            )
        )
        tmp.replace(out)

    for i in range(0, len(records), 8):
        await asyncio.gather(*(one(r) for r in records[i : i + 8]))
        print(len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("data/eval_runs/l4.json"))
    asyncio.run(build(**vars(p.parse_args())))

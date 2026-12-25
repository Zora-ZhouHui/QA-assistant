"""Measure online conditional reranking separately from full-pool reranking."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from statistics import mean

from app.config import settings
from app.eval.report import metadata
from app.services.faq_loader import load_all_faqs
from app.services.retrieval.pipeline import get_retriever


def main(source, out):
    samples = json.loads(source.read_text())
    ids = {r.faq_id for r in load_all_faqs()}
    r = get_retriever()
    if not settings.rerank_enabled or not r.ensure_sparse() or r._store.count_faq() != len(ids):
        raise RuntimeError("需要完整 FAQ 索引和 RERANK_ENABLED=true")
    rows = []
    for s in samples:
        if s["faq_id"] not in ids:
            raise ValueError(s["faq_id"])
        start = time.monotonic()
        result = r.retrieve(s["query"], 4, collections=("faq",), mode="hybrid", strict=True)
        values = [x["faq_id"] for x in result]
        rows.append(
            dict(
                id=s["faq_id"],
                rank=values.index(s["faq_id"]) + 1 if s["faq_id"] in values else 0,
                reranked="rerank_score" in result[0],
                ms=round((time.monotonic() - start) * 1000, 2),
            )
        )
        if len(rows) % 10 == 0:
            print(len(rows), flush=True)
    summary = dict(
        n=len(rows),
        reranked=sum(x["reranked"] for x in rows),
        top1=sum(x["rank"] == 1 for x in rows),
        top4=sum(x["rank"] > 0 for x in rows),
        mrr=mean(1 / x["rank"] if x["rank"] else 0 for x in rows),
        mean_ms=mean(x["ms"] for x in rows),
        p95_ms=sorted(x["ms"] for x in rows)[math.ceil(0.95 * len(rows)) - 1],
    )
    report = dict(
        **metadata(),
        set_sha256=hashlib.sha256(json.dumps(samples, sort_keys=True).encode()).hexdigest(),
        conditional=settings.rerank_conditional,
        limit=settings.rerank_candidates,
        min_score=settings.rerank_min_score,
        min_gap=settings.rerank_min_gap,
        summary=summary,
        rows=rows,
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(report, indent=2))
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path("app/eval/fixtures/l4_100.json"))
    p.add_argument("--out", type=Path, default=Path("data/eval_runs/v6/adaptive.json"))
    main(**vars(p.parse_args()))

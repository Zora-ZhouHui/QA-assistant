"""Evaluate routing separately from generation. --calibrate reads the indexed FAQ only."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from app.agent.policy import policy_for, search_text
from app.services.retrieval.admission import calibrated_backend, classify
from app.agent.routing import question_index
from app.config import settings
from app.services.faq_loader import load_all_faqs

FIXTURES = Path(__file__).parent / "fixtures"


def report(queries):
    routes = [policy_for(text, False, False) for text in queries]
    return dict(
        total=len(routes),
        required_kb=sum("kb_search" in r.required for r in routes),
        routes=dict(Counter("blocked" if r.blocked else r.reason for r in routes)),
    )


def metrics(rows, predict):
    tp, fp, tn, fn = (
        sum(r["positive"] == target and predict(r) == pred for r in rows)
        for target, pred in [(True, True), (False, True), (False, False), (True, False)]
    )
    return dict(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=tp / max(1, tp + fp),
        recall=tp / max(1, tp + fn),
        f1=2 * tp / max(1, 2 * tp + fp + fn),
        fpr=fp / max(1, tn + fp),
        fnr=fn / max(1, tp + fn),
    )


def fit(train):
    # Optimize the lower boundary for relevant queries. High confidence must also
    # retrieve the gold FAQ first, not merely be an in-domain query.
    low = max(
        (metrics(train, lambda r: r["score"] >= i / 100)["f1"], i / 100) for i in range(30, 81, 2)
    )[1]
    candidates = []
    for i in range(60, 96, 2):
        for j in range(1, 16):
            selected = [r for r in train if r["score"] >= i / 100 and r["gap"] >= j / 100]
            correct = sum(r["correct"] for r in selected)
            if i / 100 > low and len(selected) >= 8 and correct >= 0.9 * len(selected):
                candidates.append((len(selected), correct, i / 100, j / 100))
    if not candidates:
        raise ValueError("本轮没有满足最低样本数和首位命中率的高分区间，请保留证据复核")
    _, _, high, gap = max(candidates)
    return dict(low=low, high=high, gap=gap)


def evaluate(rows, thresholds):
    for row in rows:
        row["band"] = classify(row["hits"], **thresholds)["band"] if row["attempted"] else "bypass"
    selected = [r for r in rows if r["band"] == "high"]
    accepted = [r for r in rows if r["band"] in {"high", "medium"}]
    return dict(
        n=len(rows),
        bands=dict(Counter(r["band"] for r in rows)),
        required_only=metrics(rows, lambda r: r["required"]),
        skipped_by_overlap=dict(
            positives=sum(r["skipped"] and r["positive"] for r in rows),
            controls=sum(r["skipped"] and not r["positive"] for r in rows),
        ),
        search_attempt=metrics(rows, lambda r: r["attempted"]),
        admitted=metrics(rows, lambda r: r["band"] in ("high", "medium")),
        gold_in_admitted_top4=sum(r["gold_hit"] for r in accepted),
        positives=sum(r["positive"] for r in rows),
        high_top1_hits=sum(r["correct"] for r in selected),
        high_total=len(selected),
        mean_search_ms=round(sum(r["ms"] for r in rows) / len(rows), 2),
    )


def calibrate(l4, faq):
    from app.core.vectorstore import get_vector_store
    from app.services.retrieval.pipeline import get_retriever

    if not calibrated_backend():
        raise ValueError("校准需要默认的 BGE Dense 配置并关闭重排")
    controls = json.loads((FIXTURES / "routing_controls.json").read_text(encoding="utf-8"))
    groups = [[(r["query"], r["faq_id"]) for r in l4]]
    groups.extend([(text, None) for text in controls[key]] for key in ("outside", "bypass"))
    retriever = get_retriever()

    def search(q):
        return retriever.retrieve(
            q, 4, collections=("faq",), mode="dense", use_rerank=False, strict=True
        )

    if get_vector_store().faq_ids() != {r.faq_id for r in faq}:
        raise ValueError("FAQ 索引与题库不一致")
    search("预热")
    splits = [[], []]
    for group in groups:
        for i, (q, gold) in enumerate(group):
            started = perf_counter()
            route = policy_for(q, False, False)
            required = "kb_search" in route.required
            attempted = required or route.reason == "probe"
            hits = search(search_text(q)[:4096]) if attempted else []
            score = classify(hits)
            splits[i % 2].append(
                dict(
                    positive=gold is not None,
                    required=required,
                    attempted=attempted,
                    skipped=route.reason == "skip_probe",
                    gold_hit=any(hit["faq_id"] == gold for hit in hits),
                    correct=bool(hits and hits[0]["faq_id"] == gold),
                    hits=hits,
                    score=score.get("score", -1),
                    gap=score.get("gap") or 0,
                    ms=(perf_counter() - started) * 1000,
                )
            )
    thresholds = fit([r for r in splits[0] if r["hits"]])
    return dict(
        min_overlap=settings.route_min_overlap,
        fitted=thresholds,
        train=evaluate(splits[0], thresholds),
        holdout=evaluate(splits[1], thresholds),
        configured_holdout=evaluate(splits[1], {}),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    faq = load_all_faqs()
    if not faq or not settings.agent_policy:
        raise SystemExit("需要已加载的 FAQ 和已开启的策略层")
    # The benchmark always searches only the FAQ collection.
    question_index(settings.faqs_file).faq_only = True
    l4 = json.loads((FIXTURES / "l4_100.json").read_text("utf-8"))
    result = dict(faq=report(row.question for row in faq), l4=report(row["query"] for row in l4))
    if args.calibrate:
        result["calibration"] = calibrate(l4, faq)
    print(json.dumps(result, indent=2))

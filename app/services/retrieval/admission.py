"""统一管理本地检索的硬约束、候选准入和分数分档。"""

import math
import re

from app.config import settings
from app.services.retrieval.sparse import _tokenize
from app.services.scope import tags_for
from app.services.publication import publication

_CODE = re.compile(r"(?<![a-z0-9])[a-z]{2,}[-_]?\d{3,}(?![a-z0-9])", re.I)
_NOISE = frozenset(
    "的 了 呢 吗 吧 在 有 是 谁 怎么 什么 为什么 如何 多少 需要 哪些 解释 一下 介绍 请 一个 这个 那个 请问 和 与 什么时候 时候 是否 可以 进行 以及 针对 阐述 具体 通过 方式 主要 采用 判断 不同 区别 一次".split()
)


def codes(text):
    return set(_CODE.findall(text.casefold()))


def terms(text):
    return set(_tokenize(text)) - _NOISE


def valid_score(value, minimum):
    return type(value) in (float, int) and math.isfinite(value) and value >= minimum


def english_query(query):
    return not re.search(r"[一-鿿]", query) and len(re.findall(r"[A-Za-z]{2,}", query)) >= 2


def admit(query, rows, scope, required):
    """每个对比组单独准入。长问句可凭多个有效词进入核验，不能仅靠高 BM25 分。"""
    sparse = settings.retrieval_mode == "bm25"
    tokens = terms(query) if sparse else set()
    english = english_query(query)
    accepted = []
    for row in rows:
        text = row.get("text", "")
        if not text.strip() or (required and required - codes(text)):
            continue
        if row.get("collection") == "docs" and not publication(row.get("source", ""))["active"]:
            continue
        if scope:
            tags = tags_for(row.get("source", ""))
            if any(tags.get(k) != v for k, v in scope.items()):
                continue
            row = dict(row, scope=scope)
        if sparse:
            if not tokens or not valid_score(row.get("bm25_score"), settings.min_bm25):
                continue
            matched = tokens & terms(row.get("question", ""))
            if not matched:
                continue
            if query.strip() == row.get("question", "").strip():
                return [row]
            if len(matched) / len(tokens) < settings.min_term_coverage:
                anchors = [t for t in matched if len(t) > 1 and not t.isnumeric()]
                if len(anchors) < 2 or (len(anchors) == 2 and max(map(len, anchors)) < 3):
                    continue
                row = dict(row, requires_assessment=True)
        elif english and row.get("collection") == "faq":
            score = row.get("cosine", row.get("score"))
            if not valid_score(score, settings.faq_english_min_cosine):
                continue
            # Weak matches require a judge, even when the normal routing band is low.
            if score < max(settings.min_cosine, settings.route_min_score):
                row = dict(row, requires_assessment=True)
        elif not valid_score(row.get("cosine", row.get("score")), settings.min_cosine):
            continue
        accepted.append(row)
    return accepted


# Calibrated only on cosine scores from the public FAQ collection (see eval.run_routing).
def calibrated_backend():
    return (
        settings.agent_policy
        and settings.semantic_routing
        and settings.retrieval_mode == "dense"
        and settings.embedding_model == "BAAI/bge-small-zh-v1.5"
        and not settings.rerank_enabled
    )


def eligible(rows, *, can_assess):
    """对照模式或关闭证据检查时，不能让待核验资料直接进入生成。"""
    if can_assess:
        return rows
    return [row for row in rows if not row.get("requires_assessment")]


def classify(rows, low=None, high=None, gap=None):
    """The band estimates retrieval relevance, not factual correctness."""
    if not rows:
        return dict(band="empty")
    if any(r.get("requires_assessment") for r in rows):
        return dict(band="medium")
    if not calibrated_backend() or any(
        r.get("collection") != "faq"
        or type(r.get("score")) not in (int, float)
        or not math.isfinite(r["score"])
        for r in rows
    ):
        return dict(band="uncalibrated")
    top = rows[0]["score"]
    margin = round(top - rows[1]["score"], 4) if len(rows) >= 2 else None
    low = settings.route_min_score if low is None else low
    high = settings.route_high_score if high is None else high
    gap = settings.route_min_gap if gap is None else gap
    band = "medium"
    if top < low:
        band = "low"
    elif top >= high and margin is not None and margin >= gap:
        band = "high"
    return dict(band=band, score=top, gap=margin)

"""CPU-only FAQ routing. Route to retrieval, never return an answer from this index."""

import math
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache

from app.config import settings
from app.services.faq_loader import load_all_faqs

# Topic alone is not a lookup intent (e.g. "把 RAG 翻译成中文").
_TOPIC = re.compile(
    r"(?<![a-z0-9])(?:agents?|rag|langgraph|langchain|llm|mcp|embedding|dsl)(?![a-z0-9])|大模型|智能体|大语言模型|向量检索|混合检索|跨端框架|查询改写|上下文工程|工具调用|深度学习|注意力机制|强化学习",
    re.I,
)
_QUESTION = re.compile(
    r"怎么|如何|什么|为什么|哪[些个]|是否|区别|原理|比较|对比|介绍|解释|机制|优缺点|策略|方案|设计|[?？]|\b(?:how|what|why)\b",
    re.I,
)
_NOT_LOOKUP = re.compile(
    r"翻译|润色|改写(?!是什么|的|如何)|写首|写一首|总结以下|仅根据下文|不要检索|不要搜索|直接回答|不要查|不查|禁止检索|无需检索|只用你自己的知识"
)
# Split before making character pairs. Matching the question template alone
# ("如何", "有什么区别") says little about whether the subject is in this KB.
_BOILERPLATE = re.compile(
    r"为什么|如何|什么|哪些|请|介绍|一下|阐述|解释|为何|怎样|怎么|是否|区别|比较|之间|主要|有什么|有何|原因|原理|不同|有哪些|作用|[的是在和了与给让为有]"
)
_INTERVIEW_NOTE = re.compile(r"[（(][^()（）]{0,30}(?:面试|[一二三四]面)[）)]\s*$")


def normalize(text):
    text = _INTERVIEW_NOTE.sub("", text.strip())
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def pairs(text):
    return {text[i : i + 2] for i in range(len(text) - 1)}


class QuestionIndex:
    def __init__(self, questions):
        # Startup confirms that no unrepresented document collection is active.
        self.faq_only = False
        self.questions = set()
        self.postings = defaultdict(list)
        self.sizes = []
        for question in questions:
            key = normalize(question)
            if not key or key in self.questions:
                continue
            self.questions.add(key)
            grams = pairs(key)
            for gram in grams:
                self.postings[gram].append(len(self.sizes))
            self.sizes.append(len(grams))

    def topic_overlap(self, text):
        """Fraction of distinct content bigrams present anywhere in the FAQ titles."""
        key = normalize(text)
        if not self.postings or re.search(r"[a-z0-9]", key):
            return None  # retain potential identifiers, acronyms and error codes
        grams = {g for part in _BOILERPLATE.split(key) for g in pairs(part)}
        if len(grams) < 2:
            return None
        return sum(g in self.postings for g in grams) / len(grams)

    def match(self, text):
        if not text or len(text) > 4096:
            return None
        key = normalize(text)
        if key in self.questions:
            return "faq_exact"
        if len(text) > 512 or _NOT_LOOKUP.search(text):
            return None
        if len(key) >= 8:
            grams = pairs(key)
            hits = Counter(i for g in grams for i in self.postings.get(g, ()))
            # Dice similarity of unique adjacent character pairs, not a relevance score.
            if any(
                n >= 6 and 2 * n >= 0.72 * (len(grams) + self.sizes[i]) for i, n in hits.items()
            ):
                return "faq_overlap"
        if _TOPIC.search(text) and _QUESTION.search(text):
            return "domain_question"
        return None


@lru_cache(maxsize=1)
def question_index(path):
    return QuestionIndex(row.question for row in load_all_faqs(path))


# Calibrated only on cosine scores from the public FAQ collection (see eval.run_routing).
def calibrated_backend():
    return (
        settings.agent_policy
        and settings.semantic_routing
        and settings.retrieval_mode == "dense"
        and settings.embedding_model == "BAAI/bge-small-zh-v1.5"
        and not settings.rerank_enabled
    )


def internal_question(text):
    return bool(re.search(r"公司内部|我们公司|我司|内部工单|历史工单|自研框架|内部框架", text))


def intent(text):
    text = text.strip()
    if re.fullmatch(r"(你好|您好|早上好|谢谢|多谢|再见|hi|hello)[！!。~ ]*", text, re.I):
        return "direct"
    if re.search(
        r"只根据下文|仅根据下文|仅使用下文|(?:^|请|帮我|为我)(?:翻译|润色|总结以下|写一首|写首|改写(?:一下|这|以下))|(?:把|将).{1,150}(?:翻译|润色|改写)",
        text,
    ):
        return "direct"
    if re.search(r"报错|故障|排查|修复|不生效|错误码|崩溃|兼容性|失败原因", text):
        return "diagnose"
    if (
        len(text) <= 1024
        and not _NOT_LOOKUP.search(text)
        and (
            _QUESTION.search(text)
            or re.search(r"阐述|分析|剖析|讲解|说明|分享|构建|梳理|为何|怎样|报错|故障|异常", text)
        )
    ):
        return "knowledge"
    return "model"


def classify(rows, low=None, high=None, gap=None):
    """The band estimates retrieval relevance, not factual correctness."""
    if not rows:
        return dict(band="empty")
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

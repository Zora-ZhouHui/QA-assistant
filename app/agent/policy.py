"""用户原话和服务开关决定来源权限。知识匹配只能在许可范围内安排检索。"""

import re
from dataclasses import dataclass

from app.services.retrieval.admission import calibrated_backend, codes, english_query
from app.agent.routing import (
    intent,
    internal_question,
    question_index,
)
from app.config import settings
from app.services.scope import update_business


@dataclass(frozen=True)
class TaskPolicy:
    web: bool
    required: tuple[str, ...]
    blocked: str = ""
    kb: bool = True
    reason: str = "model"
    overlap: float | None = None


_ACTION = r"(?:根据|依据|基于|查阅|检索|查询|参考|搜索|查看|看|查|使用|用|限)"
_SOURCE = r"(?:公司)?(?:内部|本地|私有)?(?:知识库|题库|文档|资料|FAQ)"
_LOCAL = _ACTION + r"(?:一下)?" + _SOURCE
_DENY = r"(?:不要|不必|不许|不|不用|禁止|无需|别|请勿|不得|不允许|不能|不可)"


def search_text(query):
    """去掉开头的来源要求，避免指令中的“知识库”等词主导召回。"""
    return re.sub(
        r"^请?(?:仅|只)?(?:能)?" + _LOCAL + r"(?:来)?(?:回答)?[：:，,\s]*",
        "",
        query,
        count=1,
        flags=re.I,
    ).strip()


def split_queries(query, question, budget):
    """只拆有明确问句边界的本地查询。保留历史主题和筛选前缀，预算不足时整句检索。"""
    original = search_text(query)
    task = search_text(question)
    if (
        len(original) > 4096
        or budget < 2
        or not task
        or not original.endswith(task)
        or "://" in task
        or "`" in task
        or len(codes(task)) > 1
    ):
        return []
    prefix = original.removesuffix(task)
    parts = []
    seen = set()
    for raw in re.split(r"(?<=[？?])|[；;\n]+", task):
        clause = search_text(raw.strip(" ，,。？?\t"))
        key = " ".join(clause.casefold().split())
        if not key or key in seen:
            continue
        if not raw.endswith(("?", "？")) and intent(clause) not in {"knowledge", "diagnose"}:
            return []
        if len(key) < 3 or len(parts) >= min(3, budget):
            return []
        seen.add(key)
        parts.append(prefix + clause)
    return parts if len(parts) > 1 else []


def retry_query(query):
    """首次查库空结果时做一次本地改写。无实质变化时不重试。"""
    # 筛选条件由工具参数独立传递，去掉检索词中的重复标签。
    text = re.sub(r"^(?:(?:platform|component|version)=(?:\[[^\]]+\]|\S+)\s+)+", "", query)
    text = re.sub(r"(?:请问|请介绍一下|请解释一下|如何|怎么|怎样|是什么|是多少|有哪些)", " ", text)
    text = text.replace("点击回调", "点击事件绑定")
    text = " ".join(text.split()).strip(" ，。？！,?!")
    if not text or text == " ".join(query.split()).strip(" ，。？！,?!"):
        return ""
    return text


def policy_for(text, web, has_image, *, screenshot=False, protect_probe=False, explicit_only=False):
    original = text
    text = re.sub(r"\s+", "", text)
    local_only = re.search(r"(?:仅|只)(?:能)?" + _LOCAL, text, re.I)
    local = re.search(_LOCAL, text, re.I)
    no_search = re.search(_DENY + r"(?:进行)?(?:检索|搜索|查找)(?:[，。！,!?？]|$)", text)
    kb = not (
        no_search or re.search(_DENY + r"(?:" + _ACTION + r")?(?:一下)?" + _SOURCE, text, re.I)
    )
    network = r"(?:联网|上网|网络|外网|互联网|网页|web_search)"
    web_only = re.search(r"(?:只|仅)(?:能)?(?:使用|用|查|看)?" + network, text, re.I)
    deny_web = re.search(_DENY + r"(?:使用|用|进行|访问|调用|查|通过)?" + network, text, re.I)
    web = bool(settings.web_search_allowed and web and not (no_search or local_only or deny_web))
    if (web_only and not web) or (local_only and not kb):
        return TaskPolicy(False, (), "来源要求冲突，请调整来源或开启联网。", False, "blocked")
    if web_only:
        kb = False
    if not settings.agent_policy:
        return TaskPolicy(web, (), kb=kb)
    required = []
    if local and kb:
        required.append("kb_search")
    if web_only or re.search(
        r"(?:今天|今日|最新|实时).{0,12}(?:新闻|资讯|行情|发布|版本|价格|排名|政策)", text
    ):
        if not web:
            return TaskPolicy(False, (), "当前禁止联网，无法核实时效信息。请提供来源或允许联网。")
        required.append("web_search")
    if re.search(r"(?:刚才|上次|之前|上一张|重看).{0,8}(?:截图|图片|图中|图里)", text):
        if not has_image:
            return TaskPolicy(web, (), "没有找到此前的截图，请重新上传。")
        required.append("vision_lookup")
    if required:
        return TaskPolicy(web, tuple(required), kb=kb, reason="explicit")
    if explicit_only:
        return TaskPolicy(web, (), kb=kb)
    if not screenshot:
        task = intent(original)
        if task == "direct":
            return TaskPolicy(False, (), kb=False, reason="direct")
    if kb and not screenshot:
        if internal_question(original):
            return TaskPolicy(web, ("kb_search",), reason="internal")
        index = question_index(settings.faqs_file)
        matched = index.match(original)
        if matched:
            return TaskPolicy(web, ("kb_search",), kb=True, reason=matched)
        if task == "diagnose":
            return TaskPolicy(web, ("kb_search",), reason="diagnose")
        if task == "knowledge" and calibrated_backend():
            overlap = None
            if index.faq_only and settings.route_min_overlap and not protect_probe and not english_query(original):
                overlap = index.topic_overlap(original)
                if overlap is not None and overlap < settings.route_min_overlap:
                    return TaskPolicy(web, (), kb=False, reason="skip_probe", overlap=overlap)
            return TaskPolicy(web, (), reason="probe", overlap=overlap)
    return TaskPolicy(web, (), kb=kb)


def prior_business(memory):
    if not memory or memory.business:
        return memory.business if memory else {}
    # 兼容升级前没有结构化状态的窗口，不能让旧轮次的冲突阻断新问题。
    previous = {}
    for msg in memory.messages:
        if msg["role"] == "user":
            try:
                previous = update_business(search_text(msg["content"]), previous)
            except ValueError:
                previous = {}
    return previous


def contextual_query(query, memory, business=None):
    if not settings.query_rewrite:
        return query
    current = search_text(query)
    if business is None:
        business = update_business(current, prior_business(memory))
    tags = " ".join(f"{key}={value}" for key, value in business.get("scope", {}).items())
    topic = business.get("topic", "")
    inherited = topic if topic and topic not in current else ""
    if tags or inherited:
        return " ".join(part for part in (tags, inherited, current) if part)
    return query

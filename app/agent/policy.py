"""只把用户的明确要求转为硬约束，图片解析、工具结果不授予权限。"""

import re
from dataclasses import dataclass

from app.config import settings


@dataclass(frozen=True)
class TaskPolicy:
    web: bool
    required: tuple[str, ...]
    blocked: str = ""
    kb: bool = True


_ACTION = r"(?:根据|依据|基于|查阅|检索|查询|参考|搜索|查看|看|查|使用|用|限)"
_SOURCE = r"(?:公司)?(?:内部|本地)?(?:知识库|题库|文档|资料|FAQ)"
_LOCAL = _ACTION + r"(?:一下)?" + _SOURCE
_DENY = r"(?:不要|不用|禁止|无需|别|请勿|不得|不允许|不能|不可)"


def search_text(query):
    """去掉开头的来源要求，避免指令中的“知识库”等词主导召回。"""
    return re.sub(
        r"^请?(?:仅|只)?(?:能)?" + _LOCAL + r"(?:来)?(?:回答)?[：:，,\s]*",
        "",
        query,
        count=1,
        flags=re.I,
    ).strip()


def policy_for(text, web, has_image):
    text = re.sub(r"\s+", "", text)
    local_only = re.search(r"(?:仅|只)(?:能)?" + _LOCAL, text, re.I)
    local = re.search(_LOCAL, text, re.I)
    kb = not re.search(_DENY + r"(?:" + _ACTION + r")?(?:一下)?" + _SOURCE, text, re.I)
    if not kb:
        local = None
    web = bool(
        web
        and not (local_only and local)
        and not re.search(
            r"(?:不(?:要|许|得|能|用|允许)?|禁止|无需|别|请勿|不可)(?:使用|进行|访问|调用)?(?:联网|上网|网络搜索|网页搜索|外网|互联网|web_search)",
            text,
        )
    )
    if not settings.agent_policy:
        return TaskPolicy(web, (), kb=kb)
    required = []
    if local:
        required.append("kb_search")
    if re.search(r"(?:今天|今日|最新|实时).{0,12}(?:新闻|资讯|行情|发布)", text):
        if not web:
            return TaskPolicy(False, (), "当前禁止联网，无法核实时效信息。请提供来源或允许联网。")
        required.append("web_search")
    if re.search(r"(?:刚才|上次|之前|上一张|重看).{0,8}(?:截图|图片|图中|图里)", text):
        if not has_image:
            return TaskPolicy(web, (), "没有找到此前的截图，请重新上传。")
        required.append("vision_lookup")
    return TaskPolicy(web, tuple(required), kb=kb)


_FOLLOW = re.compile(
    r"^(?:那|它|这个|这种|该|上述|他|还有呢|继续|为什么呢|具体呢|前者|后者|换成|如果换|再说|第二个|分别呢)|^(?:iOS|Android|Web|v[\d.]+)呢",
    re.I,
)


def contextual_query(query, memory):
    current = search_text(query)
    if not settings.query_rewrite or not memory or not _FOLLOW.search(current):
        return query
    turns = []
    for m in reversed(memory.messages):
        if m["role"] != "user" or not isinstance(m["content"], str):
            continue
        text = search_text(m["content"])
        if not text or text == current:
            continue
        turns.append(text[:240])
        if not _FOLLOW.search(text) or len(turns) == 3:
            break
    if not turns:
        return query
    return " ".join([*reversed(turns), current])

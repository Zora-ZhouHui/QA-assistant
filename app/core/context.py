"""文本预算以 UTF-8 字节保守估计，预留消息包装和输出。"""

import json
import re

from app.config import settings


class ContextFull(ValueError):
    pass


def estimate(messages, tools=None):
    return (
        128 + 12 * len(messages) + len(json.dumps([messages, tools], ensure_ascii=False).encode())
    )


def input_limit():
    return settings.context_tokens - settings.output_tokens


def fit_evidence(sources, render, tools=None):
    """按实际封装后的请求估算预算，保留每个来源的编号。返回消息和实际入模的片段。"""
    limit = input_limit()
    full = render(sources)
    if estimate(full, tools) <= limit:
        return full, sources
    # 共享长度上限。短资料用不完的空间留给长资料，计入转义和片段编号开销。
    lo, hi = 32, max(map(len, sources.values()), default=0)
    best = None
    while lo <= hi:
        width = (lo + hi) // 2
        clipped = {
            key: text[:width] if len(text) <= width else text[:width] + "…[截断]"
            for key, text in sources.items()
        }
        messages = render(clipped)
        if estimate(messages, tools) <= limit:
            best = messages, clipped
            lo = width + 1
        else:
            hi = width - 1
    if best is None:
        raise ContextFull("问题和必要证据超过上下文预算，请缩短问题或分步提问。")
    return best


def fit(messages, tools=None):
    limit = input_limit()
    if estimate(messages, tools) <= limit:
        return messages
    current = max(i for i, m in enumerate(messages) if m["role"] == "user")
    # 先丢弃旧轮次，完整保留当前问题和 tool_call_id 配对。
    result = [messages[0], *[dict(m) for m in messages[current:]]]
    if estimate(result, tools) <= limit:
        for i in range(current - 1, 0, -1):
            if messages[i]["role"] != "user":
                continue
            attempt = [messages[0], *messages[i:]]
            if estimate(attempt, tools) > limit:
                break
            result = attempt
        return result
    # 一个工具回复可以携带多份资料，按资料裁剪，避免第一份长文吃掉后续来源。
    blocks = {}
    for i, message in enumerate(result):
        if message["role"] == "tool":
            blocks[i] = re.split(r"\n\n(?=【资料\d+】|\[资料\d+\])", message["content"])
    if not blocks:
        raise ContextFull("当前问题或工具调用超过上下文预算，请缩短问题或分步提问。")

    def render(parts):
        packed = list(result)
        for i, items in blocks.items():
            packed[i] = dict(result[i], content="\n\n".join(parts[i, j] for j in range(len(items))))
        return packed

    sources = {(i, j): text for i, items in blocks.items() for j, text in enumerate(items)}
    return fit_evidence(sources, render, tools)[0]

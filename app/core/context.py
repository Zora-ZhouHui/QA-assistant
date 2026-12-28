"""文本预算以 UTF-8 字节保守估计，预留消息包装和输出。"""

import json

from app.config import settings


class ContextFull(ValueError):
    pass


def estimate(messages, tools=None):
    return (
        128 + 12 * len(messages) + len(json.dumps([messages, tools], ensure_ascii=False).encode())
    )


def fit(messages, tools=None):
    limit = settings.context_tokens - settings.output_tokens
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
    replies = [m for m in result if m["role"] == "tool"]
    if replies:
        originals = [m["content"] for m in replies]
        for m in replies:
            m["content"] = ""
        share = (limit - estimate(result, tools)) // len(replies)
        if share >= 256:
            for m, text in zip(replies, originals):
                lo, hi = 0, len(text)
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if len(json.dumps(text[:mid], ensure_ascii=False).encode()) <= share - 24:
                        lo = mid
                    else:
                        hi = mid - 1
                m["content"] = text[:lo] + ("…[截断]" if lo < len(text) else "")
            if estimate(result, tools) <= limit:
                return result
    raise ContextFull("当前问题或工具调用超过上下文预算，请缩短问题或分步提问。")

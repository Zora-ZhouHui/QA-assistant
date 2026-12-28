"""本地检索入口。历史和案例由用户显式选择，模型只能提供查询词。"""

import logging
from typing import Any, Dict

from app.agent.state import tool_query
from app.config import settings
from app.services.cases import recall as recall_cases
from app.services.memory import get_memory_service
from app.services.scope import expand_scope
from app.services.retrieval.admission import admit, codes
from app.services.rag import get_rag_service

KB_SEARCH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "kb_search",
        "description": "检索本地知识库（Agent 面试题、深度学习文档等已入库资料）。"
        "当问题可能涉及本知识库收录的主题时调用；"
        "通用知识、闲聊、与本知识库无关的问题不要调用。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "检索关键词，用能体现问题主题的词组，不要用完整句子",
                }
            },
            "required": ["query"],
        },
    },
}


async def run_kb_search(
    arguments: str,
    *,
    top_k: int | None = None,
    scope=None,
    recall="",
    session_id=None,
    required_codes=(),
) -> Dict[str, Any]:
    query = tool_query(arguments)
    if not query:
        return {"output": "错误：缺少有效的检索词 query。", "kb_results": []}

    try:
        limit = top_k or settings.top_k
        identifiers = codes(query).union(required_codes)
        if recall == "history":
            hits = await get_memory_service().history(session_id, query, limit)
            return {"kb_results": hits, "output": "" if hits else "未找到匹配的历史原文。"}
        if recall == "cases":
            hits = await recall_cases(query, scope or {}, limit, identifiers)
            return {"kb_results": hits, "output": "" if hits else "未找到匹配的已确认案例。"}
        groups = expand_scope(scope or {})
        if len(groups) > limit:
            return {"error": "incomplete_comparison", "output": "请提高检索条数或减少对比条件。"}
        results = []
        for group in groups:
            rows = await get_rag_service().search(query, limit // len(groups), scope=group or None)
            accepted = admit(query, rows, group, identifiers)
            if not accepted:
                if any(r.get("unavailable_collections") for r in rows):
                    return {
                        "error": "unavailable",
                        "output": "部分知识源不可用。",
                        "kb_results": [],
                    }
                if len(groups) > 1:
                    return {
                        "error": "incomplete_comparison",
                        "output": "缺少部分对比条件的资料。",
                        "kb_results": [],
                    }
                if rows:
                    return {
                        "error": "low_relevance",
                        "output": "可用资料相关性不足。",
                        "kb_results": [],
                    }
            results.extend(accepted)
    except Exception:
        logging.exception("本地检索失败")
        return {"error": "unavailable", "output": "检索服务不可用，请说明限制。"}

    if not results:
        return {
            "output": f'检索"{query}"没有命中本地知识库资料。'
            "可换一组关键词重试，或基于已有知识回答并说明未检索到相关资料。",
            "kb_results": [],
        }
    return {"output": "", "kb_results": results}

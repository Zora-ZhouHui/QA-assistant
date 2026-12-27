"""kb_search 工具：本地知识库向量检索。

与 web_search 同构：schema + 异步执行入口。
执行委托给 services/rag 层（RAGService.search），本文件不关心 embedding/向量库细节。

返回约定（供 loop.py 统一处理）：
  kb_results 非空 → loop 给结果接续编号后回灌模型 + 推送前端（sources 事件）；
  kb_results 为空 → output 文本（错误/空结果说明）直接回灌给模型降级。
"""

import json
import re
import logging
from typing import Any, Dict

from app.config import settings
from app.services.rag import get_rag_service

_CODE = re.compile(r"(?<![a-z0-9])[a-z]{2,}[-_]?\d{3,}(?![a-z0-9])", re.I)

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


async def run_kb_search(arguments: str, *, top_k: int | None = None, scope=None) -> Dict[str, Any]:
    try:
        query = str(json.loads(arguments or "{}").get("query") or "").strip()
    except json.JSONDecodeError:
        query = ""
    if not query:
        return {"output": "错误：缺少有效的检索词 query。", "kb_results": []}

    try:
        results = await get_rag_service().search(query, top_k or settings.top_k, scope=scope)
    except Exception:
        logging.exception("本地检索失败")
        return {"error": "unavailable", "output": "检索服务不可用，请说明限制。"}

    if results:
        # 类似 ERR9001 的精确标识不能靠“如何配置”等共享词通过。
        identifiers = set(_CODE.findall(query.lower()))

        def relevant(row):
            if identifiers and not identifiers.issubset(_CODE.findall(row.get("text", "").lower())):
                return False
            if settings.retrieval_mode == "bm25":
                from app.services.retrieval.faq_bm25 import term_coverage

                return (
                    row.get("bm25_score", 0) >= settings.min_bm25
                    and term_coverage(query, row.get("question", "")) >= settings.min_term_coverage
                )
            return row.get("cosine", row.get("score", -1)) >= settings.min_cosine

        accepted = [row for row in results if relevant(row)]
        if not accepted:
            reason = "unavailable" if results[0].get("unavailable_collections") else "low_relevance"
            return {"error": reason, "output": "可用资料相关性不足。", "kb_results": []}
        results = accepted
    if not results:
        return {
            "output": f'检索"{query}"没有命中本地知识库资料。'
            "可换一组关键词重试，或基于已有知识回答并说明未检索到相关资料。",
            "kb_results": [],
        }
    return {"output": "", "kb_results": results}

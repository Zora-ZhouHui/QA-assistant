"""稠密检索：包装 VectorStore，复用既有的余弦相似度检索。

只负责"候选生成"这一件事，不做融合、不做重排——那些在 pipeline 里组合。
查询向量由调用方（pipeline）算好传入，避免同一 query 重复向量化。
"""

import logging
from typing import List, Optional

from app.core.vectorstore import VectorStore
from app.services.retrieval.base import Candidate


class DenseRetriever:
    def __init__(self, store: VectorStore) -> None:
        self._store = store

    def retrieve(
        self,
        query_vector: List[float],
        k: int,
        collections: Optional[tuple] = None,
        doc_ids=None,
    ) -> List[Candidate]:
        """按余弦相似度返回 top_k。两表各自召回后按 score 合并——即稠密侧的单一排名。"""
        collections = collections or ("docs", "faq")
        pool = max(k, 1)
        items: List[Candidate] = []
        failed = []
        for name in collections:
            try:
                query = self._store.query if name == "docs" else self._store.query_faq
                items.extend(
                    query(query_vector, pool, doc_ids)
                    if name == "docs" and doc_ids is not None
                    else query(query_vector, pool)
                )
            except Exception:
                logging.exception("检索集合失败 %s", name)
                failed.append(name)
        if failed:
            if not items:
                raise RuntimeError("检索服务不可用")
            for item in items:
                item["unavailable_collections"] = failed
        items.sort(key=lambda x: x.get("score", 0.0), reverse=True)
        return items[:pool]

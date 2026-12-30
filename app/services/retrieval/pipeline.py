"""检索管线：候选池构建（稠密 + 稀疏并集）→ Cross-Encoder 重排。

对外唯一入口是 retrieve()，上层（rag.RAGService.search）只调它，
kb_search 工具与 agent loop 完全不知道内部有几路召回、是否重排。

在线重排受容量与候选上限约束，离线全量重排实验不截断候选。

降级策略（与项目整体一致）：
  - retrieval_mode=dense            → 只走稠密，退化为改造前的行为；
  - BM25 依赖缺失 / 构建失败         → 只用稠密；
  - 重排模型缺失 / 加载失败          → 记日志并跳过重排，回退到稠密序；
  显式 rrf 模式缺少稀疏索引时报告错误。
"""

import logging
import threading
import time
from functools import lru_cache
from typing import List, Optional

from app.config import settings
from app.core.capacity import rerank_gate
from app.core.embeddings import get_embedder
from app.core.vectorstore import get_vector_store
from app.services.retrieval.base import Candidate, candidate_id
from app.services.retrieval.rerank import RerankUnavailable, get_reranker
from app.services.retrieval.sparse import get_bm25_index

logger = logging.getLogger("app.retrieval")


def _dot(a: List[float], b: List[float]) -> float:
    """归一化向量的余弦相似度=点积（embedder 输出已 normalize）。"""
    return sum(x * y for x, y in zip(a, b))


def confident(pool):
    if len(pool) < 2:
        return False
    best = pool[0]["score"]
    return (
        best >= settings.rerank_min_score
        and best - max(it["score"] for it in pool[1:]) >= settings.rerank_min_gap
    )


def reciprocal_rank_fusion(*rankings):
    """只用名次合并，不把不同检索器的原始分数相加。"""
    fused = {}
    for ranking in rankings:
        for rank, candidate in enumerate(ranking, 1):
            key = candidate_id(candidate)
            item = fused.setdefault(key, dict(candidate, rrf_score=0.0))
            item["rrf_score"] += 1 / (60 + rank)
    return sorted(fused.values(), key=lambda row: -row["rrf_score"])


class HybridRetriever:
    def __init__(self) -> None:
        self._build_lock = threading.Lock()
        self._retry_after = 0.0
        self._store = get_vector_store()
        self._embedder = get_embedder()
        self._sparse = get_bm25_index()

    # ---------- 稀疏索引 ----------
    def ensure_sparse(self, *, refresh=False) -> bool:
        """失败后等待冷却，显式刷新立即重试。等待锁的请求也要重新检查。"""
        with self._build_lock:
            if not refresh:
                if time.monotonic() < self._retry_after:
                    return False
                # A failed full read may leave an older, now stale index in memory.
                if not self._retry_after and self._sparse.is_built():
                    return True
            try:
                ok = self._build_sparse()
            except Exception:
                logger.exception("BM25 全量读取或构建失败")
                ok = False
            self._retry_after = 0.0 if ok else time.monotonic() + settings.sparse_retry_seconds
            return ok

    def _build_sparse(self):
        items = self._store.iter_all()
        ok = self._sparse.build(items)
        if ok:
            logger.info("BM25 稀疏索引构建完成：%d 条", len(items))
        return ok

    # ---------- 主流程 ----------
    def retrieve(
        self,
        query: str,
        top_k: int,
        collections: Optional[tuple] = None,
        mode: Optional[str] = None,
        use_rerank: Optional[bool] = None,
        strict: bool = False,
        scope=None,
        *,
        full_rerank: bool = False,
    ) -> List[Candidate]:
        collections = collections or ("docs", "faq")
        mode = (mode or settings.retrieval_mode or "dense").strip().lower()
        use_rerank = settings.rerank_enabled if use_rerank is None else use_rerank

        doc_ids = None
        if scope or "docs" in collections:
            from app.services.indexer import load_manifest
            from app.services.publication import publication

            entries = load_manifest().list_all()
            if scope:
                collections = ("docs",)
            if scope or entries or settings.manifest_file.exists():
                doc_ids = {
                    e["doc_id"] for e in entries
                    if (scope or {}).items() <= e.get("tags", {}).items()
                    and publication(e.get("source", ""))["active"]
                }
                if not doc_ids and "faq" not in collections:
                    return []
        # 查询向量只算一次，稠密侧与"补分"复用
        start = time.perf_counter()
        query_vec = self._embedder.embed_query(query)

        embedded = time.perf_counter()
        # Dense top-k needs at most k hits per collection. Only expand for fusion/reranking.
        k = (
            top_k
            if mode == "dense" and not use_rerank
            else max(top_k, settings.retrieval_candidate_k)
        )
        if doc_ids is not None:
            from app.services.retrieval.dense import DenseRetriever

            pool = DenseRetriever(self._store).retrieve(query_vec, k, collections, doc_ids)
        else:
            pool = self._store.query_all(query_vec, k, collections)
        failed = pool[0].get("unavailable_collections", []) if pool else []
        if failed:
            if strict:
                raise RuntimeError("检索实验中集合不可用")
            collections = tuple(c for c in collections if c not in failed)

        dense_done = time.perf_counter()
        # 稀疏只扩池：把稠密没召回、但词面精确命中的候选补进池子，
        # 让重排器有机会把它们提上来（不改动已有候选的稠密排序）
        if mode in {"hybrid", "rrf"}:
            if not self.ensure_sparse():
                if strict or mode == "rrf":
                    raise RuntimeError(f"{mode.upper()} 需要可用的 BM25 索引")
            else:
                sparse = self._sparse.search(
                    query, settings.retrieval_candidate_k, collections, doc_ids
                )
                if mode == "rrf":
                    pool = reciprocal_rank_fusion(pool, sparse)
                else:
                    seen = {candidate_id(it) for it in pool}
                    for item in sparse:
                        key = candidate_id(item)
                        if key not in seen:
                            seen.add(key)
                            pool.append(item)

        # 展示用分：稀疏独有候选没有余弦分，按其"与稠密同口径"的文本补算，
        # 保证前端看到的 score 始终是可比的 0~1 相似度
        sparse_done = time.perf_counter()
        # 清除失配项后再取 top_k，RRF 可从后面的有效结果补齐。
        self._fill_cosine(pool, query_vec, strict=strict)
        logger.debug(
            "mode=%s embed_ms=%.2f dense_ms=%.2f fusion_ms=%.2f fill_ms=%.2f",
            mode,
            (embedded - start) * 1000,
            (dense_done - embedded) * 1000,
            (sparse_done - dense_done) * 1000,
            (time.perf_counter() - sparse_done) * 1000,
        )

        if mode == "hybrid":
            pool.sort(key=lambda item: item["score"], reverse=True)
        for row in pool:
            row["cosine"] = row.get("score", -1)
            if failed:
                row["unavailable_collections"] = failed
        if use_rerank and pool:
            # Explicit offline experiments always rank the full pool.
            if (
                not full_rerank
                and settings.rerank_conditional
                and (len(pool) == 1 or confident(pool))
            ):
                return pool[:top_k]
            candidates = pool if full_rerank else pool[: max(top_k, settings.rerank_candidates)]
            if not rerank_gate.acquire(timeout=settings.resource_wait_seconds if strict else 0):
                if strict:
                    raise RerankUnavailable("重排容量不足")
                logger.warning("重排繁忙，保留初排结果")
                return pool[:top_k]
            try:
                return get_reranker().rerank(query, candidates, top_k)
            except RerankUnavailable:
                if strict:
                    raise
                logger.warning("重排不可用，保留初排结果")
            finally:
                rerank_gate.release()
        return pool[:top_k]

    # ---------- 内部 ----------
    def _fill_cosine(self, items: List[Candidate], query_vec: List[float], *, strict=False) -> None:
        """按 collection 批量取已入库向量，避免反复编码长文本。"""
        for collection in ("docs", "faq"):
            missing = [
                it for it in items if it.get("collection") == collection and it.get("score") is None
            ]
            if missing:
                try:
                    vectors = self._store.stored_embeddings(
                        collection, [it["id"] for it in missing]
                    )
                except Exception:
                    if strict:
                        raise
                    logger.exception("无法读取 %s 稀疏候选的向量，保留已有分数的候选", collection)
                    continue
                for item in missing:
                    vector = vectors.get(item["id"])
                    if vector is not None and len(vector) == len(query_vec):
                        item["score"] = round(float(_dot(query_vec, vector)), 4)
        invalid = sum(it.get("score") is None for it in items)
        if invalid:
            if strict:
                raise RuntimeError("稀疏索引与向量库不一致")
            logger.warning("跳过 %d 条缺失向量或维度异常的稀疏候选", invalid)
            items[:] = [it for it in items if it.get("score") is not None]


@lru_cache
def get_retriever() -> HybridRetriever:
    return HybridRetriever()


def build_sparse_index() -> bool:
    """启动时预热 BM25 索引（在 lifespan 里放线程池调用）。

    只有 hybrid 和 rrf 模式才会用到稀疏扩池；dense 模式跳过构建，避免无谓的
    中文分词与建索引开销（重排关闭时稀疏对 top_k 结果无影响）。
    """
    if (settings.retrieval_mode or "dense").strip().lower() not in {"hybrid", "rrf"}:
        logger.info("当前模式跳过 BM25 索引预热")
        return False
    return get_retriever().ensure_sparse(refresh=True)

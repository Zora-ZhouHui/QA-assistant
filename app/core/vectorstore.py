"""向量库封装：Chroma 本地持久化模式。

向量由 app.core.embeddings 预先算好后传入，Chroma 只负责存储和相似度检索，
数据落盘在 data/chroma/ 目录，重启服务后知识库仍然存在。

两个 collection：
  docs —— 长文档切片（每篇文档多片，metadata 带 doc_id/chunk_index）
  faq  —— 一问一答的 Q&A 对（每条一片，metadata 带 faq_id/question/answer）
两表都用 cosine 相似度，分数可比，因此 query_all 可直接跨表合并排序。
"""

from functools import lru_cache
from typing import Any, Dict, List

from app.config import settings


class VectorStore:
    DOCS_COLLECTION = "docs"
    FAQ_COLLECTION = "faq"

    def __init__(self) -> None:
        self._client = None
        self._collections: Dict[str, Any] = {}

    # ---------- client / collection 基础设施 ----------
    def _ensure_client(self):
        if self._client is None:
            import chromadb

            settings.chroma_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        return self._client

    def _get_collection(self, name: str):
        """按名字惰性 get_or_create 一个 cosine collection。"""
        if name not in self._collections:
            client = self._ensure_client()
            self._collections[name] = client.get_or_create_collection(
                name=name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collections[name]

    def reset(self, *names: str) -> None:
        """删除指定 collection 并清掉句柄（用于更换 embedding 模型后的重建）。

        换模型后旧向量维度/语义空间都变，必须整表清空重算；
        不能沿用旧 id 直接 add（Chroma 同 id 重复写入会冲突）。
        """
        from chromadb.errors import NotFoundError

        names = names or (self.DOCS_COLLECTION, self.FAQ_COLLECTION)
        client = self._ensure_client()
        for name in names:
            try:
                client.delete_collection(name)
            except NotFoundError:
                pass
            self._collections.pop(name, None)

    # ---------- docs：长文档切片 ----------
    def upsert_document(self, doc_id, chunks, embeddings, source):
        """Prepare new vectors first, then prune only obsolete tail IDs after the upsert."""
        col = self._get_collection(self.DOCS_COLLECTION)
        ids = [f"{doc_id}:{i}" for i in range(len(chunks))]
        previous = col.get(where={"doc_id": doc_id}, include=[])["ids"]
        col.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=[
                {"doc_id": doc_id, "source": source, "chunk_index": i} for i in range(len(chunks))
            ],
        )
        obsolete = set(previous).difference(ids)
        if obsolete:
            col.delete(ids=sorted(obsolete))

    def document_ids(self):
        rows = self._get_collection(self.DOCS_COLLECTION).get(include=["metadatas"])
        return {meta["doc_id"] for meta in rows["metadatas"] if meta and "doc_id" in meta}

    def count(self) -> int:
        """返回 docs collection 中的切片总数（启动时用来判断库是否被清空过）。"""
        return self._get_collection(self.DOCS_COLLECTION).count()

    def query(self, embedding: List[float], top_k: int, doc_ids=None) -> List[Dict[str, Any]]:
        """按向量相似度检索 docs，返回最相关的若干切片。"""
        col = self._get_collection(self.DOCS_COLLECTION)
        if doc_ids is not None and not doc_ids:
            return []
        kwargs = {"where": {"doc_id": {"$in": sorted(doc_ids)}}} if doc_ids else {}
        result = col.query(query_embeddings=[embedding], n_results=top_k, **kwargs)
        return self._parse_docs_result(result)

    def delete(self, doc_id: str) -> None:
        """删除某篇文档在 docs collection 中的全部切片。"""
        col = self._get_collection(self.DOCS_COLLECTION)
        col.delete(where={"doc_id": doc_id})

    # ---------- faq：一问一答 ----------
    def upsert_faq_batch(self, records, vectors):
        self._get_collection(self.FAQ_COLLECTION).upsert(
            ids=[r.faq_id for r in records],
            documents=[f"问：{r.question}\n答：{r.answer}" for r in records],
            embeddings=vectors,
            metadatas=[
                {
                    k: getattr(r, k)
                    for k in ("faq_id", "question", "answer", "source_url", "section")
                }
                for r in records
            ],
        )

    def faq_ids(self):
        return set(self._get_collection(self.FAQ_COLLECTION).get(include=[])["ids"])

    def stored_embeddings(self, collection, ids):
        name = self.FAQ_COLLECTION if collection == "faq" else self.DOCS_COLLECTION
        rows = self._get_collection(name).get(ids=ids, include=["embeddings"])
        return dict(zip(rows["ids"], rows["embeddings"]))

    def count_faq(self) -> int:
        """返回 faq collection 中的题目总数。"""
        return self._get_collection(self.FAQ_COLLECTION).count()

    def query_faq(self, embedding: List[float], top_k: int) -> List[Dict[str, Any]]:
        """按向量相似度检索 faq collection。"""
        col = self._get_collection(self.FAQ_COLLECTION)
        result = col.query(query_embeddings=[embedding], n_results=top_k)
        return self._parse_faq_result(result)

    def delete_faq(self, faq_id: str) -> None:
        """删除指定 faq_id 的题目（按 id 精准删，幂等）。"""
        col = self._get_collection(self.FAQ_COLLECTION)
        col.delete(ids=[faq_id])

    # ---------- 综合检索 ----------
    def query_all(self, embedding, top_k, collections=None):
        from app.services.retrieval.dense import DenseRetriever
        return DenseRetriever(self).retrieve(embedding, top_k, collections)

    # ---------- 全量读取：供稀疏检索（BM25）建索引 ----------
    def iter_all(self) -> List[Dict[str, Any]]:
        """返回两个 collection 的全部条目，供稀疏检索建倒排/BM25 索引。

        结构统一为 {id, text, source, collection}：
          - docs：id = "doc_id:chunk_index"，text = 切片正文
          - faq ：id = faq_id，text = 完整问答（稀疏侧只索引 question，
                  与稠密侧"只向量化 question"的口径保持一致）
        """
        items: List[Dict[str, Any]] = []
        for name in (self.DOCS_COLLECTION, self.FAQ_COLLECTION):
            col = self._get_collection(name)
            res = col.get(include=["documents", "metadatas"])
            docs = res.get("documents") or []
            metas = res.get("metadatas") or []
            for doc, meta in zip(docs, metas):
                if name == self.DOCS_COLLECTION:
                    doc_id = meta.get("doc_id", "")
                    ci = meta.get("chunk_index", 0)
                    items.append(
                        {
                            "id": f"{doc_id}:{ci}",
                            "doc_id": doc_id,
                            "text": doc,
                            "source": meta.get("source", ""),
                            "collection": "docs",
                        }
                    )
                else:
                    items.append(
                        {
                            "id": meta.get("faq_id", ""),
                            "text": doc,
                            "question": meta.get("question", ""),
                            "faq_id": meta.get("faq_id", ""),
                            "source": meta.get("source_url", ""),
                            "collection": "faq",
                        }
                    )
        return items

    # ---------- 内部：解析 Chroma 返回结构 ----------
    @staticmethod
    def _parse_docs_result(result: Dict[str, Any]) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        if not result or not result.get("documents") or not result["documents"][0]:
            return items
        for doc, meta, distance in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            items.append(
                {
                    "id": f"{meta.get('doc_id', '')}:{meta.get('chunk_index', 0)}",
                    "text": doc,
                    "source": meta.get("source", ""),
                    "doc_id": meta.get("doc_id", ""),
                    "chunk_index": meta.get("chunk_index", 0),
                    # cosine 距离 0~2 → 相似度 0~1
                    "score": round(1 - distance, 4),
                    "collection": "docs",
                }
            )
        return items

    @staticmethod
    def _parse_faq_result(result: Dict[str, Any]) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        if not result or not result.get("documents") or not result["documents"][0]:
            return items
        for doc, meta, distance in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            items.append(
                {
                    # documents 字段存的是 "问：…\n答：…"，直接作为正文返回
                    "id": meta.get("faq_id", ""),
                    "text": doc,
                    "source": meta.get("source_url", ""),
                    "faq_id": meta.get("faq_id", ""),
                    "question": meta.get("question", ""),
                    "score": round(1 - distance, 4),
                    "collection": "faq",
                }
            )
        return items


@lru_cache
def get_vector_store() -> VectorStore:
    return VectorStore()

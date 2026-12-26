"""RAG 检索服务（Agent 的"知识库感知"层）。

一条完整的问答链路：
  入库：data/ 目录下的知识文件 → 解析纯文本 → 切片 → bge 向量化 → 存入 Chroma
        （服务启动时由 app.services.indexer 自动完成，无需手动上传）
  问答：问题向量化 → Chroma 相似度检索 top_k → 结果交给 Agent
        （消息组装、生成与联网工具循环见 app/agent/）

本模块只负责入库与检索；提示词与消息组装在 app/agent/prompts.py。
"""

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

from app.config import settings
from app.core.capacity import retrieve_cpu
from app.core.embeddings import get_embedder
from app.core.vectorstore import get_vector_store
from app.services.document_loader import load_text
from app.services.embedding_snapshot import get_snapshot
from app.services.retrieval import get_retriever
from app.services.splitter import split_text


class RAGService:
    # ---------- 入库 ----------
    def ingest_file(self, file_path: Path, source: str, doc_id: str) -> Dict[str, Any]:
        """解析 + 切片 + 向量化 + 写库。

        doc_id 由调用方给定（同一文件路径对应稳定 id），
        同一编号的切片写入成功后，再移除多余旧切片。
        返回 doc_id 和切片数。
        """
        text = load_text(file_path)
        chunks = split_text(text, settings.chunk_size, settings.chunk_overlap)
        if not chunks:
            raise ValueError("文档内容为空，无法入库")

        embeddings = get_embedder().embed_documents(chunks)
        get_vector_store().upsert_document(doc_id, chunks, embeddings, source=source)
        get_snapshot().replace_doc(doc_id, source, chunks)
        return {"doc_id": doc_id, "chunk_count": len(chunks)}

    # ---------- 检索 ----------
    async def search(self, question: str, top_k: int) -> List[Dict[str, Any]]:
        # 检索管线（稠密 + 稀疏融合 + 重排）是 CPU 密集的同步操作，
        # 放到线程池避免阻塞事件循环。内部细节收口在 services/retrieval，
        # 本服务只负责"调用 + 线程池"这一层。
        if settings.retrieval_mode == "bm25":
            from app.services.retrieval.faq_bm25 import faq_index

            return await retrieve_cpu(lambda: faq_index().search(question, top_k))
        return await retrieve_cpu(lambda: get_retriever().retrieve(question, top_k))


@lru_cache
def get_rag_service() -> RAGService:
    return RAGService()

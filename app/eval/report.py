"""保留运行配置与输入指纹，不记录密钥。"""

import hashlib
import subprocess
from datetime import datetime, timezone

from app.config import settings


def metadata():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"]))
    except (OSError, subprocess.CalledProcessError):
        commit = dirty = None
    return dict(
        timestamp=datetime.now(timezone.utc).isoformat(),
        commit=commit,
        dirty=dirty,
        faq_sha256=hashlib.sha256(settings.faqs_file.read_bytes()).hexdigest(),
        model=settings.llm_model,
        embedding=settings.embedding_model,
        reranker=settings.rerank_model,
        rerank_max_length=settings.rerank_max_length,
        candidate_k=settings.retrieval_candidate_k,
    )

"""FastAPI 应用入口。

启动方式（在项目根目录）：
  1. cp .env.example .env  并填入 LLM_API_KEY
  2. pip install -r requirements.txt
  3. 把 HTML / TXT / Markdown 等知识文件放进 data/knowledge/ 或 data/d2l/ 目录
  4. uvicorn app.main:app --reload
  5. 浏览器打开 http://127.0.0.1:8000

服务启动时会自动扫描 data/ 目录，把知识文件解析、切片、向量化后写入 Chroma，
可通过 /health/ready 查看同步进度（见 app/services/indexer.py）。
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from app.services.retrieval.admission import calibrated_backend
from app.agent.routing import question_index
from app.api import routes_chat, routes_docs, routes_sessions
from app.config import settings
from app.core.embeddings import embedding_model_changed, stamp_embedding_model
from app.core.vectorstore import get_vector_store
from app.services.faq_indexer import sync_faq
from app.services.indexer import sync_index
from app.services.rag import get_rag_service
from app.services.retrieval import build_sparse_index
from app.services.retrieval.faq_bm25 import faq_index

# D2L 爬虫属于数据采集管线（app/services/data_pipeline/，已在 .gitignore 中
# 忽略，不随功能代码发布）。采用可选导入：该目录缺失时应用照常启动，
# 仅跳过"在线爬取 D2L 文档"这一步（文档知识库暂时为空，不影响 FAQ 问答）。
try:
    from app.services.data_pipeline.d2l_crawler import crawl_all_pages
except ImportError:
    crawl_all_pages = None

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(message)s",
)
# httpx 每次请求都会打 INFO，模型加载时刷屏，压到 WARNING
logging.getLogger("httpx").setLevel(logging.WARNING)

logger = logging.getLogger("app.main")

WEB_STATIC_DIR = Path(__file__).parent / "web" / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    from filelock import FileLock
    from sqlalchemy.engine import make_url

    from app.services.memory import get_memory_service
    from app.services.runtime import manager

    settings.sessions_dir.mkdir(parents=True, exist_ok=True)
    # Acquire before initialize() marks previous running tasks as interrupted.
    db = make_url(settings.database_url) if settings.database_url else None
    path = settings.data_dir / "roma.db"
    if db and db.get_backend_name() == "sqlite" and db.database and db.database != ":memory:":
        path = Path(db.database)
    with FileLock(str(path.resolve()) + ".lock", timeout=0):
        mem = get_memory_service()
        try:
            await mem.open()
            async with index_lifespan(app):
                cleaner = asyncio.create_task(manager.retention_loop())
                try:
                    yield
                finally:
                    cleaner.cancel()
                    await asyncio.gather(cleaner, return_exceptions=True)
        finally:
            await manager.close()
            await mem.engine.dispose()


@asynccontextmanager
async def index_lifespan(app: FastAPI):
    app.state.index = dict(
        ready=False,
        phase="building",
        mode=settings.retrieval_mode,
        web_search_default=settings.web_search_allowed and settings.web_search_default,
        web_search_allowed=settings.web_search_allowed,
        top_k=settings.top_k,
        policy=settings.agent_policy,
        min_cosine=settings.min_cosine,
        min_bm25=settings.min_bm25,
        min_term_coverage=settings.min_term_coverage,
        context_tokens=settings.context_tokens,
        output_tokens=settings.output_tokens,
        semantic_routing=settings.semantic_routing,
        answer_mode=settings.answer_mode,
        rewrite=settings.query_rewrite,
        evidence_check=settings.evidence_check,
        rerank=settings.rerank_enabled,
        max_rounds=settings.search_max_rounds,
        max_calls=settings.max_tool_calls,
    )
    # Database initialization and the worker lock remain mandatory. The index
    # can take minutes to build, so expose health and history during that time.
    rag = get_rag_service()
    rag.index_available = False
    task = app.state.index_task = asyncio.create_task(prepare_index(app))
    try:
        yield
    finally:
        # Don't release the file lock while a worker thread is publishing data.
        await task
        rag.index_available = True
        del app.state.index_task


async def prepare_index(app: FastAPI):
    status = app.state.index
    try:
        await sync_knowledge(status)
    except Exception:
        logger.exception("知识库启动同步失败")
        status.update(ready=False, phase="failed", failures=1)
    else:
        status["phase"] = "ready" if status["ready"] else "degraded"
        get_rag_service().index_available = True


async def sync_knowledge(status):
    question_index.cache_clear()
    if settings.agent_policy:
        await run_in_threadpool(question_index, settings.faqs_file)
    if settings.retrieval_mode == "bm25":
        faq_index.cache_clear()
        index = await run_in_threadpool(faq_index)
        status.update(ready=True, faq_count=len(index.records))
        return
    if embedding_model_changed():
        logger.info(
            "检测到 embedding 模型已更换为 %s，向量库将整库清空重建", settings.embedding_model
        )
        await run_in_threadpool(lambda: get_vector_store().reset())
    if crawl_all_pages is not None:
        await run_in_threadpool(crawl_all_pages)
    docs = await run_in_threadpool(sync_index)
    faq = await run_in_threadpool(sync_faq)
    sparse = await run_in_threadpool(build_sparse_index)
    await run_in_threadpool(stamp_embedding_model)
    store = get_vector_store()
    count = await run_in_threadpool(store.count_faq)
    chunks = await run_in_threadpool(store.count)
    failures = docs["failed"] + faq["failed"] + faq["failed_sources"]
    if settings.retrieval_mode in {"rrf", "hybrid"} and not sparse:
        failures += 1
    expected = faq["indexed"] + faq["updated"] + faq["skipped"]
    status.update(
        ready=not failures and count >= expected and count + chunks > 0,
        faq_count=count,
        chunks=chunks,
        failures=failures,
    )
    if calibrated_backend():
        index = question_index(settings.faqs_file)
        index.faq_only = status["ready"] and not chunks and count == expected
        status["route_min_overlap"] = settings.route_min_overlap if index.faq_only else 0


app = FastAPI(title="Roma 智能助手", lifespan=lifespan)

app.include_router(routes_chat.router)
app.include_router(routes_docs.router)
app.include_router(routes_sessions.router)

# 前端静态资源（CSS / JS）
app.mount("/static", StaticFiles(directory=WEB_STATIC_DIR), name="static")


@app.get("/")
def index() -> FileResponse:
    """首页：聊天界面。"""
    return FileResponse(WEB_STATIC_DIR / "index.html")


@app.get("/health/live")
def live():
    return {"live": True}


@app.get("/health/ready")
def ready():
    """最近一次启动同步状态，不触发外部模型调用。"""
    status = getattr(app.state, "index", {"ready": False})
    return JSONResponse(status, status_code=200 if status["ready"] else 503)

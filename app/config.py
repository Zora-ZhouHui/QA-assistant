"""全局配置：从环境变量 / .env 文件读取，所有可调参数集中在这里。"""

import hashlib
import json
from pathlib import Path
from typing import Dict, Literal

from pydantic import Field, PositiveInt, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    faq_batch_size: PositiveInt = 64
    document_channel: str = "stable"
    purge_legacy_files: bool = False
    retention_days: int = Field(0, ge=0, le=36500)
    redact_sensitive: bool = False
    retain_images: bool = True
    faq_english_min_cosine: float = Field(0.35, ge=-1, le=1)
    database_url: str = ""
    mysql_public_key: str = ""
    rerank_candidates: PositiveInt = 8
    rerank_conditional: bool = True
    rerank_min_score: float = 0.80
    rerank_min_gap: float = 0.08
    run_model_calls: PositiveInt = 12
    run_output_tokens: int = Field(0, ge=0)
    run_cost_cny: float = Field(0, ge=0, allow_inf_nan=False)
    max_runs: PositiveInt = 16
    llm_limit: PositiveInt = 8
    vision_limit: PositiveInt = 3
    search_limit: PositiveInt = 5
    retrieval_limit: PositiveInt = 4
    rerank_limit: PositiveInt = 1
    resource_wait_seconds: PositiveInt = 5
    run_timeout_seconds: PositiveInt = 180
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_api_key: str = ""
    # OpenAI 兼容接口；换厂商只改 base_url / model 两个值。
    # 当前接阿里云百炼 qwen3.7-plus：模型 ID 必须小写，不能写成开源仓名 Qwen/Qwen3.7-Plus
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_model: str = "qwen3.7-plus"

    # 视觉（多模态）能力：用户上传截图后，先由视觉模型按场景指令把图解析成纯文本，
    # 该文本再接入 kb_search + web_search 的 RAG 链路。图片统一走 OpenAI 标准
    # image_url 格式（含 base64 dataURL），换厂商只改下面三项。
    # qwen3.7-plus 原生支持图文输入，故视觉能力复用同一模型与端点，无需另换模型。
    # vision_model 留空 = 未启用多模态，带图请求会被明确拦截提示（不静默降级）。
    vision_model: str = "qwen3.7-plus"
    vision_base_url: str = ""
    vision_api_key: str = ""

    # 单张图尺寸上限（前端已压缩，这里是双保险；按 dataURL 字符数计）
    max_image_bytes: int = 5 * 1024 * 1024

    # 模型单价表：JSON 字符串，格式 {"模型ID": {"input": 输入价, "output": 输出价}}，
    # 单位为 人民币元 / 1M tokens。接口不返回单价，须按厂商定价页自行维护；
    # 留空或缺某个模型时，该模型只统计 token 数、不显示成本（绝不捏造价格）。
    # 示例（数值以百炼定价页为准）：MODEL_PRICES={"qwen3.7-plus": {"input": 0.8, "output": 2.0}}
    model_prices: str = ""

    # 图片解析缓存：同图 + 同场景 + 同补充说明命中时直接返回缓存文本，
    # 跳过视觉模型调用（实测每张截图输入侧约数百至上千 tokens，命中即全省）。
    # 图片内容本身参与哈希，改图即换 key，不会返回旧图结果。
    vision_cache_enabled: bool = True

    # 本地 embedding 模型（首次运行时自动下载）
    embedding_model: str = "BAAI/bge-small-zh-v1.5"

    # HuggingFace 镜像站：国内网络直连 huggingface.co 常常超时，默认走镜像。
    # 能直连 huggingface.co 时，可在 .env 设 HF_ENDPOINT=https://huggingface.co 或留空。
    hf_endpoint: str = "https://hf-mirror.com"

    # RAG 参数
    chunk_size: int = 512  # 每个文本块的最大字符数
    chunk_overlap: int = 64  # 相邻块之间的重叠字符数
    top_k: int = 4  # 每次检索返回的文本块数量

    # 检索管线：dense=纯向量单路（默认）；hybrid=稠密 + BM25
    # 稀疏扩池（稀疏不改排序、只为给重排器更多候选）。见 app/services/retrieval/。
    # 注：重排关闭时 hybrid 与 dense 对 top_k 结果等价，故默认走 dense 避免无谓开销。
    retrieval_mode: Literal["dense", "hybrid", "bm25", "rrf"] = "dense"
    min_cosine: float = Field(0.45, ge=-1, le=1)
    min_term_coverage: float = Field(0.5, ge=0, le=1)
    min_bm25: float = Field(2.0, ge=0)
    context_tokens: int = Field(16384, ge=1024)
    output_tokens: int = Field(2048, ge=1)
    agent_policy: bool = True
    semantic_routing: bool = True
    route_min_overlap: float = Field(0.35, ge=0, le=1)
    route_min_score: float = Field(0.56, ge=0, le=1)
    route_high_score: float = Field(0.64, ge=0, le=1)
    route_min_gap: float = Field(0.02, ge=0, le=2)
    answer_mode: Literal["auto", "fast", "strict"] = "auto"

    @model_validator(mode="after")
    def ordered_thresholds(self):
        if self.context_tokens <= self.output_tokens:
            raise ValueError("CONTEXT_TOKENS must exceed OUTPUT_TOKENS")
        if self.route_high_score <= self.route_min_score:
            raise ValueError("ROUTE_HIGH_SCORE must exceed ROUTE_MIN_SCORE")
        return self

    query_rewrite: bool = True
    evidence_check: bool = True
    max_tool_calls: int = 6
    tool_timeout_seconds: float = 20
    verification_timeout_seconds: float = Field(60, gt=0, allow_inf_nan=False)
    sparse_retry_seconds: float = Field(60, gt=0, allow_inf_nan=False)
    retrieval_candidate_k: int = 20  # 每路召回候选数（融合后的候选池大小）

    # 在线重排先判断置信度并限制候选数量，模型不可用时保留初排。
    rerank_enabled: bool = False
    rerank_max_length: int | None = None  # 可限制查询和候选的合计 token 数
    rerank_model: str = "BAAI/bge-reranker-v2-m3"

    # 联网搜索（Tavily）：与 LLM 配置完全独立，换搜索引擎只改 SEARCH_PROVIDER
    search_provider: str = "tavily"
    tavily_api_key: str = ""  # 可选：不填不影响启动，触发联网时才报错降级
    search_max_results: int = 5  # 每次搜索返回的网页数
    search_depth: str = (
        "advanced"  # basic=1 credit/次；advanced=2 credits，正文更全，可减少二次搜索
    )
    search_country: str = "china"  # 地域限定（Tavily country 参数），留空则不限
    search_timeout: float = 15.0  # 搜索请求超时（秒）
    search_max_rounds: int = 3  # 单次问答最多几轮工具调用（最后安全网，硬上限）
    max_consecutive_empty: int = 2  # 连续几次检索为空/失败即熔断，提前收回工具
    web_search_allowed: bool = True  # 服务端总开关，客户端不能覆盖
    web_search_default: bool = False  # 前端联网开关的默认值

    # 按完整轮次限制窗口，压缩阈值同时受上下文可用空间约束。
    memory_turns: PositiveInt = 6
    memory_window_tokens: int = 20000  # 近轮原文累计超过此值即触发滚动压缩
    memory_target_tokens: int = 10000  # 压缩后剩余原文回落到的目标值

    # 知识文件存放路径：把 HTML / TXT / Markdown 等文件放进这个目录，服务启动时自动扫描入库
    data_dir: Path = PROJECT_ROOT / "data"

    # FAQ 多数据源注册表：要增减 / 启停题库网站，直接编辑这个 JSON
    faq_sources_file: Path = PROJECT_ROOT / "faq_sources.json"

    def execution_config(self) -> dict:
        """默认覆盖新增策略参数。密钥轮换、路径及运维参数不使旧任务失效。"""
        policy = self.model_dump(
            mode="json",
            exclude={
                "llm_api_key",
                "vision_api_key",
                "tavily_api_key",
                "database_url",
                "mysql_public_key",
                "data_dir",
                "faq_sources_file",
                "hf_endpoint",
                "retention_days",
                "purge_legacy_files",
                "faq_batch_size",
                "max_runs",
                "llm_limit",
                "vision_limit",
                "search_limit",
                "retrieval_limit",
                "rerank_limit",
                "sparse_retry_seconds",
            },
        )
        encoded = json.dumps(policy, sort_keys=True, separators=(",", ":")).encode()
        return {"version": "langgraph-v6-recovery", "digest": hashlib.sha256(encoded).hexdigest()}

    @property
    def price_map(self) -> Dict[str, Dict[str, float]]:
        # 解析 MODEL_PRICES；非法 JSON / 非对象一律视为未配置（不阻断启动）
        if not self.model_prices:
            return {}
        try:
            data = json.loads(self.model_prices)
        except json.JSONDecodeError:
            return {}
        return data if isinstance(data, dict) else {}

    @property
    def chroma_dir(self) -> Path:
        # Chroma 向量库持久化目录（重启后知识库仍在）
        return self.data_dir / "chroma"

    @property
    def sessions_dir(self) -> Path:
        # 旧版会话导入目录，现有会话写入 SQL
        return self.data_dir / "sessions"

    @property
    def manifest_file(self) -> Path:
        # 索引清单：记录每个已入库文件的签名，支撑启动时的增量同步
        return self.data_dir / "index_manifest.json"

    @property
    def faq_manifest_file(self) -> Path:
        # FAQ 索引清单：记录每道题答案的签名，支撑 FAQ 的增量同步
        return self.data_dir / "faq_manifest.json"

    @property
    def faq_cache_dir(self) -> Path:
        # FAQ 爬取的 md 文件落盘缓存（离线重跑 / 调试时跳过网络）
        return self.data_dir / "faq_cache"

    @property
    def faqs_file(self) -> Path:
        # 洗数后的统一 FAQ 数据：启动时直接加载（不再实时抓取 GitHub）
        # 由 app.services.data_pipeline.wash_faqs 生成；
        # data/ 在 .gitignore 中但本文件单独提交
        return self.data_dir / "faqs.json"

    @property
    def d2l_cache_dir(self) -> Path:
        # D2L 文档爬取的 md 文件落盘目录（启动时自动入库）
        return self.data_dir / "d2l"

    @property
    def embedding_input_file(self) -> Path:
        # "分块之后、进入 embedding 模型之前"的数据快照（人工核对数据质量用）
        return self.data_dir / "embedding_input.json"

    @property
    def vision_cache_dir(self) -> Path:
        # 图片解析结果缓存目录（sha256 key → 解析文本）
        return self.data_dir / "vision_cache"


settings = Settings()

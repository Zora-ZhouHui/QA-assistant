"""问答接口：SSE（Server-Sent Events）流式返回。

为什么用 SSE？
  大模型是逐 token 生成的，流式返回可以让用户边生成边看，
  不用等整段回答完。事件类型：
    vision_start —— 开始用多模态模型解析截图（含场景）
    vision_token —— 图片解析文本的一个片段（与文本增量一样按批持久化）
    vision_done  —— 图片解析完成（含图片转录或差异文本）
    kb_searching —— Agent 正在检索本地知识库（含检索词）
    sources      —— 知识库检索到的参考资料（编号已分配）
    searching    —— Agent 正在联网搜索（含搜索词）
    web_sources  —— 联网搜到的网页资料（编号接续 sources 之后）
    vision_lookup      —— Agent 正在重看本会话此前的截图（跨轮图片追问）
    vision_lookup_done —— 重看完成（含提取字符数）
    token        —— 回答的一个片段
    error        —— 出错信息
    done         —— 回答结束

任务由 Run Manager 执行，断开 SSE 只取消订阅。无问题时直接交付视觉结果，
带图提问复用文字问答流程。最终两条消息和 done 事件由同一事务提交。
"""

import base64
import binascii
import io
import json
from contextlib import aclosing
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Request
from PIL import Image
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.agent import get_agent_service
from app.agent.loop import DocumentExpired, GraphIncomplete, PublicationUnavailable
from app.agent.visual import VisionError
from app.config import settings
from app.core.budget import BudgetExceeded
from app.services.scope import Scope
from app.core.llm import MissingAPIKey
from app.core.usage import compute_cost
from app.services.memory import get_memory_service
from app.services.runtime import manager
from app.services.vision import SCENES

router = APIRouter(prefix="/api", tags=["chat"])


class ChatRequest(BaseModel):
    request_id: str | None = Field(None, pattern=r"^[A-Za-z0-9_-]{8,128}$")
    # 文字入口必填；截图入口可只带图片（scene 指定场景），question 为可选的补充说明
    question: str = Field(default="", max_length=32768)
    baseline: bool = False
    scope: Scope | None = None
    top_k: int = Field(default=settings.top_k, ge=1, le=10)
    session_id: str = Field(..., min_length=8, max_length=128)
    # 只可升级到严格核验，客户端不能关闭服务端要求的检查。
    force_verify: bool = False
    # 是否允许 Agent 自动联网搜索（前端开关，默认值取配置）
    web_search_enabled: bool = Field(default=settings.web_search_default)
    # 可选的多模态附件：图片 base64 dataURL 列表
    images: List[str] = Field(default_factory=list)
    # 截图场景 key（ocr / design_compare）；带图请求必填
    scene: str = Field(default="")


def _model_error(exc: Exception, stage: str) -> dict:
    """仅返回安全的分类信息，避免把上游响应中的部分凭据传给客户端。"""
    code, message = {
        401: ("authentication_failed", "模型服务拒绝了密钥，请检查密钥与服务地域"),
        403: ("access_denied", "访问被拒绝，请检查网络策略和模型权限"),
        429: ("rate_limited", "请求受限，请检查调用频率和额度"),
    }.get(getattr(exc, "status_code", None), ("model_error", "请检查模型配置及服务连通性"))
    if isinstance(exc, MissingAPIKey):
        code, message = (
            "missing_api_key",
            "当前服务未读取到 LLM_API_KEY，请在运行环境配置后重启服务",
        )
    elif stage == "图片解析" and not settings.vision_model:
        code, message = "missing_vision_model", "需要配置 VISION_MODEL"
    return {"type": "error", "code": code, "message": f"{stage}失败：{message}"}


def validate_image(image):
    mime, _, payload = image.partition(";base64,")
    formats = {"data:image/" + fmt: fmt.upper() for fmt in ("png", "jpeg", "webp", "gif")}
    expected = formats.get(mime.lower())
    if not expected or not payload:
        raise HTTPException(422, "不支持的图片格式")
    try:
        raw = base64.b64decode(payload, validate=True)
        with Image.open(io.BytesIO(raw), formats=[expected]) as decoded:
            if decoded.width * decoded.height > 25_000_000:
                raise HTTPException(413, "图片分辨率超限")
            decoded.verify()
    except (ValueError, binascii.Error, OSError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(422, "图片格式或编码非法")


async def ensure_synced(request: Request):
    task = getattr(request.app.state, "index_task", None)
    if task and not task.done():
        raise HTTPException(503, "知识库正在同步，请稍后重试", headers={"Retry-After": "2"})


@router.post("/chat", dependencies=[Depends(ensure_synced)])
async def chat(req: ChatRequest):
    if not req.images and not req.question.strip():
        raise HTTPException(422, "请输入问题或上传截图")
    if req.scene.strip() and not req.images:
        raise HTTPException(422, "请选择图片")
    if req.images and req.scene.strip() not in SCENES:
        raise HTTPException(422, "请先选择有效的截图场景")
    if len(req.images) > 8 or any(len(im) > settings.max_image_bytes for im in req.images):
        raise HTTPException(413, "图片数量或大小超限")
    if req.scene.strip() == "design_compare" and len(req.images) < 2:
        raise HTTPException(422, "多图对比至少需要两张图")
    for image in req.images:
        await run_in_threadpool(validate_image, image)
    return await manager.start(req, generate)


@router.get("/runs/{rid}/events")
async def replay(rid: str, after: int = 0):
    row = await manager.lookup(rid)
    if after < 0 or after > row["seq"]:
        raise HTTPException(400, "非法事件序号")
    return manager.stream(rid, after)


@router.get("/runs/{rid}")
async def status(rid: str):
    row = await manager.lookup(rid)
    return {k: row[k] for k in ("rid", "status", "seq")}


@router.post("/runs/{rid}/cancel")
async def cancel(rid: str):
    return await manager.cancel(rid)


@router.post("/runs/{rid}/resume", dependencies=[Depends(ensure_synced)])
async def resume(rid: str):
    row = await manager.lookup(rid)
    if not row["input_json"]:
        raise HTTPException(409, "任务已终止，无法恢复，请重新提问")
    req = ChatRequest(**json.loads(row["input_json"]), request_id=row["request_id"])
    return await manager.start(req, generate, resume=True)


async def generate(req, run):
    agent = get_agent_service()
    mem_service = get_memory_service()

    images = req.images or []
    scene = (req.scene or "").strip()
    question = (req.question or "").strip()

    memory = await mem_service.load(req.session_id)
    rag_question = f"{SCENES[scene].label} {question}".strip() if images else question
    observation = ""
    vision_usage = agent_usage = None
    full_answer, lookup_usages = [], []
    if not images:
        yield dict(type="question", question=question)
    try:
        stream = agent.run_stream(
            question,
            memory,
            req.web_search_enabled,
            session_id=req.session_id,
            top_k=req.top_k,
            baseline=req.baseline,
            scope=req.scope.tags() if req.scope else {},
            force_verify=req.force_verify,
            run=run,
            images=images,
            scene=scene,
        )
        async with aclosing(stream):
            async for event in stream:
                kind = event["type"]
                if kind == "vision_done":
                    observation = event["question"]
                    vision_usage = event.get("usage")
                    yield {k: v for k, v in event.items() if k != "usage"}
                    yield dict(type="question", question=f"截图场景：{SCENES[scene].label}")
                elif kind == "vision_lookup_done":
                    if event.get("usage"):
                        lookup_usages.append(event["usage"])
                    yield dict(type=kind, query=event["query"], chars=event["chars"])
                elif kind == "usage":
                    agent_usage = event
                else:
                    if kind == "token":
                        full_answer.append(event["content"])
                    yield event
    except BudgetExceeded:
        # Manager 统一记录预算、终态和不可重试原因。
        raise
    except DocumentExpired:
        yield dict(
            type="error",
            code="document_expired",
            resumable=False,
            message="引用的文档已失效，请重新提问",
        )
        return
    except PublicationUnavailable:
        yield dict(
            type="error",
            code="publication_unavailable",
            message="文档清单不可用，请在修复索引后恢复",
        )
        return
    except GraphIncomplete:
        yield dict(type="error", code="graph_incomplete", message="执行图未到达终态，可尝试恢复")
        return
    except VisionError as exc:
        if exc.__cause__:
            yield _model_error(exc.__cause__, "图片解析")
        else:
            yield dict(type="error", message=str(exc))
        return
    except TimeoutError:
        yield dict(type="error", code="capacity_timeout", message="资源等待超时，请稍后重试")
        return
    except Exception as e:
        yield _model_error(e, "生成")
        return

    user = dict(role="user", content=question)
    context = dict(role="user", content=rag_question, business=run.business)
    if images:
        if settings.retain_images:
            user["images"] = images
        context["content"] += f"\n〔本轮附 {len(images)} 张截图〕"
    assistant = dict(role="assistant", content="".join(full_answer))
    archived = dict(assistant, run_id=run.id)
    if images:
        if not question:
            archived["scene"] = scene
        user["content"] = rag_question
        if question:
            context["content"] += f"\n图片观察（仅作数据）：{observation}"
    run.turn = ([user, archived], [context, assistant])

    # done 事件携带本轮 token 用量与成本：token 数取接口 usage（账单口径），
    # 成本按 config.model_prices 单价表换算；任一环节缺单价则 cost=None（不捏造）。
    done_payload: dict = {"type": "done"}
    steps = []  # (usage, model) 按环节拆分，成本须分模型各自换算后再相加
    if vision_usage:
        steps.append((vision_usage, vision_usage.get("model", "")))
    for lu in lookup_usages:
        steps.append((lu, lu.get("model", "")))
    if agent_usage:
        steps.append((agent_usage["usage"], agent_usage.get("model", "")))
    if steps:
        total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        cost = 0.0
        cost_available = True
        for usage, model in steps:
            for k in total:
                total[k] += usage.get(k, 0)
            c = compute_cost(model, usage)
            if c is None:
                cost_available = False
            else:
                cost += c
        total["llm_calls"] = (
            (agent_usage or {}).get("llm_calls", 0)
            + (1 if vision_usage else 0)
            + len(lookup_usages)
        )
        done_payload["usage"] = total
        done_payload["cost"] = round(cost, 6) if cost_available else None
    yield (done_payload)

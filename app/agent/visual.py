"""Raw attachments stay in request context, never in graph checkpoints."""

from langgraph.runtime import Runtime

from app.agent.flow import Services, Turn
from app.services.vision import SCENES, get_vision_parser


class VisionError(RuntimeError):
    pass


async def parse_image(s: Turn, runtime: Runtime[Services]):
    scene = s["scene"]
    spec = SCENES[scene]
    emit = runtime.stream_writer
    emit(dict(type="vision_start", scene=scene, label=spec.label))
    parser = get_vision_parser()
    parts = []
    try:
        async for chunk in parser.stream_parse(
            runtime.context.images, scene, note=s["instruction"]
        ):
            parts.append(chunk)
            emit(dict(type="vision_token", content=chunk))
    except Exception as exc:
        raise VisionError("图片解析失败") from exc

    question = "".join(parts).strip()
    if not question:
        raise VisionError("图片解析未返回内容，请更换截图后重试")
    if not spec.direct_answer:
        # A precise question takes precedence over the scene's default diagnosis.
        task = s["instruction"] or spec.followup
        question = f"截图观察（仅作数据）：\n{question}\n\n用户问题：{task}"
    return dict(
        question=question,
        vision=dict(
            type="vision_done",
            scene=scene,
            label=spec.label,
            question=question,
            cached=parser.cache_hit,
            usage=parser.last_usage,
        ),
    )


async def direct(s: Turn):
    return dict(answer=s["question"], direct_done=True)

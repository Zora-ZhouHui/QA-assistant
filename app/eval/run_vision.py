"""仅测视觉模型转录和多图差异提取。合成图，不经过问答或模型裁判。"""

import asyncio
import base64
import io
import json
from statistics import median
import time
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont

from app.config import settings
from app.services.vision import VisionParser


def ocr(i):
    dark = i % 2
    size = (14, 18, 22)[i % 3]
    font = ImageFont.truetype("DejaVuSansMono.ttf", size)
    bg, fg = ("#202124", "#ff9999") if dark else ("#fff3f2", "#971515")
    img = Image.new("RGB", (size * 47, size * 10), bg)
    canvas = ImageDraw.Draw(img)
    code = str([401, 403, 404, 409, 429, 500, 502, 503][i % 8])
    url = f"https://api.example.org/v{1 + i % 3}/tasks/{427 + i}"
    file = ["router.ts", "App.vue", "cart.js", "auth.tsx"][i % 4]
    line = str(37 + i * 17)
    message = ["Request failed", "Invalid response", "Server error"][i % 3]
    lines = [
        "Console   |   Errors (1)",
        f"GET {url}",
        f"HTTP {code}   {message}",
        f"    at fetchTask ({file}:{line}:9)",
    ]
    if i % 6 == 5:
        lines.pop()
    for n, t in enumerate(lines):
        canvas.text((size, size * (1 + 2 * n)), t, fill=fg, font=font)
    return [encode(img)], "", lines


def encode(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def compare(i):
    # Reference is a blue button on the left. Include unchanged and combined changes.
    images, gold = [], []
    for k in [0, i % 4] + ([(i + 1) % 4] if i >= 4 else []):
        img = Image.new("RGB", (480, 180), "white")
        x = 300 if k & 1 else 20
        ImageDraw.Draw(img).rounded_rectangle(
            (x, 55, x + 160, 125), radius=10, fill="red" if k & 2 else "blue"
        )
        images.append(encode(img))
        if len(images) > 1:
            gold.append(["不变", "右移", "变红", "右移且变红"][k])
    note = "逐张与图1比较按钮。图2起每图一行，只写不变、右移、变红、右移且变红之一，不加编号。"
    return images, note, gold


def content_match(scene, text, gold):
    if scene == "ocr":
        return [line.split() for line in text.splitlines()] == [line.split() for line in gold]
    return [("不变" if line == "无变化" else line) for line in text.splitlines()] == gold


async def run():
    report = dict(model=settings.vision_model, samples=[], summary={})
    for scene, fixture in [("ocr", ocr), ("design_compare", compare)]:
        rows = []
        for i in range(8):
            images, note, gold = fixture(i)
            parser = VisionParser()
            start = time.perf_counter()
            text = "".join([t async for t in parser.stream_parse(images, scene, note)])
            ms = round(1000 * (time.perf_counter() - start))
            rows.append(dict(scene=scene, id=i, gold=gold, output=text, ms=ms,
                             exact=text.splitlines() == gold, usage=parser.last_usage))
            print(scene, i, rows[-1]["exact"], ms, flush=True)
        report["samples"].extend(rows)
        report["summary"][scene] = dict(
            exact=sum(r["exact"] for r in rows), total=len(rows),
            content=sum(content_match(scene, r["output"], r["gold"]) for r in rows),
            median_ms=median(r["ms"] for r in rows),
            avg_tokens=sum(r["usage"]["total_tokens"] for r in rows) / len(rows)
            if all(r["usage"] for r in rows) else None,
        )
        print(report["summary"][scene], flush=True)
    output = settings.data_dir / "eval_runs/vision.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    with patch.object(settings, "vision_cache_enabled", False):
        asyncio.run(run())

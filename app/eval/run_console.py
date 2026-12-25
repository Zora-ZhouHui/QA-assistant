"""Synthetic console text fixtures. This is not an evaluation of production screenshots."""

import argparse
import asyncio
import base64
import io
import json
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont

from app.config import settings
from app.eval.run_vision import field_scores
from app.services.vision import VisionParser


def fixture(i):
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
    if i >= 24:
        file = ["login.mjs", "OrderView.vue", "index.ts"][i % 3]
        line = str(812 + i * 13)
        lines = [
            "Network    |    Failed",
            f"POST {url}",
            f"{code}  {message}",
            f" at submitOrder ({file}:{line}:{i + 4})",
        ]
    if i % 6 == 5:
        lines.pop()
    for n, t in enumerate(lines):
        canvas.text((size, size * (1 + 2 * n)), t, fill=fg, font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(), dict(
        status_code=code,
        url=url,
        file=file if len(lines) == 4 else None,
        line=line if len(lines) == 4 else None,
    )


async def main(holdout):
    out = Path("data/eval_runs/console_holdout.json" if holdout else "data/eval_runs/console.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    sem = asyncio.Semaphore(3)

    async def one(i):
        async with sem:
            image, gold = fixture(i)
            times = []
            for repeat in (False, True):
                parser = VisionParser()
                start = time.monotonic()
                text = "".join([t async for t in parser.stream_parse([image], "console_error")])
                times.append(round((time.monotonic() - start) * 1000, 2))
                if parser.cache_hit != repeat:
                    raise RuntimeError("unexpected cache state")
                if not repeat:
                    cold = text
                    usage = parser.last_usage
                elif parser.last_usage or text.strip() != cold.strip():
                    raise RuntimeError("cache mismatch")
            return dict(
                id=i,
                gold=gold,
                output=cold,
                correct=field_scores(cold, gold),
                usage=usage,
                ms=times,
            )

    with (
        tempfile.TemporaryDirectory() as d,
        patch.object(settings, "data_dir", Path(d)),
        patch.object(settings, "vision_cache_enabled", True),
    ):
        rows = await asyncio.gather(*(one(i) for i in (range(24, 36) if holdout else range(24))))
    counts = {k: sum(x["correct"][k] for x in rows) for k in rows[0]["gold"]}
    summary = dict(
        model=settings.vision_model,
        fields=counts,
        exact=sum(all(r["correct"].values()) for r in rows),
        tokens=sum(r["usage"]["total_tokens"] for r in rows)
        if all(r["usage"] for r in rows)
        else None,
        repeat_hits=len(rows),
    )
    out.write_text(json.dumps(dict(summary=summary, rows=rows), ensure_ascii=False, indent=2))
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", action="store_true")
    asyncio.run(main(parser.parse_args().holdout))

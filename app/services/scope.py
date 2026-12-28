"""知识目录标签和查询约束。明确限定时排除缺少标签的来源。"""

import re
from pathlib import PurePosixPath

from pydantic import BaseModel, ConfigDict, Field


class Scope(BaseModel):
    model_config = ConfigDict(extra="forbid")
    platform: str | None = Field(None, pattern=r"^[a-zA-Z0-9_-]{1,40}$")
    version: str | None = Field(None, pattern=r"^[vV]?\d+(\.\d+){0,3}$")
    component: str | None = Field(None, pattern=r"^[\w.-]{1,64}$")

    def tags(self):
        result = {k: v.casefold() for k, v in self.model_dump(exclude_none=True).items()}
        if "version" in result:
            result["version"] = result["version"].removeprefix("v")
        return result


def tags_for(source):
    values = {}
    for folder in PurePosixPath(source).parts[:-1]:
        name, sep, value = folder.partition("=")
        if sep and name in Scope.model_fields:
            if name in values:
                raise ValueError("同一路径重复指定标签")
            values[name] = value
    return Scope(**values).tags()


def constraints(text, explicit=None):
    # 自然语言仅识别明确标签，避免把普通 Web 技术问答误限定为内部文档。
    tags = {}
    for key, pattern in (
        ("platform", r"(?:平台|终端|platform)\s*[:：=]\s*([a-z0-9_-]+)"),
        ("version", r"(?:版本|version)\s*[:：=]\s*v?(\d+(?:\.\d+){0,3})"),
        ("component", r"(?:组件|component)\s*[:：=]\s*([\w.-]+)"),
    ):
        values = set(re.findall(pattern, text.casefold()))
        if len(values) > 1:
            raise ValueError("请分开查询多个平台、版本或组件。")
        if values:
            tags[key] = values.pop()
    for key, value in (explicit or {}).items():
        if key in tags and tags[key] != value:
            raise ValueError("问题与筛选条件冲突，请确认平台、版本和组件。")
        tags[key] = value
    return tags


def ambiguous_scope(rows):
    """同一组件出现多套平台或版本时提示确认，不能据此断言内容矛盾。"""
    values = {}
    for row in rows:
        if row.get("collection") != "docs":
            continue
        tags = tags_for(row.get("source", ""))
        if "component" not in tags:
            continue
        for key in ("platform", "version"):
            if key in tags:
                values.setdefault((tags["component"], key), set()).add(tags[key])
    return any(len(items) > 1 for items in values.values())

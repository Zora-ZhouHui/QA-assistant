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


_LABELS = {
    "platform": "平台|终端|platform",
    "version": "版本|version",
    "component": "组件|component",
}
_VALUES = {
    "platform": r"[a-z0-9_-]{1,40}",
    "version": r"v?\d+(?:\.\d+){0,3}",
    "component": r"[a-z_][a-z0-9_.-]{0,63}|[一-龥]{1,32}?(?=的|[，。？！\s]|$)",
}
_PLATFORM = re.compile(r"(?<![a-z0-9_])(?:android|ios|web|harmonyos)(?![a-z0-9_])", re.I)
_VERSION = re.compile(
    r"(?:版本\s*[:：=]?\s*|换成\s*|(?<![a-z0-9])v)(\d+(?:\.\d+){0,3})|(?<![\w.])(\d+\.\d+(?:\.\d+)*)",
    re.I,
)
_COMPONENT = re.compile(r"([a-zA-Z_][a-zA-Z0-9_-]*)\s*组件")
_COMPARE = re.compile(r"对比|比较|区别|差异|异同|分别")
_CLEAR = re.compile(
    r"(?:不考虑|清除|取消|不限|忽略|去掉)(?:所有)?(版本|平台|终端|组件)|(版本|平台|终端|组件)不限"
)


_FIELDS = {
    key: re.compile(rf"(?:{label})\s*[:：=]\s*({_VALUES[key]})", re.I)
    for key, label in _LABELS.items()
}
_FOLLOW = re.compile(
    r"^(?:那|它|这个|这种|该|上述|他|还有呢|继续|为什么呢|具体呢|前者|后者|换成|如果换|再说|第二个|分别呢)"
)


# 只匹配省略主语的属性追问，避免把“Redis 的默认值是多少”当作前一组件的属性。
_PROPERTY_FOLLOW = re.compile(
    r"(?:请问\s*)?(?:(?:默认值|默认配置|取值范围|返回值|参数类型|兼容性|使用限制)"
    r"(?:是)?(?:多少|什么|哪些|怎样|怎么样|如何|有哪些)?"
    r"|(?:怎么|如何)(?:用|使用|配置|设置|调用|修改|关闭|开启)"
    r"|(?:有|支持)哪些(?:参数|属性|事件|平台|版本|限制)|有(?:什么|哪些)限制)[呢吗？?。！!\s]*"
)


def constraints(text, explicit=None, *, scoped=False):
    """合并标签、自然语言条件与 API 筛选，拒绝有歧义或互相冲突的条件。"""
    text = text.casefold()
    tags = dict(explicit or {})
    found = {key: pattern.findall(text) for key, pattern in _FIELDS.items()}
    platforms = _PLATFORM.findall(text)
    versions = [a or b for a, b in _VERSION.findall(text)]
    components = [c for c in _COMPONENT.findall(text) if not _PLATFORM.fullmatch(c)]
    compare = bool(_COMPARE.search(text))
    if scoped or tags or any(found.values()) or components or (platforms and (versions or compare)):
        found["platform"].extend(platforms)
        found["version"].extend(versions)
        found["component"].extend(components)
    for key, values in found.items():
        if not values:
            continue
        if key == "version":
            values = [v.removeprefix("v") for v in values]
        values = list(dict.fromkeys(values))
        if len(values) > 1 and not compare:
            raise ValueError("请分开查询多个平台、版本或组件，或明确要求比较。")
        value = values if len(values) > 1 else values[0]
        if key in tags and tags[key] != value:
            raise ValueError("问题与筛选条件冲突，请确认平台、版本和组件。")
        tags[key] = value
    return tags


def update_business(text, previous, explicit=None):
    """本轮用户条件覆盖旧状态，独立问题重置上下文。"""
    old = {} if re.search(r"换个话题|新问题|重新开始|清空上下文", text) else previous
    scoped = bool(old.get("scope"))
    changes = constraints(text, explicit, scoped=scoped)
    compare = bool(_COMPARE.search(text))
    implicit = bool(old and _PROPERTY_FOLLOW.fullmatch(text))
    follow = bool(_FOLLOW.match(text))
    clear = _CLEAR.findall(text)
    inherit = (
        follow
        or implicit
        or bool(changes or clear)
        or (scoped and (compare or text.endswith(("呢", "呢？"))))
    )
    scope = dict(old.get("scope", {})) if inherit else {}
    recent = list(old.get("platforms", [])) if inherit else []
    for before, after in clear:
        name = before or after
        key = next(k for k, v in _LABELS.items() if name in v.split("|"))
        scope.pop(key, None)
        if key == "platform":
            recent = []
    platforms = changes.get("platform", [])
    if isinstance(platforms, str):
        platforms = [platforms]
    for platform in platforms:
        recent = [p for p in recent if p != platform] + [platform]
    if compare and "平台" in text and not platforms and len(recent) >= 2:
        changes.setdefault("platform", recent[-2:])
    scope.update(changes)
    if sum(isinstance(v, list) for v in scope.values()) > 1:
        raise ValueError("请一次只比较一个维度。")
    topic = text
    if scope or clear:
        for pattern in _FIELDS.values():
            topic = pattern.sub(" ", topic)
        topic = _PLATFORM.sub(" ", _COMPONENT.sub(" ", topic))
        topic = _VERSION.sub(" ", topic)
        topic = " ".join(topic.split()).strip(" 的，。？")
    if (
        inherit
        and old.get("topic")
        and (
            follow or (implicit and not scoped) or compare or clear or topic in ("", "呢", "怎么样")
        )
    ):
        topic = old["topic"]
    return dict(scope=scope, topic=topic[:240], platforms=recent[-2:])


def expand_scope(scope):
    """比较场景按条件分别召回，避免一端独占 Top-K。"""
    for key, value in scope.items():
        if isinstance(value, list):
            return [{**scope, key: item} for item in value]
    return [scope]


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

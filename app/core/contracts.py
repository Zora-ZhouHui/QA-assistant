"""编排节点与记忆服务共享的纯数据结构。"""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class SessionMemory:
    """一个会话的内存态快照：近轮原文 + 滚动摘要 + 业务状态。

    由 services/memory.py 的 MemoryService.load() 产出，
    被 agent/prompts.py 组装进 LLM 消息、被 agent/loop.py 作为入参传递。
    """

    messages: List[Dict[str, str]] = field(default_factory=list)
    running_summary: str = ""
    business: dict = field(default_factory=dict)

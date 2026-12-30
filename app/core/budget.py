"""Run-scoped model admission. Monetary limits apply between calls, not mid-stream."""

import asyncio
from contextvars import ContextVar
from decimal import Decimal

from app.config import settings
from app.core.usage import compute_cost

current_budget = ContextVar("current_budget", default=None)


class BudgetExceeded(Exception):
    pass


def unconfirmed_usage(data):
    """未结算的请求只阻止相应的按量预算，不能在恢复时猜测已消费额度。"""
    pending = data.get("unknown") or data.get("inflight")
    if settings.run_cost_cny and (pending or data.get("unpriced")):
        return "上一笔模型费用尚未确认"
    if settings.run_output_tokens and pending:
        return "上一笔模型用量尚未确认"
    return None


class RunBudget:
    def __init__(self, run):
        self.run = run
        self.lock = asyncio.Lock()
        self.serial = asyncio.Lock()
        self.data = run.state.get(
            "budget", dict(calls=0, output=0, cost="0", unknown=False, inflight=0)
        )
        self.reason = None

    def reject(self, reason):
        self.reason = reason
        raise BudgetExceeded(reason)

    async def reserve(self, model):
        async with self.lock:
            d = self.data
            if d["calls"] >= settings.run_model_calls:
                self.reject("模型调用次数已达上限")
            if reason := unconfirmed_usage(d):
                self.reject(reason)
            if settings.run_cost_cny:
                if compute_cost(model, dict(prompt_tokens=1, completion_tokens=1)) is None:
                    self.reject("缺少有效模型单价，无法执行费用控制")
                if Decimal(d["cost"]) >= Decimal(str(settings.run_cost_cny)):
                    self.reject("已达到模型费用阈值")
            cap = None
            if settings.run_output_tokens:
                cap = settings.run_output_tokens - d["output"]
                if cap <= 0:
                    self.reject("输出 Token 预算已用完")
            d["calls"] += 1
            d["inflight"] += 1
            await self.run.save(budget=d)
            return cap

    async def settle(self, model, usage):
        async with self.lock:
            d = self.data
            d["inflight"] -= 1
            if usage is None:
                d["unknown"] = True
            else:
                d["output"] += usage["completion_tokens"]
                cost = compute_cost(model, usage)
                if cost is None:
                    d["unpriced"] = True
                else:
                    d["cost"] = str(Decimal(d["cost"]) + Decimal(str(cost)))
            await self.run.save(budget=d)

    def report(self):
        d = self.data
        known = not (d["unknown"] or d["inflight"] or d.get("unpriced"))
        return dict(
            calls=d["calls"],
            max_calls=settings.run_model_calls,
            output_tokens=d["output"],
            max_output_tokens=settings.run_output_tokens,
            estimated_cny=float(d["cost"]) if known else None,
            threshold_cny=settings.run_cost_cny,
            blocked=self.reason,
        )

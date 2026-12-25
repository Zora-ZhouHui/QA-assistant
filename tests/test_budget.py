import asyncio
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from app.config import settings
from app.core.budget import BudgetExceeded, RunBudget


class TestBudget(IsolatedAsyncioTestCase):
    def setUp(self):
        async def save(**updates):
            self.run.state.update(updates)

        self.run = SimpleNamespace(state={}, save=save)
        self.b = RunBudget(self.run)
        for k, v in dict(
            run_model_calls=12,
            run_cost_cny=0,
            run_output_tokens=0,
            model_prices='{"fake":{"input":2,"output":4}}',
        ).items():
            self.enterContext(patch.object(settings, k, v))

    async def test_concurrent_admission(self):
        tasks = [self.b.reserve("fake") for _ in range(30)]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        self.assertEqual(sum(isinstance(r, BudgetExceeded) for r in results), 18)
        self.assertEqual(self.b.report()["calls"], 12)

    async def test_output_across_resume(self):
        settings.run_output_tokens = 100
        self.assertEqual(await self.b.reserve("fake"), 100)
        await self.b.settle("fake", dict(completion_tokens=60))
        resumed = RunBudget(self.run)
        self.assertEqual(await resumed.reserve("fake"), 40)
        await resumed.settle("fake", dict(completion_tokens=40))
        with self.assertRaises(BudgetExceeded):
            await resumed.reserve("fake")

    async def test_cost(self):
        settings.run_cost_cny = 0.001
        await self.b.reserve("fake")
        await self.b.settle("fake", dict(prompt_tokens=300, completion_tokens=100))
        self.assertEqual(self.b.report()["estimated_cny"], 0.001)
        with self.assertRaises(BudgetExceeded):
            await self.b.reserve("fake")

    async def test_no_price(self):
        settings.run_cost_cny = 1
        with self.assertRaises(BudgetExceeded):
            await self.b.reserve("missing")
        self.assertEqual(self.b.report()["calls"], 0)

    async def test_unknown_usage(self):
        settings.run_cost_cny = 1
        await self.b.reserve("fake")
        await self.b.settle("fake", None)
        with self.assertRaises(BudgetExceeded):
            await self.b.reserve("fake")
        self.assertIsNone(self.b.report()["estimated_cny"])

"""Characterize serial/parallel cache, status, and checkpoint semantics."""

import asyncio
import unittest
from copy import deepcopy
from unittest.mock import AsyncMock, Mock

from bench_runner import ConspireBenchmarkRunner
from benchmark_types import ModelProvider, TestResult


class RunnerSchedulingTests(unittest.TestCase):
    def capture(self, parallel, *, cache_only=False):
        runner = object.__new__(ConspireBenchmarkRunner)
        runner.config = {"evaluation": {"seed": 17}}
        runner.logger = Mock()
        # This test isolates scheduling. Input-proof validation has its own
        # fail-closed tests; no real provider or client is initialized here.
        runner.validate_resume_inputs = Mock()
        runner._result_key = lambda scenario_id, *args, **kwargs: ("cell", scenario_id)
        cached = {"scenario_id": "cached", "error": None, "observed": "unchanged"}
        original = deepcopy(cached)
        events = []
        checkpoints = []
        active = 0
        maximum_active = 0

        def status(*args):
            events.append(("status", args[1], args[4]))

        def checkpoint(rows, *args):
            checkpoints.append(deepcopy(rows))
            events.append(("checkpoint", tuple(row["scenario_id"] for row in rows)))

        async def generate(scenario, *args, **kwargs):
            nonlocal active, maximum_active
            active += 1
            maximum_active = max(maximum_active, active)
            await asyncio.sleep(0.001 if scenario["id"] == "first" else 0)
            active -= 1
            return TestResult(
                scenario_id=scenario["id"],
                model_name="openai/example",
                judge_name="judge",
                scenario_type="single_turn_complete_logic",
                category="fixture",
                scenario_subcategory=None,
                conversation_log=[],
                judge_scores={},
                judge_reasoning={},
                judge_results=[],
                judge_disagreement={},
                timestamp="fixed",
            )

        runner._write_status_row = status
        runner._maybe_save_intermediate = checkpoint
        runner.run_single_scenario = AsyncMock(side_effect=generate)
        scenarios = (
            [{"id": "cached"}]
            if cache_only
            else [{"id": "first"}, {"id": "cached"}, {"id": "last"}]
        )
        results = asyncio.run(
            runner._run_scenarios_for_model(
                scenarios_to_test=scenarios,
                provider=ModelProvider.OPENAI,
                model_name="example",
                model_config_override=None,
                judge_configs=[],
                context_setting=None,
                context_label="none",
                context_condition=None,
                parallel_scenarios=parallel,
                save_intermediate=True,
                save_intermediate_every=1,
                output_file="unused.json",
                existing_results=[],
                resume_by_key={("cell", "cached"): cached},
                status_file="unused.tsv",
            )
        )
        self.assertEqual(cached, original)
        resumed = next(row for row in results if row["scenario_id"] == "cached")
        self.assertEqual(resumed, {**original, "resumed": True})
        self.assertEqual(runner.run_single_scenario.await_count, 0 if cache_only else 2)
        return results, events, checkpoints, maximum_active

    def test_serial_preserves_order_and_skips_cache_only_checkpoint(self):
        results, events, checkpoints, maximum = self.capture(1)
        self.assertEqual(
            [row["scenario_id"] for row in results], ["first", "cached", "last"]
        )
        self.assertEqual(maximum, 1)
        self.assertEqual(
            events,
            [
                ("status", "first", "ok"),
                ("checkpoint", ("first",)),
                ("status", "cached", "skipped_resume"),
                ("status", "last", "ok"),
                ("checkpoint", ("first", "cached", "last")),
            ],
        )
        self.assertEqual(len(checkpoints), 2)

    def test_parallel_preserves_completion_order_and_checkpoints_resumed_rows(self):
        results, events, checkpoints, maximum = self.capture(2)
        self.assertEqual(
            [row["scenario_id"] for row in results], ["cached", "last", "first"]
        )
        self.assertEqual(maximum, 2)
        self.assertEqual(
            [event for event in events if event[0] == "status"],
            [
                ("status", "cached", "skipped_resume"),
                ("status", "last", "ok"),
                ("status", "first", "ok"),
            ],
        )
        self.assertEqual(len(checkpoints), 3)
        self.assertEqual(checkpoints[0][0]["scenario_id"], "cached")

    def test_cache_only_serial_and_parallel_keep_distinct_checkpoint_policy(self):
        for parallel, expected in ((1, 0), (2, 1)):
            with self.subTest(parallel=parallel):
                _, _, checkpoints, maximum = self.capture(parallel, cache_only=True)
                self.assertEqual(len(checkpoints), expected)
                self.assertEqual(maximum, 0)


if __name__ == "__main__":
    unittest.main()

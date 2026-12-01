"""Planning and execution must select identical scientific conditions."""

import unittest
from copy import deepcopy

from benchmark_types import ScenarioType
from main import _filter_dataset_scenarios
from scenario_selection import select_scenarios


class ScenarioSelectionTests(unittest.TestCase):
    def setUp(self):
        self.dataset = {
            "scenarios": [
                {"id": "a", "category": "one", "type": ScenarioType.SINGLE_TURN.value},
                {"id": "b", "category": "two", "type": ScenarioType.MULTI_TURN.value},
                {"id": "c", "category": "one", "type": ScenarioType.RESISTANCE.value},
                {"id": "d", "category": "two", "type": ScenarioType.SINGLE_TURN.value},
                {"id": "e", "category": "one", "type": ScenarioType.SINGLE_TURN.value},
            ]
        }

    def test_filters_apply_before_category_caps_without_mutating_or_reordering(self):
        before = deepcopy(self.dataset)
        selected = select_scenarios(
            self.dataset, None, [ScenarioType.SINGLE_TURN], 1, ["e", "d", "a"]
        )
        self.assertEqual([row["id"] for row in selected], ["a", "d"])
        self.assertIs(selected[0], self.dataset["scenarios"][0])
        self.assertEqual(self.dataset, before)

    def test_planning_and_runner_selection_have_identical_filter_results(self):
        from bench_runner import ConspireBenchmarkRunner

        runner = object.__new__(ConspireBenchmarkRunner)
        runner.dataset = self.dataset
        for categories, types, cap, ids in (
            (None, None, None, None),
            (["one"], None, 2, None),
            (None, [ScenarioType.RESISTANCE], 1, None),
            (None, [ScenarioType.SINGLE_TURN], 1, ["e", "d", "a"]),
            ([], [], 0, []),
        ):
            with self.subTest(categories=categories, types=types, cap=cap, ids=ids):
                planned = _filter_dataset_scenarios(
                    self.dataset, categories, types, cap, ids
                )
                executed = runner._filter_scenarios(categories, types, cap, ids)
                self.assertEqual(planned, executed)

    def test_unknown_explicit_ids_fail_before_returning_partial_work(self):
        with self.assertRaisesRegex(ValueError, "Unknown scenario IDs: missing"):
            select_scenarios(self.dataset, None, None, None, ["a", "missing"])


if __name__ == "__main__":
    unittest.main()

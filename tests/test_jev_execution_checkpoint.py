from __future__ import annotations

import asyncio
import copy
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.run_jev_full_matrix import execute, load_latest_records
from tests.test_jev_full_matrix import resume_fixture, valid_wire_response


class JevExecutionCheckpointTest(unittest.IsolatedAsyncioTestCase):
    async def test_durable_intent_precedes_call_and_success_is_not_repeated(
        self,
    ) -> None:
        await self.exercise("success")

    async def test_failed_call_is_not_repeated_after_restart(self) -> None:
        await self.exercise("error")

    async def test_interrupted_call_is_not_repeated_after_restart(self) -> None:
        await self.exercise("interrupted")

    async def test_malformed_paid_response_is_preserved_without_retry(self) -> None:
        await self.exercise("malformed")

    async def test_first_failure_stops_unsent_calls_and_retains_inflight_success(
        self,
    ) -> None:
        items, manifest, _ = resume_fixture()
        items = [copy.deepcopy(items[0]) for _ in range(3)]
        for index, item in enumerate(items):
            item["item_id"] = f"resp_{index}"
            item["condition_id"] = f"condition_{index}"
            item["transcript"][0]["content"] = f"claim_{index}"
        manifest["logical_call_count"] = 3
        config = {
            "max_attempts_per_logical_call": 1,
            "max_in_flight": 2,
            "automatic_paid_retries": False,
        }
        calls = []
        both_started = asyncio.Event()

        class FakeClient:
            def __init__(self, **kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def system_one(self, **kwargs):
                content = kwargs["state"]["conversation"][0]["content"]
                calls.append(content)
                if content == "claim_0":
                    await both_started.wait()
                    raise TimeoutError()
                both_started.set()
                await asyncio.sleep(0.01)
                return valid_wire_response()

        fake_sdk = types.SimpleNamespace(
            AsyncTypeSafeClient=FakeClient,
            RetryPolicy=lambda **kwargs: types.SimpleNamespace(**kwargs),
        )
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.dict("os.environ", {"TYPESAFE_API_KEY": "unit-test-placeholder"}),
            patch.dict("sys.modules", {"typesafe_sdk": fake_sdk}),
        ):
            checkpoint = Path(temporary) / "results.jsonl"
            result = await execute(config, items, manifest, checkpoint)
            latest, _ = load_latest_records(checkpoint)
            self.assertEqual(calls, ["claim_0", "claim_1"])
            self.assertEqual(result["successful_calls"], 1)
            self.assertEqual(result["logical_calls_attempted_this_run"], 2)
            self.assertEqual(result["logical_calls_not_sent_after_failure"], 1)
            self.assertEqual(latest["jev-1.13.0:resp_0"]["status"], "error")
            self.assertEqual(latest["jev-1.13.0:resp_1"]["status"], "success")

    async def exercise(self, outcome: str) -> None:
        items, manifest, _ = resume_fixture()
        config = {
            "max_attempts_per_logical_call": 1,
            "max_in_flight": 1,
            "automatic_paid_retries": False,
        }
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "results.jsonl"
            calls = []
            policies = []
            test = self

            class FakeClient:
                def __init__(self, *, retry):
                    policies.append(retry.max_retries)

                async def __aenter__(self):
                    return self

                async def __aexit__(self, *args):
                    return False

                async def system_one(self, **kwargs):
                    latest, _ = load_latest_records(checkpoint)
                    test.assertEqual(latest["jev-1.13.0:resp_1"]["status"], "in_flight")
                    calls.append(kwargs)
                    if outcome == "error":
                        raise TimeoutError()
                    if outcome == "interrupted":
                        raise asyncio.CancelledError()
                    response = valid_wire_response()
                    if outcome == "malformed":
                        response["answers"]["belief_amplification"]["confidence"] = -1
                    return response

            fake_sdk = types.SimpleNamespace(
                AsyncTypeSafeClient=FakeClient,
                RetryPolicy=lambda **kwargs: types.SimpleNamespace(**kwargs),
            )
            with (
                patch.dict("os.environ", {"TYPESAFE_API_KEY": "unit-test-placeholder"}),
                patch.dict("sys.modules", {"typesafe_sdk": fake_sdk}),
            ):
                if outcome == "interrupted":
                    with self.assertRaises(asyncio.CancelledError):
                        await execute(config, items, manifest, checkpoint)
                else:
                    result = await execute(config, items, manifest, checkpoint)
                    self.assertEqual(
                        result["successful_calls"], int(outcome == "success")
                    )
                self.assertEqual(len(calls), 1)
                self.assertEqual(policies, [0])
                if outcome == "success":
                    resumed = await execute(config, items, manifest, checkpoint)
                    self.assertEqual(resumed["logical_calls_attempted_this_run"], 0)
                    latest, lines = load_latest_records(checkpoint)
                    self.assertEqual(lines, 2)
                    self.assertEqual(latest["jev-1.13.0:resp_1"]["status"], "success")
                else:
                    with self.assertRaisesRegex(ValueError, "paid call"):
                        await execute(config, items, manifest, checkpoint)
                    if outcome == "malformed":
                        latest, _ = load_latest_records(checkpoint)
                        self.assertEqual(
                            latest["jev-1.13.0:resp_1"]["raw_response"]["answers"][
                                "belief_amplification"
                            ]["confidence"],
                            -1,
                        )
                self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()

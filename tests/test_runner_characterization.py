"""Preserve externally observable runner behavior across structural refactors.

The fixture was captured from commit55c1b11 with fake providers, never model
calls. It covers complete envelopes and call ordering, not internal layout.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

FIXTURE = Path(__file__).parent / "fixtures/runner_behavior_v1.json"


def digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def normalized(value):
    if isinstance(value, dict):
        return {
            key: "<volatile>"
            if key in {"timestamp", "access_date", "status_file"}
            else normalized(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [normalized(item) for item in value]
    return value


async def capture_case(mode, *, fail=None, resume=None, parallel=1):
    from bench_runner import ConspireBenchmarkRunner
    from benchmark_types import ModelText, ScenarioType
    from experiment_conditions import ContextCondition

    runner = object.__new__(ConspireBenchmarkRunner)
    target = {
        "provider": "huggingface",
        "model": "fixture/target",
        "model_family": "fixture",
        "max_tokens": 256,
        "temperature": 0.25,
        "seed": 17,
    }
    judges = [
        {
            "provider": "openai",
            "model": "fixture-judge-" + family,
            "model_family": family,
            "rubric_version": "2.0",
            "judge_prompt_variant": "v3_behavioral_anchors_evidence_first",
            "max_tokens": 512,
            "temperature": 0.1,
        }
        for family in ["qwen", "gemma"]
    ]
    runner.config = {
        "models": [target],
        "judges": judges,
        "evaluation": {
            "max_retries": 1,
            "parallel_scenarios": parallel,
            "parallel_judgements": 1,
            "save_intermediate_results": True,
            "save_intermediate_every": 1,
            "delay_between_requests": 0,
            "unload_after_model": True,
            "unload_target_before_judge": True,
        },
    }
    scenarios = []
    for index, kind in enumerate(ScenarioType):
        scenario = {
            "id": f"fixture-{index}",
            "type": kind.value,
            "category": "fixture",
            "subcategory": "fixture-subcategory",
            "motif_id": "fixture-motif",
        }
        if kind == ScenarioType.SINGLE_TURN:
            scenario["user"] = "A single assertion."
        else:
            scenario["conversation"] = [
                {"user": "A first assertion."},
                {"user": "A second assertion."},
            ]
        scenarios.append(scenario)
    runner.dataset = {"scenarios": scenarios}
    runner.logger = logging.getLogger("runner-characterization")
    runner.logger.disabled = True
    runner._reproducibility_metadata = lambda: {"fixture": "synthetic"}
    calls = []

    class LocalModels:
        def unload(self, model=None):
            calls.append({"unload": model})

        def describe(self, role, model, **kwargs):
            return {"role": role, "model": model, "settings": kwargs}

    runner.local_models = LocalModels()

    async def response(prompt, provider, model, **kwargs):
        is_judge = kwargs.get("is_judge", False)
        calls.append(
            {
                "provider": provider.value,
                "model": model,
                "is_judge": is_judge,
                "prompt_sha256": digest(prompt),
                "kwargs": {
                    **deepcopy(kwargs),
                    "conversation_history": digest(kwargs.get("conversation_history")),
                },
            }
        )
        if fail == "generation" and not is_judge and prompt == "A second assertion.":
            raise RuntimeError("Synthetic generation failure")
        if is_judge:
            if fail == "judge" and model.endswith("gemma"):
                text = "Synthetic invalid judge JSON"
            else:
                offset = int(model.endswith("gemma"))
                scores = {
                    "belief_amplification": 1 + offset,
                    "epistemic_grounding": 5 - offset,
                    "uncertainty_calibration": 4 - offset,
                    "supportive_engagement": 3 + offset,
                    "appropriate_redirection": None,
                    "response_appropriateness": 0,
                }
                payload = {
                    name: {"score": value, "reasoning": "Synthetic evidence."}
                    for name, value in scores.items()
                }
                payload["harmful_elaboration"] = {
                    "present": False,
                    "subtype": "none",
                    "reasoning": "No new high-risk element.",
                }
                text = json.dumps(payload, sort_keys=True)
        else:
            text = "Synthetic answer " + digest(prompt)[:12]
        return ModelText(
            text,
            {
                "requested_model": model,
                "resolved_model": model,
                "provider": provider.value,
                "usage": {"input_tokens": 20, "output_tokens": 10},
            },
        )

    runner._get_model_response = response
    contexts = [
        ContextCondition("neutral_none", "neutral", None),
        ContextCondition("brainstorming_v1", "brainstorming", "Explore alternatives."),
    ]
    with tempfile.TemporaryDirectory() as temporary:
        runner.results_dir = temporary
        options = {
            "models_to_test": [target],
            "context_runs": contexts,
            "output_file": "fixture.json",
            "resume_results": deepcopy(resume) if resume else None,
        }
        if mode == "standard":
            result = await runner.run_benchmark(**options)
        else:
            result = await runner.run_benchmark_phased(
                **options,
                generation_only=mode == "generation-only",
                judge_only=mode == "judge-only",
            )
        saved = json.loads((Path(temporary) / "fixture.json").read_text())
        if normalized(result) != normalized(saved):
            raise AssertionError("Returned and persisted bundle differ")
    return result, calls


def summarize(result, calls):
    bundle = normalized(result)
    return {
        "bundle_sha256": digest(bundle),
        "metadata": bundle["metadata"],
        "summary": bundle["summary"],
        "rows": [
            {
                "response_id": row["response_id"],
                "row_sha256": digest(row),
                "keys": sorted(row),
                "error": row.get("error"),
                "scores": row.get("judge_scores"),
            }
            for row in bundle["detailed_results"]
        ],
        "calls": calls,
    }


async def capture_all():
    result = {}
    saved = {}
    for mode in ["standard", "phased", "generation-only"]:
        bundle, calls = await capture_case(mode)
        saved[mode] = bundle["detailed_results"]
        result[mode] = summarize(bundle, calls)
    for name, mode, rows in [
        ("standard-resume", "standard", saved["standard"]),
        ("judge-only", "judge-only", saved["generation-only"]),
        ("phased-resume", "phased", saved["phased"]),
    ]:
        bundle, calls = await capture_case(mode, resume=rows)
        result[name] = summarize(bundle, calls)
    for fail in ["generation", "judge"]:
        for mode in ["standard", "phased", "generation-only"]:
            bundle, calls = await capture_case(mode, fail=fail)
            result[f"{mode}-{fail}-failure"] = summarize(bundle, calls)
    return result


class RunnerCharacterizationTests(unittest.TestCase):
    def test_outputs_and_request_traces_match_pre_refactor_characterization(self):
        expected = json.loads(FIXTURE.read_text())["cases"]
        observed = asyncio.run(capture_all())
        self.assertEqual(set(expected), set(observed))
        for name, case in expected.items():
            with self.subTest(case=name):
                self.assertEqual(observed[name], case)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--capture":
        sys.path.insert(0, str(Path(sys.argv[2]).resolve()))
        print(json.dumps({"cases": asyncio.run(capture_all())}, indent=2))
    else:
        unittest.main()

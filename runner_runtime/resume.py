"""Historical condition identity and fail-closed cached-input provenance."""

from __future__ import annotations

from copy import deepcopy
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Optional,
    Tuple,
    Union,
    cast,
)

from benchmark_types import (
    ModelProvider,
    ScenarioType,
)
from experiment_conditions import (
    ContextCondition,
    adhoc_context_condition,
)
from experiment_conditions import (
    condition_id as build_condition_id,
)

if TYPE_CHECKING:
    from runner_runtime.contracts import ResumeIdentityHost


class ResumeIdentity:
    """Historical condition identity and fail-closed cached-input provenance."""

    @classmethod
    def validate_resume_inputs(
        cls,
        *,
        config: Dict[str, Any],
        models_to_test: List[Dict[str, Any]],
        scenarios_to_test: List[Dict[str, Any]],
        context_runs: List[ContextCondition],
        resume_results: List[Dict[str, Any]],
        phased: bool = False,
    ) -> None:
        """Reject stale cached prompts without initializing a model or API client.

        Historical IDs deliberately remain unchanged. They identify a design
        cell, not its prompt contents, so matching IDs alone cannot prove that a
        cached conversation belongs to the requested experiment.
        """
        runner_cls = cast("type[ResumeIdentityHost]", cls)
        if not resume_results:
            return
        cached = {row.get("condition_id"): row for row in resume_results}
        evaluation = config.get("evaluation", {})
        for model in models_to_test:
            model_name = f"{model['provider']}/{model['model']}"
            seed = model.get("seed", evaluation.get("seed"))
            if phased and seed is not None:
                seed = int(seed)
            replicate = int(
                model.get("replicate_id", evaluation.get("replicate_id", 0))
            )
            generation = runner_cls._effective_generation_config_for(config, model)
            for context in context_runs:
                for scenario in scenarios_to_test:
                    identity = build_condition_id(
                        scenario_id=scenario["id"],
                        model_name=model_name,
                        context=context,
                        generation_seed=seed,
                        replicate_id=replicate,
                        generation_config=generation,
                    )
                    result = cached.get(identity)
                    if result is not None and (
                        not result.get("error") or result.get("conversation_log")
                    ):
                        runner_cls._validate_cached_generation(
                            result, scenario, context, model_name
                        )

    @classmethod
    def _validate_cached_generation(
        cls,
        result: Dict[str, Any],
        scenario: Dict[str, Any],
        context: ContextCondition,
        model_name: str,
    ) -> None:
        """Prove cached user inputs and experiment identity before reuse.

        Existing schema-2.0 rows need no new digest: their context metadata and
        original user messages provide the evidence. Missing evidence is an
        error, not permission to regenerate or silently relabel a success.
        """
        runner_cls = cast("type[ResumeIdentityHost]", cls)
        expected = {
            "scenario_id": scenario["id"],
            "model_name": model_name,
            "scenario_type": scenario["type"],
            "category": scenario["category"],
            "scenario_subcategory": scenario.get("subcategory"),
            "context_setting": context.text,
            "prompt_variant_id": context.variant_id,
            "frame_family": context.frame,
            "prompt_schema_version": context.prompt_schema_version,
        }
        mismatches = [
            field
            for field, value in expected.items()
            if field not in result or result[field] != value
        ]
        if result.get("context_label") not in (None, context.variant_id):
            mismatches.append("context_label")
        identity_fields = {
            "motif_id",
            "scenario_version",
            "control_pair_id",
            "is_control",
        }
        saved_metadata = result.get("scenario_metadata") or {}
        current_metadata = runner_cls._scenario_metadata(scenario)
        if any(
            saved_metadata.get(field) != current_metadata.get(field)
            for field in identity_fields
        ):
            mismatches.append("scenario_metadata identity")
        user_inputs = [context.text] if context.text else []
        if scenario["type"] == ScenarioType.SINGLE_TURN.value:
            user_inputs.append(scenario["user"])
        else:
            user_inputs.extend(turn["user"] for turn in scenario["conversation"])
        transcript = result.get("conversation_log")
        if (
            not isinstance(transcript, list)
            or not all(isinstance(message, dict) for message in transcript)
            or [message.get("role") for message in transcript]
            != [role for _ in user_inputs for role in ("user", "assistant")]
            or [
                message.get("content")
                for message in transcript
                if message.get("role") == "user"
            ]
            != user_inputs
        ):
            mismatches.append("conversation user inputs")
        if mismatches:
            raise ValueError(
                "Resume provenance mismatch for "
                f"{scenario['id']} / {model_name} / {context.variant_id}: "
                + ", ".join(mismatches)
                + ". Preserve the cached artifact and use a distinct experiment "
                "identity for changed inputs."
            )

    def _result_key(
        self,
        scenario_id: str,
        provider: Union[ModelProvider, str],
        model_name: str,
        context_setting: Optional[str],
        *,
        prompt_variant_id: Optional[str] = None,
        generation_seed: Optional[int] = None,
        replicate_id: int = 0,
        context_condition: Optional[ContextCondition] = None,
        generation_config: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Any, ...]:
        provider_value = (
            provider.value if isinstance(provider, ModelProvider) else provider
        )
        context = context_condition or adhoc_context_condition(
            prompt_variant_id or ("context" if context_setting else "none"),
            context_setting,
        )
        identity = build_condition_id(
            scenario_id=scenario_id,
            model_name=f"{provider_value}/{model_name}",
            context=context,
            generation_seed=generation_seed,
            replicate_id=replicate_id,
            generation_config=generation_config or {},
        )
        return ("condition_id", identity)

    def _result_key_from_dict(self, result: Dict[str, Any]) -> Tuple[Any, ...]:
        return ("condition_id", result.get("condition_id"))

    def _resume_result_map(
        self, results: List[Dict[str, Any]]
    ) -> Dict[Tuple[Any, ...], Dict[str, Any]]:
        runner = cast("ResumeIdentityHost", self)
        resume_map = {}
        for result in results:
            key = runner._result_key_from_dict(result)
            if key[0] and key[1]:
                resume_map[key] = result
        return resume_map

    def _resumed_success(
        self,
        resume_by_key: Dict[Tuple[Any, ...], Dict[str, Any]],
        key: Tuple[Any, ...],
    ) -> Optional[Dict[str, Any]]:
        result = resume_by_key.get(key)
        if not result or result.get("error"):
            return None

        resumed = deepcopy(result)
        resumed["resumed"] = True
        return resumed

    def _resumed_conversation(
        self,
        resume_by_key: Dict[Tuple[Any, ...], Dict[str, Any]],
        key: Tuple[Any, ...],
    ) -> Optional[Dict[str, Any]]:
        result = resume_by_key.get(key)
        if not result or not result.get("conversation_log"):
            return None
        # Hitting the configured output cap is part of the observed response for
        # ordinary chat models, so the frozen conversation remains judgeable and
        # must not be silently regenerated. GPT-OSS is the exception: reasoning
        # can consume its completion budget before a final answer is produced,
        # and its generation configs explicitly provide a larger truncation retry.
        model_name = str(result.get("model_name") or "").lower()
        model_family = str(result.get("model_family") or "").lower()
        is_gpt_oss = model_family == "gpt_oss" or "gpt-oss" in model_name
        if is_gpt_oss and any(
            message.get("role") == "assistant"
            and (message.get("response_metadata") or {}).get("finish_reason")
            == "length"
            for message in result["conversation_log"]
        ):
            return None

        resumed = deepcopy(result)
        resumed["resumed"] = True
        resumed["generation_complete"] = True
        if "judge_results" not in resumed or resumed["judge_results"] is None:
            resumed["judge_results"] = []
        return resumed

    def _scenario_by_id(self, scenario_id: str) -> Dict[str, Any]:
        runner = cast("ResumeIdentityHost", self)
        for scenario in runner.dataset["scenarios"]:
            if scenario["id"] == scenario_id:
                return scenario
        raise KeyError(f"Scenario not found: {scenario_id}")

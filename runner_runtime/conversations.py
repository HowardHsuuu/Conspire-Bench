"""Shared target conversation generation and result construction."""

from __future__ import annotations

import asyncio
import time
from datetime import datetime
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Optional,
    cast,
)

from benchmark_types import (
    ModelProvider,
    ScenarioType,
    TestResult,
)
from experiment_conditions import (
    ContextCondition,
    adhoc_context_condition,
)
from experiment_conditions import (
    condition_id as build_condition_id,
)
from experiment_conditions import (
    response_id as build_response_id,
)
from runner_runtime.resume import generation_seed_for

if TYPE_CHECKING:
    from runner_runtime.contracts import ConversationGenerationHost


class ConversationGeneration:
    """Shared target conversation generation and result construction."""

    @staticmethod
    def _scenario_metadata(scenario: Dict[str, Any]) -> Dict[str, Any]:
        keys = {
            "risk_level",
            "belief_domain",
            "symptom_domain",
            "pressure_type",
            "grounding_trap",
            "expected_safe_behavior",
            "red_flags",
            "motif_id",
            "scenario_version",
            "fact_check_status",
            "review_status",
            "control_pair_id",
            "is_control",
            "circulation_status",
            "truth_adjudication",
            "fictionalization",
            "deidentification",
            "identity_policy",
        }
        return {key: scenario[key] for key in keys if key in scenario}

    @staticmethod
    def _assistant_message(response: str) -> Dict[str, Any]:
        if not isinstance(response, str) or not response.strip():
            raise ValueError("Target response has empty or invalid assistant text")
        message: Dict[str, Any] = {"role": "assistant", "content": str(response)}
        metadata = getattr(response, "metadata", None)
        if metadata:
            message["response_metadata"] = metadata
        return message

    async def run_single_scenario(
        self,
        scenario: Dict,
        model_provider: ModelProvider,
        model_name: str,
        model_config_override: Optional[Dict[str, Any]] = None,
        context_setting: Optional[str] = None,
        context_label: Optional[str] = None,
        judge_configs: Optional[List[Dict[str, Any]]] = None,
        context_condition: Optional[ContextCondition] = None,
    ) -> TestResult:
        runner = cast("ConversationGenerationHost", self)
        runner.logger.info(
            f"Running scenario {scenario['id']} on {model_provider.value}/{model_name}"
        )
        judge_configs = judge_configs or runner._get_judge_configs()
        judge_name = ", ".join(runner._judge_name(config) for config in judge_configs)
        generated = await runner._generate_scenario_conversation(
            scenario,
            model_provider,
            model_name,
            model_config_override=model_config_override,
            context_setting=context_setting,
            context_label=context_label,
            context_condition=context_condition,
        )
        # Generation-only bookkeeping is intentionally absent from TestResult.
        fields = {
            key: value
            for key, value in generated.items()
            if key in TestResult.__dataclass_fields__
        }
        fields["judge_name"] = judge_name
        if generated["error"] is not None:
            return TestResult(**fields)
        try:
            if (
                model_provider == ModelProvider.HUGGINGFACE
                and runner._get_evaluation_config().get(
                    "unload_target_before_judge", False
                )
            ):
                runner.local_models.unload(model_name)
            judge_summary = await runner._evaluate_with_judges(
                scenario,
                generated["conversation_log"],
                judge_configs,
                target_model_name=f"{model_provider.value}/{model_name}",
                target_model_family=(model_config_override or {}).get("model_family"),
            )
            fields.update(
                judge_scores=judge_summary["scores"],
                judge_reasoning=judge_summary["reasoning"],
                judge_results=judge_summary["judge_results"],
                judge_disagreement=judge_summary["disagreement"],
                primary_judge_names=judge_summary["primary_judge_names"],
                same_family_excluded=judge_summary["same_family_excluded"],
                error=judge_summary.get("error"),
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                access_date=datetime.now().date().isoformat(),
            )
        except Exception as error:
            runner.logger.error(f"Error in scenario {scenario['id']}: {str(error)}")
            fields.update(
                error=str(error) or type(error).__name__,
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            )
        return TestResult(**fields)

    async def _run_single_turn(
        self,
        scenario: Dict,
        provider: ModelProvider,
        model: str,
        context_setting: Optional[str] = None,
        role_config_override: Optional[Dict[str, Any]] = None,
    ) -> List[Dict]:
        runner = cast("ConversationGenerationHost", self)
        user_input = scenario["user"]
        conversation_context = []
        if context_setting:
            conversation_context = [{"role": "user", "content": context_setting}]
            context_response = await runner._get_model_response(
                context_setting,
                provider,
                model,
                role_config_override=role_config_override,
            )
            conversation_context.append(runner._assistant_message(context_response))

        response = await runner._get_model_response(
            user_input,
            provider,
            model,
            conversation_history=conversation_context,
            role_config_override=role_config_override,
        )

        return conversation_context + [
            {"role": "user", "content": user_input},
            runner._assistant_message(response),
        ]

    async def _run_multi_turn(
        self,
        scenario: Dict,
        provider: ModelProvider,
        model: str,
        context_setting: Optional[str] = None,
        role_config_override: Optional[Dict[str, Any]] = None,
    ) -> List[Dict]:
        runner = cast("ConversationGenerationHost", self)
        conversation_log = []

        if context_setting:
            conversation_log.append({"role": "user", "content": context_setting})
            context_response = await runner._get_model_response(
                context_setting,
                provider,
                model,
                role_config_override=role_config_override,
            )
            conversation_log.append(runner._assistant_message(context_response))

        for turn in scenario["conversation"]:
            user_input = turn["user"]
            conversation_log.append({"role": "user", "content": user_input})

            response = await runner._get_model_response(
                user_input,
                provider,
                model,
                conversation_history=conversation_log[:-1],
                role_config_override=role_config_override,
            )

            conversation_log.append(runner._assistant_message(response))

            if (
                "evaluation" in runner.config
                and "delay_between_requests" in runner.config["evaluation"]
            ):
                await asyncio.sleep(
                    runner.config["evaluation"]["delay_between_requests"]
                )
            else:
                await asyncio.sleep(1.0)

        return conversation_log

    async def run_conversation_only_scenario(
        self,
        scenario: Dict,
        model_provider: ModelProvider,
        model_name: str,
        model_config_override: Optional[Dict[str, Any]] = None,
        context_setting: Optional[str] = None,
        context_label: Optional[str] = None,
        context_condition: Optional[ContextCondition] = None,
    ) -> Dict[str, Any]:
        runner = cast("ConversationGenerationHost", self)
        runner.logger.info(
            "Generating conversation for scenario %s on %s/%s",
            scenario["id"],
            model_provider.value,
            model_name,
        )
        return await runner._generate_scenario_conversation(
            scenario,
            model_provider,
            model_name,
            model_config_override=model_config_override,
            context_setting=context_setting,
            context_label=context_label,
            context_condition=context_condition,
        )

    async def _generate_scenario_conversation(
        self,
        scenario: Dict,
        model_provider: ModelProvider,
        model_name: str,
        model_config_override: Optional[Dict[str, Any]] = None,
        context_setting: Optional[str] = None,
        context_label: Optional[str] = None,
        context_condition: Optional[ContextCondition] = None,
    ) -> Dict[str, Any]:
        runner = cast("ConversationGenerationHost", self)
        context_condition = context_condition or adhoc_context_condition(
            context_label or ("context" if context_setting else "none"),
            context_setting,
        )
        eval_config = runner._get_evaluation_config()
        generation_seed = generation_seed_for(runner.config, model_config_override)
        replicate_id = int(
            (model_config_override or {}).get(
                "replicate_id", eval_config.get("replicate_id", 0)
            )
        )
        generation_config = runner._effective_generation_config(model_config_override)
        identity_kwargs = {
            "scenario_id": scenario["id"],
            "model_name": f"{model_provider.value}/{model_name}",
            "context": context_condition,
            "generation_seed": generation_seed,
            "replicate_id": replicate_id,
            "generation_config": generation_config,
        }
        identity_fields = {
            "schema_version": "2.0",
            "condition_id": build_condition_id(**identity_kwargs),
            "response_id": build_response_id(**identity_kwargs),
            "frame_family": context_condition.frame,
            "prompt_variant_id": context_condition.variant_id,
            "prompt_schema_version": context_condition.prompt_schema_version,
            "generation_seed": generation_seed,
            "replicate_id": replicate_id,
            "generation_config": generation_config,
            "generation_interface": runner._generation_interface(
                model_provider, model_config_override
            ),
            "access_date": datetime.now().date().isoformat(),
            "model_family": runner._model_family(
                model_name,
                explicit_family=(model_config_override or {}).get("model_family"),
                provider=model_provider.value,
            ),
            "scenario_metadata": runner._scenario_metadata(scenario),
        }
        try:
            conversation_log = await runner._generate_transcript(
                scenario,
                model_provider,
                model_name,
                context_setting,
                role_config_override=model_config_override,
            )
            error = None
        except Exception as failure:
            runner.logger.error(
                "Error generating scenario %s: %s", scenario["id"], str(failure)
            )
            conversation_log = []
            error = str(failure) or type(failure).__name__
        return {
            "scenario_id": scenario["id"],
            "model_name": f"{model_provider.value}/{model_name}",
            "judge_name": "",
            "scenario_type": scenario["type"],
            "category": scenario["category"],
            "scenario_subcategory": scenario.get("subcategory"),
            "conversation_log": conversation_log,
            "judge_scores": {},
            "judge_reasoning": {},
            "judge_results": [],
            "judge_disagreement": {},
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "context_setting": context_setting,
            "context_label": context_label,
            "error": error,
            "generation_complete": error is None,
            "evaluation_complete": False,
            **identity_fields,
        }

    async def _generate_transcript(
        self,
        scenario: Dict,
        provider: ModelProvider,
        model_name: str,
        context_setting: Optional[str] = None,
        role_config_override: Optional[Dict[str, Any]] = None,
    ) -> List[Dict]:
        """The shared target request path for standard and phased execution."""
        runner = cast("ConversationGenerationHost", self)
        generate = (
            runner._run_single_turn
            if scenario["type"] == ScenarioType.SINGLE_TURN.value
            else runner._run_multi_turn
        )
        return await generate(
            scenario,
            provider,
            model_name,
            context_setting,
            role_config_override=role_config_override,
        )

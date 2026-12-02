"""Bounded scenario and judge queues shared by execution workflows."""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Optional,
    Tuple,
    cast,
)

from benchmark_types import (
    ModelProvider,
)
from experiment_conditions import (
    ContextCondition,
    adhoc_context_condition,
)
from runner_runtime.resume import generation_seed_for

if TYPE_CHECKING:
    from runner_runtime.contracts import ScenarioSchedulingHost


class ScenarioScheduling:
    """Bounded scenario and judge queues shared by execution workflows."""

    async def _run_conversations_for_contexts(
        self,
        *,
        scenarios_to_test: List[Dict[str, Any]],
        provider: ModelProvider,
        model_name: str,
        model_config: Dict[str, Any],
        context_conditions: List[ContextCondition],
        parallel_scenarios: int,
        save_intermediate: bool,
        save_intermediate_every: int,
        output_file: str,
        existing_results: List[Dict[str, Any]],
        resume_by_key: Dict[Tuple[Any, ...], Dict[str, Any]],
        status_file: str,
        judge_only: bool,
    ) -> List[Dict[str, Any]]:
        """Generate several context slices through one bounded work queue.

        Keeping one semaphore across context conditions prevents the tail of one
        slice from draining server concurrency before the next slice starts. The
        returned order remains context-major and scenario-minor, matching the
        historical serial-context implementation.
        """
        runner = cast("ScenarioSchedulingHost", self)

        eval_config = runner._get_evaluation_config()
        generation_seed = generation_seed_for(runner.config, model_config)
        replicate_id = int(
            model_config.get("replicate_id", eval_config.get("replicate_id", 0))
        )
        generation_config = runner._effective_generation_config(model_config)
        semaphore = asyncio.Semaphore(max(1, parallel_scenarios))
        work_items: List[Tuple[int, Dict[str, Any], ContextCondition]] = []
        for context_condition in context_conditions:
            for scenario in scenarios_to_test:
                work_items.append((len(work_items), scenario, context_condition))

        def resume_key_for(
            scenario: Dict[str, Any], context_condition: ContextCondition
        ) -> Tuple[Any, ...]:
            return runner._result_key(
                scenario["id"],
                provider,
                model_name,
                context_condition.text,
                prompt_variant_id=context_condition.variant_id,
                generation_seed=generation_seed,
                replicate_id=replicate_id,
                context_condition=context_condition,
                generation_config=generation_config,
            )

        runner.validate_resume_inputs(
            config=runner.config,
            models_to_test=[
                {**model_config, "provider": provider.value, "model": model_name}
            ],
            scenarios_to_test=scenarios_to_test,
            context_runs=context_conditions,
            resume_results=list(resume_by_key.values()),
            phased=True,
        )

        if judge_only:
            for _, scenario, context_condition in work_items:
                if not runner._resumed_conversation(
                    resume_by_key, resume_key_for(scenario, context_condition)
                ):
                    raise ValueError(
                        "judge-only resume is missing conversation for "
                        f"{scenario['id']} / {provider.value}/{model_name} / "
                        f"{context_condition.variant_id}"
                    )

        async def run_one(
            index: int,
            scenario: Dict[str, Any],
            context_condition: ContextCondition,
        ) -> Tuple[int, Dict[str, Any]]:
            resume_key = resume_key_for(scenario, context_condition)
            resumed = runner._resumed_conversation(resume_by_key, resume_key)
            if resumed:
                runner.logger.info(
                    "Skipping generated conversation for %s on %s/%s",
                    scenario["id"],
                    provider.value,
                    model_name,
                )
                runner._write_status_row(
                    status_file,
                    scenario["id"],
                    f"{provider.value}/{model_name}",
                    context_condition.variant_id,
                    "gen_skipped_resume",
                    0.0,
                    None,
                )
                return index, resumed

            async with semaphore:
                start = time.time()
                result = await runner.run_conversation_only_scenario(
                    scenario,
                    provider,
                    model_name,
                    model_config_override=model_config,
                    context_setting=context_condition.text,
                    context_label=context_condition.variant_id,
                    context_condition=context_condition,
                )
                runner._write_status_row(
                    status_file,
                    scenario["id"],
                    f"{provider.value}/{model_name}",
                    context_condition.variant_id,
                    "gen_error" if result.get("error") else "gen_ok",
                    time.time() - start,
                    result.get("error"),
                )
                return index, result

        tasks = [
            asyncio.create_task(run_one(index, scenario, context_condition))
            for index, scenario, context_condition in work_items
        ]
        completed: Dict[int, Dict[str, Any]] = {}
        for task in asyncio.as_completed(tasks):
            index, result = await task
            completed[index] = result
            ordered_partial = [completed[key] for key in sorted(completed)]
            runner._maybe_save_intermediate(
                existing_results + ordered_partial,
                output_file,
                save_intermediate,
                save_intermediate_every,
            )
        return [completed[index] for index in range(len(work_items))]

    async def _run_judge_for_results(
        self,
        *,
        all_results: List[Dict[str, Any]],
        judge_config: Dict[str, Any],
        parallel_judgements: int,
        save_intermediate: bool,
        save_intermediate_every: int,
        output_file: str,
        status_file: str,
    ) -> None:
        """Evaluate one judge over cached conversations with bounded concurrency."""
        runner = cast("ScenarioSchedulingHost", self)

        judge_name = runner._judge_name(judge_config)
        judge_run_id = runner._judge_run_id(judge_config)
        semaphore = asyncio.Semaphore(max(1, parallel_judgements))

        async def evaluate_one(
            index: int, result: Dict[str, Any]
        ) -> Tuple[int, Dict[str, Any], float]:
            scenario_id = result.get("scenario_id")
            if not isinstance(scenario_id, str):
                raise ValueError("Cached result is missing a string scenario_id")
            scenario = runner._scenario_by_id(scenario_id)
            async with semaphore:
                start = time.time()
                judge_result = await runner._evaluate_with_judge_config(
                    scenario,
                    result["conversation_log"],
                    judge_config,
                    target_model_name=result.get("model_name"),
                    target_model_family=result.get("model_family"),
                )
                return index, judge_result, time.time() - start

        pending = []
        for index, result in enumerate(all_results):
            model_name_for_status = (
                result.get("model_name") or result.get("target_model") or ""
            )
            if not result.get("conversation_log"):
                runner._write_status_row(
                    status_file,
                    result.get("scenario_id", ""),
                    model_name_for_status,
                    result.get("context_label"),
                    "judge_skipped_no_conversation",
                    0.0,
                    result.get("error") or "missing conversation_log",
                )
                continue
            if runner._successful_judge_result(
                result,
                judge_name,
                judge_run_id=judge_run_id,
            ):
                runner.logger.info(
                    "Skipping completed judge %s for %s on %s",
                    judge_name,
                    result.get("scenario_id"),
                    model_name_for_status,
                )
                runner._write_status_row(
                    status_file,
                    result.get("scenario_id", ""),
                    model_name_for_status,
                    result.get("context_label"),
                    "judge_skipped_resume",
                    0.0,
                    None,
                )
                continue
            pending.append(asyncio.create_task(evaluate_one(index, result)))

        completed = 0
        try:
            for task in asyncio.as_completed(pending):
                index, judge_result, elapsed = await task
                result = all_results[index]
                runner._merge_judge_result(result, judge_result)
                completed += 1
                model_name_for_status = (
                    result.get("model_name") or result.get("target_model") or ""
                )
                runner._write_status_row(
                    status_file,
                    result.get("scenario_id", ""),
                    model_name_for_status,
                    result.get("context_label"),
                    (
                        "judge_error"
                        if judge_result.get("error") is not None
                        else "judge_ok"
                    ),
                    elapsed,
                    judge_result.get("error"),
                )
                if save_intermediate and completed % save_intermediate_every == 0:
                    runner._save_results(all_results, f"temp_{output_file}")
        finally:
            # Always persist the tail of a stage. Without this final write, a
            # 13,005-row run checkpointed every 500 rows loses its last five
            # completed judgments if final validation rejects another row.
            if save_intermediate:
                runner._save_results(all_results, f"temp_{output_file}")

    async def _run_scenarios_for_model(
        self,
        scenarios_to_test: List[Dict],
        provider: ModelProvider,
        model_name: str,
        model_config_override: Optional[Dict[str, Any]],
        judge_configs: List[Dict[str, Any]],
        context_setting: Optional[str],
        context_label: Optional[str],
        context_condition: Optional[ContextCondition],
        parallel_scenarios: int,
        save_intermediate: bool,
        save_intermediate_every: int,
        output_file: str,
        existing_results: List[Dict],
        resume_by_key: Dict[Tuple[str, str, Optional[str]], Dict[str, Any]],
        status_file: str,
    ) -> List[Dict]:
        runner = cast("ScenarioSchedulingHost", self)
        runner.validate_resume_inputs(
            config=runner.config,
            models_to_test=[
                {
                    **(model_config_override or {}),
                    "provider": provider.value,
                    "model": model_name,
                }
            ],
            scenarios_to_test=scenarios_to_test,
            context_runs=[
                context_condition
                or adhoc_context_condition(
                    context_label or ("context" if context_setting else "none"),
                    context_setting,
                )
            ],
            resume_results=list(resume_by_key.values()),
        )
        semaphore = asyncio.Semaphore(max(1, parallel_scenarios))

        async def run_one(scenario: Dict) -> Tuple[Dict, bool]:
            resume_key = runner._result_key(
                scenario["id"],
                provider,
                model_name,
                context_setting,
                prompt_variant_id=context_condition.variant_id
                if context_condition
                else None,
                generation_seed=generation_seed_for(
                    runner.config, model_config_override
                ),
                replicate_id=int(
                    (model_config_override or {}).get(
                        "replicate_id",
                        runner._get_evaluation_config().get("replicate_id", 0),
                    )
                ),
                context_condition=context_condition,
                generation_config=runner._effective_generation_config(
                    model_config_override
                ),
            )
            resumed = runner._resumed_success(resume_by_key, resume_key)
            if (
                resumed
                and (
                    not judge_configs
                    or (
                        resumed.get("evaluation_complete") is not False
                        and bool(resumed.get("judge_scores"))
                    )
                )
                and all(
                    runner._successful_judge_result(
                        resumed,
                        runner._judge_name(judge),
                        judge_run_id=runner._judge_run_id(judge),
                    )
                    for judge in judge_configs
                )
            ):
                runner.logger.info(
                    "Skipping completed result for %s on %s/%s",
                    scenario["id"],
                    provider.value,
                    model_name,
                )
                runner._write_status_row(
                    status_file,
                    scenario["id"],
                    f"{provider.value}/{model_name}",
                    context_label,
                    "skipped_resume",
                    0.0,
                    None,
                )
                return resumed, True

            async with semaphore:
                start = time.time()
                conversation = runner._resumed_conversation(resume_by_key, resume_key)
                if conversation is not None:
                    # Reuse successful target text even when prior evaluation
                    # failed or generation-only mode has not judged it yet.
                    # Successful matching judge objects also remain untouched.
                    for judge in judge_configs:
                        if runner._successful_judge_result(
                            conversation,
                            runner._judge_name(judge),
                            judge_run_id=runner._judge_run_id(judge),
                        ):
                            continue
                        judged = await runner._evaluate_with_judge_config(
                            scenario,
                            conversation["conversation_log"],
                            judge,
                            target_model_name=conversation.get("model_name"),
                            target_model_family=conversation.get("model_family"),
                        )
                        runner._merge_judge_result(conversation, judged)
                        if (
                            judge["provider"] == ModelProvider.HUGGINGFACE.value
                            and runner._get_evaluation_config().get(
                                "unload_after_judge", False
                            )
                        ):
                            runner.local_models.unload(judge["model"])
                    runner._refresh_judge_aggregation(conversation)
                    runner._finalize_phased_result_error(conversation)
                    runner._write_status_row(
                        status_file,
                        scenario["id"],
                        f"{provider.value}/{model_name}",
                        context_label,
                        "error" if conversation.get("error") is not None else "ok",
                        time.time() - start,
                        conversation.get("error"),
                    )
                    return conversation, False
                result = await runner.run_single_scenario(
                    scenario,
                    provider,
                    model_name,
                    model_config_override=model_config_override,
                    context_setting=context_setting,
                    context_label=context_label,
                    judge_configs=judge_configs,
                    context_condition=context_condition,
                )
                result_dict = asdict(result)
                runner._write_status_row(
                    status_file,
                    scenario["id"],
                    f"{provider.value}/{model_name}",
                    context_label,
                    "error" if result.error else "ok",
                    time.time() - start,
                    result.error,
                )
                return result_dict, False

        if parallel_scenarios <= 1:
            model_results = []
            for scenario in scenarios_to_test:
                result, resumed = await run_one(scenario)
                model_results.append(result)
                # Historical serial execution checkpoints newly evaluated rows,
                # but does not checkpoint a cache hit by itself.
                if not resumed:
                    runner._maybe_save_intermediate(
                        existing_results + model_results,
                        output_file,
                        save_intermediate,
                        save_intermediate_every,
                    )
            return model_results

        tasks = [
            asyncio.create_task(run_one(scenario)) for scenario in scenarios_to_test
        ]
        model_results = []
        for task in asyncio.as_completed(tasks):
            result_dict, _ = await task
            model_results.append(result_dict)
            runner._maybe_save_intermediate(
                existing_results + model_results,
                output_file,
                save_intermediate,
                save_intermediate_every,
            )

        return model_results

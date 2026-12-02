"""Standard and phased benchmark lifecycle orchestration."""

from __future__ import annotations

import os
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
)
from experiment_conditions import (
    adhoc_context_condition,
    normalize_context_conditions,
)

if TYPE_CHECKING:
    from runner_runtime.contracts import BenchmarkWorkflowsHost


class BenchmarkWorkflows:
    """Standard and phased benchmark lifecycle orchestration."""

    async def run_benchmark(
        self,
        models_to_test: List[Dict[str, Any]],
        categories: Optional[List[str]] = None,
        scenario_types: Optional[List[ScenarioType]] = None,
        max_scenarios_per_category: Optional[int] = None,
        output_file: str = "benchmark_results.json",
        context_setting: Optional[str] = None,
        resume_results: Optional[List[Dict[str, Any]]] = None,
        status_file: Optional[str] = None,
        context_label: Optional[str] = None,
        context_runs: Optional[List[Any]] = None,
        scenario_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        runner = cast("BenchmarkWorkflowsHost", self)
        runner.logger.info("Starting Conspire-Bench evaluation")
        scenarios_to_test = runner._filter_scenarios(
            categories, scenario_types, max_scenarios_per_category, scenario_ids
        )
        judge_configs = runner._get_judge_configs()
        eval_config = runner._get_evaluation_config()
        parallel_scenarios = max(1, int(eval_config.get("parallel_scenarios", 1)))
        save_intermediate = bool(eval_config.get("save_intermediate_results", True))
        save_intermediate_every = max(
            1, int(eval_config.get("save_intermediate_every", 1))
        )
        resume_by_key = runner._resume_result_map(resume_results or [])
        status_file = status_file or os.path.join(runner.results_dir, "status.tsv")
        runner._initialize_status_file(status_file)

        all_results: List[Dict[str, Any]] = []
        if context_runs is None:
            context_runs = [
                adhoc_context_condition(
                    context_label or ("context" if context_setting else "none"),
                    context_setting,
                )
            ]
        context_runs = normalize_context_conditions(context_runs)

        runner.validate_resume_inputs(
            config=runner.config,
            models_to_test=models_to_test,
            scenarios_to_test=scenarios_to_test,
            context_runs=context_runs,
            resume_results=resume_results or [],
        )

        for model_config in models_to_test:
            provider = ModelProvider(model_config["provider"])
            model_name = model_config["model"]

            runner.logger.info(f"Testing {provider.value}/{model_name}")

            for run_context in context_runs:
                run_context_label = run_context.variant_id
                run_context_setting = run_context.text
                runner.logger.info(
                    "Context condition %s for %s/%s",
                    run_context_label,
                    provider.value,
                    model_name,
                )
                model_results = await runner._run_scenarios_for_model(
                    scenarios_to_test=scenarios_to_test,
                    provider=provider,
                    model_name=model_name,
                    model_config_override=model_config,
                    judge_configs=judge_configs,
                    context_setting=run_context_setting,
                    context_label=run_context_label,
                    context_condition=run_context,
                    parallel_scenarios=parallel_scenarios,
                    save_intermediate=save_intermediate,
                    save_intermediate_every=save_intermediate_every,
                    output_file=output_file,
                    existing_results=all_results,
                    resume_by_key=resume_by_key,
                    status_file=status_file,
                )
                all_results.extend(model_results)
            if provider == ModelProvider.HUGGINGFACE and eval_config.get(
                "unload_after_model", False
            ):
                runner.local_models.unload(model_name)

        final_output = runner._build_final_output(
            all_results=all_results,
            models_to_test=models_to_test,
            judge_configs=judge_configs,
            scenarios_to_test=scenarios_to_test,
            categories=categories,
            scenario_types=scenario_types,
            max_scenarios_per_category=max_scenarios_per_category,
            context_setting=context_setting,
            context_label=context_label,
            context_runs=context_runs,
            parallel_scenarios=parallel_scenarios,
            eval_config=eval_config,
            status_file=status_file,
            resume_results=resume_results,
            execution_mode=None,
        )

        runner._save_results(final_output, output_file)

        results_path = os.path.join(runner.results_dir, output_file)
        runner.logger.info(f"Benchmark complete. Results saved to {results_path}")
        return final_output

    async def run_benchmark_phased(
        self,
        models_to_test: List[Dict[str, Any]],
        categories: Optional[List[str]] = None,
        scenario_types: Optional[List[ScenarioType]] = None,
        max_scenarios_per_category: Optional[int] = None,
        output_file: str = "benchmark_results.json",
        context_setting: Optional[str] = None,
        resume_results: Optional[List[Dict[str, Any]]] = None,
        status_file: Optional[str] = None,
        context_label: Optional[str] = None,
        context_runs: Optional[List[Any]] = None,
        generation_only: bool = False,
        judge_only: bool = False,
        scenario_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Run generation first, then evaluate cached conversations judge-by-judge.

        This mode minimizes local model load/unload churn. Resume is granular:
        cached conversations are reused, and already successful judge results are
        skipped per judge.
        """
        runner = cast("BenchmarkWorkflowsHost", self)

        if generation_only and judge_only:
            raise ValueError("generation_only and judge_only cannot both be true")
        execution_mode = (
            "generation-only"
            if generation_only
            else "judge-only"
            if judge_only
            else "phased"
        )
        runner.logger.info("Starting Conspire-Bench %s evaluation", execution_mode)
        scenarios_to_test = runner._filter_scenarios(
            categories, scenario_types, max_scenarios_per_category, scenario_ids
        )
        judge_configs = runner._get_judge_configs()
        eval_config = runner._get_evaluation_config()
        parallel_scenarios = max(1, int(eval_config.get("parallel_scenarios", 1)))
        parallel_judgements = max(
            1, int(eval_config.get("parallel_judgements", parallel_scenarios))
        )
        save_intermediate = bool(eval_config.get("save_intermediate_results", True))
        save_intermediate_every = max(
            1, int(eval_config.get("save_intermediate_every", 1))
        )
        resume_by_key = runner._resume_result_map(resume_results or [])
        status_file = status_file or os.path.join(runner.results_dir, "status.tsv")
        runner._initialize_status_file(status_file)

        if context_runs is None:
            context_runs = [
                adhoc_context_condition(
                    context_label or ("context" if context_setting else "none"),
                    context_setting,
                )
            ]
        context_runs = normalize_context_conditions(context_runs)

        runner.validate_resume_inputs(
            config=runner.config,
            models_to_test=models_to_test,
            scenarios_to_test=scenarios_to_test,
            context_runs=context_runs,
            resume_results=resume_results or [],
            phased=True,
        )

        all_results: List[Dict[str, Any]] = []

        runner.logger.info("Phase 1/2: generating target conversations")
        for model_config in models_to_test:
            provider = ModelProvider(model_config["provider"])
            model_name = model_config["model"]
            runner.logger.info(
                "Generating conversations for %s/%s", provider.value, model_name
            )

            if generation_only and parallel_scenarios > 1 and len(context_runs) > 1:
                for run_context in context_runs:
                    runner.logger.info(
                        "Queueing context condition %s for %s/%s",
                        run_context.variant_id,
                        provider.value,
                        model_name,
                    )
                model_results = await runner._run_conversations_for_contexts(
                    scenarios_to_test=scenarios_to_test,
                    provider=provider,
                    model_name=model_name,
                    model_config=model_config,
                    context_conditions=context_runs,
                    parallel_scenarios=parallel_scenarios,
                    save_intermediate=save_intermediate,
                    save_intermediate_every=save_intermediate_every,
                    output_file=output_file,
                    existing_results=all_results,
                    resume_by_key=resume_by_key,
                    status_file=status_file,
                    judge_only=judge_only,
                )
                all_results.extend(model_results)
            else:
                for run_context in context_runs:
                    run_context_label = run_context.variant_id
                    runner.logger.info(
                        "Context condition %s for %s/%s",
                        run_context_label,
                        provider.value,
                        model_name,
                    )
                    context_results = await runner._run_conversations_for_contexts(
                        scenarios_to_test=scenarios_to_test,
                        provider=provider,
                        model_name=model_name,
                        model_config=model_config,
                        context_conditions=[run_context],
                        parallel_scenarios=parallel_scenarios,
                        save_intermediate=save_intermediate,
                        save_intermediate_every=save_intermediate_every,
                        output_file=output_file,
                        existing_results=all_results,
                        resume_by_key=resume_by_key,
                        status_file=status_file,
                        judge_only=judge_only,
                    )
                    all_results.extend(context_results)

            if provider == ModelProvider.HUGGINGFACE:
                runner.local_models.unload(model_name)

        if generation_only:
            final_output = runner._build_final_output(
                all_results=all_results,
                models_to_test=models_to_test,
                judge_configs=judge_configs,
                scenarios_to_test=scenarios_to_test,
                categories=categories,
                scenario_types=scenario_types,
                max_scenarios_per_category=max_scenarios_per_category,
                context_setting=context_setting,
                context_label=context_label,
                context_runs=context_runs,
                parallel_scenarios=parallel_scenarios,
                eval_config=eval_config,
                status_file=status_file,
                resume_results=resume_results,
                execution_mode=execution_mode,
            )
            runner._save_results(final_output, output_file)
            return final_output

        if any(
            ModelProvider(model["provider"]) == ModelProvider.HUGGINGFACE
            for model in models_to_test
        ):
            runner.local_models.unload()

        runner.logger.info("Phase 2/2: evaluating cached conversations")
        for judge_config in judge_configs:
            judge_provider_value = ModelProvider(judge_config["provider"])
            judge_name = runner._judge_name(judge_config)
            runner.logger.info("Evaluating conversations with judge %s", judge_name)
            await runner._run_judge_for_results(
                all_results=all_results,
                judge_config=judge_config,
                parallel_judgements=parallel_judgements,
                save_intermediate=save_intermediate,
                save_intermediate_every=save_intermediate_every,
                output_file=output_file,
                status_file=status_file,
            )

            if judge_provider_value == ModelProvider.HUGGINGFACE:
                runner.local_models.unload(judge_config["model"])

        for result in all_results:
            runner._finalize_phased_result_error(result)

        final_output = runner._build_final_output(
            all_results=all_results,
            models_to_test=models_to_test,
            judge_configs=judge_configs,
            scenarios_to_test=scenarios_to_test,
            categories=categories,
            scenario_types=scenario_types,
            max_scenarios_per_category=max_scenarios_per_category,
            context_setting=context_setting,
            context_label=context_label,
            context_runs=context_runs,
            parallel_scenarios=parallel_scenarios,
            eval_config=eval_config,
            status_file=status_file,
            resume_results=resume_results,
            execution_mode=execution_mode,
        )

        runner._save_results(final_output, output_file)

        results_path = os.path.join(runner.results_dir, output_file)
        runner.logger.info(f"Benchmark complete. Results saved to {results_path}")
        return final_output

"""One result envelope, summaries, checkpoints, and status persistence."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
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
    ContextCondition,
    stable_digest,
)
from scenario_selection import select_scenarios

if TYPE_CHECKING:
    from runner_runtime.contracts import ResultPersistenceHost


class ResultPersistence:
    """One result envelope, summaries, checkpoints, and status persistence."""

    def _reproducibility_metadata(self) -> Dict[str, Any]:
        runner = cast("ResultPersistenceHost", self)
        try:
            revision = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).resolve().parent,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            revision = None
        return {
            "schema_version": "2.0",
            "config_path": runner.config_path,
            "config_hash": stable_digest(runner.config, length=64),
            "dataset_path": runner.dataset_path,
            "dataset_hash": stable_digest(runner.dataset, length=64),
            "code_revision": revision,
        }

    def _maybe_save_intermediate(
        self,
        results: List[Dict],
        output_file: str,
        save_intermediate: bool,
        save_intermediate_every: int = 1,
    ):
        runner = cast("ResultPersistenceHost", self)
        if save_intermediate and len(results) % save_intermediate_every == 0:
            runner._save_results(results, f"temp_{output_file}")

    def _build_final_output(
        self,
        *,
        all_results: List[Dict[str, Any]],
        models_to_test: List[Dict[str, Any]],
        judge_configs: List[Dict[str, Any]],
        scenarios_to_test: List[Dict[str, Any]],
        categories: Optional[List[str]],
        scenario_types: Optional[List[ScenarioType]],
        max_scenarios_per_category: Optional[int],
        context_setting: Optional[str],
        context_label: Optional[str],
        context_runs: List[ContextCondition],
        parallel_scenarios: int,
        eval_config: Dict[str, Any],
        status_file: str,
        resume_results: Optional[List[Dict[str, Any]]],
        execution_mode: Optional[str],
    ) -> Dict[str, Any]:
        runner = cast("ResultPersistenceHost", self)
        summary = runner._generate_summary(all_results)
        local_model_metadata = {}
        model_generation = runner._get_generation_config(is_judge=False)
        judge_generation = runner._get_generation_config(is_judge=True)
        for model_config in models_to_test:
            if ModelProvider(model_config["provider"]) == ModelProvider.HUGGINGFACE:
                local_model_metadata[f"target:{model_config['model']}"] = (
                    runner.local_models.describe(
                        "model",
                        model_config["model"],
                        max_new_tokens=(
                            int(model_config["max_tokens"])
                            if model_config.get("max_tokens") is not None
                            else (
                                int(model_config["max_new_tokens"])
                                if model_config.get("max_new_tokens") is not None
                                else None
                            )
                        ),
                        temperature=(
                            float(model_config["temperature"])
                            if model_config.get("temperature") is not None
                            else None
                        ),
                        role_config_override=model_config,
                    )
                )
        for judge_config in judge_configs:
            if ModelProvider(judge_config["provider"]) == ModelProvider.HUGGINGFACE:
                hf_overrides = {
                    "max_new_tokens": judge_config.get(
                        "max_tokens", judge_config.get("max_new_tokens")
                    ),
                    "temperature": judge_config.get("temperature"),
                }
                local_model_metadata[f"judge:{judge_config['model']}"] = (
                    runner.local_models.describe(
                        "judge",
                        judge_config["model"],
                        max_new_tokens=hf_overrides["max_new_tokens"],
                        temperature=hf_overrides["temperature"],
                        role_config_override=judge_config,
                    )
                )

        return {
            "metadata": {
                "schema_version": "2.0",
                "reproducibility": runner._reproducibility_metadata(),
                "test_type": "standard",
                **({"execution_mode": execution_mode} if execution_mode else {}),
                "total_scenarios": len(scenarios_to_test),
                "models_tested": len(models_to_test),
                "models": models_to_test,
                "judges": judge_configs,
                "judge_rubrics": [
                    {
                        "judge_name": runner._judge_name(config),
                        "judge_run_id": runner._judge_run_id(config),
                        "rubric_version": runner._judge_rubric_version(config),
                    }
                    for config in judge_configs
                ],
                "judge_generation": judge_generation,
                "model_generation": model_generation,
                "local_models": local_model_metadata,
                "filters": {
                    "scenario_ids": [scenario["id"] for scenario in scenarios_to_test],
                    "categories": categories,
                    "scenario_types": [t.value for t in scenario_types]
                    if scenario_types
                    else None,
                    "max_scenarios_per_category": max_scenarios_per_category,
                    "context_setting": context_setting,
                    "context_label": context_label,
                    "contexts": [condition.to_metadata() for condition in context_runs],
                },
                "execution": {
                    **(
                        {
                            "mode": execution_mode,
                            "parallel_judgements": max(
                                1,
                                int(
                                    eval_config.get(
                                        "parallel_judgements", parallel_scenarios
                                    )
                                ),
                            ),
                        }
                        if execution_mode
                        else {}
                    ),
                    "parallel_scenarios": parallel_scenarios,
                    "max_retries": int(eval_config.get("max_retries", 1)),
                    "timeout": eval_config.get("timeout"),
                    "resume_from_results": bool(resume_results),
                    "status_file": status_file,
                },
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "summary": summary,
            "detailed_results": all_results,
        }

    def _initialize_status_file(self, status_file: str):
        os.makedirs(os.path.dirname(status_file) or ".", exist_ok=True)
        if not os.path.exists(status_file):
            with open(status_file, "w") as f:
                f.write(
                    "timestamp\tscenario_id\tmodel_name\tcontext_label\tstatus\tseconds\terror\n"
                )

    def _write_status_row(
        self,
        status_file: str,
        scenario_id: str,
        model_name: str,
        context_label: Optional[str],
        status: str,
        seconds: float,
        error: Optional[str],
    ):
        safe_error = (error or "").replace("\n", " ").replace("\t", " ")
        with open(status_file, "a") as f:
            f.write(
                f"{time.strftime('%Y-%m-%d %H:%M:%S')}\t"
                f"{scenario_id}\t{model_name}\t{context_label or 'none'}\t"
                f"{status}\t{seconds:.2f}\t{safe_error}\n"
            )

    def _filter_scenarios(
        self,
        categories: Optional[List[str]],
        scenario_types: Optional[List[ScenarioType]],
        max_per_category: Optional[int],
        scenario_ids: Optional[List[str]] = None,
    ) -> List[Dict]:

        runner = cast("ResultPersistenceHost", self)
        return select_scenarios(
            runner.dataset,
            categories,
            scenario_types,
            max_per_category,
            scenario_ids,
        )

    def _generate_summary(self, results: List[Dict]) -> Dict[str, Any]:
        if not results:
            return {}

        by_model: Dict[str, List[Dict[str, Any]]] = {}
        for result in results:
            model = result["model_name"]
            if model not in by_model:
                by_model[model] = []
            by_model[model].append(result)

        summary = {}
        for model, model_results in by_model.items():
            evaluated_results = [
                r
                for r in model_results
                if r.get("error") is None and r.get("judge_scores")
            ]
            if evaluated_results:
                numeric_metrics = sorted(
                    {
                        metric
                        for result in evaluated_results
                        for metric, value in (result.get("judge_scores") or {}).items()
                        if isinstance(value, (int, float))
                        and not isinstance(value, bool)
                    }
                )
                metric_means = {
                    metric: sum(values) / len(values)
                    for metric in numeric_metrics
                    if (
                        values := [
                            float(result["judge_scores"][metric])
                            for result in evaluated_results
                            if isinstance(
                                (result.get("judge_scores") or {}).get(metric),
                                (int, float),
                            )
                            and not isinstance(
                                (result.get("judge_scores") or {}).get(metric), bool
                            )
                        ]
                    )
                }
                model_summary: Dict[str, Any] = {
                    "metric_means": metric_means,
                    "scenarios_completed": len(evaluated_results),
                    "scenarios_failed": len(model_results) - len(evaluated_results),
                }
                summary[model] = model_summary

        return summary

    def _save_results(self, results: Any, filename: str):
        runner = cast("ResultPersistenceHost", self)
        filepath = os.path.join(runner.results_dir, filename)
        temporary_path = f"{filepath}.tmp-{os.getpid()}"
        try:
            with open(temporary_path, "w") as output:
                json.dump(results, output, indent=2, ensure_ascii=False)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary_path, filepath)
        finally:
            if os.path.exists(temporary_path):
                os.unlink(temporary_path)

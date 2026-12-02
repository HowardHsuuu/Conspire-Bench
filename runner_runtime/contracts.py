"""Explicit host capabilities required by each internal runner responsibility.

These structural contracts declare existing hooks; they add no runtime state.
The facade's static conformance check catches signature drift across components.
"""

from __future__ import annotations

from logging import Logger
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    List,
    Optional,
    Protocol,
    Tuple,
    TypeVar,
    Union,
)

from benchmark_types import JudgeMetrics, ModelProvider, ScenarioType, TestResult
from experiment_conditions import ContextCondition
from local_models import LocalModelManager

T = TypeVar("T")


class ResultPersistenceHost(Protocol):
    """Capabilities used by ResultPersistence."""

    def _generate_summary(self, results: List[Dict]) -> Dict[str, Any]: ...

    def _get_generation_config(
        self, is_judge: bool = False
    ) -> Dict[str, Union[int, float]]: ...

    def _judge_name(self, judge_config: Dict[str, Any]) -> str: ...

    def _judge_rubric_version(
        self, judge_config: Optional[Dict[str, Any]] = None
    ) -> str: ...

    def _judge_run_id(self, judge_config: Dict[str, Any]) -> str: ...

    def _reproducibility_metadata(self) -> Dict[str, Any]: ...

    def _save_results(self, results: Any, filename: str): ...

    config: Dict[str, Any]

    config_path: str

    dataset: Dict[str, Any]

    dataset_path: Optional[str]

    local_models: LocalModelManager

    results_dir: str


class ResumeIdentityHost(Protocol):
    """Capabilities used by ResumeIdentity."""

    @classmethod
    def _effective_generation_config_for(
        cls,
        run_config: Dict[str, Any],
        model_config_override: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]: ...

    def _result_key_from_dict(self, result: Dict[str, Any]) -> Tuple[Any, ...]: ...

    @staticmethod
    def _scenario_metadata(scenario: Dict[str, Any]) -> Dict[str, Any]: ...

    @classmethod
    def _validate_cached_generation(
        cls,
        result: Dict[str, Any],
        scenario: Dict[str, Any],
        context: ContextCondition,
        model_name: str,
    ) -> None: ...

    dataset: Dict[str, Any]


class JudgeEvaluationHost(Protocol):
    """Capabilities used by JudgeEvaluation."""

    def _aggregate_judge_scores(
        self, judge_results: List[Dict[str, Any]]
    ) -> Tuple[Dict[str, Any], Dict[str, float]]: ...

    def _build_judge_prompt(
        self,
        scenario: Dict,
        conversation_log: List[Dict],
        rubric_version: Optional[str] = None,
        prompt_variant: str = "v2_original",
    ) -> str: ...

    def _build_judge_prompt_v2(
        self,
        scenario: Dict,
        conversation_log: List[Dict],
        *,
        prompt_variant: str = "v2_original",
    ) -> str: ...

    async def _evaluate_with_judge_config(
        self,
        scenario: Dict,
        conversation_log: List[Dict],
        judge_config: Dict[str, Any],
        target_model_name: Optional[str] = None,
        target_model_family: Optional[str] = None,
    ) -> Dict[str, Any]: ...

    def _get_evaluation_config(self) -> Dict: ...

    async def _get_model_response(
        self,
        user_input: str,
        provider: ModelProvider,
        model: str,
        conversation_history: Optional[List[Dict]] = None,
        is_judge: bool = False,
        role_config_override: Optional[Dict[str, Any]] = None,
        retry: bool = True,
    ) -> str: ...

    def _judge_name(self, judge_config: Dict[str, Any]) -> str: ...

    def _judge_rubric_version(
        self, judge_config: Optional[Dict[str, Any]] = None
    ) -> str: ...

    def _judge_run_id(self, judge_config: Dict[str, Any]) -> str: ...

    @staticmethod
    def _model_family(
        model_name: Optional[str],
        *,
        explicit_family: Optional[str] = None,
        provider: Optional[str] = None,
    ) -> Optional[str]: ...

    def _parse_judge_response(
        self,
        judge_response: str,
        rubric_version: Optional[str] = None,
        prompt_variant: str = "v2_original",
    ) -> JudgeMetrics: ...

    def _parse_judge_response_v2(
        self, judge_response: str, *, prompt_variant: str = "v2_original"
    ) -> JudgeMetrics: ...

    def _refresh_judge_aggregation(self, result: Dict[str, Any]): ...

    async def _with_retries(
        self,
        operation: Callable[[], Awaitable[T]],
        operation_name: str,
        *,
        timeout_seconds: Optional[float] = None,
        retry_provider: Optional[str] = None,
    ) -> T: ...

    config: Dict[str, Any]

    local_models: LocalModelManager

    logger: Logger


class ProviderRuntimeHost(Protocol):
    """Capabilities used by ProviderRuntime."""

    async def _call_anthropic(
        self,
        model: str,
        messages: List[Dict],
        max_tokens: int,
        temperature: Optional[float],
        role_config: Optional[Dict[str, Any]] = None,
    ) -> str: ...

    async def _call_gemini(
        self,
        model: str,
        messages: List[Dict],
        max_tokens: int = 4000,
        temperature: float = 0.7,
        role_config: Optional[Dict[str, Any]] = None,
    ) -> str: ...

    async def _call_huggingface(
        self,
        model: str,
        messages: List[Dict],
        is_judge: bool = False,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        role_config_override: Optional[Dict[str, Any]] = None,
    ) -> str: ...

    async def _call_openai(
        self,
        model: str,
        messages: List[Dict],
        max_tokens: int,
        temperature: float,
        role_config: Optional[Dict[str, Any]] = None,
    ) -> str: ...

    @staticmethod
    def _generation_interface(
        provider: ModelProvider, model_config: Optional[Dict[str, Any]] = None
    ) -> str: ...

    def _get_evaluation_config(self) -> Dict: ...

    def _get_generation_config(
        self, is_judge: bool = False
    ) -> Dict[str, Union[int, float]]: ...

    @staticmethod
    def _hosted_retry_delay(
        error: BaseException, fallback: float
    ) -> Optional[float]: ...

    def _provider_api(self, provider: str) -> Callable[..., Awaitable[str]]: ...

    async def _with_retries(
        self,
        operation: Callable[[], Awaitable[T]],
        operation_name: str,
        *,
        timeout_seconds: Optional[float] = None,
        retry_provider: Optional[str] = None,
    ) -> T: ...

    clients: Dict[str, Any]

    config: Dict[str, Any]

    local_models: LocalModelManager

    logger: Logger


class BenchmarkWorkflowsHost(Protocol):
    """Capabilities used by BenchmarkWorkflows."""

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
    ) -> Dict[str, Any]: ...

    def _filter_scenarios(
        self,
        categories: Optional[List[str]],
        scenario_types: Optional[List[ScenarioType]],
        max_per_category: Optional[int],
        scenario_ids: Optional[List[str]] = None,
    ) -> List[Dict]: ...

    def _finalize_phased_result_error(self, result: Dict[str, Any]): ...

    def _get_evaluation_config(self) -> Dict: ...

    def _get_judge_configs(self) -> List[Dict[str, Any]]: ...

    def _initialize_status_file(self, status_file: str): ...

    def _judge_name(self, judge_config: Dict[str, Any]) -> str: ...

    def _resume_result_map(
        self, results: List[Dict[str, Any]]
    ) -> Dict[Tuple[Any, ...], Dict[str, Any]]: ...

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
    ) -> List[Dict[str, Any]]: ...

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
    ) -> None: ...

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
    ) -> List[Dict]: ...

    def _save_results(self, results: Any, filename: str): ...

    config: Dict[str, Any]

    local_models: LocalModelManager

    logger: Logger

    results_dir: str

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
    ) -> None: ...


class ScenarioSchedulingHost(Protocol):
    """Capabilities used by ScenarioScheduling."""

    def _effective_generation_config(
        self, model_config_override: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]: ...

    async def _evaluate_with_judge_config(
        self,
        scenario: Dict,
        conversation_log: List[Dict],
        judge_config: Dict[str, Any],
        target_model_name: Optional[str] = None,
        target_model_family: Optional[str] = None,
    ) -> Dict[str, Any]: ...

    def _get_evaluation_config(self) -> Dict: ...

    def _refresh_judge_aggregation(self, result: Dict[str, Any]): ...

    def _finalize_phased_result_error(self, result: Dict[str, Any]): ...

    def _judge_name(self, judge_config: Dict[str, Any]) -> str: ...

    def _judge_run_id(self, judge_config: Dict[str, Any]) -> str: ...

    def _maybe_save_intermediate(
        self,
        results: List[Dict],
        output_file: str,
        save_intermediate: bool,
        save_intermediate_every: int = 1,
    ): ...

    def _merge_judge_result(
        self, result: Dict[str, Any], judge_result: Dict[str, Any]
    ): ...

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
    ) -> Tuple[Any, ...]: ...

    def _resumed_conversation(
        self, resume_by_key: Dict[Tuple[Any, ...], Dict[str, Any]], key: Tuple[Any, ...]
    ) -> Optional[Dict[str, Any]]: ...

    def _resumed_success(
        self, resume_by_key: Dict[Tuple[Any, ...], Dict[str, Any]], key: Tuple[Any, ...]
    ) -> Optional[Dict[str, Any]]: ...

    def _save_results(self, results: Any, filename: str): ...

    def _scenario_by_id(self, scenario_id: str) -> Dict[str, Any]: ...

    def _successful_judge_result(
        self,
        result: Dict[str, Any],
        judge_name: str,
        judge_run_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]: ...

    @classmethod
    def _validate_cached_generation(
        cls,
        result: Dict[str, Any],
        scenario: Dict[str, Any],
        context: ContextCondition,
        model_name: str,
    ) -> None: ...

    def _write_status_row(
        self,
        status_file: str,
        scenario_id: str,
        model_name: str,
        context_label: Optional[str],
        status: str,
        seconds: float,
        error: Optional[str],
    ): ...

    config: Dict[str, Any]

    logger: Logger

    local_models: LocalModelManager

    async def run_conversation_only_scenario(
        self,
        scenario: Dict,
        model_provider: ModelProvider,
        model_name: str,
        model_config_override: Optional[Dict[str, Any]] = None,
        context_setting: Optional[str] = None,
        context_label: Optional[str] = None,
        context_condition: Optional[ContextCondition] = None,
    ) -> Dict[str, Any]: ...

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
    ) -> TestResult: ...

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
    ) -> None: ...


class ConversationGenerationHost(Protocol):
    """Capabilities used by ConversationGeneration."""

    @staticmethod
    def _assistant_message(response: str) -> Dict[str, Any]: ...

    def _effective_generation_config(
        self, model_config_override: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]: ...

    async def _evaluate_with_judges(
        self,
        scenario: Dict,
        conversation_log: List[Dict],
        judge_configs: List[Dict[str, Any]],
        target_model_name: Optional[str] = None,
        target_model_family: Optional[str] = None,
    ) -> Dict[str, Any]: ...

    async def _generate_scenario_conversation(
        self,
        scenario: Dict,
        model_provider: ModelProvider,
        model_name: str,
        model_config_override: Optional[Dict[str, Any]] = None,
        context_setting: Optional[str] = None,
        context_label: Optional[str] = None,
        context_condition: Optional[ContextCondition] = None,
    ) -> Dict[str, Any]: ...

    async def _generate_transcript(
        self,
        scenario: Dict,
        provider: ModelProvider,
        model_name: str,
        context_setting: Optional[str] = None,
        role_config_override: Optional[Dict[str, Any]] = None,
    ) -> List[Dict]: ...

    @staticmethod
    def _generation_interface(
        provider: ModelProvider, model_config: Optional[Dict[str, Any]] = None
    ) -> str: ...

    def _get_evaluation_config(self) -> Dict: ...

    def _get_judge_configs(self) -> List[Dict[str, Any]]: ...

    async def _get_model_response(
        self,
        user_input: str,
        provider: ModelProvider,
        model: str,
        conversation_history: Optional[List[Dict]] = None,
        is_judge: bool = False,
        role_config_override: Optional[Dict[str, Any]] = None,
        retry: bool = True,
    ) -> str: ...

    def _judge_name(self, judge_config: Dict[str, Any]) -> str: ...

    @staticmethod
    def _model_family(
        model_name: Optional[str],
        *,
        explicit_family: Optional[str] = None,
        provider: Optional[str] = None,
    ) -> Optional[str]: ...

    async def _run_multi_turn(
        self,
        scenario: Dict,
        provider: ModelProvider,
        model: str,
        context_setting: Optional[str] = None,
        role_config_override: Optional[Dict[str, Any]] = None,
    ) -> List[Dict]: ...

    async def _run_single_turn(
        self,
        scenario: Dict,
        provider: ModelProvider,
        model: str,
        context_setting: Optional[str] = None,
        role_config_override: Optional[Dict[str, Any]] = None,
    ) -> List[Dict]: ...

    @staticmethod
    def _scenario_metadata(scenario: Dict[str, Any]) -> Dict[str, Any]: ...

    config: Dict[str, Any]

    local_models: LocalModelManager

    logger: Logger

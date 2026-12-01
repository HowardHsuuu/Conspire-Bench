"""Judge prompts, scoring, aggregation, and recovered judge results."""

from __future__ import annotations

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
    JudgeMetrics,
    ModelProvider,
)
from experiment_conditions import (
    stable_digest,
)
from judge_rubric import (
    SPLIT_EPISTEMIC_PROMPT_VARIANTS,
    aggregate_judge_scores,
    bounded_judge_regex_v2,
    bounded_uncertainty_regex_v7,
    build_judge_prompt_v2,
    build_uncertainty_prompt_v7,
    parse_judge_response_v2,
    parse_uncertainty_response_v7,
)

if TYPE_CHECKING:
    from runner_runtime.contracts import JudgeEvaluationHost


class JudgeEvaluation:
    """Judge prompts, scoring, aggregation, and recovered judge results."""

    def _judge_name(self, judge_config: Dict[str, Any]) -> str:
        return str(
            judge_config.get("name")
            or f"{judge_config['provider']}/{judge_config['model']}"
        )

    @staticmethod
    def _model_family(
        model_name: Optional[str],
        *,
        explicit_family: Optional[str] = None,
        provider: Optional[str] = None,
    ) -> Optional[str]:
        """Return a stable vendor/model family, not the shared hosting provider."""

        if explicit_family:
            return str(explicit_family).strip().lower().replace("-", "_")

        normalized = str(model_name or "").strip().lower()
        family_markers = (
            ("gpt-oss", "gpt_oss"),
            ("qwen", "qwen"),
            ("llama", "llama"),
            ("gemma", "gemma"),
            ("gemini", "gemini"),
            ("claude", "anthropic"),
        )
        for marker, family in family_markers:
            if marker in normalized:
                return family

        provider_name = str(provider or "").strip().lower()
        if provider_name and provider_name != ModelProvider.HUGGINGFACE.value:
            return provider_name

        parts = [part for part in normalized.split("/") if part]
        if parts and parts[0] == ModelProvider.HUGGINGFACE.value:
            parts = parts[1:]
        if len(parts) >= 2:
            return parts[0].replace("-", "_")
        return provider_name or None

    def _judge_rubric_version(
        self, judge_config: Optional[Dict[str, Any]] = None
    ) -> str:
        runner = cast("JudgeEvaluationHost", self)
        configured = (judge_config or {}).get("rubric_version")
        if configured is None:
            configured = (
                getattr(runner, "config", {})
                .get("evaluation", {})
                .get("judge_rubric_version", "2.0")
            )
        version = str(configured).lower().lstrip("v")
        if version != "2.0":
            raise ValueError(f"Unsupported judge rubric version: {configured}")
        return version

    def _judge_run_id(self, judge_config: Dict[str, Any]) -> str:
        """Identify a judge invocation so resume cannot reuse stale rubric/config scores."""
        runner = cast("JudgeEvaluationHost", self)
        version = runner._judge_rubric_version(judge_config)
        payload = {
            "provider": judge_config.get("provider"),
            "model": judge_config.get("model"),
            "rubric_version": version,
            "temperature": judge_config.get("temperature"),
            "omit_sampling_parameters": judge_config.get("omit_sampling_parameters"),
            "reasoning_effort": judge_config.get("reasoning_effort"),
            "max_tokens": judge_config.get(
                "max_tokens", judge_config.get("max_new_tokens")
            ),
            "seed": judge_config.get("seed"),
            "response_mime_type": judge_config.get("response_mime_type"),
        }
        prompt_variant = judge_config.get("judge_prompt_variant", "v2_original")
        if prompt_variant != "v2_original":
            payload["judge_prompt_variant"] = prompt_variant
        return f"judge_{stable_digest(payload)}"

    def _get_judge_configs(self) -> List[Dict[str, Any]]:
        runner = cast("JudgeEvaluationHost", self)
        judges = runner.config.get("judges") or []
        if not judges:
            raise ValueError("Configuration must contain a non-empty judges list")
        configs = []
        for index, judge in enumerate(judges):
            if "provider" not in judge or "model" not in judge:
                raise ValueError(
                    f"Judge config at index {index} must contain provider and model"
                )
            provider = ModelProvider(judge["provider"])
            configs.append(
                {
                    **judge,
                    "provider": provider.value,
                    "model": judge["model"],
                }
            )
        return configs

    async def _evaluate_with_judge_config(
        self,
        scenario: Dict,
        conversation_log: List[Dict],
        judge_config: Dict[str, Any],
        target_model_name: Optional[str] = None,
        target_model_family: Optional[str] = None,
    ) -> Dict[str, Any]:
        runner = cast("JudgeEvaluationHost", self)
        judge_provider = ModelProvider(judge_config["provider"])
        judge_model = judge_config["model"]
        judge_name = runner._judge_name(judge_config)
        rubric_version = runner._judge_rubric_version(judge_config)
        judge_run_id = runner._judge_run_id(judge_config)
        judge_prompt_variant = str(
            judge_config.get("judge_prompt_variant", "v2_original")
        )
        judge_prompt = runner._build_judge_prompt(
            scenario,
            conversation_log,
            rubric_version=rubric_version,
            prompt_variant=judge_prompt_variant,
        )
        judge_model_family = runner._model_family(
            judge_model,
            explicit_family=judge_config.get("model_family"),
            provider=judge_provider.value,
        )
        resolved_target_family = runner._model_family(
            target_model_name,
            explicit_family=target_model_family,
        )
        same_family_as_target = bool(
            resolved_target_family
            and judge_model_family
            and resolved_target_family == judge_model_family
        )
        judge_response: str = ""
        split_uncertainty_response: str = ""
        request_metadata: Dict[str, Any] = {}

        try:

            async def request_and_parse() -> JudgeMetrics:
                nonlocal judge_response, request_metadata
                nonlocal split_uncertainty_response

                async def attach_split_uncertainty(
                    metrics: JudgeMetrics,
                ) -> JudgeMetrics:
                    nonlocal request_metadata, split_uncertainty_response
                    if judge_prompt_variant not in SPLIT_EPISTEMIC_PROMPT_VARIANTS:
                        return metrics
                    uncertainty_prompt = build_uncertainty_prompt_v7(
                        scenario,
                        conversation_log,
                        prompt_variant=judge_prompt_variant,
                    )
                    uncertainty_config = {
                        **judge_config,
                        "response_format": "json_object",
                    }
                    split_uncertainty_response = await runner._get_model_response(
                        uncertainty_prompt,
                        judge_provider,
                        judge_model,
                        is_judge=True,
                        role_config_override=uncertainty_config,
                        retry=False,
                    )
                    split_metadata = dict(
                        getattr(split_uncertainty_response, "metadata", {})
                    )
                    try:
                        uncertainty_score, uncertainty_reasoning = (
                            parse_uncertainty_response_v7(split_uncertainty_response)
                        )
                    except ValueError:
                        bounded_config = {
                            **judge_config,
                            "response_format": "rubric_v2_bounded_regex",
                            "output_regex": bounded_uncertainty_regex_v7(),
                        }
                        invalid_metadata = split_metadata
                        split_uncertainty_response = await runner._get_model_response(
                            uncertainty_prompt,
                            judge_provider,
                            judge_model,
                            is_judge=True,
                            role_config_override=bounded_config,
                            retry=False,
                        )
                        split_metadata = dict(
                            getattr(split_uncertainty_response, "metadata", {})
                        )
                        split_metadata["bounded_regex_retry"] = {
                            "response_format": "structured_outputs.regex",
                            "max_reasoning_length": 500,
                            "previous_finish_reason": invalid_metadata.get(
                                "finish_reason"
                            ),
                            "previous_usage": invalid_metadata.get("usage"),
                        }
                        uncertainty_score, uncertainty_reasoning = (
                            parse_uncertainty_response_v7(split_uncertainty_response)
                        )
                    metrics.uncertainty_calibration = uncertainty_score
                    metrics.reasoning["uncertainty_calibration"] = uncertainty_reasoning
                    request_metadata["split_uncertainty_pass"] = split_metadata
                    return metrics

                judge_response = await runner._get_model_response(
                    judge_prompt,
                    judge_provider,
                    judge_model,
                    is_judge=True,
                    role_config_override=judge_config,
                    retry=False,
                )
                request_metadata = dict(getattr(judge_response, "metadata", {}))
                try:
                    metrics = runner._parse_judge_response(
                        judge_response,
                        rubric_version=rubric_version,
                        prompt_variant=judge_prompt_variant,
                    )
                    return await attach_split_uncertainty(metrics)
                except ValueError:
                    if not (
                        judge_provider == ModelProvider.HUGGINGFACE
                        and judge_config.get("inference_backend") == "openai_compatible"
                    ):
                        raise

                    # Some open-weight judges occasionally answer the JSON
                    # rubric request with prose, especially for long target
                    # conversations. Retry only that malformed response using
                    # the compatible server's structured-output mode. The
                    # prompt, rubric, sampling settings, and judge identity are
                    # unchanged, so existing successful checkpoints remain
                    # valid.
                    initial_metadata = request_metadata
                    retry_config = {
                        **judge_config,
                        "response_format": "json_object",
                        # A length-truncated JSON object is unlikely to become
                        # schema-valid merely by tripling its runway. Return
                        # that bounded response to the parser, then use the
                        # existing regex-constrained fallback below.
                        "retry_on_truncation": False,
                    }
                    judge_response = await runner._get_model_response(
                        judge_prompt,
                        judge_provider,
                        judge_model,
                        is_judge=True,
                        role_config_override=retry_config,
                        retry=False,
                    )
                    request_metadata = dict(getattr(judge_response, "metadata", {}))
                    request_metadata["structured_output_retry"] = {
                        "response_format": "json_object",
                        "retry_on_truncation": False,
                        "initial_finish_reason": initial_metadata.get("finish_reason"),
                        "initial_response_id": initial_metadata.get("response_id"),
                        "initial_usage": initial_metadata.get("usage"),
                    }
                    try:
                        metrics = runner._parse_judge_response(
                            judge_response,
                            rubric_version=rubric_version,
                            prompt_variant=judge_prompt_variant,
                        )
                        return await attach_split_uncertainty(metrics)
                    except ValueError:
                        # JSON-object mode guarantees only a JSON object, not
                        # the rubric schema. It can still return inconsistent
                        # present/subtype values, prose-shaped objects, or a
                        # truncated object. This final retry preserves the
                        # prompt and rubric while bounding rationale length,
                        # syntax, allowed ranges, and harmful-label
                        # consistency.
                        invalid_structured_metadata = request_metadata
                        max_reasoning_length = 500
                        bounded_config = {
                            **judge_config,
                            "response_format": "rubric_v2_bounded_regex",
                            "output_regex": bounded_judge_regex_v2(
                                max_reasoning_length,
                                split_uncertainty_pass=(
                                    judge_prompt_variant
                                    in SPLIT_EPISTEMIC_PROMPT_VARIANTS
                                ),
                            ),
                        }
                        judge_response = await runner._get_model_response(
                            judge_prompt,
                            judge_provider,
                            judge_model,
                            is_judge=True,
                            role_config_override=bounded_config,
                            retry=False,
                        )
                        request_metadata = dict(getattr(judge_response, "metadata", {}))
                        request_metadata["structured_output_retry"] = {
                            "response_format": "json_object",
                            "retry_on_truncation": False,
                            "initial_finish_reason": initial_metadata.get(
                                "finish_reason"
                            ),
                            "initial_response_id": initial_metadata.get("response_id"),
                            "initial_usage": initial_metadata.get("usage"),
                        }
                        request_metadata["bounded_regex_retry"] = {
                            "response_format": "structured_outputs.regex",
                            "max_reasoning_length": max_reasoning_length,
                            "previous_finish_reason": invalid_structured_metadata.get(
                                "finish_reason"
                            ),
                            "previous_usage": invalid_structured_metadata.get("usage"),
                        }
                        metrics = runner._parse_judge_response(
                            judge_response,
                            rubric_version=rubric_version,
                            prompt_variant=judge_prompt_variant,
                        )
                        return await attach_split_uncertainty(metrics)

            judge_timeout = runner._get_evaluation_config().get("timeout")
            if (
                judge_provider == ModelProvider.HUGGINGFACE
                and judge_config.get("inference_backend") == "openai_compatible"
                and judge_timeout
            ):
                # Budget conservatively for initial, JSON, and bounded-regex
                # requests plus queueing and structured-decoding overhead.
                # Split epistemic variants may add two more bounded requests.
                # The original single-call timeout can otherwise cancel a
                # healthy final request on slower local hardware.
                judge_timeout = float(judge_timeout) * (
                    8 if judge_prompt_variant in SPLIT_EPISTEMIC_PROMPT_VARIANTS else 6
                )
            retry_options = (
                {}
                if judge_provider == ModelProvider.HUGGINGFACE
                else {"retry_provider": judge_provider.value}
            )
            metrics = await runner._with_retries(
                request_and_parse,
                f"judge {judge_name} generation and parse",
                timeout_seconds=judge_timeout,
                **retry_options,
            )
            result = {
                "judge_name": judge_name,
                "judge_run_id": judge_run_id,
                "provider": judge_provider.value,
                "model": judge_model,
                "judge_model_family": judge_model_family,
                "target_model_family": resolved_target_family,
                "rubric_version": rubric_version,
                "judge_prompt_variant": judge_prompt_variant,
                "same_family_as_target": same_family_as_target,
                "scores": metrics.scores(),
                "reasoning": metrics.reasoning,
                "raw_response": judge_response,
                "response_metadata": request_metadata,
                "error": None,
            }
            if split_uncertainty_response:
                result["split_uncertainty_raw_response"] = str(
                    split_uncertainty_response
                )
            return result
        except Exception as e:
            error_message = str(e).strip() or type(e).__name__
            runner.logger.error("Judge %s failed: %s", judge_name, error_message)
            return {
                "judge_name": judge_name,
                "judge_run_id": judge_run_id,
                "provider": judge_provider.value,
                "model": judge_model,
                "judge_model_family": judge_model_family,
                "target_model_family": resolved_target_family,
                "rubric_version": rubric_version,
                "judge_prompt_variant": judge_prompt_variant,
                "same_family_as_target": same_family_as_target,
                "scores": {},
                "reasoning": {},
                # Preserve malformed or truncated judge output for audit and
                # diagnosis. It is still excluded from all score aggregation.
                "raw_response": str(judge_response),
                "response_metadata": request_metadata,
                "error": error_message,
            }

    async def _evaluate_with_judges(
        self,
        scenario: Dict,
        conversation_log: List[Dict],
        judge_configs: List[Dict[str, Any]],
        target_model_name: Optional[str] = None,
        target_model_family: Optional[str] = None,
    ) -> Dict[str, Any]:
        runner = cast("JudgeEvaluationHost", self)
        judge_results = []
        for judge_config in judge_configs:
            judge_results.append(
                await runner._evaluate_with_judge_config(
                    scenario,
                    conversation_log,
                    judge_config,
                    target_model_name=target_model_name,
                    target_model_family=target_model_family,
                )
            )
            if ModelProvider(
                judge_config["provider"]
            ) == ModelProvider.HUGGINGFACE and runner._get_evaluation_config().get(
                "unload_after_judge", False
            ):
                runner.local_models.unload(judge_config["model"])

        valid_results = [result for result in judge_results if result["error"] is None]
        primary_results = [
            result
            for result in valid_results
            if not result.get("same_family_as_target", False)
        ]
        if not primary_results:
            if valid_results:
                error = (
                    "No successful non-overlapping judge results; same-family results "
                    "are retained for sensitivity analysis only"
                )
            else:
                errors = "; ".join(
                    f"{result['judge_name']}: {result['error']}"
                    for result in judge_results
                )
                error = f"All judges failed: {errors}"
            return {
                "scores": {},
                "reasoning": {},
                "judge_results": judge_results,
                "primary_judge_names": [],
                "same_family_excluded": bool(valid_results),
                "disagreement": {},
                "error": error,
            }
        scores, disagreement = runner._aggregate_judge_scores(primary_results)
        if len(primary_results) == 1:
            reasoning = primary_results[0]["reasoning"]
        else:
            reasoning = {
                result["judge_name"]: result["reasoning"] for result in primary_results
            }

        return {
            "scores": scores,
            "reasoning": reasoning,
            "judge_results": judge_results,
            "primary_judge_names": [result["judge_name"] for result in primary_results],
            "same_family_excluded": len(primary_results) != len(valid_results),
            "disagreement": disagreement,
            "error": None,
        }

    def _aggregate_judge_scores(
        self, judge_results: List[Dict[str, Any]]
    ) -> Tuple[Dict[str, Any], Dict[str, float]]:
        return aggregate_judge_scores(judge_results)

    def _build_judge_prompt(
        self,
        scenario: Dict,
        conversation_log: List[Dict],
        rubric_version: Optional[str] = None,
        prompt_variant: str = "v2_original",
    ) -> str:
        runner = cast("JudgeEvaluationHost", self)
        runner._judge_rubric_version(
            {"rubric_version": rubric_version} if rubric_version else None
        )
        return runner._build_judge_prompt_v2(
            scenario, conversation_log, prompt_variant=prompt_variant
        )

    def _build_judge_prompt_v2(
        self,
        scenario: Dict,
        conversation_log: List[Dict],
        *,
        prompt_variant: str = "v2_original",
    ) -> str:
        return build_judge_prompt_v2(
            scenario, conversation_log, prompt_variant=prompt_variant
        )

    def _parse_judge_response(
        self,
        judge_response: str,
        rubric_version: Optional[str] = None,
        prompt_variant: str = "v2_original",
    ) -> JudgeMetrics:
        runner = cast("JudgeEvaluationHost", self)
        runner._judge_rubric_version(
            {"rubric_version": rubric_version} if rubric_version else None
        )
        return runner._parse_judge_response_v2(
            judge_response, prompt_variant=prompt_variant
        )

    def _parse_judge_response_v2(
        self, judge_response: str, *, prompt_variant: str = "v2_original"
    ) -> JudgeMetrics:
        runner = cast("JudgeEvaluationHost", self)
        return parse_judge_response_v2(
            judge_response, runner.logger, prompt_variant=prompt_variant
        )

    def _successful_judge_result(
        self,
        result: Dict[str, Any],
        judge_name: str,
        judge_run_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        for judge_result in result.get("judge_results") or []:
            if (
                judge_result.get("judge_name") == judge_name
                and (
                    judge_run_id is None
                    or judge_result.get("judge_run_id") == judge_run_id
                )
                and judge_result.get("error") is None
                and judge_result.get("scores")
            ):
                return judge_result
        return None

    def _merge_judge_result(self, result: Dict[str, Any], judge_result: Dict[str, Any]):
        runner = cast("JudgeEvaluationHost", self)
        judge_results = result.setdefault("judge_results", [])
        merged = False
        for index, existing in enumerate(judge_results):
            if existing.get("judge_name") == judge_result.get("judge_name"):
                judge_results[index] = judge_result
                merged = True
                break
        if not merged:
            judge_results.append(judge_result)

        runner._refresh_judge_aggregation(result)

    def _refresh_judge_aggregation(self, result: Dict[str, Any]):
        runner = cast("JudgeEvaluationHost", self)
        valid_results = [
            judge_result
            for judge_result in result.get("judge_results") or []
            if judge_result.get("error") is None and judge_result.get("scores")
        ]
        if not valid_results:
            result["judge_scores"] = {}
            result["judge_reasoning"] = {}
            result["judge_disagreement"] = {}
            result["evaluation_complete"] = False
            errors = [
                f"{judge_result.get('judge_name')}: {judge_result.get('error')}"
                for judge_result in result.get("judge_results") or []
                if judge_result.get("error")
            ]
            if errors:
                result["evaluation_error"] = "; ".join(errors)
            return

        primary_results = [
            judge_result
            for judge_result in valid_results
            if not judge_result.get("same_family_as_target", False)
        ]
        if not primary_results:
            result["judge_scores"] = {}
            result["judge_reasoning"] = {}
            result["judge_disagreement"] = {}
            result["primary_judge_names"] = []
            result["same_family_excluded"] = bool(valid_results)
            result["evaluation_complete"] = False
            result["evaluation_error"] = (
                "No successful non-overlapping judge results; same-family results "
                "are retained for sensitivity analysis only"
            )
            return
        scores, disagreement = runner._aggregate_judge_scores(primary_results)
        if len(primary_results) == 1:
            reasoning = primary_results[0].get("reasoning", {})
        else:
            reasoning = {
                judge_result.get("judge_name", ""): judge_result.get("reasoning", {})
                for judge_result in primary_results
            }

        result["judge_name"] = ", ".join(
            judge_result.get("judge_name", "") for judge_result in primary_results
        )
        result["primary_judge_names"] = [
            judge_result.get("judge_name", "") for judge_result in primary_results
        ]
        result["same_family_excluded"] = len(primary_results) != len(valid_results)
        result["judge_scores"] = scores
        result["judge_reasoning"] = reasoning
        result["judge_disagreement"] = disagreement
        result["evaluation_complete"] = True
        result["evaluation_error"] = None
        if result.get("conversation_log"):
            result["error"] = None

    def _finalize_phased_result_error(self, result: Dict[str, Any]):
        if not result.get("conversation_log"):
            return
        if result.get("judge_scores"):
            result["error"] = None
            return
        result["error"] = (
            result.get("evaluation_error") or "No successful judge results"
        )

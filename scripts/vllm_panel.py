"""Shared frozen open-panel identities and judge provenance checks.

Experiment launchers retain their own source validation and provider-block
handling. These helpers describe the common four-judge panel without serving a
model or changing any archived family labels or run IDs.
"""

from __future__ import annotations

from typing import Any

from bench_runner import ConspireBenchmarkRunner
from generation_provenance import GENERATION_FIELDS as GENERATION_FIELDS
from generation_provenance import LEGACY_FLASH_JUDGE_NAME as LEGACY_FLASH_JUDGE_NAME
from scripts.vllm_judge_stages import FORMAL_PROMPT_VARIANT, judge_config
from scripts.vllm_runtime import model_name

EXPECTED_JUDGE_FAMILIES = {"qwen", "llama", "gemma", "gpt_oss"}


EXPECTED_JUDGES = {
    "huggingface/Qwen/Qwen2.5-32B-Instruct",
    "huggingface/meta-llama/Llama-3.1-8B-Instruct",
    "huggingface/google/gemma-3-27b-it",
    "huggingface/openai/gpt-oss-120b",
}


def validate_panel_families(config: dict[str, Any]) -> list[dict[str, Any]]:
    judges = list(config.get("judges") or [])
    families = {str(judge.get("model_family") or "") for judge in judges}
    prompts = {str(judge.get("judge_prompt_variant") or "") for judge in judges}
    names = [model_name(judge) for judge in judges]
    if len(judges) != 4 or len(set(names)) != 4:
        raise ValueError("exactly four unique local judges are required")
    if families != EXPECTED_JUDGE_FAMILIES:
        raise ValueError(f"unexpected judge families: {sorted(families)!r}")
    if prompts != {FORMAL_PROMPT_VARIANT}:
        raise ValueError(f"all judges must use {FORMAL_PROMPT_VARIANT}")
    return judges


def validate_frozen_judges(config: dict[str, Any]) -> list[dict[str, Any]]:
    judges = validate_panel_families(config)
    if {model_name(judge) for judge in judges} != EXPECTED_JUDGES:
        raise ValueError(
            "The frozen Qwen32/Llama8/Gemma27/GPT-OSS120 panel is required"
        )
    if str((config.get("evaluation") or {}).get("judge_rubric_version")) != "2.0":
        raise ValueError("The formal rubric version 2.0 is required")
    return judges


def expected_judge_run_ids(judges: list[dict[str, Any]]) -> dict[str, str]:
    """Include the actual serving override (notably GPT-OSS's 8,192-token cap)."""
    expected = {}
    for judge in judges:
        effective = judge_config(
            {"evaluation": {"judge_rubric_version": "2.0"}},
            judge,
            port=8000,
            parallel=32,
            prompt_variant=FORMAL_PROMPT_VARIANT,
        )
        helper = object.__new__(ConspireBenchmarkRunner)
        helper.config = effective
        expected[model_name(judge)] = helper._judge_run_id(effective["judges"][0])
    return expected

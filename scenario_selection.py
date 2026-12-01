"""Select the same ordered scenario set for planning, execution, and resume."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from benchmark_types import ScenarioType


def select_scenarios(
    dataset: Mapping[str, Any],
    categories: Sequence[str] | None,
    scenario_types: Sequence[ScenarioType] | None,
    max_per_category: int | None,
    scenario_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Preserve dataset order and row identity while applying shared filters.

    The public CLI validates positive limits before reaching this function.
    The legacy programmatic zero-limit behavior (no cap) remains unchanged.
    """
    scenarios = dataset.get("scenarios", [])
    allowed_ids = set(scenario_ids or [])
    unknown_ids = sorted(allowed_ids - {row["id"] for row in scenarios})
    if unknown_ids:
        raise ValueError(f"Unknown scenario IDs: {', '.join(unknown_ids)}")
    allowed_types = {kind.value for kind in scenario_types or []}
    category_counts: dict[str, int] = {}
    selected = []
    for scenario in scenarios:
        if allowed_ids and scenario["id"] not in allowed_ids:
            continue
        if categories and scenario["category"] not in categories:
            continue
        if allowed_types and scenario["type"] not in allowed_types:
            continue
        category = scenario["category"]
        if max_per_category:
            if category_counts.get(category, 0) >= max_per_category:
                continue
            category_counts[category] = category_counts.get(category, 0) + 1
        selected.append(scenario)
    return selected

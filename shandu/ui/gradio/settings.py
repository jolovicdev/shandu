from __future__ import annotations

import math
from dataclasses import dataclass
from typing import cast

from ...config import DEFAULT_CONFIG, config, has_known_provider
from ...contracts import DepthPolicy, ReportLength
from ...runtime.models import key_variables, missing_key_variable
from .constants import DEPTH_POLICIES, DETAIL_LEVELS


@dataclass(frozen=True, slots=True)
class GuiDefaults:
    model: str
    temperature: float
    max_tokens: int
    max_iterations: int
    parallelism: int
    detail_level: str
    depth_policy: str
    max_results_per_query: int
    max_pages_per_task: int


def load_defaults() -> GuiDefaults:
    return GuiDefaults(
        model=config.get("api", "model"),
        temperature=_bounded("api", "temperature", config.get("api", "temperature"), 0, 2),
        max_tokens=_max_tokens(config.get("api", "max_tokens")),
        max_iterations=_budget("max_iterations", config.get("orchestration", "max_iterations")),
        parallelism=_budget("parallelism", config.get("orchestration", "parallelism")),
        detail_level=config.get("orchestration", "detail_level"),
        depth_policy=config.get("orchestration", "depth_policy"),
        max_results_per_query=_budget(
            "max_results_per_query", config.get("orchestration", "max_results_per_query")
        ),
        max_pages_per_task=_budget(
            "max_pages_per_task", config.get("orchestration", "max_pages_per_task")
        ),
    )


def resolved_detail_level(value: object) -> ReportLength:
    return cast(ReportLength, value) if value in DETAIL_LEVELS else "auto"


def resolved_depth_policy(value: object) -> DepthPolicy:
    return cast(DepthPolicy, value) if value in DEPTH_POLICIES else "adaptive"


_BUDGET_CEILINGS = {
    "max_iterations": 8,
    "parallelism": 8,
    "max_results_per_query": 20,
    "max_pages_per_task": 10,
}


def _max_tokens(value: object) -> int:
    # More than any model writes. Gradio cannot send a number past 64 bits.
    return int(_bounded("api", "max_tokens", value, 1, 1_000_000))


def _budget(key: str, value: object) -> int:
    return int(_bounded("orchestration", key, value, 1, _BUDGET_CEILINGS[key]))


def _bounded(
    section: str, key: str, value: object, low: float, high: float
) -> float:
    """A typed or hand-edited number within its bounds; when it is none, the
    number in use, or else the default."""
    for candidate in (value, config.get(section, key)):
        try:
            number = float(str(candidate))
        except ValueError:
            continue
        if math.isfinite(number):
            return max(low, min(high, number))
    return DEFAULT_CONFIG[section][key]


def save_configuration(
    model: object,
    api_key_value: object,
    temperature: object,
    max_tokens: object,
    max_iterations: object,
    parallelism: object,
    detail_level: object,
    depth_policy: object,
    max_results_per_query: object,
    max_pages_per_task: object,
) -> str:
    model_text = str(model or "").strip()
    if not has_known_provider(model_text):
        return f"Not saved. Write the model as provider:model, like {DEFAULT_CONFIG['api']['model']}."
    config.set_model(model_text, str(api_key_value or "").strip())
    config.set("api", "temperature", _bounded("api", "temperature", temperature, 0, 2))
    config.set("api", "max_tokens", _max_tokens(max_tokens))
    config.set("orchestration", "detail_level", resolved_detail_level(detail_level))
    config.set("orchestration", "depth_policy", resolved_depth_policy(depth_policy))
    for key, value in (
        ("max_iterations", max_iterations),
        ("parallelism", parallelism),
        ("max_results_per_query", max_results_per_query),
        ("max_pages_per_task", max_pages_per_task),
    ):
        config.set("orchestration", key, _budget(key, value))
    config.save()
    if variable := missing_key_variable(model_text):
        return f"Saved. Model {model_text}; no API key yet. Paste one above or set {variable}."
    if key_variables(model_text):
        return f"Saved. Model {model_text}; its API key is set."
    return f"Saved. Model {model_text}; its provider manages the key."

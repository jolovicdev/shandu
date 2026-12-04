from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path

from blackgeorge import Desk
import litellm

from ..config import DEFAULT_MODEL, DEFAULT_STORAGE_DIR, ROLES, config
from .cost_tracker import CostTracker

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RuntimeSettings:
    model: str
    temperature: float
    max_tokens: int
    storage_dir: str
    structured_output_retries: int
    max_iterations: int
    max_tool_calls: int
    num_retries: int
    max_context_messages: int
    # Per-role model overrides; a role without one uses ``model``.
    role_models: dict[str, str] = field(default_factory=dict)


class RuntimeBootstrap:
    def __init__(self, settings: RuntimeSettings) -> None:
        self.settings = settings
        self.cost_tracker = CostTracker()
        config.apply_provider_api_key(settings.model)
        litellm.suppress_debug_info = True
        storage = Path(settings.storage_dir).expanduser()
        storage.mkdir(parents=True, exist_ok=True)
        self.settings.storage_dir = str(storage)
        self.desk = Desk(
            model=settings.model,
            temperature=settings.temperature,
            max_tokens=settings.max_tokens,
            storage_dir=str(storage),
            structured_output_retries=settings.structured_output_retries,
            max_iterations=settings.max_iterations,
            max_tool_calls=settings.max_tool_calls,
            num_retries=settings.num_retries,
            max_context_messages=settings.max_context_messages,
            respect_context_window=True,
        )
        try:
            self.desk.event_bus.subscribe("llm.completed", self.cost_tracker.handle_event)
        except Exception:
            logger.warning("Failed to subscribe cost tracker to llm.completed", exc_info=True)

    def close(self) -> None:
        self.desk.close()

    @classmethod
    def from_config(cls) -> "RuntimeBootstrap":
        raw_models = config.get("api", "models", {})
        role_models = (
            {
                role: model.strip()
                for role, model in raw_models.items()
                if role in ROLES and isinstance(model, str) and model.strip()
            }
            if isinstance(raw_models, dict)
            else {}
        )
        return cls(
            RuntimeSettings(
                model=str(config.get("api", "model", DEFAULT_MODEL)),
                temperature=float(config.get("api", "temperature", 0.2)),
                max_tokens=int(config.get("api", "max_tokens", 32768)),
                storage_dir=str(config.get("runtime", "storage_dir", DEFAULT_STORAGE_DIR)),
                structured_output_retries=int(
                    config.get("runtime", "structured_output_retries", 3)
                ),
                max_iterations=int(config.get("runtime", "max_iterations", 12)),
                max_tool_calls=int(config.get("runtime", "max_tool_calls", 24)),
                num_retries=int(config.get("runtime", "num_retries", 2)),
                max_context_messages=int(
                    config.get("runtime", "max_context_messages", 30)
                ),
                role_models=role_models,
            )
        )

    def inspect_run(self, run_id: str) -> dict[str, object]:
        record = self.desk.run_store.get_run(run_id)
        if record is not None:
            events = self.desk.run_store.get_events(run_id)
            usage_tracker = CostTracker()
            for event in events:
                usage_tracker.handle_event(event)
            usage_snapshot = usage_tracker.snapshot()
            return {
                "exists": True,
                "run_id": record.run_id,
                "status": record.status,
                "created_at": record.created_at.isoformat(),
                "updated_at": record.updated_at.isoformat(),
                "input": record.input,
                "output": record.output,
                "output_json": record.output_json,
                "usage": {
                    "prompt_tokens": usage_snapshot.prompt_tokens,
                    "completion_tokens": usage_snapshot.completion_tokens,
                    "total_tokens": usage_snapshot.total_tokens,
                    "cost_usd": usage_snapshot.total_cost_usd,
                    "llm_calls": usage_snapshot.llm_calls,
                    "cost_events": usage_snapshot.cost_events,
                },
                "events": [
                    {
                        "type": event.type,
                        "timestamp": event.timestamp.isoformat(),
                        "source": event.source,
                        "payload": event.payload,
                    }
                    for event in events
                ],
            }

        return {"exists": False, "run_id": run_id}


_bootstrap: RuntimeBootstrap | None = None
_bootstrap_lock = threading.Lock()
_active_runs = 0
_bootstrap_refs: dict[int, int] = {}
_retired: list[RuntimeBootstrap] = []


def _drain_closable_locked() -> list[RuntimeBootstrap]:
    if _active_runs > 0:
        return []
    closable: list[RuntimeBootstrap] = []
    still_held: list[RuntimeBootstrap] = []
    for bootstrap in _retired:
        if _bootstrap_refs.get(id(bootstrap), 0) > 0:
            still_held.append(bootstrap)
        else:
            closable.append(bootstrap)
    _retired[:] = still_held
    return closable


def get_bootstrap() -> RuntimeBootstrap:
    global _bootstrap
    with _bootstrap_lock:
        if _bootstrap is None:
            _bootstrap = RuntimeBootstrap.from_config()
        return _bootstrap


def acquire_bootstrap() -> RuntimeBootstrap:
    """Return the active bootstrap and pin it against premature close."""
    global _bootstrap
    with _bootstrap_lock:
        if _bootstrap is None:
            _bootstrap = RuntimeBootstrap.from_config()
        key = id(_bootstrap)
        _bootstrap_refs[key] = _bootstrap_refs.get(key, 0) + 1
        return _bootstrap


def release_bootstrap(bootstrap: RuntimeBootstrap) -> None:
    with _bootstrap_lock:
        key = id(bootstrap)
        remaining = _bootstrap_refs.get(key, 0) - 1
        if remaining > 0:
            _bootstrap_refs[key] = remaining
        else:
            _bootstrap_refs.pop(key, None)
        pending = _drain_closable_locked()
    for item in pending:
        _close_bootstrap(item)


def acquire_bootstrap_run() -> None:
    global _active_runs
    with _bootstrap_lock:
        _active_runs += 1


def release_bootstrap_run() -> None:
    global _active_runs
    with _bootstrap_lock:
        _active_runs = max(0, _active_runs - 1)
        pending = _drain_closable_locked()
    for bootstrap in pending:
        _close_bootstrap(bootstrap)


def reset_bootstrap() -> None:
    global _bootstrap
    with _bootstrap_lock:
        current = _bootstrap
        _bootstrap = None
        if current is None:
            return
        if _active_runs > 0 or _bootstrap_refs.get(id(current), 0) > 0:
            _retired.append(current)
            return
    _close_bootstrap(current)


def _close_bootstrap(bootstrap: RuntimeBootstrap) -> None:
    try:
        bootstrap.close()
    except Exception:
        logger.warning("Failed to close previous runtime bootstrap", exc_info=True)

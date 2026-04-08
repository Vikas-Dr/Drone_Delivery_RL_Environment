"""Synchronous client for the drone delivery OpenEnv environment."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from openenv.core import EnvClient, SyncEnvClient  # type: ignore[import]
    from openenv.core.client_types import StepResult  # type: ignore[import]

try:
    openenv_core = importlib.import_module("openenv.core")
    EnvClient = openenv_core.EnvClient
    SyncEnvClient = openenv_core.SyncEnvClient
    try:
        StepResult = openenv_core.StepResult
    except AttributeError:
        StepResult = importlib.import_module("openenv.core.client_types").StepResult
    OPENENV_AVAILABLE = True
except (ImportError, AttributeError):
    OPENENV_AVAILABLE = False

    @dataclass
    class StepResult:
        observation: Any
        reward: Optional[float]
        done: bool = False

    class SyncEnvClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def __class_getitem__(cls, item: Any) -> type["SyncEnvClient"]:
            return cls

        def close(self) -> None:
            return None

    class EnvClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            del args, kwargs

        def __class_getitem__(cls, item: Any) -> type["EnvClient"]:
            return cls

try:
    from .models import DroneAction, DroneObservation, DroneState
except ImportError:
    from models import DroneAction, DroneObservation, DroneState


class _RemoteDroneDeliveryEnv(
    EnvClient[DroneAction, DroneObservation, DroneState]
):
    """Async transport client with typed parsing helpers."""

    def _step_payload(self, action: DroneAction) -> dict[str, Any]:
        return action.model_dump(mode="json")

    def _parse_result(self, payload: dict[str, Any]) -> StepResult[DroneObservation]:
        observation = DroneObservation.model_validate(payload.get("observation", {}))
        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: dict[str, Any]) -> DroneState:
        return DroneState.model_validate(payload)


class DroneDeliveryEnv(SyncEnvClient[DroneAction, DroneObservation, DroneState]):
    """Synchronous client wrapper preserving the project's original API."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if OPENENV_AVAILABLE:
            super().__init__(_RemoteDroneDeliveryEnv(*args, **kwargs))
            self._local_env = None
            return

        del args, kwargs
        try:
            from .server.environment import DroneDeliveryEnvironment
        except ImportError:
            from server.environment import DroneDeliveryEnvironment
        self._local_env = DroneDeliveryEnvironment()

    def _step_payload(self, action: DroneAction) -> dict[str, Any]:
        return action.model_dump(mode="json")

    def reset(self, **kwargs: Any) -> StepResult[DroneObservation]:
        if self._local_env is None:
            return super().reset(**kwargs)

        observation = self._local_env.reset(**kwargs)
        return StepResult(
            observation=observation,
            reward=observation.reward,
            done=observation.done,
        )

    def step(self, action: DroneAction) -> StepResult[DroneObservation]:
        if self._local_env is None:
            return super().step(action)

        observation = self._local_env.step(action)
        return StepResult(
            observation=observation,
            reward=observation.reward,
            done=observation.done,
        )

    def state(self) -> DroneState:
        if self._local_env is None:
            return super().state()
        return self._local_env.state

    def close(self) -> None:
        if self._local_env is None:
            close = getattr(super(), "close", None)
            if callable(close):
                close()
        self._local_env = None

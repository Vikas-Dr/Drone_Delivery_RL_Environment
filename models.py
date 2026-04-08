"""Typed models for the drone delivery environment."""

from __future__ import annotations

import json
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

try:
    from openenv.core.env_server.types import Action, Observation, State
except ImportError:
    class Action(BaseModel):
        """Fallback action base when the server types are unavailable."""

    class Observation(BaseModel):
        """Fallback observation base when the server types are unavailable."""

        done: bool = False
        reward: float = 0.0
        metadata: dict[str, Any] = Field(default_factory=dict)

    class State(BaseModel):
        """Fallback state base when the server types are unavailable."""

        episode_id: str = ""
        step_count: int = 0

class CommandType(str, Enum):
    MOVE_NORTH = "MOVE_NORTH"
    MOVE_SOUTH = "MOVE_SOUTH"
    MOVE_EAST = "MOVE_EAST"
    MOVE_WEST = "MOVE_WEST"
    HOVER = "HOVER"
    PICKUP = "PICKUP"
    DROP = "DROP"
    RECHARGE = "RECHARGE"


Command = CommandType


class PriorityLevel(str, Enum):
    """Relative urgency of a package."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Coordinate(BaseModel):
    """A single grid location."""

    x: int = Field(..., ge=0)
    y: int = Field(..., ge=0)


class WindVector(BaseModel):
    """Wind vector applied to a cell."""

    x: int = Field(..., ge=0)
    y: int = Field(..., ge=0)
    dx: int = Field(..., ge=-1, le=1)
    dy: int = Field(..., ge=-1, le=1)
    intensity: float = Field(..., ge=0.0, le=2.0)


class DroneCommand(BaseModel):
    """Single-drone command for a step."""

    drone_id: str = Field(..., min_length=1)
    command: CommandType
    target_package_id: Optional[str] = Field(
        default=None,
        description="Optional package focus for shaping and pickup/drop operations.",
    )


class DroneAction(Action):
    """Multi-drone fleet command for one environment step."""

    commands: list[DroneCommand] = Field(
        ...,
        min_length=1,
        description="At most one command per drone for the current step.",
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_input(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = json.loads(value)

        if not isinstance(value, dict):
            return value

        if "action" in value:
            return cls.normalize_input(value["action"])

        if "commands" in value:
            commands = value["commands"]
            if isinstance(commands, str):
                commands = cls._extract_commands(json.loads(commands))
            return {"commands": commands}

        extracted = cls._extract_commands(value)
        if extracted is not None:
            return {"commands": extracted}

        return value

    @field_validator("commands")
    @classmethod
    def unique_drone_ids(cls, commands: list[DroneCommand]) -> list[DroneCommand]:
        drone_ids = [command.drone_id for command in commands]
        if len(drone_ids) != len(set(drone_ids)):
            raise ValueError("Each drone can receive at most one command per step")
        return commands

    @staticmethod
    def _extract_commands(payload: Any) -> Optional[list[dict[str, Any]]]:
        if isinstance(payload, list):
            return [DroneAction._normalize_command(command) for command in payload]

        if not isinstance(payload, dict):
            return None

        if isinstance(payload.get("commands"), list):
            return [
                DroneAction._normalize_command(command)
                for command in payload["commands"]
            ]

        if isinstance(payload.get("drones"), list):
            return [
                DroneAction._normalize_command(command)
                for command in payload["drones"]
            ]

        return None

    @staticmethod
    def _normalize_command(command: Any) -> dict[str, Any]:
        if not isinstance(command, dict):
            raise TypeError("Each command must be an object")

        drone_id = command.get("drone_id") or command.get("id")
        normalized = {
            "drone_id": drone_id,
            "command": (
                command.get("command")
                or command.get("action")
                or command.get("move")
            ),
            "target_package_id": (
                command.get("target_package_id")
                or command.get("package_id")
                or command.get("target")
            ),
        }
        return normalized


class DroneSnapshot(BaseModel):
    """Observable state for one drone."""

    drone_id: str
    position: Coordinate
    battery: float = Field(..., ge=0.0)
    max_battery: float = Field(..., gt=0.0)
    carrying_package_id: Optional[str] = None
    status: str
    available_commands: list[CommandType] = Field(default_factory=list)
    last_penalty: float = 0.0


class PackageSnapshot(BaseModel):
    """Observable state for one package."""

    package_id: str
    origin: Coordinate
    destination: Coordinate
    status: str
    assigned_drone_id: Optional[str] = None
    carrier_drone_id: Optional[str] = None
    priority: PriorityLevel
    priority_weight: float = Field(..., ge=1.0)
    deadline_step: int = Field(..., ge=1)
    age_steps: int = Field(..., ge=0)
    delivered_step: Optional[int] = Field(default=None, ge=0)
    lateness: int = Field(default=0, ge=0)


class RewardBreakdown(BaseModel):
    """Detailed reward terms exposed in observations."""

    progress: float = 0.0
    pickup: float = 0.0
    delivery: float = 0.0
    recharge: float = 0.0
    time_penalty: float = 0.0
    deadline_penalty: float = 0.0
    collision_penalty: float = 0.0
    nfz_penalty: float = 0.0
    energy_penalty: float = 0.0
    invalid_action_penalty: float = 0.0
    idle_penalty: float = 0.0
    total: float = 0.0


class TaskDescriptor(BaseModel):
    """Summary of a training task."""

    name: str
    description: str
    difficulty: str
    max_steps: int = Field(..., ge=1)
    target_score: float = Field(..., ge=0.0, le=1.0)


class DroneObservation(Observation):
    """Observation returned by reset() and step()."""

    task: TaskDescriptor
    grid_width: int = Field(..., ge=1)
    grid_height: int = Field(..., ge=1)
    depot: Coordinate
    charging_stations: list[Coordinate] = Field(default_factory=list)
    no_fly_zones: list[Coordinate] = Field(default_factory=list)
    drones: list[DroneSnapshot] = Field(default_factory=list)
    packages: list[PackageSnapshot] = Field(default_factory=list)
    wind_field: list[WindVector] = Field(default_factory=list)
    current_step: int = Field(default=0, ge=0)
    max_steps: int = Field(default=1, ge=1)
    events: list[str] = Field(default_factory=list)
    reward_breakdown: RewardBreakdown = Field(default_factory=RewardBreakdown)
    score_estimate: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Current environment-owned task score estimate.",
    )


class DroneState(State):
    """Full environment state for diagnostics and environment scoring."""

    task_name: str = Field(..., min_length=1)
    grid_width: int = Field(..., ge=1)
    grid_height: int = Field(..., ge=1)
    depot: Coordinate
    charging_stations: list[Coordinate] = Field(default_factory=list)
    no_fly_zones: list[Coordinate] = Field(default_factory=list)
    wind_field: list[WindVector] = Field(default_factory=list)
    drones: list[DroneSnapshot] = Field(default_factory=list)
    packages: list[PackageSnapshot] = Field(default_factory=list)
    max_steps: int = Field(..., ge=1)
    cumulative_reward: float = 0.0
    deliveries_completed: int = Field(default=0, ge=0)
    deliveries_on_time: int = Field(default=0, ge=0)
    collisions: int = Field(default=0, ge=0)
    nfz_violations: int = Field(default=0, ge=0)
    energy_failures: int = Field(default=0, ge=0)
    invalid_actions: int = Field(default=0, ge=0)
    deadline_misses: int = Field(default=0, ge=0)
    pending_priority_weight: float = Field(default=0.0, ge=0.0)
    delivered_priority_weight: float = Field(default=0.0, ge=0.0)
    events: list[str] = Field(default_factory=list)
    grader_score: float = Field(default=0.0, ge=0.0, le=1.0)
    task_description: str = ""


class LLMDecision(BaseModel):
    """Structured model response used by inference.py."""

    rationale: str = Field(..., min_length=1)
    commands: list[DroneCommand] = Field(..., min_length=1)


def compact_observation_payload(observation: DroneObservation) -> dict[str, Any]:
    """Serialize a compact observation for LLM prompting."""

    return {
        "task": observation.task.model_dump(),
        "step": observation.current_step,
        "max_steps": observation.max_steps,
        "score_estimate": observation.score_estimate,
        "drones": [drone.model_dump() for drone in observation.drones],
        "packages": [pkg.model_dump() for pkg in observation.packages],
        "events": observation.events[-6:],
        "reward_breakdown": observation.reward_breakdown.model_dump(),
        "no_fly_zones": [zone.model_dump() for zone in observation.no_fly_zones],
        "charging_stations": [
            station.model_dump() for station in observation.charging_stations
        ],
        "wind_field": [wind.model_dump() for wind in observation.wind_field],
    }

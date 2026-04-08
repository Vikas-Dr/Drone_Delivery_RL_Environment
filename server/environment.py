"""Drone delivery RL environment with integrated reward and scoring logic."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
from uuid import uuid4

try:
    from openenv.core.env_server.interfaces import Environment # pyright: ignore[reportMissingImports]
    from openenv.core.env_server.types import EnvironmentMetadata # pyright: ignore[reportMissingImports]
except ImportError:
    class EnvironmentMetadata:
        def __init__(self, name: str, description: str, version: str) -> None:
            self.name = name
            self.description = description
            self.version = version

    class Environment:
        SUPPORTS_CONCURRENT_SESSIONS = False

        def __class_getitem__(cls, item: Any) -> type["Environment"]:
            return cls

        def __init__(self) -> None:
            pass

try:
    from drone_delivery.models import ( # pyright: ignore[reportMissingImports]
        CommandType,
        Coordinate,
        DroneAction,
        DroneCommand,
        DroneObservation,
        DroneSnapshot,
        DroneState,
        PackageSnapshot,
        PriorityLevel,
        RewardBreakdown,
        TaskDescriptor,
        WindVector,
    )
except ImportError:
    from models import (
        CommandType,
        Coordinate,
        DroneAction,
        DroneCommand,
        DroneObservation,
        DroneSnapshot,
        DroneState,
        PackageSnapshot,
        PriorityLevel,
        RewardBreakdown,
        TaskDescriptor,
        WindVector,
    )


MOVE_DELTAS: dict[CommandType, tuple[int, int]] = {
    CommandType.MOVE_NORTH: (0, -1),
    CommandType.MOVE_SOUTH: (0, 1),
    CommandType.MOVE_EAST: (1, 0),
    CommandType.MOVE_WEST: (-1, 0),
}

PRIORITY_WEIGHTS: dict[PriorityLevel, float] = {
    PriorityLevel.LOW: 1.0,
    PriorityLevel.MEDIUM: 1.25,
    PriorityLevel.HIGH: 1.6,
    PriorityLevel.CRITICAL: 2.0,
}

TASK_SCORING_PROFILES: dict[str, dict[str, float]] = {
    "task_easy": {
        "time_weight": 0.6,
        "safety_weight": 0.8,
        "efficiency_weight": 0.7,
    },
    "task_medium": {
        "time_weight": 0.8,
        "safety_weight": 1.0,
        "efficiency_weight": 0.9,
    },
    "task_hard": {
        "time_weight": 1.0,
        "safety_weight": 1.2,
        "efficiency_weight": 1.0,
    },
}


@dataclass
class PackageRuntime:
    package_id: str
    origin: tuple[int, int]
    destination: tuple[int, int]
    priority: PriorityLevel
    deadline_step: int
    status: str = "pending"
    assigned_drone_id: Optional[str] = None
    carrier_drone_id: Optional[str] = None
    age_steps: int = 0
    delivered_step: Optional[int] = None
    lateness: int = 0

    @property
    def priority_weight(self) -> float:
        return PRIORITY_WEIGHTS[self.priority]


@dataclass
class DroneRuntime:
    drone_id: str
    position: tuple[int, int]
    battery: float
    max_battery: float
    carrying_package_id: Optional[str] = None
    status: str = "idle"
    last_penalty: float = 0.0


@dataclass
class TaskConfig:
    name: str
    description: str
    difficulty: str
    grid_width: int
    grid_height: int
    depot: tuple[int, int]
    charging_stations: list[tuple[int, int]]
    drones: list[DroneRuntime]
    packages: list[PackageRuntime]
    no_fly_zones: set[tuple[int, int]]
    wind_field: dict[tuple[int, int], tuple[int, int, float]]
    max_steps: int
    target_score: float

    def clone(self) -> "TaskConfig":
        return TaskConfig(
            name=self.name,
            description=self.description,
            difficulty=self.difficulty,
            grid_width=self.grid_width,
            grid_height=self.grid_height,
            depot=self.depot,
            charging_stations=list(self.charging_stations),
            drones=[
                DroneRuntime(
                    drone_id=drone.drone_id,
                    position=drone.position,
                    battery=drone.battery,
                    max_battery=drone.max_battery,
                    carrying_package_id=drone.carrying_package_id,
                    status=drone.status,
                    last_penalty=drone.last_penalty,
                )
                for drone in self.drones
            ],
            packages=[
                PackageRuntime(
                    package_id=package.package_id,
                    origin=package.origin,
                    destination=package.destination,
                    priority=package.priority,
                    deadline_step=package.deadline_step,
                    status=package.status,
                    assigned_drone_id=package.assigned_drone_id,
                    carrier_drone_id=package.carrier_drone_id,
                    age_steps=package.age_steps,
                    delivered_step=package.delivered_step,
                    lateness=package.lateness,
                )
                for package in self.packages
            ],
            no_fly_zones=set(self.no_fly_zones),
            wind_field=dict(self.wind_field),
            max_steps=self.max_steps,
            target_score=self.target_score,
        )


def _make_wind_field(
    width: int,
    height: int,
    *,
    x_bias: int = 0,
    y_bias: int = 0,
) -> dict[tuple[int, int], tuple[int, int, float]]:
    field: dict[tuple[int, int], tuple[int, int, float]] = {}
    for x in range(width):
        for y in range(height):
            dx = 0
            dy = 0
            if (x + y + x_bias) % 4 == 0:
                dx = 1
            elif (x * 2 + y + y_bias) % 5 == 0:
                dx = -1
            if (x + y * 2 + y_bias) % 6 == 0:
                dy = 1
            elif (x * 3 + y + x_bias) % 7 == 0:
                dy = -1
            intensity = min(2.0, abs(dx) * 0.6 + abs(dy) * 0.5)
            field[(x, y)] = (dx, dy, intensity)
    return field


def _task_catalog() -> dict[str, TaskConfig]:
    return {
        "task_easy": TaskConfig(
            name="task_easy",
            description=(
                "Two-drone depot dispatch with light wind and one narrow no-fly lane."
            ),
            difficulty="easy",
            grid_width=6,
            grid_height=6,
            depot=(0, 0),
            charging_stations=[(0, 0), (5, 5)],
            drones=[
                DroneRuntime("drone_alpha", (0, 0), 11.0, 11.0),
                DroneRuntime("drone_bravo", (0, 0), 11.0, 11.0),
            ],
            packages=[
                PackageRuntime(
                    "pkg_A",
                    origin=(1, 0),
                    destination=(4, 2),
                    priority=PriorityLevel.MEDIUM,
                    deadline_step=10,
                ),
                PackageRuntime(
                    "pkg_B",
                    origin=(0, 2),
                    destination=(5, 4),
                    priority=PriorityLevel.HIGH,
                    deadline_step=12,
                ),
                PackageRuntime(
                    "pkg_C",
                    origin=(2, 1),
                    destination=(3, 5),
                    priority=PriorityLevel.LOW,
                    deadline_step=15,
                ),
            ],
            no_fly_zones={(2, 3), (3, 3)},
            wind_field=_make_wind_field(6, 6, x_bias=1, y_bias=2),
            max_steps=18,
            target_score=0.72,
        ),
        "task_medium": TaskConfig(
            name="task_medium",
            description=(
                "Three-drone coordination through staggered wind corridors and rooftop NFZs."
            ),
            difficulty="medium",
            grid_width=8,
            grid_height=8,
            depot=(0, 0),
            charging_stations=[(0, 0), (7, 7), (4, 1)],
            drones=[
                DroneRuntime("drone_alpha", (0, 0), 12.0, 12.0),
                DroneRuntime("drone_bravo", (0, 0), 12.0, 12.0),
                DroneRuntime("drone_charlie", (0, 0), 12.0, 12.0),
            ],
            packages=[
                PackageRuntime(
                    "pkg_A",
                    origin=(1, 0),
                    destination=(7, 3),
                    priority=PriorityLevel.HIGH,
                    deadline_step=11,
                ),
                PackageRuntime(
                    "pkg_B",
                    origin=(0, 3),
                    destination=(6, 6),
                    priority=PriorityLevel.MEDIUM,
                    deadline_step=16,
                ),
                PackageRuntime(
                    "pkg_C",
                    origin=(2, 1),
                    destination=(4, 7),
                    priority=PriorityLevel.LOW,
                    deadline_step=18,
                ),
                PackageRuntime(
                    "pkg_D",
                    origin=(3, 0),
                    destination=(7, 7),
                    priority=PriorityLevel.CRITICAL,
                    deadline_step=10,
                ),
            ],
            no_fly_zones={(3, 2), (3, 3), (4, 3), (5, 3), (5, 4)},
            wind_field=_make_wind_field(8, 8, x_bias=2, y_bias=1),
            max_steps=24,
            target_score=0.78,
        ),
        "task_hard": TaskConfig(
            name="task_hard",
            description=(
                "Four-drone urban rush with dense NFZ clusters, strong crosswinds, and tight deadlines."
            ),
            difficulty="hard",
            grid_width=10,
            grid_height=10,
            depot=(0, 0),
            charging_stations=[(0, 0), (9, 9), (5, 0), (0, 6)],
            drones=[
                DroneRuntime("drone_alpha", (0, 0), 13.0, 13.0),
                DroneRuntime("drone_bravo", (0, 0), 13.0, 13.0),
                DroneRuntime("drone_charlie", (0, 0), 13.0, 13.0),
                DroneRuntime("drone_delta", (0, 0), 13.0, 13.0),
            ],
            packages=[
                PackageRuntime(
                    "pkg_A",
                    origin=(1, 0),
                    destination=(8, 2),
                    priority=PriorityLevel.CRITICAL,
                    deadline_step=10,
                ),
                PackageRuntime(
                    "pkg_B",
                    origin=(2, 0),
                    destination=(9, 6),
                    priority=PriorityLevel.HIGH,
                    deadline_step=13,
                ),
                PackageRuntime(
                    "pkg_C",
                    origin=(0, 4),
                    destination=(7, 9),
                    priority=PriorityLevel.MEDIUM,
                    deadline_step=18,
                ),
                PackageRuntime(
                    "pkg_D",
                    origin=(3, 1),
                    destination=(6, 8),
                    priority=PriorityLevel.HIGH,
                    deadline_step=16,
                ),
                PackageRuntime(
                    "pkg_E",
                    origin=(4, 0),
                    destination=(9, 9),
                    priority=PriorityLevel.LOW,
                    deadline_step=22,
                ),
                PackageRuntime(
                    "pkg_F",
                    origin=(1, 3),
                    destination=(8, 8),
                    priority=PriorityLevel.CRITICAL,
                    deadline_step=14,
                ),
            ],
            no_fly_zones={
                (3, 2),
                (3, 3),
                (3, 4),
                (5, 4),
                (5, 5),
                (6, 5),
                (7, 5),
                (7, 6),
                (2, 7),
                (3, 7),
            },
            wind_field=_make_wind_field(10, 10, x_bias=3, y_bias=4),
            max_steps=30,
            target_score=0.82,
        ),
    }


class DroneDeliveryEnvironment(Environment[DroneAction, DroneObservation, DroneState]):
    """OpenEnv environment for multi-drone urban delivery coordination."""

    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self) -> None:
        super().__init__()
        self._catalog = _task_catalog()
        self._task = self._catalog["task_medium"].clone()
        self._event_log: list[str] = []
        self._cumulative_reward = 0.0
        self._state = self._build_state()

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        **kwargs: Any,
    ) -> DroneObservation:
        task_name = str(kwargs.get("task", "task_medium"))
        if task_name not in self._catalog:
            raise ValueError(f"Unknown task '{task_name}'")

        self._task = self._catalog[task_name].clone()
        self._event_log = [
            f"Episode initialized for {task_name} with {len(self._task.drones)} drones."
        ]
        self._cumulative_reward = 0.0
        self._state = self._build_state(
            episode_id=episode_id or str(uuid4()),
            step_count=0,
        )
        return self._observation(
            reward=0.0,
            done=False,
            reward_breakdown=RewardBreakdown(),
            extra_events=["Reset complete."],
        )

    def step(
        self,
        action: DroneAction,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> DroneObservation:
        del timeout_s, kwargs

        if self._state.step_count >= self._task.max_steps:
            return self._observation(
                reward=0.0,
                done=True,
                reward_breakdown=RewardBreakdown(),
                extra_events=["Episode already terminated by step limit."],
            )

        self._state.step_count += 1
        starting_battery = self._total_battery()
        reward_breakdown, events = self._apply_action(action)
        battery_used = max(0.0, starting_battery - self._total_battery())
        reward_breakdown.total = self._compute_reward(
            reward_breakdown,
            battery_used=battery_used,
        )
        self._cumulative_reward += reward_breakdown.total

        done = self._is_done()
        self._state = self._build_state(
            episode_id=self._state.episode_id,
            step_count=self._state.step_count,
        )
        self._state.cumulative_reward = round(self._cumulative_reward, 4)
        self._state.events = self._event_log[-20:] + events[-8:]
        self._state.grader_score = self._estimate_score(self._state)
        self._event_log.extend(events)

        return self._observation(
            reward=reward_breakdown.total,
            done=done,
            reward_breakdown=reward_breakdown,
            extra_events=events,
        )

    @property
    def state(self) -> DroneState:
        return self._state

    def get_metadata(self) -> EnvironmentMetadata:
        return EnvironmentMetadata(
            name="DroneDeliveryEnvironment",
            description=(
                "Urban last-mile drone logistics with battery, wind, deadlines, "
                "priority packages, and no-fly constraints."
            ),
            version="1.0.0",
        )

    def _apply_command(
        self,
        drone: DroneRuntime,
        command: DroneCommand,
        reward_breakdown: RewardBreakdown,
        events: list[str],
    ) -> None:
        if drone.battery <= 0:
            drone.status = "depleted"
            reward_breakdown.energy_penalty -= 0.3
            events.append(f"{drone.drone_id} is depleted and cannot move.")
            return

        if command.command in MOVE_DELTAS:
            self._move_drone(drone, command, reward_breakdown, events)
            return

        if command.command == CommandType.HOVER:
            self._drain_battery(drone, 0.15)
            drone.status = "hovering"
            reward_breakdown.idle_penalty -= 0.02
            events.append(f"{drone.drone_id} hovered to stabilize in wind.")
            return

        if command.command == CommandType.RECHARGE:
            if drone.position not in set(self._task.charging_stations):
                reward_breakdown.invalid_action_penalty -= 0.2
                self._state.invalid_actions += 1
                drone.last_penalty += 0.2
                events.append(
                    f"{drone.drone_id} attempted recharge away from a charging station."
                )
                return
            before = drone.battery
            drone.battery = min(drone.max_battery, drone.battery + 3.5)
            drone.status = "recharging"
            reward_breakdown.recharge += 0.04 * (drone.battery - before)
            events.append(f"{drone.drone_id} recharged to {drone.battery:.1f}.")
            return

        if command.command == CommandType.PICKUP:
            self._pickup_package(drone, command, reward_breakdown, events)
            return

        if command.command == CommandType.DROP:
            self._drop_package(drone, reward_breakdown, events)
            return

        reward_breakdown.invalid_action_penalty -= 0.15
        self._state.invalid_actions += 1
        events.append(f"{drone.drone_id} issued unsupported command {command.command}.")

    def _apply_action(self, action: DroneAction) -> tuple[RewardBreakdown, list[str]]:
        reward_breakdown = RewardBreakdown()
        events: list[str] = []
        command_by_drone = {command.drone_id: command for command in action.commands}

        for drone in self._task.drones:
            drone.last_penalty = 0.0
            command = command_by_drone.get(drone.drone_id)
            if command is None:
                reward_breakdown.idle_penalty -= 0.05
                drone.status = "waiting"
                events.append(f"{drone.drone_id} received no command and hovered.")
                continue
            self._apply_command(drone, command, reward_breakdown, events)

        self._resolve_collisions(reward_breakdown, events)
        self._advance_package_ages(reward_breakdown, events)
        return reward_breakdown, events

    def _move_drone(
        self,
        drone: DroneRuntime,
        command: DroneCommand,
        reward_breakdown: RewardBreakdown,
        events: list[str],
    ) -> None:
        dx, dy = MOVE_DELTAS[command.command]
        wx, wy, intensity = self._task.wind_field.get(drone.position, (0, 0, 0.0))
        start = drone.position

        target_package = self._resolve_target_package(drone, command.target_package_id)
        distance_before = self._distance_to_goal(drone, target_package)

        proposed = (start[0] + dx + wx, start[1] + dy + wy)
        clamped = (
            max(0, min(self._task.grid_width - 1, proposed[0])),
            max(0, min(self._task.grid_height - 1, proposed[1])),
        )
        if clamped in self._task.no_fly_zones:
            reward_breakdown.nfz_penalty -= 0.6
            self._state.nfz_violations += 1
            drone.last_penalty += 0.6
            drone.status = "blocked_nfz"
            events.append(f"{drone.drone_id} was blocked by a no-fly zone at {clamped}.")
            clamped = start

        drone.position = clamped
        drone.status = "moving"

        battery_cost = 1.0 + intensity + (0.25 if drone.carrying_package_id else 0.0)
        self._drain_battery(drone, battery_cost)
        if drone.battery <= 0:
            self._state.energy_failures += 1
            reward_breakdown.energy_penalty -= 0.8
            drone.status = "depleted"
            events.append(f"{drone.drone_id} depleted its battery after movement.")

        distance_after = self._distance_to_goal(drone, target_package)
        reward_breakdown.progress += self._distance_shaping_reward(
            drone=drone,
            distance_before=distance_before,
            distance_after=distance_after,
        )
        events.append(
            f"{drone.drone_id} moved from {start} to {drone.position} with wind ({wx},{wy})."
        )

    def _pickup_package(
        self,
        drone: DroneRuntime,
        command: DroneCommand,
        reward_breakdown: RewardBreakdown,
        events: list[str],
    ) -> None:
        if drone.carrying_package_id is not None:
            reward_breakdown.invalid_action_penalty -= 0.2
            self._state.invalid_actions += 1
            events.append(f"{drone.drone_id} attempted pickup while already carrying cargo.")
            return

        package = self._resolve_target_package(drone, command.target_package_id)
        if package is None or package.status != "pending" or package.origin != drone.position:
            reward_breakdown.invalid_action_penalty -= 0.2
            self._state.invalid_actions += 1
            events.append(f"{drone.drone_id} failed pickup at {drone.position}.")
            return

        package.status = "in_transit"
        package.assigned_drone_id = drone.drone_id
        package.carrier_drone_id = drone.drone_id
        drone.carrying_package_id = package.package_id
        drone.status = "carrying"
        reward_breakdown.pickup += 0.2 * package.priority_weight
        self._drain_battery(drone, 0.25)
        events.append(f"{drone.drone_id} picked up {package.package_id}.")

    def _drop_package(
        self,
        drone: DroneRuntime,
        reward_breakdown: RewardBreakdown,
        events: list[str],
    ) -> None:
        if drone.carrying_package_id is None:
            reward_breakdown.invalid_action_penalty -= 0.2
            self._state.invalid_actions += 1
            events.append(f"{drone.drone_id} attempted drop without cargo.")
            return

        package = next(
            pkg for pkg in self._task.packages if pkg.package_id == drone.carrying_package_id
        )
        if package.destination != drone.position:
            reward_breakdown.invalid_action_penalty -= 0.25
            self._state.invalid_actions += 1
            events.append(
                f"{drone.drone_id} attempted drop for {package.package_id} at the wrong location."
            )
            return

        package.status = "delivered"
        package.delivered_step = self._state.step_count
        package.lateness = max(0, self._state.step_count - package.deadline_step)
        package.carrier_drone_id = None
        drone.carrying_package_id = None
        drone.status = "idle"

        deadline_factor = max(0.35, 1.0 - 0.08 * package.lateness)
        delivery_reward = 1.2 * package.priority_weight * deadline_factor
        reward_breakdown.delivery += delivery_reward
        if package.lateness > 0:
            penalty = -0.1 * package.lateness * package.priority_weight
            reward_breakdown.deadline_penalty += penalty
            self._state.deadline_misses += 1
        else:
            self._state.deliveries_on_time += 1

        self._state.deliveries_completed += 1
        events.append(
            f"{drone.drone_id} delivered {package.package_id} with lateness {package.lateness}."
        )

    def _resolve_collisions(
        self,
        reward_breakdown: RewardBreakdown,
        events: list[str],
    ) -> None:
        positions: dict[tuple[int, int], list[DroneRuntime]] = {}
        for drone in self._task.drones:
            positions.setdefault(drone.position, []).append(drone)

        for position, drones in positions.items():
            if len(drones) < 2:
                continue
            self._state.collisions += 1
            reward_breakdown.collision_penalty -= 0.7 * len(drones)
            for drone in drones:
                drone.status = "collision"
                drone.last_penalty += 0.7
                self._drain_battery(drone, 0.5)
            ids = ", ".join(drone.drone_id for drone in drones)
            events.append(f"Collision risk at {position}: {ids}.")

    def _advance_package_ages(
        self,
        reward_breakdown: RewardBreakdown,
        events: list[str],
    ) -> None:
        for package in self._task.packages:
            if package.status == "delivered":
                continue
            package.age_steps += 1
            if self._state.step_count > package.deadline_step:
                overdue_steps = self._state.step_count - package.deadline_step
                reward_breakdown.deadline_penalty -= 0.02 * package.priority_weight
                if overdue_steps == 1:
                    events.append(f"{package.package_id} missed its deadline.")

    def _compute_reward(
        self,
        reward_breakdown: RewardBreakdown,
        *,
        battery_used: float,
    ) -> float:
        reward_breakdown.energy_penalty -= self._battery_usage_penalty(battery_used)
        reward_breakdown.time_penalty -= self._time_penalty()

        total_reward = (
            reward_breakdown.progress
            + reward_breakdown.pickup
            + reward_breakdown.delivery
            + reward_breakdown.recharge
            + reward_breakdown.time_penalty
            + reward_breakdown.deadline_penalty
            + reward_breakdown.collision_penalty
            + reward_breakdown.nfz_penalty
            + reward_breakdown.energy_penalty
            + reward_breakdown.invalid_action_penalty
            + reward_breakdown.idle_penalty
        )
        
        # --- NEW: Clamp reward to [0.0, 1.0] to pass Phase 1 Hackathon limits ---
        # We shift it up slightly so idle penalties don't lock it at 0.0
        normalized_reward = max(0.0, min(1.0, total_reward + 0.5))
        
        return round(normalized_reward, 4)

    def _distance_shaping_reward(
        self,
        *,
        drone: DroneRuntime,
        distance_before: int,
        distance_after: int,
    ) -> float:
        progress = max(-2, min(2, distance_before - distance_after))
        carrying_bonus = 0.02 if drone.carrying_package_id else 0.0
        return 0.12 * progress + carrying_bonus * max(progress, 0)

    def _battery_usage_penalty(self, battery_used: float) -> float:
        return 0.03 * battery_used

    def _time_penalty(self) -> float:
        pending_packages = [
            package for package in self._task.packages if package.status != "delivered"
        ]
        if not pending_packages:
            return 0.0

        elapsed_ratio = self._safe_ratio(float(self._state.step_count), float(self._task.max_steps))
        overdue_weight = sum(
            package.priority_weight
            for package in pending_packages
            if self._state.step_count > package.deadline_step
        )
        pending_weight = sum(package.priority_weight for package in pending_packages)
        return 0.01 + 0.015 * elapsed_ratio + 0.01 * pending_weight + 0.02 * overdue_weight

    def _total_battery(self) -> float:
        return sum(drone.battery for drone in self._task.drones)

    @staticmethod
    def _safe_ratio(numerator: float, denominator: float) -> float:
        if denominator <= 0:
            return 0.0
        return max(0.0, min(1.0, numerator / denominator))

    def _estimate_score(self, state: DroneState) -> float:
        profile = TASK_SCORING_PROFILES.get(
            self._task.name,
            TASK_SCORING_PROFILES["task_medium"],
        )
        delivered_total = state.delivered_priority_weight + state.pending_priority_weight
        delivery_score = self._safe_ratio(state.delivered_priority_weight, delivered_total)
        on_time_ratio = self._safe_ratio(
            float(state.deliveries_on_time),
            float(max(1, state.deliveries_completed + state.deadline_misses)),
        )

        safety_penalty = (
            0.08 * state.collisions
            + 0.05 * state.nfz_violations
            + 0.04 * state.energy_failures
            + 0.02 * state.invalid_actions
        )
        safety_score = max(0.0, 1.0 - safety_penalty)
        time_score = max(
            0.0,
            1.0
            - self._safe_ratio(float(state.step_count), float(state.max_steps))
            * profile["time_weight"],
        )

        battery_inventory = sum(drone.battery for drone in state.drones)
        battery_capacity = sum(drone.max_battery for drone in state.drones)
        battery_score = self._safe_ratio(battery_inventory, battery_capacity)

        score = (
            0.5 * delivery_score
            + 0.2 * on_time_ratio
            + 0.15 * safety_score * profile["safety_weight"]
            + 0.1 * battery_score * profile["efficiency_weight"]
            + 0.05 * time_score
        )
        return max(0.0, min(1.0, score))

    def _build_state(
        self,
        *,
        episode_id: Optional[str] = None,
        step_count: Optional[int] = None,
    ) -> DroneState:
        state = DroneState(
            episode_id=episode_id or str(uuid4()),
            step_count=0 if step_count is None else step_count,
            task_name=self._task.name,
            grid_width=self._task.grid_width,
            grid_height=self._task.grid_height,
            depot=Coordinate(x=self._task.depot[0], y=self._task.depot[1]),
            charging_stations=[
                Coordinate(x=station[0], y=station[1])
                for station in self._task.charging_stations
            ],
            no_fly_zones=[
                Coordinate(x=zone[0], y=zone[1]) for zone in sorted(self._task.no_fly_zones)
            ],
            wind_field=[
                WindVector(x=x, y=y, dx=dx, dy=dy, intensity=intensity)
                for (x, y), (dx, dy, intensity) in sorted(self._task.wind_field.items())
            ],
            drones=[self._drone_snapshot(drone) for drone in self._task.drones],
            packages=[self._package_snapshot(package) for package in self._task.packages],
            max_steps=self._task.max_steps,
            cumulative_reward=round(self._cumulative_reward, 4),
            deliveries_completed=self._state.deliveries_completed if hasattr(self, "_state") else 0,
            deliveries_on_time=self._state.deliveries_on_time if hasattr(self, "_state") else 0,
            collisions=self._state.collisions if hasattr(self, "_state") else 0,
            nfz_violations=self._state.nfz_violations if hasattr(self, "_state") else 0,
            energy_failures=self._state.energy_failures if hasattr(self, "_state") else 0,
            invalid_actions=self._state.invalid_actions if hasattr(self, "_state") else 0,
            deadline_misses=self._state.deadline_misses if hasattr(self, "_state") else 0,
            pending_priority_weight=sum(
                package.priority_weight
                for package in self._task.packages
                if package.status != "delivered"
            ),
            delivered_priority_weight=sum(
                package.priority_weight
                for package in self._task.packages
                if package.status == "delivered"
            ),
            task_description=self._task.description,
        )
        state.grader_score = self._estimate_score(state)
        return state

    def _observation(
        self,
        *,
        reward: float,
        done: bool,
        reward_breakdown: RewardBreakdown,
        extra_events: list[str],
    ) -> DroneObservation:
        self._state = self._build_state(
            episode_id=self._state.episode_id,
            step_count=self._state.step_count,
        )
        self._state.grader_score = self._estimate_score(self._state)
        return DroneObservation(
            done=done,
            reward=reward,
            task=TaskDescriptor(
                name=self._task.name,
                description=self._task.description,
                difficulty=self._task.difficulty,
                max_steps=self._task.max_steps,
                target_score=self._task.target_score,
            ),
            grid_width=self._task.grid_width,
            grid_height=self._task.grid_height,
            depot=Coordinate(x=self._task.depot[0], y=self._task.depot[1]),
            charging_stations=[
                Coordinate(x=station[0], y=station[1])
                for station in self._task.charging_stations
            ],
            no_fly_zones=[
                Coordinate(x=zone[0], y=zone[1]) for zone in sorted(self._task.no_fly_zones)
            ],
            drones=[self._drone_snapshot(drone) for drone in self._task.drones],
            packages=[self._package_snapshot(package) for package in self._task.packages],
            wind_field=[
                WindVector(x=x, y=y, dx=dx, dy=dy, intensity=intensity)
                for (x, y), (dx, dy, intensity) in sorted(self._task.wind_field.items())
            ],
            current_step=self._state.step_count,
            max_steps=self._task.max_steps,
            events=(self._event_log + extra_events)[-10:],
            reward_breakdown=reward_breakdown,
            score_estimate=self._state.grader_score,
            metadata={
                "all_delivered": all(
                    package.status == "delivered" for package in self._task.packages
                ),
                "task_name": self._task.name,
            },
        )

    def _drone_snapshot(self, drone: DroneRuntime) -> DroneSnapshot:
        return DroneSnapshot(
            drone_id=drone.drone_id,
            position=Coordinate(x=drone.position[0], y=drone.position[1]),
            battery=round(drone.battery, 3),
            max_battery=drone.max_battery,
            carrying_package_id=drone.carrying_package_id,
            status=drone.status,
            available_commands=self._available_commands(drone),
            last_penalty=round(drone.last_penalty, 3),
        )

    def _package_snapshot(self, package: PackageRuntime) -> PackageSnapshot:
        return PackageSnapshot(
            package_id=package.package_id,
            origin=Coordinate(x=package.origin[0], y=package.origin[1]),
            destination=Coordinate(x=package.destination[0], y=package.destination[1]),
            status=package.status,
            assigned_drone_id=package.assigned_drone_id,
            carrier_drone_id=package.carrier_drone_id,
            priority=package.priority,
            priority_weight=package.priority_weight,
            deadline_step=package.deadline_step,
            age_steps=package.age_steps,
            delivered_step=package.delivered_step,
            lateness=package.lateness,
        )

    def _available_commands(self, drone: DroneRuntime) -> list[CommandType]:
        commands = list(CommandType)
        if drone.position not in set(self._task.charging_stations):
            commands.remove(CommandType.RECHARGE)
        if drone.carrying_package_id is not None:
            commands.remove(CommandType.PICKUP)
        if drone.carrying_package_id is None:
            commands.remove(CommandType.DROP)
        return commands

    def _resolve_target_package(
        self,
        drone: DroneRuntime,
        target_package_id: Optional[str],
    ) -> Optional[PackageRuntime]:
        if target_package_id is not None:
            for package in self._task.packages:
                if package.package_id == target_package_id:
                    return package

        if drone.carrying_package_id is not None:
            return next(
                package
                for package in self._task.packages
                if package.package_id == drone.carrying_package_id
            )

        pending = [package for package in self._task.packages if package.status == "pending"]
        if not pending:
            return None

        return min(
            pending,
            key=lambda package: (
                self._manhattan(drone.position, package.origin),
                package.deadline_step,
                -package.priority_weight,
            ),
        )

    def _distance_to_goal(
        self,
        drone: DroneRuntime,
        package: Optional[PackageRuntime],
    ) -> int:
        if package is None:
            return self._manhattan(drone.position, self._task.depot)
        if package.status == "delivered":
            return 0
        if package.status == "in_transit" and package.carrier_drone_id == drone.drone_id:
            return self._manhattan(drone.position, package.destination)
        return self._manhattan(drone.position, package.origin)

    @staticmethod
    def _manhattan(a: tuple[int, int], b: tuple[int, int]) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    @staticmethod
    def _drain_battery(drone: DroneRuntime, amount: float) -> None:
        drone.battery = max(0.0, drone.battery - amount)

    def _is_done(self) -> bool:
        if all(package.status == "delivered" for package in self._task.packages):
            return True
        if self._state.step_count >= self._task.max_steps:
            return True
        if all(drone.battery <= 0.0 for drone in self._task.drones):
            return True
        return False
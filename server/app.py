"""FastAPI application for the drone delivery environment."""

from __future__ import annotations

from importlib import import_module

try:
    create_app = import_module("openenv.core.env_server.http_server").create_app
except ImportError:
    def create_app(*args: object, **kwargs: object) -> object:
        raise RuntimeError(
            "HTTP app dependencies are unavailable, so the server cannot start."
        )

try:
    from drone_delivery.models import DroneAction, DroneObservation # pyright: ignore[reportMissingImports]
    from .environment import DroneDeliveryEnvironment
except ImportError:
    from models import DroneAction, DroneObservation
    from server.environment import DroneDeliveryEnvironment

app = create_app(
    DroneDeliveryEnvironment,
    DroneAction,
    DroneObservation,
    env_name="drone_delivery",
    max_concurrent_envs=16,
)


def main(host: str = "0.0.0.0", port: int = 8000) -> None:
    import uvicorn # pyright: ignore[reportMissingImports]
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info",
        access_log=True,
    )


if __name__ == "__main__":
    main()
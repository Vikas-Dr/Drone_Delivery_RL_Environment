---
title: Drone Delivery OpenEnv
emoji: 🚁
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
base_path: /web
---

# Drone Delivery OpenEnv

Urban last-mile drone delivery environment for OpenEnv...# Drone Delivery OpenEnv

Urban last-mile drone delivery environment for OpenEnv. The agent controls a fleet of drones on a 2D city grid with:

- wind drift and wind-linked battery drain
- no-fly zones and collision penalties
- package pickup/drop logistics
- battery recharge constraints
- priority packages with deadlines
- shaped reward based on distance progress
- three graded tasks for easy, medium, and hard training

## Files

```text
.
├── __init__.py
├── client.py
├── inference.py
├── models.py
├── openenv.yaml
├── pyproject.toml
├── requirements.txt
├── Dockerfile
└── server
    ├── __init__.py
    ├── app.py
    ├── environment.py
    ├── requirements.txt
    └── Dockerfile
```

## Environment API

The environment follows the OpenEnv contract:

- `reset(task="task_easy" | "task_medium" | "task_hard")`
- `step(action: DroneAction)`
- `state -> DroneState`

The FastAPI server exposes:

- `POST /reset`
- `POST /step`
- `GET /state`
- `GET /health`
- `WS /ws`
- additional OpenEnv metadata/schema endpoints

Raw HTTP note:

- `POST /step` expects `{"action": <DroneAction>}`
- `GET /state` returns an OpenEnv wrapper with the typed `DroneState` payload
- the Python client in [`client.py`](/Users/viki/Scaler_Project/client.py) handles these wrappers automatically

## Reward Design

Each step combines:

- positive shaping for reducing Manhattan distance to the active pickup/delivery goal
- pickup bonuses
- larger delivery rewards scaled by package priority and deadline performance
- penalties for collisions, no-fly zone attempts, invalid actions, idle time, battery usage, and battery failures
- time pressure penalties that increase with elapsed steps and overdue packages

The environment also maintains an internal score estimate in `[0.0, 1.0]` based on delivery completion, on-time performance, safety, and efficiency.

## Tasks

- `task_easy`: 2 drones, 3 packages, light wind, narrow NFZ lane
- `task_medium`: 3 drones, 4 packages, denser wind/NFZ routing
- `task_hard`: 4 drones, 6 packages, stronger crosswinds and tighter deadlines

## Local Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the API:

```bash
uvicorn server.app:app --host 0.0.0.0 --port 8000
```

Validate the environment:

```bash
openenv validate .
```

## Python Client

```python
from client import DroneDeliveryEnv
from models import CommandType, DroneAction, DroneCommand

env = DroneDeliveryEnv(base_url="http://localhost:8000")
obs = env.reset(task="task_easy").observation
result = env.step(
    DroneAction(
        commands=[
            DroneCommand(
                drone_id="drone_alpha",
                command=CommandType.MOVE_EAST,
                target_package_id="pkg_A",
            )
        ]
    )
)
print(result.observation.score_estimate)
env.close()
```

## LLM Baseline

`inference.py` uses the OpenAI Python client with an OpenAI-compatible endpoint and prints:

- `[START]` for each episode
- `[STEP]` for every action decision
- `[END]` when a task finishes

Required environment variables:

- `API_BASE_URL`
- `MODEL_NAME`
- `HF_TOKEN`

Example:

```bash
export API_BASE_URL="https://router.huggingface.co/v1"
export MODEL_NAME="openai/gpt-4.1-mini"
export HF_TOKEN="hf_xxx"
python inference.py --task all --env-base-url http://localhost:8000
```

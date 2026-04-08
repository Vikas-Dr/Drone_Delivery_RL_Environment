
Build a complete OpenEnv RL environment for Drone Delivery Logistics.

Domain: Urban last-mile drone delivery on a 2D city grid.
Agent manages: battery, wind, no-fly zones, priority packages, multi-drone fleet.

Follow OpenEnv spec exactly:
- 3 methods: reset() / step(action) / state
- Typed Pydantic models: DroneAction, DroneObservation, DroneState
- FastAPI server with /reset /step /state /ws /health endpoints
- 3 tasks: task_easy, task_medium, task_hard with internal score estimate → float [0.0–1.0]
- Partial progress rewards (distance shaping, not just 0/1)
- inference.py in root using OpenAI client with [START]/[STEP]/[END] logs
- openenv.yaml manifest, Dockerfile (python:3.11-slim, port 8000)
- Runs on 2 vCPU / 8GB RAM, completes inference in <20 min

File structure:
  models.py, client.py, inference.py, openenv.yaml, Dockerfile,
  requirements.txt, README.md, server/__init__.py, server/environment.py,
  server/app.py

Env vars required: API_BASE_URL, MODEL_NAME, HF_TOKEN

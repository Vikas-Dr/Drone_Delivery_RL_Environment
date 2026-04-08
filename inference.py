import asyncio
import os
import textwrap
import json
from typing import List, Optional

from openai import OpenAI

# Importing drone specific models/client
from client import DroneDeliveryEnv
from models import (
    DroneAction,
    DroneObservation,
    compact_observation_payload,
    LLMDecision,
    DroneCommand,  
    CommandType
)

# --- Environment Configuration (MANDATORY VARIABLES) ---
API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME = os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-72B-Instruct"
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
LOCAL_IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME") # For from_docker_image()

# --- Task Configuration ---
TASK_NAME = os.getenv("MY_ENV_V4_TASK", "task_easy")
BENCHMARK = os.getenv("MY_ENV_V4_BENCHMARK", "drone_delivery_v1")
MAX_STEPS = 10
TEMPERATURE = 0.1
SUCCESS_SCORE_THRESHOLD = 0.1 

SYSTEM_PROMPT = textwrap.dedent(
    """
    You are a fleet planner for a drone delivery environment.
    Output strict JSON with keys:
    - rationale: short string
    - commands: array of objects with drone_id, command, target_package_id
    
    Rules:
    - Respect battery levels and no-fly zones.
    - Commands: MOVE_NORTH, MOVE_SOUTH, MOVE_EAST, MOVE_WEST, HOVER, PICKUP, DROP, RECHARGE.
    """
).strip()

# --- Logging Helpers (EXACT STDOUT FORMAT) ---

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )

def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)

# --- Inference Logic ---

from models import DroneCommand, CommandType # Ensure these are imported at the top!

def get_model_decision(client: OpenAI, observation: DroneObservation) -> DroneAction:
    prompt = json.dumps(compact_observation_payload(observation))
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=TEMPERATURE,
            # Removed response_format as Qwen sometimes ignores it or double-wraps it
        )
        raw_text = completion.choices[0].message.content or ""
        
        # --- NEW: Strip markdown formatting if the LLM includes it ---
        clean_text = raw_text.strip()
        if clean_text.startswith("```"):
            lines = clean_text.splitlines()
            # Join everything except the first (```json) and last (```) lines
            clean_text = "\n".join(lines[1:-1]).strip()
        # -----------------------------------------------------------

        decision = LLMDecision.model_validate_json(clean_text)
        
        if not decision.commands:
            raise ValueError("LLM returned empty commands")
            
        return DroneAction(commands=decision.commands)
        
    except Exception as exc:
        print(f"\n[DEBUG] LLM Failed! Error: {exc}")
        
        # Fallback: Create a safe HOVER command for the first drone
        fallback_drone_id = observation.drones[0].drone_id if observation.drones else "drone_0"
        
        return DroneAction(
            commands=[
                DroneCommand(
                    drone_id=fallback_drone_id,
                    command=CommandType.HOVER
                )
            ]
        )

async def main() -> None:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    # Initialize environment using the mandatory method
    # Note: Ensure DroneDeliveryEnv supports this or adjust to your client initialization
    env = DroneDeliveryEnv(base_url=os.getenv("ENV_BASE_URL", "http://localhost:8000"))

    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=TASK_NAME, env=BENCHMARK, model=MODEL_NAME)

    try:
        # Reset environment
        result = env.reset(task=TASK_NAME)
        obs = result.observation

        for step in range(1, MAX_STEPS + 1):
            if obs.done:
                break

            # Get action from LLM
            action_obj = get_model_decision(client, obs)
            
            # Execute step
            result = env.step(action_obj)
            obs = result.observation

            reward = result.reward or 0.0
            done = obs.done
            error = None # Update if your environment returns specific error strings

            rewards.append(reward)
            steps_taken = step
            
            # Action string for logs: summarized
            action_summary = f"commands_count={len(action_obj.commands)}"
            log_step(step=step, action=action_summary, reward=reward, done=done, error=error)

            if done:
                break

        # Final scoring logic based on environment state
        state = env.state()
        score = state.grader_score # Assuming grader_score is in [0, 1]
        success = score >= SUCCESS_SCORE_THRESHOLD

    finally:
        try:
            if hasattr(env, 'close'):
                env.close()
        except Exception as e:
            print(f"[DEBUG] env.close() error: {e}", flush=True)
        
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

if __name__ == "__main__":
    asyncio.run(main())
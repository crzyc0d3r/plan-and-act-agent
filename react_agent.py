"""ReAct baseline: one loop, one ever-growing context.

Every turn the FULL trace so far (task, every thought, every action, every
observation) is handed back to the policy. Nothing is ever pruned, so old
wrong turns keep competing with the objective for attention; the mock policy
models this by raising its slip probability with trace length.
"""
from __future__ import annotations

from agent_core import ReactBackend
from miniweb import EpisodeResult, MiniWebEnv


def run_react_episode(env: MiniWebEnv, policy: ReactBackend) -> EpisodeResult:
    """Run a single ReAct episode; returns success flag and steps used."""
    obs = env.reset()
    trace: list[str] = [f"Task: {env.task.instruction}", f"Observation: {obs}"]
    while True:
        thought, action = policy.next_action(env.task, trace)
        trace.append(f"Thought: {thought}")
        trace.append(f"Action: {action}")
        result = env.step(action)
        # The new observation is appended and stays in context forever.
        trace.append(f"Observation: {result.observation}")
        if result.done:
            return EpisodeResult(result.success, env.steps_taken)

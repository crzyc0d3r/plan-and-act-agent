"""Plan-and-Act harness: a planner writes steps, an executor grounds them.

Three modes, selected by which planner is passed in and the replan flag:

    naive-planner    NaivePlanner,  replan=False
    static-planner   GoodPlanner,   replan=False
    replan           Replanner,     replan=True (replan after EVERY action)

The executor's context is rebuilt from scratch every turn as an ExecContext:
the plan, the current step index, the CURRENT page, and the last two actions.
Old observations are dropped, so execution context stays bounded instead of
growing like a ReAct trace.
"""
from __future__ import annotations

from agent_core import (ExecContext, ExecutorBackend, PlannerBackend,
                        expectation_met, parse_observation)
from miniweb import Action, EpisodeResult, MiniWebEnv


def run_plan_act_episode(env: MiniWebEnv, planner: PlannerBackend,
                         executor: ExecutorBackend, replan: bool) -> EpisodeResult:
    """Run one planner/executor episode; returns success flag and steps used."""
    obs = env.reset()
    plan = planner.initial_plan(env.task, obs)
    step_idx = 0
    recent: list[str] = []
    while True:
        if step_idx >= len(plan):
            # Plan exhausted without an explicit finish: wrap up with whatever
            # code is visible on the current page, else concede.
            parsed = parse_observation(obs)
            result = env.step(Action("finish", parsed.code or "unknown"))
            return EpisodeResult(result.success, env.steps_taken)
        ctx = ExecContext(env.task, plan, step_idx, obs, recent[-2:])
        decision = executor.next_action(ctx)
        result = env.step(decision.action)
        recent.append(str(decision.action))
        obs = result.observation           # previous observation is discarded
        if result.done:
            return EpisodeResult(result.success, env.steps_taken)
        parsed = parse_observation(obs)
        if expectation_met(decision.expect, plan[step_idx], parsed):
            step_idx += 1                  # the current step is complete
        if replan:
            plan = planner.replan(env.task, plan, step_idx, obs)
            step_idx = min(step_idx, len(plan))

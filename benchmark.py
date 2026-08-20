"""Benchmark ReAct against Plan-and-Act variants on MiniWeb.

Runs N seeded episodes per configuration. Every configuration sees the SAME
environments (same seed stream), so differences come only from the agent
architecture. Prints a success table and writes results/results.json.

Usage:
    python benchmark.py --episodes 300 --seed 0
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from miniweb import DEFAULT_BUDGET, EpisodeResult, MiniWebEnv, stable_seed
from plan_and_act import run_plan_act_episode
from policies import GoodPlanner, GroundedExecutor, NaivePlanner, ReactPolicy, Replanner
from react_agent import run_react_episode

# Expected qualitative ordering, worst to best (mirrors the paper's ablation).
CONFIGS = ("naive-planner", "react", "static-planner", "replan")


def run_episode(config: str, env: MiniWebEnv, rng: random.Random) -> EpisodeResult:
    """Run one episode of the given configuration on a fresh environment."""
    if config == "react":
        return run_react_episode(env, ReactPolicy(rng))
    executor = GroundedExecutor(rng)
    if config == "naive-planner":
        return run_plan_act_episode(env, NaivePlanner(), executor, replan=False)
    if config == "static-planner":
        return run_plan_act_episode(env, GoodPlanner(), executor, replan=False)
    return run_plan_act_episode(env, Replanner(rng), executor, replan=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="MiniWeb agent benchmark")
    parser.add_argument("--episodes", type=int, default=300, help="episodes per configuration")
    parser.add_argument("--seed", type=int, default=0, help="master seed")
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET, help="step budget per episode")
    args = parser.parse_args()

    stats = {c: {"successes": 0, "steps": 0, "by_kind": {}} for c in CONFIGS}
    for i in range(args.episodes):
        env_seed = stable_seed(args.seed, i, "env")
        for config in CONFIGS:
            env = MiniWebEnv(env_seed, budget=args.budget)
            rng = random.Random(stable_seed(args.seed, i, config))
            result = run_episode(config, env, rng)
            s = stats[config]
            s["successes"] += int(result.success)
            s["steps"] += result.steps
            wins, total = s["by_kind"].get(env.task.kind, (0, 0))
            s["by_kind"][env.task.kind] = (wins + int(result.success), total + 1)

    n = args.episodes
    rates = {c: stats[c]["successes"] / n for c in CONFIGS}
    print(f"\nMiniWeb benchmark | episodes={n} seed={args.seed} budget={args.budget}\n")
    print(f"{'configuration':<16} {'success':>9} {'avg steps':>10}")
    print("-" * 37)
    for c in CONFIGS:
        print(f"{c:<16} {rates[c] * 100:>8.1f}% {stats[c]['steps'] / n:>10.2f}")
    print("-" * 37)
    ordered = all(rates[CONFIGS[i]] < rates[CONFIGS[i + 1]] for i in range(len(CONFIGS) - 1))
    print("expected ordering naive-planner < react < static-planner < replan:",
          "HOLDS" if ordered else "VIOLATED")

    payload = {
        "episodes": n, "seed": args.seed, "budget": args.budget, "ordering_holds": ordered,
        "results": {c: {"success_rate": round(rates[c], 4),
                        "successes": stats[c]["successes"],
                        "avg_steps": round(stats[c]["steps"] / n, 2),
                        "by_task_kind": {k: {"successes": v[0], "episodes": v[1]}
                                         for k, v in sorted(stats[c]["by_kind"].items())}}
                    for c in CONFIGS},
    }
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "results.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()

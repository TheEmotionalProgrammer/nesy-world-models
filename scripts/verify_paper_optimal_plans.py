#!/usr/bin/env python3
"""Verify the optimal plan lengths in `scripts/scenarios.py`.

Examples:

    python scripts/verify_paper_optimal_plans.py
    python scripts/verify_paper_optimal_plans.py --env minigrid-small sokoban --difficulty hard
    python scripts/verify_paper_optimal_plans.py --challenges alternative

MiniWorld needs OpenGL, as in the experiments.
"""

import argparse
import heapq
import itertools
import math
import multiprocessing
import pathlib
import sys

import numpy as np
from hydra import compose, initialize_config_dir

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs import make_env
from evaluation.perfect_models.minigrid_simulator import PerfectMiniGridModel
from evaluation.perfect_models.miniworld_simulator import PerfectMiniWorldModel
from evaluation.perfect_models.sokoban_simulator import PerfectSokobanModel
from scripts.run_perfect_mcts import CHALLENGES, DIFFICULTIES, ENVS, scenario_overrides, select_scenarios

MODELS = {"minigrid": PerfectMiniGridModel, "miniworld": PerfectMiniWorldModel, "sokoban": PerfectSokobanModel}
MOVES = ("turn_left", "turn_right", "forward")
ACTIONS = {
    "minigrid": MOVES,
    "miniworld": MOVES,
    "sokoban": (
        "noop",
        *(f"push_{direction}" for direction in ("up", "down", "left", "right")),
        *(f"move_{direction}" for direction in ("up", "down", "left", "right")),
    ),
}
MAX_STEPS = 100


def state_key(model, state):
    """Identify equal states. MiniWorld positions are rounded, to merge floating-point duplicates."""
    if not isinstance(model, PerfectMiniWorldModel):
        return state
    heading = round(state.heading / model.turn_step) % round(2 * math.pi / model.turn_step)
    return round(state.x, 9), round(state.z, 9), heading, state.terminal


def min_steps_left(model, state):
    """A lower bound on the steps to the goal, so that A* still finds a shortest plan.

    In MiniWorld: the forward steps needed without walls or turns. Elsewhere 0, which gives
    a breadth-first search."""
    if not isinstance(model, PerfectMiniWorldModel):
        return 0
    distance = max(abs(state.x - model.goal_pos[0]), abs(state.z - model.goal_pos[1])) - model.goal_threshold
    return max(0, math.ceil(distance / model.forward_step - 1e-12))


def shortest_plan(model):
    """A* search. Returns the actions of a shortest plan."""
    start = model.initial_state()
    start_key = state_key(model, start)
    order = itertools.count()  # first in, first out among equal priorities
    queue = [(min_steps_left(model, start), next(order), 0, start_key, start)]
    costs = {start_key: 0}
    parents = {}
    while queue:
        _, _, cost, key, state = heapq.heappop(queue)
        if cost > costs[key]:
            continue  # reached with fewer steps in the meantime
        if model.is_terminal(state):
            plan = []
            while key != start_key:
                key, action = parents[key]
                plan.append(action)
            return plan[::-1]
        if cost == MAX_STEPS:
            continue
        for action in range(model.act_dim):
            _, next_state = model.transition(state, action)
            next_key = state_key(model, next_state)
            if cost + 1 < costs.get(next_key, math.inf):
                costs[next_key] = cost + 1
                parents[next_key] = key, action
                priority = cost + 1 + min_steps_left(model, next_state)
                heapq.heappush(queue, (priority, next(order), cost + 1, next_key, next_state))
    raise RuntimeError(f"No plan of at most {MAX_STEPS} steps exists.")


def replay_solves(env, plan):
    """Whether the plan solves the real environment, exactly at its last action."""
    env.reset()
    for i, action in enumerate(plan):
        one_hot = np.zeros(env.action_space.shape, dtype=np.float32)
        one_hot[action] = 1.0
        obs, _, done, _ = env.step(one_hot)
        if done:
            return i == len(plan) - 1 and float(obs["log_success"]) > 0
    return False


def solve(scenario):
    """Returns a shortest plan and whether it solves the real environment."""
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base=None):
        config = compose(
            config_name=f"eval/eval_perfect_mcts_{scenario.domain}",
            overrides=[*scenario_overrides(scenario), "env.random_start=false"],
        )
    env = make_env(config.env, 0)
    try:
        env.reset()
        plan = shortest_plan(MODELS[scenario.domain](env))
        return plan, replay_solves(env, plan)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--challenges", choices=tuple(CHALLENGES), default="main")
    parser.add_argument("--env", nargs="+", choices=ENVS, help="Default: all environments.")
    parser.add_argument("--difficulty", nargs="+", choices=DIFFICULTIES, help="Default: all.")
    args = parser.parse_args()

    scenarios = select_scenarios(args.challenges, args.env, args.difficulty)
    failed = []
    with multiprocessing.get_context("spawn").Pool(processes=4, maxtasksperchild=1) as pool:
        for scenario, (plan, solved) in zip(scenarios, pool.imap(solve, scenarios)):
            correct = solved and len(plan) == scenario.optimal_length
            if not correct:
                failed.append(scenario.key)
            print(
                f"{'PASS' if correct else 'FAIL'}  {scenario.key}: shortest plan {len(plan)}, "
                f"listed {scenario.optimal_length}{'' if solved else ', replay did not solve the environment'}"
            )
            print("      " + " ".join(ACTIONS[scenario.domain][action] for action in plan), flush=True)
    if failed:
        raise SystemExit(f"Failed: {', '.join(failed)}")
    print(f"Verified the optimal plan lengths of {len(scenarios)} challenges.")


if __name__ == "__main__":
    main()

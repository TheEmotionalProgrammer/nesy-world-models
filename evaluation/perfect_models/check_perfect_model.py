"""Check that a perfect simulator matches the real environment.

Choose the environment with ``--config-name eval/eval_perfect_mcts_<domain>``.
"""

import math
import pathlib
import sys
from dataclasses import replace

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import hydra
import numpy as np

import utils.tools as tools
from envs import make_env
from evaluation.perfect_models.miniworld_simulator import MiniWorldState
from evaluation.perfect_models.plan_perfect_mcts import MODELS, domain_of, one_hot_action


def states_match(state, other, tolerance):
    """Compare positions and directions; terminal flags are compared separately."""
    if isinstance(state, MiniWorldState):
        turn = abs(state.heading - other.heading)
        turn = min(turn, 2.0 * math.pi - turn)
        return max(abs(state.x - other.x), abs(state.z - other.z), turn) <= tolerance
    return replace(state, terminal=False) == replace(other, terminal=False)


@hydra.main(
    version_base=None,
    config_path=str(PROJECT_ROOT / "configs"),
    config_name="eval/eval_perfect_mcts_minigrid",
)
def main(config):
    check = config.consistency_check
    tolerance = float(check.get("tolerance", 0.0))
    tools.set_seed_everywhere(config.seed)
    env = make_env(config.env, 0)
    env.reset()
    model = MODELS[domain_of(config)](env)
    state = model.initial_state()

    if check.action_sequence is None:
        actions = np.random.default_rng(check.action_seed).integers(0, model.act_dim, check.steps)
    else:
        actions = [int(action) for action in str(check.action_sequence).split(",")]

    mismatches = 0
    for step, action in enumerate(actions, start=1):
        reward, state = model.transition(state, action)
        obs, env_reward, done, _ = env.step(one_hot_action(env, action))
        env_state = replace(model.initial_state(), terminal=bool(obs.get("is_terminal", done)))
        match = (
            states_match(state, env_state, tolerance)
            and state.terminal == env_state.terminal
            and abs(float(reward) - float(env_reward)) <= tolerance
        )
        mismatches += not match
        print(
            f"step={step:03d} action=a{action} match={int(match)}\n"
            f"  simulator:   {state} reward={float(reward):.6f}\n"
            f"  environment: {env_state} reward={float(env_reward):.6f}"
        )
        if done or state.terminal:
            break
    env.close()

    if mismatches:
        raise SystemExit(f"Found {mismatches} mismatches.")
    print("Perfect-model transition check passed.")


if __name__ == "__main__":
    main()

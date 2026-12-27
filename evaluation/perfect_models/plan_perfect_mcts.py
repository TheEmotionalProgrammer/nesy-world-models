"""Plan with MCTS in the perfect simulator of an environment.

Choose the environment with ``--config-name eval/eval_perfect_mcts_<domain>``, where
the domain is minigrid, miniworld, or sokoban. ``scripts/run_perfect_mcts.py`` runs
this script on the test-time challenges of the paper.
"""

import pathlib
import sys

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import hydra
import numpy as np

import utils.tools as tools
from envs import make_env
from evaluation.common import (
    episode_gif_dir,
    format_root_stats,
    planning_frame,
    save_gif,
    slugify,
    write_rows_csv,
)
from evaluation.perfect_models.minigrid_simulator import PerfectMiniGridModel
from evaluation.perfect_models.miniworld_simulator import PerfectMiniWorldModel
from evaluation.perfect_models.perfect_mcts import PerfectModelMCTS
from evaluation.perfect_models.sokoban_simulator import PerfectSokobanModel

MODELS = {
    "minigrid": PerfectMiniGridModel,
    "miniworld": PerfectMiniWorldModel,
    "sokoban": PerfectSokobanModel,
}


def domain_of(config):
    return str(config.env.task).split("_", 1)[0]


def result_paths(config):
    """Paths of the summary CSV and of the CSV with one row per episode."""
    parts = [
        slugify(config.env.task),
        *MODELS[domain_of(config)].file_name_parts(config.env),
        f"sims-{config.planner.num_simulations}",
        "perfect-mcts",
    ]
    root = pathlib.Path(config.output.root).expanduser()
    name = "__".join(parts)
    return root / f"{name}.csv", root / f"{name}__episodes.csv"


def one_hot_action(env, action_index):
    action = np.zeros(env.action_space.shape, dtype=np.float32)
    action[action_index] = 1.0
    return action


def run_episode(config, env, obs, planner, episode):
    """Plan until the episode ends. Returns the return, length, success, and frames."""
    model = planner.model
    frames = [planning_frame(config, obs, env)]
    episode_return = 0.0
    if model.initial_state().terminal:
        return episode_return, 0, 1.0, frames

    for step in range(1, config.max_steps + 1):
        # The model reads the current state of the real environment.
        state = model.initial_state()
        action_index, stats = planner.plan(state)
        obs, reward, done, _ = env.step(one_hot_action(env, action_index))
        episode_return += float(reward)
        frames.append(planning_frame(config, obs, env))
        print(
            f"Episode {episode} step {step}: {state} chosen_action=a{action_index} "
            f"root=[{format_root_stats(stats)}] reward={float(reward):.3f} done={int(done)}",
            flush=True,
        )
        if done:
            return episode_return, step, float(obs.get("log_success", 0.0)), frames
    return episode_return, config.max_steps, 0.0, frames


@hydra.main(
    version_base=None,
    config_path=str(PROJECT_ROOT / "configs"),
    config_name="eval/eval_perfect_mcts_minigrid",
)
def main(config):
    if config.max_steps is None:
        config.max_steps = int(config.env.time_limit)
    tools.set_seed_everywhere(config.seed)
    if config.deterministic_run:
        tools.enable_deterministic_run()

    domain = domain_of(config)
    env = make_env(config.env, 0)
    planner = None
    rows = []
    for episode in range(config.episodes):
        obs = env.reset()
        model = MODELS[domain](env)
        if planner is None:
            planner = PerfectModelMCTS(model, config.planner)
        else:
            # Keep one planner, so that its random number generator advances
            # across episodes instead of repeating the same search.
            planner.model = model
        start_state = model.initial_state()
        episode_return, length, success, frames = run_episode(config, env, obs, planner, episode)
        print(f"Episode {episode}: return={episode_return:.3f} length={length} success={int(success)}")
        rows.append(
            {
                "seed": config.seed,
                "task": config.env.task,
                "episode_index": episode,
                "env_return": episode_return,
                "length": length,
                "success": success,
                **model.settings(config.env),
                **model.start_settings(start_state),
            }
        )
        if config.render and config.save_episode_gifs:
            gif_dir = episode_gif_dir(PROJECT_ROOT, config, f"perfect_mcts_{domain}_eval_episodes")
            save_gif(frames, gif_dir / f"episode_{episode:03d}.gif", config.fps)

    returns, lengths, successes = (
        [row[key] for row in rows] for key in ("env_return", "length", "success")
    )
    summary = {
        "seed": config.seed,
        "task": config.env.task,
        "episodes": config.episodes,
        "num_simulations": config.planner.num_simulations,
        "horizon": config.planner.horizon,
        "rollout_depth": config.planner.rollout_depth,
        "discount": config.planner.discount,
        **model.settings(config.env),
        "mean_env_return": np.mean(returns),
        "std_env_return": np.std(returns),
        "mean_length": np.mean(lengths),
        "std_length": np.std(lengths),
        "success_rate": np.mean(successes),
    }
    print(f"success_rate={summary['success_rate']:.3f} mean_length={summary['mean_length']:.2f}")
    summary_csv, episodes_csv = result_paths(config)
    write_rows_csv(summary_csv, [summary])
    write_rows_csv(episodes_csv, rows)
    print(f"Wrote {summary_csv}")
    print(f"Wrote {episodes_csv}")
    env.close()


if __name__ == "__main__":
    main()

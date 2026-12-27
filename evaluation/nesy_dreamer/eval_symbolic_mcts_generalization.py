"""Plan with MCTS using trained NeSy-WMs, on test-time challenges that differ from training.

Every layout in the config is evaluated with the given checkpoint and with the
checkpoints of the other training seeds of the same run.
"""

import hashlib
import pathlib
import re
import sys
import time

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import hydra
import numpy as np
from omegaconf import OmegaConf, open_dict

import utils.tools as tools
from envs import make_env
from evaluation.common import (
    batch_obs,
    format_coord,
    format_pos,
    format_pos_list,
    format_root_stats,
    slugify,
    unwrap_env,
    write_rows_csv,
)
from evaluation.nesy_dreamer.nesy_planner_common import (
    load_checkpoint_eval_config,
    predicted_root_state,
)
from nesy.nesy_dreamer import build_nesy_dreamer
from nesy.planning import RewardOnlyMCTS

CHECKPOINT_RE = re.compile(
    r"^(?P<run>.+)-sd(?P<seed>\d+)(?P<variant>[^_]*)_(?P<phase>exploration|task1|task2)$"
)


def domain_of(env_config):
    return str(env_config.task).split("_", 1)[0]


# Checkpoints


def run_name(checkpoint_path):
    """Name of the training run, without the seed."""
    match = CHECKPOINT_RE.match(checkpoint_path.stem)
    return match["run"] + match["variant"] if match else checkpoint_path.stem


def find_seed_checkpoints(checkpoint_path):
    """The checkpoints of all training seeds of the same run, sorted by seed."""
    match = CHECKPOINT_RE.match(checkpoint_path.stem)
    if not match:
        return [checkpoint_path]
    found = []
    for path in checkpoint_path.parent.parent.glob("*/*.pt"):
        other = CHECKPOINT_RE.match(path.stem)
        if other and all(other[key] == match[key] for key in ("run", "variant", "phase")):
            found.append((int(other["seed"]), path))
    return [path for _, path in sorted(found)] or [checkpoint_path]


# Challenges


def build_reward_spec(config, layout, domain):
    """The reward of the challenge: its goal and the values in reward_override."""
    spec = {}
    if layout.get("goal_pos") is not None:
        number = float if domain == "miniworld" else int
        spec["goal_pos"] = tuple(number(v) for v in layout.goal_pos)
    if layout.get("goal_positions") is not None:
        spec["goal_positions"] = tuple(tuple(int(v) for v in pos) for pos in layout.goal_positions)
    for key, value in config.reward_override.items():
        if value is not None:
            if key == "reward_kind":
                spec["kind"] = str(value)
            else:
                spec[key] = float(value)
    return spec


def load_scenario(config, checkpoint_path, layout):
    """Load a checkpoint and set up its environment for a challenge."""
    checkpoint, scenario = load_checkpoint_eval_config(config, checkpoint_path)
    env_config = scenario.env
    domain = domain_of(env_config)
    reward_spec = build_reward_spec(config, layout, domain)
    with open_dict(scenario):
        scenario.checkpoint = str(checkpoint_path)
        if scenario.max_steps is None:
            scenario.max_steps = int(env_config.time_limit)
        for key, value in layout.items():
            if key != "name" and value is not None:
                env_config[key] = value
        if layout.get("agent_start_pos") is not None or layout.get("player_pos") is not None:
            env_config.random_start = False
        for key, value in config.reward_override.items():
            if value is not None and not (key == "reward_kind" and domain == "miniworld"):
                env_config[key] = value
    return checkpoint, scenario, reward_spec


def result_paths(config, scenario, layout, checkpoint_path):
    """Paths of the summary CSV and of the CSV with one row per episode."""
    env = scenario.env
    domain = domain_of(env)
    parts = [slugify(env.task), f"layout-{slugify(layout.name)}"]
    if domain == "minigrid":
        parts += [f"rooms-{env.room_width}x{env.room_height}", f"door-{env.doorway_width}"]
    elif domain == "miniworld":
        parts += [
            f"room-{format_coord(env.room_size)}",
            f"gap-{format_coord(env.wall_gap)}",
            f"door-{format_coord(env.doorway_size)}",
            f"goalbox-{format_coord(env.goal_box_size)}",
            f"radius-{format_coord(env.agent_radius)}",
        ]
    if domain == "sokoban":
        parts += [
            f"room-{env.room_size[0]}x{env.room_size[1]}",
            "pull-on" if env.allow_pull else "pull-off",
            f"start-{format_pos(env.player_pos)}",
            f"boxes-{format_pos_list(env.box_positions)}",
            f"goals-{format_pos_list(env.goal_positions)}",
        ]
    else:
        parts += [
            f"start-{format_pos(env.agent_start_pos)}",
            f"dir-{env.agent_start_dir}",
            f"goal-{format_pos(env.goal_pos)}",
        ]
    if domain == "miniworld":
        parts += [f"fs-{format_coord(env.forward_step)}", f"ts-{format_coord(env.turn_step)}"]
    parts.append(f"sims-{config.planner.num_simulations}")

    run = run_name(checkpoint_path)
    if "partial" in run.lower():
        parts.append("partial")
    elif "sup-off" in run.lower():
        parts.append("supoff")
    parts += [f"model-{hashlib.sha256(run.encode()).hexdigest()[:10]}", "default"]

    folder = pathlib.Path(config.output.root).expanduser() / domain
    name = "__".join(parts)
    return folder / f"{name}.csv", folder / f"{name}__episodes.csv"


# Evaluation


def build_agent(checkpoint, scenario, env, reward_spec):
    agent = build_nesy_dreamer(
        scenario.model, scenario.env, env.observation_space, env.action_space
    ).to(scenario.device)
    agent.load_state_dict(checkpoint["agent_state_dict"])
    agent.clone_and_freeze()
    agent.eval()
    if reward_spec:
        agent.symbolic_model.set_reward_spec(
            reward_spec=reward_spec,
            goal_pos=reward_spec.get("goal_pos"),
            goal_symbolic_pos=reward_spec.get("goal_positions"),
        )
        agent.clone_and_freeze()
    return agent


def true_state(env, domain):
    """The state of the real environment, only used for printing."""
    env = unwrap_env(env)
    if domain == "sokoban":
        return f"agent={env._env.unwrapped.player_position.tolist()} boxes={env._current_box_pos().tolist()}"
    if domain == "miniworld":
        return f"agent={env._continuous_agent_position().tolist()}"
    return f"agent={[int(v) for v in env._current_agent_pos()]}"


def run_episode(scenario, env, agent, planner, reward_spec):
    """Plan until the episode ends. Returns the results of the episode."""
    domain = domain_of(scenario.env)
    deterministic = bool(
        scenario.planner.deterministic_root_posterior and scenario.planner.deterministic_model
    )
    start_time = time.perf_counter()
    obs = env.reset()
    state = agent.get_initial_state(1)
    test_return = env_return = success = 0.0

    for step in range(1, scenario.max_steps + 1):
        state = agent.observe(batch_obs(obs, agent.device), state, deterministic=deterministic)
        prediction = predicted_root_state(agent, state)
        action_index, stats = planner.plan(state)
        action = agent.one_hot_action(action_index)
        state["prev_action"] = action
        obs, env_reward, done, _ = env.step(action.squeeze(0).detach().cpu().numpy())
        print(
            f"    step {step}: {prediction} chosen_action=a{action_index} "
            f"root=[{format_root_stats(stats)}] next true state: {true_state(env, domain)}",
            flush=True,
        )

        test_reward = agent.reward_from_observation(
            batch_obs(obs, agent.device), reward_spec=reward_spec
        ).item()
        env_return += float(env_reward)
        test_return += test_reward
        if done or (scenario.planner.stop_on_test_reward and test_reward > 0.0):
            success = float(obs.get("log_success", test_reward > 0.0))
            break

    return {
        "test_return": test_return,
        "env_return": env_return,
        "length": step,
        "success": success,
        "episode_time_seconds": time.perf_counter() - start_time,
    }


def evaluate_checkpoint(config, checkpoint_path, layout):
    """Returns the summary, the episode results, and the config that was used."""
    checkpoint, scenario, reward_spec = load_scenario(config, checkpoint_path, layout)
    env = make_env(scenario.env, 0)
    agent = build_agent(checkpoint, scenario, env, reward_spec)
    reward_spec = agent.symbolic_model.active_reward_spec()
    planner = RewardOnlyMCTS(agent, scenario.planner, reward_spec=reward_spec)

    run_info = {
        "training_seed": int(checkpoint["config"]["seed"]),
        "checkpoint": str(checkpoint_path),
    }
    with open_dict(scenario):
        scenario.evaluation_run = OmegaConf.create(
            {**run_info, "layout": layout.name, "resolved_reward_spec": reward_spec}
        )

    episodes = []
    for index in range(scenario.episodes):
        print(f"  Episode {index + 1}/{scenario.episodes}", flush=True)
        result = run_episode(scenario, env, agent, planner, reward_spec)
        print(
            f"  Episode {index + 1}: test_return={result['test_return']:.1f} "
            f"length={result['length']} success={int(result['success'])} "
            f"time={result['episode_time_seconds']:.1f}s",
            flush=True,
        )
        episodes.append({**run_info, "episode_index": index, **result})
    env.close()

    def values(key):
        return [episode[key] for episode in episodes]

    summary = {
        **run_info,
        "episodes": scenario.episodes,
        "mean_test_return": np.mean(values("test_return")),
        "std_test_return": np.std(values("test_return")),
        "mean_env_return": np.mean(values("env_return")),
        "std_env_return": np.std(values("env_return")),
        "mean_length": np.mean(values("length")),
        "std_length": np.std(values("length")),
        "success_rate": np.mean(values("success")),
        "mean_episode_time_seconds": np.mean(values("episode_time_seconds")),
        "std_episode_time_seconds": np.std(values("episode_time_seconds")),
        "total_evaluation_time_seconds": np.sum(values("episode_time_seconds")),
    }
    return summary, episodes, scenario


@hydra.main(
    version_base=None,
    config_path=str(PROJECT_ROOT / "configs"),
    config_name="eval/eval_symbolic_mcts_generalization_miniworld",
)
def main(config):
    tools.set_seed_everywhere(config.seed)
    if config.deterministic_run:
        tools.enable_deterministic_run()

    checkpoint_path = pathlib.Path(config.checkpoint).expanduser()
    checkpoint_paths = [checkpoint_path]
    if config.checkpoint_discovery.enabled:
        checkpoint_paths = find_seed_checkpoints(checkpoint_path)
    print(f"Evaluating {len(checkpoint_paths)} checkpoint(s).")

    for layout in config.layouts:
        _, scenario, _ = load_scenario(config, checkpoint_path, layout)
        summary_csv, episodes_csv = result_paths(config, scenario, layout, checkpoint_path)
        if summary_csv.exists() and not config.output.overwrite_existing:
            raise FileExistsError(
                f"{summary_csv} exists already. Use another output.root, or "
                "output.overwrite_existing=true to replace it."
            )

        summaries, episodes = [], []
        for path in checkpoint_paths:
            print(f"Layout {layout.name}, checkpoint {path}")
            summary, checkpoint_episodes, scenario = evaluate_checkpoint(config, path, layout)
            print(f"  success_rate={summary['success_rate']:.3f}")
            summaries.append(summary)
            episodes += checkpoint_episodes
            seed = summary["training_seed"]
            tools.save_config_snapshot(
                summary_csv.with_name(f"{summary_csv.stem}__seed-{seed}__config.json"), scenario
            )
        write_rows_csv(summary_csv, summaries)
        write_rows_csv(episodes_csv, episodes)
        print(f"Wrote {summary_csv}\nWrote {episodes_csv}")


if __name__ == "__main__":
    main()

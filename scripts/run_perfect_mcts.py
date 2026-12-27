#!/usr/bin/env python3
"""Run MCTS planning with the perfect simulator on the challenges of the paper.

Examples:

    python scripts/run_perfect_mcts.py --episodes 5
    python scripts/run_perfect_mcts.py --env minigrid-small sokoban --difficulty hard
    python scripts/run_perfect_mcts.py --challenges alternative --seed 1

Any other argument is passed on as a config override:

    python scripts/run_perfect_mcts.py --env sokoban planner.num_simulations=64
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import shlex
import subprocess
import sys
from dataclasses import dataclass

from hydra import compose, initialize_config_dir

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.perfect_models import plan_perfect_mcts
from scripts.scenarios import ALTERNATE_SCENARIOS, PAPER_SCENARIOS, PaperScenario

CHALLENGES = {
    "main": PAPER_SCENARIOS,
    "alternative": ALTERNATE_SCENARIOS,
    "all": PAPER_SCENARIOS + ALTERNATE_SCENARIOS,
}
ENVS = ("minigrid-small", "minigrid-large", "miniworld-small", "miniworld-large", "sokoban")
DIFFICULTIES = ("easy", "medium", "hard")


@dataclass(frozen=True)
class PerfectRun:
    scenario: PaperScenario
    command: tuple[str, ...]
    summary_csv: pathlib.Path
    episodes_csv: pathlib.Path
    log_path: pathlib.Path


def scenario_env(scenario):
    return scenario.key.removeprefix("alternate-").rsplit("-", 1)[0]


def select_scenarios(challenges="main", envs=None, difficulties=None):
    return [
        scenario
        for scenario in CHALLENGES[challenges]
        if scenario_env(scenario) in (envs or ENVS)
        and scenario.challenge.lower() in (difficulties or DIFFICULTIES)
    ]


def _format_list(values):
    items = (_format_list(v) if isinstance(v, tuple) else str(v) for v in values)
    return "[" + ",".join(items) + "]"


def scenario_overrides(scenario):
    """Config overrides that define the challenge."""
    if scenario.domain == "sokoban":
        return [
            f"env.player_pos={_format_list(scenario.start_pos)}",
            f"env.box_positions={_format_list(scenario.box_positions)}",
            f"env.goal_positions={_format_list(scenario.goal_positions)}",
        ]
    if scenario.domain == "minigrid":
        geometry = ("room_width", "room_height", "doorway_width")
    else:
        geometry = (
            "room_size",
            "wall_gap",
            "doorway_size",
            "forward_step",
            "turn_step",
            "goal_box_size",
            "agent_radius",
        )
    return [f"env.{name}={getattr(scenario, name)}" for name in geometry] + [
        f"env.agent_start_pos={_format_list(scenario.start_pos)}",
        f"env.agent_start_dir={scenario.start_dir}",
        f"env.goal_pos={_format_list(scenario.goal_pos)}",
    ]


def build_run(scenario, output_root, episodes=5, seed=0, overrides=()):
    output_root = pathlib.Path(output_root).resolve()
    arguments = [
        f"seed={seed}",
        f"episodes={episodes}",
        f"output.root={output_root / scenario.domain}",
        *scenario_overrides(scenario),
        *overrides,
    ]
    config_name = f"eval/eval_perfect_mcts_{scenario.domain}"
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base=None):
        config = compose(config_name=config_name, overrides=arguments)
    summary_csv, episodes_csv = plan_perfect_mcts.result_paths(config)
    return PerfectRun(
        scenario=scenario,
        command=(sys.executable, plan_perfect_mcts.__file__, "--config-name", config_name, *arguments),
        summary_csv=summary_csv,
        episodes_csv=episodes_csv,
        log_path=output_root / "logs" / f"{scenario.key}.log",
    )


def is_complete(run, episodes, seed):
    """Whether results exist already; raises if they come from other settings."""
    if not (run.summary_csv.is_file() and run.episodes_csv.is_file()):
        return False
    with run.episodes_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != episodes or any(int(row["seed"]) != seed for row in rows):
        raise ValueError(
            f"{run.episodes_csv} has results for another seed or number of episodes. "
            "Use another --output-root, or --force to replace them."
        )
    return True


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--challenges", choices=tuple(CHALLENGES), default="main")
    parser.add_argument("--env", nargs="+", choices=ENVS, help="Default: all environments.")
    parser.add_argument("--difficulty", nargs="+", choices=DIFFICULTIES, help="Default: all.")
    parser.add_argument("--episodes", type=int, default=5, help="Episodes per challenge.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-root", type=pathlib.Path, default=PROJECT_ROOT / "eval_results" / "perfect"
    )
    parser.add_argument("--force", action="store_true", help="Replace existing results.")
    parser.add_argument("--dry-run", action="store_true", help="Only print the commands.")
    args, overrides = parser.parse_known_args(argv)
    for override in overrides:
        if override.startswith("-") or "=" not in override:
            parser.error(f"unrecognized argument: {override}")
        if override.split("=")[0] in ("seed", "episodes", "output.root"):
            parser.error(f"use the command-line option instead of {override}")
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    return args, overrides


def main():
    args, overrides = parse_args()
    runs = [
        build_run(scenario, args.output_root, args.episodes, args.seed, overrides)
        for scenario in select_scenarios(args.challenges, args.env, args.difficulty)
    ]
    if args.dry_run:
        for run in runs:
            print(f"[{run.scenario.key}] {shlex.join(run.command)}")
        return
    # Check all existing results before starting potentially long runs.
    complete = [not args.force and is_complete(run, args.episodes, args.seed) for run in runs]
    for run, done in zip(runs, complete):
        if done:
            print(f"[{run.scenario.key}] skipped, results exist: {run.summary_csv}", flush=True)
            continue
        print(f"[{run.scenario.key}] running, log: {run.log_path}", flush=True)
        run.log_path.parent.mkdir(parents=True, exist_ok=True)
        with run.log_path.open("w", encoding="utf-8") as log:
            result = subprocess.run(
                run.command, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT
            )
        if result.returncode != 0:
            raise SystemExit(
                f"[{run.scenario.key}] failed with exit code {result.returncode}, see {run.log_path}"
            )
        with run.summary_csv.open(newline="", encoding="utf-8") as handle:
            summary = next(csv.DictReader(handle))
        print(
            f"[{run.scenario.key}] success rate {float(summary['success_rate']):.2f}, "
            f"mean length {float(summary['mean_length']):.1f}: {run.summary_csv}",
            flush=True,
        )


if __name__ == "__main__":
    main()

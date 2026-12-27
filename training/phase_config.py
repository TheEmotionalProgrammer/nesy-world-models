"""Checks on the training phases (`phases.*`) and on pretrained starts (`pretrained.*`)."""

from omegaconf import OmegaConf, open_dict

EXPLORATION_BEHAVIORS = ("random", "plan2explore", "symexplore")
RESET_MODES = ("none", "actor_value", "reward", "cont", "continue", "reward_cont", "reward_continue", "heads")
REPLAY_MODES = ("fresh", "keep_relabelled")


def is_symbolic_model(model_config):
    """True for NeSy-WMs, False for Dreamer (also with the auxiliary symbol prediction head)."""
    return hasattr(model_config, "symbolic")


def predicts_auxiliary_symbols(model_config):
    return hasattr(model_config, "symbolic_prediction") and bool(model_config.symbolic_prediction.enabled)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare_phases(config):
    """Check the phase settings and copy them to `config.model.phases`, where the agent reads them."""
    phases = config.phases
    phases.exploration.until = int(phases.exploration.until)
    for phase in (phases.task1, phases.task2):
        if phase.pure_planning:
            for name in phase.train:
                phase.train[name] = False
    _check_phases(config)
    _check_pretrained(config)
    config.model.phases = OmegaConf.create(OmegaConf.to_container(phases, resolve=True))


def _check_phases(config):
    exploration, task1, task2 = config.phases.exploration, config.phases.task1, config.phases.task2
    is_symbolic = is_symbolic_model(config.model)

    _require(
        str(exploration.behavior).lower() in EXPLORATION_BEHAVIORS,
        f"phases.exploration.behavior must be one of: {', '.join(EXPLORATION_BEHAVIORS)}.",
    )
    _require(exploration.until >= 0, "phases.exploration.until must be non-negative.")

    for name, phase in (("exploration", exploration), ("task1", task1), ("task2", task2)):
        _require(
            not phase.train.symbolic_supervision or is_symbolic or predicts_auxiliary_symbols(config.model),
            f"phases.{name}.train.symbolic_supervision=true requires either "
            "a NeSy Dreamer model or model.symbolic_prediction.enabled=true.",
        )
        _require(
            not phase.train.repval or phase.train.actor_value,
            f"phases.{name}.train.repval=true requires phases.{name}.train.actor_value=true.",
        )

    for name, phase in (("task1", task1), ("task2", task2)):
        _require(phase.reset in RESET_MODES, f"phases.{name}.reset must be one of: {', '.join(RESET_MODES)}.")
        _require(
            not (phase.offline and phase.pure_planning),
            f"phases.{name}.offline=true is mutually exclusive with pure_planning=true.",
        )
        _require(
            not phase.pure_planning or is_symbolic,
            f"phases.{name}.pure_planning=true is supported only for NeSy Dreamer models.",
        )

    _require(
        not task1.offline or (exploration.enabled and exploration.until > 0),
        "phases.task1.offline=true requires phases.exploration.enabled=true "
        "and phases.exploration.until > 0 so replay exists before task1.",
    )
    if task2.enabled:
        _require(int(task2.at_step) > 0, "phases.task2.at_step must be positive when phases.task2.enabled=True.")
        _require(task2.replay in REPLAY_MODES, f"phases.task2.replay must be one of: {', '.join(REPLAY_MODES)}.")
        _require(
            not task2.offline or task2.replay == "keep_relabelled",
            "phases.task2.offline=true requires phases.task2.replay=keep_relabelled.",
        )
    else:
        for name in ("offline", "no_spawn_on_prev_goal"):
            _require(not task2[name], f"phases.task2.{name}=true requires phases.task2.enabled=true.")


def _check_pretrained(config):
    phase = str(config.pretrained.phase).lower()
    _require(phase in ("auto", "task1", "task2"), "pretrained.phase must be one of: auto, task1, task2.")
    if config.pretrained.checkpoint_path and phase == "task2":
        _check_task2_start(config)


def _check_task2_start(config):
    _require(config.phases.task2.enabled, "pretrained.phase=task2 requires phases.task2.enabled=true.")
    _require(
        not config.phases.task2.offline,
        "Weight-only pretrained starts do not support phases.task2.offline=true because replay is not saved.",
    )


def pretrained_phase(config, checkpoint):
    """The phase to start from: `pretrained.phase`, or the phase saved in the checkpoint if that is "auto"."""
    phase = str(config.pretrained.phase).lower()
    if phase == "auto":
        phase = "task2" if checkpoint.get("phase_name") == "task2" else "task1"
    if phase == "task2":
        _check_task2_start(config)
    return phase


def build_task2_env_config(env_config, task2):
    """The training environment with the changes from `phases.task2.env`, such as the new goal."""
    changes = OmegaConf.to_container(task2.env, resolve=True)
    task2_env = OmegaConf.merge(env_config, {name: value for name, value in changes.items() if value is not None})
    _require(
        task2_env.task == env_config.task,
        "phases.task2 supports only a change of goal in the same layout: keep env.task unchanged "
        "and override goal_pos or goal_positions.",
    )
    if task2.no_spawn_on_prev_goal:
        option = "phases.task2.no_spawn_on_prev_goal=true"
        suite, task = task2_env.task.split("_", 1)
        _require(suite == "miniworld", f"{option} is supported only for MiniWorld tasks.")
        from envs.miniworld.miniworld import MiniWorld

        _require(task in MiniWorld._CUSTOM_TASKS, f"{option} requires a custom MiniWorld task.")
        _require(task2_env.random_start, f"{option} requires env.random_start=true.")
        _require(env_config.goal_pos is not None, f"{option} requires an explicit env.goal_pos for task 1.")
        with open_dict(task2_env):
            task2_env.previous_goal_pos = OmegaConf.to_container(env_config.goal_pos, resolve=True)
    return task2_env

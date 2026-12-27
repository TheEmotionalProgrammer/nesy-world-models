"""Train one agent: optional exploration, training on task 1, and optional finetuning on task 2."""

import atexit
import pathlib
import sys
import warnings

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import open_dict

import utils.tools as tools
from envs import make_envs
from nesy.nesy_dreamer import build_nesy_dreamer
from standard.buffer import Buffer
from standard.dreamer import Dreamer
from training.phase_config import build_task2_env_config, is_symbolic_model, prepare_phases, pretrained_phase
from training.trainer import OnlineTrainer, close_envs

warnings.filterwarnings("ignore")
torch.set_float32_matmul_precision("high")


def prepare_config(config):
    """Fill in the settings that depend on others: device, phases, run name, and output path."""
    model_choice = HydraConfig.get().runtime.choices.get("model")
    if model_choice:
        config.model_name = str(model_choice).replace("symbolic_", "")
    for name in ("steps", "env_num", "eval_episode_num", "action_repeat", "train_ratio", "time_limit"):
        config.env[name] = config[name]

    if config.device == "auto":
        config.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    elif str(config.device).startswith("cuda") and not torch.cuda.is_available():
        print(f"Requested device '{config.device}' is unavailable. Falling back to CPU.")
        config.device = "cpu"
    if config.device == "cpu" and config.model.compile:
        print("Disabling torch.compile because the selected runtime device is CPU.")
        config.model.compile = False

    prepare_phases(config)

    run_family = "nesy-dreamer" if is_symbolic_model(config.model) else "dreamer"
    config.run_name = tools.build_run_name(config, run_family)
    config.wandb.name = config.wandb.name or config.run_name
    config.weights_path = str(tools.build_weights_path(PROJECT_ROOT, config.weights_root, run_family, config))


def space_signature(space):
    if hasattr(space, "spaces"):
        return {name: space_signature(subspace) for name, subspace in space.spaces.items()}
    return type(space).__name__, space.shape, str(space.dtype), getattr(space, "n", None)


def check_task2_spaces(task2_env_config, obs_space, act_space):
    """Task 2 must keep the observations and actions of task 1."""
    train_envs, eval_envs, task2_obs_space, task2_act_space = make_envs(task2_env_config)
    try:
        if space_signature(task2_obs_space) != space_signature(obs_space):
            raise ValueError("phases.task2.env must not change the observation space.")
        if space_signature(task2_act_space) != space_signature(act_space):
            raise ValueError("phases.task2.env must not change the action space.")
    finally:
        close_envs(train_envs, eval_envs)


@hydra.main(version_base=None, config_path=str(PROJECT_ROOT / "configs"), config_name="configs")
def main(config):
    with open_dict(config):
        prepare_config(config)

    tools.set_seed_everywhere(config.seed)
    if config.deterministic_run:
        tools.enable_deterministic_run()
    logdir = pathlib.Path(config.logdir).expanduser()
    logdir.mkdir(parents=True, exist_ok=True)
    console_log = tools.setup_console_log(logdir, filename="console.log")
    atexit.register(console_log.close)

    print("Logdir", logdir)
    print("Run name", config.run_name)
    print("Weights", config.weights_path)
    weights_path = pathlib.Path(config.weights_path)
    tools.save_run_name_manifest(weights_path, config.run_name)
    tools.save_config_snapshot(weights_path.with_name(weights_path.stem + "_config.json"), config)

    logger = tools.Logger(logdir, wandb_config=config.wandb, config=config)
    atexit.register(logger.close)
    logger.log_hydra_config(config)

    print("Create envs.")
    train_envs, eval_envs, obs_space, act_space = make_envs(config.env)
    task2_env_config = None
    if config.phases.task2.enabled:
        task2_env_config = build_task2_env_config(config.env, config.phases.task2)
        check_task2_spaces(task2_env_config, obs_space, act_space)

    if is_symbolic_model(config.model):
        print("Simulate symbolic agent.")
        agent = build_nesy_dreamer(config.model, config.env, obs_space, act_space)
    else:
        print("Simulate agent.")
        agent = Dreamer(config.model, obs_space, act_space)
    agent = agent.to(config.device)

    trainer = OnlineTrainer(config, task2_env_config, Buffer(config.buffer), logger, train_envs, eval_envs)

    start_step = None
    if config.pretrained.checkpoint_path:
        path = pathlib.Path(config.pretrained.checkpoint_path).expanduser()
        checkpoint = tools.load_checkpoint(path, map_location=config.device)
        start_step = tools.restore_checkpoint(
            agent,
            checkpoint,
            load_optimizer=config.pretrained.restore_optimizer,
            strict=config.pretrained.strict,
        )
        phase = pretrained_phase(config, checkpoint)
        print(f"Loaded pretrained checkpoint {path} at step {start_step}; starting {phase}.")
        trainer.start_from_pretrained(agent, phase)

    final_step = trainer.begin(agent, start_step)
    trainer.save_rolling_checkpoint(agent, final_step)
    logger.close()


if __name__ == "__main__":
    main()

import contextlib
import csv
import hashlib
import io
import json
import os
import pathlib
import random
import re
import time

import numpy as np
import torch
from torch import nn
from torch.nn import init as nn_init


class _NullSummaryWriter:
    def add_scalar(self, *args, **kwargs):
        pass

    def add_image(self, *args, **kwargs):
        pass

    def add_video(self, *args, **kwargs):
        pass

    def add_histogram(self, *args, **kwargs):
        pass

    def add_text(self, *args, **kwargs):
        pass

    def add_hparams(self, *args, **kwargs):
        pass

    def flush(self):
        pass


_SUMMARY_WRITER_DISABLED_REASON = "TensorBoard disabled; logging only to JSONL and W&B."


class CSVWriter:
    def __init__(self, path, fieldnames):
        self._path = pathlib.Path(path)
        self._fieldnames = list(fieldnames)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if self._path.exists():
            self._migrate_header_if_needed()
        else:
            with self._path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self._fieldnames)
                writer.writeheader()

    def _migrate_header_if_needed(self):
        with self._path.open(newline="") as f:
            reader = csv.DictReader(f)
            existing_fieldnames = list(reader.fieldnames or [])
            if existing_fieldnames == self._fieldnames:
                return
            if not existing_fieldnames or not all(name in self._fieldnames for name in existing_fieldnames):
                raise ValueError(
                    f"CSV schema mismatch for {self._path}: "
                    f"found {existing_fieldnames}, expected {self._fieldnames}."
                )
            rows = list(reader)

        temporary_path = self._path.with_suffix(self._path.suffix + ".tmp")
        with temporary_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({name: row.get(name, "") for name in self._fieldnames})
        temporary_path.replace(self._path)

    def write_row(self, row):
        serialized = {name: row.get(name, "") for name in self._fieldnames}
        with self._path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._fieldnames)
            writer.writerow(serialized)


class Tee(io.TextIOBase):
    """A text stream that duplicates writes to multiple underlying streams.

    This is used to mirror stdout/stderr to a log file while keeping the
    original console output unchanged.
    """

    def __init__(self, *streams):
        super().__init__()
        # Filter out None and keep a stable order.
        self._streams = [s for s in streams if s is not None]

    def write(self, s):
        # io.TextIOBase requires returning number of characters written.
        # Some streams may return None; we still return len(s).
        for stream in self._streams:
            if not getattr(stream, "closed", False):
                stream.write(s)
        return len(s)

    def flush(self):
        for stream in self._streams:
            if not getattr(stream, "closed", False):
                stream.flush()

    def isatty(self):
        # Preserve tty detection for progress bars etc.
        return any(hasattr(stream, "isatty") and stream.isatty() for stream in self._streams)


def setup_console_log(logdir, filename="console.log"):
    """Mirror stdout/stderr to a file under logdir.

    After calling this, anything written to stdout/stderr (print, tracebacks,
    etc.) will be visible both in the terminal and in the log file.

    Returns
    -------
    file handle
        The opened file handle so that the caller can manage its lifetime.
    """
    import sys

    # Line-buffered text file for timely flushing.
    path = logdir / filename
    f = path.open("a", buffering=1)
    sys.stdout = Tee(sys.stdout, f)
    sys.stderr = Tee(sys.stderr, f)
    return f


def _to_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _to_number(value):
    if isinstance(value, (int, float)):
        return value
    return float(value)


def format_compact_number(value):
    value = int(round(_to_number(value)))
    if value >= 1_000_000:
        compact = f"{value / 1_000_000:.1f}".rstrip("0").rstrip(".")
        return f"{compact}m"
    if value >= 1_000:
        compact = f"{value / 1_000:.1f}".rstrip("0").rstrip(".")
        return f"{compact}k"
    return str(value)


def format_compact_token_number(value):
    value = _to_number(value)
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}".replace(".", "p")


def slugify(value):
    value = re.sub(r"[^a-zA-Z0-9]+", "-", str(value).strip().lower())
    return value.strip("-") or "run"


def env_family_from_task(task):
    return slugify(str(task).split("_", 1)[0])


def _short_mode_slug(value):
    mapping = {
        "actor_value": "av",
        "world_model": "wm",
        "frozen_world_model": "frozenwm",
        "keep_relabelled": "relabeled",
    }
    value = str(value)
    return mapping.get(value, slugify(value))


def _format_position_token(pos):
    if pos is None:
        return "none"
    return "-".join(format_compact_token_number(v) for v in pos)


def _phase2_target_token(config, phase2):
    switch_env = getattr(phase2, "env", None)
    task = str(getattr(config.env, "task", ""))
    family = env_family_from_task(task)
    if switch_env is None:
        return "targetunspecified"
    goal_positions = getattr(switch_env, "goal_positions", None)
    goal_pos = getattr(switch_env, "goal_pos", None)
    if family == "sokoban" and goal_positions is not None:
        goals = "_".join(_format_position_token(pos) for pos in goal_positions)
        return f"to-goals{goals}"
    if goal_pos is not None:
        return f"to-goal{_format_position_token(goal_pos)}"
    return "targetunspecified"


def _phase_train_token(phase):
    train = getattr(phase, "train", None)
    if train is None:
        return "trainnone"
    bits = []
    if _to_bool(getattr(train, "world_model", False)):
        bits.append("wm")
    if _to_bool(getattr(train, "reward", False)):
        bits.append("rew")
    if _to_bool(getattr(train, "symbolic_supervision", False)):
        bits.append("sym")
    if _to_bool(getattr(train, "continue", False)):
        bits.append("con")
    if _to_bool(getattr(train, "actor_value", False)):
        bits.append("av")
    if _to_bool(getattr(train, "repval", False)):
        bits.append("rv")
    return f"train{''.join(bits) if bits else 'none'}"


def _run_model_token(model_type):
    return "nesy" if str(model_type) == "nesy-dreamer" else str(model_type)


def _run_task_token(task):
    return {
        "minigrid_fourrooms": "minigrid_fr",
        "miniworld_fourrooms_binary": "miniworld_fr",
        "sokoban_custom": "sokoban",
    }.get(str(task), str(task))


def _run_model_size_token(model_name):
    model_name = str(model_name)
    match = re.fullmatch(r"size(\d+(?:\.\d+)?[kKmMbB]?)", model_name)
    return f"s{match.group(1)}" if match else model_name


def build_run_name(config, model_type):
    # Creates run name for training 
    task = str(config.env.task)
    steps = format_compact_number(config.env.steps)
    parts = [_run_model_token(model_type), _run_task_token(task), f"steps{steps}"]
    if _to_number(getattr(config.env, "reward_outside_penalty", 0.0)) > 0:
        parts.append("negrew")
    # if _to_bool(getattr(config.env, "random_start", False)):
    #     parts.append("ranstart")
    # if env_family_from_task(task) == "sokoban":
    #     parts.append(f"pull{'on' if _to_bool(getattr(config.env, 'allow_pull', False)) else 'off'}")
    if env_family_from_task(task) == "miniworld":
        forward_step = format_compact_token_number(getattr(config.env, "forward_step", 1.0))
        turn_step = format_compact_token_number(getattr(config.env, "turn_step", 90.0))
        parts.append(f"fs{forward_step}ts{turn_step}")
    if not _to_bool(getattr(getattr(config.model, "decoder", None), "enabled", True)):
        parts.append("decoff")
    buffer_max_size = getattr(getattr(config, "buffer", None), "max_size", None)
    if buffer_max_size is not None:
        parts.append(f"buf{format_compact_number(buffer_max_size)}")

    model_name = getattr(config, "model_name", None)
    if model_name:
        parts.insert(1, _run_model_size_token(model_name))

    phases = getattr(config, "phases", None)
    exploration = getattr(phases, "exploration", None)
    exploration_enabled = _to_bool(getattr(exploration, "enabled", False))
    exploration_behavior = str(getattr(exploration, "behavior", getattr(exploration, "kind", "random"))).lower()
    behavior_slug = {
        "plan2explore": "p2e",
        "symexplore": "sym",
        "random": "rand",
    }.get(exploration_behavior, exploration_behavior)
    exploration_until = format_compact_number(getattr(exploration, "until", 0))

    if exploration_enabled:
        expl_token = f"expl-{behavior_slug}"
        if exploration_behavior == "plan2explore":
            exploration_params = getattr(config.model, "exploration", None)
            disagreement_target = str(getattr(exploration_params, "disagreement_target", "feat")).lower()
            expl_token = f"{expl_token}-{disagreement_target}"
        parts.append(f"{expl_token}-u{exploration_until}")

    task1 = getattr(phases, "task1", None)
    if task1 is not None:
        parts.append("t1")
        if env_family_from_task(task) == "minigrid":
            task1_goal_pos = getattr(config.env, "goal_pos", None)
            if task1_goal_pos is not None:
                parts.append(f"goal{_format_position_token(task1_goal_pos)}")
        parts.append(_phase_train_token(task1))
        if _to_bool(getattr(task1, "offline", False)):
            parts.append("offline")
        reset_mode = str(getattr(task1, "reset", "none"))
        if reset_mode != "none":
            parts.append(f"reset{_short_mode_slug(reset_mode)}")

    task2 = getattr(phases, "task2", None)
    if _to_bool(getattr(task2, "enabled", False)):
        parts.append("t2")
        parts.append(f"at{format_compact_number(getattr(task2, 'at_step', 0))}")
        parts.append(_phase2_target_token(config, task2))
        parts.append(_phase_train_token(task2))
        if _to_bool(getattr(task2, "offline", False)):
            parts.append("offline")
        reset_mode = str(getattr(task2, "reset", "none"))
        if reset_mode != "none":
            parts.append(f"reset{_short_mode_slug(reset_mode)}")
        parts.append(f"rep{_short_mode_slug(getattr(task2, 'replay', 'fresh'))}")
        if _to_bool(getattr(task2, "no_spawn_on_prev_goal", False)):
            parts.append("nosp")

    if model_type == "nesy-dreamer":
        supervision = getattr(config.model.symbolic, "supervision", None)
        restr_states = getattr(supervision, "restricted_states", None) # check if supervision is only applied to certain states
        restr_state_pct = getattr(supervision, "restricted_state_percentage", None)

        parts.append(
            f"sup-{str(getattr(supervision, 'kind', 'direct')) if _to_bool(getattr(supervision, 'enabled', True)) else 'off'}"
        )
        # if _to_bool(getattr(supervision, "enabled", True)) and str(getattr(supervision, "kind", "direct")) == "direct":
        #     init_weight = format_compact_token_number(getattr(supervision, "init_weight", 1.0))
        #     final_weight = format_compact_token_number(getattr(supervision, "final_weight", 1.0))
        #     anneal_steps = format_compact_number(getattr(supervision, "anneal_steps", 0))
        #     parts.append(f"supw{init_weight}to{final_weight}a{anneal_steps}")
        entropy = getattr(config.model.symbolic, "entropy", None)
        entropy_weight = _to_number(getattr(entropy, "weight", 0.0))
        if _to_bool(getattr(entropy, "enabled", False)) and entropy_weight > 0.0:
            parts.append(f"symentw{format_compact_token_number(entropy_weight)}")
        position_head = getattr(config.model.symbolic, "position_head", None)
        position_head_kind = str(getattr(position_head, "kind", "categorical")).lower()
        if position_head_kind != "categorical":
            parts.append(f"poshead-{position_head_kind}")
        pure_planning = getattr(config.model.symbolic, "pure_planning", None)
        if pure_planning is not None:
            planner = getattr(pure_planning, "planner", None)
            planner_token = (
                f"s{format_compact_token_number(getattr(planner, 'num_simulations', 0))}"
                f"h{format_compact_token_number(getattr(planner, 'horizon', 0))}"
            )
            if _to_bool(getattr(getattr(phases, "task1", None), "pure_planning", False)):
                parts.append(f"pp1-{planner_token}")
            if _to_bool(getattr(getattr(phases, "task2", None), "pure_planning", False)):
                parts.append(f"pp2-{planner_token}")
        if restr_states is not None:
            # add "partial" to indicate that it's partial (direct) supervision, i.e. only on certain states
            parts.append("partial")
        elif restr_state_pct is not None:
            parts.append(f"partialpct{format_compact_token_number(restr_state_pct)}")

        # parts.append(f"rew{_to_number(config.model.loss_scales.rew):g}")
        # parts.append(f"sym{_to_number(config.model.loss_scales.sym):g}")
        # parts.append(f"rloss-{'on' if _to_bool(getattr(reward_loss, 'enabled', True)) else 'off'}")
        # parts.append(f"scon-{'on' if _to_bool(getattr(config.model.symbolic, 'symbolic_continue', False)) else 'off'}")
        if _to_bool(getattr(config.model.symbolic, "decode_image_from_explicit_state", False)):
            parts.append("imgdec-explicit")
        elif _to_bool(getattr(config.model.symbolic, "decode_with_predicted_symbolic_state", False)):
            parts.append("imgdec-predsym")
        batch_size = getattr(config, "batch_size", None)
        batch_length = getattr(config, "batch_length", None)
        # parts.append(f"bs{batch_size}bl{batch_length}")

        train_seed = getattr(config, "seed", None)
        parts.append(f"sd{train_seed}")
    elif model_type == "dreamer":
        prediction = getattr(config.model, "symbolic_prediction", None)
        if _to_bool(getattr(prediction, "enabled", False)) and getattr(prediction, "restricted_states", None) is not None:
            parts.append("partial")
        batch_size = getattr(config, "batch_size", None)
        batch_length = getattr(config, "batch_length", None)
        parts.append(f"bs{batch_size}bl{batch_length}")
        train_seed = getattr(config, "seed", None)
        parts.append(f"sd{train_seed}")
    run_suffix = getattr(config, "run_suffix", None)
    if run_suffix is not None and str(run_suffix).strip():
        parts.append(str(run_suffix))
    return "-".join(slugify(part) for part in parts)


def build_weights_path(project_root, weights_root, model_type, config):
    weights_root = pathlib.Path(weights_root).expanduser()
    if not weights_root.is_absolute():
        weights_root = pathlib.Path(project_root) / weights_root
    run_name = getattr(config, "run_name", None) or build_run_name(config, model_type)
    run_slug = slugify(run_name)
    run_hash = hashlib.sha256(run_slug.encode("utf-8")).hexdigest()
    run_dir = weights_root / model_type / env_family_from_task(config.env.task) / run_hash
    return run_dir / f"{run_slug}.pt"


def save_run_name_manifest(checkpoint_path, run_name):
    run_dir = pathlib.Path(checkpoint_path).parent
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "run_name.txt"
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w") as f:
        f.write(str(run_name).strip() + "\n")
    tmp_path.replace(path)
    return path


def phase_checkpoint_path(base_checkpoint_path, phase_name):
    phase_name = slugify(phase_name).replace("-", "_")
    path = pathlib.Path(base_checkpoint_path)
    return path.with_name(f"{path.stem}_{phase_name}{path.suffix}")


def save_checkpoint(path, agent, step, config=None, extra_items=None):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    items_to_save = {
        "step": int(step),
        "agent_state_dict": agent.state_dict(),
        "optims_state_dict": recursively_collect_optim_state_dict(agent),
    }
    if config is not None:
        try:
            from omegaconf import OmegaConf

            items_to_save["config"] = OmegaConf.to_container(config, resolve=True)
        except Exception:
            pass
    if extra_items:
        items_to_save.update(extra_items)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(items_to_save, tmp_path)
    tmp_path.replace(path)


def load_checkpoint(path, map_location=None):
    path = pathlib.Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location=map_location)


def restore_checkpoint(agent, checkpoint, load_optimizer=False, strict=True):
    agent.load_state_dict(checkpoint["agent_state_dict"], strict=strict)
    if load_optimizer:
        optim_state = checkpoint.get("optims_state_dict")
        if optim_state is None:
            raise KeyError("Checkpoint does not contain 'optims_state_dict'.")
        recursively_load_optim_state_dict(agent, optim_state)
    return int(checkpoint.get("step", 0))


def save_config_snapshot(path, config):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from omegaconf import OmegaConf

        payload = OmegaConf.to_container(config, resolve=True)
    except Exception:
        payload = str(config)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")
    tmp_path.replace(path)


def to_np(x):
    return x.detach().cpu().numpy()


def to_f32(x):
    return x.to(dtype=torch.float32)


def to_i32(x):
    return x.to(dtype=torch.int32)


def weight_init_(m, fan_type="in"):
    # RMSNorm: initialize scale to 1.
    if isinstance(m, nn.RMSNorm):
        with torch.no_grad():
            m.weight.fill_(1.0)
        return

    weight = getattr(m, "weight", None)
    if weight is None:
        return

    if weight.numel() == 0:
        return

    # This is a torch private API, but widely used and stable.
    in_num, out_num = nn_init._calculate_fan_in_and_fan_out(weight)

    with torch.no_grad():
        fan = {"avg": (in_num + out_num) / 2, "in": in_num, "out": out_num}[fan_type]
        std = 1.1368 * np.sqrt(1 / fan)
        nn.init.trunc_normal_(weight, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std)
        # set bias always 0
        bias = getattr(m, "bias", None)
        if bias is not None:
            bias.fill_(0.0)


class Logger:
    def __init__(self, logdir, filename="metrics.jsonl", wandb_config=None, config=None):
        self._logdir = logdir
        self._filename = filename
        self._writer = self._make_writer(logdir)
        self._wandb_config = wandb_config
        self._wandb = self._make_wandb(logdir, wandb_config, config)
        self._last_step = None
        self._last_time = None
        self._scalars = {}
        self._images = {}
        self._videos = {}
        self._histograms = {}

    def _make_writer(self, logdir):
        print(_SUMMARY_WRITER_DISABLED_REASON)
        return _NullSummaryWriter()

    def _make_wandb(self, logdir, wandb_config, config):
        if wandb_config is None or not bool(getattr(wandb_config, "enabled", False)):
            return None
        try:
            import wandb
        except Exception as exc:
            print(f"W&B logging disabled: {exc}")
            return None

        run_config = None
        if config is not None:
            try:
                from omegaconf import OmegaConf

                run_config = OmegaConf.to_container(config, resolve=True)
            except Exception:
                run_config = None

        try:
            run = wandb.init(
                project=str(wandb_config.project),
                entity=getattr(wandb_config, "entity", None),
                name=getattr(wandb_config, "name", None),
                group=getattr(wandb_config, "group", None),
                tags=list(getattr(wandb_config, "tags", [])),
                mode=str(getattr(wandb_config, "mode", "online")),
                dir=str(logdir),
                config=run_config,
                sync_tensorboard=False,
            )
            return run
        except Exception as exc:
            print(f"W&B init failed; continuing without W&B: {exc}")
            return None

    def _filter_wandb_scalars(self, scalars):
        policy = "all"
        if getattr(self, "_wandb", None) is not None:
            pass
        wandb_cfg = getattr(self, "_wandb_config", None)
        if wandb_cfg is not None:
            policy = str(getattr(wandb_cfg, "metric_set", "all"))
        if policy == "all":
            return scalars
        if policy != "compact":
            raise ValueError(f"Unsupported wandb.metric_set '{policy}'.")

        keep_exact = {
            "sym_supervision_scale",
            "sym_supervision_coverage",
            "sym_reward_prob",
            "dyn_entropy_free",
            "dyn_entropy_sym",
            "rep_entropy_free",
            "rep_entropy_sym",
            "ret",
            "adv",
            "adv_std",
            "con",
            "rew",
            "val",
            "tar",
            "slowval",
            "weight",
            "action_entropy",
            "imag_reward_prob_mean",
            "opt/loss",
            "opt/lr",
        }
        keep_prefixes = (
            "sf/",
            "episode/",
            "training/",
            "eval/",
            "train/",
            "time/",
            "loss/",
            "sym_acc_",
            "sym_mae_",
            "sym_mean_",
            "sym_x_change_acc",
            "sym_y_change_acc",
            "sym_std_mean",
        )

        filtered = []
        for name, value in scalars:
            if name in keep_exact or any(name.startswith(prefix) for prefix in keep_prefixes):
                filtered.append((name, value))
        return filtered

    def scalar(self, name, value):
        self._scalars[name] = float(value)

    def image(self, name, value):
        self._images[name] = np.array(value)

    def video(self, name, value):
        self._videos[name] = np.array(value)

    def histogram(self, name, value):
        self._histograms[name] = np.array(value)

    def write(self, step, fps=False):
        scalars = list(self._scalars.items())
        if fps:
            scalars.append(("fps/fps", self._compute_fps(step)))
        print(f"[{step}]", " / ".join(f"{k} {v:.1f}" for k, v in scalars))
        with (self._logdir / self._filename).open("a") as f:
            f.write(json.dumps({"step": step, **dict(scalars)}) + "\n")
        for name, value in scalars:
            if "/" not in name:
                self._writer.add_scalar("scalars/" + name, value, step)
            else:
                self._writer.add_scalar(name, value, step)
        for name, value in self._images.items():
            self._writer.add_image(name, value, step)
        for name, value in self._videos.items():
            name = name if isinstance(name, str) else name.decode("utf-8")
            if np.issubdtype(value.dtype, np.floating):
                value = np.clip(255 * value, 0, 255).astype(np.uint8)
            B, T, H, W, C = value.shape
            value = value.transpose(1, 4, 2, 0, 3).reshape((1, T, C, H, B * W))
            self._writer.add_video(name, value, step, 16)
        for name, value in self._histograms.items():
            self._writer.add_histogram(name, value, step)

        if self._wandb is not None:
            import wandb

            wandb_scalars = self._filter_wandb_scalars(scalars)
            payload = {name: value for name, value in wandb_scalars}
            for name, value in self._images.items():
                payload[name] = wandb.Image(value)
            for name, value in self._videos.items():
                name = name if isinstance(name, str) else name.decode("utf-8")
                if np.issubdtype(value.dtype, np.floating):
                    value = np.clip(255 * value, 0, 255).astype(np.uint8)
                payload[name] = wandb.Video(value[0].transpose(0, 3, 1, 2), fps=16, format="mp4")
            for name, value in self._histograms.items():
                payload[name] = wandb.Histogram(value)
            self._wandb.log(payload, step=step)

        self._writer.flush()
        self._scalars = {}
        self._images = {}
        self._videos = {}
        self._histograms = {}

    def close(self):
        if self._wandb is not None:
            self._wandb.finish()
            self._wandb = None

    def _compute_fps(self, step):
        if self._last_step is None:
            self._last_time = time.time()
            self._last_step = step
            return 0
        steps = step - self._last_step
        duration = time.time() - self._last_time
        self._last_time += duration
        self._last_step = step
        return steps / duration

    def log_hydra_config(self, config, name="config", step=0, log_hparams=False, hparams_run_name="."):
        """
        Log a Hydra/OmegaConf config to TensorBoard:
          - as YAML text under "{name}/yaml"
          - as flattened hparams to the HParams plugin
        """
        # 1) Log YAML to Text plugin
        yaml_str = None
        try:
            from omegaconf import (
                OmegaConf,  # local import to avoid hard dependency at module import
            )

            yaml_str = OmegaConf.to_yaml(config, resolve=True)
        except ImportError:
            # Fallback to string representation
            yaml_str = str(config)
        self._writer.add_text(f"{name}/yaml", f"```yaml\n{yaml_str}\n```", step)

        # 2) Log flattened hparams to HParams plugin
        flat = {}
        container = None
        try:
            from omegaconf import OmegaConf  # local import again

            container = OmegaConf.to_container(config, resolve=True)
        except Exception:
            container = None

        if log_hparams and container is not None:

            def _flatten(prefix, obj):
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        _flatten(f"{prefix}.{k}" if prefix else k, v)
                elif isinstance(obj, (list, tuple)):
                    flat[prefix] = str(obj)
                elif isinstance(obj, (int, float, bool, str)) or obj is None:
                    flat[prefix] = obj if obj is not None else "null"
                else:
                    flat[prefix] = str(obj)

            _flatten("", container)
            # add_hparams requires a non-empty metrics dict
            with contextlib.suppress(TypeError):
                # Avoid creating a timestamped subdirectory by specifying run_name (PyTorch >= 1.14)
                self._writer.add_hparams(flat, {"_": 0}, run_name=hparams_run_name)


def convert(value, precision=32):
    if isinstance(value, dict):
        return {key: convert(val) for key, val in value.items()}
    value = np.array(value)
    if np.issubdtype(value.dtype, np.floating):
        dtype = {16: np.float16, 32: np.float32, 64: np.float64}[precision]
    elif np.issubdtype(value.dtype, np.signedinteger):
        dtype = {16: np.int16, 32: np.int32, 64: np.int64}[precision]
    elif np.issubdtype(value.dtype, np.uint8):
        dtype = np.uint8
    elif np.issubdtype(value.dtype, bool):
        dtype = bool
    else:
        raise NotImplementedError(value.dtype)
    return value.astype(dtype)


class Every:
    def __init__(self, every):
        self._every = every
        self._last = None

    def __call__(self, step):
        if not self._every:
            return 0
        if self._last is None:
            self._last = step
            return 1
        count = int((step - self._last) / self._every)
        self._last += self._every * count
        return count


class Once:
    def __init__(self):
        self._once = True

    def __call__(self):
        if self._once:
            self._once = False
            return True
        return False


def tensorstats(tensor, prefix):
    return {
        f"{prefix}_mean": torch.mean(tensor),
        f"{prefix}_std": torch.std(tensor),
        f"{prefix}_min": torch.min(tensor),
        f"{prefix}_max": torch.max(tensor),
    }


def set_seed_everywhere(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def enable_deterministic_run():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def recursively_collect_optim_state_dict(obj, path="", optimizers_state_dicts=None, visited=None):
    if optimizers_state_dicts is None:
        optimizers_state_dicts = {}
    if visited is None:
        visited = set()
    # avoid cyclic reference
    if id(obj) in visited:
        return optimizers_state_dicts
    visited.add(id(obj))
    attrs = obj.__dict__
    if isinstance(obj, torch.nn.Module):
        attrs.update({k: attr for k, attr in obj.named_modules() if "." not in k and obj != attr})
    for name, attr in attrs.items():
        new_path = path + "." + name if path else name
        if isinstance(attr, torch.optim.Optimizer):
            optimizers_state_dicts[new_path] = attr.state_dict()
        elif hasattr(attr, "__dict__"):
            optimizers_state_dicts.update(
                recursively_collect_optim_state_dict(attr, new_path, optimizers_state_dicts, visited)
            )
    return optimizers_state_dicts


def recursively_load_optim_state_dict(obj, optimizers_state_dicts):
    for path, state_dict in optimizers_state_dicts.items():
        keys = path.split(".")
        obj_now = obj
        for key in keys:
            obj_now = getattr(obj_now, key)
        obj_now.load_state_dict(state_dict)


def build_module_tree(module: nn.Module, module_name: str = "") -> dict:
    """Recursively traverse the given nn.Module and build a dictionary with."""
    # 1) Count direct parameters in this module
    direct_param_count = 0
    param_details = {}
    for pname, p in module.named_parameters(recurse=False):
        nump = p.numel()
        param_details[pname] = nump
        direct_param_count += nump

    # 2) Recursively process child modules
    children_info = {}
    for cname, child in module.named_children():
        children_info[cname] = build_module_tree(child, cname)

    # 3) Calculate total parameter count for this module (including all children)
    total = direct_param_count + sum(child["total"] for child in children_info.values())

    return {
        "name": module_name,
        "params": param_details,
        "children": children_info,
        "total": total,
    }


def print_module_tree(info: dict, parent_path: str = "", indent: int = 0):
    """
    Print the module tree built by build_module_tree() in a hierarchical format:
    "(total_parameter_count) (path_to_module_or_param)"
    The function sorts parameters and submodules in descending order of total size.
    """
    # Construct the current path
    name = info["name"]
    if not parent_path:
        full_path = name  # top level
    else:
        if name:  # submodule name is not empty
            full_path = f"{parent_path}/{name}"
        else:
            full_path = parent_path

    # Print total parameter count for the current module
    line = f"{info['total']:11,d} {full_path}"
    print(" " * indent + line)

    # Create a combined list of param_nodes (parameters) and child_nodes (submodules)
    param_nodes = []
    for param_name, count in info["params"].items():
        param_nodes.append({
            "name": param_name,
            "params": {},
            "children": {},
            "total": count,
        })

    child_nodes = list(info["children"].values())

    # Sort by 'total' in descending order
    combined = param_nodes + child_nodes
    combined.sort(key=lambda x: x["total"], reverse=True)

    # Recursively print all children
    for child_info in combined:
        print_module_tree(child_info, full_path, indent + 2)


def compute_rms(tensors):
    """Compute the root mean square (RMS) of a list of tensors."""
    flattened = torch.cat([t.view(-1) for t in tensors if t is not None])
    if len(flattened) == 0:
        return torch.tensor(0.0)
    return torch.linalg.norm(flattened, ord=2) / (flattened.numel() ** 0.5)


def compute_global_norm(tensors):
    """Compute the global norm (L2 norm) across a list of tensors."""
    flattened = torch.cat([t.view(-1) for t in tensors if t is not None])
    if len(flattened) == 0:
        return torch.tensor(0.0)
    return torch.linalg.norm(flattened, ord=2)


def rpad(x, pad):
    for _ in range(pad):
        x = x.unsqueeze(-1)
    return x

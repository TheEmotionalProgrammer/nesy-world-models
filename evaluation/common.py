"""Helpers shared by the planning evaluations."""

import csv
import pathlib

import numpy as np
import torch
from PIL import Image
from tensordict import TensorDict

import utils.tools as tools


def batch_obs(obs, device):
    out = {}
    for key, value in obs.items():
        tensor = torch.as_tensor(value, device=device)
        if tensor.ndim == 0:
            tensor = tensor.unsqueeze(0)
        out[key] = tensor.unsqueeze(0)
    return TensorDict(out, batch_size=(1,))


def unwrap_env(env):
    while hasattr(env, "env"):
        env = env.env
    return env


def planning_frame(config, obs, env):
    """A top view of the environment if it has one, otherwise the observed image."""
    if not config.render:
        return None
    top_view = getattr(env, "debug_top_view", None)
    if callable(top_view):
        return top_view(show_goal=True, show_goal_threshold=True)
    return Image.fromarray(np.asarray(obs["image"], dtype=np.uint8))


def episode_gif_dir(project_root, config, default_subdir):
    if config.render_episode_gif_dir is not None:
        return pathlib.Path(config.render_episode_gif_dir).expanduser()
    return pathlib.Path(project_root) / "gifs" / default_subdir


def save_gif(frames, path, fps):
    path.parent.mkdir(parents=True, exist_ok=True)
    duration = int(round(1000 / max(float(fps), 1.0)))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=duration, loop=0)


def format_root_stats(stats):
    """Visits, values, and rewards of the root actions, most visited first."""
    ordered = sorted(stats.items(), key=lambda item: item[1]["visits"], reverse=True)
    return ", ".join(
        f"a{action}: visits={info['visits']} q={info['value']:.5f} r={info['reward']:.5f}"
        for action, info in ordered
    )


def write_rows_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# Parts of result file names.


def slugify(value):
    return tools.slugify(str(value))


def format_coord(value):
    number = float(value)
    prefix = "neg" if number < 0 else "pos"
    return prefix + f"{abs(number):g}".replace(".", "p")


def format_pos(pos):
    return "-".join(format_coord(v) for v in pos)


def format_pos_list(positions):
    return "__".join(format_pos(pos) for pos in positions)

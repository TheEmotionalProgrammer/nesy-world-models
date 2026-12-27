import pathlib

import torch
from omegaconf import OmegaConf, open_dict

import utils.tools as tools


def predicted_root_state(agent, state):
    predictions = agent.symbolic_predictions_from_state(state, use_frozen=True)
    if "logits" in predictions and "agent_x" in predictions["logits"] and "agent_y" in predictions["logits"]:
        pred_x = int(predictions["logits"]["agent_x"].argmax(dim=-1).item())
        pred_y = int(predictions["logits"]["agent_y"].argmax(dim=-1).item())
        return f"pred_root_pos=({pred_x}, {pred_y})"
    if "mean" in predictions:
        pred_x = float(predictions["mean"][0, 0].item())
        pred_y = float(predictions["mean"][0, 1].item())
        return f"pred_root_pos=({pred_x:.3f}, {pred_y:.3f})"
    if "logits" in predictions:
        box_keys = sorted(k for k in predictions["logits"] if k.endswith("_row"))
        if box_keys:
            pred_boxes = []
            for row_key in box_keys:
                box_idx = row_key.split("_")[1]
                col_key = f"box_{box_idx}_col"
                pred_row = int(predictions["logits"][row_key].argmax(dim=-1).item())
                pred_col = int(predictions["logits"][col_key].argmax(dim=-1).item())
                pred_boxes.append((pred_row, pred_col))
            pred_boxes = tuple(sorted(pred_boxes))
            return f"pred_root_box_pos={pred_boxes}"
    return "pred_root_state=unavailable"


def _set_nested_device(node, device):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "device":
                node[key] = device
            else:
                _set_nested_device(value, device)
    elif isinstance(node, list):
        for value in node:
            _set_nested_device(value, device)


def _resolve_device(requested):
    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if str(requested).startswith("cuda") and not torch.cuda.is_available():
        print(f"Requested device '{requested}' is unavailable. Falling back to CPU.")
        return "cpu"
    return str(requested)


def load_checkpoint_eval_config(config, checkpoint_path):
    """Load a checkpoint and restore the model/environment for its saved phase."""
    checkpoint_path = pathlib.Path(checkpoint_path).expanduser()
    checkpoint = tools.load_checkpoint(checkpoint_path, map_location="cpu")
    if "config" not in checkpoint:
        raise KeyError(f"Checkpoint does not contain a saved config: {checkpoint_path}")

    checkpoint_config = OmegaConf.create(checkpoint["config"])
    eval_config = OmegaConf.create(OmegaConf.to_container(config, resolve=False))
    actor_dist_config = OmegaConf.create(
        OmegaConf.to_container(config.model.actor.dist, resolve=False)
    )
    device = _resolve_device(str(config.device))
    with open_dict(eval_config):
        eval_config.model = OmegaConf.create(
            OmegaConf.to_container(checkpoint_config.model, resolve=False)
        )
        eval_config.env = OmegaConf.create(
            OmegaConf.to_container(checkpoint_config.env, resolve=False)
        )
        if (
            checkpoint_path.stem.endswith("_task2")
            and OmegaConf.select(checkpoint_config, "phases.task2.env") is not None
        ):
            eval_config.env = OmegaConf.merge(
                eval_config.env,
                checkpoint_config.phases.task2.env,
            )
        model = OmegaConf.to_container(eval_config.model, resolve=False)
        _set_nested_device(model, device)
        eval_config.model = OmegaConf.create(model)
        eval_config.model.actor.dist = actor_dist_config
        eval_config.device = device
        eval_config.model.device = device
        eval_config.model.compile = False
        eval_config.env.device = device
        eval_config.env.seed = int(config.seed)
        eval_config.env.parallel = "thread"
        eval_config.env.env_num = 1
        eval_config.env.eval_episode_num = 1
    return checkpoint, eval_config

import itertools
from dataclasses import dataclass

import numpy as np
import torch


def reset_default_parameters(module):
    for child in module.modules():
        reset = getattr(child, "reset_parameters", None)
        if callable(reset):
            reset()


@dataclass
class SymbolicVariable:
    name: str
    classes: int


def parse_restricted_states(config_value):
    if config_value is None:
        return None
    states = []
    for state in config_value:
        if len(state) != 2:
            raise ValueError(f"Each restricted supervision state must have length 2, got {state}.")
        states.append((int(state[0]), int(state[1])))
    return tuple(states)


def parse_restricted_coordinates(config_value):
    if config_value is None:
        return None
    states = []
    for state in config_value:
        if len(state) != 2:
            raise ValueError(f"Each restricted supervision coordinate must have length 2, got {state}.")
        states.append((float(state[0]), float(state[1])))
    return tuple(states)


def parse_restricted_state_percentage(config_value):
    if config_value is None:
        return None
    percentage = float(config_value)
    if not 0.0 <= percentage <= 100.0:
        raise ValueError(
            f"restricted_state_percentage must be between 0 and 100 inclusive, got {percentage}."
        )
    return percentage


def sample_restricted_states(valid_states, percentage, seed):
    if percentage is None:
        return None
    if len(valid_states) == 0 or percentage <= 0.0:
        return tuple()
    sample_count = int(round(len(valid_states) * (percentage / 100.0)))
    sample_count = max(1, sample_count)
    sample_count = min(sample_count, len(valid_states))
    if sample_count == len(valid_states):
        return tuple(valid_states)
    rng = np.random.default_rng(int(seed))
    indices = np.sort(rng.choice(len(valid_states), size=sample_count, replace=False))
    return tuple(valid_states[int(index)] for index in indices)


def resolve_restricted_supervision_states(symbolic_config, valid_states, seed):
    restricted_states = parse_restricted_states(getattr(symbolic_config.supervision, "restricted_states", None))
    restricted_state_percentage = parse_restricted_state_percentage(
        getattr(symbolic_config.supervision, "restricted_state_percentage", None)
    )
    if restricted_states is not None and restricted_state_percentage is not None:
        raise ValueError("Use either restricted_states or restricted_state_percentage, not both.")
    if restricted_state_percentage is None:
        return restricted_states, False
    return sample_restricted_states(valid_states, restricted_state_percentage, seed), True


def resolve_minigrid_restricted_supervision_states(symbolic_config, valid_states, seed):
    return resolve_restricted_supervision_states(symbolic_config, valid_states, seed)


def fourrooms_valid_symbolic_positions(room_width, room_height, doorway_width):
    width = 2 * int(room_width) + 1
    height = 2 * int(room_height) + 1
    doorway_row_width = max(1, min(int(doorway_width), int(room_height)))
    doorway_col_width = max(1, min(int(doorway_width), int(room_width)))
    doorway_row_start = (int(room_height) - doorway_row_width) // 2
    doorway_col_start = (int(room_width) - doorway_col_width) // 2
    doorway_rows = tuple(range(doorway_row_start, doorway_row_start + doorway_row_width))
    doorway_cols = tuple(range(doorway_col_start, doorway_col_start + doorway_col_width))
    sep_x = int(room_width)
    sep_y = int(room_height)
    openings = {
        *((sep_x, y) for y in doorway_rows),
        *((sep_x, sep_y + 1 + y) for y in doorway_rows),
        *((x, sep_y) for x in doorway_cols),
        *((sep_x + 1 + x, sep_y) for x in doorway_cols),
    }
    blocked = {(sep_x, y) for y in range(height)} | {(x, sep_y) for x in range(width)}
    blocked -= openings
    return tuple((x, y) for y, x in itertools.product(range(height), range(width)) if (x, y) not in blocked)


def expected_binary_reward(success_prob, outside_penalty, goal_reward=1.0):
    if outside_penalty <= 0.0 and goal_reward == 1.0:
        return success_prob
    return (goal_reward + outside_penalty) * success_prob - outside_penalty


def pairwise_js_from_logits(logits):
    probs = torch.softmax(logits, dim=-1)
    log_probs = torch.log_softmax(logits, dim=-1)
    member_count = logits.shape[0]
    if member_count < 2:
        return torch.zeros_like(logits[0, ..., 0])
    values = []
    for i in range(member_count):
        for j in range(i + 1, member_count):
            p = probs[i]
            q = probs[j]
            log_p = log_probs[i]
            log_q = log_probs[j]
            m = 0.5 * (p + q)
            log_m = torch.log(torch.clamp(m, min=1e-6))
            kl_pm = torch.sum(p * (log_p - log_m), dim=-1)
            kl_qm = torch.sum(q * (log_q - log_m), dim=-1)
            values.append(0.5 * (kl_pm + kl_qm))
    return torch.stack(values, dim=0).mean(dim=0)


def pairwise_symmetric_kl_diag_normal(means, stds):
    member_count = means.shape[0]
    if member_count < 2:
        return torch.zeros_like(means[0, ..., 0])
    values = []
    var = stds.square()
    log_var = torch.log(torch.clamp(var, min=1e-6))
    for i in range(member_count):
        for j in range(i + 1, member_count):
            mean_i, mean_j = means[i], means[j]
            var_i, var_j = var[i], var[j]
            log_var_i, log_var_j = log_var[i], log_var[j]
            kl_ij = 0.5 * torch.sum(log_var_j - log_var_i + (var_i + (mean_i - mean_j).square()) / var_j - 1.0, dim=-1)
            kl_ji = 0.5 * torch.sum(log_var_i - log_var_j + (var_j + (mean_i - mean_j).square()) / var_i - 1.0, dim=-1)
            values.append(0.5 * (kl_ij + kl_ji))
    return torch.stack(values, dim=0).mean(dim=0)


def parse_entropy_config(symbolic_config):
    entropy_config = getattr(symbolic_config, "entropy", None)
    weight = float(getattr(entropy_config, "weight", 0.0))
    if weight < 0.0:
        raise ValueError(f"model.symbolic.entropy.weight must be non-negative, got {weight}.")
    target = float(getattr(entropy_config, "target", 0.5))
    if not 0.0 <= target <= 1.0:
        raise ValueError(
            "model.symbolic.entropy.target must be in [0, 1] because it is a "
            f"normalized entropy floor, got {target}."
        )
    return {
        "enabled": bool(getattr(entropy_config, "enabled", False)),
        "weight": weight,
        "normalize": bool(getattr(entropy_config, "normalize", True)),
        "target": target,
    }


def categorical_symbolic_entropy_loss(predictions, variables, weight, normalize, eps=1e-6):
    entropies = []
    normalized_entropies = []
    for var in variables:
        probs = predictions["probs"][var.name]
        entropy = -(probs * torch.log(torch.clamp(probs, min=eps))).sum(dim=-1)
        entropies.append(entropy)
        normalized_entropies.append(entropy / np.log(float(var.classes)))
    entropy_mean = torch.stack(entropies, dim=0).mean()
    normalized_entropy_mean = torch.stack(normalized_entropies, dim=0).mean()
    objective = normalized_entropy_mean if normalize else entropy_mean
    loss = -float(weight) * objective
    return loss, {
        "sym_entropy_mean": entropy_mean,
        "sym_entropy_normalized_mean": normalized_entropy_mean,
        "sym_entropy_loss": loss,
        "sym_entropy_enabled": torch.ones((), device=loss.device, dtype=torch.float32),
    }

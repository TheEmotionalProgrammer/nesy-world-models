import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import networks
import utils.distributions as dists
from nesy.symbolic.common import (
    expected_binary_reward,
    parse_entropy_config,
    parse_restricted_coordinates,
    parse_restricted_state_percentage,
    pairwise_symmetric_kl_diag_normal,
    reset_default_parameters,
    resolve_restricted_supervision_states,
    sample_restricted_states,
)
from nesy.symbolic.discrete import DiscretePositionSymbolicModel


class MiniWorldEmptyRoomSymbolicModel(DiscretePositionSymbolicModel):
    def __init__(self, env_config, symbolic_config, sym_feat_size):
        width = int(env_config.discrete_width)
        height = int(env_config.discrete_height)
        goal_pos = getattr(env_config, "goal_pos", None)
        if goal_pos is None:
            goal_pos = (width - 1, height - 1)
        valid_states = tuple((x, y) for y in range(height) for x in range(width))
        restricted_states, sampled_restricted_states = resolve_restricted_supervision_states(
            symbolic_config, valid_states, getattr(env_config, "seed", 0)
        )
        super().__init__(
            symbolic_config,
            sym_feat_size,
            width=width,
            height=height,
            goal_visible=bool(getattr(env_config, "goal_visible", True)),
            default_reward_spec={
                "kind": "reach_goal",
                "goal_symbolic_pos": (int(goal_pos[0]), int(goal_pos[1])),
                "reward_outside_penalty": float(getattr(env_config, "reward_outside_penalty", 0.0)),
            },
            restricted_supervision_states=restricted_states,
            sampled_restricted_states=sampled_restricted_states,
        )


class MiniWorldFourRoomsDiscreteSymbolicModel(DiscretePositionSymbolicModel):
    def __init__(self, env_config, symbolic_config, sym_feat_size):
        width = 2 * int(getattr(env_config, "room_width", 3))
        height = 2 * int(getattr(env_config, "room_height", 3))
        goal_pos = getattr(env_config, "goal_pos", None)
        if goal_pos is None:
            goal_pos = (width - 1, 0)
        valid_states = tuple((x, y) for y in range(height) for x in range(width))
        restricted_states, sampled_restricted_states = resolve_restricted_supervision_states(
            symbolic_config, valid_states, getattr(env_config, "seed", 0)
        )
        super().__init__(
            symbolic_config,
            sym_feat_size,
            width=width,
            height=height,
            goal_visible="hidden_goal" not in str(env_config.task),
            default_reward_spec={
                "kind": "reach_goal",
                "goal_symbolic_pos": (int(goal_pos[0]), int(goal_pos[1])),
                "reward_outside_penalty": float(getattr(env_config, "reward_outside_penalty", 0.0)),
            },
            restricted_supervision_states=restricted_states,
            sampled_restricted_states=sampled_restricted_states,
        )


class MiniWorldContinuousRoomSymbolicModel(nn.Module):
    def __init__(self, env_config, symbolic_config, sym_feat_size):
        super().__init__()
        task = str(env_config.task).split("_", 1)[1]
        default_room_size = 10.0 if task in {"oneroom_binary", "oneroom_binary_hidden_goal"} else 6.0
        self.room_size = float(getattr(env_config, "room_size", default_room_size))
        goal_pos = getattr(env_config, "goal_pos", None)
        if goal_pos is None:
            if task in {"fourrooms_binary", "fourrooms_binary_hidden_goal"}:
                goal_pos = (self.room_size, -self.room_size)
            else:
                goal_pos = (self.room_size - 1.0, self.room_size - 1.0)
        self.goal_x = float(goal_pos[0])
        self.goal_y = float(goal_pos[1])
        self._goal_visible = bool(getattr(env_config, "goal_visible", True))
        if task.endswith("hidden_goal"):
            self._goal_visible = False
        self._goal_box_size = float(getattr(env_config, "goal_box_size", 0.8))
        self._agent_radius = float(getattr(env_config, "agent_radius", 0.4))
        self._forward_step = float(getattr(env_config, "forward_step", 0.15))
        self._goal_threshold = 0.5 * self._goal_box_size + self._agent_radius + 1.1 * self._forward_step
        self._reward_outside_penalty = float(getattr(env_config, "reward_outside_penalty", 0.0))
        gaussian_config = getattr(getattr(symbolic_config, "position_head", None), "gaussian", None)
        self._min_std = float(getattr(gaussian_config, "min_std", 0.05))
        max_std = getattr(gaussian_config, "max_std", 2.0)
        self._max_std = None if max_std is None else float(max_std)
        if self._min_std <= 0.0:
            raise ValueError(f"position_head.gaussian.min_std must be positive, got {self._min_std}.")
        if self._max_std is not None and self._max_std <= self._min_std:
            raise ValueError(
                "position_head.gaussian.max_std must be greater than min_std, "
                f"got {self._max_std} <= {self._min_std}."
            )
        self._eps = 1e-6
        self._wall_gap = float(getattr(env_config, "wall_gap", 1.0))
        if task in {"fourrooms_binary", "fourrooms_binary_hidden_goal"}:
            extent = self._wall_gap + self.room_size
            self._coord_min = -extent
            self._coord_max = extent
        else:
            self._coord_min = 0.0
            self._coord_max = self.room_size
        self._supervision_init = float(symbolic_config.supervision.init_weight)
        self._supervision_final = float(symbolic_config.supervision.final_weight)
        self._supervision_anneal_steps = int(symbolic_config.supervision.anneal_steps)
        self._supervision_enabled = bool(getattr(symbolic_config.supervision, "enabled", True))
        self._supervision_kind = str(getattr(symbolic_config.supervision, "kind", "direct"))
        self._restricted_supervision_regions = self._resolve_restricted_supervision_regions(
            task,
            symbolic_config,
            getattr(env_config, "seed", 0),
        )
        entropy_config = parse_entropy_config(symbolic_config)
        self._entropy_enabled = entropy_config["enabled"]
        self._entropy_weight = entropy_config["weight"]
        self._entropy_target = entropy_config["target"]
        if self._entropy_enabled and self._entropy_weight > 0.0 and self._max_std is None:
            raise ValueError(
                "Continuous MiniWorld entropy regularization requires "
                "model.symbolic.position_head.gaussian.max_std to be finite."
            )
        self._default_reward_spec = {
            "kind": "reach_goal",
            "goal_pos": (self.goal_x, self.goal_y),
            "goal_threshold": self._goal_threshold,
            "reward_outside_penalty": self._reward_outside_penalty,
        }
        self._active_reward_spec = dict(self._default_reward_spec)

        self.predictor = networks.MLP(symbolic_config.predictor, sym_feat_size)
        self.head = nn.Linear(self.predictor.out_dim, 4, bias=True)

    def reset_parameters(self):
        reset_default_parameters(self.predictor)
        reset_default_parameters(self.head)

    def _resolve_restricted_supervision_regions(self, task, symbolic_config, seed):
        explicit_regions = parse_restricted_coordinates(
            getattr(symbolic_config.supervision, "restricted_states", None)
        )
        percentage = parse_restricted_state_percentage(
            getattr(symbolic_config.supervision, "restricted_state_percentage", None)
        )
        if explicit_regions is not None and percentage is not None:
            raise ValueError("Use either restricted_states or restricted_state_percentage, not both.")
        if percentage is None:
            return explicit_regions
        grid_size = getattr(symbolic_config.supervision, "restricted_coordinate_grid_size", None)
        if grid_size is None:
            grid_size = max(1, int(round(self.room_size)))
        grid_size = int(grid_size)
        if grid_size <= 0:
            raise ValueError(f"restricted_coordinate_grid_size must be positive, got {grid_size}.")
        valid_regions = self._continuous_supervision_grid(task, grid_size)
        return sample_restricted_states(valid_regions, percentage, seed)

    def _continuous_supervision_grid(self, task, grid_size):
        def centers(low, high):
            span = float(high) - float(low)
            return tuple(float(low) + (idx + 0.5) * span / grid_size for idx in range(grid_size))

        if task in {"fourrooms_binary", "fourrooms_binary_hidden_goal"}:
            gap = self._wall_gap
            room = self.room_size
            rooms = (
                (-(gap + room), -gap, gap, gap + room),
                (gap, gap + room, gap, gap + room),
                (gap, gap + room, -(gap + room), -gap),
                (-(gap + room), -gap, -(gap + room), -gap),
            )
            return tuple(
                (x, y)
                for x0, x1, y0, y1 in rooms
                for y in centers(y0, y1)
                for x in centers(x0, x1)
            )

        return tuple(
            (x, y)
            for y in centers(0.0, self.room_size)
            for x in centers(0.0, self.room_size)
        )

    def forward(self, feat):
        hidden = self.predictor(feat)
        stats = self.head(hidden)
        mean, raw_std = torch.chunk(stats, 2, dim=-1)
        std = F.softplus(raw_std) + self._min_std
        if self._max_std is not None:
            std = torch.clamp(std, max=self._max_std)
        return {"feat": feat, "hidden": hidden, "mean": mean, "std": std, "raw_std": raw_std}

    def symexplore_head_spec(self):
        return ({"type": "normal", "name": "agent_pos", "dim": 2, "min_std": self._min_std},)

    def symexplore_target(self, data):
        if "agent_pos" not in data:
            raise KeyError("SymExplore requires 'agent_pos' in the observation dict.")
        return {"normal": {"agent_pos": data["agent_pos"].to(dtype=torch.float32)}}

    def symexplore_training_loss(self, prediction, target):
        mean = prediction["normal"]["agent_pos"]["mean"]
        std = prediction["normal"]["agent_pos"]["std"]
        target_pos = target["normal"]["agent_pos"]
        normal = torch.distributions.Normal(mean, std)
        return -normal.log_prob(target_pos).sum(dim=-1).mean()

    def symexplore_disagreement(self, predictions):
        means = torch.stack([pred["normal"]["agent_pos"]["mean"] for pred in predictions], dim=0)
        stds = torch.stack([pred["normal"]["agent_pos"]["std"] for pred in predictions], dim=0)
        return pairwise_symmetric_kl_diag_normal(means, stds).unsqueeze(-1)

    def default_reward_spec(self):
        return dict(self._default_reward_spec)

    def active_reward_spec(self):
        return dict(self._active_reward_spec)

    def set_reward_spec(self, reward_spec=None, goal_pos=None, goal_symbolic_pos=None):
        if reward_spec is None:
            reward_spec = {}
        merged_reward_spec = dict(self._default_reward_spec)
        merged_reward_spec.update(dict(reward_spec))
        if goal_pos is not None:
            merged_reward_spec["goal_pos"] = tuple(float(v) for v in goal_pos)
        if goal_symbolic_pos is not None:
            merged_reward_spec["goal_pos"] = tuple(float(v) for v in goal_symbolic_pos)
        self._validate_reward_spec(merged_reward_spec)
        self._active_reward_spec = merged_reward_spec

    def reward_prob(self, predictions, reward_spec=None):
        reward_spec = self._resolve_reward_spec(reward_spec)
        goal = torch.tensor(reward_spec["goal_pos"], device=predictions["mean"].device, dtype=torch.float32)
        threshold = float(reward_spec["goal_threshold"])
        mean = predictions["mean"].to(dtype=torch.float32)
        std = predictions["std"].to(dtype=torch.float32)

        sqrt_two = float(np.sqrt(2.0))

        def gaussian_cdf(z):
            return 0.5 * (1.0 + torch.erf(z / sqrt_two))

        x_low = goal[0] - threshold
        x_high = goal[0] + threshold
        y_low = goal[1] - threshold
        y_high = goal[1] + threshold

        z_x_low = (x_low - mean[..., 0]) / std[..., 0]
        z_x_high = (x_high - mean[..., 0]) / std[..., 0]
        z_y_low = (y_low - mean[..., 1]) / std[..., 1]
        z_y_high = (y_high - mean[..., 1]) / std[..., 1]
        x_prob = torch.clamp(gaussian_cdf(z_x_high) - gaussian_cdf(z_x_low), min=0.0, max=1.0)
        y_prob = torch.clamp(gaussian_cdf(z_y_high) - gaussian_cdf(z_y_low), min=0.0, max=1.0)
        success_prob = x_prob * y_prob
        return torch.clamp(success_prob.to(dtype=torch.float32), min=self._eps, max=1.0 - self._eps)

    def reward_dist(self, predictions, reward_spec=None):
        reward_spec = self._resolve_reward_spec(reward_spec)
        rewards = self.reward_prob(predictions, reward_spec=reward_spec)
        penalty = float(reward_spec.get("reward_outside_penalty", 0.0))
        if penalty > 0.0:
            return dists.mse(expected_binary_reward(rewards, penalty).unsqueeze(-1))
        logits = torch.logit(torch.clamp(rewards.unsqueeze(-1), min=self._eps, max=1.0 - self._eps))
        return dists.binary(logits)

    def reward_target(self, data):
        if float(self._active_reward_spec.get("reward_outside_penalty", 0.0)) > 0.0:
            return data["reward"].to(dtype=torch.float32)
        return (data["reward"] > 0).to(dtype=torch.float32)

    def reward_from_observation(self, data, reward_spec=None):
        if "agent_pos" not in data:
            raise KeyError("Computing symbolic reward from observations requires 'agent_pos' in the observation dict.")
        reward_spec = self._resolve_reward_spec(reward_spec)
        pos = data["agent_pos"].to(dtype=torch.float32)
        return self._reward_from_continuous_pos(pos, reward_spec)

    def supervision_scale(self, update_step):
        if not self._supervision_enabled:
            return 0.0
        if self._supervision_anneal_steps <= 0:
            return self._supervision_final
        progress = min(float(update_step) / float(self._supervision_anneal_steps), 1.0)
        return self._supervision_init + progress * (self._supervision_final - self._supervision_init)

    def should_use_supervision(self):
        return self._supervision_enabled

    def supervision_loss(self, predictions, data):
        if self._supervision_kind != "direct":
            raise NotImplementedError("Continuous MiniWorld symbolic supervision currently supports only 'direct'.")
        return self._direct_supervision_loss(predictions, data)

    def symbolic_entropy_enabled(self):
        return self._entropy_enabled and self._entropy_weight > 0.0

    def entropy_loss(self, predictions):
        std = predictions["std"]
        zero = std.new_zeros(())
        if not self.symbolic_entropy_enabled():
            return zero, {
                "sym_entropy_mean": zero,
                "sym_entropy_normalized_mean": zero,
                "sym_entropy_deficit_mean": zero,
                "sym_entropy_loss": zero,
                "sym_entropy_enabled": zero,
                "sym_entropy_unsupported": zero,
            }

        # A Gaussian's differential entropy is unbounded. Normalize log(std)
        # between the configured finite bounds, then penalize only entropy below
        # the target floor. This keeps the regularizer from driving std to its
        # maximum after the desired uncertainty has been reached.
        log_std = torch.log(torch.clamp(std, min=self._min_std, max=self._max_std))
        log_min_std = float(np.log(self._min_std))
        log_max_std = float(np.log(self._max_std))
        normalized_entropy = torch.clamp(
            (log_std - log_min_std) / (log_max_std - log_min_std),
            min=0.0,
            max=1.0,
        )
        entropy_deficit = F.relu(self._entropy_target - normalized_entropy)
        loss = self._entropy_weight * entropy_deficit.square().mean()
        entropy = log_std + 0.5 * float(np.log(2.0 * np.pi * np.e))
        return loss, {
            "sym_entropy_mean": entropy.mean(),
            "sym_entropy_normalized_mean": normalized_entropy.mean(),
            "sym_entropy_deficit_mean": entropy_deficit.mean(),
            "sym_entropy_loss": loss,
            "sym_entropy_enabled": std.new_ones(()),
            "sym_entropy_unsupported": zero,
        }

    def render_predictions(self, predictions, data, cell_size=16):
        if "agent_pos" not in data:
            raise KeyError("Rendering symbolic predictions requires 'agent_pos' in the observation dict.")
        reward_spec = self._resolve_reward_spec(None)
        batch_shape = predictions["mean"].shape[:-1]
        canvas = torch.zeros(
            *batch_shape,
            cell_size * 8,
            cell_size * 8,
            3,
            device=predictions["mean"].device,
            dtype=torch.float32,
        )

        def to_px(pos):
            coord_span = max(self._coord_max - self._coord_min, 1.0)
            scale = (cell_size * 8 - 1) / coord_span
            x = (torch.clamp(pos[..., 0], self._coord_min, self._coord_max) - self._coord_min) * scale
            y = (torch.clamp(pos[..., 1], self._coord_min, self._coord_max) - self._coord_min) * scale
            return x.round().long(), y.round().long()

        pred_x, pred_y = to_px(predictions["mean"])
        true_x, true_y = to_px(data["agent_pos"].to(dtype=torch.float32))

        goal = torch.tensor(reward_spec["goal_pos"], device=canvas.device, dtype=torch.float32)
        threshold = float(reward_spec["goal_threshold"])
        goal_x, goal_y = to_px(goal)
        gx, gy = int(goal_x), int(goal_y)
        canvas[
            ...,
            max(gy - 3, 0) : min(gy + 4, canvas.shape[-3]),
            max(gx - 3, 0) : min(gx + 4, canvas.shape[-2]),
            1,
        ] = 0.6
        grid_y = torch.arange(canvas.shape[-3], device=canvas.device, dtype=torch.float32)
        grid_x = torch.arange(canvas.shape[-2], device=canvas.device, dtype=torch.float32)
        yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
        scale = (cell_size * 8 - 1) / max(self._coord_max - self._coord_min, 1.0)
        threshold_px = threshold * scale
        dx = torch.abs(xx - goal_x)
        dy = torch.abs(yy - goal_y)
        fill_mask = (dx <= threshold_px) & (dy <= threshold_px)
        ring_eps = 1.5
        ring_mask = (
            ((torch.abs(dx - threshold_px) <= ring_eps) & (dy <= threshold_px + ring_eps))
            | ((torch.abs(dy - threshold_px) <= ring_eps) & (dx <= threshold_px + ring_eps))
        )
        green = canvas[..., 1]
        fill_overlay = torch.full_like(green, 0.12)
        ring_overlay = torch.full_like(green, 0.8)
        green = torch.where(fill_mask, torch.maximum(green, fill_overlay), green)
        green = torch.where(ring_mask, ring_overlay, green)
        canvas[..., 1] = green

        batch_ranges = [torch.arange(s, device=canvas.device) for s in batch_shape]
        iterator = (
            torch.cartesian_prod(*batch_ranges)
            if batch_ranges
            else torch.zeros((1, 0), dtype=torch.long, device=canvas.device)
        )
        for index in iterator:
            idx = tuple(index.tolist())
            px, py = int(pred_x[idx]), int(pred_y[idx])
            tx, ty = int(true_x[idx]), int(true_y[idx])
            canvas[
                idx
                + (
                    slice(max(py - 2, 0), min(py + 3, canvas.shape[-3])),
                    slice(max(px - 2, 0), min(px + 3, canvas.shape[-2])),
                    0,
                )
            ] = 1.0
            canvas[
                idx
                + (
                    slice(max(ty - 2, 0), min(ty + 3, canvas.shape[-3])),
                    slice(max(tx - 2, 0), min(tx + 3, canvas.shape[-2])),
                    slice(None),
                )
            ] = 1.0
        return torch.clamp(canvas, 0.0, 1.0)

    def _direct_supervision_loss(self, predictions, data):
        if "agent_pos" not in data:
            raise KeyError("Symbolic supervision requires 'agent_pos' in the observation dict.")
        target = data["agent_pos"].to(dtype=torch.float32)
        pred = predictions["mean"]
        normal = torch.distributions.Normal(pred, predictions["std"])
        loss = -normal.log_prob(target).sum(dim=-1)
        mask = self._supervision_mask(target)
        if not torch.any(mask):
            zero = torch.tensor(0.0, device=loss.device)
            return zero, {
                "sym_mae_x": zero,
                "sym_mae_y": zero,
                "sym_std_x": predictions["std"][..., 0].mean(),
                "sym_std_y": predictions["std"][..., 1].mean(),
                "sym_std_mean": predictions["std"].mean(),
                "sym_supervision_coverage": zero,
            }
        with torch.no_grad():
            mae = torch.abs(pred - target)
            x_mae = mae[..., 0][mask].mean()
            y_mae = mae[..., 1][mask].mean()
            std_x = predictions["std"][..., 0].mean()
            std_y = predictions["std"][..., 1].mean()
            std_mean = predictions["std"].mean()
            coverage = mask.to(torch.float32).mean()
        return loss[mask].mean(), {
            "sym_mae_x": x_mae,
            "sym_mae_y": y_mae,
            "sym_std_x": std_x,
            "sym_std_y": std_y,
            "sym_std_mean": std_mean,
            "sym_supervision_coverage": coverage,
        }

    def _supervision_mask(self, target):
        if self._restricted_supervision_regions is None:
            return torch.ones(target.shape[:-1], dtype=torch.bool, device=target.device)
        centers = torch.tensor(self._restricted_supervision_regions, dtype=target.dtype, device=target.device)
        delta = torch.abs(target.unsqueeze(-2) - centers)
        return torch.all(delta < self._goal_threshold, dim=-1).any(dim=-1)

    def _resolve_reward_spec(self, reward_spec):
        if reward_spec is None:
            reward_spec = self._active_reward_spec
        reward_spec = dict(reward_spec)
        if "kind" not in reward_spec:
            reward_spec["kind"] = "reach_goal"
        self._validate_reward_spec(reward_spec)
        return reward_spec

    def _validate_reward_spec(self, reward_spec):
        if reward_spec.get("kind", "reach_goal") != "reach_goal":
            raise NotImplementedError(f"Unsupported symbolic reward kind '{reward_spec['kind']}'.")
        if float(reward_spec.get("reward_outside_penalty", 0.0)) < 0.0:
            raise ValueError("reward_outside_penalty must be non-negative.")
        if "goal_pos" not in reward_spec:
            raise KeyError("Reward spec must define 'goal_pos'.")
        if float(reward_spec.get("goal_threshold", 0.0)) <= 0.0:
            raise ValueError("goal_threshold must be positive.")

    def _reward_from_continuous_pos(self, pos, reward_spec):
        goal = torch.tensor(reward_spec["goal_pos"], device=pos.device, dtype=torch.float32)
        delta = torch.abs(pos - goal)
        reached = torch.all(delta < float(reward_spec["goal_threshold"]), dim=-1)
        penalty = float(reward_spec.get("reward_outside_penalty", 0.0))
        reward = torch.where(
            reached,
            torch.ones_like(reached, dtype=torch.float32),
            torch.full_like(reached, -penalty, dtype=torch.float32),
        )
        return reward.unsqueeze(-1)

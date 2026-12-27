import torch
import torch.nn.functional as F
from torch import nn

import networks
import utils.distributions as dists
from nesy.symbolic.common import (
    SymbolicVariable,
    categorical_symbolic_entropy_loss,
    expected_binary_reward,
    pairwise_js_from_logits,
    parse_entropy_config,
    reset_default_parameters,
)


class DiscretePositionSymbolicModel(nn.Module):
    def __init__(
        self,
        symbolic_config,
        sym_feat_size,
        *,
        width,
        height,
        goal_visible,
        default_reward_spec,
        restricted_supervision_states=None,
        sampled_restricted_states=False,
        allow_gaussian_position_head=False,
    ):
        super().__init__()
        self.width = int(width)
        self.height = int(height)
        self.goal_x = int(default_reward_spec["goal_symbolic_pos"][0])
        self.goal_y = int(default_reward_spec["goal_symbolic_pos"][1])
        self._goal_visible = bool(goal_visible)
        self.variables = (
            SymbolicVariable("agent_x", self.width),
            SymbolicVariable("agent_y", self.height),
        )
        self._eps = 1e-6
        self._reward_kind = str(default_reward_spec["kind"])
        self._supervision_init = float(symbolic_config.supervision.init_weight)
        self._supervision_final = float(symbolic_config.supervision.final_weight)
        self._supervision_anneal_steps = int(symbolic_config.supervision.anneal_steps)
        self._supervision_enabled = bool(getattr(symbolic_config.supervision, "enabled", True))
        self._supervision_kind = str(getattr(symbolic_config.supervision, "kind", "direct"))
        position_head_config = getattr(symbolic_config, "position_head", None)
        self._position_head_kind = str(getattr(position_head_config, "kind", "categorical")).lower()
        self._gaussian_position_head_kinds = {"gaussian_cdf", "gaussian_softmax"}
        if self._position_head_kind not in {"categorical", *self._gaussian_position_head_kinds}:
            raise ValueError(
                f"Unsupported model.symbolic.position_head.kind '{self._position_head_kind}'. "
                "Expected one of: categorical, gaussian_cdf, gaussian_softmax."
            )
        if self._position_head_kind in self._gaussian_position_head_kinds and not allow_gaussian_position_head:
            raise ValueError("Gaussian symbolic position heads are currently supported only for MiniGrid.")
        gaussian_config = getattr(position_head_config, "gaussian", None)
        self._gaussian_min_std = float(getattr(gaussian_config, "min_std", 0.05))
        self._gaussian_max_std = getattr(gaussian_config, "max_std", 2.0)
        self._gaussian_max_std = None if self._gaussian_max_std is None else float(self._gaussian_max_std)
        self._gaussian_std_reg_weight = float(getattr(gaussian_config, "std_reg_weight", 0.0))
        if self._gaussian_min_std <= 0.0:
            raise ValueError(f"position_head.gaussian.min_std must be positive, got {self._gaussian_min_std}.")
        if self._gaussian_max_std is not None and self._gaussian_max_std < self._gaussian_min_std:
            raise ValueError(
                "position_head.gaussian.max_std must be >= min_std when set, "
                f"got {self._gaussian_max_std} < {self._gaussian_min_std}."
            )
        if self._gaussian_std_reg_weight < 0.0:
            raise ValueError(
                f"position_head.gaussian.std_reg_weight must be non-negative, got {self._gaussian_std_reg_weight}."
            )
        entropy_config = parse_entropy_config(symbolic_config)
        self._entropy_enabled = entropy_config["enabled"]
        self._entropy_weight = entropy_config["weight"]
        self._entropy_normalize = entropy_config["normalize"]
        self._restricted_supervision_states = restricted_supervision_states
        self._anchor_exclusion_weight = float(
            getattr(symbolic_config.supervision, "anchor_exclusion_weight", 0.0)
        )
        if sampled_restricted_states:
            self._anchor_exclusion_weight = 0.0
        transition_config = getattr(symbolic_config.supervision, "transition", None)
        self._forward_action_idx = int(getattr(transition_config, "forward_action_idx", 2))
        self._default_reward_spec = dict(default_reward_spec)
        self._active_reward_spec = dict(default_reward_spec)
        self._reward_map = self._build_reward_map()

        self.predictor = networks.MLP(symbolic_config.predictor, sym_feat_size)
        if self._position_head_kind in self._gaussian_position_head_kinds:
            self.gaussian_head = nn.Linear(self.predictor.out_dim, 4, bias=True)
        else:
            self.heads = nn.ModuleDict(
                {var.name: nn.Linear(self.predictor.out_dim, var.classes, bias=True) for var in self.variables}
            )

    def reset_parameters(self):
        reset_default_parameters(self.predictor)
        if self._position_head_kind in self._gaussian_position_head_kinds:
            reset_default_parameters(self.gaussian_head)
        else:
            reset_default_parameters(self.heads)

    def forward(self, feat):
        hidden = self.predictor(feat)
        if self._position_head_kind in self._gaussian_position_head_kinds:
            return self._gaussian_forward(feat, hidden)
        logits = {name: head(hidden) for name, head in self.heads.items()}
        probs = {name: torch.softmax(logit, dim=-1) for name, logit in logits.items()}
        return {"feat": feat, "hidden": hidden, "logits": logits, "probs": probs}

    def _gaussian_forward(self, feat, hidden):
        stats = self.gaussian_head(hidden)
        raw_mean, raw_std = torch.chunk(stats, 2, dim=-1)
        mean_x = torch.sigmoid(raw_mean[..., 0]) * max(self.width - 1, 0)
        mean_y = torch.sigmoid(raw_mean[..., 1]) * max(self.height - 1, 0)
        mean = torch.stack([mean_x, mean_y], dim=-1)
        std = F.softplus(raw_std) + self._gaussian_min_std
        if self._gaussian_max_std is not None:
            std = torch.clamp(std, max=self._gaussian_max_std)
        if self._position_head_kind == "gaussian_cdf":
            probs = {
                "agent_x": self._gaussian_cdf_cell_probs(mean[..., 0], std[..., 0], self.width),
                "agent_y": self._gaussian_cdf_cell_probs(mean[..., 1], std[..., 1], self.height),
            }
        elif self._position_head_kind == "gaussian_softmax":
            probs = {
                "agent_x": self._gaussian_softmax_cell_probs(mean[..., 0], std[..., 0], self.width),
                "agent_y": self._gaussian_softmax_cell_probs(mean[..., 1], std[..., 1], self.height),
            }
        else:
            raise RuntimeError(f"Unexpected Gaussian position head kind '{self._position_head_kind}'.")
        logits = {
            name: torch.log(torch.clamp(prob, min=self._eps))
            for name, prob in probs.items()
        }
        return {
            "feat": feat,
            "hidden": hidden,
            "mean": mean,
            "std": std,
            "raw_std": raw_std,
            "logits": logits,
            "probs": probs,
        }

    def _gaussian_cdf_cell_probs(self, mean, std, classes):
        out_dtype = mean.dtype
        compute_dtype = torch.float64 if mean.dtype == torch.float64 else torch.float32
        mean = mean.to(dtype=compute_dtype)
        std = std.to(dtype=compute_dtype)
        edges = torch.arange(classes, device=mean.device, dtype=compute_dtype)
        lower = edges - 0.5
        upper = edges + 0.5
        sqrt2 = torch.sqrt(torch.tensor(2.0, device=mean.device, dtype=compute_dtype))
        upper_z = (upper - mean.unsqueeze(-1)) / torch.clamp(std.unsqueeze(-1), min=self._eps)
        lower_z = (lower - mean.unsqueeze(-1)) / torch.clamp(std.unsqueeze(-1), min=self._eps)
        upper_cdf = 0.5 * (1.0 + torch.erf(upper_z / sqrt2))
        lower_cdf = 0.5 * (1.0 + torch.erf(lower_z / sqrt2))
        lower_cdf = lower_cdf.clone()
        upper_cdf = upper_cdf.clone()
        lower_cdf[..., 0] = 0.0
        upper_cdf[..., -1] = 1.0
        probs = upper_cdf - lower_cdf
        probs = torch.clamp(probs, min=0.0) + self._eps
        probs = probs / torch.clamp(probs.sum(dim=-1, keepdim=True), min=self._eps)
        return probs.to(dtype=out_dtype)

    def _gaussian_softmax_cell_probs(self, mean, std, classes):
        out_dtype = mean.dtype
        mean = mean.to(dtype=torch.float32)
        std = torch.clamp(std.to(dtype=torch.float32), min=self._eps)
        centers = torch.arange(classes, device=mean.device, dtype=torch.float32)
        logits = -0.5 * torch.square((centers - mean.unsqueeze(-1)) / std.unsqueeze(-1))
        probs = torch.softmax(logits, dim=-1)
        probs = probs + self._eps
        probs = probs / torch.clamp(probs.sum(dim=-1, keepdim=True), min=self._eps)
        return probs.to(dtype=out_dtype)

    def symexplore_head_spec(self):
        return tuple({"type": "categorical", "name": var.name, "classes": var.classes} for var in self.variables)

    def symexplore_target(self, data):
        if "agent_pos" not in data:
            raise KeyError("SymExplore requires 'agent_pos' in the observation dict.")
        targets = self._to_symbolic_pos(data["agent_pos"])
        return {
            "categorical": {
                "agent_x": targets[..., 0].to(dtype=torch.long),
                "agent_y": targets[..., 1].to(dtype=torch.long),
            }
        }

    def symexplore_training_loss(self, prediction, target):
        losses = []
        for var in self.variables:
            logits = prediction["categorical"][var.name]
            labels = target["categorical"][var.name]
            losses.append(
                F.cross_entropy(logits.reshape(-1, var.classes), labels.reshape(-1), reduction="mean")
            )
        return torch.stack(losses).sum()

    def symexplore_disagreement(self, predictions):
        disagreements = []
        for var in self.variables:
            logits = torch.stack([pred["categorical"][var.name] for pred in predictions], dim=0)
            disagreements.append(pairwise_js_from_logits(logits))
        return torch.stack(disagreements, dim=-1).mean(dim=-1, keepdim=True)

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
            merged_reward_spec["goal_symbolic_pos"] = tuple(int(v) for v in goal_pos)
        if goal_symbolic_pos is not None:
            merged_reward_spec["goal_symbolic_pos"] = tuple(int(v) for v in goal_symbolic_pos)
        self._validate_reward_spec(merged_reward_spec)
        self._active_reward_spec = merged_reward_spec

    def reward_prob(self, predictions, reward_spec=None):
        reward_spec = self._resolve_reward_spec(reward_spec)
        goal_x, goal_y = reward_spec["goal_symbolic_pos"]
        px = predictions["probs"]["agent_x"][..., goal_x]
        py = predictions["probs"]["agent_y"][..., goal_y]
        prob = px * py
        return prob * (1.0 - 2.0 * self._eps) + self._eps

    def reward_dist(self, predictions, reward_spec=None):
        reward_spec = self._resolve_reward_spec(reward_spec)
        probs = self.reward_prob(predictions, reward_spec=reward_spec)
        penalty = float(reward_spec.get("reward_outside_penalty", 0.0))
        goal_reward = float(reward_spec.get("goal_reward", 1.0))
        if penalty > 0.0 or goal_reward != 1.0:
            return dists.mse(expected_binary_reward(probs, penalty, goal_reward).unsqueeze(-1))
        logits = torch.logit(probs.unsqueeze(-1))
        return dists.binary(logits)

    def reward_target(self, data):
        reward_spec = self._active_reward_spec
        if (
            float(reward_spec.get("reward_outside_penalty", 0.0)) > 0.0
            or float(reward_spec.get("goal_reward", 1.0)) != 1.0
        ):
            return data["reward"].to(dtype=torch.float32)
        return (data["reward"] > 0).to(dtype=torch.float32)

    def reward_from_observation(self, data, reward_spec=None):
        if "agent_pos" not in data:
            raise KeyError("Computing symbolic reward from observations requires 'agent_pos' in the observation dict.")
        reward_spec = self._resolve_reward_spec(reward_spec)
        pos = self._to_symbolic_pos(data["agent_pos"])
        return self._reward_from_symbolic_pos(pos, reward_spec)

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
        if self._supervision_kind == "direct":
            return self._direct_supervision_loss(predictions, data)
        raise NotImplementedError(f"Unsupported symbolic supervision kind '{self._supervision_kind}'.")

    def symbolic_entropy_enabled(self):
        return self._entropy_enabled and self._entropy_weight > 0.0 and self._position_head_kind == "categorical"

    def entropy_loss(self, predictions):
        if self._position_head_kind in self._gaussian_position_head_kinds:
            device = predictions["mean"].device
            zero = torch.zeros((), device=device)
            unsupported = torch.tensor(
                1.0 if self._entropy_enabled and self._entropy_weight > 0.0 else 0.0,
                device=device,
            )
            return zero, {
                "sym_entropy_mean": zero,
                "sym_entropy_normalized_mean": zero,
                "sym_entropy_loss": zero,
                "sym_entropy_enabled": zero,
                "sym_entropy_unsupported": unsupported,
            }
        if not self.symbolic_entropy_enabled():
            device = predictions["probs"]["agent_x"].device
            zero = torch.zeros((), device=device)
            return zero, {
                "sym_entropy_mean": zero,
                "sym_entropy_normalized_mean": zero,
                "sym_entropy_loss": zero,
                "sym_entropy_enabled": zero,
            }
        return categorical_symbolic_entropy_loss(
            predictions,
            self.variables,
            self._entropy_weight,
            self._entropy_normalize,
            eps=self._eps,
        )

    def render_predictions(self, predictions, data, cell_size=16):
        if "agent_pos" not in data:
            raise KeyError("Rendering symbolic predictions requires 'agent_pos' in the observation dict.")

        px = predictions["probs"]["agent_x"]
        py = predictions["probs"]["agent_y"]
        heat = py.unsqueeze(-1) * px.unsqueeze(-2)
        heat = heat / torch.clamp(heat.amax(dim=(-2, -1), keepdim=True), min=self._eps)

        batch_shape = heat.shape[:-2]
        canvas = torch.zeros(
            *batch_shape,
            self.height * cell_size,
            self.width * cell_size,
            3,
            device=heat.device,
            dtype=torch.float32,
        )

        heat_img = heat.unsqueeze(-1).repeat_interleave(cell_size, dim=-3).repeat_interleave(cell_size, dim=-2)
        canvas[..., 2] = 0.85 * heat_img.squeeze(-1)

        y_lines = torch.arange(0, self.height * cell_size, cell_size, device=heat.device)
        x_lines = torch.arange(0, self.width * cell_size, cell_size, device=heat.device)
        canvas[..., y_lines, :, :] = 0.15
        canvas[..., :, x_lines, :] = 0.15

        if self._goal_visible:
            goal_x = self._active_reward_spec["goal_symbolic_pos"][0] * cell_size
            goal_y = self._active_reward_spec["goal_symbolic_pos"][1] * cell_size
            canvas[..., goal_y : goal_y + cell_size, goal_x : goal_x + cell_size, 1] = 0.6

        pred_x = predictions["logits"]["agent_x"].argmax(dim=-1)
        pred_y = predictions["logits"]["agent_y"].argmax(dim=-1)
        true_pos = self._to_symbolic_pos(data["agent_pos"])
        true_x = true_pos[..., 0]
        true_y = true_pos[..., 1]

        def paint_border(img, xs, ys, color):
            batch_ranges = [torch.arange(s, device=img.device) for s in batch_shape]
            iterator = (
                torch.cartesian_prod(*batch_ranges)
                if batch_ranges
                else torch.zeros((1, 0), dtype=torch.long, device=img.device)
            )
            for index in iterator:
                batch_index = tuple(index.tolist())
                x0 = int(xs[batch_index]) * cell_size
                y0 = int(ys[batch_index]) * cell_size
                patch = img[batch_index + (slice(y0, y0 + cell_size), slice(x0, x0 + cell_size), slice(None))]
                patch[:2, :, :] = color
                patch[-2:, :, :] = color
                patch[:, :2, :] = color
                patch[:, -2:, :] = color

        paint_border(canvas, pred_x, pred_y, torch.tensor([1.0, 0.0, 0.0], device=canvas.device))
        paint_border(canvas, true_x, true_y, torch.tensor([1.0, 1.0, 1.0], device=canvas.device))
        return torch.clamp(canvas, 0.0, 1.0)

    def _to_symbolic_pos(self, agent_pos):
        pos = agent_pos.long()
        pos_x = torch.clamp(pos[..., 0], min=0, max=self.width - 1)
        pos_y = torch.clamp(pos[..., 1], min=0, max=self.height - 1)
        return torch.stack([pos_x, pos_y], dim=-1)

    def _supervision_mask(self, targets):
        if self._restricted_supervision_states is None:
            return torch.ones(targets.shape[:-1], dtype=torch.bool, device=targets.device)
        allowed = torch.tensor(self._restricted_supervision_states, dtype=targets.dtype, device=targets.device)
        return (targets.unsqueeze(-2) == allowed).all(dim=-1).any(dim=-1)

    def _anchor_state_penalty(self, predictions, non_anchor_mask):
        if self._restricted_supervision_states is None or self._anchor_exclusion_weight <= 0.0:
            zero = torch.tensor(0.0, device=non_anchor_mask.device)
            return zero, zero
        if not torch.any(non_anchor_mask):
            zero = torch.tensor(0.0, device=non_anchor_mask.device)
            return zero, zero
        anchors = torch.tensor(self._restricted_supervision_states, dtype=torch.long, device=non_anchor_mask.device)
        anchor_prob = torch.zeros_like(predictions["probs"]["agent_x"][..., 0])
        for anchor_x, anchor_y in anchors:
            anchor_prob = anchor_prob + (
                predictions["probs"]["agent_x"][..., anchor_x] * predictions["probs"]["agent_y"][..., anchor_y]
            )
        anchor_prob = torch.clamp(anchor_prob, min=0.0, max=1.0 - self._eps)
        penalty = -torch.log1p(-anchor_prob[non_anchor_mask])
        return self._anchor_exclusion_weight * penalty.mean(), anchor_prob[non_anchor_mask].mean()

    def _direct_supervision_loss(self, predictions, data):
        if self._position_head_kind in self._gaussian_position_head_kinds:
            return self._gaussian_direct_supervision_loss(predictions, data)
        if "agent_pos" not in data:
            raise KeyError("Symbolic supervision requires 'agent_pos' in the observation dict.")

        targets = self._to_symbolic_pos(data["agent_pos"])
        x_target = targets[..., 0]
        y_target = targets[..., 1]
        x_loss = F.cross_entropy(
            predictions["logits"]["agent_x"].reshape(-1, self.width),
            x_target.reshape(-1),
            reduction="none",
        ).reshape_as(x_target)
        y_loss = F.cross_entropy(
            predictions["logits"]["agent_y"].reshape(-1, self.height),
            y_target.reshape(-1),
            reduction="none",
        ).reshape_as(y_target)
        loss = x_loss + y_loss
        mask = self._supervision_mask(targets)
        non_anchor_mask = ~mask
        if not torch.any(mask):
            anchor_penalty, anchor_prob_mean = self._anchor_state_penalty(predictions, non_anchor_mask)
            zero = torch.tensor(0.0, device=loss.device)
            return anchor_penalty, {
                "sym_acc_x": zero,
                "sym_acc_y": zero,
                "sym_supervision_coverage": zero,
                "sym_anchor_prob_nonanchor": anchor_prob_mean,
                "sym_anchor_exclusion_loss": anchor_penalty,
            }
        supervised_loss = loss[mask].mean()
        anchor_penalty, anchor_prob_mean = self._anchor_state_penalty(predictions, non_anchor_mask)
        with torch.no_grad():
            x_acc = (predictions["logits"]["agent_x"].argmax(dim=-1) == x_target)[mask].to(torch.float32).mean()
            y_acc = (predictions["logits"]["agent_y"].argmax(dim=-1) == y_target)[mask].to(torch.float32).mean()
            coverage = mask.to(torch.float32).mean()
        total_loss = supervised_loss + anchor_penalty
        return total_loss, {
            "sym_acc_x": x_acc,
            "sym_acc_y": y_acc,
            "sym_supervision_coverage": coverage,
            "sym_anchor_prob_nonanchor": anchor_prob_mean,
            "sym_anchor_exclusion_loss": anchor_penalty,
        }

    def _gaussian_direct_supervision_loss(self, predictions, data):
        if "agent_pos" not in data:
            raise KeyError("Symbolic supervision requires 'agent_pos' in the observation dict.")
        targets = self._to_symbolic_pos(data["agent_pos"])
        target = targets.to(dtype=torch.float32)
        mean = predictions["mean"].to(dtype=torch.float32)
        std = predictions["std"].to(dtype=torch.float32)
        normal = torch.distributions.Normal(mean, std)
        loss = -normal.log_prob(target).sum(dim=-1)
        if self._gaussian_std_reg_weight > 0.0:
            loss = loss + self._gaussian_std_reg_weight * std.mean()
        mask = self._supervision_mask(targets)
        non_anchor_mask = ~mask
        if not torch.any(mask):
            anchor_penalty, anchor_prob_mean = self._anchor_state_penalty(predictions, non_anchor_mask)
            zero = torch.tensor(0.0, device=loss.device)
            return anchor_penalty, {
                "sym_acc_x": zero,
                "sym_acc_y": zero,
                "sym_mae_x": zero,
                "sym_mae_y": zero,
                "sym_mean_x": mean[..., 0].mean(),
                "sym_mean_y": mean[..., 1].mean(),
                "sym_std_x": std[..., 0].mean(),
                "sym_std_y": std[..., 1].mean(),
                "sym_std_mean": std.mean(),
                "sym_supervision_coverage": zero,
                "sym_anchor_prob_nonanchor": anchor_prob_mean,
                "sym_anchor_exclusion_loss": anchor_penalty,
            }
        supervised_loss = loss[mask].mean()
        anchor_penalty, anchor_prob_mean = self._anchor_state_penalty(predictions, non_anchor_mask)
        with torch.no_grad():
            mae = torch.abs(mean - target)
            x_acc = (predictions["probs"]["agent_x"].argmax(dim=-1) == targets[..., 0])[mask].to(torch.float32).mean()
            y_acc = (predictions["probs"]["agent_y"].argmax(dim=-1) == targets[..., 1])[mask].to(torch.float32).mean()
            coverage = mask.to(torch.float32).mean()
        total_loss = supervised_loss + anchor_penalty
        return total_loss, {
            "sym_acc_x": x_acc,
            "sym_acc_y": y_acc,
            "sym_mae_x": mae[..., 0][mask].mean(),
            "sym_mae_y": mae[..., 1][mask].mean(),
            "sym_mean_x": mean[..., 0].mean(),
            "sym_mean_y": mean[..., 1].mean(),
            "sym_std_x": std[..., 0].mean(),
            "sym_std_y": std[..., 1].mean(),
            "sym_std_mean": std.mean(),
            "sym_supervision_coverage": coverage,
            "sym_anchor_prob_nonanchor": anchor_prob_mean,
            "sym_anchor_exclusion_loss": anchor_penalty,
        }

    def _resolve_reward_spec(self, reward_spec):
        if reward_spec is None:
            reward_spec = self._active_reward_spec
        reward_spec = dict(reward_spec)
        if "kind" not in reward_spec:
            reward_spec["kind"] = self._reward_kind
        self._validate_reward_spec(reward_spec)
        return reward_spec

    def _validate_reward_spec(self, reward_spec):
        kind = reward_spec.get("kind", self._reward_kind)
        if kind != "reach_goal":
            raise NotImplementedError(f"Unsupported symbolic reward kind '{kind}'.")
        if float(reward_spec.get("reward_outside_penalty", 0.0)) < 0.0:
            raise ValueError("reward_outside_penalty must be non-negative.")
        if "goal_symbolic_pos" not in reward_spec:
            raise KeyError("Reward spec must define 'goal_symbolic_pos'.")
        goal_x, goal_y = reward_spec["goal_symbolic_pos"]
        if not (0 <= int(goal_x) < self.width and 0 <= int(goal_y) < self.height):
            raise ValueError(
                f"goal_symbolic_pos {reward_spec['goal_symbolic_pos']} is outside the "
                f"{self.width}x{self.height} symbolic grid."
            )

    def _reward_from_symbolic_pos(self, pos, reward_spec):
        goal_tuple = tuple(int(v) for v in reward_spec["goal_symbolic_pos"])
        goal = torch.tensor(goal_tuple, device=pos.device, dtype=torch.long)
        reached = torch.all(pos == goal, dim=-1, keepdim=True)
        penalty = float(reward_spec.get("reward_outside_penalty", 0.0))
        goal_reward = float(reward_spec.get("goal_reward", 1.0))
        return torch.where(
            reached,
            torch.full_like(reached, goal_reward, dtype=torch.float32),
            torch.full_like(reached, -penalty, dtype=torch.float32),
        )

    def _build_reward_map(self):
        return None

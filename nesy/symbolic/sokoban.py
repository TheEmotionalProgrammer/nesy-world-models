import itertools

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
    resolve_restricted_supervision_states,
)


class SokobanBoxSymbolicModel(nn.Module):
    def __init__(self, env_config, symbolic_config, obs_space, sym_feat_size):
        super().__init__()
        box_shape = tuple(obs_space.spaces["box_pos"].shape)
        if len(box_shape) != 2 or box_shape[-1] != 2:
            raise ValueError(f"Expected box_pos shape (num_boxes, 2), got {box_shape}.")
        self.num_boxes = int(box_shape[0])
        room_size = getattr(env_config, "room_size", None)
        goal_positions = getattr(env_config, "goal_positions", None)
        if room_size is None or goal_positions is None:
            raise ValueError("Sokoban symbolic model requires env.room_size and env.goal_positions.")
        self.height = int(room_size[0])
        self.width = int(room_size[1])
        self.goal_positions = tuple(tuple(int(v) for v in pos) for pos in goal_positions)
        if len(self.goal_positions) != self.num_boxes:
            raise ValueError(
                f"Expected {self.num_boxes} goal positions for Sokoban symbolic model, got {len(self.goal_positions)}."
            )
        reward_kind = str(getattr(env_config, "reward_kind", "native"))
        self._reward_outside_penalty = float(getattr(env_config, "reward_outside_penalty", 0.0))
        self._goal_reward = float(getattr(env_config, "goal_reward", 1.0))
        self._place_bonus = float(getattr(env_config, "place_bonus", 0.0))
        self._remove_penalty = float(getattr(env_config, "remove_penalty", 0.0))
        if (self._place_bonus > 0.0 or self._remove_penalty > 0.0) and reward_kind != "solved_binary":
            raise ValueError("Sokoban shaping with place_bonus/remove_penalty requires env.reward_kind='solved_binary'.")
        self._eps = 1e-6
        self._supervision_init = float(symbolic_config.supervision.init_weight)
        self._supervision_final = float(symbolic_config.supervision.final_weight)
        self._supervision_anneal_steps = int(symbolic_config.supervision.anneal_steps)
        self._supervision_enabled = bool(getattr(symbolic_config.supervision, "enabled", True))
        self._supervision_kind = str(getattr(symbolic_config.supervision, "kind", "direct"))
        valid_supervision_states = tuple(
            (row, col)
            for row in range(1, max(self.height - 1, 1))
            for col in range(1, max(self.width - 1, 1))
        )
        self._restricted_supervision_states, _ = resolve_restricted_supervision_states(
            symbolic_config,
            valid_supervision_states,
            getattr(env_config, "seed", 0),
        )
        entropy_config = parse_entropy_config(symbolic_config)
        self._entropy_enabled = entropy_config["enabled"]
        self._entropy_weight = entropy_config["weight"]
        self._entropy_normalize = entropy_config["normalize"]
        self.variables = []
        for idx in range(self.num_boxes):
            self.variables.extend(
                (
                    SymbolicVariable(f"box_{idx}_row", self.height),
                    SymbolicVariable(f"box_{idx}_col", self.width),
                )
            )
        self._default_reward_spec = {
            "kind": "reach_goal",
            "goal_positions": self.goal_positions,
            "reward_outside_penalty": self._reward_outside_penalty,
            "goal_reward": self._goal_reward,
            "place_bonus": self._place_bonus,
            "remove_penalty": self._remove_penalty,
        }
        self._active_reward_spec = dict(self._default_reward_spec)

        self.predictor = networks.MLP(symbolic_config.predictor, sym_feat_size)
        self.heads = nn.ModuleDict(
            {var.name: nn.Linear(self.predictor.out_dim, var.classes, bias=True) for var in self.variables}
        )

    def reset_parameters(self):
        reset_default_parameters(self.predictor)
        reset_default_parameters(self.heads)

    def forward(self, feat):
        hidden = self.predictor(feat)
        logits = {name: head(hidden) for name, head in self.heads.items()}
        probs = {name: torch.softmax(logit, dim=-1) for name, logit in logits.items()}
        return {"feat": feat, "hidden": hidden, "logits": logits, "probs": probs}

    def symexplore_head_spec(self):
        return tuple({"type": "categorical", "name": var.name, "classes": var.classes} for var in self.variables)

    def symexplore_target(self, data):
        if "box_pos" not in data:
            raise KeyError("SymExplore requires 'box_pos' in the observation dict.")
        targets = self._to_box_pos(data["box_pos"])
        categorical = {}
        for box_idx in range(self.num_boxes):
            categorical[f"box_{box_idx}_row"] = targets[..., box_idx, 0].to(dtype=torch.long)
            categorical[f"box_{box_idx}_col"] = targets[..., box_idx, 1].to(dtype=torch.long)
        return {"categorical": categorical}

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
            merged_reward_spec["goal_positions"] = tuple(tuple(int(v) for v in pos) for pos in goal_pos)
        if goal_symbolic_pos is not None:
            merged_reward_spec["goal_positions"] = tuple(tuple(int(v) for v in pos) for pos in goal_symbolic_pos)
        self._validate_reward_spec(merged_reward_spec)
        self._active_reward_spec = merged_reward_spec

    def reward_prob(self, predictions, reward_spec=None):
        reward_spec = self._resolve_reward_spec(reward_spec)
        goal_positions = tuple(tuple(int(v) for v in pos) for pos in reward_spec["goal_positions"])
        
        goal_prob_matrix = []
        for box_idx in range(self.num_boxes):
            row_probs = predictions["probs"][f"box_{box_idx}_row"]
            col_probs = predictions["probs"][f"box_{box_idx}_col"]
            per_goal = []
            for goal_row, goal_col in goal_positions:
                per_goal.append(row_probs[..., goal_row] * col_probs[..., goal_col])
            goal_prob_matrix.append(torch.stack(per_goal, dim=-1))
        goal_prob_matrix = torch.stack(goal_prob_matrix, dim=-2)
        success_prob = torch.zeros_like(goal_prob_matrix[..., 0, 0])
        for perm in itertools.permutations(range(self.num_boxes)):
            term = torch.ones_like(success_prob)
            for box_idx, goal_idx in enumerate(perm):
                term = term * goal_prob_matrix[..., box_idx, goal_idx]
            success_prob = success_prob + term
        return torch.clamp(success_prob, min=self._eps, max=1.0 - self._eps)

    def reward_dist(self, predictions, reward_spec=None):
        reward_spec = self._resolve_reward_spec(reward_spec)
        success_prob = self.reward_prob(predictions, reward_spec=reward_spec).unsqueeze(-1)
        penalty = float(reward_spec.get("reward_outside_penalty", 0.0))
        goal_reward = float(reward_spec.get("goal_reward", 1.0))
        if penalty > 0.0 or goal_reward != 1.0:
            return dists.mse(expected_binary_reward(success_prob, penalty, goal_reward))
        logits = torch.logit(torch.clamp(success_prob, min=self._eps, max=1.0 - self._eps))
        return dists.binary(logits)

    def reward_target(self, data):
        if (
            float(self._active_reward_spec.get("reward_outside_penalty", 0.0)) > 0.0
            or float(self._active_reward_spec.get("goal_reward", 1.0)) != 1.0
            or float(self._active_reward_spec.get("place_bonus", 0.0)) > 0.0
            or float(self._active_reward_spec.get("remove_penalty", 0.0)) > 0.0
        ):
            return data["reward"].to(dtype=torch.float32)
        return (data["reward"] > 0).to(dtype=torch.float32)

    def reward_from_observation(self, data, reward_spec=None):
        if "box_pos" not in data:
            raise KeyError("Computing Sokoban symbolic reward from observations requires 'box_pos'.")
        reward_spec = self._resolve_reward_spec(reward_spec)
        box_pos = self._to_box_pos(data["box_pos"])
        return self._reward_from_box_pos(box_pos, reward_spec)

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
            raise NotImplementedError("Sokoban symbolic supervision currently supports only 'direct'.")
        if "box_pos" not in data:
            raise KeyError("Sokoban symbolic supervision requires 'box_pos'.")
        targets = self._to_box_pos(data["box_pos"])
        mask = self._supervision_mask(targets)
        losses = []
        row_accs = []
        col_accs = []
        for box_idx in range(self.num_boxes):
            row_target = targets[..., box_idx, 0]
            col_target = targets[..., box_idx, 1]
            row_logits = predictions["logits"][f"box_{box_idx}_row"]
            col_logits = predictions["logits"][f"box_{box_idx}_col"]
            losses.append(
                F.cross_entropy(
                    row_logits.reshape(-1, self.height),
                    row_target.reshape(-1),
                    reduction="none",
                ).reshape_as(row_target)
            )
            losses.append(
                F.cross_entropy(
                    col_logits.reshape(-1, self.width),
                    col_target.reshape(-1),
                    reduction="none",
                ).reshape_as(col_target)
            )
            row_accs.append((row_logits.argmax(dim=-1) == row_target).to(dtype=torch.float32))
            col_accs.append((col_logits.argmax(dim=-1) == col_target).to(dtype=torch.float32))
        if not torch.any(mask):
            zero = torch.tensor(0.0, device=targets.device)
            return zero, {
                "sym_acc_row": zero,
                "sym_acc_col": zero,
                "sym_supervision_coverage": zero,
            }
        loss = torch.stack(losses, dim=0)
        acc_row = torch.stack(row_accs, dim=0)
        acc_col = torch.stack(col_accs, dim=0)
        return loss[:, mask].mean(), {
            "sym_acc_row": acc_row[:, mask].mean(),
            "sym_acc_col": acc_col[:, mask].mean(),
            "sym_supervision_coverage": mask.to(dtype=torch.float32).mean(),
        }

    def symbolic_entropy_enabled(self):
        return self._entropy_enabled and self._entropy_weight > 0.0

    def entropy_loss(self, predictions):
        first_var = self.variables[0].name
        if not self.symbolic_entropy_enabled():
            device = predictions["probs"][first_var].device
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
        if "box_pos" not in data:
            raise KeyError("Rendering Sokoban symbolic predictions requires 'box_pos'.")
        batch_shape = predictions["probs"][f"box_0_row"].shape[:-1]
        canvas = torch.zeros(
            *batch_shape,
            self.height * cell_size,
            self.width * cell_size,
            3,
            device=predictions["probs"][f"box_0_row"].device,
            dtype=torch.float32,
        )
        line_idx_y = torch.arange(0, self.height * cell_size, cell_size, device=canvas.device)
        line_idx_x = torch.arange(0, self.width * cell_size, cell_size, device=canvas.device)
        canvas[..., line_idx_y, :, :] = 0.15
        canvas[..., :, line_idx_x, :] = 0.15

        for goal_row, goal_col in self._active_reward_spec["goal_positions"]:
            y0 = goal_row * cell_size
            x0 = goal_col * cell_size
            canvas[..., y0 : y0 + cell_size, x0 : x0 + cell_size, 1] = 0.6

        pred_boxes = []
        for box_idx in range(self.num_boxes):
            pred_row = predictions["logits"][f"box_{box_idx}_row"].argmax(dim=-1)
            pred_col = predictions["logits"][f"box_{box_idx}_col"].argmax(dim=-1)
            pred_boxes.append(torch.stack([pred_row, pred_col], dim=-1))
        pred_boxes = torch.stack(pred_boxes, dim=-2)
        true_boxes = self._to_box_pos(data["box_pos"])

        def paint_border(img, positions, color):
            batch_ranges = [torch.arange(s, device=img.device) for s in batch_shape]
            iterator = (
                torch.cartesian_prod(*batch_ranges)
                if batch_ranges
                else torch.zeros((1, 0), dtype=torch.long, device=img.device)
            )
            for index in iterator:
                batch_index = tuple(index.tolist())
                for box_idx in range(self.num_boxes):
                    row = int(positions[batch_index + (box_idx, 0)])
                    col = int(positions[batch_index + (box_idx, 1)])
                    y0 = row * cell_size
                    x0 = col * cell_size
                    view = img[
                        batch_index + (slice(y0, y0 + cell_size), slice(x0, x0 + cell_size), slice(None))
                    ]
                    view[:2, :, :] = color
                    view[-2:, :, :] = color
                    view[:, :2, :] = color
                    view[:, -2:, :] = color

        paint_border(canvas, pred_boxes, torch.tensor([1.0, 0.0, 0.0], device=canvas.device))
        paint_border(canvas, true_boxes, torch.tensor([1.0, 1.0, 1.0], device=canvas.device))
        return torch.clamp(canvas, 0.0, 1.0)

    def _to_box_pos(self, box_pos):
        pos = box_pos.to(dtype=torch.long)
        flat = pos.reshape(-1, self.num_boxes, 2)
        sorted_boxes = [self._sort_boxes(sample) for sample in flat]
        return torch.stack(sorted_boxes, dim=0).reshape_as(pos)

    def _supervision_mask(self, targets):
        if self._restricted_supervision_states is None:
            return torch.ones(targets.shape[:-2], dtype=torch.bool, device=targets.device)
        allowed = torch.tensor(self._restricted_supervision_states, dtype=targets.dtype, device=targets.device)
        in_allowed_set = (targets.unsqueeze(-2) == allowed).all(dim=-1).any(dim=-1)
        return in_allowed_set.all(dim=-1)

    def _sort_boxes(self, sample):
        order = torch.argsort(sample[:, 0] * self.width + sample[:, 1])
        return sample[order]

    def _reward_from_box_pos(self, box_pos, reward_spec):
        goal_positions = torch.tensor(reward_spec["goal_positions"], device=box_pos.device, dtype=torch.long)
        goal_positions = self._sort_boxes(goal_positions)
        solved = torch.all(box_pos == goal_positions, dim=(-2, -1), keepdim=True).to(dtype=torch.float32)
        penalty = float(reward_spec.get("reward_outside_penalty", 0.0))
        goal_reward = float(reward_spec.get("goal_reward", 1.0))
        if penalty > 0.0 or goal_reward != 1.0:
            return solved * (goal_reward + penalty) - penalty
        return solved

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
            raise NotImplementedError("Sokoban symbolic model currently supports only kind='reach_goal'.")
        goal_positions = reward_spec.get("goal_positions")
        if goal_positions is None:
            raise KeyError("Sokoban reward spec must define 'goal_positions'.")
        goal_positions = tuple(tuple(int(v) for v in pos) for pos in goal_positions)
        if len(goal_positions) != self.num_boxes:
            raise ValueError(f"Expected {self.num_boxes} Sokoban goal positions, got {len(goal_positions)}.")
        for row, col in goal_positions:
            if not (0 <= row < self.height and 0 <= col < self.width):
                raise ValueError(
                    f"Sokoban goal position {(row, col)} is outside room size {(self.height, self.width)}."
                )
        if float(reward_spec.get("reward_outside_penalty", 0.0)) < 0.0:
            raise ValueError("reward_outside_penalty must be non-negative.")
        if float(reward_spec.get("place_bonus", 0.0)) < 0.0:
            raise ValueError("place_bonus must be non-negative.")
        if float(reward_spec.get("remove_penalty", 0.0)) < 0.0:
            raise ValueError("remove_penalty must be non-negative.")

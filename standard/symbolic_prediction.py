import copy
import math

import torch
from torch import nn

import networks
import utils.distributions as dists
from utils.tools import to_f32


class SymbolicPredictionHead(nn.Module):
    """Auxiliary Dreamer head for reconstructing symbolic coordinates."""

    _AUTO_TARGET_KEYS = ("agent_pos", "box_pos")

    def __init__(self, config, obs_space, feat_size):
        super().__init__()
        target_key = str(getattr(config, "target_key", "auto"))
        if target_key == "auto":
            target_key = next(
                (key for key in self._AUTO_TARGET_KEYS if key in obs_space.spaces),
                None,
            )
            if target_key is None:
                raise ValueError(
                    "symbolic_prediction.target_key=auto requires an observation "
                    "named 'agent_pos' or 'box_pos'."
                )
        if target_key not in obs_space.spaces:
            raise ValueError(
                f"Symbolic prediction target '{target_key}' is not present in the "
                f"observation space. Available keys: {tuple(obs_space.spaces)}."
            )

        target_shape = tuple(int(dim) for dim in obs_space.spaces[target_key].shape)
        if not target_shape or any(dim <= 0 for dim in target_shape):
            raise ValueError(
                f"Symbolic prediction target '{target_key}' must have a non-empty, "
                f"positive shape, got {target_shape}."
            )

        self.target_key = target_key
        self.target_shape = target_shape
        self.output_dim = math.prod(target_shape)

        self._supervision_radius = float(getattr(config, "supervision_radius", 0.0))
        if not math.isfinite(self._supervision_radius) or self._supervision_radius < 0.0:
            raise ValueError("symbolic_prediction.supervision_radius must be finite and non-negative.")
        restricted_states = getattr(config, "restricted_states", None)
        allowed = None
        if restricted_states is not None:
            if len(target_shape) not in (1, 2) or target_shape[-1] != 2:
                raise ValueError("Restricted supervision requires coordinate pairs, shaped (2,) or (N, 2).")
            allowed = torch.as_tensor(list(restricted_states), dtype=torch.float32)
            if allowed.numel() == 0:
                allowed = allowed.reshape(0, 2)
            if allowed.ndim != 2 or allowed.shape[-1] != 2 or not torch.isfinite(allowed).all():
                raise ValueError("symbolic_prediction.restricted_states must contain finite coordinate pairs.")
        # The mask belongs to the config, so it need not change checkpoint contents.
        self.register_buffer("_restricted_states", allowed, persistent=False)

        predictor_config = copy.deepcopy(config.predictor)
        predictor_config.shape = (self.output_dim,)
        self.predictor = networks.MLPHead(predictor_config, feat_size)

    def _flatten_target(self, data):
        if self.target_key not in data:
            raise KeyError(
                f"Symbolic prediction requires '{self.target_key}' in replay data."
            )
        target = to_f32(data[self.target_key])
        trailing_dims = len(self.target_shape)
        if tuple(target.shape[-trailing_dims:]) != self.target_shape:
            raise ValueError(
                f"Expected '{self.target_key}' target shape {self.target_shape}, "
                f"got {tuple(target.shape)}."
            )
        return target.reshape(*target.shape[:-trailing_dims], self.output_dim)

    def forward(self, feat):
        """Return Dreamer's symlog-MSE distribution over flattened coordinates."""
        return dists.symlog_mse(self.predictor(feat))

    def _supervision_mask(self, target):
        batch_shape = target.shape[:-1]
        if self._restricted_states is None:
            return torch.ones(batch_shape, dtype=torch.bool, device=target.device)
        coordinates = target.reshape(*batch_shape, *self.target_shape)
        allowed = self._restricted_states.to(device=target.device, dtype=target.dtype)
        delta = torch.abs(coordinates.unsqueeze(-2) - allowed)
        if self._supervision_radius > 0.0:
            # Match MiniWorld's square goal regions, including strict boundaries.
            matches = (delta < self._supervision_radius).all(dim=-1)
        else:
            matches = (delta == 0.0).all(dim=-1)
        mask = matches.any(dim=-1)
        if len(self.target_shape) == 2:
            # Sokoban labels are available only when every box is in the allowed set.
            mask = mask.all(dim=-1)
        return mask

    def training_loss(self, feat, data):
        target = self._flatten_target(data)
        prediction_dist = self(feat)
        mask = self._supervision_mask(target)
        count = mask.sum().clamp_min(1)
        loss = (-prediction_dist.log_prob(target) * mask).sum() / count
        prediction = prediction_dist.mode()
        with torch.no_grad():
            absolute_error = torch.abs(prediction - target)
            mae = (absolute_error.mean(dim=-1) * mask).sum() / count
            metrics = {
                "sym_mae": mae,
                f"sym_mae_{self.target_key}": mae,
                "sym_supervision_coverage": mask.to(torch.float32).mean(),
            }
        return loss, metrics

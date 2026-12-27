import torch
from torch import nn

import networks
from utils.tools import to_f32


class RandomBehavior(nn.Module):
    def __init__(self, act_dim, discrete):
        super().__init__()
        self.act_dim = int(act_dim)
        self.discrete = bool(discrete)

    def act(self, batch_size, device):
        if self.discrete:
            index = torch.randint(self.act_dim, (batch_size,), device=device)
            return torch.nn.functional.one_hot(index, num_classes=self.act_dim).to(dtype=torch.float32)
        return 2.0 * torch.rand(batch_size, self.act_dim, device=device) - 1.0


class RunningMeanStd(nn.Module):
    """Lightweight running normalization for scalar rewards."""

    def __init__(self, momentum=0.99, eps=1e-6, device="cpu"):
        super().__init__()
        self.momentum = float(momentum)
        self.eps = float(eps)
        self.register_buffer("mean", torch.zeros((), dtype=torch.float32, device=torch.device(device)))
        self.register_buffer("sq_mean", torch.ones((), dtype=torch.float32, device=torch.device(device)))

    def normalize(self, x, update=False):
        x = to_f32(x)
        if update:
            detached = x.detach()
            mean = detached.mean()
            sq_mean = (detached ** 2).mean()
            self.mean.copy_(self.momentum * self.mean + (1.0 - self.momentum) * mean)
            self.sq_mean.copy_(self.momentum * self.sq_mean + (1.0 - self.momentum) * sq_mean)
        var = torch.clamp(self.sq_mean - self.mean.square(), min=self.eps)
        std = torch.sqrt(var)
        return x / std


class _DisagreementHead(nn.Module):
    def __init__(self, config, inp_dim, out_dim, name_prefix):
        super().__init__()
        mlp_config = type("MLPConfig", (), {})()
        mlp_config.layers = int(config.layers)
        mlp_config.units = int(config.hidden_units)
        mlp_config.act = str(config.act)
        mlp_config.norm = bool(config.norm)
        mlp_config.device = str(config.device)
        mlp_config.symlog_inputs = False
        mlp_config.name = name_prefix
        self.mlp = networks.MLP(mlp_config, inp_dim)
        self.last = nn.Linear(self.mlp.out_dim, out_dim, bias=True)
        self.mlp.apply(networks.weight_init_)
        self.last.apply(networks.weight_init_)

    def forward(self, x):
        return self.last(self.mlp(x))


class _SymExploreMember(nn.Module):
    def __init__(self, config, inp_dim, head_spec, name_prefix):
        super().__init__()
        mlp_config = type("MLPConfig", (), {})()
        mlp_config.layers = int(config.layers)
        mlp_config.units = int(config.hidden_units)
        mlp_config.act = str(config.act)
        mlp_config.norm = bool(config.norm)
        mlp_config.device = str(config.device)
        mlp_config.symlog_inputs = False
        mlp_config.name = name_prefix
        self.mlp = networks.MLP(mlp_config, inp_dim)
        self._head_spec = tuple(head_spec)
        self.categorical_heads = nn.ModuleDict()
        self.normal_heads = nn.ModuleDict()
        self._normal_min_std = {}
        for spec in self._head_spec:
            if spec["type"] == "categorical":
                self.categorical_heads[spec["name"]] = nn.Linear(self.mlp.out_dim, int(spec["classes"]), bias=True)
            elif spec["type"] == "normal":
                self.normal_heads[spec["name"]] = nn.Linear(self.mlp.out_dim, 2 * int(spec["dim"]), bias=True)
                self._normal_min_std[spec["name"]] = float(spec.get("min_std", 0.05))
            else:
                raise ValueError(f"Unsupported SymExplore head type '{spec['type']}'.")
        self.mlp.apply(networks.weight_init_)
        self.categorical_heads.apply(networks.weight_init_)
        self.normal_heads.apply(networks.weight_init_)

    def forward(self, x):
        hidden = self.mlp(x)
        output = {"categorical": {}, "normal": {}}
        for name, head in self.categorical_heads.items():
            output["categorical"][name] = head(hidden)
        for name, head in self.normal_heads.items():
            stats = head(hidden)
            mean, raw_std = torch.chunk(stats, 2, dim=-1)
            output["normal"][name] = {
                "mean": mean,
                "std": torch.nn.functional.softplus(raw_std) + self._normal_min_std[name],
                "raw_std": raw_std,
            }
        return output


class Plan2ExploreEnsemble(nn.Module):
    def __init__(self, config, feat_size, act_dim, stoch_size, deter_size, embed_size):
        super().__init__()
        self.enabled = bool(getattr(config, "enabled", False))
        self.kind = str(getattr(config, "behavior", getattr(config, "kind", "plan2explore"))).lower()
        if self.kind != "plan2explore":
            raise ValueError(f"Unsupported exploration behavior '{self.kind}'.")
        self.target = str(getattr(config, "disagreement_target", "feat")).lower()
        if self.target not in {"embed", "stoch", "deter", "feat"}:
            raise ValueError(
                "Unsupported disagreement_target "
                f"'{self.target}'. This implementation supports only 'embed', 'stoch', 'deter', and 'feat'."
            )
        self.action_conditioned = bool(getattr(config, "action_conditioned", True))
        self.disagreement_log = bool(getattr(config, "disagreement_log", True))
        self.offset = int(getattr(config, "offset", 1))
        if self.offset < 1:
            raise ValueError(f"exploration.offset must be >= 1, got {self.offset}.")
        self.reward_scale = float(getattr(config, "reward_scale", 1.0))
        reward_norm_cfg = getattr(config, "reward_norm", None)
        reward_norm_enabled = reward_norm_cfg is None or bool(getattr(reward_norm_cfg, "enabled", True))
        self.reward_norm = (
            RunningMeanStd(
                momentum=0.99 if reward_norm_cfg is None else float(getattr(reward_norm_cfg, "momentum", 0.99)),
                device=str(config.device),
            )
            if reward_norm_enabled
            else None
        )

        inp_dim = int(feat_size) + (int(act_dim) if self.action_conditioned else 0)
        self.target_dim = {
            "embed": int(embed_size),
            "stoch": int(stoch_size),
            "deter": int(deter_size),
            "feat": int(feat_size),
        }[self.target]
        self._heads = nn.ModuleList(
            [
                _DisagreementHead(config, inp_dim, self.target_dim, f"plan2explore_{idx}")
                for idx in range(int(getattr(config, "ensemble_size", 5)))
            ]
        )

    def _inputs(self, feat, action=None):
        feat = to_f32(feat)
        if not self.action_conditioned:
            return feat
        if action is None:
            raise ValueError("Plan2ExploreEnsemble requires actions when action_conditioned=True.")
        return torch.cat([feat, to_f32(action)], dim=-1)

    def training_loss(self, feat, action, target):
        if target.shape[1] <= self.offset:
            zero = target.new_zeros(())
            return zero, {}
        inputs = self._inputs(feat[:, :-self.offset], action[:, :-self.offset]).detach()
        targets = to_f32(target[:, self.offset:]).detach()
        preds = [head(inputs) for head in self._heads]
        losses = [torch.mean((pred - targets) ** 2) for pred in preds]
        loss = torch.stack(losses).sum()

        with torch.no_grad():
            reward = self.intrinsic_reward(feat, action, update=True)
            disagreement = self.disagreement(feat, action)
        metrics = {
            "expl/loss": loss,
            "expl/disagreement_mean": torch.mean(disagreement),
            "expl/disagreement_std": torch.std(disagreement),
            "expl/intr_reward_mean": torch.mean(reward),
            "expl/intr_reward_std": torch.std(reward),
        }
        return loss, metrics

    def disagreement(self, feat, action=None):
        inputs = self._inputs(feat, action)
        preds = torch.stack([head(inputs) for head in self._heads], dim=0)
        disagreement = torch.std(preds, dim=0).mean(dim=-1, keepdim=True)
        if self.disagreement_log:
            disagreement = torch.log(torch.clamp(disagreement, min=1e-6))
        return disagreement

    def intrinsic_reward(self, feat, action=None, update=False):
        reward = self.disagreement(feat, action)
        if self.reward_norm is not None:
            reward = self.reward_norm.normalize(reward, update=update)
        return self.reward_scale * reward


class SymExploreEnsemble(nn.Module):
    def __init__(self, config, input_dim, act_dim, symbolic_model):
        super().__init__()
        self.enabled = bool(getattr(config, "enabled", False))
        self.kind = str(getattr(config, "behavior", getattr(config, "kind", "symexplore"))).lower()
        if self.kind != "symexplore":
            raise ValueError(f"Unsupported exploration behavior '{self.kind}'.")
        self.action_conditioned = bool(getattr(config, "action_conditioned", True))
        self.offset = int(getattr(config, "offset", 1))
        if self.offset < 1:
            raise ValueError(f"exploration.offset must be >= 1, got {self.offset}.")
        self.reward_scale = float(getattr(config, "reward_scale", 1.0))
        reward_norm_cfg = getattr(config, "reward_norm", None)
        reward_norm_enabled = reward_norm_cfg is None or bool(getattr(reward_norm_cfg, "enabled", True))
        self.reward_norm = (
            RunningMeanStd(
                momentum=0.99 if reward_norm_cfg is None else float(getattr(reward_norm_cfg, "momentum", 0.99)),
                device=str(config.device),
            )
            if reward_norm_enabled
            else None
        )
        self.__dict__["_symbolic_model"] = symbolic_model
        head_spec = symbolic_model.symexplore_head_spec()
        inp_dim = int(input_dim) + (int(act_dim) if self.action_conditioned else 0)
        self._heads = nn.ModuleList(
            [
                _SymExploreMember(config, inp_dim, head_spec, f"symexplore_{idx}")
                for idx in range(int(getattr(config, "ensemble_size", 5)))
            ]
        )

    def _inputs(self, symbolic_input, action=None):
        symbolic_input = to_f32(symbolic_input)
        if not self.action_conditioned:
            return symbolic_input
        if action is None:
            raise ValueError("SymExploreEnsemble requires actions when action_conditioned=True.")
        return torch.cat([symbolic_input, to_f32(action)], dim=-1)

    def training_loss(self, symbolic_input, action, target):
        sample_target = next(iter(target.values()))
        sample_tensor = next(iter(sample_target.values()))
        if sample_tensor.shape[1] <= self.offset:
            zero = symbolic_input.new_zeros(())
            return zero, {}
        inputs = self._inputs(symbolic_input[:, :-self.offset], action[:, :-self.offset]).detach()
        target_t1 = {
            group: {name: value[:, self.offset:].detach() for name, value in values.items()}
            for group, values in target.items()
        }
        preds = [head(inputs) for head in self._heads]
        losses = [self._symbolic_model.symexplore_training_loss(pred, target_t1) for pred in preds]
        loss = torch.stack(losses).sum()
        with torch.no_grad():
            reward = self.intrinsic_reward(symbolic_input, action, update=True)
            disagreement = self.disagreement(symbolic_input, action)
        metrics = {
            "expl/loss": loss,
            "expl/disagreement_mean": torch.mean(disagreement),
            "expl/disagreement_std": torch.std(disagreement),
            "expl/intr_reward_mean": torch.mean(reward),
            "expl/intr_reward_std": torch.std(reward),
        }
        return loss, metrics

    def disagreement(self, symbolic_input, action=None):
        inputs = self._inputs(symbolic_input, action)
        preds = [head(inputs) for head in self._heads]
        return self._symbolic_model.symexplore_disagreement(preds)

    def intrinsic_reward(self, symbolic_input, action=None, update=False):
        reward = self.disagreement(symbolic_input, action)
        if self.reward_norm is not None:
            reward = self.reward_norm.normalize(reward, update=update)
        return self.reward_scale * reward

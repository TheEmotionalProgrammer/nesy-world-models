import copy
from collections import OrderedDict

import torch
import torch.nn.functional as F
from tensordict import TensorDict
from torch import nn
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LambdaLR

import exploration
import networks
import standard.rssm as rssm
import utils.tools as tools
from optim import LaProp, clip_grad_agc_
from standard.symbolic_prediction import SymbolicPredictionHead
from utils.tools import to_f32

# To make the code easier to understand, some comments include inline tensor shape annotations using the symbols below.

# | Symbol | Meaning |
# | --- | --- |
# | B | Batch size (e.g., number of parallel environments or replay batch size) |
# | T | Time steps (sequence length) |
# | T_imag | Imagination horizon (time steps in latent rollouts) |
# | A | Action dimension |
# | E | Encoder embedding dimension |
# | F | RSSM feature dimension (S*K + D) |
# | S | Number of stochastic groups |
# | K | Number of discrete categories per stochastic group |
# | D | Deterministic state dimension |
# | G | Number of groups/blocks (e.g., BlockLinear groups) |
# | U | Hidden units (generic intermediate dimension) |
# | H, W | Image height and width |
# | C | Image channels |
# | H_feat, W_feat, C_feat | Intermediate feature map shape (spatial resolution and channels) inside CNN modules |

class Dreamer(nn.Module):
    def __init__(self, config, obs_space, act_space):
        super().__init__()
        self.device = torch.device(config.device)
        self.act_entropy = float(config.act_entropy) # entropy regularization coefficient for the actor loss, used to encourage exploration.
        self.kl_free = float(config.kl_free) # free nats for KL divergence, used to stabilize training. 
        self.imag_horizon = int(config.imag_horizon) # number of imagination steps for actor-critic updates
        self.horizon = int(config.horizon) # effective horizon for discounting, used in lambda return calculation
        self.lamb = float(config.lamb) # lambda parameter for lambda return calculation
        self.return_ema = networks.ReturnEMA(device=self.device)
        self.act_dim = act_space.n if hasattr(act_space, "n") else sum(act_space.shape)
        self.rep_loss = str(config.rep_loss)
        self._train_env_step = 0

        # World model components
        shapes = {k: tuple(v.shape) for k, v in obs_space.spaces.items()}
        self.encoder = networks.MultiEncoder(config.encoder, shapes)
        self.embed_size = self.encoder.out_dim
        self.video_key = next(iter(self.encoder.cnn_shapes), None)
        self.rssm = rssm.RSSM(
            config.rssm,
            self.embed_size,
            self.act_dim,
        )
        self._init_exploration_phase(config)
        self._setup_exploration(config, self.rssm.feat_size, self.rssm.flat_stoch, self.rssm._deter, self.embed_size)

        symbolic_prediction_config = getattr(config, "symbolic_prediction", None)
        self.symbolic_prediction = (
            SymbolicPredictionHead(
                symbolic_prediction_config,
                obs_space,
                self.rssm.feat_size,
            )
            if bool(getattr(symbolic_prediction_config, "enabled", False))
            else None
        )

        # Reward and continuation flags are predicted with MLPs.
        self.reward = networks.MLPHead(config.reward, self.rssm.feat_size)
        self.cont = networks.MLPHead(config.cont, self.rssm.feat_size)

        config.actor.shape = (act_space.n,) if hasattr(act_space, "n") else tuple(map(int, act_space.shape))
        self.act_discrete = False
        if hasattr(act_space, "multi_discrete"):
            config.actor.dist = config.actor.dist.multi_disc
            self.act_discrete = True
        elif hasattr(act_space, "discrete"):
            config.actor.dist = config.actor.dist.disc
            self.act_discrete = True
        else:
            config.actor.dist = config.actor.dist.cont

        self.random_behavior = exploration.RandomBehavior(self.act_dim, self.act_discrete)

        # Task actor-critic components
        self.task_actor = networks.MLPHead(config.actor, self.rssm.feat_size)
        self.task_value = networks.MLPHead(config.critic, self.rssm.feat_size)
        self.slow_target_update = int(config.slow_target_update)
        self.slow_target_fraction = float(config.slow_target_fraction)
        self._slow_task_value = copy.deepcopy(self.task_value)
        for param in self._slow_task_value.parameters():
            param.requires_grad = False
        self._slow_task_value_updates = 0

        self.expl_actor = None
        self.expl_value = None
        self._slow_expl_value = None
        if self._has_trainable_exploration_behavior():
            self.expl_actor = networks.MLPHead(config.actor, self.rssm.feat_size)
            self.expl_value = networks.MLPHead(config.critic, self.rssm.feat_size)
            self._slow_expl_value = copy.deepcopy(self.expl_value)
            for param in self._slow_expl_value.parameters():
                param.requires_grad = False
        self._slow_expl_value_updates = 0

        # Compatibility aliases for task behavior.
        self.actor = self.task_actor
        self.value = self.task_value
        self._slow_value = self._slow_task_value

        self._loss_scales = dict(config.loss_scales)
        self._log_grads = bool(config.log_grads)
        self._decode_observations = bool(getattr(config.decoder, "enabled", True))

        modules = {
            "rssm": self.rssm,
            "task_actor": self.task_actor,
            "task_value": self.task_value,
            "reward": self.reward,
            "cont": self.cont,
            "encoder": self.encoder,
        }
        if self.expl_actor is not None:
            modules["expl_actor"] = self.expl_actor
        if self.expl_value is not None:
            modules["expl_value"] = self.expl_value
        if self.exploration is not None:
            modules["exploration"] = self.exploration
        if self.symbolic_prediction is not None:
            modules["symbolic_prediction"] = self.symbolic_prediction

        if self.rep_loss != "dreamer":
            raise NotImplementedError(
                f"Unsupported rep_loss '{self.rep_loss}'. This implementation now keeps only the base Dreamer path."
            )

        self.decoder = None
        if self._decode_observations:
            self.decoder = networks.MultiDecoder(
                config.decoder,
                self.rssm._deter,
                self.rssm.flat_stoch,
                shapes,
            )
            recon = self._loss_scales.pop("recon")
            self._loss_scales.update({k: recon for k in self.decoder.all_keys})
            modules.update({"decoder": self.decoder})
        # count number of parameters in each module
        for key, module in modules.items():
            if isinstance(module, nn.Parameter):
                print(f"{module.numel():>14,}: {key}")
            else:
                print(f"{sum(p.numel() for p in module.parameters()):>14,}: {key}")
        self._named_params = OrderedDict()
        for name, module in modules.items():
            if isinstance(module, nn.Parameter):
                self._named_params[name] = module
            else:
                for param_name, param in module.named_parameters():
                    self._named_params[f"{name}.{param_name}"] = param
        print(f"Optimizer has: {sum(p.numel() for p in self._named_params.values())} parameters.")

        def _agc(params):
            clip_grad_agc_(params, float(config.agc), float(config.pmin), foreach=True)

        self._agc = _agc
        self._optimizer = LaProp(
            self._named_params.values(),
            lr=config.lr,
            betas=(config.beta1, config.beta2),
            eps=config.eps,
        )
        self._scaler = GradScaler()

        def lr_lambda(step):
            if config.warmup:
                return min(1.0, (step + 1) / config.warmup)
            return 1.0

        self._scheduler = LambdaLR(self._optimizer, lr_lambda=lr_lambda)

        self.train()
        self.clone_and_freeze()
        if config.compile:
            print("Compiling update function with torch.compile...")
            self._cal_grad = torch.compile(self._cal_grad, mode="reduce-overhead")

    def _update_slow_target(self):
        
        """
        Update slow-moving value target network.
        """

        if self._slow_task_value_updates % self.slow_target_update == 0:
            with torch.no_grad():
                mix = self.slow_target_fraction
                for v, s in zip(self.task_value.parameters(), self._slow_task_value.parameters()):
                    s.data.copy_(mix * v.data + (1 - mix) * s.data)
        self._slow_task_value_updates += 1
        if self.expl_value is not None and self._slow_expl_value is not None:
            if self._slow_expl_value_updates % self.slow_target_update == 0:
                with torch.no_grad():
                    mix = self.slow_target_fraction
                    for v, s in zip(self.expl_value.parameters(), self._slow_expl_value.parameters()):
                        s.data.copy_(mix * v.data + (1 - mix) * s.data)
            self._slow_expl_value_updates += 1

    def train(self, mode=True):
        super().train(mode)
        # slow_value should be always eval mode
        self._slow_task_value.train(False)
        if self._slow_expl_value is not None:
            self._slow_expl_value.train(False)
        return self

    def clone_and_freeze(self):
        # NOTE: "requires_grad" affects whether a parameter is updated
        # not whether gradients flow through its operations
        self._frozen_encoder = copy.deepcopy(self.encoder)
        self._frozen_rssm = copy.deepcopy(self.rssm)
        self._frozen_reward = copy.deepcopy(self.reward)
        self._frozen_cont = copy.deepcopy(self.cont)
        self._frozen_task_actor = copy.deepcopy(self.task_actor)
        self._frozen_task_value = copy.deepcopy(self.task_value)
        self._frozen_slow_task_value = copy.deepcopy(self._slow_task_value)
        self._frozen_expl_actor = copy.deepcopy(self.expl_actor) if self.expl_actor is not None else None
        self._frozen_expl_value = copy.deepcopy(self.expl_value) if self.expl_value is not None else None
        self._frozen_slow_expl_value = (
            copy.deepcopy(self._slow_expl_value) if self._slow_expl_value is not None else None
        )
        self._frozen_exploration = copy.deepcopy(self.exploration) if self.exploration is not None else None
        self._frozen_actor = self._frozen_task_actor
        self._frozen_value = self._frozen_task_value
        self._frozen_slow_value = self._frozen_slow_task_value
        for module in (
            self._frozen_encoder,
            self._frozen_rssm,
            self._frozen_reward,
            self._frozen_cont,
            self._frozen_task_actor,
            self._frozen_task_value,
            self._frozen_slow_task_value,
            self._frozen_expl_actor,
            self._frozen_expl_value,
            self._frozen_slow_expl_value,
            self._frozen_exploration,
        ):
            if module is not None:
                for param in module.parameters():
                    param.requires_grad_(False)

    def _init_exploration_phase(self, config):
        phases_config = getattr(config, "phases", None)
        if phases_config is None:
            raise ValueError("Missing root phases config copied to model.phases.")
        self._phases_config = phases_config
        self._task_phase = 1
        exploration_phase = getattr(phases_config, "exploration", None)
        if exploration_phase is None:
            raise ValueError("phases.exploration is required.")
        exploration_config = getattr(config, "exploration", None)
        self._exploration_enabled = bool(
            exploration_phase is not None and bool(getattr(exploration_phase, "enabled", False))
        )
        self._exploration_behavior = str(
            getattr(exploration_phase, "behavior", getattr(exploration_phase, "kind", "random"))
        ).lower()
        self._explore_steps = int(getattr(exploration_phase, "until", 0))
        self._exploration_train = self._read_phase_train(exploration_phase, "phases.exploration")
        self._phase_train = {
            1: self._read_phase_train(getattr(phases_config, "task1", None), "phases.task1"),
            2: self._read_phase_train(getattr(phases_config, "task2", None), "phases.task2"),
        }

    @staticmethod
    def _read_phase_train(phase_config, name):
        if phase_config is None or getattr(phase_config, "train", None) is None:
            raise ValueError(f"{name}.train is required.")
        train = phase_config.train
        return {
            "world_model": bool(getattr(train, "world_model", False)),
            "reward": bool(getattr(train, "reward", False)),
            "symbolic_supervision": bool(getattr(train, "symbolic_supervision", False)),
            "continue": bool(getattr(train, "continue", False)),
            "actor_value": bool(getattr(train, "actor_value", False)),
            "repval": bool(getattr(train, "repval", False)),
        }

    def _active_phase_train(self):
        return self._phase_train[2 if int(getattr(self, "_task_phase", 1)) == 2 else 1]

    def _trainable_modules_for_train_flags(self, train):
        selected = set()
        if train["world_model"]:
            selected.update(("encoder", "rssm", "decoder", "explicit_image_decoder"))
        if train["reward"]:
            selected.add("reward")
        if train["symbolic_supervision"]:
            if getattr(self, "symbolic_prediction", None) is not None:
                selected.add("symbolic_prediction")
            else:
                # NeSyDreamer inherits this method and exposes its symbolic
                # model through the "reward" module-map entry.
                selected.add("reward")
        if train["continue"]:
            selected.add("cont")
        if train["actor_value"]:
            selected.update(("actor", "value"))
        return selected

    def _active_trainable_modules(self):
        if self.exploration_phase_active():
            selected = self._trainable_modules_for_train_flags(self._exploration_train)
            if self._has_trainable_exploration_behavior():
                selected.update(("expl_actor", "expl_value", "exploration"))
            return selected
        return self._trainable_modules_for_train_flags(self._active_phase_train())

    def _apply_phase_trainability(self):
        selected = self._active_trainable_modules()
        selected_key = tuple(sorted(selected))
        if getattr(self, "_active_trainable_modules_key", None) == selected_key:
            return
        self._active_trainable_modules_key = selected_key
        module_map = self._finetune_module_map()
        for name, module in module_map.items():
            requires_grad = name in selected
            for param in module.parameters():
                param.requires_grad_(requires_grad)
        for param in self._slow_value.parameters():
            param.requires_grad_(False)
        trainable_count = sum(param.numel() for param in self.parameters() if param.requires_grad)
        print(
            f"Task phase {self._task_phase}: trainable parameters {trainable_count:,}"
        )

    def set_task_phase(self, phase):
        self._task_phase = int(phase)
        self._apply_phase_trainability()
        self.clone_and_freeze()

    def set_train_env_step(self, step):
        self._train_env_step = int(step)
        if hasattr(self, "_phase_train"):
            self._apply_phase_trainability()

    def _setup_exploration(self, config, feat_size, stoch_size, deter_size, embed_size):
        self.exploration = None
        self._frozen_exploration = None
        exploration_config = getattr(config, "exploration", None)
        self._use_intrinsic_exploration = self._has_trainable_exploration_behavior()
        if self._exploration_enabled:
            if self._exploration_behavior not in {"random", "plan2explore"}:
                raise ValueError(
                    f"Standard Dreamer supports exploration.behavior in ('random', 'plan2explore'), got "
                    f"'{self._exploration_behavior}'."
                )
        if self._use_intrinsic_exploration:
            self.exploration = exploration.Plan2ExploreEnsemble(
                exploration_config, feat_size, self.act_dim, stoch_size, deter_size, embed_size
            )

    def _behavior_mode_id(self):
        return {"random": 0.0, "plan2explore": 1.0, "symexplore": 2.0}.get(self._exploration_behavior, -1.0)

    def exploration_phase_active(self):
        return self._exploration_enabled and self._explore_steps > 0 and self._train_env_step < self._explore_steps

    def using_exploration_behavior(self):
        return self.exploration_phase_active()

    def _has_trainable_exploration_behavior(self):
        return self._exploration_enabled and self._exploration_behavior in {"plan2explore", "symexplore"}

    def _exploration_training_active(self):
        return self.exploration_phase_active() and self._has_trainable_exploration_behavior()

    def worldmodel_core_training_active(self):
        if self.exploration_phase_active():
            return self._exploration_train["world_model"]
        return self._active_phase_train()["world_model"]

    def taskAC_training_active(self):
        if self.exploration_phase_active():
            return self._exploration_train["actor_value"]
        return self._active_phase_train()["actor_value"]

    def taskrew_training_active(self):
        if self.exploration_phase_active():
            return self._exploration_train["reward"]
        return self._active_phase_train()["reward"]

    def symbolic_supervision_training_active(self):
        if self.exploration_phase_active():
            return self._exploration_train["symbolic_supervision"]
        return self._active_phase_train()["symbolic_supervision"]

    def continue_training_active(self):
        if self.exploration_phase_active():
            return self._exploration_train["continue"]
        return self._active_phase_train()["continue"]

    def repval_training_active(self):
        if self.exploration_phase_active():
            return self.taskAC_training_active() and self._exploration_train["repval"]
        train = self._active_phase_train()
        return self.taskAC_training_active() and train["repval"]

    def _active_actor(self, eval=False, use_frozen=True):
        if eval or not self.using_exploration_behavior() or self.expl_actor is None:
            return self._frozen_task_actor if use_frozen else self.task_actor
        return self._frozen_expl_actor if use_frozen else self.expl_actor

    def _log_behavior_metrics(self, metrics):
        metrics["behavior/using_exploration"] = torch.tensor(
            float(self.using_exploration_behavior()), device=self.device
        )
        metrics["behavior/using_task_actor"] = torch.tensor(
            float(not self.using_exploration_behavior()), device=self.device
        )
        metrics["behavior/exploration_mode"] = torch.tensor(self._behavior_mode_id(), device=self.device)
        metrics["behavior/expl_until"] = torch.tensor(float(self._explore_steps), device=self.device)
        metrics["behavior/taskAC_training_active"] = torch.tensor(
            float(self.taskAC_training_active()), device=self.device
        )
        metrics["behavior/taskrew_training_active"] = torch.tensor(
            float(self.taskrew_training_active()), device=self.device
        )
        metrics["behavior/symbolic_supervision_training_active"] = torch.tensor(
            float(self.symbolic_supervision_training_active()), device=self.device
        )
        metrics["behavior/continue_training_active"] = torch.tensor(
            float(self.continue_training_active()), device=self.device
        )
        metrics["behavior/repval_training_active"] = torch.tensor(
            float(self.repval_training_active()), device=self.device
        )
        metrics["behavior/worldmodel_core_training_active"] = torch.tensor(
            float(self.worldmodel_core_training_active()), device=self.device
        )
        metrics["behavior/exploration_training_active"] = torch.tensor(
            float(self._exploration_training_active()), device=self.device
        )

    def _exploration_loss(self, exploration_input, action, target):
        if self.exploration is None:
            return None, {}
        return self.exploration.training_loss(exploration_input, action, target)

    def _intrinsic_reward(self, exploration_input, action, use_frozen=True):
        module = self._frozen_exploration if use_frozen else self.exploration
        if module is None:
            raise ValueError("Intrinsic reward requested but exploration is disabled.")
        return module.intrinsic_reward(exploration_input, action, update=False)

    def reset_task_switch_modules(self, mode):
        mode = str(mode)
        reset_modules = self._task_switch_reset_modules(mode)
        module_map = self._finetune_module_map()
        for name in reset_modules:
            module = module_map.get(name)
            if module is not None:
                self._reset_module_parameters(module)
        if mode in {"actor_value", "heads"}:
            self._slow_task_value = copy.deepcopy(self.task_value)
            for param in self._slow_task_value.parameters():
                param.requires_grad_(False)
            self._slow_value = self._slow_task_value
            self._slow_task_value_updates = 0
            if hasattr(self.return_ema, "reset"):
                self.return_ema.reset()
        self._clear_optimizer_state_for_modules(reset_modules)
        self.clone_and_freeze()
        print(f"Task-switch reset '{mode}' applied.")

    @staticmethod
    def _task_switch_reset_modules(mode):
        reset_modules = {
            "none": (),
            "actor_value": ("actor", "value"),
            "reward": ("reward",),
            "cont": ("cont",),
            "continue": ("cont",),
            "reward_cont": ("reward", "cont"),
            "reward_continue": ("reward", "cont"),
            "heads": ("reward", "cont", "actor", "value"),
        }
        if mode not in reset_modules:
            raise ValueError(f"Unsupported task-switch reset '{mode}'. Expected one of {tuple(reset_modules)}.")
        return reset_modules[mode]

    @staticmethod
    def _reset_module_parameters(module):
        reset = getattr(module, "reset_parameters", None)
        if callable(reset):
            reset()
        else:
            module.apply(tools.weight_init_)

    def _clear_optimizer_state_for_modules(self, module_names):
        module_map = self._finetune_module_map()
        params = set()
        for name in module_names:
            module = module_map.get(name)
            if module is not None:
                params.update(module.parameters())
        reset_count = 0
        for param in params:
            if param in self._optimizer.state:
                self._optimizer.state.pop(param)
                reset_count += 1
        self._optimizer.zero_grad(set_to_none=True)
        return reset_count

    def _finetune_module_map(self):
        module_map = {
            "encoder": self.encoder,
            "rssm": self.rssm,
            "reward": self.reward,
            "cont": self.cont,
            "actor": self.actor,
            "value": self.value,
        }
        if self.decoder is not None:
            module_map["decoder"] = self.decoder
        if self.expl_actor is not None:
            module_map["expl_actor"] = self.expl_actor
        if self.expl_value is not None:
            module_map["expl_value"] = self.expl_value
        if self.exploration is not None:
            module_map["exploration"] = self.exploration
        if self.symbolic_prediction is not None:
            module_map["symbolic_prediction"] = self.symbolic_prediction
        return module_map

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        # Re-establish shared memory after moving the model to a new device
        self.clone_and_freeze()
        return self

    def _actor_critic_active(self):
        return self.taskAC_training_active() or self._exploration_training_active()

    def _random_action(self, batch_size):
        return self.random_behavior.act(batch_size, self.device)

    @torch.no_grad()
    def act(self, obs, state, eval=False):

        """
        Policy inference step.
        """

        # obs: dict of (B, *), state: (stoch: (B, S, K), deter: (B, D), prev_action: (B, A))
        torch.compiler.cudagraph_mark_step_begin()
        p_obs = self.preprocess(obs)
        
        embed = self._frozen_encoder(p_obs) # (B, E)
        prev_stoch, prev_deter, prev_action = (
            state["stoch"],
            state["deter"],
            state["prev_action"],
        )
        
        stoch, deter, _ = self._frozen_rssm.obs_step(prev_stoch, prev_deter, prev_action, embed, obs["is_first"]) # (B, S, K), (B, D)
        feat = self._frozen_rssm.get_feat(stoch, deter) # (B, F)
        action_actor = self._active_actor(eval=eval, use_frozen=True)
        action_dist = action_actor(feat) # (B, A)

        # Use the policy mode (e.g. gaussian mean) for evaluation and a reparameterized sample for exploration during training.
        if eval:
            action = action_dist.mode
        elif self.using_exploration_behavior() and self._exploration_behavior == "random":
            action = self._random_action(obs.shape[0])
        else:
            action = action_dist.rsample()

        return action, TensorDict(
            {"stoch": stoch, "deter": deter, "prev_action": action},
            batch_size=state.batch_size,
        )

    @torch.no_grad()
    def get_initial_state(self, B):
        stoch, deter = self.rssm.initial(B)
        action = torch.zeros(B, self.act_dim, dtype=torch.float32, device=self.device)
        return TensorDict({"stoch": stoch, "deter": deter, "prev_action": action}, batch_size=(B,))

    @torch.no_grad()
    def video_pred(self, data, initial):
        if not self._decode_observations:
            raise NotImplementedError("video_pred requires decoder.enabled=True.")
        torch.compiler.cudagraph_mark_step_begin()
        p_data = self.preprocess(data)
        return self._video_pred(p_data, initial)

    def _video_pred(self, data, initial):
        """Video prediction utility."""
        if self.video_key is None:
            raise NotImplementedError("video_pred requires at least one CNN observation key.")

        B = min(data["action"].shape[0], 6)
        # (B, T, E)
        embed = self.encoder(data)

        post_stoch, post_deter, _ = self.rssm.observe(
            embed[:B, :5],
            data["action"][:B, :5],
            tuple(val[:B] for val in initial),
            data["is_first"][:B, :5],
        )
        recon = self.decoder(post_stoch, post_deter)[self.video_key].mode()[:B]
        init_stoch, init_deter = post_stoch[:, -1], post_deter[:, -1]
        prior_stoch, prior_deter = self.rssm.imagine_with_action(
            init_stoch,
            init_deter,
            data["action"][:B, 5:],
        )
        openl = self.decoder(prior_stoch, prior_deter)[self.video_key].mode()
        model = torch.cat([recon[:, :5], openl], 1)
        truth = data[self.video_key][:B]
        error = (model - truth + 1.0) / 2.0
        return torch.cat([truth, model, error], 2)

    def update(self, replay_buffer):

        """
        Sample a batch from replay buffer and perform one optimization step.
        """

        data, index, initial = replay_buffer.sample()
        torch.compiler.cudagraph_mark_step_begin()
        p_data = self.preprocess(data)
        self._update_slow_target()
        metrics = {}
        with autocast(device_type=self.device.type, dtype=torch.float16):
            (stoch, deter), mets = self._cal_grad(p_data, initial)
        self._scaler.unscale_(self._optimizer)  # unscale grads in params
        if self._log_grads:
            old_params = [p.data.clone().detach() for p in self._named_params.values()]
            grads = [p.grad for p in self._named_params.values() if p.grad is not None]  # log grads before clipping
            metrics["opt/grad_norm"] = tools.compute_global_norm(grads)
            metrics["opt/grad_rms"] = tools.compute_rms(grads)
        self._agc(self._named_params.values())  # clipping
        self._scaler.step(self._optimizer)  # update params
        self._scaler.update()  # adjust scale
        self._scheduler.step()  # increment scheduler
        self._optimizer.zero_grad(set_to_none=True)  # reset grads
        self.clone_and_freeze()
        mets["opt/lr"] = self._scheduler.get_lr()[0]
        mets["opt/grad_scale"] = self._scaler.get_scale()
        if self._log_grads:
            updates = [(new - old) for (new, old) in zip(self._named_params.values(), old_params)]
            mets["opt/param_rms"] = tools.compute_rms(self._named_params.values())
            mets["opt/update_rms"] = tools.compute_rms(updates)
        metrics.update(mets)
        # update latent vectors in replay buffer
        replay_buffer.update(index, stoch.detach(), deter.detach())
        
        return metrics

    def _cal_grad(self, data, initial):

        """
        Compute gradients for one batch:
        1) World model loss (dynamics + representation)
        2) Dreamer reconstruction losses
        3) Imagination rollouts for actor-critic updates
        4) Replay-based value learning
        # TODO: make more modular. 
        """

        # data: dict of (B, T, *), initial: (stoch: (B, S, K), deter: (B, D))
        losses = {}
        metrics = {}
        B, T = data.shape

        # === World model: posterior rollout and KL losses ===
        embed = self.encoder(data) # (B, T, E)
        post_stoch, post_deter, post_logit = self.rssm.observe(embed, data["action"], initial, data["is_first"]) # (B, T, S, K), (B, T, D), (B, T, S, K)
        _, prior_logit = self.rssm.prior(post_deter)  # (B, T, S, K)
        dyn_loss, rep_loss = self.rssm.kl_loss(post_logit, prior_logit, self.kl_free)
        if self.worldmodel_core_training_active():
            losses["dyn"] = torch.mean(dyn_loss)
            losses["rep"] = torch.mean(rep_loss)

        # === Dreamer reconstruction losses ===
        feat = self.rssm.get_feat(post_stoch, post_deter) # (B, T, F)
        if self.exploration is None or self.exploration.target == "feat":
            expl_target = feat
        elif self.exploration.target == "stoch":
            expl_target = post_stoch.reshape(*post_stoch.shape[:-2], -1)
        elif self.exploration.target == "deter":
            expl_target = post_deter
        elif self.exploration.target == "embed":
            expl_target = embed
        else:
            raise ValueError(f"Unsupported exploration target '{self.exploration.target}'.")
        expl_loss, expl_metrics = (None, {})
        if self._exploration_training_active():
            expl_loss, expl_metrics = self._exploration_loss(feat, data["action"], expl_target)
        if self.worldmodel_core_training_active() and self._decode_observations:
            recon_losses = {
                key: torch.mean(-dist.log_prob(data[key])) for key, dist in self.decoder(post_stoch, post_deter).items()
            }
            losses.update(recon_losses)
        # reward and continue
        if self.taskrew_training_active():
            losses["rew"] = torch.mean(-self.reward(feat).log_prob(to_f32(data["reward"])))
        if self.symbolic_supervision_training_active():
            if self.symbolic_prediction is None:
                raise ValueError(
                    "Symbolic supervision is active, but standard Dreamer's "
                    "symbolic prediction head is disabled."
                )
            sym_loss, sym_metrics = self.symbolic_prediction.training_loss(feat, data)
            losses["sym"] = sym_loss
            metrics.update(sym_metrics)
        cont = 1.0 - to_f32(data["is_terminal"])
        if self.continue_training_active():
            losses["con"] = torch.mean(-self.cont(feat).log_prob(cont))
        # log
        metrics["dyn_entropy"] = torch.mean(self.rssm.get_dist(prior_logit).entropy())
        metrics["rep_entropy"] = torch.mean(self.rssm.get_dist(post_logit).entropy())
        metrics["decoder/enabled"] = torch.tensor(float(self._decode_observations), device=self.device)
        if expl_loss is not None:
            losses["expl"] = expl_loss
            metrics.update(expl_metrics)
            metrics["expl/enabled"] = torch.tensor(1.0, device=self.device)
        else:
            metrics["expl/enabled"] = torch.tensor(0.0, device=self.device)
        self._log_behavior_metrics(metrics)

        # === Task imagination rollout for actor-critic ===
        sf_imagination = None
        if self.taskAC_training_active():
            start = (
                post_stoch.reshape(-1, *post_stoch.shape[2:]).detach(), # (B*T, S, K)
                post_deter.reshape(-1, *post_deter.shape[2:]).detach(), # (B*T, D)
            )

            # (B, T, ...) -> (B*T, ...)
            imag_feat, imag_action = self._imagine(start, self.imag_horizon + 1, actor_module=self._frozen_task_actor) 
            imag_feat, imag_action = imag_feat.detach(), imag_action.detach()
            sf_imagination = (imag_feat, imag_action)
            imag_reward = self._frozen_reward(imag_feat).mode() # (B*T, T_imag, 1)
            imag_cont = self._frozen_cont(imag_feat).mean # (B*T, T_imag, 1)  probability of continuation
            imag_value = self._frozen_task_value(imag_feat).mode() # (B*T, T_imag, 1)
            imag_slow_value = self._frozen_slow_task_value(imag_feat).mode()
            disc = 1 - 1 / self.horizon
            # (B*T, T_imag, 1)
            weight = torch.cumprod(imag_cont * disc, dim=1)
            last = torch.zeros_like(imag_cont)
            term = 1 - imag_cont
            ret = self._lambda_return(
                last, term, imag_reward, imag_value, imag_value, disc, self.lamb
            )  # (B*T, T_imag-1, 1)
            ret_offset, ret_scale = self.return_ema(ret)

            # Compute advantage
            adv = (ret - imag_value[:, :-1]) / ret_scale # (B*T, T_imag-1, 1)

            policy = self.task_actor(imag_feat)
            logpi = policy.log_prob(imag_action)[:, :-1].unsqueeze(-1) # (B*T, T_imag-1, 1)
            entropy = policy.entropy()[:, :-1].unsqueeze(-1)
            losses["policy"] = torch.mean(weight[:, :-1].detach() * -(logpi * adv.detach() + self.act_entropy * entropy))

            imag_value_dist = self.task_value(imag_feat)
            # (B*T, T_imag, 1)
            tar_padded = torch.cat([ret, 0 * ret[:, -1:]], 1)
            losses["value"] = torch.mean(
                weight[:, :-1].detach()
                * (-imag_value_dist.log_prob(tar_padded.detach()) - imag_value_dist.log_prob(imag_slow_value.detach()))[
                    :, :-1
                ].unsqueeze(-1)
            )
            # log
            ret_normed = (ret - ret_offset) / ret_scale
            metrics["ret"] = torch.mean(ret_normed)
            metrics["ret_005"] = self.return_ema.ema_vals[0]
            metrics["ret_095"] = self.return_ema.ema_vals[1]
            metrics["adv"] = torch.mean(adv)
            metrics["adv_std"] = torch.std(adv)
            metrics["con"] = torch.mean(imag_cont)
            metrics["rew"] = torch.mean(imag_reward)
            metrics["val"] = torch.mean(imag_value)
            metrics["tar"] = torch.mean(ret)
            metrics["slowval"] = torch.mean(imag_slow_value)
            metrics["weight"] = torch.mean(weight)
            metrics["action_entropy"] = torch.mean(entropy)
            metrics.update(tools.tensorstats(imag_action, "action"))
            metrics["task/policy"] = losses["policy"]
            metrics["task/value"] = losses["value"]
            metrics["task/ret"] = torch.mean(ret)

            # === Replay-based value learning (keep gradients through world model) ===
            last, term, reward = (
                to_f32(data["is_last"]),
                to_f32(data["is_terminal"]),
                to_f32(data["reward"]),
            )
            feat = self.rssm.get_feat(post_stoch, post_deter)
            boot = ret[:, 0].reshape(B, T, 1)
            value = self._frozen_task_value(feat).mode()
            slow_value = self._frozen_slow_task_value(feat).mode()
            disc = 1 - 1 / self.horizon
            weight = 1.0 - last
            ret = self._lambda_return(last, term, reward, value, boot, disc, self.lamb)
            ret_padded = torch.cat([ret, 0 * ret[:, -1:]], 1)

            # Keep this attached to the world model so gradients can flow through
            if self.repval_training_active():
                value_dist = self.task_value(feat)
                losses["repval"] = torch.mean(
                    weight[:, :-1]
                    * (-value_dist.log_prob(ret_padded.detach()) - value_dist.log_prob(slow_value.detach()))[:, :-1].unsqueeze(
                        -1
                    )
                )
                # log
                metrics.update(tools.tensorstats(ret, "ret_replay"))
                metrics.update(tools.tensorstats(value, "value_replay"))
                metrics.update(tools.tensorstats(slow_value, "slow_value_replay"))

        # === Exploration imagination rollout ===
        if self._exploration_training_active():
            start = (
                post_stoch.reshape(-1, *post_stoch.shape[2:]).detach(),
                post_deter.reshape(-1, *post_deter.shape[2:]).detach(),
            )
            imag_feat, imag_action = self._imagine(start, self.imag_horizon + 1, actor_module=self._frozen_expl_actor)
            imag_feat, imag_action = imag_feat.detach(), imag_action.detach()
            imag_reward = self._intrinsic_reward(imag_feat, imag_action, use_frozen=True)
            imag_cont = self._frozen_cont(imag_feat).mean
            imag_value = self._frozen_expl_value(imag_feat).mode()
            imag_slow_value = self._frozen_slow_expl_value(imag_feat).mode()
            disc = 1 - 1 / self.horizon
            weight = torch.cumprod(imag_cont * disc, dim=1)
            last = torch.zeros_like(imag_cont)
            term = 1 - imag_cont
            ret = self._lambda_return(last, term, imag_reward, imag_value, imag_value, disc, self.lamb)
            _, ret_scale = self.return_ema(ret)
            adv = (ret - imag_value[:, :-1]) / ret_scale

            policy = self.expl_actor(imag_feat)
            logpi = policy.log_prob(imag_action)[:, :-1].unsqueeze(-1)
            entropy = policy.entropy()[:, :-1].unsqueeze(-1)
            losses["expl_policy"] = torch.mean(
                weight[:, :-1].detach() * -(logpi * adv.detach() + self.act_entropy * entropy)
            )

            imag_value_dist = self.expl_value(imag_feat)
            tar_padded = torch.cat([ret, 0 * ret[:, -1:]], 1)
            losses["expl_value"] = torch.mean(
                weight[:, :-1].detach()
                * (-imag_value_dist.log_prob(tar_padded.detach()) - imag_value_dist.log_prob(imag_slow_value.detach()))[
                    :, :-1
                ].unsqueeze(-1)
            )

            last = to_f32(data["is_last"])
            term = to_f32(data["is_terminal"])
            reward = self._intrinsic_reward(feat, data["action"], use_frozen=True)
            boot = ret[:, 0].reshape(B, T, 1)
            value = self._frozen_expl_value(feat).mode()
            slow_value = self._frozen_slow_expl_value(feat).mode()
            weight = 1.0 - last
            ret = self._lambda_return(last, term, reward, value, boot, disc, self.lamb)
            ret_padded = torch.cat([ret, 0 * ret[:, -1:]], 1)
            value_dist = self.expl_value(feat)
            losses["expl_repval"] = torch.mean(
                weight[:, :-1]
                * (-value_dist.log_prob(ret_padded.detach()) - value_dist.log_prob(slow_value.detach()))[:, :-1].unsqueeze(
                    -1
                )
            )
            metrics["expl/policy"] = losses["expl_policy"]
            metrics["expl/value"] = losses["expl_value"]
            metrics["expl/ret"] = torch.mean(ret)

        if getattr(self, "successor_features", None) is not None:
            metrics.update(self._train_successor_features(data, feat, sf_imagination))

        def _loss_scale(name):
            if name == "expl":
                return 1.0
            if name.startswith("expl_"):
                return self._loss_scales[name.removeprefix("expl_")]
            return self._loss_scales[name]

        if not losses:
            raise ValueError("No active training losses for the current phase and exploration config.")
        total_loss = sum(value * _loss_scale(name) for name, value in losses.items())
        self._scaler.scale(total_loss).backward()

        metrics.update({f"loss/{name}": loss for name, loss in losses.items()})
        metrics.update({"opt/loss": total_loss})
        return (post_stoch, post_deter), metrics

    @torch.no_grad()
    def _imagine(self, start, imag_horizon, actor_module=None):

        """
        Roll-out the policy in latent space for a given imagination horizon.
        """

        actor_module = self._frozen_task_actor if actor_module is None else actor_module
        feats = [] 
        actions = []
        stoch, deter = start # (B, S, K), (B, D)
        for _ in range(imag_horizon):
            feat = self._frozen_rssm.get_feat(stoch, deter) # (B, F)
            action = actor_module(feat).rsample() # (B, A)
            feats.append(feat)
            actions.append(action)
            stoch, deter = self._frozen_rssm.imagine_step(stoch, deter, action)

        # Stack along sequence dim T_imag.
        return torch.stack(feats, dim=1), torch.stack(actions, dim=1) # (B, T_imag, F), (B, T_imag, A)

    @torch.no_grad()
    def _lambda_return(self, last, term, reward, value, boot, disc, lamb):

        """
        Calculate lambda return.
        lamb=1 means discounted Monte Carlo return.
        lamb=0 means fixed 1-step return.
        """
        
        assert last.shape == term.shape == reward.shape == value.shape == boot.shape
        live = (1 - to_f32(term))[:, 1:] * disc
        cont = (1 - to_f32(last))[:, 1:] * lamb
        interm = reward[:, 1:] + (1 - cont) * live * boot[:, 1:]
        out = [boot[:, -1]]
        for i in reversed(range(live.shape[1])):
            out.append(interm[:, i] + live[:, i] * cont[:, i] * out[-1])
        return torch.stack(list(reversed(out))[:-1], 1)

    @torch.no_grad()
    def preprocess(self, data):

        """
        Preprocess the observation data.
        """

        if "image" in data:
            data["image"] = to_f32(data["image"]) / 255.0
        if "agent_pos" in data:
            data["agent_pos"] = to_f32(data["agent_pos"])
        return data

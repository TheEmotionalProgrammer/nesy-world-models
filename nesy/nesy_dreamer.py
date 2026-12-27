import copy
from collections import OrderedDict

import torch
import utils.distributions as dists
import utils.tools as tools
from tensordict import TensorDict
from torch import nn
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import LambdaLR

import exploration
import networks
import standard.rssm as standard_rssm
from standard.dreamer import Dreamer
from optim import LaProp, clip_grad_agc_
from nesy.planning import RewardOnlyMCTS
from nesy.planning.symbolic_evaluation import (
    planning_reward_from_predictions,
    planning_terminal_from_predictions,
    resolve_reward_spec,
)
from nesy.symbolic import build_symbolic_model
from utils.tools import to_f32

class NeSyDreamer(Dreamer):
    def __init__(self, config, env_config, obs_space, act_space):
        nn.Module.__init__(self)
        self.device = torch.device(config.device)
        self.act_entropy = float(config.act_entropy)
        self.kl_free = float(config.kl_free)
        self.imag_horizon = int(config.imag_horizon)
        self.horizon = int(config.horizon)
        self.lamb = float(config.lamb)
        self.return_ema = networks.ReturnEMA(device=self.device)
        self.act_dim = act_space.n if hasattr(act_space, "n") else sum(act_space.shape)
        self.rep_loss = str(config.rep_loss)
        self._log_grads = bool(config.log_grads)
        self._loss_scales = dict(config.loss_scales)
        self._decode_observations = bool(getattr(config.decoder, "enabled", True))
        self._num_updates = 0
        self._train_env_step = 0
        reward_loss_cfg = getattr(config.symbolic, "reward_loss", None)
        self._use_symbolic_reward_loss = True if reward_loss_cfg is None else bool(reward_loss_cfg.enabled)
        continue_loss_cfg = getattr(config.symbolic, "continue_loss", None)
        self._use_continue_loss = True if continue_loss_cfg is None else bool(continue_loss_cfg.enabled)
        self._symbolic_continue = bool(getattr(config.symbolic, "symbolic_continue", False))
        self._decode_with_predicted_symbolic_state = bool(
            getattr(config.symbolic, "decode_with_predicted_symbolic_state", False)
        )
        pure_planning_config = getattr(config.symbolic, "pure_planning", None)
        phases_config = getattr(config, "phases", None)
        self._pure_planning_task1 = bool(getattr(getattr(phases_config, "task1", None), "pure_planning", False))
        self._pure_planning_task2 = bool(getattr(getattr(phases_config, "task2", None), "pure_planning", False))
        self._pure_planning_config = pure_planning_config
        self._task_phase = 1

        # World model components
        shapes = {k: tuple(v.shape) for k, v in obs_space.spaces.items()}
        self.encoder = networks.MultiEncoder(config.encoder, shapes)
        self.embed_size = self.encoder.out_dim
        self.video_key = next(iter(self.encoder.cnn_shapes), None)
        self.rssm = standard_rssm.RSSM(config.rssm, self.embed_size, self.act_dim)
        
        # The env-specific symbolic model reads only z_sym and defines:
        # - the symbolic state structure,
        # - how reward is inferred from symbolic probabilities (The ProbLog inference),
        # - optional direct symbolic supervision.
        symbolic_input_dim = self.rssm.feat_size
        self.symbolic_model = build_symbolic_model(env_config, config.symbolic, obs_space, symbolic_input_dim)
        self._init_exploration_phase(config)
        self._setup_nesy_exploration(config)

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
        self._pure_planning_planner = None
        if self._pure_planning_task1 or self._pure_planning_task2:
            if pure_planning_config is None or getattr(pure_planning_config, "planner", None) is None:
                raise ValueError("model.symbolic.pure_planning.planner is required when pure planning is enabled.")
            self._pure_planning_planner = RewardOnlyMCTS(self, pure_planning_config.planner)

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

        self.actor = self.task_actor
        self.value = self.task_value
        self._slow_value = self._slow_task_value

        if self.rep_loss != "dreamer":
            raise NotImplementedError(
                f"Unsupported rep_loss '{self.rep_loss}'. This implementation supports only the base Dreamer path."
            )

        decoder_shapes = dict(shapes)
        self._explicit_image_decoder = None
        decoder_flat_stoch = self.rssm.flat_stoch
        self.decoder = None
        if self._decode_observations:
            self.decoder = networks.MultiDecoder(config.decoder, self.rssm._deter, decoder_flat_stoch, decoder_shapes)
            recon = self._loss_scales.pop("recon")
            self._loss_scales.update({k: recon for k in self.decoder.all_keys})

        modules = {
            "encoder": self.encoder,
            "rssm": self.rssm,
            "symbolic_model": self.symbolic_model,
            "cont": self.cont,
            "task_actor": self.task_actor,
            "task_value": self.task_value,
        }
        if self.decoder is not None:
            modules["decoder"] = self.decoder
        if self.expl_actor is not None:
            modules["expl_actor"] = self.expl_actor
        if self.expl_value is not None:
            modules["expl_value"] = self.expl_value
        if self.exploration is not None:
            modules["exploration"] = self.exploration

        for key, module in modules.items():
            print(f"{sum(p.numel() for p in module.parameters()):>14,}: {key}")
        self._named_params = OrderedDict()
        for name, module in modules.items():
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

    def _setup_nesy_exploration(self, config):
        self.exploration = None
        self._frozen_exploration = None
        exploration_config = getattr(config, "exploration", None)
        self._use_intrinsic_exploration = self._has_trainable_exploration_behavior()
        if self._exploration_enabled and self._exploration_behavior not in {"random", "plan2explore", "symexplore"}:
            raise ValueError(
                f"Unsupported exploration.behavior '{self._exploration_behavior}' for NeSyDreamer."
            )
        if not self._use_intrinsic_exploration:
            return
        if self._exploration_behavior == "plan2explore":
            self.exploration = exploration.Plan2ExploreEnsemble(
                exploration_config,
                self.rssm.feat_size,
                self.act_dim,
                self.rssm.flat_stoch,
                self.rssm._deter,
                self.embed_size,
            )
        elif self._exploration_behavior == "symexplore":
            self.exploration = exploration.SymExploreEnsemble(
                exploration_config,
                self.rssm.feat_size,
                self.act_dim,
                self.symbolic_model,
            )
        else:
            raise ValueError(f"Unsupported exploration.behavior '{self._exploration_behavior}'.")

    def _exploration_input(self, stoch, deter):
        return self.rssm.get_feat(stoch, deter)

    def clone_and_freeze(self):
        # NOTE: "requires_grad" affects whether a parameter is updated
        # not whether gradients flow through its operations
        self._frozen_encoder = copy.deepcopy(self.encoder)
        self._frozen_rssm = copy.deepcopy(self.rssm)
        self._frozen_symbolic_model = copy.deepcopy(self.symbolic_model)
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
            self._frozen_symbolic_model,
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

    def _finetune_module_map(self):
        module_map = {
            "encoder": self.encoder,
            "rssm": self.rssm,
            "reward": self.symbolic_model,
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
        return module_map

    def latent_tuple(self, state):
        return state["stoch"], state["deter"]

    def attach_latents_to_transition(self, trans, state):
        trans["stoch"] = state["stoch"]
        trans["deter"] = state["deter"]
        return trans

    def set_task_phase(self, phase):
        super().set_task_phase(phase)

    def pure_planning_active(self):
        if self.exploration_phase_active():
            return False
        if self._task_phase == 1:
            return self._pure_planning_task1
        if self._task_phase == 2:
            return self._pure_planning_task2
        return False

    def taskAC_training_active(self):
        return super().taskAC_training_active() and not self.pure_planning_active()

    def symbolic_predictions_from_state(self, state, use_frozen=True):
        return self._symbolic_predictions_from_latent(state["stoch"], state["deter"], use_frozen=use_frozen)

    @torch.no_grad()
    def observe(self, obs, state, use_frozen=True, deterministic=False):
        """
        Posterior step z_t ~ q(z_t | f(h_{t-1}, z_{t-1}, a_{t-1}), o_t).
        """
        torch.compiler.cudagraph_mark_step_begin()
        p_obs = self.preprocess(obs)
        encoder = self._frozen_encoder if use_frozen else self.encoder
        rssm = self._frozen_rssm if use_frozen else self.rssm
        embed = encoder(p_obs)
        stoch, deter, _ = rssm.obs_step(
            state["stoch"],
            state["deter"],
            state["prev_action"],
            embed,
            obs["is_first"],
            deterministic=deterministic,
        )
        return TensorDict(
            {"stoch": stoch, "deter": deter, "prev_action": state["prev_action"]},
            batch_size=state.batch_size,
        )

    @torch.no_grad()
    def imagine_step(self, state, action, use_frozen=True, deterministic=False):

        """
        Imagine one step ahead in the latent space, given the previous state and action.
        """

        rssm = self._frozen_rssm if use_frozen else self.rssm
        stoch, deter = rssm.imagine_step(state["stoch"], state["deter"], action, deterministic=deterministic)
        return TensorDict(
            {"stoch": stoch, "deter": deter, "prev_action": action},
            batch_size=state.batch_size,
        )

    def one_hot_action(self, action_index, batch_size=1):
        action = torch.zeros(batch_size, self.act_dim, dtype=torch.float32, device=self.device)
        action[..., int(action_index)] = 1.0
        return action

    @torch.no_grad()
    def _pure_planning_action(self, posterior):
        if self._pure_planning_planner is None:
            raise ValueError("Pure planning requested but no planner is configured.")
        actions = []
        for batch_idx in range(posterior.batch_size[0]):
            root = posterior[batch_idx : batch_idx + 1]
            action_index, _ = self._pure_planning_planner.plan(root)
            actions.append(self.one_hot_action(action_index, batch_size=1))
        return torch.cat(actions, dim=0)

    @torch.no_grad()
    def act(self, obs, state, eval=False):
        torch.compiler.cudagraph_mark_step_begin()
        p_obs = self.preprocess(obs)
        embed = self._frozen_encoder(p_obs)
        deterministic_root = bool(
            eval
            and self.pure_planning_active()
            and getattr(self._pure_planning_config.planner, "deterministic_root_posterior", False)
        )
        stoch, deter, _ = self._frozen_rssm.obs_step(
            state["stoch"],
            state["deter"],
            state["prev_action"],
            embed,
            obs["is_first"],
            deterministic=deterministic_root,
        )
        posterior = TensorDict(
            {"stoch": stoch, "deter": deter, "prev_action": state["prev_action"]},
            batch_size=state.batch_size,
        )
        if eval and self.pure_planning_active():
            action = self._pure_planning_action(posterior)
        else:
            feat = self._frozen_rssm.get_feat(stoch, deter)
            action_actor = self._active_actor(eval=eval, use_frozen=True)
            action_dist = action_actor(feat)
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

    def _decoder_stoch_input(self, stoch, use_frozen=False):
        return stoch.reshape(*stoch.shape[:-2], -1)

    def _symbolic_predictions_from_feat(self, feat, use_frozen=False):

        """
        Compute distribution over symbols given the full RSSM state (already turned into whole feat)
        """

        symbolic_model = self._frozen_symbolic_model if use_frozen else self.symbolic_model
        return symbolic_model(feat)

    def _symbolic_predictions_from_latent(self, stoch, deter, use_frozen=False):

        """
        Compute distribution over symbols given the stoch and deter parts of the RSSM state.
        """

        return self._symbolic_predictions_from_feat(
            self.rssm.get_feat(stoch, deter),
            use_frozen=use_frozen,
        )

    def update(self, replay_buffer):

        """
        Sample a batch from replay and perform one optimization step.
        """

        data, index, initial = replay_buffer.sample()
        torch.compiler.cudagraph_mark_step_begin()
        p_data = self.preprocess(data)
        self._update_slow_target()
        with autocast(device_type=self.device.type, dtype=torch.float16):
            latents, metrics = self._cal_grad(p_data, initial)
        self._scaler.unscale_(self._optimizer)
        if self._log_grads:
            old_params = [p.data.clone().detach() for p in self._named_params.values()]
            grads = [p.grad for p in self._named_params.values() if p.grad is not None]
            metrics["opt/grad_norm"] = tools.compute_global_norm(grads)
            metrics["opt/grad_rms"] = tools.compute_rms(grads)
        self._agc(self._named_params.values())
        self._scaler.step(self._optimizer)
        self._scaler.update()
        self._scheduler.step()
        self._optimizer.zero_grad(set_to_none=True)
        self.clone_and_freeze()
        metrics["opt/lr"] = self._scheduler.get_lr()[0]
        metrics["opt/grad_scale"] = self._scaler.get_scale()
        if self._log_grads:
            updates = [(new - old) for (new, old) in zip(self._named_params.values(), old_params)]
            metrics["opt/param_rms"] = tools.compute_rms(self._named_params.values())
            metrics["opt/update_rms"] = tools.compute_rms(updates)
        replay_buffer.update(index, *(latent.detach() for latent in latents))

        self._num_updates += 1 # used for (optional) symbolic supervision scheduling 

        return metrics

    def transform_env_reward(self, trans):

        """
        Preserve the original environment reward for logging, but replace the
        task reward seen by the symbolic agent with the symbolic target.
        NOTE: this should not be needed anymore.
        """

        if "log_env_reward" not in trans:
            trans["log_env_reward"] = trans["reward"].clone()
        trans["reward"] = self.symbolic_model.reward_target(trans)
        return trans

    def _cal_grad(self, data, initial):
        
        """Compute gradients for one batch:
        1) World model loss (dynamics + representation)
        2) Dreamer reconstruction losses
        3) Symbolic reward loss and optional direct symbolic supervision
        4) Imagination rollouts for actor-critic updates
        5) Replay-based value learning
        This is basically the same as in Dreamer but the symbolic model requires us to rewrite the function
        # TODO: make more modular. 
        """

        losses = {}
        metrics = {}
        batch_size, horizon = data.shape

        # === World model: posterior rollout and KL losses ===
        embed = self.encoder(data)
        post_stoch, post_deter, post_logits = self.rssm.observe(embed, data["action"], initial, data["is_first"])
        _, prior_logits = self.rssm.prior(post_deter)
        dyn_loss, rep_loss = self.rssm.kl_loss(post_logits, prior_logits, self.kl_free)
        feat = self.rssm.get_feat(post_stoch, post_deter)
        exploration_input = self._exploration_input(post_stoch, post_deter)
        if self.exploration is None:
            expl_target = feat
        elif self.exploration.kind == "symexplore":
            expl_target = self.symbolic_model.symexplore_target(data)
        elif self.exploration.target == "stoch":
            expl_target = post_stoch.reshape(*post_stoch.shape[:-2], -1)
        elif self.exploration.target == "deter":
            expl_target = post_deter
        elif self.exploration.target == "embed":
            expl_target = embed
        elif self.exploration.target == "feat":
            expl_target = feat
        else:
            raise ValueError(f"Unsupported exploration target '{self.exploration.target}'.")
        expl_loss, expl_metrics = (None, {})
        if self._exploration_training_active():
            expl_loss, expl_metrics = self._exploration_loss(exploration_input, data["action"], expl_target)
        replay_latents = (post_stoch, post_deter)
        if self.worldmodel_core_training_active():
            losses["dyn"] = torch.mean(dyn_loss)
            losses["rep"] = torch.mean(rep_loss)

        # === Dreamer reconstruction losses ===
        if self.worldmodel_core_training_active() and self._decode_observations:
            decoder_stoch = self._decoder_stoch_input(post_stoch, use_frozen=False)
            recon_losses = {
                key: torch.mean(-dist.log_prob(data[key]))
                for key, dist in self.decoder(decoder_stoch, post_deter).items()
            }
            losses.update(recon_losses)

        # === Symbolic reward path ===

        # Reward is inferred through the env-specific symbolic model fed by the selected symbolic input.
        symbolic_predictions = self._symbolic_predictions_from_latent(post_stoch, post_deter, use_frozen=False)
        reward_target = self.symbolic_model.reward_target(data)
        reward_dist = self.symbolic_model.reward_dist(symbolic_predictions)

        # Compute direct symbolic reward loss if enabled (usually enabled unless ablation). 
        if self._use_symbolic_reward_loss and self.taskrew_training_active():
            losses["rew"] = torch.mean(-reward_dist.log_prob(reward_target))
        supervision_weight = self.symbolic_model.supervision_scale(self._num_updates)

        # Compute a symbolic supervision loss if enabled.
        if self.symbolic_supervision_training_active() and self.symbolic_model.should_use_supervision():
            supervision_loss, supervision_metrics = self.symbolic_model.supervision_loss(symbolic_predictions, data)
            losses["sym"] = supervision_loss
            metrics["sym_supervision_scale"] = torch.tensor(supervision_weight, device=self.device)
            metrics.update(supervision_metrics)
        else:
            metrics["sym_supervision_scale"] = torch.tensor(0.0, device=self.device)
        if self.taskrew_training_active():
            entropy_loss, entropy_metrics = self.symbolic_model.entropy_loss(symbolic_predictions)
            metrics.update(entropy_metrics)
            if self.symbolic_model.symbolic_entropy_enabled():
                losses["sym_entropy"] = entropy_loss

        # Compute task continuation loss.
        cont_target = 1.0 - to_f32(data["is_terminal"])
        cont_dist = self._continue_dist(feat=feat, predictions=symbolic_predictions, use_frozen=False)
        if self._use_continue_loss and self.continue_training_active():
            losses["con"] = torch.mean(-cont_dist.log_prob(cont_target))

        # log metrics
        metrics["dyn_entropy_free"] = self._mean_entropy(prior_logits)
        metrics["dyn_entropy_sym"] = torch.tensor(0.0, device=self.device)
        metrics["rep_entropy_free"] = self._mean_entropy(post_logits)
        metrics["rep_entropy_sym"] = torch.tensor(0.0, device=self.device)
        metrics["decoder/enabled"] = torch.tensor(float(self._decode_observations), device=self.device)
        if expl_loss is not None:
            losses["expl"] = expl_loss
            metrics.update(expl_metrics)
            metrics["expl/enabled"] = torch.tensor(1.0, device=self.device)
        else:
            metrics["expl/enabled"] = torch.tensor(0.0, device=self.device)
        self._log_behavior_metrics(metrics)
        sym_reward_prob = self.symbolic_model.reward_prob(symbolic_predictions)
        metrics["sym_reward_prob"] = torch.mean(sym_reward_prob)
        metrics["sym_reward_prob_std"] = torch.std(sym_reward_prob)
        metrics["sym_reward_loss_enabled"] = torch.tensor(
            1.0 if self._use_symbolic_reward_loss else 0.0, device=self.device
        )
        metrics["continue_loss_enabled"] = torch.tensor(
            1.0 if self._use_continue_loss else 0.0, device=self.device
        )
        term_mask = to_f32(data["is_terminal"])
        nonterm_mask = 1.0 - term_mask
        sym_reward_prob_masked = sym_reward_prob
        while sym_reward_prob_masked.ndim < term_mask.ndim:
            sym_reward_prob_masked = sym_reward_prob_masked.unsqueeze(-1)
        terminal_count = torch.sum(term_mask)
        nonterminal_count = torch.sum(nonterm_mask)
        metrics["replay_terminal_rate"] = torch.mean(term_mask)
        metrics["replay_reward_target_mean"] = torch.mean(reward_target)
        metrics["replay_cont_target_mean"] = torch.mean(cont_target)
        if terminal_count > 0:
            metrics["replay_reward_target_terminal_mean"] = torch.sum(reward_target * term_mask) / terminal_count
            metrics["replay_cont_target_terminal_mean"] = torch.sum(cont_target * term_mask) / terminal_count
            metrics["replay_sym_reward_prob_terminal_mean"] = (
                torch.sum(sym_reward_prob_masked * term_mask) / terminal_count
            )
        else:
            metrics["replay_reward_target_terminal_mean"] = torch.tensor(0.0, device=self.device)
            metrics["replay_cont_target_terminal_mean"] = torch.tensor(0.0, device=self.device)
            metrics["replay_sym_reward_prob_terminal_mean"] = torch.tensor(0.0, device=self.device)
        if nonterminal_count > 0:
            metrics["replay_reward_target_nonterminal_mean"] = (
                torch.sum(reward_target * nonterm_mask) / nonterminal_count
            )
            metrics["replay_cont_target_nonterminal_mean"] = (
                torch.sum(cont_target * nonterm_mask) / nonterminal_count
            )
            metrics["replay_sym_reward_prob_nonterminal_mean"] = (
                torch.sum(sym_reward_prob_masked * nonterm_mask) / nonterminal_count
            )
        else:
            metrics["replay_reward_target_nonterminal_mean"] = torch.tensor(0.0, device=self.device)
            metrics["replay_cont_target_nonterminal_mean"] = torch.tensor(0.0, device=self.device)
            metrics["replay_sym_reward_prob_nonterminal_mean"] = torch.tensor(0.0, device=self.device)

        # === Imagination rollout for actor-critic loss ===
        metrics["actor_critic_active"] = torch.tensor(float(self._actor_critic_active()), device=self.device)
        if self.taskAC_training_active():
            flat_batch = post_stoch.shape[0] * post_stoch.shape[1]
            start = (
                post_stoch.reshape(flat_batch, *post_stoch.shape[2:]).detach(),
                post_deter.reshape(flat_batch, *post_deter.shape[2:]).detach(),
            )
            imag_feat, imag_action = self._imagine(start, self.imag_horizon + 1, actor_module=self._frozen_task_actor)
            imag_feat = imag_feat.detach()
            imag_action = imag_action.detach()

            # === Compute imagined reward and continue using NeSy predictors ===
            imag_symbolic_predictions = self._symbolic_predictions_from_feat(imag_feat, use_frozen=True)
            imag_reward_prob = self._frozen_symbolic_model.reward_prob(imag_symbolic_predictions).unsqueeze(-1)
            imag_reward = self._dist_mean(self._frozen_symbolic_model.reward_dist(imag_symbolic_predictions))
            imag_cont = self._dist_mean(
                self._continue_dist(
                    feat=imag_feat,
                    predictions=imag_symbolic_predictions,
                    reward_spec=self._frozen_symbolic_model.active_reward_spec(),
                    use_frozen=True,
                )
            )
            # === end NeSy reward and continue predictions ===
            
            imag_value = self._frozen_task_value(imag_feat).mode()
            imag_slow_value = self._frozen_slow_task_value(imag_feat).mode()
            disc = 1 - 1 / self.horizon # gamma discount factor
            weight = torch.cumprod(imag_cont * disc, dim=1)
            last = torch.zeros_like(imag_cont)
            term = 1 - imag_cont
            ret = self._lambda_return(last, term, imag_reward, imag_value, imag_value, disc, self.lamb)
            ret_offset, ret_scale = self.return_ema(ret)
            adv = (ret - imag_value[:, :-1]) / ret_scale

            policy = self.task_actor(imag_feat)
            logpi = policy.log_prob(imag_action)[:, :-1].unsqueeze(-1)
            entropy = policy.entropy()[:, :-1].unsqueeze(-1)

            losses["policy"] = torch.mean(weight[:, :-1].detach() * -(logpi * adv.detach() + self.act_entropy * entropy))

            imag_value_dist = self.task_value(imag_feat)
            tar_padded = torch.cat([ret, 0 * ret[:, -1:]], dim=1)

            losses["value"] = torch.mean(
                weight[:, :-1].detach()
                * (-imag_value_dist.log_prob(tar_padded.detach()) - imag_value_dist.log_prob(imag_slow_value.detach()))[
                    :, :-1
                ].unsqueeze(-1)
            )

            metrics["ret"] = torch.mean((ret - ret_offset) / ret_scale)
            metrics["ret_005"] = self.return_ema.ema_vals[0]
            metrics["ret_095"] = self.return_ema.ema_vals[1]
            metrics["adv"] = torch.mean(adv)
            metrics["adv_std"] = torch.std(adv)
            metrics["con"] = torch.mean(imag_cont)
            metrics["rew"] = torch.mean(imag_reward)
            metrics["imag_reward_prob_mean"] = torch.mean(imag_reward_prob)
            metrics["imag_reward_prob_std"] = torch.std(imag_reward_prob)
            metrics["imag_goal_hit_rate"] = torch.mean((imag_reward_prob > 0.5).to(dtype=torch.float32))
            if "std" in imag_symbolic_predictions:
                metrics["imag_sym_std_x"] = torch.mean(imag_symbolic_predictions["std"][..., 0])
                metrics["imag_sym_std_y"] = torch.mean(imag_symbolic_predictions["std"][..., 1])
                metrics["imag_sym_std_mean"] = torch.mean(imag_symbolic_predictions["std"])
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
            last = to_f32(data["is_last"])
            term = to_f32(data["is_terminal"])
            reward = reward_target
            boot = ret[:, 0].reshape(batch_size, horizon, 1)
            value = self._frozen_task_value(feat).mode()
            slow_value = self._frozen_slow_task_value(feat).mode()
            weight = 1.0 - last
            ret = self._lambda_return(last, term, reward, value, boot, disc, self.lamb)
            ret_padded = torch.cat([ret, 0 * ret[:, -1:]], dim=1)
            if self.repval_training_active():
                value_dist = self.task_value(feat)
                losses["repval"] = torch.mean(
                    weight[:, :-1]
                    * (-value_dist.log_prob(ret_padded.detach()) - value_dist.log_prob(slow_value.detach()))[:, :-1].unsqueeze(
                        -1
                    )
                )
                metrics.update(tools.tensorstats(ret, "ret_replay"))
                metrics.update(tools.tensorstats(value, "value_replay"))
                metrics.update(tools.tensorstats(slow_value, "slow_value_replay"))

        if self._exploration_training_active():
            flat_batch = post_stoch.shape[0] * post_stoch.shape[1]
            start = (
                post_stoch.reshape(flat_batch, *post_stoch.shape[2:]).detach(),
                post_deter.reshape(flat_batch, *post_deter.shape[2:]).detach(),
            )
            imag_feat, imag_action = self._imagine(start, self.imag_horizon + 1, actor_module=self._frozen_expl_actor)
            imag_feat = imag_feat.detach()
            imag_action = imag_action.detach()
            imag_cont = self._frozen_cont(imag_feat).mean
            imag_reward = self._intrinsic_reward(imag_feat, imag_action, use_frozen=True)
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
            tar_padded = torch.cat([ret, 0 * ret[:, -1:]], dim=1)
            losses["expl_value"] = torch.mean(
                weight[:, :-1].detach()
                * (-imag_value_dist.log_prob(tar_padded.detach()) - imag_value_dist.log_prob(imag_slow_value.detach()))[
                    :, :-1
                ].unsqueeze(-1)
            )

            last = to_f32(data["is_last"])
            term = to_f32(data["is_terminal"])
            reward = self._intrinsic_reward(exploration_input, data["action"], use_frozen=True)
            boot = ret[:, 0].reshape(batch_size, horizon, 1)
            value = self._frozen_expl_value(feat).mode()
            slow_value = self._frozen_slow_expl_value(feat).mode()
            weight = 1.0 - last
            ret = self._lambda_return(last, term, reward, value, boot, disc, self.lamb)
            ret_padded = torch.cat([ret, 0 * ret[:, -1:]], dim=1)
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

        def _loss_scale(name):
            if name == "sym":
                return supervision_weight
            if name == "sym_entropy":
                return self._loss_scales.get(name, 1.0)
            if name == "expl":
                return 1.0
            if name.startswith("expl_"):
                return self._loss_scales[name.removeprefix("expl_")]
            return self._loss_scales[name]

        if not losses:
            raise ValueError("No active training losses for the current phase and exploration config.")
        total_loss = sum(
            # Only the symbolic supervision loss uses a dynamic scale; all other
            # losses use the standard static loss scales from config.
            value * _loss_scale(name) for name, value in losses.items()
        )
        self._scaler.scale(total_loss).backward()
        metrics.update({f"loss/{name}": loss for name, loss in losses.items()})
        metrics["opt/loss"] = total_loss
        return replay_latents, metrics

    def _dist_mean(self, dist):
        mean = dist.mean
        return mean() if callable(mean) else mean

    def _continue_dist(self, feat, predictions, reward_spec=None, use_frozen=False):

        """
        Compute the continuation probability distribution either:
            - From learned continuation head like Dreamer (if symbolic_continue is False)
            - From the symbolic model's inferred terminal probability (if symbolic_continue is True)
        """

        if not self._symbolic_continue:
            cont = self._frozen_cont if use_frozen else self.cont
            return cont(feat)
        
        terminal_prob = self._symbolic_terminal_prob(
            predictions,
            reward_spec=reward_spec,
            use_frozen=use_frozen,
        )

        # Compute continuation probability as 1 - terminal probability.
        cont_prob = torch.clamp(1.0 - terminal_prob, min=1e-6, max=1.0 - 1e-6).unsqueeze(-1)
        
        return dists.binary(torch.logit(cont_prob))

    def _symbolic_terminal_prob(self, predictions, reward_spec=None, use_frozen=False):

        """
        Compute the symbolic terminal probability based on the symbolic model's reward inference.
        In current goal-based tasks, this is just the probability that a goal state is achieved.
        """

        symbolic_model = self._frozen_symbolic_model if use_frozen else self.symbolic_model
        if reward_spec is None and hasattr(symbolic_model, "active_reward_spec"):
            reward_spec = symbolic_model.active_reward_spec()
        reward_spec = {} if reward_spec is None else dict(reward_spec)

        if (
            "goal_symbolic_pos" in reward_spec
            or "goal_positions" in reward_spec
            or "goal_pos" in reward_spec
        ):  
            # env-specific task completion probability
            terminal_prob = symbolic_model.reward_prob(predictions, reward_spec=reward_spec)
        else:
            raise ValueError(
                "Symbolic terminal prediction requires a known reward-spec. "
            )
        
        return torch.clamp(terminal_prob.to(dtype=torch.float32), min=0.0, max=1.0)

    def _mean_entropy(self, logits):
        return torch.mean(self.rssm.get_dist(logits).entropy())

    @torch.no_grad()
    def preprocess(self, data):
        data = super().preprocess(data)
        if "agent_pos" in data:
            data["agent_pos"] = to_f32(data["agent_pos"])
        return data
    
    ################
    # VIDEO UTILS  #
    ################

    def _symbolic_video_from_states(self, stoch, deter, data, use_frozen=False):
        # Render symbolic-state beliefs from a sequence of latent states.
        symbolic_model = self._frozen_symbolic_model if use_frozen else self.symbolic_model
        predictions = self._symbolic_predictions_from_latent(stoch, deter, use_frozen=use_frozen)
        return symbolic_model.render_predictions(predictions, data)

    @torch.no_grad()
    def symbolic_video(self, data, initial, use_frozen=False):
        # Posterior symbolic video: each timestep is inferred from the actual observation.
        torch.compiler.cudagraph_mark_step_begin()
        data = self.preprocess(data)
        encoder = self._frozen_encoder if use_frozen else self.encoder
        rssm = self._frozen_rssm if use_frozen else self.rssm
        embed = encoder(data)
        post_stoch, post_deter, _ = rssm.observe(embed, data["action"], initial, data["is_first"])
        return self._symbolic_video_from_states(post_stoch, post_deter, data, use_frozen=use_frozen)

    @torch.no_grad()
    def symbolic_video_pred(self, data, initial, use_frozen=False):

        """
        Open-loop symbolic video.
        """

        torch.compiler.cudagraph_mark_step_begin()
        data = self.preprocess(data)
        encoder = self._frozen_encoder if use_frozen else self.encoder
        rssm = self._frozen_rssm if use_frozen else self.rssm
        batch = min(data["action"].shape[0], 6)
        total_steps = data["action"].shape[1]
        context_steps = min(1, total_steps)
        embed = encoder(data)
        initial = tuple(val[:batch] for val in initial)
        post_stoch, post_deter, _ = rssm.observe(
            embed[:batch, :context_steps],
            data["action"][:batch, :context_steps],
            initial,
            data["is_first"][:batch, :context_steps],
        )
        if total_steps > context_steps:
            prior_stoch, prior_deter = rssm.imagine_with_action(
                post_stoch[:, -1],
                post_deter[:, -1],
                data["action"][:batch, context_steps:],
            )
            stoch = torch.cat([post_stoch[:, :context_steps], prior_stoch], dim=1)
        else:
            stoch = post_stoch[:, :context_steps]
        if total_steps > context_steps:
            deter = torch.cat([post_deter[:, :context_steps], prior_deter], dim=1)
        else:
            deter = post_deter[:, :context_steps]
        seq_steps = stoch.shape[1]
        return self._symbolic_video_from_states(
            stoch,
            deter,
            data[:batch, :seq_steps],
            use_frozen=use_frozen,
        )
    
    ####################
    # END VIDEO UTILS  #
    ####################
    
    ############################
    # TEST-TIME PLANNING ONLY  #
    ############################

    @torch.no_grad()
    def predict_symbolic_planning_reward_and_terminal_from_state(
        self,
        state,
        reward_spec=None,
        use_frozen=True,
    ):
        """Evaluate planning reward and terminal status from one symbolic prediction."""
        symbolic_model = self._frozen_symbolic_model if use_frozen else self.symbolic_model
        predictions = self.symbolic_predictions_from_state(state, use_frozen=use_frozen)
        reward_spec = resolve_reward_spec(symbolic_model, reward_spec)
        reward = planning_reward_from_predictions(
            symbolic_model,
            predictions,
            reward_spec,
            self._dist_mean,
        )
        terminal = planning_terminal_from_predictions(
            symbolic_model,
            predictions,
            reward_spec,
            state,
        )
        return reward, terminal

    @torch.no_grad()
    def predict_symbolic_terminal_from_state(self, state, reward_spec=None, use_frozen=True):

        """
        Predict symbolic terminal/goal achievement from a SINGLE symbolic state argmax sample, using the symbolic model's internal logic.
        NOTE: only used in test-time planning.
        """

        symbolic_model = self._frozen_symbolic_model if use_frozen else self.symbolic_model
        predictions = self.symbolic_predictions_from_state(state, use_frozen=use_frozen)
        reward_spec = resolve_reward_spec(symbolic_model, reward_spec)
        return planning_terminal_from_predictions(
            symbolic_model,
            predictions,
            reward_spec,
            state,
        )

    @torch.no_grad()
    def reward_from_observation(self, obs, reward_spec=None):

        """
        Predict reward using NeSy predictor starting from an observation.
        NOTE: only used for computing true env reward at evaluation in planning. 
        """

        p_obs = self.preprocess(obs)

        # uses env-specific symbolic reward logic
        return self.symbolic_model.reward_from_observation(p_obs, reward_spec=reward_spec)
    
    ################################
    # END TEST-TIME PLANNING ONLY  #
    ################################


def build_nesy_dreamer(config, env_config, obs_space, act_space):
    return NeSyDreamer(config, env_config, obs_space, act_space)

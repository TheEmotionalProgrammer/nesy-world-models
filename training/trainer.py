"""The training loop, shared by NeSy-WMs and Dreamer.

A run has up to three phases: exploration (optional), task 1, and task 2 (optional).
The agent decides what is trained in each phase. The trainer decides where the data come from:

- online: the agent acts in the environments and trains on the replay buffer;
- offline: the agent only trains on the replay buffer, with as many updates as it would do online;
- pure planning (NeSy-WMs only): the agent is not trained, only evaluated.
"""

import pathlib
import time

import numpy as np
import torch

import utils.tools as tools
from envs import make_envs
from training.phase_config import is_symbolic_model, predicts_auxiliary_symbols


def close_envs(*env_groups):
    for envs in env_groups:
        for env in envs.envs:
            env.close()


def next_trigger(every, step):
    """The first step, from `step` on, at which a `tools.Every` triggers (None if it never does)."""
    if not every._every:
        return None
    if every._last is None:
        return step
    trigger = every._last + every._every
    while trigger < step:
        trigger += every._every
    return int(trigger)


def next_stop(step, phase_end, everys):
    """The first step, from `step` on, at which one of `everys` triggers, or the end of the phase."""
    triggers = [next_trigger(every, step) for every in everys]
    return min([phase_end] + [trigger for trigger in triggers if trigger is not None and trigger >= step])


def agent_latents(state):
    return state["stoch"], state["deter"]


class Rollout:
    """The training environments' current episodes. A new one starts at every change of task."""

    def __init__(self, agent, env_num, task_phase):
        device = agent.device
        self.state = agent.get_initial_state(env_num)
        self.action = self.state["prev_action"].clone()
        self.done = torch.ones(env_num, dtype=torch.bool, device=device)
        self.returns = torch.zeros(env_num, device=device)
        self.discounted_returns = torch.zeros(env_num, device=device)
        self.discounts = torch.ones(env_num, device=device)
        self.lengths = torch.zeros(env_num, dtype=torch.int32, device=device)
        # Keeps the episodes of the two tasks apart in the replay buffer.
        self.episode_ids = torch.arange(env_num, dtype=torch.int32, device=device) + task_phase * env_num
        self.log_sums = {}
        # Observations (and, for NeSy-WMs, full transitions) of the first environment's episode.
        self.video_frames = []
        self.video_transitions = []

    def add_reward(self, reward, discount):
        self.returns += reward
        self.discounted_returns += reward * self.discounts
        self.discounts *= discount

    def clear_episode(self, i):
        self.returns[i] = self.discounted_returns[i] = self.lengths[i] = 0
        self.discounts[i] = 1.0


class OnlineTrainer:
    def __init__(self, config, task2_env_config, replay_buffer, logger, train_envs, eval_envs):
        self.config = config
        self.replay_buffer = replay_buffer
        self.logger = logger
        self.train_envs = train_envs
        self.eval_envs = eval_envs
        self._symbolic = is_symbolic_model(config.model)
        self._suite = config.env.task.split("_", 1)[0]
        self._checkpoint_path = pathlib.Path(config.weights_path)

        trainer = config.trainer
        self.steps = int(trainer.steps)
        self.pretrain = int(trainer.pretrain)
        self.batch_length = int(trainer.batch_length)
        self.eval_every = int(trainer.eval_every)
        self.eval_episode_num = int(trainer.eval_episode_num)
        self.action_repeat = trainer.action_repeat
        batch_steps = int(trainer.batch_size * trainer.batch_length)
        self._updates_needed = tools.Every(batch_steps / trainer.train_ratio * trainer.action_repeat)
        self._should_pretrain = tools.Once()
        self._should_log = tools.Every(trainer.update_log_every)
        self._should_eval = tools.Every(self.eval_every)
        self._should_checkpoint = tools.Every(int(trainer.checkpoint_every or 0))

        # Phases
        phases = config.phases
        self._task1, self._task2 = phases.task1, phases.task2
        self._explore_until = int(phases.exploration.until) if phases.exploration.enabled else 0
        self._task_phase = 1
        self._task2_env = task2_env_config
        self._switch_step = int(phases.task2.at_step)
        self._relabel_for_task2 = phases.task2.enabled and phases.task2.replay == "keep_relabelled"

        # Progress
        self._start_time = time.time()
        self._discount = 1.0 - 1.0 / config.env.time_limit
        self._has_ready_trajectory = False
        self._update_count = 0
        self._train_episode_count = 0
        self._eval_round_count = 0
        self._last_train_video_step = 0
        self._saved_phases = set()
        self._latest_losses = {"loss_rew": None, "loss_sym": None}
        self._train_csv = self._eval_csv = self._exploration_csv = None
        if config.csv.enabled:
            self._open_csv_files()

    # ----------------------------------------------------------------- phases

    def _phase_name(self, step):
        if self._task_phase == 2:
            return "task2"
        return "exploration" if step < self._explore_until else "task1"

    def _metrics_phase_name(self, step):
        # Metrics at the step where exploration ends still describe exploration.
        if self._task_phase == 1 and 0 < step == self._explore_until:
            return "exploration"
        return self._phase_name(step)

    def _should_switch_task(self, step):
        return self._task2.enabled and self._task_phase == 1 and step >= self._switch_step

    def _phase_end(self):
        if self._task2.enabled and self._task_phase == 1:
            return min(self.steps, self._switch_step)
        return self.steps

    def _switch_task(self, agent, step):
        print(f"Switching to task phase 2 at step {step}.")
        if "task1" not in self._saved_phases:
            self._save_phase_checkpoint(agent, step, "task1")
        self._enter_task2(agent)
        self.save_rolling_checkpoint(agent, step)

    def _enter_task2(self, agent):
        close_envs(self.train_envs, self.eval_envs)
        self.train_envs, self.eval_envs, _, _ = make_envs(self._task2_env)
        self._discount = 1.0 - 1.0 / self._task2_env.time_limit
        if self._symbolic:
            agent.symbolic_model.set_reward_spec(self._task2_reward_spec(agent))
        agent.reset_task_switch_modules(self._task2.reset)
        if self._relabel_for_task2:
            self.replay_buffer.set_task_switch_replay_active(True)
        else:
            self.replay_buffer.reset()
            self._has_ready_trajectory = False
        self._task_phase = 2
        agent.set_task_phase(2)
        self.logger.scalar("behavior/task_phase", 2)

    def start_from_pretrained(self, agent, phase):
        if phase == "task2":
            self._saved_phases.update(("exploration", "task1"))
            self._enter_task2(agent)
        else:
            self.logger.scalar("behavior/task_phase", 1)

    def _task2_reward_spec(self, agent):
        """The task-2 goal, in the form expected by the symbolic reward function."""
        env = self._task2_env
        spec = {"reward_outside_penalty": float(env.reward_outside_penalty), "goal_reward": float(env.goal_reward)}
        if self._suite == "sokoban":
            spec["goal_positions"] = env.goal_positions
            spec["place_bonus"] = float(getattr(env, "place_bonus", 0.0))
            spec["remove_penalty"] = float(getattr(env, "remove_penalty", 0.0))
        elif self._suite == "miniworld" and env.continuous_agent_pos:
            spec["goal_pos"] = tuple(float(v) for v in env.goal_pos)
        else:
            goal = torch.as_tensor(env.goal_pos, device=agent.device).unsqueeze(0)
            goal = agent.symbolic_model._to_symbolic_pos(goal)[0]
            spec["goal_symbolic_pos"] = tuple(int(v) for v in goal.tolist())
        return spec

    def _add_task2_targets(self, trans):
        """Store the reward and termination that each transition would have in task 2."""
        env = self._task2_env
        if self._suite == "sokoban":
            if getattr(env, "place_bonus", 0.0) > 0.0 or getattr(env, "remove_penalty", 0.0) > 0.0:
                raise ValueError("Sokoban relabeling does not support place_bonus/remove_penalty shaping.")
            box_pos = trans["box_pos"].long()
            goal = torch.as_tensor(env.goal_positions, dtype=torch.long, device=box_pos.device)
            goal = goal[torch.argsort(goal[:, 0] * 10000 + goal[:, 1])]  # same order as box_pos
            reached = torch.all(box_pos == goal, dim=(-2, -1)).unsqueeze(-1)
        else:
            agent_pos = trans["agent_pos"]
            goal = torch.as_tensor(env.goal_pos, dtype=torch.float32, device=agent_pos.device)
            if self._suite == "miniworld" and env.continuous_agent_pos:
                threshold = 0.5 * env.goal_box_size + env.agent_radius + 1.1 * env.forward_step
                near_goal = torch.abs(agent_pos.float() - goal) < threshold
            else:
                near_goal = agent_pos.long() == goal.long()
            reached = torch.all(near_goal, dim=-1, keepdim=True)
        goal_reward = torch.full_like(trans["reward"], env.goal_reward)
        other_reward = torch.full_like(trans["reward"], -env.reward_outside_penalty)
        trans["task_switch_reward"] = torch.where(reached, goal_reward, other_reward)
        trans["task_switch_is_terminal"] = reached.to(trans["is_terminal"].dtype)

    # ------------------------------------------------------------ checkpoints

    def _save_checkpoint(self, agent, step, path, phase_name, phase_final):
        metadata = {
            "phase_name": phase_name,
            "task_phase": 2 if phase_name == "task2" else 1,
            "phase_final": phase_final,
        }
        tools.save_checkpoint(path, agent, step, config=self.config, extra_items=metadata)

    def save_rolling_checkpoint(self, agent, step):
        """Overwrite the checkpoint of the run in progress (off by default)."""
        if self.config.trainer.checkpoint_every is None:
            return
        self._save_checkpoint(agent, step, self._checkpoint_path, self._phase_name(step), phase_final=False)
        print(f"Saved checkpoint to {self._checkpoint_path} at step {step}")

    def _save_phase_checkpoint(self, agent, step, phase_name):
        """Save the result of a phase in `*_<phase_name>.pt`."""
        path = tools.phase_checkpoint_path(self._checkpoint_path, phase_name)
        self._save_checkpoint(agent, step, path, phase_name, phase_final=True)
        self._saved_phases.add(phase_name)
        print(f"Saved {phase_name} checkpoint to {path} at step {step}")

    def _maybe_save_exploration_checkpoint(self, agent, step):
        if 0 < self._explore_until <= step and "exploration" not in self._saved_phases:
            self._save_phase_checkpoint(agent, step, "exploration")

    # ---------------------------------------------------------------- logging

    def _open_csv_files(self):
        def open_csv(name, fields):
            return tools.CSVWriter(self._checkpoint_path.with_name(f"{self._checkpoint_path.stem}_{name}.csv"), fields)

        train_fields = [
            "step",
            "phase",
            "training_episode",
            "training_return",
            "training_discounted_return",
            "training_length",
            "wall_clock_seconds",
            "loss_rew",
        ]
        model = self.config.model
        supervision = model.symbolic.supervision if self._symbolic else None
        directly_supervised = supervision is not None and supervision.enabled and supervision.kind == "direct"
        if directly_supervised or predicts_auxiliary_symbols(model):
            train_fields.append("loss_sym")
        eval_fields = [
            "step",
            "phase",
            "eval_episode",
            "eval_mean_return",
            "eval_discounted_mean_return",
            "eval_mean_length",
            "wall_clock_seconds",
        ]
        self._train_csv = open_csv("train_metrics", train_fields)
        self._eval_csv = open_csv("eval_metrics", eval_fields)
        if self._explore_until > 0:
            self._exploration_csv = open_csv("exploration_metrics", train_fields)

    def _seconds(self):
        return time.time() - self._start_time

    def _write_log(self, step, fps=False):
        self.logger.scalar("time/wall_clock_seconds", self._seconds())
        self.logger.write(step, fps=fps)

    def _log_train_episode(self, step, rollout, i):
        row = {
            "episode": self._train_episode_count,
            "return": float(rollout.returns[i]),
            "discounted_return": float(rollout.discounted_returns[i]),
            "length": int(rollout.lengths[i]),
        }
        for name, value in row.items():
            self.logger.scalar(f"training/{name}", value)
        if self._train_csv is not None:
            phase = self._metrics_phase_name(step)
            row = {f"training_{name}": value for name, value in row.items()}
            row.update(step=step, phase=phase, wall_clock_seconds=self._seconds(), **self._latest_losses)
            self._train_csv.write_row(row)
            if self._exploration_csv is not None and phase == "exploration":
                self._exploration_csv.write_row(row)
        self._write_log(step)

    def _should_log_train_video(self, step):
        config = self.config.trainer
        if not config.train_video_log:
            return False
        if config.train_video_every_steps > 0:
            if step - self._last_train_video_step < config.train_video_every_steps:
                return False
            self._last_train_video_step = step
            return True
        return config.train_video_every > 0 and self._train_episode_count % config.train_video_every == 0

    def _log_train_video(self, agent, rollout):
        self.logger.video("train_video", tools.to_np(torch.stack(rollout.video_frames)[None]))
        if self._symbolic:
            transitions = torch.stack(rollout.video_transitions, dim=1)
            self._log_model_video("train_symbolic_video", agent.symbolic_video, agent, transitions)

    def _log_model_video(self, name, render, agent, transitions):
        initial = agent_latents(agent.get_initial_state(1))
        # Pass a new slice, because `render` normalises the images in place.
        self.logger.video(name, tools.to_np(render(transitions[:1], initial)))

    def _log_eval_videos(self, agent, transitions, top_view_frames):
        if agent.video_key is not None:
            self.logger.video("eval_video", tools.to_np(transitions[agent.video_key]))
        if top_view_frames:
            self.logger.video("eval_top_view", np.stack(top_view_frames)[None])
        if self._symbolic:
            self._log_model_video("eval_symbolic_video", agent.symbolic_video, agent, transitions)
        if self.config.trainer.video_pred_log:
            if agent._decode_observations:
                self._log_model_video("eval_open_loop", agent.video_pred, agent, transitions)
            if self._symbolic:
                self._log_model_video("eval_symbolic_open_loop", agent.symbolic_video_pred, agent, transitions)

    def _log_dreamer_diagnostics(self, agent):
        config = self.config.trainer
        if config.train_video_log and config.video_pred_log and agent._decode_observations:
            data, _, initial = self.replay_buffer.sample()
            self.logger.video("open_loop", tools.to_np(agent.video_pred(data, initial)))
        if config.params_hist_log:
            for name, param in agent._named_params.items():
                self.logger.histogram(name, tools.to_np(param))

    # ------------------------------------------------------------- evaluation

    @staticmethod
    def _top_view_frame(envs):
        try:
            return np.asarray(envs.envs[0].debug_top_view(show_goal=True)(), dtype=np.uint8)
        except Exception:  # a missing debug view should not stop the training
            return None

    def eval(self, agent, train_step):
        """Run one episode in each evaluation environment and log the average results."""
        print("Evaluating the policy...")
        self._eval_round_count += 1
        agent.eval()
        envs, device = self.eval_envs, agent.device
        log_videos = self.config.trainer.eval_video_log
        done = torch.ones(envs.env_num, dtype=torch.bool, device=device)
        finished = torch.zeros(envs.env_num, dtype=torch.bool, device=device)
        lengths = torch.zeros(envs.env_num, dtype=torch.int32, device=device)
        returns = torch.zeros(envs.env_num, device=device)
        discounted_returns = torch.zeros(envs.env_num, device=device)
        discounts = torch.ones(envs.env_num, device=device)
        log_sums = {}
        transitions, top_view_frames = [], []
        state = agent.get_initial_state(envs.env_num)
        action = state["prev_action"].clone()
        while not finished.all():
            active = ~finished
            lengths += ~done & active
            trans, done = envs.step(action.detach().cpu(), done.cpu())
            trans, done = trans.to(device, non_blocking=True), done.to(device)
            trans["action"] = action
            reward = trans["reward"][:, 0] * active
            returns += reward
            discounted_returns += reward * discounts
            discounts *= self._discount ** active.float()
            if self._symbolic:
                trans = agent.transform_env_reward(trans)
            if log_videos:
                if len(transitions) < self.batch_length:
                    transitions.append(trans[:1].clone())
                if self._symbolic and self._suite == "miniworld" and active[0]:
                    frame = self._top_view_frame(envs)
                    if frame is not None:
                        top_view_frames.append(frame)
            action, state = agent.act(trans, state, eval=True)
            for name, value in trans.items():
                if name.startswith("log_"):
                    log_sums[name] = log_sums.get(name, 0.0) + value[:, 0] * active
            finished |= done

        row = {
            "mean_return": float(returns.mean()),
            "discounted_mean_return": float(discounted_returns.mean()),
            "mean_length": float(lengths.float().mean()),
        }
        self.logger.scalar("eval/episode", self._eval_round_count)
        self.logger.scalar("eval/mean_return", row["mean_return"])
        self.logger.scalar("eval/discounted_mean_return", row["discounted_mean_return"])
        self.logger.scalar("eval/length", row["mean_length"])
        if self._eval_csv is not None:
            self._eval_csv.write_row(
                {
                    "step": train_step,
                    "phase": self._metrics_phase_name(train_step),
                    "eval_episode": self._eval_round_count,
                    "wall_clock_seconds": self._seconds(),
                    **{f"eval_{name}": value for name, value in row.items()},
                }
            )
        for name, value in log_sums.items():
            if name != "log_success" and not (self._symbolic and name == "log_env_reward"):
                self.logger.scalar(f"eval/{name[4:]}", value.mean())
        if log_videos:
            self._log_eval_videos(agent, torch.stack(transitions, dim=1), top_view_frames)
        self._write_log(train_step)
        agent.train()

    # --------------------------------------------------------------- training

    def _updates_due(self, step):
        """Number of updates to do now, given `train_ratio`."""
        if not self._symbolic and self._should_pretrain():
            return self.pretrain
        return self._updates_needed(step)

    def _update(self, agent, count):
        for _ in range(count):
            metrics = agent.update(self.replay_buffer)
        self._update_count += count
        for name in ("rew", "sym"):
            loss = metrics.get(f"loss/{name}")
            self._latest_losses[f"loss_{name}"] = None if loss is None else float(loss)
        return metrics

    def _log_update(self, step, metrics):
        for name, value in metrics.items():
            self.logger.scalar(name, value)
        if not self._symbolic:
            self.logger.scalar("train/opt/updates", self._update_count)
        self._write_log(step, fps=not self._symbolic)

    def _run_phase_without_env(self, agent, step):
        """Run a pure-planning or offline phase to its end, if one is active.

        Returns the new step, or None if the agent should act in the training environments."""
        if self._symbolic and agent.pure_planning_active():
            return self._run_pure_planning_phase(agent, step, self._phase_end())
        if self._task_phase == 2:
            offline = self._task2.offline
        else:
            offline = self._task1.offline and step >= self._explore_until
        if offline:
            return self._run_offline_phase(agent, step, self._phase_end())
        return None

    def _run_pure_planning_phase(self, agent, step, phase_end):
        print(f"Pure-planning evaluation-only phase {self._task_phase}: steps {step} -> {phase_end}.")
        if self.eval_episode_num <= 0 or self.eval_every <= 0:
            return phase_end
        while step < phase_end:
            step = next_stop(step, phase_end, [self._should_eval, self._should_checkpoint])
            agent.set_train_env_step(step)
            if self._should_eval(step):
                self.eval(agent, step)
            if self._should_checkpoint(step):
                self.save_rolling_checkpoint(agent, step)
        return phase_end

    def _run_offline_phase(self, agent, step, phase_end):
        print(f"Offline replay-training phase {self._task_phase}: virtual steps {step} -> {phase_end}.")
        available, required = self.replay_buffer.count(), self.batch_length + 1
        if available < required:
            raise RuntimeError(
                f"Offline task phase {self._task_phase} requires at least {required} replay steps, "
                f"but replay contains {available}."
            )
        self._has_ready_trajectory = True
        everys = [self._updates_needed, self._should_eval, self._should_log, self._should_checkpoint]
        while step < phase_end:
            agent.set_train_env_step(step)
            if self.eval_episode_num > 0 and self._should_eval(step):
                self.eval(agent, step)
            if self._should_checkpoint(step):
                self.save_rolling_checkpoint(agent, step)
            updates = self._updates_due(step)
            if updates > 0:
                metrics = self._update(agent, updates)
                if self._should_log(step):
                    self._log_update(step, metrics)
            step = next_stop(step + 1, phase_end, everys)
        return step

    def begin(self, agent, start_step=None):
        """Train until `trainer.steps` and return the final step."""

        def start_rollout():
            return (
                Rollout(agent, self.train_envs.env_num, self._task_phase),
                self.replay_buffer.count() * self.action_repeat,
            )

        # `buffer_step` counts the steps in the replay buffer, `step` those of the whole run.
        rollout, buffer_step = start_rollout()
        step = buffer_step if start_step is None else start_step
        if self._should_checkpoint(step):
            self.save_rolling_checkpoint(agent, step)
        agent.set_task_phase(self._task_phase)
        if self._task1.reset != "none":
            agent.reset_task_switch_modules(self._task1.reset)
            agent.set_task_phase(self._task_phase)

        while step < self.steps:
            if self._should_switch_task(step):
                self._switch_task(agent, step)
                rollout, buffer_step = start_rollout()
            agent.set_train_env_step(step)
            self._maybe_save_exploration_checkpoint(agent, step)
            phase_end = self._run_phase_without_env(agent, step)
            if phase_end is not None:
                step = phase_end
                continue

            if self._should_eval(step) and self.eval_episode_num > 0:
                self.eval(agent, step)
            for i in range(len(rollout.done)):
                if rollout.done[i] and rollout.lengths[i] > 0:
                    self._finish_train_episode(agent, step + i, rollout, i)

            new_steps = int((~rollout.done).sum()) * self.action_repeat
            step += new_steps
            buffer_step += new_steps
            rollout.lengths += ~rollout.done
            if rollout.lengths.max() > self.batch_length:
                self._has_ready_trajectory = True
            self._maybe_save_exploration_checkpoint(agent, step)
            if self._should_switch_task(step):
                self._switch_task(agent, step)
                rollout, buffer_step = start_rollout()
                continue
            agent.set_train_env_step(step)
            phase_end = self._run_phase_without_env(agent, step)
            if phase_end is not None:
                step = phase_end
                continue

            self._step_train_envs(agent, rollout)

            if self._symbolic:
                ready = self._has_ready_trajectory and self.replay_buffer.count() >= self.batch_length + 1
            else:
                ready = buffer_step // (self.train_envs.env_num * self.action_repeat) > self.batch_length + 1
            updates = self._updates_due(step) if ready else 0
            if self._symbolic:
                updates = min(updates, 1)
            if updates > 0:
                metrics = self._update(agent, updates)
                if self._should_log(step):
                    metrics.update({f"train/{name[4:]}": value for name, value in rollout.log_sums.items()})
                    rollout.log_sums = {}
                    if not self._symbolic:
                        self._log_dreamer_diagnostics(agent)
                    self._log_update(step, metrics)
            if self._should_checkpoint(step):
                self.save_rolling_checkpoint(agent, step)

        self._maybe_save_exploration_checkpoint(agent, step)
        phase_name = self._phase_name(step)
        if phase_name != "exploration" and phase_name not in self._saved_phases:
            self._save_phase_checkpoint(agent, step, phase_name)
        return step

    def _step_train_envs(self, agent, rollout):
        """Act once in every training environment and store the transitions."""
        trans, done = self.train_envs.step(rollout.action.detach().cpu(), rollout.done.cpu())
        trans, rollout.done = trans.to(agent.device, non_blocking=True), done.to(agent.device)
        if self._relabel_for_task2:
            self._add_task2_targets(trans)
        rollout.action, rollout.state = agent.act(trans.clone(), rollout.state, eval=False)
        trans["action"] = rollout.action * ~rollout.done.unsqueeze(-1)
        trans["stoch"], trans["deter"] = agent_latents(rollout.state)
        trans["episode"] = rollout.episode_ids
        if self.config.trainer.train_video_log and agent.video_key is not None:
            rollout.video_frames.append(trans[agent.video_key][0])
            if self._symbolic:
                rollout.video_transitions.append(trans.clone())
        self.replay_buffer.add_transition(trans.detach())
        rollout.add_reward(trans["reward"][:, 0], self._discount)
        for name, value in trans.items():
            if name.startswith("log_") and name != "log_success":
                rollout.log_sums[name] = rollout.log_sums.get(name, 0.0) + float(value[:, 0].mean())

    def _finish_train_episode(self, agent, step, rollout, i):
        self._train_episode_count += 1
        log_video = self._should_log_train_video(step)
        if i == 0 and rollout.video_frames:
            if log_video:
                self._log_train_video(agent, rollout)
            rollout.video_frames, rollout.video_transitions = [], []
        self._log_train_episode(step, rollout, i)
        rollout.clear_episode(i)

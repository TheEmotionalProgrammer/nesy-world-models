"""Perfect simulator of MiniWorld FourRooms with continuous positions."""

import math
from dataclasses import dataclass

import numpy as np

from evaluation.common import format_coord, format_pos, unwrap_env


@dataclass(frozen=True)
class MiniWorldState:
    x: float
    z: float
    heading: float
    terminal: bool = False


class PerfectMiniWorldModel:
    def __init__(self, env):
        self.env = env
        base_env = unwrap_env(env)
        task = str(getattr(base_env, "_task", ""))
        if task not in {"fourrooms_binary", "fourrooms_binary_hidden_goal"}:
            raise ValueError(
                f"PerfectMiniWorldModel currently supports MiniWorld continuous FourRooms only, got task='{task}'."
            )
        self.base_env = base_env
        self.inner_env = base_env._env.unwrapped
        self.act_dim = int(env.action_space.shape[0])
        self.goal_pos = tuple(float(v) for v in self.inner_env.goal_pos)
        self.goal_threshold = float(self.inner_env.goal_threshold)
        self.reward_outside_penalty = float(self.inner_env.reward_outside_penalty)
        self.forward_step = float(self.inner_env.forward_step)
        self.turn_step = math.radians(float(self.inner_env.turn_step))
        self.agent_radius = float(self.inner_env.agent_radius)
        self.physical_agent_radius = float(self.inner_env.agent.radius)

    def initial_state(self):
        pos = self.inner_env.continuous_agent_pos()
        heading = float(self.inner_env.agent.dir) % (2.0 * math.pi)
        reached_goal = self._reached_goal(float(pos[0]), float(pos[1]))
        return MiniWorldState(
            x=float(pos[0]),
            z=float(pos[1]),
            heading=heading,
            terminal=bool(reached_goal),
        )

    def transition(self, state, action):
        if state.terminal:
            return 0.0, state

        action = int(action)
        x, z, heading = float(state.x), float(state.z), float(state.heading)
        next_x, next_z, next_heading = x, z, heading

        if action == 0:
            next_heading = (heading + self.turn_step) % (2.0 * math.pi)
        elif action == 1:
            next_heading = (heading - self.turn_step) % (2.0 * math.pi)
        elif action == 2:
            candidate_x = x + self.forward_step * math.cos(heading)
            candidate_z = z - self.forward_step * math.sin(heading)
            if self._is_collision_free(candidate_x, candidate_z):
                next_x, next_z = candidate_x, candidate_z
        else:
            raise ValueError(f"Unsupported action index {action}.")

        terminated = self._reached_goal(next_x, next_z)
        reward = 1.0 if terminated else -self.reward_outside_penalty
        next_state = MiniWorldState(
            x=float(next_x),
            z=float(next_z),
            heading=float(next_heading),
            terminal=bool(terminated),
        )
        return reward, next_state

    def _reached_goal(self, x, z):
        dx = float(x) - self.goal_pos[0]
        dz = float(z) - self.goal_pos[1]
        return abs(dx) < self.goal_threshold and abs(dz) < self.goal_threshold

    def _is_collision_free(self, x, z):
        candidate_pos = np.array([float(x), 0.0, float(z)], dtype=np.float32)
        collision = self.inner_env.intersect(
            self.inner_env.agent,
            candidate_pos,
            self.physical_agent_radius,
        )
        return collision is None or collision is False

    def is_terminal(self, state):
        return bool(state.terminal)

    @staticmethod
    def file_name_parts(env_config):
        return [
            f"room-{format_coord(env_config.room_size)}",
            f"gap-{format_coord(env_config.wall_gap)}",
            f"door-{format_coord(env_config.doorway_size)}",
            f"fs-{format_coord(env_config.forward_step)}",
            f"ts-{format_coord(env_config.turn_step)}",
            f"goalbox-{format_coord(env_config.goal_box_size)}",
            f"radius-{format_coord(env_config.agent_radius)}",
            f"start-{format_pos(env_config.agent_start_pos)}",
            f"dir-{env_config.agent_start_dir}",
            f"goal-{format_pos(env_config.goal_pos)}",
        ]

    def settings(self, env_config):
        """Environment settings to save with the results."""
        return {
            "room_size": float(env_config.room_size),
            "wall_gap": float(env_config.wall_gap),
            "doorway_size": float(env_config.doorway_size),
            "forward_step": self.forward_step,
            "turn_step": math.degrees(self.turn_step),
            "goal_box_size": float(env_config.goal_box_size),
            "agent_radius": self.agent_radius,
            "physical_agent_radius": self.physical_agent_radius,
            "goal_threshold": self.goal_threshold,
            "agent_start_pos": tuple(float(v) for v in env_config.agent_start_pos),
            "agent_start_dir": env_config.agent_start_dir,
            "goal_pos": tuple(float(v) for v in env_config.goal_pos),
            "random_start": env_config.random_start,
        }

    def start_settings(self, state):
        """Settings that depend on the initial state of an episode."""
        return {"agent_start_pos": (state.x, state.z), "agent_start_dir": state.heading}

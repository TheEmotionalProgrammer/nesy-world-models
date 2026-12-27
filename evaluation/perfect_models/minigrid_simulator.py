"""Perfect simulator of MiniGrid FourRooms."""

from dataclasses import dataclass

from evaluation.common import format_pos, unwrap_env


@dataclass(frozen=True)
class MiniGridState:
    x: int
    y: int
    direction: int
    terminal: bool = False


class PerfectMiniGridModel:
    _DIR_TO_VEC = (
        (1, 0),
        (0, 1),
        (-1, 0),
        (0, -1),
    )

    def __init__(self, env):
        self.env = env
        base_env = unwrap_env(env)
        if not hasattr(base_env, "_env") or not hasattr(base_env._env.unwrapped, "interior_agent_pos"):
            raise ValueError("PerfectMiniGridModel currently supports the custom MiniGrid FourRooms environment only.")
        self.base_env = base_env
        self.inner_env = base_env._env.unwrapped
        self.act_dim = int(env.action_space.shape[0])
        self.goal_pos = tuple(int(v) for v in self.base_env._goal_pos)
        if str(self.base_env._reward_kind) != "reach_goal":
            raise ValueError(f"Unsupported MiniGrid reward kind '{self.base_env._reward_kind}'.")
        self.goal_reward = float(self.base_env._goal_reward)
        self.reward_outside_penalty = float(self.base_env._reward_outside_penalty)
        self.traversable = self._build_traversable_interior_mask()

    def _build_traversable_interior_mask(self):
        traversable = set()
        for x in range(int(self.base_env._interior_width)):
            for y in range(int(self.base_env._interior_height)):
                grid_x, grid_y = self.inner_env._interior_to_grid((x, y))
                cell = self.inner_env.grid.get(grid_x, grid_y)
                if cell is None or cell.can_overlap():
                    traversable.add((x, y))
        return traversable

    def initial_state(self):
        pos = self.inner_env.interior_agent_pos()
        return MiniGridState(x=int(pos[0]), y=int(pos[1]), direction=int(self.inner_env.agent_dir), terminal=False)

    def transition(self, state, action):
        if state.terminal:
            return 0.0, state

        action = int(action)
        x, y, direction = state.x, state.y, state.direction
        terminated = False
        next_x, next_y, next_direction = x, y, direction

        if action == 0:
            next_direction = (direction - 1) % 4
        elif action == 1:
            next_direction = (direction + 1) % 4
        elif action == 2:
            dx, dy = self._DIR_TO_VEC[direction]
            candidate = (x + dx, y + dy)
            if candidate in self.traversable:
                next_x, next_y = candidate
            if (next_x, next_y) == self.goal_pos:
                terminated = True
        else:
            raise ValueError(f"Unsupported action index {action}.")

        reward = self.goal_reward if terminated else -self.reward_outside_penalty
        next_state = MiniGridState(
            x=int(next_x),
            y=int(next_y),
            direction=int(next_direction),
            terminal=bool(terminated),
        )
        return reward, next_state

    def is_terminal(self, state):
        return bool(state.terminal)

    @staticmethod
    def file_name_parts(env_config):
        return [
            f"rooms-{env_config.room_width}x{env_config.room_height}",
            f"door-{env_config.doorway_width}",
            f"start-{format_pos(env_config.agent_start_pos)}",
            f"dir-{env_config.agent_start_dir}",
            f"goal-{format_pos(env_config.goal_pos)}",
        ]

    def settings(self, env_config):
        """Environment settings to save with the results."""
        return {
            "room_width": env_config.room_width,
            "room_height": env_config.room_height,
            "doorway_width": env_config.doorway_width,
            "agent_start_pos": tuple(env_config.agent_start_pos),
            "agent_start_dir": env_config.agent_start_dir,
            "goal_pos": tuple(env_config.goal_pos),
            "random_start": env_config.random_start,
        }

    def start_settings(self, state):
        """Settings that depend on the initial state of an episode."""
        return {}

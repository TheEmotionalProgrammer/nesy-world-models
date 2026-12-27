import argparse
import importlib
import pathlib
import sys
import tempfile
from typing import Optional

import gymnasium as gym
import numpy as np
from PIL import Image


def _load_minigrid_package():
    # Running `python envs/minigrid/minigrid.py` would otherwise shadow the installed
    # `minigrid` package with this file's directory on sys.path.
    script_dir = str(pathlib.Path(__file__).resolve().parent)
    removed = False
    if sys.path and sys.path[0] == script_dir:
        sys.path.pop(0)
        removed = True
    try:
        return importlib.import_module("minigrid")
    finally:
        if removed:
            sys.path.insert(0, script_dir)


minigrid = _load_minigrid_package()  # noqa: F841  # Ensures MiniGrid envs are registered.
Grid = minigrid.core.grid.Grid
Goal = minigrid.core.world_object.Goal
MissionSpace = minigrid.core.mission.MissionSpace
MiniGridEnv = minigrid.minigrid_env.MiniGridEnv


class ConfigurableEmptyEnv(MiniGridEnv):
    """Empty-room MiniGrid env with configurable goal position."""

    def __init__(
        self,
        size=8,
        goal_pos: Optional[tuple[int, int]] = None,
        agent_start_pos: Optional[tuple[int, int]] = (1, 1),
        agent_start_dir=0,
        max_steps: Optional[int] = None,
        **kwargs,
    ):
        self.agent_start_pos = agent_start_pos
        self.agent_start_dir = agent_start_dir
        self.goal_pos = tuple(goal_pos) if goal_pos is not None else None

        mission_space = MissionSpace(mission_func=self._gen_mission)
        if max_steps is None:
            max_steps = 4 * size**2

        super().__init__(
            mission_space=mission_space,
            grid_size=size,
            see_through_walls=True,
            max_steps=max_steps,
            **kwargs,
        )

    @staticmethod
    def _gen_mission():
        return "get to the goal square"

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)

        if self.goal_pos is not None:
            goal_x, goal_y = self.goal_pos
            if not (1 <= goal_x <= width - 2 and 1 <= goal_y <= height - 2):
                raise ValueError(
                    f"Goal position {self.goal_pos} is outside the traversable interior "
                    f"for a {width}x{height} grid."
                )
            self.put_obj(Goal(), goal_x, goal_y)

        if self.agent_start_pos is not None:
            self.agent_pos = self.agent_start_pos
            self.agent_dir = self.agent_start_dir
        else:
            self.place_agent()

        self.mission = "get to the goal square"


class ConfigurableFourRoomsEnv(MiniGridEnv):
    """Configurable FourRooms MiniGrid env with explicit start/goal placement."""

    def __init__(
        self,
        room_width=3,
        room_height=3,
        doorway_width=1,
        goal_pos: Optional[tuple[int, int]] = None,
        agent_start_pos: Optional[tuple[int, int]] = (0, 0),
        agent_start_dir=0,
        max_steps: Optional[int] = None,
        **kwargs,
    ):
        self.room_width = int(room_width)
        self.room_height = int(room_height)
        self.doorway_width = int(doorway_width)
        self.interior_width = 2 * self.room_width + 1
        self.interior_height = 2 * self.room_height + 1
        self.agent_start_pos = tuple(agent_start_pos) if agent_start_pos is not None else None
        self.agent_start_dir = agent_start_dir
        self.goal_pos = tuple(goal_pos) if goal_pos is not None else None
        if max_steps is None:
            max_steps = 8 * self.interior_width * self.interior_height

        mission_space = MissionSpace(mission_func=self._gen_mission)
        super().__init__(
            mission_space=mission_space,
            width=self.interior_width + 2,
            height=self.interior_height + 2,
            see_through_walls=True,
            max_steps=max_steps,
            **kwargs,
        )

    @staticmethod
    def _gen_mission():
        return "get to the goal square"

    def _interior_to_grid(self, pos):
        x, y = map(int, pos)
        return (x + 1, y + 1)

    def _grid_to_interior(self, pos):
        x, y = map(int, pos)
        return (x - 1, y - 1)

    def interior_agent_pos(self):
        return self._grid_to_interior(self.agent_pos)

    def _validate_interior_pos(self, pos, name):
        x, y = map(int, pos)
        if not (0 <= x < self.interior_width and 0 <= y < self.interior_height):
            raise ValueError(
                f"{name} {tuple(pos)} is outside the FourRooms interior grid "
                f"{self.interior_width}x{self.interior_height}."
            )

    def _doorway_ranges(self, length, doorway):
        doorway = max(1, min(int(doorway), int(length)))
        start = (int(length) - doorway) // 2
        return range(start, start + doorway)

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)

        sep_x = self.room_width + 1
        sep_y = self.room_height + 1
        self.grid.vert_wall(sep_x, 1, height - 2)
        self.grid.horz_wall(1, sep_y, width - 2)

        left_door_rows = self._doorway_ranges(self.room_height, self.doorway_width)
        top_door_cols = self._doorway_ranges(self.room_width, self.doorway_width)
        for dy in left_door_rows:
            self.grid.set(sep_x, 1 + dy, None)
            self.grid.set(sep_x, sep_y + 1 + dy, None)
        for dx in top_door_cols:
            self.grid.set(1 + dx, sep_y, None)
            self.grid.set(sep_x + 1 + dx, sep_y, None)

        if self.goal_pos is not None:
            self._validate_interior_pos(self.goal_pos, "Goal position")
            goal_x, goal_y = self._interior_to_grid(self.goal_pos)
            self.put_obj(Goal(), goal_x, goal_y)

        if self.agent_start_pos is not None:
            self._validate_interior_pos(self.agent_start_pos, "Agent start position")
            self.agent_pos = self._interior_to_grid(self.agent_start_pos)
            self.agent_dir = self.agent_start_dir
        else:
            self.place_agent()

        self.mission = "get to the goal square"


class MiniGrid(gym.Env):
    metadata = {}

    _TASKS = {
        "empty_room",
        "empty_room_random",
        "empty_room_hidden_goal",
        "empty_room_hidden_goal_random",
        "fourrooms",
        "fourrooms_hidden_goal",
    }
    _SIMPLE_ACTIONS = (0, 1, 2)  # left, right, forward

    def __init__(
        self,
        task,
        room_size=9,
        action_repeat=1,
        size=(80, 80),
        tile_size=16,
        random_start=False,
        actions="simple",
        highlight=False,
        include_agent_pos=False,
        no_goal_state=False,
        goal_visible=None,
        goal_pos=None,
        agent_start_pos=None,
        agent_start_dir=0,
        room_width=None,
        room_height=None,
        doorway_width=1,
        reward_kind=None,
        reward_outside_penalty=0.0,
        goal_reward=1.0,
        seed=None,
    ):
        assert int(action_repeat) == 1, "MiniGrid uses action_repeat=1 in this setup."
        assert actions in ("simple", "all"), actions

        self._size = tuple(map(int, size))
        self._tile_size = int(tile_size)
        self._highlight = bool(highlight)
        self._actions = str(actions)
        self._room_size = int(room_size)
        self._room_width = None if room_width is None else int(room_width)
        self._room_height = None if room_height is None else int(room_height)
        self._doorway_width = int(doorway_width)
        self._random_start = bool(random_start)
        self._include_agent_pos = bool(include_agent_pos)
        self._no_goal_state = bool(no_goal_state)
        self._rng = np.random.default_rng(seed)
        self._reward_outside_penalty = float(reward_outside_penalty)
        self._goal_reward = float(goal_reward)
        task = str(task)
        self._task = task
        task_hides_goal = task in {
            "empty_room_hidden_goal",
            "empty_room_hidden_goal_random",
            "fourrooms_hidden_goal",
        }
        if goal_visible is None:
            self._hide_goal = task_hides_goal
        else:
            self._hide_goal = not bool(goal_visible)
        default_reward_kind = "reach_goal"
        self._reward_kind = default_reward_kind if reward_kind is None else str(reward_kind)
        if self._reward_kind != "reach_goal":
            raise ValueError(
                f"Unsupported MiniGrid reward_kind '{self._reward_kind}'. "
                "Expected 'reach_goal'."
            )
        if self._no_goal_state:
            self._goal_pos = None
        elif goal_pos is not None:
            self._goal_pos = tuple(goal_pos)
        elif task in {"fourrooms", "fourrooms_hidden_goal"}:
            self._goal_pos = None
        else:
            self._goal_pos = (self._room_size - 2, self._room_size - 2)
        self._agent_start_pos = None if agent_start_pos is None else tuple(agent_start_pos)
        self._agent_start_dir = int(agent_start_dir)
        self._make_env(task)
        self.reward_range = (0.0, 0.0) if self._no_goal_state else (-self._reward_outside_penalty, self._goal_reward)

    def _make_env(self, task):
        if task not in self._TASKS:
            raise NotImplementedError(f"Unsupported MiniGrid task '{task}'.")
        if task in {"fourrooms", "fourrooms_hidden_goal"}:
            room_width = 3 if self._room_width is None else self._room_width
            room_height = 3 if self._room_height is None else self._room_height
            default_goal = (2 * room_width, 0)
            goal_pos = None if self._no_goal_state else (self._goal_pos if self._goal_pos is not None else default_goal)
            agent_start_pos = (
                None
                if self._random_start
                else (0, 2 * room_height)
                if self._agent_start_pos is None
                else self._agent_start_pos
            )
            self._interior_width = 2 * room_width + 1
            self._interior_height = 2 * room_height + 1
            self._goal_pos = tuple(goal_pos)
            self._env = ConfigurableFourRoomsEnv(
                render_mode="rgb_array",
                room_width=room_width,
                room_height=room_height,
                doorway_width=self._doorway_width,
                goal_pos=self._goal_pos,
                agent_start_pos=agent_start_pos,
                agent_start_dir=self._agent_start_dir,
                max_steps=8 * self._interior_width * self._interior_height,
            )
            return
        self._env = ConfigurableEmptyEnv(
            render_mode="rgb_array",
            size=self._room_size,
            goal_pos=None if self._no_goal_state else self._goal_pos,
            agent_start_pos=None if self._random_start or task.endswith("_random") else (1, 1),
            agent_start_dir=0,
            max_steps=4 * self._room_size * self._room_size,
        )

    @property
    def observation_space(self):
        pos_high_x = getattr(self, "_interior_width", self._room_size) - 1
        pos_high_y = getattr(self, "_interior_height", self._room_size) - 1
        spaces = {
            "image": gym.spaces.Box(0, 255, (*self._size, 3), np.uint8),
            "is_first": gym.spaces.Box(0, 1, (), bool),
            "is_last": gym.spaces.Box(0, 1, (), bool),
            "is_terminal": gym.spaces.Box(0, 1, (), bool),
            "log_success": gym.spaces.Box(0.0, 1.0, (), np.float32),
        }
        if self._include_agent_pos:
            spaces["agent_pos"] = gym.spaces.Box(
                low=np.array([0, 0], dtype=np.int32),
                high=np.array([pos_high_x, pos_high_y], dtype=np.int32),
                dtype=np.int32,
            )
        return gym.spaces.Dict(spaces)

    @property
    def action_space(self):
        if self._actions == "simple":
            return gym.spaces.Discrete(len(self._SIMPLE_ACTIONS))
        return self._env.action_space

    def step(self, action):
        if self._actions == "simple":
            action = self._SIMPLE_ACTIONS[int(action)]
        obs, reward, terminated, truncated, _ = self._env.step(int(action))
        if self._no_goal_state:
            reward = 0.0
            terminated = False
            is_last = bool(truncated)
            success = 0.0
        else:
            reward = self._goal_reward if terminated else -self._reward_outside_penalty
            is_last = bool(terminated or truncated)
            success = float(terminated and reward > 0.0)
        return self._obs(is_last=is_last, is_terminal=terminated, success=success), reward, is_last, {}

    def reset(self):
        reset_seed = int(self._rng.integers(0, 2**31 - 1))
        self._env.reset(seed=reset_seed)
        return self._obs(is_first=True, is_last=False, is_terminal=False, success=0.0)

    def _obs(self, is_first=False, is_last=False, is_terminal=False, success=0.0):
        image = self._env.unwrapped.get_frame(
            highlight=self._highlight,
            tile_size=self._tile_size,
            agent_pov=False,
        )
        if self._hide_goal and self._goal_pos is not None:
            image = self._mask_goal_tile(image)
        if image.shape[:2] != self._size:
            image = Image.fromarray(image).resize((self._size[1], self._size[0]), Image.BILINEAR)
            image = np.array(image)
        return {
            "image": image,
            "is_first": is_first,
            "is_last": is_last,
            "is_terminal": is_terminal,
            "log_success": np.float32(success),
            **self._agent_pos_obs(),
        }

    def close(self):
        self._env.close()

    def _mask_goal_tile(self, image):
        # Keep the task dynamics and reward unchanged, but replace the rendered
        # goal tile with the same visual used for an empty cell. If the agent is
        # standing on the goal, render the agent on top of that empty tile so the
        # observation stays consistent with normal MiniGrid rendering.
        if hasattr(self._env.unwrapped, "_interior_to_grid"):
            goal_x, goal_y = self._env.unwrapped._interior_to_grid(self._goal_pos)
        else:
            goal_x, goal_y = self._goal_pos
        x0 = goal_x * self._tile_size
        y0 = goal_y * self._tile_size
        masked = image.copy()
        agent_pos = tuple(self._env.unwrapped.agent_pos)
        agent_dir = self._env.unwrapped.agent_dir if agent_pos == (goal_x, goal_y) else None
        empty_tile = Grid.render_tile(
            obj=None,
            agent_dir=agent_dir,
            highlight=False,
            tile_size=self._tile_size,
        )
        masked[y0 : y0 + self._tile_size, x0 : x0 + self._tile_size] = empty_tile
        return masked

    def _agent_pos_obs(self):
        if not self._include_agent_pos:
            return {}
        pos = self._current_agent_pos()
        return {"agent_pos": np.array(pos, dtype=np.int32)}

    def _current_agent_pos(self):
        if hasattr(self._env.unwrapped, "interior_agent_pos"):
            return self._env.unwrapped.interior_agent_pos()
        return self._env.unwrapped.agent_pos


def main():
    parser = argparse.ArgumentParser(description="Preview the initial state of the MiniGrid Dreamer env.")
    parser.add_argument("--task", default="fourrooms", choices=sorted(MiniGrid._TASKS))
    parser.add_argument("--room-size", type=int, default=5, help="Size of the MiniGrid room.")
    parser.add_argument("--room-width", type=int, default=5, help="FourRooms sub-room width in compact cells.")
    parser.add_argument("--room-height", type=int, default=5, help="FourRooms sub-room height in compact cells.")
    parser.add_argument("--doorway-width", type=int, default=1, help="FourRooms doorway width in cells.")
    parser.add_argument("--image-height", type=int, default=256, help="Rendered output height in pixels.")
    parser.add_argument("--image-width", type=int, default=256, help="Rendered output width in pixels.")
    parser.add_argument("--tile-size", type=int, default=16)
    parser.add_argument("--random-start", action="store_true")
    parser.add_argument("--highlight", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--goal-x", type=int, default=8)
    parser.add_argument("--goal-y", type=int, default=2)
    parser.add_argument("--agent-start-x", type=int, default=1)
    parser.add_argument("--agent-start-y", type=int, default=1)
    parser.add_argument("--agent-start-dir", type=int, default=0)
    
    parser.add_argument(
        "--episode-length",
        type=int,
        default=100,
        help="Number of random actions to execute. Use 0 to render only the initial state.",
    )
    parser.add_argument("--fps", type=int, default=4, help="Animation speed when rendering an episode.")
    parser.add_argument("--output", type=str, default="gifs/minigrid_episode.gif", help="Optional path to save the rendered frame.")
    args = parser.parse_args()

    env = MiniGrid(
        task=args.task,
        room_size=args.room_size,
        action_repeat=1,
        size=(args.image_height, args.image_width),
        tile_size=args.tile_size,
        random_start=args.random_start,
        actions="simple",
        highlight=args.highlight,
        include_agent_pos=False,
        goal_pos=(args.goal_x, args.goal_y) if args.goal_x is not None and args.goal_y is not None else None,
        agent_start_pos=(
            (args.agent_start_x, args.agent_start_y)
            if args.agent_start_x is not None and args.agent_start_y is not None
            else None
        ),
        agent_start_dir=args.agent_start_dir,
        room_width=args.room_width,
        room_height=args.room_height,
        doorway_width=args.doorway_width,
        seed=args.seed,
        goal_visible=True
    )
    try:
        obs = env.reset()
        unwrapped = env._env.unwrapped
        print(f"task={args.task}")
        print(f"agent_pos={tuple(unwrapped.agent_pos)}")
        print(f"goal_pos={tuple(unwrapped.goal_pos)}")
        print(f"agent_dir={unwrapped.agent_dir}")
        print(f"image_shape={obs['image'].shape}")
        rng = np.random.default_rng(args.seed)
        frames = [Image.fromarray(obs["image"])]
        returns = 0.0
        steps = 0
        done = False

        for _ in range(args.episode_length):
            action = int(rng.integers(env.action_space.n))
            obs, reward, done, _ = env.step(action)
            frames.append(Image.fromarray(obs["image"]))
            returns += reward
            steps += 1
            if done:
                break

        if args.episode_length > 0:
            print(f"steps={steps}")
            print(f"return={returns:.3f}")
            print(f"done={done}")

        output_path = None
        if args.output:
            output_path = pathlib.Path(args.output)
        elif len(frames) > 1:
            with tempfile.NamedTemporaryFile(prefix="minigrid_episode_", suffix=".gif", delete=False) as tmp:
                output_path = pathlib.Path(tmp.name)

        if output_path is not None:
            if len(frames) == 1:
                frames[0].save(output_path)
            else:
                if output_path.suffix.lower() != ".gif":
                    output_path = output_path.with_suffix(".gif")
                frames[0].save(
                    output_path,
                    save_all=True,
                    append_images=frames[1:],
                    duration=max(1, int(1000 / args.fps)),
                    loop=0,
                )
            print(f"saved={output_path}")

    finally:
        env.close()


if __name__ == "__main__":
    main()

import argparse
import importlib
import math
import os
import pathlib
import sys
import time

import gymnasium as gym
import numpy as np
from gymnasium import utils
from PIL import Image, ImageColor, ImageDraw


def _should_use_headless(headless):
    if headless is not None:
        return bool(headless)
    if os.environ.get("MINIWORLD_HEADLESS") in {"1", "true", "True"}:
        return True
    return sys.platform.startswith("linux") and not os.environ.get("DISPLAY")


def _load_miniworld_package(headless=None):
    # Running `python envs/miniworld/miniworld.py` would otherwise shadow the
    # installed `miniworld` package with this file's directory on sys.path.
    script_dir = str(pathlib.Path(__file__).resolve().parent)
    removed = False
    if sys.path and sys.path[0] == script_dir:
        sys.path.pop(0)
        removed = True
    try:
        if _should_use_headless(headless):
            os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
            import pyglet

            pyglet.options["headless"] = True
        return importlib.import_module("miniworld")
    finally:
        if removed:
            sys.path.insert(0, script_dir)


def _normalize_xy(pos, name, dtype=int):
    if pos is None:
        return None
    if len(pos) != 2:
        raise ValueError(f"{name} must have exactly two entries, got {pos}.")
    return tuple(dtype(v) for v in pos)


def _normalize_room_wall_textures(textures):
    if textures is None:
        return None
    textures = tuple(str(tex) for tex in textures)
    if len(textures) != 4:
        raise ValueError(
            f"room_wall_textures must contain exactly 4 texture names, got {textures}."
        )
    return textures


def _dir_from_quarter_turns(direction):
    direction = int(direction) % 4
    return (-direction * math.pi / 2.0) % (2.0 * math.pi)


def _maybe_get_action(actions, action_space_n, name):
    if not hasattr(actions, name):
        return None
    value = int(getattr(actions, name))
    if value < 0 or value >= int(action_space_n):
        return None
    return value


def _fit_frame_to_bounds(frame, max_width, max_height, resample=Image.NEAREST):
    frame = Image.fromarray(np.asarray(frame, dtype=np.uint8))
    max_width = max(1, int(max_width))
    max_height = max(1, int(max_height))
    scale = min(max_width / frame.width, max_height / frame.height)
    width = max(1, int(round(frame.width * scale)))
    height = max(1, int(round(frame.height * scale)))
    if (width, height) == frame.size:
        return np.asarray(frame, dtype=np.uint8)
    return np.asarray(frame.resize((width, height), resample), dtype=np.uint8)


def _make_empty_room_env(
    discrete_width,
    discrete_height,
    agent_start_pos,
    agent_start_dir,
    goal_pos,
    goal_visible,
    forward_step,
    turn_step,
    time_limit,
    reward_outside_penalty=0.0,
    goal_reward=1.0,
    no_goal_state=False,
    headless=None,
    render_mode="rgb_array",
):
    _load_miniworld_package(headless=headless)
    entity_mod = importlib.import_module("miniworld.entity")
    miniworld_mod = importlib.import_module("miniworld.miniworld")
    params_mod = importlib.import_module("miniworld.params")

    Box = entity_mod.Box
    MiniWorldEnv = miniworld_mod.MiniWorldEnv
    DEFAULT_PARAMS = params_mod.DEFAULT_PARAMS

    class GoalMarker(Box):
        def __init__(self, color, size=0.8):
            super().__init__(color=color, size=size)
            # Purely visual marker; it must not affect collision/reachability.
            self.radius = -1.0

    class ConfigurableEmptyRoomEnv(MiniWorldEnv, utils.EzPickle):
        def __init__(self):
            self.discrete_width = int(discrete_width)
            self.discrete_height = int(discrete_height)
            self.agent_start_pos = tuple(int(v) for v in agent_start_pos)
            self.agent_start_dir = int(agent_start_dir)
            self.goal_pos = tuple(int(v) for v in goal_pos)
            self.goal_visible = bool(goal_visible)
            self.reward_outside_penalty = float(reward_outside_penalty)
            self.goal_reward = float(goal_reward)
            self.no_goal_state = bool(no_goal_state)
            self.forward_step = float(forward_step)
            self.turn_step = float(turn_step)
            self.margin = max(0.75, self.forward_step)
            self.goal_marker_size = 0.8
            self.world_width = 2.0 * self.margin + max(self.discrete_width - 1, 0) * self.forward_step
            self.world_height = 2.0 * self.margin + max(self.discrete_height - 1, 0) * self.forward_step
            self.origin_x = self.margin
            self.origin_z = self.margin

            params = DEFAULT_PARAMS.no_random()
            params.set("forward_step", self.forward_step)
            params.set("forward_drift", 0.0)
            params.set("turn_step", self.turn_step)

            MiniWorldEnv.__init__(
                self,
                params=params,
                max_episode_steps=int(time_limit),
                domain_rand=False,
                render_mode=render_mode,
            )
            utils.EzPickle.__init__(
                self,
                discrete_width=self.discrete_width,
                discrete_height=self.discrete_height,
                agent_start_pos=self.agent_start_pos,
                agent_start_dir=self.agent_start_dir,
                goal_pos=self.goal_pos,
                goal_visible=self.goal_visible,
                forward_step=self.forward_step,
                turn_step=self.turn_step,
                time_limit=int(time_limit),
            )

            # Keep the same reduced action set as the stock OneRoom tasks.
            self.action_space = gym.spaces.Discrete(self.actions.move_forward + 1)

        def _cell_center(self, grid_pos):
            x = self.origin_x + int(grid_pos[0]) * self.forward_step
            z = self.origin_z + int(grid_pos[1]) * self.forward_step
            return np.array([x, 0.0, z], dtype=np.float32)

        def discrete_agent_pos(self):
            x = int(np.rint((self.agent.pos[0] - self.origin_x) / self.forward_step))
            z = int(np.rint((self.agent.pos[2] - self.origin_z) / self.forward_step))
            x = int(np.clip(x, 0, self.discrete_width - 1))
            z = int(np.clip(z, 0, self.discrete_height - 1))
            return np.array([x, z], dtype=np.int32)

        def _gen_world(self):
            self.add_rect_room(
                min_x=0.0,
                max_x=self.world_width,
                min_z=0.0,
                max_z=self.world_height,
            )
            if self.goal_visible and not self.no_goal_state:
                goal_marker_pos = self._cell_center(self.goal_pos).copy()
                goal_marker_pos[1] = 0.0
                self.goal_marker = self.place_entity(
                    GoalMarker(color="red", size=self.goal_marker_size),
                    pos=goal_marker_pos,
                    dir=0.0,
                )
            self.place_agent(
                pos=self._cell_center(self.agent_start_pos),
                dir=_dir_from_quarter_turns(self.agent_start_dir),
            )

        def step(self, action):
            obs, _, terminated, truncated, info = super().step(action)
            if self.no_goal_state:
                reward = 0.0
                terminated = False
            else:
                reached_goal = tuple(self.discrete_agent_pos().tolist()) == self.goal_pos
                reward = self.goal_reward if reached_goal else -self.reward_outside_penalty
                terminated = bool(terminated or reached_goal)
            return obs, reward, terminated, truncated, info

    return ConfigurableEmptyRoomEnv()


def _make_discrete_fourrooms_env(
    room_width,
    room_height,
    doorway_width,
    doorway_length,
    room_wall_textures,
    agent_start_pos,
    agent_start_dir,
    goal_pos,
    goal_visible,
    forward_step,
    turn_step,
    time_limit,
    reward_outside_penalty=0.0,
    goal_reward=1.0,
    no_goal_state=False,
    headless=None,
    render_mode="rgb_array",
):
    _load_miniworld_package(headless=headless)
    entity_mod = importlib.import_module("miniworld.entity")
    miniworld_mod = importlib.import_module("miniworld.miniworld")
    params_mod = importlib.import_module("miniworld.params")

    Box = entity_mod.Box
    MiniWorldEnv = miniworld_mod.MiniWorldEnv
    DEFAULT_PARAMS = params_mod.DEFAULT_PARAMS

    class GoalMarker(Box):
        def __init__(self, color, size=0.8):
            super().__init__(color=color, size=size)
            self.radius = -1.0

    class ConfigurableDiscreteFourRoomsEnv(MiniWorldEnv, utils.EzPickle):
        def __init__(self):
            self.room_width = int(room_width)
            self.room_height = int(room_height)
            self.doorway_width = int(doorway_width)
            self.doorway_length = float(doorway_length)
            self.room_wall_textures = tuple(room_wall_textures)
            self.discrete_width = 2 * self.room_width
            self.discrete_height = 2 * self.room_height
            self.agent_start_pos = tuple(int(v) for v in agent_start_pos)
            self.agent_start_dir = int(agent_start_dir)
            self.goal_pos = tuple(int(v) for v in goal_pos)
            self.goal_visible = bool(goal_visible)
            self.reward_outside_penalty = float(reward_outside_penalty)
            self.goal_reward = float(goal_reward)
            self.no_goal_state = bool(no_goal_state)
            self.forward_step = float(forward_step)
            self.turn_step = float(turn_step)
            self.margin = max(0.75, self.forward_step)
            self.center_gap = self.doorway_length
            self.goal_marker_size = 0.8
            self.room_world_width = 2.0 * self.margin + max(self.room_width - 1, 0) * self.forward_step
            self.room_world_height = 2.0 * self.margin + max(self.room_height - 1, 0) * self.forward_step
            self.left_min_x = -(self.center_gap / 2.0 + self.room_world_width)
            self.left_max_x = -self.center_gap / 2.0
            self.right_min_x = self.center_gap / 2.0
            self.right_max_x = self.center_gap / 2.0 + self.room_world_width
            self.bottom_min_z = -(self.center_gap / 2.0 + self.room_world_height)
            self.bottom_max_z = -self.center_gap / 2.0
            self.top_min_z = self.center_gap / 2.0
            self.top_max_z = self.center_gap / 2.0 + self.room_world_height

            params = DEFAULT_PARAMS.no_random()
            params.set("forward_step", self.forward_step)
            params.set("forward_drift", 0.0)
            params.set("turn_step", self.turn_step)

            MiniWorldEnv.__init__(
                self,
                params=params,
                max_episode_steps=int(time_limit),
                domain_rand=False,
                render_mode=render_mode,
            )
            utils.EzPickle.__init__(
                self,
                room_width=self.room_width,
                room_height=self.room_height,
                doorway_width=self.doorway_width,
                doorway_length=self.doorway_length,
                room_wall_textures=self.room_wall_textures,
                agent_start_pos=self.agent_start_pos,
                agent_start_dir=self.agent_start_dir,
                goal_pos=self.goal_pos,
                goal_visible=self.goal_visible,
                forward_step=self.forward_step,
                turn_step=self.turn_step,
                time_limit=int(time_limit),
            )
            self.action_space = gym.spaces.Discrete(self.actions.move_forward + 1)

        def _x_from_index(self, x_idx):
            x_idx = int(x_idx)
            if x_idx < self.room_width:
                return self.left_min_x + self.margin + x_idx * self.forward_step
            return self.right_min_x + self.margin + (x_idx - self.room_width) * self.forward_step

        def _z_from_index(self, z_idx):
            z_idx = int(z_idx)
            if z_idx < self.room_height:
                return self.bottom_min_z + self.margin + z_idx * self.forward_step
            return self.top_min_z + self.margin + (z_idx - self.room_height) * self.forward_step

        def _index_from_x(self, x):
            x = float(x)
            if x < 0.0:
                x_idx = int(np.rint((x - (self.left_min_x + self.margin)) / self.forward_step))
                return int(np.clip(x_idx, 0, self.room_width - 1))
            x_idx = int(np.rint((x - (self.right_min_x + self.margin)) / self.forward_step))
            return int(np.clip(self.room_width + x_idx, self.room_width, self.discrete_width - 1))

        def _index_from_z(self, z):
            z = float(z)
            if z < 0.0:
                z_idx = int(np.rint((z - (self.bottom_min_z + self.margin)) / self.forward_step))
                return int(np.clip(z_idx, 0, self.room_height - 1))
            z_idx = int(np.rint((z - (self.top_min_z + self.margin)) / self.forward_step))
            return int(np.clip(self.room_height + z_idx, self.room_height, self.discrete_height - 1))

        def _cell_center(self, grid_pos):
            x = self._x_from_index(grid_pos[0])
            z = self._z_from_index(grid_pos[1])
            return np.array([x, 0.0, z], dtype=np.float32)

        def discrete_agent_pos(self):
            x = self._index_from_x(self.agent.pos[0])
            z = self._index_from_z(self.agent.pos[2])
            return np.array([x, z], dtype=np.int32)

        def _gen_world(self):
            room0 = self.add_rect_room(
                min_x=self.left_min_x,
                max_x=self.left_max_x,
                min_z=self.top_min_z,
                max_z=self.top_max_z,
                floor_tex=self.room_wall_textures[0],
                wall_tex=self.room_wall_textures[0],
                ceil_tex=self.room_wall_textures[0],
            )
            room1 = self.add_rect_room(
                min_x=self.right_min_x,
                max_x=self.right_max_x,
                min_z=self.top_min_z,
                max_z=self.top_max_z,
                floor_tex=self.room_wall_textures[1],
                wall_tex=self.room_wall_textures[1],
                ceil_tex=self.room_wall_textures[1],
            )
            room2 = self.add_rect_room(
                min_x=self.right_min_x,
                max_x=self.right_max_x,
                min_z=self.bottom_min_z,
                max_z=self.bottom_max_z,
                floor_tex=self.room_wall_textures[2],
                wall_tex=self.room_wall_textures[2],
                ceil_tex=self.room_wall_textures[2],
            )
            room3 = self.add_rect_room(
                min_x=self.left_min_x,
                max_x=self.left_max_x,
                min_z=self.bottom_min_z,
                max_z=self.bottom_max_z,
                floor_tex=self.room_wall_textures[3],
                wall_tex=self.room_wall_textures[3],
                ceil_tex=self.room_wall_textures[3],
            )

            door_h_margin = 0.5 * (self.room_height - self.doorway_width) * self.forward_step
            door_w_margin = 0.5 * (self.room_width - self.doorway_width) * self.forward_step

            self.connect_rooms(
                room0,
                room1,
                min_z=self.top_min_z + door_h_margin,
                max_z=self.top_max_z - door_h_margin,
                max_y=2.2,
            )
            self.connect_rooms(
                room1,
                room2,
                min_x=self.right_min_x + door_w_margin,
                max_x=self.right_max_x - door_w_margin,
                max_y=2.2,
            )
            self.connect_rooms(
                room2,
                room3,
                min_z=self.bottom_min_z + door_h_margin,
                max_z=self.bottom_max_z - door_h_margin,
                max_y=2.2,
            )
            self.connect_rooms(
                room3,
                room0,
                min_x=self.left_min_x + door_w_margin,
                max_x=self.left_max_x - door_w_margin,
                max_y=2.2,
            )

            if self.goal_visible and not self.no_goal_state:
                goal_marker_pos = self._cell_center(self.goal_pos).copy()
                goal_marker_pos[1] = 0.0
                self.goal_marker = self.place_entity(
                    GoalMarker(color="red", size=self.goal_marker_size),
                    pos=goal_marker_pos,
                    dir=0.0,
                )
            self.place_agent(
                pos=self._cell_center(self.agent_start_pos),
                dir=_dir_from_quarter_turns(self.agent_start_dir),
            )

        def step(self, action):
            obs, _, terminated, truncated, info = super().step(action)
            if self.no_goal_state:
                reward = 0.0
                terminated = False
            else:
                reached_goal = tuple(self.discrete_agent_pos().tolist()) == self.goal_pos
                reward = self.goal_reward if reached_goal else -self.reward_outside_penalty
                terminated = bool(terminated or reached_goal)
            return obs, reward, terminated, truncated, info

    return ConfigurableDiscreteFourRoomsEnv()


def _make_continuous_room_env(
    room_size,
    agent_start_pos,
    agent_start_dir,
    goal_pos,
    goal_visible,
    forward_step,
    turn_step,
    time_limit,
    reward_outside_penalty=0.0,
    goal_reward=1.0,
    goal_box_size=0.8,
    agent_radius=0.4,
    no_goal_state=False,
    headless=None,
    render_mode="rgb_array",
):
    _load_miniworld_package(headless=headless)
    entity_mod = importlib.import_module("miniworld.entity")
    miniworld_mod = importlib.import_module("miniworld.miniworld")
    params_mod = importlib.import_module("miniworld.params")

    Box = entity_mod.Box
    MiniWorldEnv = miniworld_mod.MiniWorldEnv
    DEFAULT_PARAMS = params_mod.DEFAULT_PARAMS

    class GoalMarker(Box):
        def __init__(self, color, size=0.8):
            super().__init__(color=color, size=size)
            self.radius = -1.0

    class ConfigurableContinuousRoomEnv(MiniWorldEnv, utils.EzPickle):
        def __init__(self):
            self.room_size = float(room_size)
            self.agent_start_pos = tuple(float(v) for v in agent_start_pos)
            self.agent_start_dir = float(agent_start_dir)
            self.goal_pos = tuple(float(v) for v in goal_pos)
            self.goal_visible = bool(goal_visible)
            self.no_goal_state = bool(no_goal_state)
            self.reward_outside_penalty = float(reward_outside_penalty)
            self.goal_reward = float(goal_reward)
            self.forward_step = float(forward_step)
            self.turn_step = float(turn_step)
            self.goal_box_size = float(goal_box_size)
            self.agent_radius = float(agent_radius)
            # Kept as a goal-threshold term for compatibility with historical
            # experiments; MiniWorld's physical agent retains its native radius.
            self.goal_threshold = 0.5 * self.goal_box_size + self.agent_radius + 1.1 * self.forward_step

            params = DEFAULT_PARAMS.no_random()
            params.set("forward_step", self.forward_step)
            params.set("forward_drift", 0.0)
            params.set("turn_step", self.turn_step)

            MiniWorldEnv.__init__(
                self,
                params=params,
                max_episode_steps=int(time_limit),
                domain_rand=False,
                render_mode=render_mode,
            )
            utils.EzPickle.__init__(
                self,
                room_size=self.room_size,
                agent_start_pos=self.agent_start_pos,
                agent_start_dir=self.agent_start_dir,
                goal_pos=self.goal_pos,
                goal_visible=self.goal_visible,
                forward_step=self.forward_step,
                turn_step=self.turn_step,
                goal_box_size=self.goal_box_size,
                agent_radius=self.agent_radius,
                time_limit=int(time_limit),
            )
            self.action_space = gym.spaces.Discrete(self.actions.move_forward + 1)

        def _goal_offsets(self):
            return float(self.agent.pos[0] - self.goal_pos[0]), float(self.agent.pos[2] - self.goal_pos[1])

        def _gen_world(self):
            self.add_rect_room(
                min_x=0.0,
                max_x=self.room_size,
                min_z=0.0,
                max_z=self.room_size,
            )
            goal_pos_3d = np.array([self.goal_pos[0], 0.0, self.goal_pos[1]], dtype=np.float32)
            if self.goal_visible and not self.no_goal_state:
                self.goal_box = self.place_entity(
                    GoalMarker(color="red", size=self.goal_box_size),
                    pos=goal_pos_3d,
                    dir=0.0,
                )
            else:
                self.goal_box = None
            self.place_agent(
                pos=np.array([self.agent_start_pos[0], 0.0, self.agent_start_pos[1]], dtype=np.float32),
                dir=float(self.agent_start_dir),
            )

        def continuous_agent_pos(self):
            return np.array([self.agent.pos[0], self.agent.pos[2]], dtype=np.float32)

        def step(self, action):
            obs, _, terminated, truncated, info = super().step(action)
            if self.no_goal_state:
                reward = 0.0
                terminated = False
            else:
                dx, dy = self._goal_offsets()
                reached_goal = (abs(dx) < self.goal_threshold) and (abs(dy) < self.goal_threshold)
                reward = self.goal_reward if reached_goal else -self.reward_outside_penalty
                terminated = bool(terminated or reached_goal)
            return obs, reward, terminated, truncated, info

    return ConfigurableContinuousRoomEnv()


def _make_fourrooms_env(
    room_size,
    wall_gap,
    doorway_size,
    room_wall_textures,
    agent_start_pos,
    agent_start_dir,
    goal_pos,
    goal_visible,
    forward_step,
    turn_step,
    time_limit,
    reward_outside_penalty=0.0,
    goal_reward=1.0,
    goal_box_size=0.8,
    agent_radius=0.4,
    no_goal_state=False,
    headless=None,
    render_mode="rgb_array",
):
    _load_miniworld_package(headless=headless)
    entity_mod = importlib.import_module("miniworld.entity")
    miniworld_mod = importlib.import_module("miniworld.miniworld")
    params_mod = importlib.import_module("miniworld.params")

    Box = entity_mod.Box
    MiniWorldEnv = miniworld_mod.MiniWorldEnv
    DEFAULT_PARAMS = params_mod.DEFAULT_PARAMS

    class GoalMarker(Box):
        def __init__(self, color, size=0.8):
            super().__init__(color=color, size=size)
            self.radius = -1.0

    class ConfigurableFourRoomsEnv(MiniWorldEnv, utils.EzPickle):
        def __init__(self):
            self.room_size = float(room_size)
            self.wall_gap = float(wall_gap)
            self.doorway_size = float(doorway_size)
            self.room_wall_textures = tuple(room_wall_textures)
            self.agent_start_pos = tuple(float(v) for v in agent_start_pos)
            self.agent_start_dir = float(agent_start_dir)
            self.goal_pos = tuple(float(v) for v in goal_pos)
            self.goal_visible = bool(goal_visible)
            self.no_goal_state = bool(no_goal_state)
            self.reward_outside_penalty = float(reward_outside_penalty)
            self.goal_reward = float(goal_reward)
            self.forward_step = float(forward_step)
            self.turn_step = float(turn_step)
            self.goal_box_size = float(goal_box_size)
            self.agent_radius = float(agent_radius)
            # Kept as a goal-threshold term for compatibility with historical
            # experiments; MiniWorld's physical agent retains its native radius.
            self.goal_threshold = 0.5 * self.goal_box_size + self.agent_radius + 1.1 * self.forward_step

            params = DEFAULT_PARAMS.no_random()
            params.set("forward_step", self.forward_step)
            params.set("forward_drift", 0.0)
            params.set("turn_step", self.turn_step)

            MiniWorldEnv.__init__(
                self,
                params=params,
                max_episode_steps=int(time_limit),
                domain_rand=False,
                render_mode=render_mode,
            )
            utils.EzPickle.__init__(
                self,
                room_size=self.room_size,
                wall_gap=self.wall_gap,
                doorway_size=self.doorway_size,
                room_wall_textures=self.room_wall_textures,
                agent_start_pos=self.agent_start_pos,
                agent_start_dir=self.agent_start_dir,
                goal_pos=self.goal_pos,
                goal_visible=self.goal_visible,
                forward_step=self.forward_step,
                turn_step=self.turn_step,
                goal_box_size=self.goal_box_size,
                agent_radius=self.agent_radius,
                time_limit=int(time_limit),
            )
            self.action_space = gym.spaces.Discrete(self.actions.move_forward + 1)

        def _goal_offsets(self):
            return float(self.agent.pos[0] - self.goal_pos[0]), float(self.agent.pos[2] - self.goal_pos[1])

        def continuous_agent_pos(self):
            return np.array([self.agent.pos[0], self.agent.pos[2]], dtype=np.float32)

        def _gen_world(self):
            room = self.room_size
            gap = self.wall_gap
            door_margin = 0.5 * (room - self.doorway_size)

            room0 = self.add_rect_room(
                min_x=-(gap + room),
                max_x=-gap,
                min_z=gap,
                max_z=gap + room,
                floor_tex=self.room_wall_textures[0],
                wall_tex=self.room_wall_textures[0],
                ceil_tex=self.room_wall_textures[0],
            )
            room1 = self.add_rect_room(
                min_x=gap,
                max_x=gap + room,
                min_z=gap,
                max_z=gap + room,
                floor_tex=self.room_wall_textures[1],
                wall_tex=self.room_wall_textures[1],
                ceil_tex=self.room_wall_textures[1],
            )
            room2 = self.add_rect_room(
                min_x=gap,
                max_x=gap + room,
                min_z=-(gap + room),
                max_z=-gap,
                floor_tex=self.room_wall_textures[2],
                wall_tex=self.room_wall_textures[2],
                ceil_tex=self.room_wall_textures[2],
            )
            room3 = self.add_rect_room(
                min_x=-(gap + room),
                max_x=-gap,
                min_z=-(gap + room),
                max_z=-gap,
                floor_tex=self.room_wall_textures[3],
                wall_tex=self.room_wall_textures[3],
                ceil_tex=self.room_wall_textures[3],
            )

            self.connect_rooms(room0, room1, min_z=gap + door_margin, max_z=gap + room - door_margin, max_y=2.2)
            self.connect_rooms(room1, room2, min_x=gap + door_margin, max_x=gap + room - door_margin, max_y=2.2)
            self.connect_rooms(room2, room3, min_z=-(gap + room - door_margin), max_z=-(gap + door_margin), max_y=2.2)
            self.connect_rooms(room3, room0, min_x=-(gap + room - door_margin), max_x=-(gap + door_margin), max_y=2.2)

            goal_pos_3d = np.array([self.goal_pos[0], 0.0, self.goal_pos[1]], dtype=np.float32)
            if self.goal_visible and not self.no_goal_state:
                self.goal_box = self.place_entity(
                    GoalMarker(color="red", size=self.goal_box_size),
                    pos=goal_pos_3d,
                    dir=0.0,
                )
            else:
                self.goal_box = None
            self.place_agent(
                pos=np.array([self.agent_start_pos[0], 0.0, self.agent_start_pos[1]], dtype=np.float32),
                dir=float(self.agent_start_dir),
            )

        def step(self, action):
            obs, _, terminated, truncated, info = super().step(action)
            if self.no_goal_state:
                reward = 0.0
                terminated = False
            else:
                dx, dy = self._goal_offsets()
                reached_goal = (abs(dx) < self.goal_threshold) and (abs(dy) < self.goal_threshold)
                reward = self.goal_reward if reached_goal else -self.reward_outside_penalty
                terminated = bool(terminated or reached_goal)
            return obs, reward, terminated, truncated, info

    return ConfigurableFourRoomsEnv()


class MiniWorld(gym.Env):
    metadata = {}

    _STOCK_TASKS = {
        "oneroom": "MiniWorld-OneRoom-v0",
        "onerooms6": "MiniWorld-OneRoomS6-v0",
        "onerooms6fast": "MiniWorld-OneRoomS6Fast-v0",
        "fourrooms": "MiniWorld-FourRooms-v0",
    }
    _CUSTOM_TASKS = {
        "empty_room",
        "empty_room_hidden_goal",
        "fourrooms_discrete",
        "fourrooms_discrete_hidden_goal",
        "oneroom_binary",
        "oneroom_binary_hidden_goal",
        "onerooms6_binary",
        "onerooms6_binary_hidden_goal",
        "onerooms6fast_binary",
        "onerooms6fast_binary_hidden_goal",
        "fourrooms_binary",
        "fourrooms_binary_hidden_goal",
    }
    _DISCRETE_CUSTOM_TASKS = {
        "empty_room",
        "empty_room_hidden_goal",
        "fourrooms_discrete",
        "fourrooms_discrete_hidden_goal",
    }
    _CONTINUOUS_CUSTOM_TASKS = _CUSTOM_TASKS - _DISCRETE_CUSTOM_TASKS

    def __init__(
        self,
        task,
        action_repeat=1,
        size=(64, 64),
        seed=None,
        headless=None,
        time_limit=100,
        discrete_width=5,
        discrete_height=5,
        room_width=None,
        room_height=None,
        doorway_width=1,
        doorway_length=None,
        forward_step=None,
        turn_step=None,
        room_size=None,
        wall_gap=1.0,
        doorway_size=2.0,
        room_wall_textures=None,
        include_agent_pos=False,
        agent_start_pos=(0, 0),
        agent_start_dir=0,
        goal_pos=None,
        previous_goal_pos=None,
        goal_visible=True,
        continuous_agent_pos=False,
        random_start=False,
        no_goal_state=False,
        reward_outside_penalty=0.0,
        goal_reward=1.0,
        goal_box_size=0.8,
        agent_radius=0.4,
        render_mode="rgb_array",
    ):
        if int(action_repeat) != 1:
            raise AssertionError("MiniWorld uses action_repeat=1 in this setup.")

        task = str(task)
        if task not in self._STOCK_TASKS and task not in self._CUSTOM_TASKS:
            raise NotImplementedError(f"Unsupported MiniWorld task '{task}'.")

        self._task = task
        self._size = tuple(map(int, size))  # (H, W)
        self._rng = np.random.default_rng(seed)
        self._include_agent_pos = bool(include_agent_pos)
        self._discrete_width = int(discrete_width)
        self._discrete_height = int(discrete_height)
        self._room_width = None if room_width is None else int(room_width)
        self._room_height = None if room_height is None else int(room_height)
        self._doorway_width = int(doorway_width)
        self._doorway_length = None if doorway_length is None else float(doorway_length)
        coord_dtype = float if task in self._CONTINUOUS_CUSTOM_TASKS else int
        default_start = (0.0, 0.0) if coord_dtype is float else (0, 0)
        self._agent_start_pos = _normalize_xy(agent_start_pos, "agent_start_pos", dtype=coord_dtype) or default_start
        self._agent_start_dir = int(agent_start_dir)
        default_goal = (
            (float(self._discrete_width - 1), float(self._discrete_height - 1))
            if coord_dtype is float
            else (self._discrete_width - 1, self._discrete_height - 1)
        )
        self._goal_pos = _normalize_xy(goal_pos, "goal_pos", dtype=coord_dtype) or default_goal
        self._previous_goal_pos = _normalize_xy(
            previous_goal_pos, "previous_goal_pos", dtype=coord_dtype
        )
        self._goal_visible = bool(goal_visible)
        if task in {
            "empty_room_hidden_goal",
            "fourrooms_discrete_hidden_goal",
            "oneroom_binary_hidden_goal",
            "onerooms6_binary_hidden_goal",
            "onerooms6fast_binary_hidden_goal",
            "fourrooms_binary_hidden_goal",
        }:
            self._goal_visible = False
        self._no_goal_state = bool(no_goal_state)
        self._continuous_agent_pos = bool(continuous_agent_pos)
        self._random_start = bool(random_start)
        if self._previous_goal_pos is not None and task not in self._CUSTOM_TASKS:
            raise ValueError("previous_goal_pos is supported only for custom MiniWorld tasks.")
        if self._previous_goal_pos is not None and not self._random_start:
            raise ValueError("previous_goal_pos requires random_start=true.")
        self._reward_outside_penalty = float(reward_outside_penalty)
        self._goal_reward = float(goal_reward)
        self._goal_box_size = float(goal_box_size)
        self._agent_radius = float(agent_radius)
        if self._goal_box_size <= 0.0:
            raise ValueError(f"goal_box_size must be positive, got {self._goal_box_size}.")
        if self._agent_radius < 0.0:
            raise ValueError(f"agent_radius must be non-negative, got {self._agent_radius}.")
        self._headless = headless
        self._render_mode = str(render_mode)
        self._time_limit = int(time_limit)
        self._forward_step = None if forward_step is None else float(forward_step)
        self._turn_step = None if turn_step is None else float(turn_step)
        self._room_size = None if room_size is None else float(room_size)
        self._wall_gap = float(wall_gap)
        self._doorway_size = float(doorway_size)
        self._room_wall_textures = _normalize_room_wall_textures(room_wall_textures)
        if self._doorway_length is not None and self._doorway_length <= 0.0:
            raise ValueError(f"doorway_length must be positive, got {self._doorway_length}.")
        self._validate_custom_positions()

        if task in self._STOCK_TASKS:
            _load_miniworld_package(headless=headless)  # noqa: F841  # Ensures env registration.
            self._env = gym.make(self._STOCK_TASKS[task], render_mode=self._render_mode)
        elif task in {"empty_room", "empty_room_hidden_goal"}:
            self._forward_step = 1.0 if self._forward_step is None else self._forward_step
            self._turn_step = 90.0 if self._turn_step is None else self._turn_step
            self._env = _make_empty_room_env(
                discrete_width=self._discrete_width,
                discrete_height=self._discrete_height,
                agent_start_pos=self._agent_start_pos,
                agent_start_dir=self._agent_start_dir,
                goal_pos=self._goal_pos,
                goal_visible=self._goal_visible,
                forward_step=self._forward_step,
                turn_step=self._turn_step,
                time_limit=self._time_limit,
                reward_outside_penalty=self._reward_outside_penalty,
                goal_reward=self._goal_reward,
                no_goal_state=self._no_goal_state,
                headless=self._headless,
                render_mode=self._render_mode,
            )
        elif task in {"fourrooms_discrete", "fourrooms_discrete_hidden_goal"}:
            room_width = 3 if self._room_width is None else self._room_width
            room_height = 3 if self._room_height is None else self._room_height
            self._forward_step = 1.0 if self._forward_step is None else self._forward_step
            self._turn_step = 90.0 if self._turn_step is None else self._turn_step
            room_wall_textures = (
                ("concrete",) * 4 if self._room_wall_textures is None else self._room_wall_textures
            )
            doorway_length = (
                max(1.0, self._forward_step) if self._doorway_length is None else self._doorway_length
            )
            self._discrete_width = 2 * room_width
            self._discrete_height = 2 * room_height
            if goal_pos is None:
                self._goal_pos = (self._discrete_width - 1, 0)
            if agent_start_pos == (0, 0):
                self._agent_start_pos = (0, self._discrete_height - 1)
            self._env = _make_discrete_fourrooms_env(
                room_width=room_width,
                room_height=room_height,
                doorway_width=self._doorway_width,
                doorway_length=doorway_length,
                room_wall_textures=room_wall_textures,
                agent_start_pos=self._agent_start_pos,
                agent_start_dir=self._agent_start_dir,
                goal_pos=self._goal_pos,
                goal_visible=self._goal_visible,
                forward_step=self._forward_step,
                turn_step=self._turn_step,
                time_limit=self._time_limit,
                reward_outside_penalty=self._reward_outside_penalty,
                goal_reward=self._goal_reward,
                no_goal_state=self._no_goal_state,
                headless=self._headless,
                render_mode=self._render_mode,
            )
        elif task in {"fourrooms_binary", "fourrooms_binary_hidden_goal"}:
            room_size = 6.0 if self._room_size is None else self._room_size
            if goal_pos is None:
                self._goal_pos = (room_size, -room_size)
            if agent_start_pos == (0, 0):
                self._agent_start_pos = (-room_size, room_size)
            self._forward_step = 0.15 if self._forward_step is None else self._forward_step
            self._turn_step = 15.0 if self._turn_step is None else self._turn_step
            room_wall_textures = (
                ("concrete",) * 4 if self._room_wall_textures is None else self._room_wall_textures
            )
            self._env = _make_fourrooms_env(
                room_size=room_size,
                wall_gap=self._wall_gap,
                doorway_size=self._doorway_size,
                room_wall_textures=room_wall_textures,
                agent_start_pos=self._agent_start_pos,
                agent_start_dir=_dir_from_quarter_turns(self._agent_start_dir),
                goal_pos=self._goal_pos,
                goal_visible=self._goal_visible,
                forward_step=self._forward_step,
                turn_step=self._turn_step,
                time_limit=self._time_limit,
                reward_outside_penalty=self._reward_outside_penalty,
                goal_reward=self._goal_reward,
                goal_box_size=self._goal_box_size,
                agent_radius=self._agent_radius,
                no_goal_state=self._no_goal_state,
                headless=self._headless,
                render_mode=self._render_mode,
            )
        else:
            room_size = (
                10.0 if task in {"oneroom_binary", "oneroom_binary_hidden_goal"} else 6.0
            ) if self._room_size is None else self._room_size
            if goal_pos is None:
                corner = room_size - 1.0
                self._goal_pos = (corner, corner)
            if agent_start_pos == (0, 0):
                self._agent_start_pos = (1.0, 1.0)
            if task in {"onerooms6fast_binary", "onerooms6fast_binary_hidden_goal"}:
                self._forward_step = 0.7 if self._forward_step is None else self._forward_step
                self._turn_step = 45.0 if self._turn_step is None else self._turn_step
            elif task in {
                "oneroom_binary",
                "oneroom_binary_hidden_goal",
                "onerooms6_binary",
                "onerooms6_binary_hidden_goal",
            }:
                self._forward_step = 0.15 if self._forward_step is None else self._forward_step
                self._turn_step = 15.0 if self._turn_step is None else self._turn_step
            self._env = _make_continuous_room_env(
                room_size=room_size,
                agent_start_pos=self._agent_start_pos,
                agent_start_dir=_dir_from_quarter_turns(self._agent_start_dir),
                goal_pos=self._goal_pos,
                goal_visible=self._goal_visible,
                forward_step=self._forward_step,
                turn_step=self._turn_step,
                time_limit=self._time_limit,
                reward_outside_penalty=self._reward_outside_penalty,
                goal_reward=self._goal_reward,
                goal_box_size=self._goal_box_size,
                agent_radius=self._agent_radius,
                no_goal_state=self._no_goal_state,
                headless=self._headless,
                render_mode=self._render_mode,
            )
        self.reward_range = (0.0, 0.0) if self._no_goal_state else (
            (-self._reward_outside_penalty, self._goal_reward) if task in self._CUSTOM_TASKS else (0.0, 1.0)
        )

    def _validate_custom_positions(self):
        if self._task in {"fourrooms_discrete", "fourrooms_discrete_hidden_goal"}:
            room_width = 3 if self._room_width is None else self._room_width
            room_height = 3 if self._room_height is None else self._room_height
            full_width = 2 * room_width
            full_height = 2 * room_height
            positions = {"agent_start_pos": self._agent_start_pos}
            if not self._no_goal_state:
                positions["goal_pos"] = self._goal_pos
            if self._previous_goal_pos is not None:
                positions["previous_goal_pos"] = self._previous_goal_pos
            for name, pos in positions.items():
                if not (0 <= pos[0] < full_width and 0 <= pos[1] < full_height):
                    raise ValueError(
                        f"{name}={pos} is outside the discrete MiniWorld FourRooms grid "
                        f"{full_width}x{full_height}."
                    )
            return
        if self._task in {
            "oneroom_binary",
            "oneroom_binary_hidden_goal",
            "onerooms6_binary",
            "onerooms6_binary_hidden_goal",
            "onerooms6fast_binary",
            "onerooms6fast_binary_hidden_goal",
            "fourrooms_binary",
            "fourrooms_binary_hidden_goal",
        }:
            if self._task in {"oneroom_binary", "oneroom_binary_hidden_goal"}:
                room_size = 10.0 if self._room_size is None else self._room_size
                min_coord = 0.0
                max_coord = room_size
            elif self._task in {
                "onerooms6_binary",
                "onerooms6_binary_hidden_goal",
                "onerooms6fast_binary",
                "onerooms6fast_binary_hidden_goal",
            }:
                room_size = 6.0 if self._room_size is None else self._room_size
                min_coord = 0.0
                max_coord = room_size
            else:
                room_size = 6.0 if self._room_size is None else self._room_size
                extent = self._wall_gap + room_size
                min_coord = -extent
                max_coord = extent
            positions = {"agent_start_pos": self._agent_start_pos}
            if not self._no_goal_state:
                positions["goal_pos"] = self._goal_pos
            if self._previous_goal_pos is not None:
                positions["previous_goal_pos"] = self._previous_goal_pos
            for name, pos in positions.items():
                if not (min_coord <= float(pos[0]) <= max_coord and min_coord <= float(pos[1]) <= max_coord):
                    raise ValueError(
                        f"{name}={pos} is outside the continuous MiniWorld room "
                        f"with size {room_size}."
                    )
            return
        positions = {"agent_start_pos": self._agent_start_pos}
        if not self._no_goal_state:
            positions["goal_pos"] = self._goal_pos
        if self._previous_goal_pos is not None:
            positions["previous_goal_pos"] = self._previous_goal_pos
        for name, pos in positions.items():
            if not (0 <= pos[0] < self._discrete_width and 0 <= pos[1] < self._discrete_height):
                raise ValueError(
                    f"{name}={pos} is outside the discrete MiniWorld grid "
                    f"{self._discrete_width}x{self._discrete_height}."
                )

    @property
    def observation_space(self):
        spaces = {
            "image": gym.spaces.Box(0, 255, (*self._size, 3), np.uint8),
            "is_first": gym.spaces.Box(0, 1, (), bool),
            "is_last": gym.spaces.Box(0, 1, (), bool),
            "is_terminal": gym.spaces.Box(0, 1, (), bool),
            "log_success": gym.spaces.Box(0.0, 1.0, (), np.float32),
        }
        if self._include_agent_pos:
            if self._continuous_agent_pos:
                if self._task in {"oneroom_binary", "oneroom_binary_hidden_goal"}:
                    room_size = 10.0 if self._room_size is None else self._room_size
                    low = np.array([0.0, 0.0], dtype=np.float32)
                    high = np.array([room_size, room_size], dtype=np.float32)
                elif self._task in {
                    "onerooms6_binary",
                    "onerooms6_binary_hidden_goal",
                    "onerooms6fast_binary",
                    "onerooms6fast_binary_hidden_goal",
                }:
                    room_size = 6.0 if self._room_size is None else self._room_size
                    low = np.array([0.0, 0.0], dtype=np.float32)
                    high = np.array([room_size, room_size], dtype=np.float32)
                else:
                    room_size = 6.0 if self._room_size is None else self._room_size
                    extent = self._wall_gap + room_size
                    low = np.array([-extent, -extent], dtype=np.float32)
                    high = np.array([extent, extent], dtype=np.float32)
                spaces["agent_pos"] = gym.spaces.Box(
                    low=low,
                    high=high,
                    dtype=np.float32,
                )
            else:
                spaces["agent_pos"] = gym.spaces.Box(
                    low=np.array([0, 0], dtype=np.int32),
                    high=np.array([self._discrete_width - 1, self._discrete_height - 1], dtype=np.int32),
                    dtype=np.int32,
                )
        return gym.spaces.Dict(spaces)

    @property
    def action_space(self):
        return self._env.action_space

    def step(self, action):
        obs, reward, terminated, truncated, _ = self._env.step(int(action))
        if self._no_goal_state:
            reward = 0.0
            terminated = False
            is_last = bool(truncated)
            success = 0.0
        else:
            is_last = bool(terminated or truncated)
            success = float(terminated and reward > 0.0)
        return self._obs(obs, is_last=is_last, is_terminal=terminated, success=success), reward, is_last, {}

    def reset(self):
        if self._random_start and self._task in self._CUSTOM_TASKS:
            self._set_random_start_pos()
        reset_seed = int(self._rng.integers(0, 2**31 - 1))
        obs, _ = self._env.reset(seed=reset_seed)
        return self._obs(obs, is_first=True, is_last=False, is_terminal=False, success=0.0)

    def close(self):
        self._env.close()

    def render(self):
        return self._env.render()

    @property
    def unwrapped(self):
        return self._env.unwrapped

    def debug_top_view(
        self,
        show_goal=True,
        show_goal_threshold=True,
        show_goal_threshold_fill=True,
        show_goal_threshold_frame=True,
        agent_color=None,
        high_resolution=False,
    ):
        if not hasattr(self._env.unwrapped, "render_top_view"):
            raise RuntimeError(f"MiniWorld task '{self._task}' does not support top-view rendering.")
        env = self._env.unwrapped
        frame_buffer = getattr(env, "vis_fb", None) if high_resolution else None
        render_kwargs = {"render_agent": True, "return_scale": True}
        if frame_buffer is not None:
            render_kwargs["frame_buffer"] = frame_buffer
        top_view, scale = env.render_top_view(**render_kwargs)
        agent_mask = None
        if agent_color is not None:
            background_kwargs = {"render_agent": False}
            if frame_buffer is not None:
                background_kwargs["frame_buffer"] = frame_buffer
            top_view_without_agent = env.render_top_view(**background_kwargs)
            agent_mask = np.any(
                np.asarray(top_view, dtype=np.uint8)
                != np.asarray(top_view_without_agent, dtype=np.uint8),
                axis=-1,
            )
        image = Image.fromarray(np.asarray(top_view, dtype=np.uint8))
        if self._task not in self._CUSTOM_TASKS:
            return self._recolor_top_view_agent(image, agent_mask, agent_color)

        draw = ImageDraw.Draw(image, "RGBA")

        def world_to_px(x_world, z_world):
            x_px = x_world * scale["x_scale"] + scale["x_offset"]
            z_px = z_world * scale["z_scale"] + scale["z_offset"]
            return float(x_px), float(z_px)

        if self._task in self._DISCRETE_CUSTOM_TASKS:
            half_step = 0.5 * env.forward_step

            # Draw the discretization grid over the room.
            for x_idx in range(env.discrete_width):
                for y_idx in range(env.discrete_height):
                    center = env._cell_center((x_idx, y_idx))
                    x0, y0 = world_to_px(center[0] - half_step, center[2] - half_step)
                    x1, y1 = world_to_px(center[0] + half_step, center[2] + half_step)
                    draw.rectangle([x0, y0, x1, y1], outline=(255, 255, 255, 90), width=1)

            if show_goal and not self._no_goal_state:
                goal_center = env._cell_center(env.goal_pos)
                x0, y0 = world_to_px(goal_center[0] - half_step, goal_center[2] - half_step)
                x1, y1 = world_to_px(goal_center[0] + half_step, goal_center[2] + half_step)
                draw.rectangle([x0, y0, x1, y1], outline=(0, 255, 0, 255), width=3)
            return self._recolor_top_view_agent(image, agent_mask, agent_color)

        if self._task in self._CONTINUOUS_CUSTOM_TASKS:
            if show_goal and not self._no_goal_state:
                goal_x, goal_y = world_to_px(env.goal_pos[0], env.goal_pos[1])
                if show_goal_threshold:
                    threshold_x = env.goal_threshold * scale["x_scale"]
                    threshold_y = env.goal_threshold * scale["z_scale"]
                    bounds = [
                        goal_x - threshold_x,
                        goal_y - threshold_y,
                        goal_x + threshold_x,
                        goal_y + threshold_y,
                    ]
                    frame_width = 3
                    if show_goal_threshold_fill:
                        # Match the area that remains visible inside the normal
                        # frame instead of filling the frame's outer footprint.
                        fill_inset = min(float(frame_width), float(threshold_x), float(threshold_y))
                        fill_bounds = [
                            bounds[0] + fill_inset,
                            bounds[1] + fill_inset,
                            bounds[2] - fill_inset,
                            bounds[3] - fill_inset,
                        ]
                        draw.rectangle(
                            fill_bounds,
                            fill=(0, 255, 0, 90),
                        )
                    if show_goal_threshold_frame:
                        draw.rectangle(
                            bounds,
                            outline=(0, 255, 0, 255),
                            width=frame_width,
                        )
        return self._recolor_top_view_agent(image, agent_mask, agent_color)

    @staticmethod
    def _recolor_top_view_agent(image, agent_mask, agent_color):
        if agent_mask is None or agent_color is None:
            return image
        pixels = np.asarray(image, dtype=np.uint8).copy()
        pixels[agent_mask] = ImageColor.getrgb(str(agent_color))
        return Image.fromarray(pixels)

    def _discrete_agent_pos(self):
        if hasattr(self._env.unwrapped, "discrete_agent_pos"):
            return np.asarray(self._env.unwrapped.discrete_agent_pos(), dtype=np.int32)
        raise RuntimeError(f"MiniWorld task '{self._task}' does not expose discrete agent coordinates.")

    def _continuous_agent_position(self):
        if hasattr(self._env.unwrapped, "continuous_agent_pos"):
            return np.asarray(self._env.unwrapped.continuous_agent_pos(), dtype=np.float32)
        raise RuntimeError(f"MiniWorld task '{self._task}' does not expose continuous agent coordinates.")

    def _set_random_start_pos(self):
        sampled = (
            self._sample_random_continuous_start()
            if self._task in self._CONTINUOUS_CUSTOM_TASKS
            else self._sample_random_discrete_start()
        )
        self._env.unwrapped.agent_start_pos = sampled
        sampled_dir = int(self._rng.integers(4))
        self._agent_start_dir = sampled_dir
        if self._task in self._CONTINUOUS_CUSTOM_TASKS:
            self._env.unwrapped.agent_start_dir = _dir_from_quarter_turns(sampled_dir)
        else:
            self._env.unwrapped.agent_start_dir = sampled_dir

    def _sample_random_discrete_start(self):
        if self._task in {"fourrooms_discrete", "fourrooms_discrete_hidden_goal"}:
            width = self._discrete_width
            height = self._discrete_height
        else:
            width = self._discrete_width
            height = self._discrete_height
        excluded = set()
        if not self._no_goal_state:
            excluded.add(tuple(int(v) for v in self._goal_pos))
        if self._previous_goal_pos is not None:
            excluded.add(tuple(int(v) for v in self._previous_goal_pos))
        candidates = [(x, y) for x in range(width) for y in range(height) if (x, y) not in excluded]
        if not candidates:
            raise RuntimeError(f"No valid random start positions for MiniWorld task '{self._task}'.")
        return candidates[int(self._rng.integers(len(candidates)))]

    def _sample_random_continuous_start(self):
        clearance = max(0.5, 1.1 * float(self._forward_step))
        excluded_goals = []
        if not self._no_goal_state:
            excluded_goals.append(tuple(map(float, self._goal_pos)))
        if self._previous_goal_pos is not None:
            previous_goal = tuple(map(float, self._previous_goal_pos))
            if previous_goal not in excluded_goals:
                excluded_goals.append(previous_goal)
        goal_threshold = 0.5 * self._goal_box_size + self._agent_radius + 1.1 * float(self._forward_step)

        def _far_from_goals(pos):
            return all(
                not (abs(pos[0] - goal_x) < goal_threshold and abs(pos[1] - goal_y) < goal_threshold)
                for goal_x, goal_y in excluded_goals
            )

        for _ in range(256):
            if self._task in {"fourrooms_binary", "fourrooms_binary_hidden_goal"}:
                room_size = 6.0 if self._room_size is None else self._room_size
                gap = self._wall_gap
                rooms = (
                    (-(gap + room_size) + clearance, -gap - clearance, gap + clearance, gap + room_size - clearance),
                    (gap + clearance, gap + room_size - clearance, gap + clearance, gap + room_size - clearance),
                    (gap + clearance, gap + room_size - clearance, -(gap + room_size) + clearance, -gap - clearance),
                    (-(gap + room_size) + clearance, -gap - clearance, -(gap + room_size) + clearance, -gap - clearance),
                )
                x0, x1, z0, z1 = rooms[int(self._rng.integers(len(rooms)))]
                pos = (float(self._rng.uniform(x0, x1)), float(self._rng.uniform(z0, z1)))
            else:
                room_size = 10.0 if self._task in {"oneroom_binary", "oneroom_binary_hidden_goal"} else 6.0
                low = clearance
                high = room_size - clearance
                pos = (float(self._rng.uniform(low, high)), float(self._rng.uniform(low, high)))
            if _far_from_goals(pos):
                return pos
        raise RuntimeError(f"Failed to sample a valid random start for MiniWorld task '{self._task}'.")

    def _obs(self, image, is_first=False, is_last=False, is_terminal=False, success=0.0):
        image = np.asarray(image, dtype=np.uint8)
        if image.shape[:2] != self._size:
            height, width = self._size
            image = Image.fromarray(image).resize((width, height), Image.BILINEAR)
            image = np.asarray(image, dtype=np.uint8)
        obs = {
            "image": image,
            "is_first": is_first,
            "is_last": is_last,
            "is_terminal": is_terminal,
            "log_success": np.float32(success),
        }
        if self._include_agent_pos:
            obs["agent_pos"] = (
                self._continuous_agent_position() if self._continuous_agent_pos else self._discrete_agent_pos()
            )
        return obs


def main():
    parser = argparse.ArgumentParser(description="Preview a random rollout in the MiniWorld Dreamer env.")
    parser.add_argument(
        "--task",
        default="fourrooms_binary",
        choices=sorted(set(MiniWorld._STOCK_TASKS) | MiniWorld._CUSTOM_TASKS),
            # "oneroom_binary",
            # "oneroom_binary_hidden_goal",
            # "onerooms6_binary",
            # "onerooms6_binary_hidden_goal",
            # "onerooms6fast_binary",
            # "onerooms6fast_binary_hidden_goal",
            # "fourrooms_binary",
            # "fourrooms_binary_hidden_goal",
    )

    parser.add_argument("--image-height", type=int, default=480, help="Rendered output height in pixels.")
    parser.add_argument("--image-width", type=int, default=640, help="Rendered output width in pixels.")
    parser.add_argument("--episode-length", type=int, default=1000, help="Number of random actions to execute.")
    parser.add_argument("--fps", type=int, default=12, help="Animation speed when saving a GIF.")
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--render-mode",
        choices=("rgb_array", "human"),
        default="human",
        help="Use `human` to open a live MiniWorld window while the script runs.",
    )
    parser.add_argument("--output", type=str, default="gifs/miniworld_episode.gif")
    parser.add_argument("--room-size", type=float, default=3, help="Continuous custom task room size.")
    parser.add_argument("--discrete-width", type=int, default=3) # only influences discretized tasks
    parser.add_argument("--discrete-height", type=int, default=3) # only influences discretized tasks
    parser.add_argument("--room-width", type=int, default=None, help="Discrete FourRooms only: room width in cells.")
    parser.add_argument("--room-height", type=int, default=None, help="Discrete FourRooms only: room height in cells.")
    parser.add_argument("--doorway-width", type=int, default=1, help="Discrete FourRooms only: doorway width in cells.")
    parser.add_argument("--doorway-length", type=float, default=None, help="Discrete FourRooms only: doorway length / corridor depth between opposite rooms.",)
    parser.add_argument("--forward-step",type=float,default=0.15,help="Agent forward step size. If omitted, each task uses its built-in default.",)
    parser.add_argument("--turn-step", type=float, default=15.0, help="Agent turn step in degrees. If omitted, each task uses its built-in default.",)
    parser.add_argument("--wall-gap", type=float, default=0.5, help="FourRooms only: half-gap around the center walls.")
    parser.add_argument("--doorway-size", type=float, default=1.25, help="FourRooms only: doorway width.")
    parser.add_argument("--goal-box-size", type=float, default=0.2, help="Continuous binary tasks: visual goal marker size and reward threshold term.")
    parser.add_argument("--agent-radius", type=float, default=0.1, help="Continuous binary tasks: agent radius term used in the reward threshold.")
    parser.add_argument("--view", choices=("egocentric", "top"), default="egocentric", help="Render the normal agent view or a debug top view with the discrete grid overlay.",)
    parser.add_argument("--room-wall-textures",
        nargs=4,
        default=["brick_wall", "rock", "concrete", "wood_planks"],
        metavar=("TOP_LEFT", "TOP_RIGHT", "BOTTOM_RIGHT", "BOTTOM_LEFT"),
        help="FourRooms only: wall textures for the 4 rooms in top-left, top-right, bottom-right, bottom-left order.",
    )
    parser.add_argument("--agent-start-x", type=float, default=-2)
    parser.add_argument("--agent-start-y", type=float, default=2)
    parser.add_argument("--agent-start-dir", type=int, default=3)
    parser.add_argument("--goal-x", type=float, default=-3)
    parser.add_argument("--goal-y", type=float, default=3)
    parser.add_argument("--include-agent-pos", action="store_true")
    parser.add_argument("--continuous-agent-pos", action="store_true")
    parser.add_argument("--random-start", action="store_true", help="Sample a random valid agent start on each reset instead of using --agent-start-x/--agent-start-y.",)
    parser.add_argument("--hide-goal", action="store_true", help="Use the hidden-goal empty-room variant for the custom MiniWorld task.",)
    args = parser.parse_args()

    if args.render_mode == "human" and args.headless:
        raise ValueError("`--render-mode human` cannot be combined with `--headless`.")

    goal_pos = None
    if args.goal_x is not None or args.goal_y is not None:
        if args.goal_x is None or args.goal_y is None:
            raise ValueError("Specify both --goal-x and --goal-y, or neither.")
        goal_pos = (args.goal_x, args.goal_y)

    task = args.task
    if args.hide_goal:
        hidden_goal_tasks = {
            "empty_room": "empty_room_hidden_goal",
            "fourrooms_discrete": "fourrooms_discrete_hidden_goal",
            "oneroom_binary": "oneroom_binary_hidden_goal",
            "onerooms6_binary": "onerooms6_binary_hidden_goal",
            "onerooms6fast_binary": "onerooms6fast_binary_hidden_goal",
            "fourrooms_binary": "fourrooms_binary_hidden_goal",
        }
        task = hidden_goal_tasks.get(task, task)

    show_goal_in_top_view = not args.hide_goal

    env_render_mode = "rgb_array" if args.render_mode == "human" and args.view == "top" else args.render_mode

    env = MiniWorld(
        task=task,
        action_repeat=1,
        size=(args.image_height, args.image_width),
        seed=args.seed,
        headless=args.headless,
        time_limit=args.episode_length,
        discrete_width=args.discrete_width,
        discrete_height=args.discrete_height,
        room_width=args.room_width,
        room_height=args.room_height,
        doorway_width=args.doorway_width,
        doorway_length=args.doorway_length,
        forward_step=args.forward_step,
        turn_step=args.turn_step,
        room_size=args.room_size,
        wall_gap=args.wall_gap,
        doorway_size=args.doorway_size,
        room_wall_textures=args.room_wall_textures,
        include_agent_pos=args.include_agent_pos,
        continuous_agent_pos=args.continuous_agent_pos,
        random_start=args.random_start,
        agent_start_pos=(args.agent_start_x, args.agent_start_y),
        agent_start_dir=args.agent_start_dir,
        goal_pos=goal_pos,
        goal_visible=not args.hide_goal,
        goal_box_size=args.goal_box_size,
        agent_radius=args.agent_radius,
        render_mode=env_render_mode,
    )
    try:
        obs = env.reset()
        print(f"task={task}")
        print(f"image_shape={obs['image'].shape}")
        print(f"action_space_n={env.action_space.n}")
        if "agent_pos" in obs:
            print(f"agent_pos={obs['agent_pos'].tolist()}")
        if hasattr(env.unwrapped, "goal_threshold"):
            print(
                "goal_box_size="
                f"{env.unwrapped.goal_box_size}, agent_radius={env.unwrapped.agent_radius}, "
                f"goal_threshold={env.unwrapped.goal_threshold}"
            )

        save_gif = args.render_mode != "human"
        rng = np.random.default_rng(args.seed)
        if args.render_mode == "human":
            from pyglet.window import key

            if args.view == "top":
                import pyglet

                top_frame = _fit_frame_to_bounds(
                    env.debug_top_view(show_goal=show_goal_in_top_view),
                    args.image_width,
                    args.image_height,
                )
                window = pyglet.window.Window(
                    width=int(top_frame.shape[1]),
                    height=int(top_frame.shape[0]),
                    caption=f"MiniWorld Top View: {task}",
                    resizable=False,
                )

                def draw_top_frame(frame):
                    frame = _fit_frame_to_bounds(frame, window.width, window.height)
                    height, width = frame.shape[:2]
                    image = pyglet.image.ImageData(width, height, "RGB", frame.tobytes(), pitch=-(width * 3))
                    window.switch_to()
                    window.dispatch_events()
                    window.clear()
                    image.blit(0, 0)
                    window.flip()

                draw_top_frame(top_frame)
            else:
                env.render()
                window = getattr(env.unwrapped, "window", None)
                if window is None:
                    raise RuntimeError("MiniWorld did not create a human-render window.")

            key_handler = key.KeyStateHandler()
            window.push_handlers(key_handler)
            actions = env.unwrapped.actions
            key_to_action = {
                key.UP: _maybe_get_action(actions, env.action_space.n, "move_forward"),
                key.W: _maybe_get_action(actions, env.action_space.n, "move_forward"),
                key.DOWN: _maybe_get_action(actions, env.action_space.n, "move_back"),
                key.S: _maybe_get_action(actions, env.action_space.n, "move_back"),
                key.LEFT: _maybe_get_action(actions, env.action_space.n, "turn_left"),
                key.A: _maybe_get_action(actions, env.action_space.n, "turn_left"),
                key.RIGHT: _maybe_get_action(actions, env.action_space.n, "turn_right"),
                key.D: _maybe_get_action(actions, env.action_space.n, "turn_right"),
            }
            key_to_action = {k: v for k, v in key_to_action.items() if v is not None}
            if not key_to_action:
                raise RuntimeError("No keyboard-controllable MiniWorld actions are available for this task.")

            print("controls: W/Up=forward, A/Left=turn left, D/Right=turn right, S/Down=back if supported, Esc=quit")
            frames = None
        elif args.view == "top":
            frames = [env.debug_top_view(show_goal=show_goal_in_top_view)]
        else:
            frames = [Image.fromarray(obs["image"])]
        returns = 0.0
        steps = 0
        done = False

        if args.render_mode == "human":
            frame_sleep = 1.0 / max(args.fps, 1)
            while steps < args.episode_length and not done:
                if getattr(window, "has_exit", False):
                    print("window_closed=True")
                    break

                window.dispatch_events()

                if key_handler[key.ESCAPE]:
                    print("user_exit=True")
                    break

                action = None
                for key_code in (key.UP, key.W, key.DOWN, key.S, key.LEFT, key.A, key.RIGHT, key.D):
                    if key_handler[key_code] and key_code in key_to_action:
                        action = key_to_action[key_code]
                        break

                if action is None:
                    if args.view == "top":
                        draw_top_frame(env.debug_top_view(show_goal=show_goal_in_top_view))
                    else:
                        env.render()
                    time.sleep(frame_sleep)
                    continue

                obs, reward, done, _ = env.step(action)
                if args.view == "top":
                    draw_top_frame(env.debug_top_view(show_goal=show_goal_in_top_view))
                else:
                    env.render()
                returns += reward
                steps += 1
                time.sleep(frame_sleep)
        else:
            for _ in range(args.episode_length):
                action = int(rng.integers(env.action_space.n))
                obs, reward, done, _ = env.step(action)
                if args.view == "top":
                    frames.append(env.debug_top_view(show_goal=show_goal_in_top_view))
                else:
                    frames.append(Image.fromarray(obs["image"]))
                returns += reward
                steps += 1
                if done:
                    break

        print(f"steps={steps}")
        print(f"return={returns:.3f}")
        print(f"terminated={done}")
        if "agent_pos" in obs:
            print(f"final_agent_pos={obs['agent_pos'].tolist()}")

        if save_gif:
            output_path = pathlib.Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            duration = int(round(1000 / max(args.fps, 1)))
            frames[0].save(output_path, save_all=True, append_images=frames[1:], duration=duration, loop=0)
            print(f"saved_gif={output_path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()

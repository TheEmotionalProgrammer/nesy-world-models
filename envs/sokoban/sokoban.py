import argparse
from collections import deque
import importlib
import pathlib
import sys
import threading
import time

import gymnasium as gym
import numpy as np
from PIL import Image


def _load_gym_sokoban_package():
    # Prefer vendored `gym-sokoban` in this repository if present.
    # Running `python envs/sokoban/sokoban.py` would otherwise shadow the
    # package with this file's directory on sys.path.
    this_file = pathlib.Path(__file__).resolve()
    script_dir = str(this_file.parent)
    repo_root = this_file.parents[2]
    vendored_candidates = (
        repo_root / "gym-sokoban",
        repo_root / "third_party" / "gym-sokoban",
    )
    vendored_root = next(
        (str(path) for path in vendored_candidates if (path / "gym_sokoban" / "__init__.py").is_file()),
        None,
    )

    removed_script_dir = False
    inserted_vendored_root = False
    if sys.path and sys.path[0] == script_dir:
        sys.path.pop(0)
        removed_script_dir = True
    if vendored_root and vendored_root not in sys.path:
        sys.path.insert(0, vendored_root)
        inserted_vendored_root = True
    try:
        return importlib.import_module("gym_sokoban")
    finally:
        if inserted_vendored_root:
            sys.path.remove(vendored_root)
        if removed_script_dir:
            sys.path.insert(0, script_dir)


gym_sokoban = _load_gym_sokoban_package()  # noqa: F841  # Ensure envs register on import.

_ROOM_UTILS_ACTION_LOCK = threading.Lock()


def _normalize_pos(pos, name):
    if pos is None:
        return None
    if len(pos) != 2:
        raise ValueError(f"{name} must contain exactly 2 integers, got {pos}.")
    return tuple(int(v) for v in pos)


def _normalize_pos_list(positions, name):
    if positions is None:
        return None
    return tuple(_normalize_pos(pos, f"{name}[{idx}]") for idx, pos in enumerate(positions))


def _parse_pos(text):
    x_str, y_str = text.split(",")
    return (int(x_str), int(y_str))


def _parse_pos_list(text):
    if not text:
        return ()
    return tuple(_parse_pos(chunk.strip()) for chunk in text.split(";") if chunk.strip())


def _make_custom_env(
    room_size,
    player_pos,
    box_positions,
    goal_positions,
    max_steps,
    allow_pull=False,
    random_box_start=False,
    random_start=False,
):
    if allow_pull:
        sokoban_env_mod = importlib.import_module("gym_sokoban.envs.sokoban_env_pull")
        SokobanEnvBase = sokoban_env_mod.PushAndPullSokobanEnv
    else:
        sokoban_env_mod = importlib.import_module("gym_sokoban.envs.sokoban_env")
        SokobanEnvBase = sokoban_env_mod.SokobanEnv

    class CustomSokobanEnv(SokobanEnvBase):
        def __init__(self):
            self._custom_room_size = tuple(int(v) for v in room_size)
            self._custom_player_pos = tuple(int(v) for v in player_pos)
            self._custom_box_positions = tuple(tuple(int(v) for v in pos) for pos in box_positions)
            self._custom_goal_positions = tuple(tuple(int(v) for v in pos) for pos in goal_positions)
            self._random_box_start = bool(random_box_start)
            self._random_start_for_box_generation = bool(random_start and random_box_start and not allow_pull)
            self._episode_player_pos = self._custom_player_pos
            self._custom_rng = np.random.default_rng()
            init_kwargs = dict(
                dim_room=self._custom_room_size,
                max_steps=int(max_steps),
                num_boxes=len(self._custom_box_positions),
                num_gen_steps=0,
            )
            if not allow_pull:
                init_kwargs["reset"] = False
            super().__init__(**init_kwargs)

        def _validate_layout(self):
            height, width = self._custom_room_size
            if height < 3 or width < 3:
                raise ValueError(f"room_size must be at least (3, 3), got {self._custom_room_size}.")
            if len(self._custom_box_positions) != len(self._custom_goal_positions):
                raise ValueError(
                    "Number of box positions must match number of goal positions: "
                    f"{len(self._custom_box_positions)} vs {len(self._custom_goal_positions)}."
                )

            def _check_inside(pos, label):
                row, col = pos
                if not (1 <= row < height - 1 and 1 <= col < width - 1):
                    raise ValueError(
                        f"{label}={pos} must be inside the traversable interior "
                        f"for room_size={self._custom_room_size}."
                    )

            _check_inside(self._custom_player_pos, "player_pos")
            for idx, pos in enumerate(self._custom_box_positions):
                _check_inside(pos, f"box_positions[{idx}]")
            for idx, pos in enumerate(self._custom_goal_positions):
                _check_inside(pos, f"goal_positions[{idx}]")

            occupied = {self._custom_player_pos}
            if (
                self._random_box_start
                and not allow_pull
                and not self._random_start_for_box_generation
                and self._custom_player_pos in self._custom_goal_positions
            ):
                raise ValueError(
                    "random_box_start=True with allow_pull=False requires player_pos not to overlap a goal tile."
                )
            if not self._random_box_start:
                for idx, pos in enumerate(self._custom_box_positions):
                    if pos in occupied:
                        raise ValueError(f"Duplicate occupied position at box_positions[{idx}]={pos}.")
                    occupied.add(pos)
            goal_occupied = set()
            for idx, pos in enumerate(self._custom_goal_positions):
                if pos in goal_occupied:
                    raise ValueError(f"Duplicate goal position at goal_positions[{idx}]={pos}.")
                goal_occupied.add(pos)

        def _empty_room_fixed(self):
            height, width = self._custom_room_size
            room_fixed = np.ones((height, width), dtype=np.int64)
            room_fixed[0, :] = 0
            room_fixed[-1, :] = 0
            room_fixed[:, 0] = 0
            room_fixed[:, -1] = 0

            for goal_pos in self._custom_goal_positions:
                room_fixed[goal_pos] = 2
            return room_fixed

        def _sample_push_player_pos(self, room_fixed):
            candidates = [tuple(int(v) for v in pos) for pos in np.argwhere(room_fixed == 1)]
            if not candidates:
                raise RuntimeError("No free non-goal position available for the Sokoban player.")
            return candidates[int(self._custom_rng.integers(len(candidates)))]

        def _sample_pull_box_positions(self, room_fixed):
            candidates = [
                tuple(int(v) for v in pos)
                for pos in np.argwhere(np.logical_or(room_fixed == 1, room_fixed == 2))
                if tuple(int(v) for v in pos) != self._episode_player_pos
            ]
            if len(candidates) < len(self._custom_box_positions):
                raise RuntimeError(
                    f"Not enough free positions to place {len(self._custom_box_positions)} random boxes."
                )
            order = self._custom_rng.permutation(len(candidates))[: len(self._custom_box_positions)]
            return tuple(candidates[int(idx)] for idx in order)

        def _generate_push_solvable_state(self, room_fixed):
            room_utils = importlib.import_module("gym_sokoban.envs.room_utils")
            room_state = room_fixed.copy()
            for goal_pos in self._custom_goal_positions:
                room_state[goal_pos] = 4
            room_state[self._episode_player_pos] = 5

            action_lookup = room_utils.ACTION_LOOKUP
            shuffled_actions = [int(action) for action in self._custom_rng.permutation(tuple(action_lookup.keys()))]
            with _ROOM_UTILS_ACTION_LOCK:
                room_utils.ACTION_LOOKUP = {action: action_lookup[action] for action in shuffled_actions}
                try:
                    generated_state, score, box_mapping = room_utils.reverse_playing(room_state, room_fixed)
                finally:
                    room_utils.ACTION_LOOKUP = action_lookup
            if score <= 0:
                raise RuntimeWarning("Generated custom Sokoban box start with score <= 0")

            generated_state = np.array(generated_state, dtype=np.int64, copy=True)
            generated_state[generated_state == 3] = 4
            if np.sum(np.logical_or(generated_state == 3, generated_state == 4)) != len(self._custom_box_positions):
                raise RuntimeWarning("Generated custom Sokoban box start has the wrong number of boxes")
            return generated_state, box_mapping

        def reset(self, *, seed=None, options=None):
            if seed is not None:
                self.seed(seed)
                self._custom_rng = np.random.default_rng(seed)
            self._validate_layout()

            room_fixed = self._empty_room_fixed()
            self._episode_player_pos = (
                self._sample_push_player_pos(room_fixed)
                if self._random_start_for_box_generation
                else self._custom_player_pos
            )
            box_mapping = {}

            if self._random_box_start and not allow_pull:
                room_state, box_mapping = self._generate_push_solvable_state(room_fixed)
            else:
                room_state = room_fixed.copy()
                box_positions = (
                    self._sample_pull_box_positions(room_fixed)
                    if self._random_box_start
                    else self._custom_box_positions
                )
                for box_pos in box_positions:
                    room_state[box_pos] = 3 if room_fixed[box_pos] == 2 else 4
                room_state[self._episode_player_pos] = 5

            self.room_fixed = room_fixed
            self.room_state = room_state
            player_positions = np.argwhere(room_state == 5)
            if len(player_positions) != 1:
                raise RuntimeWarning(f"Expected exactly one player in custom Sokoban room, found {len(player_positions)}.")
            self.player_position = np.asarray(player_positions[0], dtype=np.int64)
            self.box_mapping = box_mapping
            self.num_env_steps = 0
            self.reward_last = 0
            self.boxes_on_target = int(np.sum(room_state == 3))

            return self.render("rgb_array"), {}

    return CustomSokobanEnv()


class Sokoban(gym.Env):
    metadata = {}
    _REWARD_KINDS = ("native", "solved_binary")

    _TASKS = {
        "v0": "Sokoban-v0",
        "v1": "Sokoban-v1",
        "v2": "Sokoban-v2",
        "small_v0": "Sokoban-small-v0",
        "small_v1": "Sokoban-small-v1",
        "large_v0": "Sokoban-large-v0",
        "large_v1": "Sokoban-large-v1",
        "large_v2": "Sokoban-large-v2",
        "huge_v0": "Sokoban-huge-v0",
        "fixed_targets_v0": "FixedTarget-Sokoban-v0",
        "fixed_targets_v1": "FixedTarget-Sokoban-v1",
        "fixed_targets_v2": "FixedTarget-Sokoban-v2",
        "fixed_targets_v3": "FixedTarget-Sokoban-v3",
        "push_pull_v0": "PushAndPull-Sokoban-v0",
        "push_pull_v1": "PushAndPull-Sokoban-v1",
        "push_pull_v2": "PushAndPull-Sokoban-v2",
        "push_pull_v3": "PushAndPull-Sokoban-v3",
        "push_pull_v4": "PushAndPull-Sokoban-v4",
        "push_pull_v5": "PushAndPull-Sokoban-v5",
    }

    def __init__(
        self,
        task,
        action_repeat=1,
        size=(64, 64),
        seed=None,
        room_size=(7, 7),
        random_start=False,
        random_box_start=False,
        player_pos=(1, 1),
        box_positions=None,
        goal_positions=None,
        max_steps=120,
        goal_visible=True,
        allow_pull=False,
        reward_kind="native",
        reward_outside_penalty=0.0,
        goal_reward=1.0,
        place_bonus=0.0,
        remove_penalty=0.0,
        include_box_pos=False,
        no_goal_state=False,
    ):
        assert int(action_repeat) == 1, "Sokoban uses action_repeat=1 in this setup."
        task = str(task)
        if task not in self._TASKS and task != "custom":
            raise NotImplementedError(
                f"Unsupported Sokoban task '{task}'. Expected one of {sorted(self._TASKS)} or 'custom'."
            )
        self._task = task
        self._size = tuple(map(int, size))
        self._rng = np.random.default_rng(seed)
        self._room_size = _normalize_pos(room_size, "room_size")
        self._random_start = bool(random_start)
        self._random_box_start = bool(random_box_start)
        self._player_pos = _normalize_pos(player_pos, "player_pos")
        self._box_positions = _normalize_pos_list(box_positions, "box_positions")
        self._goal_positions = _normalize_pos_list(goal_positions, "goal_positions")
        self._max_steps = int(max_steps)
        self._goal_visible = bool(goal_visible)
        self._allow_pull = bool(allow_pull)
        self._reward_kind = str(reward_kind)
        self._reward_outside_penalty = float(reward_outside_penalty)
        self._goal_reward = float(goal_reward)
        self._place_bonus = float(place_bonus)
        self._remove_penalty = float(remove_penalty)
        self._include_box_pos = bool(include_box_pos)
        self._no_goal_state = bool(no_goal_state)
        if self._reward_kind not in self._REWARD_KINDS:
            raise NotImplementedError(
                f"Unsupported Sokoban reward_kind '{self._reward_kind}'. Expected one of {self._REWARD_KINDS}."
            )
        if (self._place_bonus > 0.0 or self._remove_penalty > 0.0) and self._reward_kind != "solved_binary":
            raise ValueError("Sokoban shaping with place_bonus/remove_penalty requires reward_kind='solved_binary'.")
        if task == "custom":
            if self._box_positions is None or self._goal_positions is None:
                raise ValueError("Custom Sokoban requires box_positions and goal_positions.")
            self._env = _make_custom_env(
                room_size=self._room_size,
                player_pos=self._player_pos,
                box_positions=self._box_positions,
                goal_positions=self._goal_positions,
                max_steps=self._max_steps,
                allow_pull=self._allow_pull,
                random_box_start=self._random_box_start,
                random_start=self._random_start,
            )
        else:
            self._env = gym.make(self._TASKS[task])
        if self._no_goal_state:
            self._disable_goal_termination()

    @property
    def observation_space(self):
        spaces = {
            "image": gym.spaces.Box(0, 255, (*self._size, 3), np.uint8),
            "is_first": gym.spaces.Box(0, 1, (), bool),
            "is_last": gym.spaces.Box(0, 1, (), bool),
            "is_terminal": gym.spaces.Box(0, 1, (), bool),
            "log_success": gym.spaces.Box(0.0, 1.0, (), np.float32),
        }
        if self._include_box_pos:
            if self._box_positions is None:
                raise ValueError("include_box_pos=True requires a fixed number of boxes from box_positions config.")
            height, width = self._room_size
            low = np.zeros((len(self._box_positions), 2), dtype=np.int32)
            high = np.tile(np.array([height - 1, width - 1], dtype=np.int32), (len(self._box_positions), 1))
            spaces["box_pos"] = gym.spaces.Box(
                low=low,
                high=high,
                shape=(len(self._box_positions), 2),
                dtype=np.int32,
            )
        return gym.spaces.Dict(spaces)

    @property
    def action_space(self):
        return self._env.action_space

    def reset(self):
        obs, _ = self._env.reset(seed=int(self._rng.integers(0, 2**31 - 1)))
        if self._random_start and not (self._task == "custom" and self._random_box_start and not self._allow_pull):
            self._randomize_player_start()
            obs = self._env.render(mode="rgb_array")
        return self._obs(obs, is_first=True, is_last=False, is_terminal=False, success=0.0)

    def step(self, action):
        prev_boxes_on_target = self._boxes_on_target_count()
        obs, reward, terminated, truncated, info = self._env.step(int(action))
        if self._no_goal_state:
            terminated = False
            is_last = bool(truncated)
            success = 0.0
            reward = 0.0
        else:
            is_last = bool(terminated or truncated)
            success = float(info.get("all_boxes_on_target", False))
            reward = self._apply_reward(reward, info, prev_boxes_on_target, self._boxes_on_target_count())
        return self._obs(obs, is_first=False, is_last=is_last, is_terminal=terminated, success=success), reward, is_last, {}

    def _disable_goal_termination(self):
        env = self._env.unwrapped
        if hasattr(env, "_check_if_all_boxes_on_target"):
            env._check_if_all_boxes_on_target = lambda: False

    def close(self):
        self._env.close()

    def _obs(self, image, is_first=False, is_last=False, is_terminal=False, success=0.0):
        if self._task == "custom" and not self._goal_visible:
            image = self._render_custom_hidden_goal_image()
        image = np.asarray(image, dtype=np.uint8)
        if image.shape[:2] != self._size:
            height, width = self._size
            image = np.asarray(Image.fromarray(image).resize((width, height), Image.BILINEAR), dtype=np.uint8)
        obs = {
            "image": image,
            "is_first": is_first,
            "is_last": is_last,
            "is_terminal": is_terminal,
            "log_success": np.float32(success),
        }
        if self._include_box_pos:
            obs["box_pos"] = self._current_box_pos()
        return obs

    def _render_custom_hidden_goal_image(self):
        render_utils = importlib.import_module("gym_sokoban.envs.render_utils")
        room_state = np.array(self._env.room_state, copy=True)
        room_fixed = np.array(self._env.room_fixed, copy=True)
        room_fixed[room_fixed == 2] = 1
        room_state[room_state == 2] = 1
        room_state[room_state == 3] = 4
        return render_utils.room_to_rgb(room_state, room_fixed)

    def _apply_reward(self, reward, info, prev_boxes_on_target=None, next_boxes_on_target=None):
        if self._reward_kind == "native":
            return reward
        if self._reward_kind == "solved_binary":
            reward = self._goal_reward if bool(info.get("all_boxes_on_target", False)) else -self._reward_outside_penalty
            if prev_boxes_on_target is not None and next_boxes_on_target is not None:
                delta = int(next_boxes_on_target) - int(prev_boxes_on_target)
                if delta > 0:
                    reward += self._place_bonus * float(delta)
                elif delta < 0:
                    reward -= self._remove_penalty * float(-delta)
            return reward
        raise NotImplementedError(f"Unsupported Sokoban reward_kind '{self._reward_kind}'.")

    def _current_box_pos(self):
        room_state = np.asarray(self._env.room_state)
        box_pos = np.argwhere(np.logical_or(room_state == 3, room_state == 4)).astype(np.int32, copy=False)
        if box_pos.size == 0:
            return np.zeros((0, 2), dtype=np.int32)
        order = np.lexsort((box_pos[:, 1], box_pos[:, 0]))
        return np.ascontiguousarray(box_pos[order], dtype=np.int32)

    def _boxes_on_target_count(self):
        room_state = np.asarray(self._env.unwrapped.room_state)
        return int(np.sum(room_state == 3))

    def _randomize_player_start(self):
        room_state = self._env.unwrapped.room_state
        room_fixed = self._env.unwrapped.room_fixed
        current = tuple(int(v) for v in np.asarray(self._env.unwrapped.player_position))
        room_state[current] = room_fixed[current]
        candidates = np.argwhere(np.logical_or(room_state == 1, room_state == 2))
        if candidates.size == 0:
            room_state[current] = 5
            self._env.unwrapped.player_position = np.array(current, dtype=np.int64)
            return
        new_pos = tuple(int(v) for v in candidates[int(self._rng.integers(len(candidates)))])
        room_state[new_pos] = 5
        self._env.unwrapped.player_position = np.array(new_pos, dtype=np.int64)


def _display_pyglet_frame(window, frame):
    import pyglet

    frame = np.ascontiguousarray(frame, dtype=np.uint8)
    height, width = frame.shape[:2]
    image = pyglet.image.ImageData(width, height, "RGB", frame.tobytes(), pitch=-(width * 3))
    window.switch_to()
    window.dispatch_events()
    window.clear()
    image.blit(0, 0)
    window.flip()


def main():
    parser = argparse.ArgumentParser(description="Preview or play a Sokoban episode.")
    parser.add_argument("--task", default="custom", choices=sorted(tuple(Sokoban._TASKS) + ("custom",)))
    parser.add_argument("--image-height", type=int, default=256, help="Rendered output height in pixels.")
    parser.add_argument("--image-width", type=int, default=256, help="Rendered output width in pixels.")
    parser.add_argument("--episode-length", type=int, default=200, help="Maximum number of actions to execute.")
    parser.add_argument("--fps", type=int, default=4, help="Animation speed when saving a GIF or polling keyboard input.")
    parser.add_argument("--render-mode", choices=("rgb_array", "human"), default="rgb_array")
    parser.add_argument("--seed", type=int, default=9)
    parser.add_argument("--output", type=str, default="gifs/sokoban_episode.gif")
    parser.add_argument("--room-size", type=str, default="7,7", help="Custom task only: room size as 'height,width'.",)
    parser.add_argument("--player-pos", type=str, default="1,1", help="Custom task only: player start as 'row,col'.",)
    parser.add_argument("--box-positions", type=str,default="2,1;2,3; 2,5",help="Custom task only: semicolon-separated 'row,col' box positions.",)
    parser.add_argument("--goal-positions",type=str,default="4,1;4,3; 4,5 ",help="Custom task only: semicolon-separated 'row,col' goal positions.",)
    parser.add_argument("--random-start",action="store_true",help="Randomize the player start at reset.",)
    parser.add_argument("--random-box-start",action="store_true",help="Custom task only: randomize initial boxes while preserving solvability.",)
    parser.add_argument("--hide-goals",action="store_true",help="Custom task only: hide goal tiles in the rendered observation.",)
    parser.add_argument("--allow-pull",action="store_true",help="Custom task only: use the push-and-pull Sokoban dynamics instead of push-only.",)
    parser.add_argument("--reward-kind",choices=Sokoban._REWARD_KINDS,default="solved_binary",help="Use the underlying Sokoban reward or a binary solved-only reward.",)
    parser.add_argument("--reward-outside-penalty",type=float,default=0.0,help="Solved-binary reward only: reward is -penalty on unsolved steps.",)
    parser.add_argument("--goal-reward",type=float,default=1.0,help="Solved-binary reward only: reward value when the level is solved.",)
    parser.add_argument("--include-box-pos",action="store_true",help="Expose sorted box coordinates in the observation dict.",)

    args = parser.parse_args()

    room_size = _parse_pos(args.room_size)
    player_pos = _parse_pos(args.player_pos)
    box_positions = _parse_pos_list(args.box_positions)
    goal_positions = _parse_pos_list(args.goal_positions)

    env = Sokoban(
        task=args.task,
        action_repeat=1,
        size=(args.image_height, args.image_width),
        seed=args.seed,
        room_size=room_size,
        player_pos=player_pos,
        random_start=args.random_start,
        random_box_start=args.random_box_start,
        box_positions=box_positions,
        goal_positions=goal_positions,
        max_steps=args.episode_length,
        goal_visible=not args.hide_goals,
        allow_pull=args.allow_pull,
        reward_kind=args.reward_kind,
        reward_outside_penalty=args.reward_outside_penalty,
        goal_reward=args.goal_reward,
        include_box_pos=args.include_box_pos,
        
    )
    try:
        obs = env.reset()
        print(f"task={args.task}")
        print(f"image_shape={obs['image'].shape}")
        print(f"action_space_n={env.action_space.n}")
        if args.task == "custom":
            print(f"room_size={room_size}")
            print(f"player_pos={player_pos}")
            print(f"box_positions={list(box_positions)}")
            print(f"goal_positions={list(goal_positions)}")
            print(f"random_box_start={args.random_box_start}")
            print(f"goal_visible={not args.hide_goals}")
            print(f"allow_pull={args.allow_pull}")
        print(f"reward_kind={args.reward_kind}")
        print(f"reward_outside_penalty={args.reward_outside_penalty}")
        print(f"goal_reward={args.goal_reward}")
        if "box_pos" in obs:
            print(f"box_pos={obs['box_pos'].tolist()}")

        rng = np.random.default_rng(args.seed)
        save_gif = args.render_mode != "human"
        frames = [Image.fromarray(obs["image"])] if save_gif else None
        returns = 0.0
        steps = 0
        done = False

        if args.render_mode == "human":
            import pyglet
            from pyglet.window import key

            window = pyglet.window.Window(
                width=args.image_width,
                height=args.image_height,
                caption=f"Sokoban: {args.task}",
                resizable=False,
            )
            key_handler = key.KeyStateHandler()
            window.push_handlers(key_handler)
            _display_pyglet_frame(window, obs["image"])
            pending_inputs = deque()

            direction_actions = {
                key.UP: 1,
                key.W: 1,
                key.DOWN: 2,
                key.S: 2,
                key.LEFT: 3,
                key.A: 3,
                key.RIGHT: 4,
                key.D: 4,
            }
            pull_actions = {
                key.UP: 9,
                key.W: 9,
                key.DOWN: 10,
                key.S: 10,
                key.LEFT: 11,
                key.A: 11,
                key.RIGHT: 12,
                key.D: 12,
            }
            move_actions = {
                key.UP: 5,
                key.W: 5,
                key.DOWN: 6,
                key.S: 6,
                key.LEFT: 7,
                key.A: 7,
                key.RIGHT: 8,
                key.D: 8,
            }

            @window.event
            def on_key_press(symbol, modifiers):
                pending_inputs.append((symbol, modifiers))

            print(
                "controls: W/A/S/D or arrows=push/move, Ctrl+direction=move-only, "
                "Shift+direction=pull if enabled, Space=no-op, R=reset, Esc=quit"
            )
            frame_sleep = 1.0 / max(args.fps, 1)
            while steps < args.episode_length and not done:
                if getattr(window, "has_exit", False):
                    print("window_closed=True")
                    break
                window.dispatch_events()
                if key_handler[key.ESCAPE]:
                    print("user_exit=True")
                    break

                if not pending_inputs:
                    _display_pyglet_frame(window, obs["image"])
                    time.sleep(frame_sleep)
                    continue

                symbol, modifiers = pending_inputs.popleft()
                if symbol == key.ESCAPE:
                    print("user_exit=True")
                    break
                if symbol == key.R:
                    obs = env.reset()
                    returns = 0.0
                    steps = 0
                    done = False
                    _display_pyglet_frame(window, obs["image"])
                    time.sleep(frame_sleep)
                    continue

                action = None
                if symbol in direction_actions:
                    if modifiers & key.MOD_SHIFT and args.allow_pull and pull_actions[symbol] < env.action_space.n:
                        action = pull_actions[symbol]
                    elif modifiers & key.MOD_CTRL and move_actions[symbol] < env.action_space.n:
                        action = move_actions[symbol]
                    else:
                        action = direction_actions[symbol]
                if action is None and symbol == key.SPACE:
                    action = 0
                if action is None:
                    _display_pyglet_frame(window, obs["image"])
                    time.sleep(frame_sleep)
                    continue

                obs, reward, done, _ = env.step(action)
                _display_pyglet_frame(window, obs["image"])
                returns += reward
                steps += 1
                time.sleep(frame_sleep)
        else:
            for _ in range(args.episode_length):
                action = int(rng.integers(env.action_space.n))
                obs, reward, done, _ = env.step(action)
                frames.append(Image.fromarray(obs["image"]))
                returns += reward
                steps += 1
                if done:
                    break

        print(f"steps={steps}")
        print(f"return={returns:.3f}")
        print(f"terminated={done}")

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

"""Perfect simulator of the custom Sokoban environment."""

from dataclasses import dataclass

import numpy as np

from evaluation.common import format_pos, format_pos_list, slugify, unwrap_env

CHANGE_COORDINATES = {
    0: (-1, 0),
    1: (1, 0),
    2: (0, -1),
    3: (0, 1),
}


@dataclass(frozen=True)
class SokobanState:
    player_pos: tuple[int, int]
    box_positions: tuple[tuple[int, int], ...]
    terminal: bool = False


class PerfectSokobanModel:
    def __init__(self, env):
        self.env = env
        base_env = unwrap_env(env)
        if str(getattr(base_env, "_task", "")) != "custom":
            raise ValueError("PerfectSokobanModel currently supports the custom Sokoban task only.")
        self.base_env = base_env
        self.inner_env = base_env._env.unwrapped
        self.room_fixed = np.asarray(self.inner_env.room_fixed, dtype=np.int32)
        self.height, self.width = self.room_fixed.shape
        self.goal_positions = tuple(tuple(int(v) for v in pos) for pos in np.argwhere(self.room_fixed == 2).tolist())
        self.goal_set = frozenset(self.goal_positions)
        self.act_dim = int(env.action_space.shape[0])
        self.allow_pull = bool(base_env._allow_pull)
        self.reward_kind = str(base_env._reward_kind)
        self.reward_outside_penalty = float(base_env._reward_outside_penalty)
        self.goal_reward = float(base_env._goal_reward)
        self.place_bonus = float(base_env._place_bonus)
        self.remove_penalty = float(base_env._remove_penalty)
        self.native_penalty_for_step = float(getattr(self.inner_env, "penalty_for_step", -0.1))
        self.native_penalty_box_off_target = float(getattr(self.inner_env, "penalty_box_off_target", -1.0))
        self.native_reward_box_on_target = float(getattr(self.inner_env, "reward_box_on_target", 1.0))
        self.native_reward_finished = float(getattr(self.inner_env, "reward_finished", 10.0))

    def initial_state(self):
        return SokobanState(
            player_pos=tuple(int(v) for v in np.asarray(self.inner_env.player_position).tolist()),
            box_positions=self._sorted_box_positions(self._current_box_positions()),
            terminal=self._all_boxes_on_target(self._current_box_positions()),
        )

    def transition(self, state, action):
        if state.terminal:
            return 0.0, state

        action = int(action)
        if not self.allow_pull and not (0 <= action <= 8):
            raise ValueError(f"Unsupported action {action} for push-only Sokoban.")

        player = tuple(int(v) for v in state.player_pos)
        boxes = set(tuple(int(v) for v in pos) for pos in state.box_positions)
        prev_boxes_on_target = self._boxes_on_target_count(boxes)

        if action == 0:
            next_player = player
            next_boxes = boxes
        elif action < 5:
            next_player, next_boxes = self._push(player, boxes, action)
        elif action < 9:
            next_player, next_boxes = self._move(player, boxes, action)
        else:
            next_player, next_boxes = self._pull(player, boxes, action)

        next_boxes_on_target = self._boxes_on_target_count(next_boxes)
        terminated = self._all_boxes_on_target(next_boxes)
        reward = self._reward(prev_boxes_on_target, next_boxes_on_target, terminated)
        next_state = SokobanState(
            player_pos=tuple(int(v) for v in next_player),
            box_positions=self._sorted_box_positions(next_boxes),
            terminal=bool(terminated),
        )
        return reward, next_state

    def _push(self, player, boxes, action):
        change = CHANGE_COORDINATES[(action - 1) % 4]
        new_player = (player[0] + change[0], player[1] + change[1])
        new_box = (new_player[0] + change[0], new_player[1] + change[1])
        if not self._inside(new_box):
            return player, boxes
        if new_player in boxes and self._cell_is_free(new_box, boxes):
            next_boxes = set(boxes)
            next_boxes.remove(new_player)
            next_boxes.add(new_box)
            return new_player, next_boxes
        return self._move(player, boxes, action)

    def _move(self, player, boxes, action):
        change = CHANGE_COORDINATES[(action - 1) % 4]
        new_player = (player[0] + change[0], player[1] + change[1])
        if self._cell_is_free(new_player, boxes):
            return new_player, boxes
        return player, boxes

    def _pull(self, player, boxes, action):
        change = CHANGE_COORDINATES[(action - 1) % 4]
        new_player = (player[0] + change[0], player[1] + change[1])
        pull_box = (player[0] - change[0], player[1] - change[1])
        if not self._cell_is_free(new_player, boxes):
            return player, boxes
        next_boxes = set(boxes)
        if pull_box in boxes:
            next_boxes.remove(pull_box)
            next_boxes.add(player)
        return new_player, next_boxes

    def _cell_is_free(self, pos, boxes):
        if not self._inside(pos):
            return False
        if self.room_fixed[pos] not in {1, 2}:
            return False
        return pos not in boxes

    def _inside(self, pos):
        row, col = pos
        return 0 <= row < self.height and 0 <= col < self.width

    def _boxes_on_target_count(self, boxes):
        return int(sum(1 for pos in boxes if pos in self.goal_set))

    def _all_boxes_on_target(self, boxes):
        return all(pos in self.goal_set for pos in boxes)

    def _current_box_positions(self):
        room_state = np.asarray(self.inner_env.room_state)
        return {tuple(int(v) for v in pos) for pos in np.argwhere(np.logical_or(room_state == 3, room_state == 4))}

    def _sorted_box_positions(self, boxes):
        return tuple(sorted(tuple(int(v) for v in pos) for pos in boxes))

    def _reward(self, prev_boxes_on_target, next_boxes_on_target, terminated):
        if self.reward_kind == "native":
            reward = self.native_penalty_for_step
            if next_boxes_on_target > prev_boxes_on_target:
                reward += self.native_reward_box_on_target
            elif next_boxes_on_target < prev_boxes_on_target:
                reward += self.native_penalty_box_off_target
            if terminated:
                reward += self.native_reward_finished
            return float(reward)
        if self.reward_kind == "solved_binary":
            reward = self.goal_reward if terminated else -self.reward_outside_penalty
            delta = int(next_boxes_on_target) - int(prev_boxes_on_target)
            if delta > 0:
                reward += self.place_bonus * float(delta)
            elif delta < 0:
                reward -= self.remove_penalty * float(-delta)
            return float(reward)
        raise NotImplementedError(f"Unsupported Sokoban reward_kind '{self.reward_kind}'.")

    def is_terminal(self, state):
        return bool(state.terminal)

    @staticmethod
    def file_name_parts(env_config):
        return [
            f"room-{env_config.room_size[0]}x{env_config.room_size[1]}",
            f"start-{format_pos(env_config.player_pos)}",
            f"boxes-{format_pos_list(env_config.box_positions)}",
            f"goals-{format_pos_list(env_config.goal_positions)}",
            f"reward-{slugify(env_config.reward_kind)}",
            "pull-on" if env_config.allow_pull else "pull-off",
        ]

    def settings(self, env_config):
        """Environment settings to save with the results."""
        return {
            "room_size": tuple(env_config.room_size),
            "player_pos": tuple(env_config.player_pos),
            "box_positions": tuple(tuple(pos) for pos in env_config.box_positions),
            "goal_positions": tuple(tuple(pos) for pos in env_config.goal_positions),
            "allow_pull": self.allow_pull,
            "reward_kind": self.reward_kind,
            "reward_outside_penalty": self.reward_outside_penalty,
            "goal_reward": self.goal_reward,
            "place_bonus": self.place_bonus,
            "remove_penalty": self.remove_penalty,
        }

    def start_settings(self, state):
        """Settings that depend on the initial state of an episode."""
        return {
            "player_pos": state.player_pos,
            "box_positions": state.box_positions,
            "goal_positions": self.goal_positions,
        }

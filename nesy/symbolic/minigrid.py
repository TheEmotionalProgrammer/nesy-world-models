import itertools

import torch

from nesy.symbolic.common import (
    fourrooms_valid_symbolic_positions,
    resolve_minigrid_restricted_supervision_states,
)
from nesy.symbolic.discrete import DiscretePositionSymbolicModel


def _translate_restricted_states(states, coord_offset, interior_size):
    if states is None:
        return None
    translated = []
    for x, y in states:
        translated.append(
            (
                max(0, min(int(x) - coord_offset, interior_size - 1)),
                max(0, min(int(y) - coord_offset, interior_size - 1)),
            )
        )
    return tuple(translated)

class MiniGridEmptySymbolicModel(DiscretePositionSymbolicModel):
    def __init__(self, env_config, symbolic_config, sym_feat_size):
        self.room_size = int(env_config.room_size)
        self.interior_size = self.room_size - 2
        self._coord_offset = 1
        goal_pos = getattr(env_config, "goal_pos", None)
        if goal_pos is None:
            goal_pos = (self.room_size - 2, self.room_size - 2)
        task = str(env_config.task).split("_", 1)[1]
        reward_outside_penalty = float(getattr(env_config, "reward_outside_penalty", 0.0))
        goal_reward = float(getattr(env_config, "goal_reward", 1.0))
        valid_states = tuple(
            (x + self._coord_offset, y + self._coord_offset)
            for y, x in itertools.product(range(self.interior_size), range(self.interior_size))
        )
        restricted_states, sampled_restricted_states = resolve_minigrid_restricted_supervision_states(
            symbolic_config, valid_states, getattr(env_config, "seed", 0)
        )
        restricted_states = _translate_restricted_states(
            restricted_states, self._coord_offset, self.interior_size
        )
        super().__init__(
            symbolic_config,
            sym_feat_size,
            width=self.interior_size,
            height=self.interior_size,
            goal_visible="hidden_goal" not in task,
            default_reward_spec={
                "kind": "reach_goal",
                "goal_symbolic_pos": (int(goal_pos[0]) - self._coord_offset, int(goal_pos[1]) - self._coord_offset),
                "reward_outside_penalty": reward_outside_penalty,
                "goal_reward": goal_reward,
            },
            restricted_supervision_states=restricted_states,
            sampled_restricted_states=sampled_restricted_states,
            allow_gaussian_position_head=True,
        )

    def _to_symbolic_pos(self, agent_pos):
        pos = agent_pos.long() - self._coord_offset
        return torch.clamp(pos, min=0, max=self.interior_size - 1)


class MiniGridFourRoomsSymbolicModel(DiscretePositionSymbolicModel):
    def __init__(self, env_config, symbolic_config, sym_feat_size):
        width = 2 * int(getattr(env_config, "room_width", 3)) + 1
        height = 2 * int(getattr(env_config, "room_height", 3)) + 1
        goal_pos = getattr(env_config, "goal_pos", None)
        if goal_pos is None:
            goal_pos = (width - 1, 0)
        valid_states = fourrooms_valid_symbolic_positions(
            room_width=getattr(env_config, "room_width", 3),
            room_height=getattr(env_config, "room_height", 3),
            doorway_width=getattr(env_config, "doorway_width", 1),
        )
        restricted_states, sampled_restricted_states = resolve_minigrid_restricted_supervision_states(
            symbolic_config, valid_states, getattr(env_config, "seed", 0)
        )
        super().__init__(
            symbolic_config,
            sym_feat_size,
            width=width,
            height=height,
            goal_visible="hidden_goal" not in str(env_config.task),
            default_reward_spec={
                "kind": "reach_goal",
                "goal_symbolic_pos": (int(goal_pos[0]), int(goal_pos[1])),
                "reward_outside_penalty": float(getattr(env_config, "reward_outside_penalty", 0.0)),
            },
            restricted_supervision_states=restricted_states,
            sampled_restricted_states=sampled_restricted_states,
            allow_gaussian_position_head=True,
        )

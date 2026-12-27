import random
from dataclasses import dataclass, field

import torch
from tensordict import TensorDict


@dataclass
class TreeNode:
    state: TensorDict
    depth: int
    parent_reward: float = 0.0
    terminal: bool | None = None
    children: dict = field(default_factory=dict)
    rewards: dict = field(default_factory=dict)
    priors: dict = field(default_factory=dict)
    unexpanded_actions: list = field(default_factory=list)
    visit_count: int = 0
    value_sum: float = 0.0
    expanded: bool = False

    @property
    def mean_value(self):
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count


class BaseMCTS:
    def __init__(self, agent, config, reward_spec=None):
        self.agent = agent
        self.num_simulations = int(config.num_simulations)
        self.horizon = int(config.horizon)
        self.ucb_c = float(config.ucb_c)
        self.discount = float(config.discount)
        self.deterministic_model = bool(config.deterministic_model)
        self.final_action_selection = str(getattr(config, "final_action_selection", "visits")).lower()
        if self.final_action_selection not in {"visits", "q"}:
            raise ValueError(
                f"Unsupported final action selection rule '{self.final_action_selection}'. "
                "Expected one of {'visits', 'q'}."
            )
        self.reward_spec = reward_spec
        self.seed = int(getattr(config, "seed", 0))
        self._rng = random.Random(self.seed)

    def plan(self, root_state):
        root = self._make_root(root_state)
        for _ in range(self.num_simulations):
            self._run_simulation(root)
        return self._best_action(root), self._stats(root)

    def _make_root(self, root_state):
        return TreeNode(
            state=self._clone_state(root_state),
            depth=0,
            unexpanded_actions=list(range(self.agent.act_dim)),
        )

    def _best_action(self, root):
        if root.children:
            if self.final_action_selection == "q":
                return max(root.children.items(), key=lambda item: item[1].mean_value)[0]
            return max(root.children.items(), key=lambda item: item[1].visit_count)[0]
        return 0

    def _expand_action(self, node, action_index):
        reward, next_state, terminal = self._transition(node.state, action_index)
        child = TreeNode(
            state=next_state,
            depth=node.depth + 1,
            terminal=terminal,
            unexpanded_actions=list(range(self.agent.act_dim)),
        )
        child.parent_reward = reward
        node.children[action_index] = child
        node.rewards[action_index] = reward
        return child, reward

    def _transition(self, state, action_index):
        action = self.agent.one_hot_action(action_index, batch_size=state.batch_size[0])
        next_state = self.agent.imagine_step(state, action, deterministic=self.deterministic_model)
        reward, terminal = self.agent.predict_symbolic_planning_reward_and_terminal_from_state(
            next_state,
            reward_spec=self.reward_spec,
        )
        packed = torch.stack(
            (
                reward.reshape(()),
                terminal.to(dtype=reward.dtype).reshape(()),
            )
        )
        reward_value, terminal_value = packed.detach().cpu().tolist()
        return float(reward_value), next_state, bool(terminal_value)

    def _clone_state(self, state):
        state_dict = {"deter": state["deter"].clone(), "prev_action": state["prev_action"].clone()}
        if "stoch" in state.keys():
            state_dict["stoch"] = state["stoch"].clone()
        else:
            state_dict["stoch_free"] = state["stoch_free"].clone()
            state_dict["stoch_sym"] = state["stoch_sym"].clone()
        return TensorDict(state_dict, batch_size=state.batch_size)

    def _stats(self, root):
        stats = {}
        for action in range(self.agent.act_dim):
            info = {
                "prior": float(root.priors.get(action, 0.0)),
                "reward": float(root.rewards.get(action, 0.0)),
                "visits": int(root.children[action].visit_count) if action in root.children else 0,
                "value": float(root.children[action].mean_value) if action in root.children else 0.0,
            }
            if any(info.values()):
                stats[action] = info
        return stats

    def _run_simulation(self, root):
        raise NotImplementedError

    def _is_terminal_state(self, state):
        terminal = self.agent.predict_symbolic_terminal_from_state(state, reward_spec=self.reward_spec)
        return bool(terminal.item())

    def _is_terminal_node(self, node):
        if node.terminal is None:
            node.terminal = self._is_terminal_state(node.state)
        return node.terminal

import random
from dataclasses import dataclass, field

import numpy as np


@dataclass
class TreeNode:
    state: object
    depth: int
    parent_reward: float = 0.0
    children: dict = field(default_factory=dict)
    rewards: dict = field(default_factory=dict)
    unexpanded_actions: list = field(default_factory=list)
    visit_count: int = 0
    value_sum: float = 0.0

    @property
    def mean_value(self):
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count


class PerfectModelMCTS:
    def __init__(self, model, config):
        self.model = model
        self.num_simulations = int(config.num_simulations)
        self.horizon = int(config.horizon)
        self.rollout_depth = int(config.rollout_depth)
        self.rollouts_per_node = int(getattr(config, "rollouts_per_node", 1))
        self.ucb_c = float(config.ucb_c)
        self.discount = float(config.discount)
        self.final_action_selection = str(getattr(config, "final_action_selection", "visits")).lower()
        if self.rollouts_per_node < 1:
            raise ValueError(f"rollouts_per_node must be >= 1, got {self.rollouts_per_node}.")
        if self.final_action_selection not in {"visits", "q"}:
            raise ValueError(
                f"Unsupported final action selection rule '{self.final_action_selection}'. Expected one of {'visits', 'q'}."
            )
        self.seed = int(getattr(config, "seed", 0))
        self._rng = random.Random(self.seed)

    def plan(self, root_state):
        if self.model.is_terminal(root_state):
            return 0, {}
        root = TreeNode(state=root_state, depth=0, unexpanded_actions=list(range(self.model.act_dim)))
        for _ in range(self.num_simulations):
            self._run_simulation(root)
        return self._best_action(root), self._stats(root)

    def _run_simulation(self, root):
        node = root
        path = [(root, None)]
        while node.depth < self.horizon:
            if node.depth > 0 and self.model.is_terminal(node.state):
                break
            if node.unexpanded_actions:
                action = node.unexpanded_actions.pop(self._rng.randrange(len(node.unexpanded_actions)))
                reward, next_state = self.model.transition(node.state, action)
                child = TreeNode(
                    state=next_state,
                    depth=node.depth + 1,
                    parent_reward=reward,
                    unexpanded_actions=list(range(self.model.act_dim)),
                )
                node.children[action] = child
                node.rewards[action] = reward
                node = child
                path.append((node, reward))
                break
            if not node.children:
                break
            action, child = self._select_child(node)
            node = child
            path.append((node, node.parent_reward))

        rollout_return = self._rollout(node)
        total_return = rollout_return
        for current, reward in reversed(path[1:]):
            total_return = float(reward) + self.discount * total_return
            current.visit_count += 1
            current.value_sum += total_return
        root.visit_count += 1
        root.value_sum += total_return

    def _select_child(self, node):
        log_parent = np.log(max(node.visit_count, 1))
        best_score = None
        best = None
        for action, child in node.children.items():
            q = child.mean_value
            bonus = self.ucb_c * np.sqrt(log_parent / max(child.visit_count, 1))
            score = q + bonus
            if best_score is None or score > best_score:
                best_score = score
                best = (action, child)
        return best

    def _rollout(self, node):
        if node.depth >= self.rollout_depth or self.model.is_terminal(node.state):
            return 0.0
        rollout_total = 0.0
        for _ in range(self.rollouts_per_node):
            total = 0.0
            discount = 1.0
            state = node.state
            for _ in range(node.depth, self.rollout_depth):
                action = self._rng.randrange(self.model.act_dim)
                reward, state = self.model.transition(state, action)
                total += discount * reward
                if self.model.is_terminal(state):
                    break
                discount *= self.discount
            rollout_total += total
        return rollout_total / self.rollouts_per_node

    def _best_action(self, root):
        if root.children:
            if self.final_action_selection == "q":
                return max(root.children.items(), key=lambda item: item[1].mean_value)[0]
            return max(root.children.items(), key=lambda item: item[1].visit_count)[0]
        return 0

    def _stats(self, root):
        stats = {}
        for action in range(self.model.act_dim):
            info = {
                "reward": float(root.rewards.get(action, 0.0)),
                "visits": int(root.children[action].visit_count) if action in root.children else 0,
                "value": float(root.children[action].mean_value) if action in root.children else 0.0,
            }
            if any(info.values()):
                stats[action] = info
        return stats

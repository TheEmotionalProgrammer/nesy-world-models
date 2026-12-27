import numpy as np

from nesy.planning.base import BaseMCTS


class RewardOnlyMCTS(BaseMCTS):
    def __init__(self, agent, config, reward_spec=None):
        super().__init__(agent, config, reward_spec=reward_spec)
        self.rollout_depth = int(config.rollout_depth)
        self.rollouts_per_node = int(getattr(config, "rollouts_per_node", 1))
        if self.rollouts_per_node < 1:
            raise ValueError(f"rollouts_per_node must be >= 1, got {self.rollouts_per_node}.")

    def _run_simulation(self, root):
        node = root
        path = [(root, None)]
        while node.depth < self.horizon:
            if node.depth > 0 and self._is_terminal_node(node):
                break
            if node.unexpanded_actions:
                action = node.unexpanded_actions.pop(self._rng.randrange(len(node.unexpanded_actions)))
                child, reward = self._expand_action(node, action)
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
        assert node.children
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
        if node.depth >= self.rollout_depth or self._is_terminal_node(node):
            return 0.0
        rollout_total = 0.0
        for _ in range(self.rollouts_per_node):
            total = 0.0
            discount = 1.0
            state = self._clone_state(node.state)
            for _ in range(node.depth, self.rollout_depth):
                action = self._rng.randrange(self.agent.act_dim)
                reward, state, terminal = self._transition(state, action)
                total += discount * reward
                if terminal:
                    break
                discount *= self.discount
            rollout_total += total
        return rollout_total / self.rollouts_per_node

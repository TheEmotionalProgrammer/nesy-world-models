import torch


def resolve_reward_spec(symbolic_model, reward_spec):
    if reward_spec is None and hasattr(symbolic_model, "active_reward_spec"):
        reward_spec = symbolic_model.active_reward_spec()
    return {} if reward_spec is None else dict(reward_spec)


def planning_reward_from_predictions(symbolic_model, predictions, reward_spec, dist_mean):
    if reward_spec.get("kind", "reach_goal") == "reach_goal":
        if "goal_pos" in reward_spec and "mean" in predictions:
            goal = torch.tensor(
                reward_spec["goal_pos"],
                device=predictions["mean"].device,
                dtype=torch.float32,
            )
            threshold = float(reward_spec.get("goal_threshold", 0.0))
            mean = predictions["mean"].to(dtype=torch.float32)
            reached = torch.all(torch.abs(mean - goal) < threshold, dim=-1)
            return reached.to(dtype=torch.float32).unsqueeze(-1)
        reward_prob = symbolic_model.reward_prob(
            predictions,
            reward_spec=reward_spec,
        )
        return (reward_prob > 0.5).to(dtype=torch.float32).unsqueeze(-1)
    return dist_mean(symbolic_model.reward_dist(predictions, reward_spec=reward_spec))


def planning_terminal_from_predictions(symbolic_model, predictions, reward_spec, state):
    if "goal_symbolic_pos" in reward_spec:
        goal_x, goal_y = (int(v) for v in reward_spec["goal_symbolic_pos"])
        pred_x = predictions["logits"]["agent_x"].argmax(dim=-1)
        pred_y = predictions["logits"]["agent_y"].argmax(dim=-1)
        reached = (pred_x == goal_x) & (pred_y == goal_y)
        return reached.to(dtype=torch.bool).reshape(-1, 1)

    if "goal_positions" in reward_spec:
        goal_positions = [tuple(int(v) for v in pos) for pos in reward_spec["goal_positions"]]
        pred_boxes = []
        for box_idx in range(len(goal_positions)):
            pred_row = predictions["logits"][f"box_{box_idx}_row"].argmax(dim=-1)
            pred_col = predictions["logits"][f"box_{box_idx}_col"].argmax(dim=-1)
            pred_boxes.append(torch.stack([pred_row, pred_col], dim=-1))
        pred_boxes = torch.stack(pred_boxes, dim=-2)
        if hasattr(symbolic_model, "_sort_boxes"):
            flat_boxes = pred_boxes.reshape(-1, pred_boxes.shape[-2], pred_boxes.shape[-1])
            sorted_boxes = [symbolic_model._sort_boxes(sample) for sample in flat_boxes]
            pred_boxes = torch.stack(sorted_boxes, dim=0).reshape_as(pred_boxes)
            goal_tensor = symbolic_model._sort_boxes(
                torch.tensor(goal_positions, device=pred_boxes.device, dtype=pred_boxes.dtype)
            )
        else:
            goal_tensor = torch.tensor(
                goal_positions,
                device=pred_boxes.device,
                dtype=pred_boxes.dtype,
            )
        reached = torch.all(pred_boxes == goal_tensor, dim=(-2, -1))
        return reached.to(dtype=torch.bool).reshape(-1, 1)

    if "goal_pos" in reward_spec:
        goal = torch.tensor(
            reward_spec["goal_pos"],
            device=predictions["mean"].device,
            dtype=torch.float32,
        )
        threshold = float(reward_spec.get("goal_threshold", 0.0))
        mean = predictions["mean"].to(dtype=torch.float32)
        reached = torch.all(torch.abs(mean - goal) < threshold, dim=-1)
        return reached.to(dtype=torch.bool).reshape(-1, 1)

    return torch.zeros(
        (*state.batch_size, 1),
        device=state["deter"].device,
        dtype=torch.bool,
    )

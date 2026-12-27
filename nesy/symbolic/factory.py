from nesy.symbolic.minigrid import MiniGridEmptySymbolicModel, MiniGridFourRoomsSymbolicModel
from nesy.symbolic.miniworld import (
    MiniWorldContinuousRoomSymbolicModel,
    MiniWorldEmptyRoomSymbolicModel,
    MiniWorldFourRoomsDiscreteSymbolicModel,
)
from nesy.symbolic.sokoban import SokobanBoxSymbolicModel


def build_symbolic_model(env_config, symbolic_config, obs_space, sym_feat_size):
    suite, task = str(env_config.task).split("_", 1)
    if bool(getattr(env_config, "no_goal_state", False)):
        reward_loss_cfg = getattr(symbolic_config, "reward_loss", None)
        if reward_loss_cfg is None or bool(getattr(reward_loss_cfg, "enabled", True)):
            raise ValueError("env.no_goal_state=True requires model.symbolic.reward_loss.enabled=False.")
        continue_loss_cfg = getattr(symbolic_config, "continue_loss", None)
        if continue_loss_cfg is None or bool(getattr(continue_loss_cfg, "enabled", True)):
            raise ValueError("env.no_goal_state=True requires model.symbolic.continue_loss.enabled=False.")

    if suite == "sokoban" and task == "custom":
        if "box_pos" not in obs_space.spaces:
            raise ValueError(
                "The Sokoban symbolic model needs env observations to expose 'box_pos'. "
                "Use the symbolic env config with include_box_pos=True."
            )
        return SokobanBoxSymbolicModel(env_config, symbolic_config, obs_space, sym_feat_size)

    if "agent_pos" not in obs_space.spaces:
        raise ValueError(
            "The symbolic model needs env observations to expose 'agent_pos'. "
            "Use the symbolic env config with include_agent_pos=True."
        )
    
    if suite == "minigrid" and task in {
        "empty_room",
        "empty_room_random",
        "empty_room_hidden_goal",
        "empty_room_hidden_goal_random",
    }:
        return MiniGridEmptySymbolicModel(env_config, symbolic_config, sym_feat_size)
    
    if suite == "minigrid" and task in {
        "fourrooms", 
        "fourrooms_hidden_goal"
    }:
        return MiniGridFourRoomsSymbolicModel(env_config, symbolic_config, sym_feat_size)
    
    if suite == "miniworld" and task in {
        "empty_room", 
        "empty_room_hidden_goal"}:
        return MiniWorldEmptyRoomSymbolicModel(env_config, symbolic_config, sym_feat_size)
    
    if suite == "miniworld" and task in {
        "fourrooms_discrete", 
        "fourrooms_discrete_hidden_goal"
    }:
        return MiniWorldFourRoomsDiscreteSymbolicModel(env_config, symbolic_config, sym_feat_size)
    if suite == "miniworld" and task in {
        "oneroom_binary",
        "oneroom_binary_hidden_goal",
        "onerooms6_binary",
        "onerooms6_binary_hidden_goal",
        "onerooms6fast_binary",
        "onerooms6fast_binary_hidden_goal",
        "fourrooms_binary",
        "fourrooms_binary_hidden_goal",
    }:
        return MiniWorldContinuousRoomSymbolicModel(env_config, symbolic_config, sym_feat_size)
    
    raise NotImplementedError(f"No symbolic task model is implemented for env task '{env_config.task}'.")

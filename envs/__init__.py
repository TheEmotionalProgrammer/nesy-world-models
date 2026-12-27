from . import parallel, wrappers


def make_envs(config):
    def env_constructor(idx):
        return lambda: make_env(config, idx)

    strategy = getattr(config, "parallel", "process")
    train_envs = parallel.ParallelEnv(env_constructor, config.env_num, config.device, strategy)
    eval_envs = parallel.ParallelEnv(env_constructor, config.eval_episode_num, config.device, strategy)
    obs_space = train_envs.observation_space
    act_space = train_envs.action_space
    return train_envs, eval_envs, obs_space, act_space


def make_env(config, id):
    suite, task = config.task.split("_", 1)
    if suite == "dmc":
        import envs.dmc as dmc

        env = dmc.DeepMindControl(task, config.action_repeat, config.size, seed=config.seed + id)
        env = wrappers.NormalizeActions(env)
    elif suite == "memorymaze":
        from envs.memorymaze import MemoryMaze

        env = MemoryMaze(task, seed=config.seed + id)
        env = wrappers.OneHotAction(env)
    elif suite == "crafter":
        import envs.crafter as crafter

        env = crafter.Crafter(task, config.size, seed=config.seed + id)
        env = wrappers.OneHotAction(env)
    elif suite == "minigrid":
        import envs.minigrid.minigrid as minigrid

        env = minigrid.MiniGrid(
            task,
            room_size=getattr(config, "room_size", 9),
            action_repeat=config.action_repeat,
            size=config.size,
            tile_size=config.tile_size,
            random_start=config.random_start,
            actions=config.actions,
            highlight=config.highlight,
            include_agent_pos=config.include_agent_pos,
            goal_visible=getattr(config, "goal_visible", None),
            goal_pos=getattr(config, "goal_pos", None),
            agent_start_pos=getattr(config, "agent_start_pos", None),
            agent_start_dir=getattr(config, "agent_start_dir", 0),
            room_width=getattr(config, "room_width", None),
            room_height=getattr(config, "room_height", None),
            doorway_width=getattr(config, "doorway_width", 1),
            reward_kind=getattr(config, "reward_kind", None),
            reward_outside_penalty=getattr(config, "reward_outside_penalty", 0.0),
            goal_reward=getattr(config, "goal_reward", 1.0),
            seed=config.seed + id,
        )
        env = wrappers.OneHotAction(env)
    elif suite == "miniworld":
        import envs.miniworld.miniworld as miniworld

        env = miniworld.MiniWorld(
            task,
            action_repeat=config.action_repeat,
            size=config.size,
            seed=config.seed + id,
            headless=getattr(config, "headless", None),
            time_limit=getattr(config, "time_limit", 100),
            discrete_width=getattr(config, "discrete_width", 5),
            discrete_height=getattr(config, "discrete_height", 5),
            room_width=getattr(config, "room_width", None),
            room_height=getattr(config, "room_height", None),
            doorway_width=getattr(config, "doorway_width", 1),
            forward_step=getattr(config, "forward_step", 1.0),
            turn_step=getattr(config, "turn_step", 90.0),
            room_size=getattr(config, "room_size", None),
            wall_gap=getattr(config, "wall_gap", 1.0),
            doorway_size=getattr(config, "doorway_size", 2.0),
            room_wall_textures=getattr(config, "room_wall_textures", None),
            include_agent_pos=getattr(config, "include_agent_pos", False),
            continuous_agent_pos=getattr(config, "continuous_agent_pos", False),
            random_start=getattr(config, "random_start", False),
            agent_start_pos=getattr(config, "agent_start_pos", (0, 0)),
            agent_start_dir=getattr(config, "agent_start_dir", 0),
            goal_pos=getattr(config, "goal_pos", None),
            previous_goal_pos=getattr(config, "previous_goal_pos", None),
            goal_visible=getattr(config, "goal_visible", True),
            reward_outside_penalty=getattr(config, "reward_outside_penalty", 0.0),
            goal_reward=getattr(config, "goal_reward", 1.0),
            goal_box_size=getattr(config, "goal_box_size", 0.8),
            agent_radius=getattr(config, "agent_radius", 0.4),
        )
        env = wrappers.OneHotAction(env)
    elif suite == "sokoban":
        import envs.sokoban.sokoban as sokoban

        env = sokoban.Sokoban(
            task,
            action_repeat=config.action_repeat,
            size=config.size,
            seed=config.seed + id,
            room_size=getattr(config, "room_size", (7, 7)),
            random_start=getattr(config, "random_start", False),
            random_box_start=getattr(config, "random_box_start", False),
            player_pos=getattr(config, "player_pos", (1, 1)),
            box_positions=getattr(config, "box_positions", None),
            goal_positions=getattr(config, "goal_positions", None),
            max_steps=getattr(config, "time_limit", 120),
            goal_visible=getattr(config, "goal_visible", True),
            allow_pull=getattr(config, "allow_pull", False),
            reward_kind=getattr(config, "reward_kind", "native"),
            reward_outside_penalty=getattr(config, "reward_outside_penalty", 0.0),
            goal_reward=getattr(config, "goal_reward", 1.0),
            place_bonus=getattr(config, "place_bonus", 0.0),
            remove_penalty=getattr(config, "remove_penalty", 0.0),
            include_box_pos=getattr(config, "include_box_pos", False),
        )
        env = wrappers.OneHotAction(env)
    else:
        raise NotImplementedError(suite)
    env = wrappers.TimeLimit(env, config.time_limit // config.action_repeat)
    return wrappers.Dtype(env)

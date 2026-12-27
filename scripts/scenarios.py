"""Planning challenges of the paper and their optimal plan lengths.

``PAPER_SCENARIOS`` are the challenges of Table 1. ``ALTERNATE_SCENARIOS`` are
the alternative challenges of the appendix.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class PaperScenario:
    key: str
    domain: str
    challenge: str
    optimal_length: int
    start_pos: tuple[float, float]
    start_dir: int | None = None
    goal_pos: tuple[float, float] | None = None
    room_width: int | None = None
    room_height: int | None = None
    doorway_width: int | None = None
    box_positions: tuple[tuple[int, int], ...] | None = None
    goal_positions: tuple[tuple[int, int], ...] | None = None
    forward_step: float | None = None
    turn_step: float | None = None
    goal_box_size: float | None = None
    agent_radius: float | None = None
    room_size: float | None = None
    wall_gap: float | None = None
    doorway_size: float | None = None


PAPER_SCENARIOS = (
    PaperScenario(
        key="minigrid-small-easy",
        domain="minigrid",
        challenge="Easy",
        optimal_length=2,
        start_pos=(3, 5),
        start_dir=2,
        goal_pos=(1, 5),
        room_width=3,
        room_height=3,
        doorway_width=1,
    ),
    PaperScenario(
        key="minigrid-small-medium",
        domain="minigrid",
        challenge="Medium",
        optimal_length=4,
        start_pos=(5, 5),
        start_dir=2,
        goal_pos=(1, 5),
        room_width=3,
        room_height=3,
        doorway_width=1,
    ),
    PaperScenario(
        key="minigrid-small-hard",
        domain="minigrid",
        challenge="Hard",
        optimal_length=8,
        start_pos=(5, 2),
        start_dir=1,
        goal_pos=(1, 5),
        room_width=3,
        room_height=3,
        doorway_width=1,
    ),
    PaperScenario(
        key="minigrid-large-easy",
        domain="minigrid",
        challenge="Easy",
        optimal_length=3,
        start_pos=(5, 8),
        start_dir=2,
        goal_pos=(2, 8),
        room_width=5,
        room_height=5,
        doorway_width=1,
    ),
    PaperScenario(
        key="minigrid-large-medium",
        domain="minigrid",
        challenge="Medium",
        optimal_length=6,
        start_pos=(8, 8),
        start_dir=2,
        goal_pos=(2, 8),
        room_width=5,
        room_height=5,
        doorway_width=1,
    ),
    PaperScenario(
        key="minigrid-large-hard",
        domain="minigrid",
        challenge="Hard",
        optimal_length=11,
        start_pos=(8, 4),
        start_dir=1,
        goal_pos=(2, 8),
        room_width=5,
        room_height=5,
        doorway_width=1,
    ),
    PaperScenario(
        key="miniworld-small-easy",
        domain="miniworld",
        challenge="Easy",
        optimal_length=3,
        start_pos=(0.0, 2.0),
        start_dir=2,
        goal_pos=(-2.0, 2.0),
        forward_step=0.3,
        turn_step=30.0,
        goal_box_size=0.8,
        agent_radius=0.4,
        room_size=3.0,
        wall_gap=0.5,
        doorway_size=1.25,
    ),
    PaperScenario(
        key="miniworld-small-medium",
        domain="miniworld",
        challenge="Medium",
        optimal_length=10,
        start_pos=(2.0, 2.0),
        start_dir=2,
        goal_pos=(-2.0, 2.0),
        forward_step=0.3,
        turn_step=30.0,
        goal_box_size=0.8,
        agent_radius=0.4,
        room_size=3.0,
        wall_gap=0.5,
        doorway_size=1.25,
    ),
    PaperScenario(
        key="miniworld-small-hard",
        domain="miniworld",
        challenge="Hard",
        optimal_length=16,
        start_pos=(2.0, 0.0),
        start_dir=1,
        goal_pos=(-2.0, 2.0),
        forward_step=0.3,
        turn_step=30.0,
        goal_box_size=0.8,
        agent_radius=0.4,
        room_size=3.0,
        wall_gap=0.5,
        doorway_size=1.25,
    ),
    PaperScenario(
        key="miniworld-large-easy",
        domain="miniworld",
        challenge="Easy",
        optimal_length=12,
        start_pos=(0.0, 2.0),
        start_dir=2,
        goal_pos=(-2.0, 2.0),
        forward_step=0.15,
        turn_step=15.0,
        goal_box_size=0.1,
        agent_radius=0.1,
        room_size=3.0,
        wall_gap=0.5,
        doorway_size=1.25,
    ),
    PaperScenario(
        key="miniworld-large-medium",
        domain="miniworld",
        challenge="Medium",
        optimal_length=25,
        start_pos=(2.0, 2.0),
        start_dir=2,
        goal_pos=(-2.0, 2.0),
        forward_step=0.15,
        turn_step=15.0,
        goal_box_size=0.1,
        agent_radius=0.1,
        room_size=3.0,
        wall_gap=0.5,
        doorway_size=1.25,
    ),
    PaperScenario(
        key="miniworld-large-hard",
        domain="miniworld",
        challenge="Hard",
        optimal_length=37,
        start_pos=(2.0, 0.0),
        start_dir=1,
        goal_pos=(-2.0, 2.0),
        forward_step=0.15,
        turn_step=15.0,
        goal_box_size=0.1,
        agent_radius=0.1,
        room_size=3.0,
        wall_gap=0.5,
        doorway_size=1.25,
    ),
    PaperScenario(
        key="sokoban-easy",
        domain="sokoban",
        challenge="Easy",
        optimal_length=3,
        start_pos=(3, 3),
        box_positions=((2, 1), (2, 3), (2, 5)),
        goal_positions=((2, 1), (2, 3), (1, 5)),
    ),
    PaperScenario(
        key="sokoban-medium",
        domain="sokoban",
        challenge="Medium",
        optimal_length=5,
        start_pos=(3, 3),
        box_positions=((2, 1), (2, 3), (2, 5)),
        goal_positions=((2, 1), (1, 3), (1, 5)),
    ),
    PaperScenario(
        key="sokoban-hard",
        domain="sokoban",
        challenge="Hard",
        optimal_length=11,
        start_pos=(3, 3),
        box_positions=((2, 1), (2, 3), (2, 5)),
        goal_positions=((1, 1), (1, 3), (1, 5)),
    ),
)


def _alternate_scenarios() -> tuple[PaperScenario, ...]:
    scenarios = []
    direction_reflection = {0: 2, 1: 1, 2: 0, 3: 3}
    for scenario in PAPER_SCENARIOS:
        if scenario.domain == "minigrid":
            axis_sum = 6 if scenario.room_width == 3 else 10
            scenarios.append(
                replace(
                    scenario,
                    key=f"alternate-{scenario.key}",
                    start_pos=(axis_sum - scenario.start_pos[0], scenario.start_pos[1]),
                    start_dir=direction_reflection[scenario.start_dir],
                    goal_pos=(axis_sum - scenario.goal_pos[0], scenario.goal_pos[1]),
                )
            )
        elif scenario.domain == "miniworld":
            scenarios.append(
                replace(
                    scenario,
                    key=f"alternate-{scenario.key}",
                    start_pos=(-scenario.start_pos[0], scenario.start_pos[1]),
                    start_dir=direction_reflection[scenario.start_dir],
                    goal_pos=(-scenario.goal_pos[0], scenario.goal_pos[1]),
                )
            )

    boxes = ((2, 1), (2, 3), (2, 5))
    scenarios.extend(
        (
            PaperScenario(
                key="alternate-sokoban-easy",
                domain="sokoban",
                challenge="Easy",
                optimal_length=1,
                start_pos=(3, 1),
                box_positions=boxes,
                goal_positions=((1, 1), (2, 3), (2, 5)),
            ),
            PaperScenario(
                key="alternate-sokoban-medium",
                domain="sokoban",
                challenge="Medium",
                optimal_length=5,
                start_pos=(3, 1),
                box_positions=boxes,
                goal_positions=((1, 1), (1, 3), (2, 5)),
            ),
            PaperScenario(
                key="alternate-sokoban-hard",
                domain="sokoban",
                challenge="Hard",
                optimal_length=9,
                start_pos=(3, 1),
                box_positions=boxes,
                goal_positions=((1, 1), (1, 3), (1, 5)),
            ),
        )
    )
    return tuple(scenarios)


ALTERNATE_SCENARIOS = _alternate_scenarios()

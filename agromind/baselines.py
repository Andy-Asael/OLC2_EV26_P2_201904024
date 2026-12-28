"""Estrategias de referencia para la comparación de agentes."""

import random
from collections.abc import Callable

from agromind.environment import Action, Observation

Policy = Callable[[Observation], Action]


def random_policy(climate_seed: int) -> Policy:
    rng = random.Random(climate_seed + 300_000)
    actions = tuple(Action)

    def choose(_observation: Observation) -> Action:
        return rng.choice(actions)

    return choose


def fixed_policy(_observation: Observation) -> Action:
    return Action.LOW


def threshold_policy(observation: Observation) -> Action:
    if observation.humidity < 45:
        return Action.MEDIUM
    return Action.NO_IRRIGATION

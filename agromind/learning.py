"""Agentes tabulares, política de exploración y entrenamiento."""

import random
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from itertools import product
from math import isfinite

from agromind.environment import (
    STATE_SHAPE,
    Action,
    Observation,
    Season,
    SeasonMetrics,
    State,
)

ACTIONS = tuple(Action)
STATES = tuple(product(*(range(size) for size in STATE_SHAPE)))


class Algorithm(str, Enum):
    Q_LEARNING = "q-learning"
    SARSA = "sarsa"


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    algorithm: Algorithm
    alpha: float = 0.1
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    episodes: int = 2_000
    agent_seed: int = 42

    def __post_init__(self) -> None:
        if not isinstance(self.algorithm, Algorithm):
            raise ValueError("Elegí el algoritmo Q-Learning o SARSA.")

        for name in ("alpha", "gamma", "epsilon_start", "epsilon_min", "epsilon_decay"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"{name} debe estar entre 0 y 1.")

        if self.epsilon_min > self.epsilon_start:
            raise ValueError("epsilon_min debe ser menor o igual a epsilon_start.")
        if type(self.episodes) is not int or not 2_000 <= self.episodes <= 100_000:
            raise ValueError("La cantidad de episodios debe estar entre 2000 y 100000.")
        if type(self.agent_seed) is not int:
            raise ValueError("La semilla del agente debe ser un entero.")


class QTable:
    def __init__(self) -> None:
        self._values = {state: [0.0] * len(ACTIONS) for state in STATES}

    def value(self, state: State, action: Action) -> float:
        return self._values[state][action]

    def max_value(self, state: State) -> float:
        return max(self._values[state])

    def greedy_action(self, state: State) -> Action:
        values = self._values[state]
        return Action(values.index(max(values)))

    def update(self, state: State, action: Action, target: float, alpha: float) -> None:
        values = self._values[state]
        values[action] += alpha * (target - values[action])

    def to_rows(self) -> list[list[float]]:
        return [self._values[state].copy() for state in STATES]

    @classmethod
    def from_rows(cls, rows: object) -> "QTable":
        if not isinstance(rows, list) or len(rows) != len(STATES):
            raise ValueError("La tabla Q debe contener 240 filas.")

        table = cls()
        for state, row in zip(STATES, rows):
            if not isinstance(row, list) or len(row) != len(ACTIONS):
                raise ValueError("Cada estado debe tener cuatro valores Q.")
            if not all(type(value) in (int, float) and isfinite(value) for value in row):
                raise ValueError("Los valores Q deben ser números finitos.")
            table._values[state] = [float(value) for value in row]
        return table


@dataclass(frozen=True, slots=True)
class TrainedAgent:
    config: TrainingConfig
    table: QTable

    def choose_action(self, observation: Observation) -> Action:
        return self.table.greedy_action(observation.state)


@dataclass(frozen=True, slots=True)
class TrainingEpisode:
    number: int
    climate_seed: int
    epsilon: float
    metrics: SeasonMetrics


@dataclass(frozen=True, slots=True)
class TrainingRun:
    agent: TrainedAgent
    episodes: tuple[TrainingEpisode, ...]


def _training_action(
    table: QTable, state: State, epsilon: float, rng: random.Random
) -> Action:
    if rng.random() < epsilon:
        return rng.choice(ACTIONS)
    return table.greedy_action(state)


def _train_season(
    season: Season, table: QTable, config: TrainingConfig, epsilon: float, rng: random.Random
) -> SeasonMetrics:
    observation = season.observation
    assert observation is not None
    state = observation.state
    action = _training_action(table, state, epsilon, rng)

    while True:
        step = season.step(action)
        if step.next_observation is None:
            table.update(state, action, step.reward, config.alpha)
            return step.metrics

        next_state = step.next_observation.state
        if config.algorithm == Algorithm.SARSA:
            # SARSA elige la acción antes de actualizar y la conserva para el otro día.
            next_action = _training_action(table, next_state, epsilon, rng)
            target = step.reward + config.gamma * table.value(next_state, next_action)
            table.update(state, action, target, config.alpha)
        else:
            target = step.reward + config.gamma * table.max_value(next_state)
            table.update(state, action, target, config.alpha)
            next_action = _training_action(table, next_state, epsilon, rng)

        state, action = next_state, next_action


def train(
    config: TrainingConfig, on_episode: Callable[[TrainingEpisode], None] | None = None
) -> TrainingRun:
    table = QTable()
    rng = random.Random(config.agent_seed)
    epsilon = config.epsilon_start
    episodes = []

    for climate_seed in range(config.episodes):
        metrics = _train_season(Season(climate_seed), table, config, epsilon, rng)
        episode = TrainingEpisode(climate_seed + 1, climate_seed, epsilon, metrics)
        episodes.append(episode)
        if on_episode is not None:
            on_episode(episode)

        epsilon = max(config.epsilon_min, epsilon * config.epsilon_decay)

    return TrainingRun(TrainedAgent(config, table), tuple(episodes))

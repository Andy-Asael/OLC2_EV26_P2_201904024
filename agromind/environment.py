"""Reglas diarias de la parcela virtual de papa."""

import random
from bisect import bisect_right
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum, IntEnum

SEASON_DAYS = 90
PHASE_DAYS = 30
State = tuple[int, int, int, int]
STATE_FIELDS = ("fase", "nivel_humedad", "clima", "nivel_salud")
HUMIDITY_CUTS = (30, 45, 76, 86)
HEALTH_CUTS = (25, 50, 70)


class Weather(IntEnum):
    SUNNY = 0
    CLOUDY = 1
    LIGHT_RAIN = 2
    HEAVY_RAIN = 3


STATE_SHAPE = (
    SEASON_DAYS // PHASE_DAYS,
    len(HUMIDITY_CUTS) + 1,
    len(Weather),
    len(HEALTH_CUTS) + 1,
)
WEATHER_WEIGHTS = (45, 30, 15, 10)
WEATHER_EFFECTS = {
    Weather.SUNNY: (0, 8),
    Weather.CLOUDY: (0, 5),
    Weather.LIGHT_RAIN: (5, 3),
    Weather.HEAVY_RAIN: (10, 2),
}


class Action(IntEnum):
    NO_IRRIGATION = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3

    @property
    def millimeters(self) -> int:
        return 5 * self


class EndReason(str, Enum):
    DEATH = "muerte"
    COMPLETED = "temporada_completada"


@dataclass(frozen=True, slots=True)
class Observation:
    day: int
    humidity: int
    health: int
    weather: Weather

    @property
    def phase(self) -> int:
        return (self.day - 1) // PHASE_DAYS

    @property
    def state(self) -> State:
        humidity_level = bisect_right(HUMIDITY_CUTS, self.humidity)
        health_level = bisect_right(HEALTH_CUTS, self.health)
        return self.phase, humidity_level, int(self.weather), health_level


Policy = Callable[[Observation], Action]


@dataclass(frozen=True, slots=True)
class SeasonMetrics:
    days: int = 0
    humidity: int = 50
    health: int = 80
    growth: float = 0.0
    water: int = 0
    total_reward: float = 0.0
    optimal_days: int = 0
    end: EndReason | None = None

    @property
    def survived(self) -> bool:
        return self.end == EndReason.COMPLETED


@dataclass(frozen=True, slots=True)
class StepResult:
    observation: Observation
    action: Action
    daily_reward: int
    terminal_bonus: float
    metrics: SeasonMetrics
    next_observation: Observation | None

    @property
    def reward(self) -> float:
        return self.daily_reward + self.terminal_bonus


def _clip(value: int) -> int:
    return max(0, min(100, value))


def _humidity_effect(humidity: int) -> tuple[int, int]:
    """Devuelve el cambio de salud y la recompensa por humedad."""
    if 45 <= humidity <= 75:
        return 3, 5
    if 30 <= humidity <= 85:
        return 1, 2
    if 20 <= humidity <= 95:
        return -3, -3
    return -6, -8


def _growth_increment(humidity: int, health: int) -> float:
    if health == 0:
        return 0.0
    if 45 <= humidity <= 75 and health >= 70:
        return 2.0
    if 30 <= humidity <= 85 and health >= 40:
        return 1.0
    return 0.2


class Season:
    def __init__(
        self, seed: int, *, weather_sequence: Sequence[int] | None = None
    ) -> None:
        self.reset(seed, weather_sequence=weather_sequence)

    def reset(
        self, seed: int, *, weather_sequence: Sequence[int] | None = None
    ) -> Observation:
        if weather_sequence is None:
            weather = tuple(
                random.Random(seed).choices(
                    tuple(Weather), weights=WEATHER_WEIGHTS, k=SEASON_DAYS
                )
            )
        else:
            if len(weather_sequence) != SEASON_DAYS:
                raise ValueError("Una temporada requiere 90 climas.")
            weather = tuple(Weather(code) for code in weather_sequence)
        self._weather = weather
        self._metrics = SeasonMetrics()
        return self._observe()

    def _observe(self) -> Observation:
        day = self._metrics.days + 1
        return Observation(
            day, self._metrics.humidity, self._metrics.health, self._weather[day - 1]
        )

    @property
    def observation(self) -> Observation | None:
        if self._metrics.end is not None:
            return None
        return self._observe()

    @property
    def metrics(self) -> SeasonMetrics:
        return self._metrics

    def step(self, action: Action | int) -> StepResult:
        observation = self.observation
        if observation is None:
            raise RuntimeError("La temporada terminó. Reiniciala para continuar.")

        action = Action(action)
        rain, evaporation = WEATHER_EFFECTS[observation.weather]
        humidity = _clip(observation.humidity + action.millimeters + rain - evaporation)
        health_delta, humidity_reward = _humidity_effect(humidity)
        health = _clip(observation.health + health_delta)
        growth = round(self._metrics.growth + _growth_increment(humidity, health), 1)
        water = self._metrics.water + action.millimeters

        health_reward = 0
        if health > observation.health:
            health_reward = 2
        elif health < observation.health:
            health_reward = -2
        daily_reward = humidity_reward + health_reward - int(action)

        # Si el cultivo muere en el día 90, prevalece la penalización por muerte.
        end = None
        terminal_bonus = 0.0
        if health == 0:
            end = EndReason.DEATH
            terminal_bonus = -30.0
        elif observation.day == SEASON_DAYS:
            end = EndReason.COMPLETED
            terminal_bonus = 20 + 0.5 * growth

        self._metrics = SeasonMetrics(
            days=observation.day,
            humidity=humidity,
            health=health,
            growth=growth,
            water=water,
            total_reward=self._metrics.total_reward + (daily_reward + terminal_bonus),
            optimal_days=self._metrics.optimal_days + int(45 <= humidity <= 75),
            end=end,
        )
        return StepResult(
            observation=observation,
            action=action,
            daily_reward=daily_reward,
            terminal_bonus=terminal_bonus,
            metrics=self._metrics,
            next_observation=self.observation,
        )

def run_season(seed: int, policy: Policy) -> SeasonMetrics:
    season = Season(seed)
    while (observation := season.observation) is not None:
        season.step(policy(observation))
    return season.metrics

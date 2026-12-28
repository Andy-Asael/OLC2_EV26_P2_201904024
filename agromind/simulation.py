"""Temporadas interactivas y registro diario de las decisiones."""

from agromind.environment import SEASON_DAYS, Policy, Season, StepResult
from agromind.reports import season_metrics_row

MAX_GROWTH = SEASON_DAYS * 2
TRACE_FIELDS = (
    "agent", "climate_seed", "day", "phase", "humidity_level", "weather", "health_level",
    "previous_humidity", "previous_health", "action", "irrigation_mm", "humidity",
    "health", "growth", "water_mm", "daily_reward", "terminal_bonus", "reward",
    "total_reward", "end",
)


class Simulation:
    def __init__(self, agent: str, seed: int, policy: Policy) -> None:
        self.agent = agent
        self.seed = seed
        self._policy = policy
        self._season = Season(seed)
        self._steps: list[StepResult] = []

    def advance(self, *, complete: bool = False) -> dict:
        while (observation := self._season.observation) is not None:
            self._steps.append(self._season.step(self._policy(observation)))
            if not complete:
                break
        return self.snapshot()

    def records(self) -> list[dict[str, str | int | float]]:
        rows = []
        for step in self._steps:
            observation = step.observation
            phase, humidity_level, weather, health_level = observation.state
            metrics = step.metrics
            rows.append({
                "agent": self.agent, "climate_seed": self.seed, "day": observation.day,
                "phase": phase, "humidity_level": humidity_level, "weather": weather,
                "health_level": health_level, "previous_humidity": observation.humidity,
                "previous_health": observation.health, "action": int(step.action),
                "irrigation_mm": step.action.millimeters, "humidity": metrics.humidity,
                "health": metrics.health, "growth": metrics.growth, "water_mm": metrics.water,
                "daily_reward": step.daily_reward, "terminal_bonus": step.terminal_bonus,
                "reward": step.reward, "total_reward": metrics.total_reward,
                "end": metrics.end.value if metrics.end else "en_curso",
            })
        return rows

    def snapshot(self) -> dict:
        observation = self._season.observation
        current = None
        if observation is not None:
            current = {
                "day": observation.day, "phase": observation.phase, "weather": int(observation.weather)
            }
        metrics = self._season.metrics
        return {
            "agent": self.agent, "seed": self.seed, "current": current, "length": SEASON_DAYS,
            "max_growth": MAX_GROWTH, "humidity": metrics.humidity,
            "metrics": season_metrics_row(metrics),
            "end": metrics.end.value if metrics.end else None, "records": self.records(),
        }

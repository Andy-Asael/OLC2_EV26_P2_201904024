"""Evaluación de políticas con semillas climáticas comunes."""

from collections.abc import Callable
from dataclasses import dataclass
from statistics import fmean

from agromind.baselines import fixed_policy, random_policy, threshold_policy
from agromind.environment import Policy, SeasonMetrics, run_season
from agromind.learning import Algorithm, TrainedAgent

VALIDATION_SEEDS = range(100_000, 100_100)
TEST_SEEDS = range(200_000, 200_100)
AGENT_LABELS = {
    "q-learning": "Q-Learning",
    "sarsa": "SARSA",
    "aleatorio": "Aleatorio",
    "fijo": "Riego fijo",
    "umbral": "Riego por umbral",
}


@dataclass(frozen=True, slots=True)
class EvaluatedSeason:
    climate_seed: int
    metrics: SeasonMetrics


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    seasons: int
    mean_reward: float
    mean_growth: float
    mean_health: float
    mean_water_mm: float
    survival_pct: float
    mean_optimal_days: float
    mean_days: float


@dataclass(frozen=True, slots=True)
class Evaluation:
    agent: str
    seasons: tuple[EvaluatedSeason, ...]

    @property
    def summary(self) -> EvaluationSummary:
        metrics = tuple(season.metrics for season in self.seasons)
        return EvaluationSummary(
            seasons=len(metrics),
            mean_reward=fmean(season.total_reward for season in metrics),
            mean_growth=fmean(season.growth for season in metrics),
            mean_health=fmean(season.health for season in metrics),
            mean_water_mm=fmean(season.water for season in metrics),
            survival_pct=100 * sum(season.survived for season in metrics) / len(metrics),
            mean_optimal_days=fmean(season.optimal_days for season in metrics),
            mean_days=fmean(season.days for season in metrics),
        )


def _evaluate(
    agent: str, seeds: range, policy_for_seed: Callable[[int], Policy]
) -> Evaluation:
    seasons = tuple(
        EvaluatedSeason(seed, run_season(seed, policy_for_seed(seed))) for seed in seeds
    )
    return Evaluation(agent, seasons)


def evaluate_agent(agent: TrainedAgent, seeds: range) -> Evaluation:
    return _evaluate(agent.config.algorithm.value, seeds, lambda _seed: agent.choose_action)


def evaluate_five_agents(
    q_learning: TrainedAgent, sarsa: TrainedAgent
) -> tuple[Evaluation, ...]:
    if q_learning.config.algorithm != Algorithm.Q_LEARNING:
        raise ValueError("Elegí un modelo Q-Learning para la primera política entrenada.")
    if sarsa.config.algorithm != Algorithm.SARSA:
        raise ValueError("Elegí un modelo SARSA para la segunda política entrenada.")

    return (
        evaluate_agent(q_learning, TEST_SEEDS),
        evaluate_agent(sarsa, TEST_SEEDS),
        _evaluate("aleatorio", TEST_SEEDS, random_policy),
        _evaluate("fijo", TEST_SEEDS, lambda _seed: fixed_policy),
        _evaluate("umbral", TEST_SEEDS, lambda _seed: threshold_policy),
    )

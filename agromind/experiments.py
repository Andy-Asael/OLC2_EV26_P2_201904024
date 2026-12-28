"""Entrenamiento, selección por validación y prueba final."""

from collections.abc import Callable
from dataclasses import dataclass, replace

from agromind.evaluation import Evaluation, VALIDATION_SEEDS, evaluate_agent, evaluate_five_agents
from agromind.learning import Algorithm, TrainingConfig, TrainingRun, train

CONFIGURATION_LABELS = {
    "inicial": "Inicial",
    "alpha-020": "Alfa 0.20",
    "gamma-090": "Gamma 0.90",
}


@dataclass(frozen=True, slots=True)
class Trial:
    configuration: str
    training: TrainingRun
    validation: Evaluation

    @property
    def algorithm(self) -> Algorithm:
        return self.training.agent.config.algorithm


@dataclass(frozen=True, slots=True)
class Experiment:
    trials: tuple[Trial, ...]
    selected: tuple[Trial, Trial]
    final: tuple[Evaluation, ...]


def _compare_configurations(
    initial: TrainingConfig,
    on_trial: Callable[[str, TrainingConfig], None] | None,
) -> tuple[Trial, ...]:
    configurations = (
        ("inicial", initial),
        ("alpha-020", replace(initial, alpha=0.20)),
        ("gamma-090", replace(initial, gamma=0.90)),
    )
    trials = []
    for name, config in configurations:
        if on_trial is not None:
            on_trial(name, config)
        training = train(config)
        validation = evaluate_agent(training.agent, VALIDATION_SEEDS)
        trials.append(Trial(name, training, validation))
    return tuple(trials)


def run_experiment(
    episodes: int = 2_000,
    agent_seed: int = 42,
    on_trial: Callable[[str, TrainingConfig], None] | None = None,
) -> Experiment:
    q_trials = _compare_configurations(
        TrainingConfig(Algorithm.Q_LEARNING, episodes=episodes, agent_seed=agent_seed),
        on_trial,
    )
    sarsa_trials = _compare_configurations(
        TrainingConfig(Algorithm.SARSA, episodes=episodes, agent_seed=agent_seed),
        on_trial,
    )
    best_q = max(q_trials, key=lambda trial: trial.validation.summary.mean_reward)
    best_sarsa = max(sarsa_trials, key=lambda trial: trial.validation.summary.mean_reward)
    final = evaluate_five_agents(best_q.training.agent, best_sarsa.training.agent)
    return Experiment(q_trials + sarsa_trials, (best_q, best_sarsa), final)

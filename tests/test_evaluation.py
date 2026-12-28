import random
import unittest
from unittest.mock import patch

from agromind.environment import Action, EndReason, SeasonMetrics, run_season
from agromind.evaluation import (
    TEST_SEEDS,
    VALIDATION_SEEDS,
    EvaluatedSeason,
    Evaluation,
    evaluate_agent,
    evaluate_five_agents,
)
from agromind.experiments import run_experiment
from agromind.learning import Algorithm, QTable, TrainedAgent, TrainingConfig, TrainingRun


def new_agent(algorithm: Algorithm) -> TrainedAgent:
    return TrainedAgent(TrainingConfig(algorithm), QTable())


class EvaluationTests(unittest.TestCase):
    def test_summary_includes_early_deaths(self) -> None:
        alive = SeasonMetrics(
            days=90, total_reward=300, growth=150, health=90, water=240,
            optimal_days=70, end=EndReason.COMPLETED,
        )
        dead = SeasonMetrics(
            days=20, total_reward=-40, growth=20, health=0, water=60,
            optimal_days=8, end=EndReason.DEATH,
        )
        with patch("agromind.evaluation.run_season", side_effect=[alive, dead]):
            evaluation = evaluate_agent(new_agent(Algorithm.SARSA), range(100_000, 100_002))

        summary = evaluation.summary
        self.assertEqual(summary.seasons, 2)
        self.assertEqual(summary.mean_reward, 130)
        self.assertEqual(summary.mean_growth, 85)
        self.assertEqual(summary.mean_health, 45)
        self.assertEqual(summary.mean_water_mm, 150)
        self.assertEqual(summary.survival_pct, 50)
        self.assertEqual(summary.mean_optimal_days, 39)
        self.assertEqual(summary.mean_days, 55)

    def test_five_agents_share_test_seeds_and_keep_tables_fixed(self) -> None:
        q_learning = new_agent(Algorithm.Q_LEARNING)
        sarsa = new_agent(Algorithm.SARSA)
        q_before, sarsa_before = q_learning.table.to_rows(), sarsa.table.to_rows()
        evaluations = evaluate_five_agents(q_learning, sarsa)

        self.assertEqual(
            [evaluation.agent for evaluation in evaluations],
            ["q-learning", "sarsa", "aleatorio", "fijo", "umbral"],
        )
        for evaluation in evaluations:
            with self.subTest(agent=evaluation.agent):
                self.assertEqual(
                    [season.climate_seed for season in evaluation.seasons], list(TEST_SEEDS)
                )
        for season in evaluations[2].seasons[:3]:
            rng = random.Random(season.climate_seed + 300_000)
            reference = run_season(season.climate_seed, lambda _: Action(rng.randrange(4)))
            self.assertEqual(season.metrics, reference)
        self.assertEqual(q_learning.table.to_rows(), q_before)
        self.assertEqual(sarsa.table.to_rows(), sarsa_before)


class ExperimentTests(unittest.TestCase):
    def test_selects_both_configurations_by_validation_before_testing(self) -> None:
        training_configs = []
        events = []

        def record_training(config) -> TrainingRun:
            training_configs.append(config)
            return TrainingRun(TrainedAgent(config, QTable()), ())

        def score_validation(agent, seeds) -> Evaluation:
            self.assertEqual(seeds, VALIDATION_SEEDS)
            events.append("validation")
            config = agent.config
            if config.algorithm == Algorithm.Q_LEARNING:
                reward = 90 if config.alpha == 0.20 else 50
            else:
                reward = 80 if config.gamma == 0.90 else 40
            metrics = SeasonMetrics(total_reward=reward, water=500 if reward >= 80 else 0)
            return Evaluation(config.algorithm.value, (EvaluatedSeason(seeds.start, metrics),))

        def test_selected(q_learning, sarsa) -> tuple:
            events.append("test")
            self.assertEqual(q_learning.config.alpha, 0.20)
            self.assertEqual(sarsa.config.gamma, 0.90)
            return ()

        with (
            patch("agromind.experiments.train", side_effect=record_training),
            patch("agromind.experiments.evaluate_agent", side_effect=score_validation),
            patch("agromind.experiments.evaluate_five_agents", side_effect=test_selected),
        ):
            experiment = run_experiment()

        self.assertEqual(events, ["validation"] * 6 + ["test"])
        self.assertEqual(len(training_configs), 6)
        self.assertTrue(all(config.episodes == 2000 for config in training_configs))
        self.assertTrue(all(config.agent_seed == 42 for config in training_configs))
        self.assertEqual(
            [trial.configuration for trial in experiment.selected], ["alpha-020", "gamma-090"]
        )


if __name__ == "__main__":
    unittest.main()

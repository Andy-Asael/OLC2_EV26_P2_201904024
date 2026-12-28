import random
import unittest
from unittest.mock import Mock, call, patch

from agromind.environment import (
    Action,
    EndReason,
    Observation,
    Season,
    SeasonMetrics,
    StepResult,
    Weather,
)
from agromind.learning import (
    Algorithm,
    QTable,
    TrainedAgent,
    TrainingConfig,
    _train_season,
    _training_action,
)


class LearningTests(unittest.TestCase):
    def test_zero_table_and_greedy_ties(self) -> None:
        table = QTable()
        self.assertEqual(table.to_rows(), [[0.0] * 4 for _ in range(240)])
        observation = Observation(1, 50, 80, Weather.SUNNY)
        self.assertEqual(table.greedy_action(observation.state), Action.NO_IRRIGATION)
        table.update(observation.state, Action.MEDIUM, 6.0, 1.0)
        table.update(observation.state, Action.HIGH, 6.0, 1.0)

        agent = TrainedAgent(TrainingConfig(Algorithm.Q_LEARNING), table)
        saved = table.to_rows()
        self.assertEqual(agent.choose_action(observation), Action.MEDIUM)
        self.assertEqual(table.to_rows(), saved)

    def test_full_exploration_can_choose_all_actions(self) -> None:
        rng = random.Random(42)
        table = QTable()
        state = (0, 2, 0, 3)
        table.update(state, Action.LOW, 12.0, 1.0)
        explored = {_training_action(table, state, 1.0, rng) for _ in range(40)}
        self.assertEqual(explored, set(Action))
        self.assertEqual(_training_action(table, state, 0.0, rng), Action.LOW)

    def test_algorithms_reproduce_the_numeric_example(self) -> None:
        current = Observation(1, 50, 80, Weather.SUNNY)
        following = Observation(2, 52, 83, Weather.CLOUDY)
        action = Action.MEDIUM
        first = StepResult(current, action, 5, 0, SeasonMetrics(days=1), following)
        terminal = StepResult(
            following, action, -10, -30, SeasonMetrics(days=2, end=EndReason.DEATH), None
        )
        for algorithm, expected in ((Algorithm.Q_LEARNING, 2.87), (Algorithm.SARSA, 2.68)):
            with self.subTest(algorithm=algorithm):
                season = Mock(spec=Season)
                season.observation = current
                season.step.side_effect = [first, terminal]
                table = QTable()
                table.update(current.state, action, 2.0, 1.0)
                for next_action, value in zip(Action, (2, 6, 4, 1)):
                    table.update(following.state, next_action, value, 1.0)

                config = TrainingConfig(algorithm)
                with patch("agromind.learning._training_action", return_value=action) as choose:
                    _train_season(season, table, config, 0.2, random.Random(42))

                self.assertAlmostEqual(table.value(current.state, action), expected)
                self.assertEqual(choose.call_count, 2)
                self.assertEqual(season.step.call_args_list, [call(action), call(action)])

    def test_terminal_reward_does_not_bootstrap(self) -> None:
        observation = Observation(16, 3, 4, Weather.SUNNY)
        action = Action.NO_IRRIGATION
        terminal = StepResult(
            observation, action, -10, -30,
            SeasonMetrics(days=16, health=0, end=EndReason.DEATH), None,
        )
        for algorithm in Algorithm:
            with self.subTest(algorithm=algorithm):
                season = Mock(spec=Season)
                season.observation = observation
                season.step.return_value = terminal
                table = QTable()
                table.update(observation.state, action, 2.0, 1.0)

                config = TrainingConfig(algorithm)
                _train_season(season, table, config, 0.0, random.Random(42))
                self.assertAlmostEqual(table.value(observation.state, action), -2.2)
                season.step.assert_called_once_with(action)

    def test_sarsa_carries_its_action_when_state_repeats(self) -> None:
        current = Observation(1, 50, 80, Weather.SUNNY)
        following = Observation(2, 52, 83, Weather.SUNNY)
        self.assertEqual(current.state, following.state)
        first = StepResult(
            current, Action.NO_IRRIGATION, -3, 0, SeasonMetrics(days=1), following
        )
        terminal = StepResult(
            following, Action.NO_IRRIGATION, -10, -30,
            SeasonMetrics(days=2, end=EndReason.DEATH), None,
        )
        expected = {Algorithm.Q_LEARNING: Action.LOW, Algorithm.SARSA: Action.NO_IRRIGATION}
        for algorithm, next_action in expected.items():
            with self.subTest(algorithm=algorithm):
                season = Mock(spec=Season)
                season.observation = current
                season.step.side_effect = [first, terminal]
                config = TrainingConfig(algorithm)
                _train_season(season, QTable(), config, 0.0, random.Random(42))
                self.assertEqual(
                    season.step.call_args_list, [call(Action.NO_IRRIGATION), call(next_action)]
                )

    def test_invalid_training_config(self) -> None:
        for fields in (
            {"alpha": float("nan")},
            {"gamma": 1.01},
            {"epsilon_start": 0.2, "epsilon_min": 0.3},
            {"episodes": 1999},
            {"episodes": 100_001},
            {"agent_seed": 42.5},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                TrainingConfig(Algorithm.SARSA, **fields)


if __name__ == "__main__":
    unittest.main()

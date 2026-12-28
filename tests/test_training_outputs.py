import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from agromind.environment import Action, EndReason, Observation, SeasonMetrics, Weather
from agromind.learning import (
    Algorithm,
    QTable,
    TrainedAgent,
    TrainingConfig,
    TrainingEpisode,
    TrainingRun,
)
from agromind.persistence import load_agent, save_agent
from agromind.reports import save_training_run


class TrainingOutputTests(unittest.TestCase):
    def test_outputs_keep_the_configuration_policy_and_episode_metrics(self) -> None:
        observation = Observation(1, 50, 80, Weather.SUNNY)
        table = QTable()
        table.update(observation.state, Action.MEDIUM, 2.68, 1.0)
        agent = TrainedAgent(TrainingConfig(Algorithm.SARSA), table)
        metrics = SeasonMetrics(
            days=90, health=100, growth=170.2, water=310, total_reward=462.1,
            optimal_days=81, end=EndReason.COMPLETED,
        )
        run = TrainingRun(agent, (TrainingEpisode(1, 0, 1.0, metrics),))

        with TemporaryDirectory() as scratch:
            folder = Path(scratch) / "sarsa"
            save_training_run(folder, run)
            loaded = load_agent(folder / "agente.json")
            with (folder / "entrenamiento.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))

            with self.assertRaises(FileExistsError):
                save_training_run(folder, run)

        self.assertEqual(loaded.config, agent.config)
        self.assertEqual(loaded.table.to_rows(), agent.table.to_rows())
        self.assertEqual(loaded.choose_action(observation), Action.MEDIUM)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["algorithm"], "sarsa")
        self.assertEqual(rows[0]["agent_seed"], "42")
        self.assertEqual(rows[0]["climate_seed"], "0")
        self.assertEqual(rows[0]["days"], "90")
        self.assertEqual(rows[0]["total_reward"], "462.1")
        self.assertEqual(rows[0]["water_mm"], "310")
        self.assertEqual(rows[0]["survived"], "1")
        self.assertEqual(rows[0]["optimal_days"], "81")

    def test_incompatible_or_corrupt_table_is_rejected(self) -> None:
        agent = TrainedAgent(TrainingConfig(Algorithm.Q_LEARNING), QTable())
        with TemporaryDirectory() as scratch:
            model = Path(scratch) / "agente.json"
            save_agent(model, agent)
            original = model.read_text(encoding="utf-8")
            for defective_row in ([0, 0, 0], [float("nan"), 0, 0, 0], [False, 0, 0, 0]):
                with self.subTest(row=defective_row):
                    data = json.loads(original)
                    data["q_values"][0] = defective_row
                    model.write_text(json.dumps(data), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_agent(model)

            data = json.loads(original)
            data["state_fields"].reverse()
            model.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_agent(model)


if __name__ == "__main__":
    unittest.main()

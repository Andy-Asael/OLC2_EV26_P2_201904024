import csv
import io
import json
import unittest
from http import HTTPStatus
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from unittest.mock import patch

from agromind.environment import EndReason, SeasonMetrics
from agromind.learning import QTable, TrainedAgent, TrainingEpisode, TrainingRun
from agromind.local_app import LocalApp
from agromind.web import WebApplication


class WebTests(unittest.TestCase):
    def setUp(self) -> None:
        self.scratch = TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.app = WebApplication(LocalApp(Path(self.scratch.name)))

    def post(self, path: str, data: object):
        return self.app.dispatch("POST", path, json.dumps(data).encode("utf-8"))

    def test_trace_uses_the_day_and_state_before_the_action(self) -> None:
        self.post("/api/season/start", {"agent": "umbral", "seed": 200000})
        first = json.loads(self.post("/api/season/advance", {"complete": False}).body)
        self.assertEqual(first["current"]["day"], 2)
        self.assertEqual(first["records"][0]["day"], 1)
        self.assertEqual(first["records"][0]["previous_humidity"], 50)
        self.assertEqual(first["records"][0]["humidity_level"], 2)
        self.assertEqual(first["records"][0]["irrigation_mm"], 0)

        final = json.loads(self.post("/api/season/advance", {"complete": True}).body)
        self.assertEqual(final["end"], EndReason.COMPLETED.value)
        self.assertIsNone(final["current"])
        self.assertEqual(len(final["records"]), 90)
        self.assertGreater(final["records"][-1]["terminal_bonus"], 0)

        download = self.app.dispatch("GET", "/api/season.csv")
        csv_rows = list(csv.DictReader(io.StringIO(download.body.decode("utf-8"))))
        self.assertEqual(download.filename, "trazabilidad_diaria.csv")
        self.assertEqual([int(row["day"]) for row in csv_rows], list(range(1, 91)))
        self.assertAlmostEqual(sum(float(row["reward"]) for row in csv_rows),
                               final["metrics"]["total_reward"])
        self.assertEqual(csv_rows[-1]["end"], EndReason.COMPLETED.value)

        repeated = json.loads(self.post("/api/season/advance", {"complete": True}).body)
        self.assertEqual(repeated["records"], final["records"])
        restarted = json.loads(self.post("/api/season/start", {"agent": "umbral", "seed": 200000}).body)
        self.assertEqual(restarted["records"], [])
        self.assertEqual(restarted["current"]["day"], 1)

    def test_model_loading_validates_schema(self) -> None:
        missing = self.post("/api/season/start", {"agent": "q-learning", "seed": 0})
        self.assertEqual(missing.status, HTTPStatus.CONFLICT)
        model_path = Path(__file__).resolve().parents[1] / "evidencia" / "modelos" / "q-learning.json"
        model = json.loads(model_path.read_text(encoding="utf-8"))
        invalid = {**model, "state_shape": [1, 2, 3, 4]}
        self.assertEqual(self.post("/api/models", {"model": invalid}).status, HTTPStatus.BAD_REQUEST)
        loaded = self.post("/api/models", {"model": model})
        self.assertEqual(loaded.status, HTTPStatus.OK)
        self.assertEqual(json.loads(loaded.body)["q-learning"]["source"], "archivo")
        ready = self.post("/api/season/start", {"agent": "q-learning", "seed": 0})
        self.assertEqual(ready.status, HTTPStatus.OK)

    def test_training_runs_in_background_and_exposes_a_reloadable_model(self) -> None:
        started = Event()
        finish = Event()
        self.addCleanup(finish.set)
        episode = TrainingEpisode(1, 0, 1.0, SeasonMetrics(total_reward=40))

        def train_sample(config, on_episode):
            on_episode(episode)
            started.set()
            if not finish.wait(5):
                raise RuntimeError("El entrenamiento de prueba no recibió la señal para terminar.")
            return TrainingRun(TrainedAgent(config, QTable()), (episode,))

        with patch("agromind.local_app.train", side_effect=train_sample):
            accepted = self.post("/api/training", {"algorithm": "sarsa"})
            self.assertEqual(accepted.status, HTTPStatus.ACCEPTED)
            self.assertTrue(started.wait(2))
            state = json.loads(self.app.dispatch("GET", "/api/training").body)
            self.assertEqual(state["training"]["status"], "running")
            self.assertEqual(state["training"]["completed"], 1)
            self.assertEqual(state["training"]["reward"], 40)
            self.assertEqual(self.post("/api/training", {"algorithm": "q-learning"}).status,
                             HTTPStatus.CONFLICT)
            finish.set()

            deadline = monotonic() + 2
            while monotonic() < deadline:
                state = json.loads(self.app.dispatch("GET", "/api/training").body)
                if state["training"]["status"] == "completed":
                    break
                sleep(0.02)

        self.assertEqual(state["training"]["status"], "completed")
        self.assertEqual(state["models"]["sarsa"]["source"], "entrenamiento")
        download = self.app.dispatch("GET", "/api/training/model.json")
        self.assertEqual(download.filename, "sarsa.json")
        self.assertEqual(self.post("/api/models", {"model": json.loads(download.body)}).status,
                         HTTPStatus.OK)
        self.assertEqual(self.app.dispatch("GET", "/api/training/episodes.csv").status,
                         HTTPStatus.OK)

    def test_evaluation_exports_the_same_csv_as_the_command(self) -> None:
        self.assertEqual(self.post("/api/evaluation", {}).status, HTTPStatus.CONFLICT)
        app = WebApplication(LocalApp())
        compared = app.dispatch("POST", "/api/evaluation", b"{}")
        self.assertEqual(compared.status, HTTPStatus.OK)
        rows = json.loads(compared.body)
        self.assertEqual([row["seasons"] for row in rows], [100] * 5)
        evidence = Path(__file__).resolve().parents[1] / "evidencia"
        self.assertEqual(app.dispatch("GET", "/api/evaluation/summary.csv").body,
                         (evidence / "prueba_final.csv").read_bytes())
        self.assertEqual(app.dispatch("GET", "/api/evaluation/seasons.csv").body,
                         (evidence / "prueba_temporadas.csv").read_bytes())


if __name__ == "__main__":
    unittest.main()

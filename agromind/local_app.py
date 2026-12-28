"""Estado de la aplicación local y ejecución de sus operaciones."""

import logging
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from threading import RLock, Thread

from agromind.baselines import fixed_policy, random_policy, threshold_policy
from agromind.environment import Policy
from agromind.evaluation import AGENT_LABELS, Evaluation, evaluate_five_agents
from agromind.learning import Algorithm, TrainedAgent, TrainingConfig, TrainingEpisode, TrainingRun, train
from agromind.persistence import decode_agent, load_agent
from agromind.reports import evaluation_summary_rows, training_config_row
from agromind.simulation import Simulation

DEFAULT_MODELS = Path(__file__).resolve().parent.parent / "evidencia" / "modelos"
DEFAULT_SEED = 123_456


class AppError(ValueError):
    def __init__(self, message: str, status: HTTPStatus = HTTPStatus.BAD_REQUEST) -> None:
        super().__init__(message)
        self.status = status


@dataclass(slots=True)
class TrainingJob:
    config: TrainingConfig
    latest_episode: TrainingEpisode | None = None
    result: TrainingRun | None = None
    error: str | None = None

    @property
    def running(self) -> bool:
        return self.result is None and self.error is None

    def snapshot(self) -> dict:
        latest = self.latest_episode
        status = "completed" if self.result is not None else "running"
        if self.error is not None:
            status = "error"
        return {
            "status": status, "algorithm": self.config.algorithm.value,
            "episodes": self.config.episodes, "completed": latest.number if latest else 0,
            "epsilon": latest.epsilon if latest else self.config.epsilon_start,
            "reward": latest.metrics.total_reward if latest else None, "error": self.error,
        }


class LocalApp:
    def __init__(self, model_directory: Path = DEFAULT_MODELS) -> None:
        self._lock = RLock()
        self._models: dict[str, tuple[TrainedAgent, str]] = {}
        self._job: TrainingJob | None = None
        self._evaluation: tuple[Evaluation, ...] = ()
        for algorithm in Algorithm:
            path = model_directory / f"{algorithm.value}.json"
            if path.is_file():
                try:
                    model = load_agent(path)
                    if model.config.algorithm != algorithm:
                        raise ValueError("El algoritmo del modelo difiere del esperado.")
                    self._models[algorithm.value] = (model, "entrega")
                except (OSError, ValueError):
                    logging.exception("Error al abrir el modelo %s", path.name)

        initial = Algorithm.Q_LEARNING.value if Algorithm.Q_LEARNING.value in self._models else "umbral"
        self._simulation = Simulation(initial, DEFAULT_SEED, self._policy(initial, DEFAULT_SEED))

    def _policy(self, agent: str, seed: int) -> Policy:
        if agent == "aleatorio":
            return random_policy(seed)
        if agent == "fijo":
            return fixed_policy
        if agent == "umbral":
            return threshold_policy
        if agent in self._models:
            return self._models[agent][0].choose_action
        raise AppError("Cargá o entrená una tabla Q para usar ese agente.", HTTPStatus.CONFLICT)

    def _model_summary(self) -> dict:
        return {
            name: {"config": training_config_row(model.config), "source": source}
            for name, (model, source) in self._models.items()
        }

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "season": self._simulation.snapshot(), "models": self._model_summary(),
                "training": self._job.snapshot() if self._job else None,
                "evaluation": list(evaluation_summary_rows(self._evaluation)),
            }

    def start_season(self, agent: str, seed: int) -> dict:
        if not isinstance(agent, str) or agent not in AGENT_LABELS:
            raise AppError("Elegí un agente de la lista.")
        if type(seed) is not int:
            raise AppError("Ingresá una semilla climática entera.")
        with self._lock:
            self._simulation = Simulation(agent, seed, self._policy(agent, seed))
            return self._simulation.snapshot()

    def advance(self, complete: bool) -> dict:
        if type(complete) is not bool:
            raise AppError("Elegí si querés simular un día o completar la temporada.")
        with self._lock:
            return self._simulation.advance(complete=complete)

    def season_records(self) -> list[dict]:
        with self._lock:
            return self._simulation.records()

    def import_model(self, data: object) -> dict:
        model = decode_agent(data)
        algorithm = model.config.algorithm
        with self._lock:
            if self._job and self._job.running and self._job.config.algorithm == algorithm:
                raise AppError("Esperá a que termine el entrenamiento de ese agente.", HTTPStatus.CONFLICT)
            self._models[algorithm.value] = (model, "archivo")
            self._evaluation = ()
            return self._model_summary()

    def start_training(self, config: TrainingConfig) -> dict:
        with self._lock:
            if self._job and self._job.running:
                raise AppError("Hay un entrenamiento en curso.", HTTPStatus.CONFLICT)
            job = TrainingJob(config)
            self._job = job
            Thread(target=self._train, args=(job,), name="agromind-training", daemon=True).start()
            return job.snapshot()

    def _train(self, job: TrainingJob) -> None:
        def progress(episode: TrainingEpisode) -> None:
            with self._lock:
                job.latest_episode = episode

        try:
            run = train(job.config, on_episode=progress)
        except Exception:
            logging.exception("Error durante el entrenamiento")
            with self._lock:
                job.error = "El entrenamiento se interrumpió."
            return

        with self._lock:
            job.result = run
            self._models[job.config.algorithm.value] = (run.agent, "entrenamiento")
            self._evaluation = ()

    def training_snapshot(self) -> dict:
        with self._lock:
            return {
                "training": self._job.snapshot() if self._job else None,
                "models": self._model_summary(),
                "evaluation": list(evaluation_summary_rows(self._evaluation)),
            }

    def training_result(self) -> TrainingRun:
        with self._lock:
            if self._job is None or self._job.result is None:
                raise AppError("Completá un entrenamiento para exportar su resultado.", HTTPStatus.CONFLICT)
            return self._job.result

    def compare(self) -> list[dict]:
        with self._lock:
            if not all(algorithm.value in self._models for algorithm in Algorithm):
                raise AppError("Cargá o entrená los modelos Q-Learning y SARSA.", HTTPStatus.CONFLICT)
            q_learning = self._models[Algorithm.Q_LEARNING.value][0]
            sarsa = self._models[Algorithm.SARSA.value][0]

        evaluation = evaluate_five_agents(q_learning, sarsa)
        with self._lock:
            if (self._models[Algorithm.Q_LEARNING.value][0] is not q_learning
                    or self._models[Algorithm.SARSA.value][0] is not sarsa):
                raise AppError("Los modelos se actualizaron. Ejecutá la comparación otra vez.", HTTPStatus.CONFLICT)
            self._evaluation = evaluation
            return list(evaluation_summary_rows(evaluation))

    def evaluation_result(self) -> tuple[Evaluation, ...]:
        with self._lock:
            if not self._evaluation:
                raise AppError("Ejecutá la comparación para exportar sus resultados.", HTTPStatus.CONFLICT)
            return self._evaluation

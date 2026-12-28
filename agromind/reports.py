"""Exportaciones de los registros de AgroMind."""

import csv
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from agromind.environment import SeasonMetrics
from agromind.learning import TrainingRun
from agromind.persistence import save_agent


def season_metrics_row(metrics: SeasonMetrics) -> dict[str, int | float]:
    return {
        "days": metrics.days,
        "total_reward": metrics.total_reward,
        "growth": metrics.growth,
        "health": metrics.health,
        "water_mm": metrics.water,
        "survived": int(metrics.survived),
        "optimal_days": metrics.optimal_days,
    }


def save_training_csv(path: Path, run: TrainingRun) -> None:
    config = asdict(run.agent.config)
    config["algorithm"] = run.agent.config.algorithm.value
    fields = [
        *config, "episode", "climate_seed", "epsilon", *season_metrics_row(SeasonMetrics())
    ]

    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for episode in run.episodes:
            writer.writerow(
                {
                    **config,
                    "episode": episode.number,
                    "climate_seed": episode.climate_seed,
                    "epsilon": episode.epsilon,
                    **season_metrics_row(episode.metrics),
                }
            )


def save_training_run(destination: Path, run: TrainingRun) -> None:
    """Publica el modelo y su CSV juntos en una carpeta nueva."""
    if destination.exists():
        raise FileExistsError(f"Ya existe la carpeta {destination}. Elegí otra salida.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".agromind-") as scratch:
        staging = Path(scratch) / "entrenamiento"
        staging.mkdir()
        save_agent(staging / "agente.json", run.agent)
        save_training_csv(staging / "entrenamiento.csv", run)
        staging.rename(destination)

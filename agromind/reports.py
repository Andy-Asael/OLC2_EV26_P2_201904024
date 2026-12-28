"""Exportaciones de los registros de AgroMind."""

import csv
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, fields
from io import StringIO
from pathlib import Path
from shutil import rmtree
from typing import TextIO
from uuid import uuid4

from agromind.environment import SeasonMetrics
from agromind.evaluation import Evaluation, EvaluationSummary
from agromind.learning import TrainingConfig, TrainingRun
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


SEASON_FIELDS = tuple(season_metrics_row(SeasonMetrics()))


def training_config_row(config: TrainingConfig) -> dict[str, str | int | float]:
    return {**asdict(config), "algorithm": config.algorithm.value}


def training_fields(config: TrainingConfig) -> list[str]:
    return [*training_config_row(config), "episode", "climate_seed", "epsilon", *SEASON_FIELDS]


def training_rows(run: TrainingRun) -> Iterator[dict[str, str | int | float]]:
    config = training_config_row(run.agent.config)
    for episode in run.episodes:
        yield {
            **config,
            "episode": episode.number,
            "climate_seed": episode.climate_seed,
            "epsilon": episode.epsilon,
            **season_metrics_row(episode.metrics),
        }


def write_csv(
    path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, str | int | float]]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        _write_rows(file, columns, rows)


def csv_bytes(columns: Sequence[str], rows: Iterable[Mapping[str, str | int | float]]) -> bytes:
    with StringIO(newline="") as buffer:
        _write_rows(buffer, columns, rows)
        return buffer.getvalue().encode("utf-8")


def _write_rows(
    stream: TextIO, columns: Sequence[str], rows: Iterable[Mapping[str, str | int | float]]
) -> None:
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


SUMMARY_FIELDS = tuple(field.name for field in fields(EvaluationSummary))
EVALUATION_SUMMARY_FIELDS = ("agent", *SUMMARY_FIELDS)
EVALUATION_SEASON_FIELDS = ("agent", "climate_seed", *SEASON_FIELDS)


def evaluation_summary_rows(evaluations: Iterable[Evaluation]) -> Iterator[dict]:
    for evaluation in evaluations:
        yield {"agent": evaluation.agent, **asdict(evaluation.summary)}


def evaluation_season_rows(evaluations: Iterable[Evaluation]) -> Iterator[dict]:
    for evaluation in evaluations:
        for season in evaluation.seasons:
            yield {
                "agent": evaluation.agent, "climate_seed": season.climate_seed,
                **season_metrics_row(season.metrics),
            }


def save_training_csv(path: Path, run: TrainingRun) -> None:
    write_csv(path, training_fields(run.agent.config), training_rows(run))


@contextmanager
def new_output_directory(destination: Path) -> Iterator[Path]:
    """Publica los archivos juntos después de escribirlos en una carpeta temporal."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Ya existe la carpeta {destination}. Elegí otra salida.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    parent = destination.parent.resolve()
    destination = parent / destination.name
    staging = parent / f".agromind-{uuid4().hex}"
    # Un directorio hermano hereda los permisos del destino en Windows.
    staging.mkdir()
    try:
        yield staging
        staging.rename(destination)
    finally:
        if staging.is_dir() and staging.resolve() == staging:
            rmtree(staging)


def save_training_run(destination: Path, run: TrainingRun) -> None:
    with new_output_directory(destination) as staging:
        save_agent(staging / "agente.json", run.agent)
        save_training_csv(staging / "entrenamiento.csv", run)

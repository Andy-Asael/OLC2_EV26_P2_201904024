"""Informes, gráficas y modelos elegidos en el experimento."""

from dataclasses import asdict, fields
from pathlib import Path

from agromind.charts import save_comparison_chart, save_training_chart, save_validation_chart
from agromind.evaluation import Evaluation, EvaluationSummary
from agromind.experiments import Experiment
from agromind.persistence import save_agent
from agromind.reports import (
    SEASON_FIELDS,
    new_output_directory,
    season_metrics_row,
    training_config_row,
    training_fields,
    training_rows,
    write_csv,
)

SUMMARY_FIELDS = tuple(field.name for field in fields(EvaluationSummary))


def _write_comparison(staging: Path, evaluations: tuple[Evaluation, ...]) -> None:
    write_csv(
        staging / "prueba_final.csv",
        ["agent", *SUMMARY_FIELDS],
        ({"agent": evaluation.agent, **asdict(evaluation.summary)} for evaluation in evaluations),
    )
    write_csv(
        staging / "prueba_temporadas.csv",
        ["agent", "climate_seed", *SEASON_FIELDS],
        (
            {
                "agent": evaluation.agent,
                "climate_seed": season.climate_seed,
                **season_metrics_row(season.metrics),
            }
            for evaluation in evaluations
            for season in evaluation.seasons
        ),
    )
    save_comparison_chart(staging / "graficas" / "prueba_final.pdf", evaluations)


def save_evaluation(destination: Path, evaluations: tuple[Evaluation, ...]) -> None:
    with new_output_directory(destination) as staging:
        (staging / "graficas").mkdir()
        _write_comparison(staging, evaluations)


def save_experiment(destination: Path, experiment: Experiment) -> None:
    selected = {(trial.algorithm, trial.configuration) for trial in experiment.selected}
    config = experiment.trials[0].training.agent.config
    with new_output_directory(destination) as staging:
        write_csv(
            staging / "entrenamiento.csv",
            ["configuration", *training_fields(config)],
            (
                {"configuration": trial.configuration, **row}
                for trial in experiment.trials
                for row in training_rows(trial.training)
            ),
        )
        write_csv(
            staging / "validacion.csv",
            ["configuration", *training_config_row(config), "selected", *SUMMARY_FIELDS],
            (
                {
                    "configuration": trial.configuration,
                    **training_config_row(trial.training.agent.config),
                    "selected": int((trial.algorithm, trial.configuration) in selected),
                    **asdict(trial.validation.summary),
                }
                for trial in experiment.trials
            ),
        )
        write_csv(
            staging / "validacion_temporadas.csv",
            ["configuration", "algorithm", "climate_seed", *SEASON_FIELDS],
            (
                {
                    "configuration": trial.configuration,
                    "algorithm": trial.algorithm.value,
                    "climate_seed": season.climate_seed,
                    **season_metrics_row(season.metrics),
                }
                for trial in experiment.trials
                for season in trial.validation.seasons
            ),
        )

        model_dir = staging / "modelos"
        model_dir.mkdir()
        for trial in experiment.selected:
            save_agent(model_dir / f"{trial.algorithm.value}.json", trial.training.agent)

        charts = staging / "graficas"
        charts.mkdir()
        save_training_chart(charts / "entrenamiento.pdf", experiment)
        save_validation_chart(charts / "validacion.pdf", experiment)
        _write_comparison(staging, experiment.final)

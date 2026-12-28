"""Informes, gráficas y modelos elegidos en el experimento."""

from dataclasses import asdict
from pathlib import Path

from agromind.charts import save_comparison_chart, save_training_chart, save_validation_chart
from agromind.evaluation import Evaluation
from agromind.experiments import Experiment
from agromind.persistence import save_agent
from agromind.reports import (
    EVALUATION_SEASON_FIELDS,
    EVALUATION_SUMMARY_FIELDS,
    SEASON_FIELDS,
    SUMMARY_FIELDS,
    evaluation_season_rows,
    evaluation_summary_rows,
    new_output_directory,
    season_metrics_row,
    training_config_row,
    training_fields,
    training_rows,
    write_csv,
)

def _write_comparison(staging: Path, evaluations: tuple[Evaluation, ...]) -> None:
    write_csv(
        staging / "prueba_final.csv",
        EVALUATION_SUMMARY_FIELDS,
        evaluation_summary_rows(evaluations),
    )
    write_csv(
        staging / "prueba_temporadas.csv",
        EVALUATION_SEASON_FIELDS,
        evaluation_season_rows(evaluations),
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

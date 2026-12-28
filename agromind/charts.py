"""Gráficas en PDF para la evidencia del experimento."""

from math import ceil, floor
from pathlib import Path
from statistics import fmean

try:
    from reportlab.graphics import renderPDF
    from reportlab.graphics.charts.barcharts import HorizontalBarChart, VerticalBarChart
    from reportlab.graphics.charts.lineplots import LinePlot
    from reportlab.graphics.shapes import Drawing, Line, Rect, String
    from reportlab.lib.colors import HexColor, white
except ModuleNotFoundError as error:
    if error.name != "reportlab":
        raise
    raise ValueError(
        "Instalá la dependencia de gráficas con python -m pip install -r requirements.txt."
    ) from error

from agromind.evaluation import AGENT_LABELS, Evaluation
from agromind.experiments import CONFIGURATION_LABELS, Experiment
from agromind.learning import Algorithm, TrainingEpisode

INK = HexColor("#182921")
MUTED = HexColor("#465B51")
GRID = HexColor("#DCE5E0")
CONFIGURATION_COLORS = (HexColor("#17685C"), HexColor("#A34B2A"), HexColor("#575A9A"))
AGENT_COLORS = (
    HexColor("#17685C"),
    HexColor("#A34B2A"),
    HexColor("#626CA0"),
    HexColor("#956C28"),
    HexColor("#3C7641"),
)
TRAINING_BLOCK = 50


def _page(width: int, height: int, title: str, caption: str) -> Drawing:
    drawing = Drawing(width, height)
    drawing.add(Rect(0, 0, width, height, fillColor=white, strokeColor=None))
    drawing.add(String(30, height - 38, title, fontName="Helvetica-Bold", fontSize=24, fillColor=INK))
    drawing.add(String(30, height - 60, caption, fontName="Helvetica", fontSize=11, fillColor=MUTED))
    return drawing


def _title(drawing: Drawing, x: float, y: float, label: str) -> None:
    drawing.add(String(x, y, label, fontName="Helvetica-Bold", fontSize=12, fillColor=INK))


def _axis(axis, *, grid: bool = False) -> None:
    axis.strokeColor = GRID
    axis.labels.fontName = "Helvetica"
    axis.labels.fontSize = 9
    axis.labels.fillColor = MUTED
    if grid:
        axis.visibleGrid = True
        axis.gridStrokeColor = GRID
        axis.gridStrokeWidth = 0.5


def _reward_bounds(values: list[float]) -> tuple[float, float]:
    lower = min(0, 100 * floor(min(values) / 100))
    upper = max(100, 100 * ceil(max(values) / 100))
    return lower, upper


def _training_points(episodes: tuple[TrainingEpisode, ...]) -> list[tuple[int, float]]:
    points = []
    for index in range(0, len(episodes), TRAINING_BLOCK):
        block = episodes[index:index + TRAINING_BLOCK]
        points.append((block[-1].number, fmean(episode.metrics.total_reward for episode in block)))
    return points


def save_training_chart(path: Path, experiment: Experiment) -> None:
    drawing = _page(
        960, 410, "Recompensa durante el entrenamiento",
        "Cada punto representa la recompensa total promedio de un bloque de hasta 50 episodios.",
    )
    series = [_training_points(trial.training.episodes) for trial in experiment.trials]
    minimum, maximum = _reward_bounds([reward for points in series for _, reward in points])
    episode_count = len(experiment.trials[0].training.episodes)

    for index, algorithm in enumerate(Algorithm):
        x = 77 + index * 458
        _title(drawing, x, 287, AGENT_LABELS[algorithm.value])

        plot = LinePlot()
        plot.x, plot.y, plot.width, plot.height = x, 62, 397, 210
        plot.data = [
            points for trial, points in zip(experiment.trials, series)
            if trial.algorithm == algorithm
        ]
        plot.xValueAxis.valueMin = 0
        plot.xValueAxis.valueMax = episode_count
        plot.xValueAxis.valueStep = episode_count // 4
        plot.yValueAxis.valueMin = minimum
        plot.yValueAxis.valueMax = maximum
        plot.yValueAxis.valueStep = 100
        _axis(plot.xValueAxis)
        _axis(plot.yValueAxis, grid=True)
        for series_index, color in enumerate(CONFIGURATION_COLORS):
            plot.lines[series_index].strokeColor = color
            plot.lines[series_index].strokeWidth = 1.7
        drawing.add(plot)
        drawing.add(
            String(
                x + 200, 30, "Episodios", fontName="Helvetica", fontSize=10,
                textAnchor="middle", fillColor=MUTED,
            )
        )

    for index, (label, color) in enumerate(zip(CONFIGURATION_LABELS.values(), CONFIGURATION_COLORS)):
        x = 32 + 120 * index
        drawing.add(Line(x, 324, x + 18, 324, strokeColor=color, strokeWidth=2))
        drawing.add(String(x + 24, 321, label, fontName="Helvetica", fontSize=10, fillColor=INK))

    renderPDF.drawToFile(drawing, str(path), title="AgroMind - Entrenamiento")


def save_validation_chart(path: Path, experiment: Experiment) -> None:
    drawing = _page(
        960, 410, "Recompensa promedio en validación",
        "Semillas comunes 100000 a 100099. La barra verde identifica la configuración elegida.",
    )
    all_rewards = [trial.validation.summary.mean_reward for trial in experiment.trials]
    minimum, maximum = _reward_bounds(all_rewards)
    maximum += 40

    for index, winner in enumerate(experiment.selected):
        x = 77 + index * 458
        trials = [trial for trial in experiment.trials if trial.algorithm == winner.algorithm]
        _title(drawing, x, 307, AGENT_LABELS[winner.algorithm.value])

        chart = VerticalBarChart()
        chart.x, chart.y, chart.width, chart.height = x, 76, 390, 215
        chart.data = [tuple(trial.validation.summary.mean_reward for trial in trials)]
        chart.categoryAxis.categoryNames = [CONFIGURATION_LABELS[trial.configuration] for trial in trials]
        chart.categoryAxis.labels.dy = -9
        chart.valueAxis.valueMin = minimum
        chart.valueAxis.valueMax = maximum
        chart.valueAxis.valueStep = 100
        _axis(chart.valueAxis, grid=True)
        _axis(chart.categoryAxis)
        chart.barLabelFormat = "%.2f"
        chart.barLabels.nudge = 6
        chart.barLabels.fontName = "Helvetica"
        chart.barLabels.fontSize = 10
        chart.barLabels.fillColor = INK
        for category, trial in enumerate(trials):
            bar = chart.bars[(0, category)]
            bar.fillColor = CONFIGURATION_COLORS[0] if trial is winner else HexColor("#B8C9C4")
            bar.strokeColor = None
        drawing.add(chart)

    renderPDF.drawToFile(drawing, str(path), title="AgroMind - Validación")


def _comparison_chart(evaluations: tuple[Evaluation, ...]) -> Drawing:
    drawing = _page(
        1080, 515, "Comparación de los cinco agentes",
        "Promedios por agente en las 100 temporadas de prueba con semillas comunes 200000 a 200099.",
    )
    panels = (
        ("Recompensa total", "mean_reward", 0, 100),
        ("Crecimiento (puntos)", "mean_growth", 180, 45),
        ("Salud final (puntos)", "mean_health", 100, 25),
        ("Riego acumulado (mm)", "mean_water_mm", 0, 100),
        ("Supervivencia (%)", "survival_pct", 100, 25),
        ("Días con humedad óptima", "mean_optimal_days", 90, 30),
    )
    labels = [AGENT_LABELS[evaluation.agent] for evaluation in evaluations]
    summaries = [evaluation.summary for evaluation in evaluations]

    for index, (title, key, scale, tick_step) in enumerate(panels):
        left = 27 + (index % 3) * 354
        bottom = 267 - (index // 3) * 210
        _title(drawing, left, bottom + 153, title)

        values = [getattr(summary, key) for summary in summaries]
        first_tick = min(0, tick_step * floor(min(values) / tick_step))
        last_tick = max(scale, tick_step * ceil(max(values) / tick_step), tick_step)
        minimum = first_tick - tick_step if first_tick < 0 else 0
        maximum = last_tick + tick_step / 2

        chart = HorizontalBarChart()
        chart.x, chart.y, chart.width, chart.height = left + 91, bottom, 234, 134
        chart.data = [values]
        chart.categoryAxis.reverseDirection = True
        chart.categoryAxis.visibleLabels = False
        chart.categoryAxis.visibleTicks = False
        chart.valueAxis.valueMin = minimum
        chart.valueAxis.valueMax = maximum
        chart.valueAxis.valueSteps = list(range(first_tick, last_tick + 1, tick_step))
        _axis(chart.valueAxis, grid=True)
        _axis(chart.categoryAxis)

        for bar_index, color in enumerate(AGENT_COLORS):
            chart.bars[(0, bar_index)].fillColor = color
            chart.bars[(0, bar_index)].strokeColor = None
        drawing.add(chart)

        row_height = chart.height / len(values)
        for row, (label, value) in enumerate(zip(labels, values)):
            y = bottom + chart.height - (row + 0.5) * row_height - 3
            drawing.add(
                String(
                    chart.x - 8, y, label, fontName="Helvetica", fontSize=9,
                    fillColor=MUTED, textAnchor="end",
                )
            )
            end_x = chart.x + chart.width * (value - minimum) / (maximum - minimum)
            label_x = end_x - 5 if value < 0 else end_x + 5
            drawing.add(
                String(
                    label_x, y, f"{value:.1f}", fontName="Helvetica", fontSize=8,
                    fillColor=INK, textAnchor="end" if value < 0 else "start",
                )
            )

    return drawing


def save_comparison_chart(path: Path, evaluations: tuple[Evaluation, ...]) -> None:
    renderPDF.drawToFile(_comparison_chart(evaluations), str(path), title="AgroMind - Prueba final")


def comparison_pdf(evaluations: tuple[Evaluation, ...]) -> bytes:
    return renderPDF.drawToString(_comparison_chart(evaluations), title="AgroMind - Prueba final")

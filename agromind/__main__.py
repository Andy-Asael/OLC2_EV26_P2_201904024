"""Comandos locales de AgroMind."""

import argparse
from pathlib import Path

from agromind.environment import run_season
from agromind.evaluation import AGENT_LABELS, evaluate_five_agents
from agromind.experiments import run_experiment
from agromind.learning import Algorithm, TrainingConfig, TrainingEpisode, train
from agromind.persistence import load_agent
from agromind.reports import save_training_run


def _train_command(args: argparse.Namespace) -> None:
    config = TrainingConfig(
        algorithm=Algorithm(args.algorithm),
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_min=args.epsilon_min,
        epsilon_decay=args.epsilon_decay,
        episodes=args.episodes,
        agent_seed=args.agent_seed,
    )
    destination = args.output or Path("salidas") / config.algorithm.value
    if destination.exists():
        raise FileExistsError(f"Ya existe la carpeta {destination}. Elegí otra con --output.")

    report_every = max(1, config.episodes // 10)

    def progress(episode: TrainingEpisode) -> None:
        if episode.number % report_every == 0 or episode.number == config.episodes:
            print(f"Entrenamiento {episode.number}/{config.episodes}", flush=True)

    run = train(config, on_episode=progress)
    save_training_run(destination, run)
    print(f"Modelo guardado en {destination / 'agente.json'}")
    print(f"Registro guardado en {destination / 'entrenamiento.csv'}")


def _simulate_command(args: argparse.Namespace) -> None:
    agent = load_agent(args.model)
    metrics = run_season(args.seed, agent.choose_action)
    survived = "sí" if metrics.survived else "no"
    print(f"Algoritmo {agent.config.algorithm.value} | semilla climática {args.seed}")
    print(f"Días {metrics.days} | supervivencia {survived} | salud {metrics.health}")
    print(
        f"Recompensa {metrics.total_reward:g} | crecimiento {metrics.growth:g} | "
        f"agua {metrics.water} mm | días de humedad óptima {metrics.optimal_days}"
    )


def _experiment_command(args: argparse.Namespace) -> None:
    from agromind.experiment_outputs import save_experiment

    if args.output.exists():
        raise FileExistsError(f"Ya existe la carpeta {args.output}. Elegí otra con --output.")

    def progress(name: str, config: TrainingConfig) -> None:
        print(f"Entrenando {AGENT_LABELS[config.algorithm.value]} | {name}", flush=True)

    experiment = run_experiment(args.episodes, args.agent_seed, on_trial=progress)
    save_experiment(args.output, experiment)
    for trial in experiment.selected:
        print(
            f"{AGENT_LABELS[trial.algorithm.value]} | elegida {trial.configuration} | "
            f"recompensa de validación {trial.validation.summary.mean_reward:.2f}"
        )
    print(f"Reportes, gráficas y modelos guardados en {args.output}")


def _evaluate_command(args: argparse.Namespace) -> None:
    from agromind.experiment_outputs import save_evaluation

    q_learning = load_agent(args.q_learning)
    sarsa = load_agent(args.sarsa)
    evaluations = evaluate_five_agents(q_learning, sarsa)
    save_evaluation(args.output, evaluations)
    for evaluation in evaluations:
        summary = evaluation.summary
        print(
            f"{AGENT_LABELS[evaluation.agent]} | recompensa {summary.mean_reward:.2f} | "
            f"supervivencia {summary.survival_pct:.0f} %"
        )
    print(f"Comparación guardada en {args.output}")


def _web_command(args: argparse.Namespace) -> None:
    from agromind.web import serve

    serve(args.port)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m agromind", description="Simulador de riego.")
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="Entrenar un agente y guardar su registro.")
    defaults = TrainingConfig(Algorithm.Q_LEARNING)
    train_parser.add_argument("algorithm", choices=[algorithm.value for algorithm in Algorithm])
    train_parser.add_argument("--episodes", type=int, default=defaults.episodes)
    train_parser.add_argument("--agent-seed", type=int, default=defaults.agent_seed)
    train_parser.add_argument("--alpha", type=float, default=defaults.alpha)
    train_parser.add_argument("--gamma", type=float, default=defaults.gamma)
    train_parser.add_argument("--epsilon-start", type=float, default=defaults.epsilon_start)
    train_parser.add_argument("--epsilon-min", type=float, default=defaults.epsilon_min)
    train_parser.add_argument("--epsilon-decay", type=float, default=defaults.epsilon_decay)
    train_parser.add_argument("--output", type=Path, help="Carpeta nueva para el modelo y el CSV.")
    train_parser.set_defaults(handler=_train_command)

    simulate_parser = commands.add_parser("simulate", help="Simular con una tabla Q guardada.")
    simulate_parser.add_argument("model", type=Path, help="Ruta a agente.json.")
    simulate_parser.add_argument("--seed", type=int, default=123_456)
    simulate_parser.set_defaults(handler=_simulate_command)

    experiment_parser = commands.add_parser("experiment", help="Entrenar, validar y comparar.")
    experiment_parser.add_argument("--episodes", type=int, default=defaults.episodes)
    experiment_parser.add_argument("--agent-seed", type=int, default=defaults.agent_seed)
    experiment_parser.add_argument("--output", type=Path, default=Path("salidas/experimento"))
    experiment_parser.set_defaults(handler=_experiment_command)

    evaluate_parser = commands.add_parser("evaluate", help="Comparar los cinco agentes.")
    evaluate_parser.add_argument(
        "--q-learning", type=Path, default=Path("evidencia/modelos/q-learning.json")
    )
    evaluate_parser.add_argument("--sarsa", type=Path, default=Path("evidencia/modelos/sarsa.json"))
    evaluate_parser.add_argument("--output", type=Path, default=Path("salidas/evaluacion"))
    evaluate_parser.set_defaults(handler=_evaluate_command)

    web_parser = commands.add_parser("web", help="Abrir la interfaz local en el navegador.")
    web_parser.add_argument("--port", type=int, default=8000)
    web_parser.set_defaults(handler=_web_command)

    args = parser.parse_args()
    try:
        args.handler(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

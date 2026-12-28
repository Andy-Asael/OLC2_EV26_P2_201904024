"""Lectura y escritura del modelo tabular de AgroMind."""

import json
from dataclasses import asdict
from pathlib import Path

from agromind.environment import STATE_FIELDS, STATE_SHAPE
from agromind.learning import ACTIONS, Algorithm, QTable, TrainedAgent, TrainingConfig

MODEL_SCHEMA = {
    "format_version": 1,
    "state_fields": list(STATE_FIELDS),
    "state_shape": list(STATE_SHAPE),
    "actions_mm": [action.millimeters for action in ACTIONS],
}


def agent_json(agent: TrainedAgent) -> str:
    data = {
        **MODEL_SCHEMA,
        "config": asdict(agent.config),
        "q_values": agent.table.to_rows(),
    }
    return json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def save_agent(path: Path, agent: TrainedAgent) -> None:
    path.write_text(agent_json(agent), encoding="utf-8", newline="\n")


def load_agent(path: Path) -> TrainedAgent:
    with path.open(encoding="utf-8") as file:
        return decode_agent(json.load(file))


def decode_agent(data: object) -> TrainedAgent:
    if not isinstance(data, dict) or any(
        data.get(field) != expected for field, expected in MODEL_SCHEMA.items()
    ):
        raise ValueError("El archivo no coincide con el esquema de modelos de AgroMind.")

    try:
        config_data = data["config"]
        config = TrainingConfig(
            **{**config_data, "algorithm": Algorithm(config_data["algorithm"])}
        )
        table = QTable.from_rows(data["q_values"])
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"El modelo contiene datos inválidos. {error}") from error

    return TrainedAgent(config, table)

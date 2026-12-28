"""Servidor HTTP de la interfaz local de AgroMind."""

import json
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from agromind.learning import Algorithm, TrainingConfig
from agromind.local_app import AppError, LocalApp
from agromind.persistence import agent_json
from agromind.reports import (
    EVALUATION_SEASON_FIELDS,
    EVALUATION_SUMMARY_FIELDS,
    csv_bytes,
    evaluation_season_rows,
    evaluation_summary_rows,
    training_fields,
    training_rows,
)
from agromind.simulation import TRACE_FIELDS

STATIC_DIRECTORY = Path(__file__).with_name("static")
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/agromind.css": ("agromind.css", "text/css; charset=utf-8"),
    "/agromind.js": ("agromind.js", "text/javascript; charset=utf-8"),
    "/parcela.js": ("parcela.js", "text/javascript; charset=utf-8"),
}
MAX_BODY_BYTES = 1_048_576


@dataclass(frozen=True, slots=True)
class Response:
    body: bytes
    content_type: str
    status: HTTPStatus = HTTPStatus.OK
    filename: str | None = None


def json_response(data: object, status: HTTPStatus = HTTPStatus.OK) -> Response:
    return Response(json.dumps(data, ensure_ascii=False).encode("utf-8"),
                    "application/json; charset=utf-8", status)


def csv_response(filename: str, fields, rows) -> Response:
    return Response(csv_bytes(fields, rows), "text/csv; charset=utf-8", filename=filename)


class WebApplication:
    def __init__(self, app: LocalApp) -> None:
        self.app = app

    def dispatch(self, method: str, path: str, body: bytes = b"") -> Response:
        try:
            if method == "GET":
                return self._get(path)
            if method == "POST":
                data = json.loads(body)
                if not isinstance(data, dict):
                    raise AppError("El formulario debe enviarse como un objeto JSON.")
                return self._post(path, data)
            raise AppError("Método no disponible.", HTTPStatus.METHOD_NOT_ALLOWED)
        except AppError as error:
            return json_response({"error": str(error)}, error.status)
        except (ValueError, TypeError) as error:
            return json_response({"error": str(error)}, HTTPStatus.BAD_REQUEST)

    def _get(self, path: str) -> Response:
        if path in STATIC_FILES:
            filename, content_type = STATIC_FILES[path]
            return Response((STATIC_DIRECTORY / filename).read_bytes(), content_type)
        if path == "/api/state":
            return json_response(self.app.snapshot())
        if path == "/api/training":
            return json_response(self.app.training_snapshot())
        if path == "/api/season.csv":
            return csv_response("trazabilidad_diaria.csv", TRACE_FIELDS, self.app.season_records())
        if path == "/api/training/model.json":
            model = self.app.training_result().agent
            filename = f"{model.config.algorithm.value}.json"
            return Response(agent_json(model).encode("utf-8"), "application/json", filename=filename)
        if path == "/api/training/episodes.csv":
            run = self.app.training_result()
            return csv_response(
                "entrenamiento.csv", training_fields(run.agent.config), training_rows(run)
            )
        if path == "/api/evaluation/summary.csv":
            evaluation = self.app.evaluation_result()
            return csv_response("prueba_final.csv", EVALUATION_SUMMARY_FIELDS, evaluation_summary_rows(evaluation))
        if path == "/api/evaluation/seasons.csv":
            evaluation = self.app.evaluation_result()
            return csv_response("prueba_temporadas.csv", EVALUATION_SEASON_FIELDS, evaluation_season_rows(evaluation))
        if path == "/api/evaluation/chart.pdf":
            from agromind.charts import comparison_pdf

            evaluation = self.app.evaluation_result()
            return Response(comparison_pdf(evaluation), "application/pdf", filename="prueba_final.pdf")
        raise AppError("Recurso no encontrado.", HTTPStatus.NOT_FOUND)

    def _post(self, path: str, data: dict) -> Response:
        if path == "/api/season/start":
            return json_response(self.app.start_season(data.get("agent"), data.get("seed")))
        if path == "/api/season/advance":
            return json_response(self.app.advance(data.get("complete", False)))
        if path == "/api/models":
            return json_response(self.app.import_model(data.get("model")))
        if path == "/api/training":
            options = {**data, "algorithm": Algorithm(data.get("algorithm"))}
            return json_response(self.app.start_training(TrainingConfig(**options)), HTTPStatus.ACCEPTED)
        if path == "/api/evaluation":
            return json_response(self.app.compare())
        raise AppError("Recurso no encontrado.", HTTPStatus.NOT_FOUND)


class LocalServer(ThreadingHTTPServer):
    def __init__(self, port: int, application: WebApplication) -> None:
        self.application = application
        super().__init__(("127.0.0.1", port), RequestHandler)


class RequestHandler(BaseHTTPRequestHandler):
    server: LocalServer

    def _respond(self, response: Response) -> None:
        self.send_response(response.status)
        self.send_header("Content-Type", response.content_type)
        self.send_header("Content-Length", str(len(response.body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if response.filename:
            self.send_header("Content-Disposition", f'attachment; filename="{response.filename}"')
        self.end_headers()
        self.wfile.write(response.body)

    def _allowed_host(self) -> bool:
        port = self.server.server_port
        names = (f"127.0.0.1:{port}", f"localhost:{port}")
        if port == 80:
            names += ("127.0.0.1", "localhost")
        return self.headers.get("Host") in names

    def do_GET(self) -> None:
        if not self._allowed_host():
            self._respond(json_response({"error": "Abrí AgroMind desde su dirección local."}, HTTPStatus.FORBIDDEN))
            return
        self._respond(self.server.application.dispatch("GET", urlsplit(self.path).path))

    def do_POST(self) -> None:
        origin = self.headers.get("Origin")
        if not self._allowed_host() or (origin and origin != f"http://{self.headers.get('Host')}"):
            self._respond(json_response({"error": "Abrí AgroMind desde su dirección local."}, HTTPStatus.FORBIDDEN))
            return
        if self.headers.get_content_type() != "application/json":
            self._respond(json_response({"error": "Enviá el formulario en JSON."}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE))
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_BODY_BYTES:
            self._respond(json_response({"error": "El tamaño del formulario no es válido."}, HTTPStatus.BAD_REQUEST))
            return
        body = self.rfile.read(length)
        self._respond(self.server.application.dispatch("POST", urlsplit(self.path).path, body))

    def log_message(self, format: str, *args: object) -> None:
        return


def serve(port: int = 8000) -> None:
    if not 0 <= port <= 65535:
        raise ValueError("El puerto debe estar entre 0 y 65535.")
    with LocalServer(port, WebApplication(LocalApp())) as server:
        print(f"AgroMind está listo en http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("AgroMind finalizó.")

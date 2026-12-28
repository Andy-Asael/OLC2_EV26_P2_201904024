import { paintParcel } from "./parcela.js";

const byId = (id) => document.getElementById(id);
const labels = {
  "q-learning": "Q-Learning", sarsa: "SARSA", aleatorio: "Aleatorio",
  fijo: "Riego fijo", umbral: "Riego por umbral",
};
const phases = ["Temprana", "Media", "Tardía"];
const weatherNames = ["Soleado", "Nublado", "Lluvia ligera", "Lluvia fuerte"];
const actionNames = ["Sin riego", "Bajo", "Medio", "Alto"];
const sources = { entrega: "Modelo de la entrega", archivo: "Modelo cargado", entrenamiento: "Entrenado en esta sesión" };
const evaluationMetrics = ["mean_reward", "mean_growth", "mean_health", "mean_water_mm", "survival_pct", "mean_optimal_days"];
const colors = ["#286852", "#a75036", "#646e9a", "#a17a38", "#528153"];
const decimal = new Intl.NumberFormat("es-GT", { maximumFractionDigits: 2 });
const signed = new Intl.NumberFormat("es-GT", { maximumFractionDigits: 2, signDisplay: "exceptZero" });
const epsilon = new Intl.NumberFormat("es-GT", { maximumFractionDigits: 4 });
const state = { season: null, models: {}, training: null, evaluation: [] };
const busy = { season: false, training: false, evaluation: false, upload: false };
const tabs = [...document.querySelectorAll("[data-view]")];
const agentSelect = byId("season-agent");
const seedInput = byId("season-seed");
let active = "simulation";
let pollTimer;

async function request(path, payload) {
  const options = payload === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  };
  const response = await fetch(path, options);
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "La operación se interrumpió.");
  return result;
}

function setText(id, value) {
  byId(id).textContent = value;
}

function notice(message, error = false) {
  const element = byId("notice");
  element.hidden = !message;
  element.dataset.error = String(error);
  element.textContent = message;
}

function selectView(view) {
  active = view;
  for (const tab of tabs) {
    const selected = tab.dataset.view === view;
    tab.setAttribute("aria-pressed", String(selected));
    byId(tab.dataset.view).hidden = !selected;
  }
  if (view === "simulation") paintParcel(byId("parcel"), state.season);
}

function draftIsDifferent() {
  return state.season && (agentSelect.value !== state.season.agent
    || seedInput.valueAsNumber !== state.season.seed);
}

function seasonControls() {
  const draft = draftIsDifferent();
  const inactive = !state.season || busy.season || !state.season.current || draft;
  byId("restart-season").disabled = !state.season || busy.season;
  byId("finish-season").disabled = inactive;
  byId("next-day").disabled = inactive;
  byId("restart-hint").hidden = !draft;
}

function addRow(body, cells) {
  const row = document.createElement("tr");
  for (const value of cells) {
    const cell = document.createElement("td");
    cell.textContent = value;
    row.append(cell);
  }
  body.append(row);
}

function renderSeason() {
  const season = state.season;
  if (!season) return;
  const current = season.current;
  const last = season.records.at(-1);
  const metrics = season.metrics;
  const weather = current?.weather ?? last?.weather;
  const phase = current?.phase ?? last?.phase;

  setText("season-description", `${labels[season.agent]} · Semilla ${season.seed}`);
  setText("season-status-text", season.end === "muerte"
    ? "Cultivo muerto" : season.end ? "Temporada completada" : "En curso");
  byId("season-status").dataset.end = season.end || "";
  setText("day-label", `Día ${current?.day ?? metrics.days} de ${season.length}`);
  setText("current-weather", weatherNames[weather]);
  byId("current-weather").dataset.weather = String(weather);
  setText("current-phase", phases[phase]);
  setText("last-action", last ? `${actionNames[last.action]} · ${last.irrigation_mm} mm` : "—");
  setText("last-reward", last ? signed.format(last.reward) : "—");

  setText("humidity-value", `${season.humidity} %`);
  byId("humidity-progress").value = season.humidity;
  setText("health-value", `${metrics.health} %`);
  byId("health-progress").value = metrics.health;
  setText("growth-value", `${decimal.format(metrics.growth)} / ${season.max_growth}`);
  byId("growth-progress").max = season.max_growth;
  byId("growth-progress").value = metrics.growth;
  setText("water-value", `${decimal.format(metrics.water_mm)} mm`);
  setText("reward-value", signed.format(metrics.total_reward));
  setText("optimal-days", metrics.optimal_days);

  byId("parcel").setAttribute("aria-label", `Parcela de papa. ${weatherNames[weather]}. Humedad ${season.humidity} %, salud ${metrics.health} % y crecimiento ${decimal.format(metrics.growth)} puntos.`);
  if (active === "simulation") paintParcel(byId("parcel"), season);

  const records = season.records;
  const trace = byId("trace-rows");
  trace.replaceChildren();
  for (const row of [...records].reverse()) {
    addRow(trace, [
      row.day, weatherNames[row.weather], `${row.irrigation_mm} mm`, `${row.humidity} %`,
      `${row.health} %`, decimal.format(row.growth), signed.format(row.reward),
    ]);
  }
  byId("trace-download").hidden = records.length === 0;
  byId("trace-scroll").hidden = records.length === 0;
  byId("trace-empty").hidden = records.length > 0;
  seasonControls();
}

async function seasonAction(path, data) {
  busy.season = true;
  notice("");
  seasonControls();
  try {
    state.season = await request(path, data);
    renderSeason();
  } catch (error) {
    notice(error.message, true);
  } finally {
    busy.season = false;
    seasonControls();
  }
}

function renderModels() {
  const list = byId("model-list");
  list.replaceChildren();
  for (const name of ["q-learning", "sarsa"]) {
    const group = document.createElement("div");
    const title = document.createElement("dt");
    const details = document.createElement("dd");
    title.textContent = labels[name];
    const model = state.models[name];
    const config = model?.config;
    details.textContent = config
      ? `${sources[model.source]} · α ${decimal.format(config.alpha)} · γ ${decimal.format(config.gamma)} · ${decimal.format(config.episodes)} episodios`
      : "Cargá o entrená una tabla Q.";
    group.append(title, details);
    list.append(group);
    agentSelect.querySelector(`[value="${name}"]`).disabled = !model;
  }
  byId("load-model").disabled = !state.season || busy.upload;
}

function renderTraining() {
  const job = state.training;
  const running = job?.status === "running";
  const percentage = job ? Math.floor(100 * job.completed / job.episodes) : 0;
  byId("training-progress").value = percentage;
  setText("training-percent", `${percentage} %`);
  setText("training-epsilon", job ? epsilon.format(job.epsilon) : "—");
  setText("training-reward", job?.reward == null ? "—" : signed.format(job.reward));
  let message = "Seleccioná una configuración para entrenar.";
  if (job) {
    message = `${labels[job.algorithm]} · ${decimal.format(job.completed)} de ${decimal.format(job.episodes)} episodios.`;
    if (job.status === "completed") message += " Tabla Q lista para simular.";
    if (job.error) message += ` ${job.error}`;
  }
  setText("training-status", message);
  byId("training-inputs").disabled = running || busy.training;
  byId("train-submit").disabled = !state.season || running || busy.training;
  byId("training-downloads").hidden = job?.status !== "completed";
}

function renderEvaluationBars() {
  const list = byId("evaluation-bars");
  list.replaceChildren();
  if (!state.evaluation.length) return;

  const metric = byId("evaluation-metric").value;
  const values = state.evaluation.map((row) => row[metric]);
  const minimum = Math.min(0, ...values);
  const maximum = Math.max(1, ...values);
  const span = maximum - minimum;
  const point = (value) => 100 * (value - minimum) / span;
  const zero = point(0);
  state.evaluation.forEach((row, index) => {
    const value = row[metric];
    const item = document.createElement("li");
    const label = document.createElement("span");
    label.textContent = labels[row.agent];
    const track = document.createElement("span");
    track.className = "bar-track";
    track.setAttribute("aria-hidden", "true");
    track.style.setProperty("--zero", `${zero}%`);
    const bar = document.createElement("span");
    bar.className = "bar";
    bar.style.left = `${Math.min(zero, point(value))}%`;
    bar.style.width = `${100 * Math.abs(value) / span}%`;
    bar.style.setProperty("--bar-color", colors[index]);
    track.append(bar);
    const number = document.createElement("strong");
    number.className = "bar-value";
    number.textContent = decimal.format(value) + (metric === "survival_pct" ? " %" : "");
    item.append(label, track, number);
    list.append(item);
  });
}

function renderEvaluation() {
  const canEvaluate = Boolean(state.models["q-learning"] && state.models.sarsa);
  const hasResults = state.evaluation.length > 0;
  byId("evaluate-agents").disabled = !canEvaluate || busy.evaluation;
  setText("evaluate-agents", busy.evaluation ? "Evaluando…" : "Evaluar cinco agentes");
  byId("evaluation-results").hidden = !hasResults;
  byId("evaluation-help").hidden = hasResults && !busy.evaluation;
  let message = "Ejecutá la comparación para ver las métricas.";
  if (!canEvaluate) message = "Cargá o entrená los modelos Q-Learning y SARSA para comparar los cinco agentes.";
  if (busy.evaluation) message = "Ejecutando las temporadas con las semillas comunes.";
  setText("evaluation-help", message);
  const body = byId("evaluation-rows");
  body.replaceChildren();
  for (const row of state.evaluation) {
    const values = evaluationMetrics.map((name) => decimal.format(row[name]) + (name === "survival_pct" ? " %" : ""));
    addRow(body, [labels[row.agent], ...values]);
  }
  renderEvaluationBars();
}

function scheduleTrainingPoll() {
  window.clearTimeout(pollTimer);
  if (state.training?.status !== "running") return;
  pollTimer = window.setTimeout(async () => {
    try {
      const status = await request("/api/training");
      state.training = status.training;
      state.models = status.models;
      state.evaluation = status.evaluation;
      renderTraining();
      renderModels();
      renderEvaluation();
    } catch (error) {
      notice(error.message, true);
    }
    scheduleTrainingPoll();
  }, 450);
}

for (const tab of tabs) {
  tab.addEventListener("click", () => selectView(tab.dataset.view));
}
window.addEventListener("resize", () => {
  if (active === "simulation") paintParcel(byId("parcel"), state.season);
});
agentSelect.addEventListener("change", seasonControls);
seedInput.addEventListener("input", seasonControls);
byId("season-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const seed = seedInput.valueAsNumber;
  if (!Number.isSafeInteger(seed)) {
    notice("Ingresá una semilla climática entera dentro del rango del navegador.", true);
    return;
  }
  seasonAction("/api/season/start", { agent: agentSelect.value, seed });
});
byId("next-day").addEventListener("click", () => seasonAction("/api/season/advance", { complete: false }));
byId("finish-season").addEventListener("click", () => seasonAction("/api/season/advance", { complete: true }));
byId("evaluation-metric").addEventListener("change", renderEvaluationBars);

byId("load-model").addEventListener("click", () => byId("model-file").click());
byId("model-file").addEventListener("change", async (event) => {
  const [file] = event.target.files;
  event.target.value = "";
  if (!file) return;
  busy.upload = true;
  notice("");
  renderModels();
  try {
    if (file.size > 1_000_000) throw new Error("Seleccioná un modelo JSON de AgroMind de hasta 1 MB.");
    let model;
    try {
      model = JSON.parse(await file.text());
    } catch {
      throw new Error("El archivo debe contener un modelo JSON válido.");
    }
    state.models = await request("/api/models", { model });
    state.evaluation = [];
    notice(`Modelo ${labels[model.config.algorithm]} cargado. Reiniciá la temporada para usarlo.`);
  } catch (error) {
    notice(error.message, true);
  } finally {
    busy.upload = false;
    renderModels();
    renderEvaluation();
    seasonControls();
  }
});

byId("training-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const data = Object.fromEntries(new FormData(form));
  for (const key of Object.keys(data)) {
    if (key !== "algorithm") data[key] = Number(data[key]);
  }
  if (!Number.isSafeInteger(data.agent_seed)) {
    notice("Ingresá una semilla del agente entera dentro del rango del navegador.", true);
    return;
  }
  busy.training = true;
  notice("");
  renderTraining();
  try {
    state.training = await request("/api/training", data);
    scheduleTrainingPoll();
  } catch (error) {
    notice(error.message, true);
  } finally {
    busy.training = false;
    renderTraining();
  }
});

byId("evaluate-agents").addEventListener("click", async () => {
  busy.evaluation = true;
  notice("");
  renderEvaluation();
  try {
    state.evaluation = await request("/api/evaluation", {});
  } catch (error) {
    notice(error.message, true);
  } finally {
    busy.evaluation = false;
    renderEvaluation();
  }
});

async function start() {
  Object.assign(state, await request("/api/state"));
  agentSelect.value = state.season.agent;
  seedInput.value = state.season.seed;
  renderModels();
  renderSeason();
  renderTraining();
  renderEvaluation();
  scheduleTrainingPoll();
}

start().catch((error) => notice(error.message, true));

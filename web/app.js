// Coches IA — interfaz web. Python simula; aquí solo dibujamos y mandamos comandos.
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
const world = $("#world");
const ctx = world.getContext("2d");
const W = 1100, H = 800;
const CAR_L = 20, CAR_W = 10;
const SPEEDS = [[1, "x1"], [5, "x5"], [25, "x25"], [1000, "Máx"]];
const SPLIT_LABEL = { train: "Entrenamiento", test: "Prueba (no vistas)", custom: "Mis pistas" };
// Paleta (alineada con los tokens de style.css, sistema de diseño de ui-ux-pro-max)
const PALETTE = {
  accent: "#22C55E", warning: "#FACC15", info: "#38BDF8", danger: "#F87171", purple: "#C084FC",
  orange: "#FB923C", text: "#F8FAFC", muted: "#94A3B8", border: "#334155", card: "#0E1223",
};
const COLORS = {
  grass: "#14532D", asphalt: "#1E293B", wall: "#E2E8F0", cp: "rgba(255,255,255,0.05)",
  car: PALETTE.info, leader: PALETTE.warning, finished: PALETTE.accent, sensor: PALETTE.orange,
};
const FONT = "Fira Sans, system-ui, sans-serif";
const MONO = "Fira Code, ui-monospace, monospace";
const icon = (name) => `<svg class="i" aria-hidden="true"><use href="#i-${name}"/></svg>`;

// Marca un botón como activo (visual + accesible para lectores de pantalla)
function setActive(el, on) {
  el.classList.toggle("active", !!on);
  el.setAttribute("aria-pressed", on ? "true" : "false");
}

let tab = "train";
let tracks = [];
let frame = null;
let ws = null;
let historyVersion = -1, resultsVersion = -1, historyRows = [];
const layers = {};          // key -> {geo, canvas} | Promise

// ------------------------------------------------------------------ conexión

function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onopen = () => { $("#conn").textContent = "conectado"; $("#conn").className = ""; };
  ws.onclose = () => {
    $("#conn").textContent = "desconectado"; $("#conn").className = "off";
    setTimeout(connect, 1000);
  };
  ws.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.type === "frame") onFrame(m);
    else if (m.type === "error") toast(m.message, true);
  };
}
function send(cmd, extra = {}) {
  if (ws && ws.readyState === 1) ws.send(JSON.stringify({ cmd, ...extra }));
}

let toastTimer;
function toast(msg, error = false) {
  const t = $("#toast");
  t.innerHTML = `${icon(error ? "alert" : "check")}<span></span>`;
  t.querySelector("span").textContent = msg;
  t.className = error ? "error" : ""; t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), 4000);
}

// ------------------------------------------------------------------ pistas

async function loadTracks() {
  tracks = await (await fetch("/api/tracks")).json();
  const groups = (filter = () => true) => Object.keys(SPLIT_LABEL).map((split) => ({
    split, items: tracks.filter((t) => t.split === split && !t.error && filter(t)),
  })).filter((g) => g.items.length);

  // checklist de entrenamiento (conserva lo marcado)
  const checked = new Set($$("#train-tracks input:checked").map((i) => i.value));
  const first = !$("#train-tracks").children.length;
  $("#train-tracks").innerHTML = groups().map((g) => `
    <div class="group">${SPLIT_LABEL[g.split]}</div>
    ${g.items.map((t) => `<label class="check"><input type="checkbox" value="${t.key}"
      ${(first ? t.split === "train" : checked.has(t.key)) ? "checked" : ""}> ${t.name}</label>`).join("")}
  `).join("");

  updateTracksCount();
  // Precargar el dibujo de todas las pistas (así no hay que esperar al cambiar de pista)
  tracks.filter((t) => !t.error).forEach((t) => trackLayer(t.key));

  const label = (t) => `${t.name}${t.country ? " · " + t.country : ""}${t.length_m > 1500 ? ` (${(t.length_m / 1000).toFixed(1)} km)` : ""}`;
  const options = (filter) => groups(filter).map((g) => `<optgroup label="${SPLIT_LABEL[g.split]}">
    ${g.items.map((t) => `<option value="${t.key}">${label(t)}</option>`).join("")}
  </optgroup>`).join("");
  const sets = { "#watch-track": options(), "#manual-track": options(),
                 // el editor solo puede abrir pistas que caben en su lienzo (las creadas con él)
                 "#ed-load": options((t) => t.editable) || `<option value="">(aún no hay pistas creadas con el editor)</option>` };
  for (const [sel, html] of Object.entries(sets)) {
    const prev = $(sel).value;
    $(sel).innerHTML = html;
    if (prev) $(sel).value = prev;
  }
  if (!$("#watch-track").dataset.init) {
    const t = tracks.find((t) => t.split === "test");
    if (t) $("#watch-track").value = t.key;
    $("#watch-track").dataset.init = 1;
  }
}

// Cada pista se pide una vez al servidor y se convierte en trazos vectoriales (Path2D),
// así se puede dibujar con cualquier zoom sin perder nitidez.
function trackLayer(key) {
  if (!layers[key]) {
    layers[key] = fetch(`/api/track?key=${encodeURIComponent(key)}`)
      .then((r) => r.json())
      .then((geo) => { layers[key] = { geo, paths: buildPaths(geo), ready: true }; });
  }
  return layers[key].ready ? layers[key] : null;
}

function ringPath(pts, path = new Path2D()) {
  path.moveTo(...pts[0]);
  for (let i = 1; i < pts.length; i++) path.lineTo(...pts[i]);
  path.closePath();
  return path;
}

function buildPaths(geo) {
  const { left: L, right: R } = geo;
  const road = ringPath(R, ringPath(L));          // se rellena con "evenodd": queda el anillo
  const walls = ringPath(R, ringPath(L));
  // Tramos sobre un puente: se vuelven a dibujar encima, con sombra (ej. Suzuka)
  const bridge = new Path2D(), bridgeEdges = new Path2D();
  const n = L.length;
  (geo.bridge || []).forEach((h, i) => {
    if (h < 1.5) return;
    const j = (i + 1) % n;
    bridge.moveTo(...L[i]); bridge.lineTo(...L[j]); bridge.lineTo(...R[j]); bridge.lineTo(...R[i]); bridge.closePath();
    bridgeEdges.moveTo(...L[i]); bridgeEdges.lineTo(...L[j]);     // solo los bordes (barandas)
    bridgeEdges.moveTo(...R[i]); bridgeEdges.lineTo(...R[j]);
  });
  const hasBridge = (geo.bridge || []).some((h) => h >= 1.5);
  return { road, walls, bridge: hasBridge ? bridge : null, bridgeEdges };
}

// ------------------------------------------------------------------ cámara 2D

let cam2d = localStorage.getItem("cam2d") || "follow";
let zoom2d = +(localStorage.getItem("zoom2d") || 0.8);
const cam2dPos = { x: 0, y: 0, s: 1, key: null };

function camera2d(f, geo) {
  const [x0, y0, x1, y1] = geo.bbox;
  const fitS = Math.min(W / (x1 - x0), H / (y1 - y0)) * 0.94;
  let tx = (x0 + x1) / 2, ty = (y0 + y1) / 2, ts = fitS;
  if (cam2d === "follow" && f.cars[f.leader]) {
    [tx, ty] = f.cars[f.leader];
    ts = Math.max(zoom2d, fitS);
  }
  if (cam2dPos.key !== f.track) Object.assign(cam2dPos, { x: tx, y: ty, s: ts, key: f.track });
  const k = 0.18;                       // suavizado
  cam2dPos.x += (tx - cam2dPos.x) * k;
  cam2dPos.y += (ty - cam2dPos.y) * k;
  cam2dPos.s += (ts - cam2dPos.s) * k;
  return cam2dPos;
}

function drawTrack(g, geo) {
  g.fillStyle = COLORS.grass;
  g.fillRect(0, 0, W, H);
  const { left: L, right: R } = geo;
  const n = L.length;
  g.fillStyle = COLORS.asphalt;
  g.strokeStyle = COLORS.asphalt;
  g.lineWidth = 1;
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n;
    g.beginPath();
    g.moveTo(...L[i]); g.lineTo(...L[j]); g.lineTo(...R[j]); g.lineTo(...R[i]);
    g.closePath(); g.fill(); g.stroke();
  }
  g.strokeStyle = COLORS.cp;
  for (let i = 0; i < n; i++) { g.beginPath(); g.moveTo(...L[i]); g.lineTo(...R[i]); g.stroke(); }
  g.strokeStyle = COLORS.wall;
  g.lineWidth = 3;
  for (const b of [L, R]) {
    g.beginPath(); g.moveTo(...b[0]);
    for (const p of b) g.lineTo(...p);
    g.closePath(); g.stroke();
  }
  // meta a cuadros
  const a = L[0], b = R[0];
  for (let k = 0; k < 8; k++) {
    g.strokeStyle = k % 2 ? "#000" : "#fff";
    g.lineWidth = 6;
    g.beginPath();
    g.moveTo(a[0] + (b[0] - a[0]) * k / 8, a[1] + (b[1] - a[1]) * k / 8);
    g.lineTo(a[0] + (b[0] - a[0]) * (k + 1) / 8, a[1] + (b[1] - a[1]) * (k + 1) / 8);
    g.stroke();
  }
}

// ------------------------------------------------------------------ dibujo de la carrera

function drawStartLine(geo, s) {
  const a = geo.left[0], b = geo.right[0];
  ctx.lineWidth = Math.max(6, 4 / s);
  for (let k = 0; k < 8; k++) {
    ctx.strokeStyle = k % 2 ? "#000" : "#fff";
    ctx.beginPath();
    ctx.moveTo(a[0] + (b[0] - a[0]) * k / 8, a[1] + (b[1] - a[1]) * k / 8);
    ctx.lineTo(a[0] + (b[0] - a[0]) * (k + 1) / 8, a[1] + (b[1] - a[1]) * (k + 1) / 8);
    ctx.stroke();
  }
}

function drawCar(x, y, a, color, outline, scale = 1) {
  ctx.save();
  ctx.translate(x, y); ctx.rotate(a);
  if (scale !== 1) ctx.scale(scale, scale);
  ctx.fillStyle = color;
  ctx.fillRect(-CAR_L / 2, -CAR_W / 2, CAR_L, CAR_W);
  ctx.fillStyle = "rgba(0,0,0,0.45)";
  ctx.fillRect(CAR_L / 2 - 6, -CAR_W / 2 + 2, 3, CAR_W - 4);   // parabrisas: indica el frente
  if (outline) { ctx.strokeStyle = "#000"; ctx.lineWidth = 1.5; ctx.strokeRect(-CAR_L / 2, -CAR_W / 2, CAR_L, CAR_W); }
  ctx.restore();
}

function drawRace() {
  const f = frame;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  if (!f || !f.track) {
    ctx.fillStyle = COLORS.grass; ctx.fillRect(0, 0, W, H);
    ctx.fillStyle = "rgba(248,250,252,0.8)"; ctx.font = `500 26px ${FONT}`; ctx.textAlign = "center";
    ctx.fillText(idleMessage(), W / 2, H / 2);
    ctx.textAlign = "start";
    return;
  }
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = COLORS.grass;
  ctx.fillRect(0, 0, W, H);
  const layer = trackLayer(f.track);
  if (!layer) return;
  const cam = camera2d(f, layer.geo);
  const s = cam.s;
  ctx.setTransform(s, 0, 0, s, W / 2 - cam.x * s, H / 2 - cam.y * s);

  // Pista: asfalto (anillo), paredes, meta y puentes
  ctx.fillStyle = COLORS.asphalt;
  ctx.fill(layer.paths.road, "evenodd");
  ctx.strokeStyle = COLORS.wall;
  ctx.lineWidth = Math.max(2, 2 / s);
  ctx.stroke(layer.paths.walls);
  drawStartLine(layer.geo, s);
  const carScale = Math.max(1, 9 / (CAR_L * s));          // en vista completa, coches visibles

  const racerColors = f.racers ? f.racers.map((r) => r.color) : null;
  const drawCars = (onBridge) => f.cars.forEach(([x, y, a, st, z, b], i) => {
    if (st === 0 || i === f.leader) return;
    if (layer.paths.bridge && ((b || 0) > 1.5) !== onBridge) return;
    const color = racerColors ? racerColors[i] : st === 2 ? COLORS.finished : COLORS.car;
    drawCar(x, y, a, color, !!racerColors, carScale);
  });
  drawCars(false);
  if (layer.paths.bridge) {               // el puente tapa a los coches que pasan por debajo
    ctx.save();
    ctx.shadowColor = "rgba(0,0,0,0.6)"; ctx.shadowBlur = 18 * s; ctx.shadowOffsetY = 6 * s;
    ctx.fillStyle = "#28354A";
    ctx.fill(layer.paths.bridge);
    ctx.restore();
    ctx.strokeStyle = COLORS.wall; ctx.lineWidth = Math.max(2, 2 / s);
    ctx.stroke(layer.paths.bridgeEdges);
    drawCars(true);
  }

  const [lx, ly, la, ls] = f.cars[f.leader];
  if (ls === 1) {   // sensores del líder
    ctx.strokeStyle = COLORS.sensor; ctx.fillStyle = COLORS.sensor; ctx.lineWidth = Math.max(1, 1.2 / s);
    f.sensor_angles.forEach((deg, k) => {
      const ang = la + deg * Math.PI / 180, d = f.sensors[k] * f.sensor_length;
      const ex = lx + Math.cos(ang) * d, ey = ly + Math.sin(ang) * d;
      ctx.beginPath(); ctx.moveTo(lx, ly); ctx.lineTo(ex, ey); ctx.stroke();
      ctx.beginPath(); ctx.arc(ex, ey, Math.max(3, 3 / s), 0, 7); ctx.fill();
    });
  }
  if (ls !== 0 || f.mode === "manual") {
    const color = racerColors ? racerColors[f.leader] : COLORS.leader;
    drawCar(lx, ly, la, color, true, carScale * (cam2d === "fit" ? 1.5 : 1));
  }
}

function idleMessage() {
  return { train: "Pulsa «Empezar de cero» para entrenar",
           watch: "Elige una pista y pulsa «Ver carrera»",
           manual: "Elige una pista y pulsa «Empezar»" }[tab] || "";
}

function drawNetwork(brain) {
  const c = $("#net"), g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  const { layers: sizes, weights, activations } = brain;
  const padX = 40, padY = 30;
  const pos = sizes.map((n, li) => {
    const x = padX + li * (c.width - 2 * padX) / (sizes.length - 1);
    return Array.from({ length: n }, (_, k) => [x, padY + (k + 0.5) * (c.height - 2 * padY) / n]);
  });
  weights.forEach((Wm, li) => {
    const max = Math.max(...Wm.flat().map(Math.abs)) || 1;
    Wm.forEach((row, a) => row.forEach((w, b) => {
      const v = w / max;
      if (Math.abs(v) < 0.2) return;
      // Positivo = verde continuo, negativo = rojo punteado (no depende solo del color)
      g.strokeStyle = v > 0 ? `rgba(34,197,94,${Math.abs(v)})` : `rgba(248,113,113,${Math.abs(v)})`;
      g.setLineDash(v > 0 ? [] : [5, 4]);
      g.lineWidth = 1 + Math.abs(v) * 1.5;
      g.beginPath(); g.moveTo(...pos[li][a]); g.lineTo(...pos[li + 1][b]); g.stroke();
    }));
  });
  g.setLineDash([]);
  activations.forEach((acts, li) => acts.forEach((v, k) => {
    const lum = Math.round(127 + 127 * Math.max(-1, Math.min(1, v)));
    g.fillStyle = `rgb(${lum},${lum},${lum})`;
    g.strokeStyle = PALETTE.muted;
    g.beginPath(); g.arc(...pos[li][k], 9, 0, 7); g.fill(); g.stroke();
  }));
  g.fillStyle = PALETTE.muted; g.font = `20px ${FONT}`; g.textAlign = "center";
  const outX = pos[pos.length - 1][0][0];
  ["volante", "gas"].forEach((t, k) => g.fillText(t, outX - 10, pos[pos.length - 1][k][1] - 16));
  g.fillText("sensores + vel.", pos[0][0][0] + 30, 20);
  g.textAlign = "start";
}

// ------------------------------------------------------------------ estado que llega del servidor

function onFrame(f) {
  frame = f;
  $("#busy").hidden = !f.busy;
  $("#busy").textContent = f.busy || "";
  $$(".speeds button").forEach((b) => setActive(b, +b.dataset.speed === f.speed));
  $("#btn-pause").innerHTML = f.paused ? `${icon("play")}<span>Seguir</span>` : `${icon("pause")}<span>Pausar</span>`;

  const showNet = f.brain && tab !== "editor" && tab !== "manual";
  $("#net-box").hidden = !showNet;
  if (showNet) drawNetwork(f.brain);

  // HUD sobre la pista
  $("#hud").innerHTML = tab === "editor" ? "" : !f.track ? (use3d() ? idleMessage() : "") :
    `<b>${f.track_name}</b> · ${f.time.toFixed(1)} s` +
    (f.mode === "train" ? ` · Gen ${f.train.gen} · vivos ${f.alive}/${f.total}` : "") +
    (f.paused ? " · PAUSA" : "");

  if (f.settings) renderLab(f);
  renderTrainSummary(f);
  renderStats(f);
  if (f.mode === "watch") renderRacers(f.racers);
  if (f.mode === "manual") renderManual(f);

  if (f.history_version !== historyVersion) {
    historyVersion = f.history_version;
    fetch("/api/history").then((r) => r.json()).then((rows) => { historyRows = rows; drawChart(); drawStatsChart(); });
  }
  if (f.results_version !== resultsVersion) {
    const first = resultsVersion === -1;
    resultsVersion = f.results_version;
    fetch("/api/results").then((r) => r.json()).then((res) => renderResults(res, first));
  }
}

let lastRecords = [];

// Resumen en palabras de lo que está pasando + qué botones mostrar
function renderTrainSummary(f) {
  const training = f.training;          // null | "running" | "paused"
  $("#train-idle").hidden = !!training;
  $("#train-running").hidden = !training;
  $("#btn-resume").hidden = f.champions_gen == null;
  const disabled = !!f.busy;
  // Empezar se bloquea mientras hay un trabajo en curso; Pausar/Terminar siempre funcionan
  // (Terminar espera su turno si coincide con un autoguardado)
  for (const id of ["#btn-train", "#btn-resume"]) $(id).disabled = disabled;

  let html;
  if (f.busy && !(training === "running" && f.train)) {
    html = `<div class="big">${f.busy}</div><div class="bar"><i class="indeterminate"></i></div>`;
  } else if (training && f.train) {
    const t = f.train, last = t.last, total = f.total;
    const lead = Math.round(f.leader_progress * 100);
    html = `<div class="big">Generación ${t.gen} · ${f.track_name}</div>
      <div class="dim">Pista ${t.track_index} de ${t.n_tracks} · ${f.time.toFixed(1)} s${training === "paused" ? " · <b>en pausa</b>" : ""}</div>
      <div class="bar"><i style="width:${lead}%"></i></div>
      Quedan <b>${f.alive}</b> de ${total} coches; el que va adelante lleva el <b>${lead}%</b> de la vuelta.`;
    if (last) {
      html += `<div class="dim">Generación anterior (${last.track}): ` +
        (last.finished ? `<span class="good">${last.finished} completaron la vuelta</span>` +
          (last.lap ? `, la mejor en ${last.lap.toFixed(2)} s` : "") : "nadie completó la vuelta") + ".</div>";
    }
    if (f.busy) html += `<div class="dim busy-line">${icon("save")}${f.busy}</div>`;
    lastRecords = t.records;
  } else {
    const n = $$("#train-tracks input:checked").length;
    html = `<div class="big">Listo para entrenar</div>
      <div class="dim">${n} pista${n === 1 ? "" : "s"} · ${f.settings ? f.settings.population : 100} coches por generación. ` +
      (f.champions_gen != null
        ? `Tienes campeones guardados (generación ${f.champions_gen}): puedes continuar desde ellos o empezar de cero.`
        : "Todos empiezan con cerebros al azar; cada generación hereda de los mejores.") + "</div>";
  }
  $("#train-summary").innerHTML = html;

  $("#records").innerHTML = `<tr><th>Pista</th><th>Mejor vuelta</th><th>Gen</th></tr>` +
    (lastRecords.length ? lastRecords.map((r) => `<tr><td>${r.track}</td><td>${r.lap.toFixed(2)} s</td><td>${r.gen}</td></tr>`).join("")
      : `<tr><td colspan="3" class="hint">Aún nadie completa una vuelta</td></tr>`);
}
function renderRecords() { /* los récords llegan en cada frame; nada extra */ }

function renderRacers(racers) {
  $("#racers").innerHTML = racers.map((r) => {
    const now = r.lap != null ? `<span class="ok">${r.lap.toFixed(2)} s</span>`
      : r.state === 0 ? `<span class="fail">chocó (${Math.round(r.progress * 100)}%)</span>`
      : `${Math.round(r.progress * 100)}%`;
    const last = r.last == null ? "" : ` · antes: ${typeof r.last === "number" ? r.last.toFixed(2) + " s" : r.last}`;
    return `<div class="racer"><span class="dot" style="background:${r.color}"></span>
      <span class="name">${r.name}</span>${miniStats(r.stats)}<span class="val">${now}${last}</span></div>`;
  }).join("");
}

function renderManual(f) {
  $("#manual-status").textContent = f.status || "";
  $("#manual-sensors").innerHTML = `<dt>Tiempo</dt><dd>${f.time.toFixed(2)} s</dd>
    <dt>Velocidad</dt><dd>${f.leader_speed.toFixed(1)}</dd>
    <dt>Vuelta</dt><dd>${(f.leader_progress * 100).toFixed(0)}%</dd>` +
    f.sensor_angles.map((a, k) => `<dt>Sensor ${a > 0 ? "+" : ""}${a}°</dt><dd>${f.sensors[k].toFixed(2)}</dd>`).join("");
}

function resultsTable(res) {
  const cell = (c) => c.lap != null ? `<td class="ok">${c.lap.toFixed(2)}s</td>`
    : `<td class="fail">${Math.round(c.progress * 100)}%</td>`;
  return `<div class="scroll-x"><table class="table">
    <tr><th></th>${res.tracks.map((t) => `<th title="${t}">${t.split(/[ -]/)[0].slice(0, 9)}</th>`).join("")}<th>Vueltas</th></tr>
    ${res.rows.map((r) => `<tr><td>${r.name.replace("Campeon", "C")}</td>${r.cells.map(cell).join("")}
      <td>${r.completed}/${res.tracks.length}</td></tr>`).join("")}
  </table></div><p class="hint">Verde = tiempo de vuelta · rojo = % recorrido antes de chocar</p>`;
}

function renderResults(res, silent) {
  if (!res || !res.kind) return;
  if (res.kind === "error") { if (!silent) toast(res.message, true); return; }
  if (res.kind === "champions") {
    $("#champions-result").innerHTML = `<p class="hint">Campeones guardados en la generación ${res.generation ?? "?"}. Así les fue en las pistas de entrenamiento:</p>` + resultsTable(res);
    if (!silent) toast(res.auto ? `Campeones guardados automáticamente (generación ${res.generation})`
                                : "¡Campeones guardados! Míralos en la pestaña Campeones.");
  }
  if (res.kind === "test") {
    $("#test-result").innerHTML = resultsTable(res);
    if (!silent) toast("Evaluación terminada");
  }
}

function drawChart() {
  const c = $("#chart"), g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  const pad = 44, w = c.width - pad - 14, h = c.height - 54;
  const y = (v) => 14 + h - (v / 2) * h;
  g.strokeStyle = PALETTE.border; g.fillStyle = PALETTE.muted; g.font = `20px ${MONO}`; g.lineWidth = 1;
  for (const v of [0, 1, 2]) {
    g.beginPath(); g.moveTo(pad, y(v)); g.lineTo(pad + w, y(v)); g.stroke();
    g.fillText(v, 14, y(v) + 6);
  }
  if (!historyRows.length) {
    g.font = `22px ${FONT}`; g.fillText("Aún no hay generaciones", pad + 20, c.height / 2);
    return;
  }
  const n = historyRows.length;
  const x = (i) => pad + (n === 1 ? w / 2 : (i * w) / (n - 1));
  // Promedio = punteado azul, mejor = continuo amarillo (se distinguen sin depender del color)
  for (const [key, color, dash] of [["mean", PALETTE.info, [8, 6]], ["best", PALETTE.warning, []]]) {
    g.strokeStyle = color; g.lineWidth = 3.5; g.setLineDash(dash); g.beginPath();
    historyRows.forEach((r, i) => (i ? g.lineTo(x(i), y(r[key])) : g.moveTo(x(i), y(r[key]))));
    g.stroke();
  }
  g.setLineDash([]);
  g.lineWidth = 1;
  g.fillStyle = PALETTE.muted; g.font = `20px ${MONO}`;
  g.fillText(`gen ${historyRows[0].gen} → ${historyRows[n - 1].gen}`, pad, c.height - 12);

  // Marcas de cambios en el laboratorio (se aplican entre la generación i y la i+1)
  const marks = [];
  historyRows.forEach((r, i) => {
    if (!r.changes || !r.changes.length) return;
    marks.push(r);
    const xm = i + 1 < n ? (x(i) + x(i + 1)) / 2 : x(i);
    g.strokeStyle = PALETTE.purple; g.lineWidth = 2; g.setLineDash([5, 5]);
    g.beginPath(); g.moveTo(xm, 14); g.lineTo(xm, 14 + h); g.stroke();
    g.setLineDash([]);
    g.fillStyle = PALETTE.purple; g.font = `600 20px ${MONO}`;
    g.fillText(marks.length, xm + 5, 32);
  });
  $("#changes").innerHTML = marks.map((r, k) =>
    `<li><b>${k + 1}</b>gen ${r.gen}→${r.gen + 1}: ${r.changes.join(", ")}</li>`).join("");
}

// ------------------------------------------------------------------ editor de pistas

const ed = { points: [], undo: [], drag: -1, preview: null, timer: null };

function edCoords(e) {
  const r = world.getBoundingClientRect();
  return [(e.clientX - r.left) * W / r.width, (e.clientY - r.top) * H / r.height];
}
function edPush() { ed.undo.push(JSON.stringify(ed.points)); if (ed.undo.length > 100) ed.undo.shift(); }
function edUndo() { if (ed.undo.length) { ed.points = JSON.parse(ed.undo.pop()); edChanged(); } }

function distToSegment(p, a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1];
  const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy || 1)));
  return Math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy);
}

function edChanged() {
  clearTimeout(ed.timer);
  ed.timer = setTimeout(async () => {
    if (ed.points.length < 4) {
      ed.preview = null;
      showProblems([`Faltan puntos: ${ed.points.length}/4 mínimo`]);
      return;
    }
    const r = await fetch("/api/preview", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ points: ed.points, width: +$("#ed-width").value }),
    });
    ed.preview = await r.json();
    showProblems(ed.preview.problems);
  }, 120);
}

function showProblems(problems) {
  const ul = $("#ed-problems");
  ul.className = problems.length ? "" : "ok";
  ul.innerHTML = problems.length ? problems.map((p) => `<li>${p}</li>`).join("")
    : `<li class="valid">${icon("check")}Pista válida</li>`;
}

function drawEditor() {
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  if (ed.preview && ed.preview.left) drawTrack(ctx, ed.preview);
  else { ctx.fillStyle = COLORS.grass; ctx.fillRect(0, 0, W, H); }
  const pts = ed.points;
  if (pts.length > 1) {
    ctx.setLineDash([6, 6]); ctx.strokeStyle = "rgba(255,255,255,0.5)"; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(...pts[0]);
    pts.forEach((p) => ctx.lineTo(...p));
    if (pts.length > 2) ctx.closePath();
    ctx.stroke(); ctx.setLineDash([]);
  }
  if (pts.length > 1) {   // flecha de sentido
    const [a, b] = pts, ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
    ctx.save(); ctx.translate(...a); ctx.rotate(ang);
    ctx.fillStyle = PALETTE.danger;
    ctx.beginPath(); ctx.moveTo(34, 0); ctx.lineTo(18, -8); ctx.lineTo(18, 8); ctx.fill();
    ctx.fillRect(10, -2, 10, 4);
    ctx.restore();
  }
  pts.forEach((p, i) => {
    ctx.fillStyle = i === 0 ? PALETTE.danger : PALETTE.warning;
    ctx.strokeStyle = "#020617"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(...p, i === 0 ? 9 : 7, 0, 7); ctx.fill(); ctx.stroke();
  });
  if (!pts.length) {
    ctx.fillStyle = "rgba(248,250,252,0.8)"; ctx.font = `500 24px ${FONT}`; ctx.textAlign = "center";
    ctx.fillText("Haz clic para poner puntos de la línea central (mínimo 4)", W / 2, H / 2);
    ctx.textAlign = "start";
  }
}

world.addEventListener("contextmenu", (e) => tab === "editor" && e.preventDefault());
world.addEventListener("mousedown", (e) => {
  if (tab !== "editor") return;
  const p = edCoords(e);
  const hit = ed.points.findIndex((q) => Math.hypot(q[0] - p[0], q[1] - p[1]) < 12);
  if (e.button === 2) {
    if (hit >= 0) { edPush(); ed.points.splice(hit, 1); edChanged(); }
    return;
  }
  edPush();
  if (hit >= 0) { ed.drag = hit; return; }
  let best = -1, bestD = 30;
  if (ed.points.length >= 3) {
    ed.points.forEach((a, i) => {
      const d = distToSegment(p, a, ed.points[(i + 1) % ed.points.length]);
      if (d < bestD) { bestD = d; best = i; }
    });
  }
  if (best >= 0) { ed.points.splice(best + 1, 0, p); ed.drag = best + 1; }
  else { ed.points.push(p); ed.drag = ed.points.length - 1; }
  edChanged();
});
window.addEventListener("mousemove", (e) => {
  if (tab !== "editor" || ed.drag < 0) return;
  const [x, y] = edCoords(e);
  ed.points[ed.drag] = [Math.max(0, Math.min(W, x)), Math.max(0, Math.min(H, y))];
  edChanged();
});
window.addEventListener("mouseup", () => (ed.drag = -1));

$("#ed-width").addEventListener("input", () => { $("#ed-width-val").textContent = $("#ed-width").value; edChanged(); });
$("#ed-undo").onclick = edUndo;
$("#ed-clear").onclick = () => { if (ed.points.length && confirm("¿Borrar todos los puntos?")) { edPush(); ed.points = []; edChanged(); } };
$("#ed-reverse").onclick = () => { if (ed.points.length > 2) { edPush(); ed.points = [ed.points[0], ...ed.points.slice(1).reverse()]; edChanged(); } };
$("#ed-load-btn").onclick = async () => {
  const key = $("#ed-load").value;
  if (!key) return;
  const geo = await (await fetch(`/api/track?key=${encodeURIComponent(key)}`)).json();
  edPush();
  ed.points = geo.control.map((p) => [...p]);
  $("#ed-width").value = geo.width; $("#ed-width-val").textContent = geo.width;
  $("#ed-name").value = geo.name;
  $("#ed-split").value = key.split("/")[0];
  edChanged();
};
$("#ed-save").onclick = async () => {
  const body = { name: $("#ed-name").value, split: $("#ed-split").value, width: +$("#ed-width").value,
                 points: ed.points, overwrite: $("#ed-overwrite").checked };
  const r = await fetch("/api/tracks", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const res = await r.json();
  if (!r.ok) { showProblems(res.problems || [res.error]); toast("No se guardó: revisa los problemas", true); return; }
  delete layers[res.key];
  await loadTracks();
  toast(`Pista guardada como ${res.key}`);
};
$("#ed-delete").onclick = async () => {
  const key = $("#ed-load").value;
  if (!key || !confirm(`¿Borrar definitivamente la pista ${key}?`)) return;
  const r = await fetch(`/api/track?key=${encodeURIComponent(key)}`, { method: "DELETE" });
  if (r.ok) { delete layers[key]; await loadTracks(); toast(`Pista ${key} borrada`); }
  else toast((await r.json()).error, true);
};

// ------------------------------------------------------------------ laboratorio genético

const pct = (v) => `${Math.round(v * 100)}%`;
const LAB = [
  { group: "Población" },
  { key: "population", label: "Coches por generación", min: 10, max: 300, step: 10,
    help: "Más coches = más ideas por generación, pero cada generación tarda más." },
  { key: "elite", label: "Campeones que pasan intactos (élite)", min: 0, max: 30, step: 1,
    help: "Los N mejores se copian tal cual. Con 0 se puede perder lo aprendido." },
  { key: "immigrants", label: "Inmigrantes aleatorios", min: 0, max: 0.5, step: 0.05, fmt: pct,
    help: "Coches nuevos con cerebro al azar en cada generación: aportan diversidad." },
  { group: "Selección de padres" },
  { key: "selection", label: "Método", options: [["tournament", "Torneo"], ["roulette", "Ruleta"], ["top", "Solo los mejores"]],
    help: { tournament: "Se toman N coches al azar y el mejor de ellos es padre.",
            roulette: "Cualquiera puede ser padre; cuanto más fitness, más probabilidad.",
            top: "Solo el top X% puede tener hijos (todos con la misma probabilidad)." } },
  { key: "tournament_size", label: "Tamaño del torneo", min: 2, max: 20, step: 1, show: (s) => s.selection === "tournament",
    help: "Más grande = más presión: casi siempre ganan los mejores." },
  { key: "top_percent", label: "Pueden ser padres", min: 0.02, max: 1, step: 0.02, fmt: pct, show: (s) => s.selection === "top",
    help: "Porcentaje de los mejores que pueden reproducirse." },
  { group: "Cómo son los hijos" },
  { key: "crossover", label: "Tipo de hijo", options: [["uniform", "Mezcla peso por peso"], ["neuron", "Mezcla por neurona"], ["average", "Promedio de los padres"], ["none", "Clon (un solo padre)"]],
    help: { uniform: "Cada conexión de la red se hereda al azar de papá o mamá.",
            neuron: "Cada neurona se hereda completa de uno de los padres (suele funcionar mejor).",
            average: "Cada conexión es un punto intermedio entre los dos padres.",
            none: "Copia de un solo padre + mutación." } },
  { key: "crossover_rate", label: "Hijos con dos padres", min: 0, max: 1, step: 0.05, fmt: pct, show: (s) => s.crossover !== "none",
    help: "El resto son clones de un solo padre (siempre con mutación)." },
  { group: "Mutación" },
  { key: "mutation_rate", label: "Conexiones que mutan", min: 0, max: 1, step: 0.01, fmt: pct,
    help: "Qué porcentaje de las conexiones de la red cambia en cada hijo." },
  { key: "mutation_type", label: "Tipo de mutación", options: [["gauss", "Empujón (suma ruido)"], ["reset", "Reinicio (valor nuevo al azar)"]],
    help: { gauss: "Ajusta un poco el valor que ya tenía: refina lo aprendido.",
            reset: "Lo reemplaza por completo: más radical, puede olvidar cosas." } },
  { key: "mutation_strength", label: "Fuerza", min: 0, max: 3, step: 0.05, fmt: (v) => v.toFixed(2), show: (s) => s.mutation_type === "gauss",
    help: "Qué tan grande es el empujón (0.1 = sutil, 1 = brusco)." },
  { key: "adaptive", label: "Mutación adaptativa", check: true,
    help: "Si una pista no mejora respecto a la última vez, la mutación sube sola (hasta x2, máx. 50% de conexiones); al mejorar, baja." },
];

let labSettings = null, presets = {}, labTimer = null, labLockUntil = 0;
const labPending = {};

function buildLab() {
  $("#lab-controls").innerHTML = LAB.map((c) => {
    if (c.group) return `<div class="lab-group">${c.group}</div>`;
    let input;
    if (c.options) input = `<select data-key="${c.key}">${c.options.map(([v, l]) => `<option value="${v}">${l}</option>`).join("")}</select>`;
    else if (c.check) input = `<label class="check"><input type="checkbox" data-key="${c.key}"> ${c.label}</label>`;
    else input = `<input type="range" data-key="${c.key}" min="${c.min}" max="${c.max}" step="${c.step}">`;
    const top = c.check ? "" : `<div class="top"><span>${c.label}</span><span class="val" data-val="${c.key}"></span></div>`;
    return `<div class="lab-field" data-field="${c.key}">${top}${input}<div class="help" data-help="${c.key}"></div></div>`;
  }).join("");

  $$("#lab-controls [data-key]").forEach((el) => {
    const c = LAB.find((x) => x.key === el.dataset.key);
    const read = () => c.check ? el.checked : c.options ? el.value : +el.value;
    el.addEventListener("input", () => {
      labSettings[c.key] = read();
      labPending[c.key] = read();
      refreshLab(false);
      clearTimeout(labTimer);
      labTimer = setTimeout(() => {
        send("settings", { values: { ...labPending } });
        for (const k in labPending) delete labPending[k];
        labLockUntil = Date.now() + 400;   // espera a que el servidor confirme
      }, 250);
    });
  });
}

function refreshLab(setInputs = true) {
  if (!labSettings) return;
  for (const c of LAB) {
    if (c.group) continue;
    const v = labSettings[c.key];
    const el = $(`#lab-controls [data-key="${c.key}"]`);
    if (setInputs && document.activeElement !== el) {
      if (c.check) el.checked = v; else el.value = v;
    }
    const val = $(`[data-val="${c.key}"]`);
    if (val) val.textContent = c.fmt ? c.fmt(v) : c.options ? "" : v;
    $(`[data-help="${c.key}"]`).textContent = typeof c.help === "object" ? c.help[v] : c.help;
    $(`[data-field="${c.key}"]`).hidden = c.show ? !c.show(labSettings) : false;
  }
  // ¿Coincide con algún preset?
  const match = Object.entries(presets).find(([, p]) =>
    Object.keys(p.values).every((k) => p.values[k] === labSettings[k]));
  $$("#lab-presets button").forEach((b) => setActive(b, !!match && b.dataset.preset === match[0]));
  $("#lab-preset-help").textContent = match ? presets[match[0]].help : "Personalizado: tus propios ajustes.";
}

function renderLab(f) {
  // Mientras el usuario mueve un control, no pisamos su valor con el del servidor
  if (!Object.keys(labPending).length && Date.now() > labLockUntil) {
    labSettings = { ...f.settings };
    refreshLab();
  }
  const lab = f.lab;
  if (!lab) { $("#lab-status").innerHTML = ""; return; }
  const e = lab.evolution;
  let html = "";
  if (e) {
    html += `Última generación: <b>${e.elite}</b> élite · <b>${e.immigrants}</b> inmigrantes · <b>${e.children}</b> hijos (${e.crossed} con dos padres)<br>`;
    html += `Mutación aplicada: <b>${pct(e.rate)}</b> de conexiones${labSettings.mutation_type === "gauss" ? ` · fuerza <b>${e.strength.toFixed(2)}</b>` : ""}`;
    if (e.boost > 1.01) html += ` <span class="boost">(x${e.boost.toFixed(1)} por estancamiento)</span>`;
  } else {
    html += "Aún no termina la primera generación.";
  }
  if (lab.pending.length) html += `<div class="pending">Se aplicará en la próxima generación: ${lab.pending.join(" · ")}</div>`;
  $("#lab-status").innerHTML = html;
}

async function loadPresets() {
  presets = await (await fetch("/api/presets")).json();
  $("#lab-presets").innerHTML = Object.entries(presets)
    .map(([k, p]) => `<button data-preset="${k}" title="${p.help}">${p.label}</button>`).join("");
  $("#lab-presets").onclick = (e) => e.target.dataset.preset && send("preset", { name: e.target.dataset.preset });
  refreshLab();
}

// ------------------------------------------------------------------ estadísticas del coche

const STAT_COLORS = [PALETTE.danger, PALETTE.warning, PALETTE.info, PALETTE.accent, PALETTE.purple];
const MODE_LABELS = { locked: "Bloqueada", low: "Poca", normal: "Normal", high: "Mucha", random: "Al azar" };
let statsMeta = null, statsLockUntil = 0;

async function loadStatsMeta() {
  statsMeta = await (await fetch("/api/stats-meta")).json();
  $("#stats-rows").innerHTML = statsMeta.keys.map((k, i) => `
    <div class="stat-row" data-stat="${k}">
      <div class="head"><span class="name"><i class="dot" style="background:${STAT_COLORS[i]}"></i>${statsMeta.names[k]}</span>
        <span class="num"></span></div>
      <div class="body">
        <div class="track"><div class="fill" style="background:${STAT_COLORS[i]};width:0"></div><div class="tick" hidden></div></div>
        <select title="Cuánto muta esta estadística en cada hijo">
          ${statsMeta.modes.map((m) => `<option value="${m}">${MODE_LABELS[m]}</option>`).join("")}
        </select>
      </div>
    </div>`).join("");
  $$("#stats-rows select").forEach((sel) => sel.addEventListener("change", () => {
    statsLockUntil = Date.now() + 600;
    send("settings", { values: { stat_modes: { [sel.closest(".stat-row").dataset.stat]: sel.value } } });
  }));
  $("#stats-init").addEventListener("change", () => {
    statsLockUntil = Date.now() + 600;
    send("settings", { values: { stats_init: $("#stats-init").value } });
  });
  drawStatsChart();
}

function renderStats(f) {
  if (!statsMeta || !f.settings) return;
  const max = statsMeta.max;
  const last = historyRows.length ? historyRows[historyRows.length - 1].stats_top : null;
  const leader = f.mode === "train" ? f.leader_stats : null;
  statsMeta.keys.forEach((k, i) => {
    const row = $(`.stat-row[data-stat="${k}"]`);
    const avg = last ? last[i] : null;
    row.querySelector(".fill").style.width = avg == null ? "0" : `${(avg / max) * 100}%`;
    const tick = row.querySelector(".tick");
    tick.hidden = !leader;
    if (leader) tick.style.left = `calc(${(leader[i] / max) * 100}% - 1px)`;
    row.querySelector(".num").textContent =
      (avg == null ? "" : `prom. ${avg.toFixed(0)}`) + (leader ? ` · líder ${leader[i].toFixed(0)}` : "");
    const sel = row.querySelector("select");
    if (Date.now() > statsLockUntil && document.activeElement !== sel) sel.value = f.settings.stat_modes[k];
  });
  if (Date.now() > statsLockUntil && document.activeElement !== $("#stats-init")) {
    $("#stats-init").value = f.settings.stats_init;
  }
}

function drawStatsChart() {
  const c = $("#stats-chart"), g = c.getContext("2d");
  if (!statsMeta) return;
  g.clearRect(0, 0, c.width, c.height);
  const pad = 44, w = c.width - pad - 70, h = c.height - 58, max = statsMeta.max;
  const y = (v) => 12 + h - (v / max) * h;
  g.font = `20px ${MONO}`; g.fillStyle = PALETTE.muted; g.strokeStyle = PALETTE.border; g.lineWidth = 1;
  for (const v of [0, 20, 40, 60]) {
    g.beginPath(); g.moveTo(pad, y(v)); g.lineTo(pad + w, y(v)); g.stroke();
    g.fillText(v, 6, y(v) + 6);
  }
  const rows = historyRows.filter((r) => r.stats_top);
  if (!rows.length) {
    g.font = `22px ${FONT}`; g.fillText("Aún no hay generaciones", pad + 20, c.height / 2);
    return;
  }
  const n = rows.length, x = (i) => pad + (n === 1 ? w / 2 : (i * w) / (n - 1));
  const ends = [];
  statsMeta.keys.forEach((k, s) => {
    g.strokeStyle = STAT_COLORS[s]; g.lineWidth = 4; g.beginPath();
    rows.forEach((r, i) => (i ? g.lineTo(x(i), y(r.stats_top[s])) : g.moveTo(x(i), y(r.stats_top[s]))));
    g.stroke();
    ends.push([y(rows[n - 1].stats_top[s]), s]);
  });
  // Etiqueta al final de cada línea (no depender solo del color); se separan si se enciman
  ends.sort((a, b) => a[0] - b[0]);
  for (let i = 1; i < ends.length; i++) ends[i][0] = Math.max(ends[i][0], ends[i - 1][0] + 22);
  g.font = `600 19px ${FONT}`;
  for (const [ly, s] of ends) {
    g.fillStyle = STAT_COLORS[s];
    g.fillText(statsMeta.names[statsMeta.keys[s]].slice(0, 3), pad + w + 8, ly + 6);
  }
  g.fillStyle = PALETTE.muted; g.font = `20px ${MONO}`;
  g.fillText(`gen ${rows[0].gen} → ${rows[n - 1].gen}`, pad, c.height - 12);
}

function miniStats(points) {
  if (!points || !statsMeta) return "";
  return `<span class="mini-stats" title="${statsMeta.keys.map((k, i) => `${statsMeta.names[k]}: ${points[i].toFixed(0)}`).join(" · ")}">` +
    points.map((p, i) => `<i style="height:${Math.max(1, (p / statsMeta.max) * 16)}px;background:${STAT_COLORS[i]}"></i>`).join("") +
    "</span>";
}

// ------------------------------------------------------------------ controles

$$("#tabs button").forEach((b) => (b.onclick = () => {
  tab = b.dataset.tab;
  $$("#tabs button").forEach((x) => setActive(x, x === b));
  $$("[data-panel]").forEach((p) => (p.hidden = p.dataset.panel !== tab));
  if (tab === "editor") edChanged();
  applyView();
}));

$$(".speeds").forEach((box) => {
  box.innerHTML = SPEEDS.map(([v, l]) => `<button data-speed="${v}">${l}</button>`).join("");
  box.onclick = (e) => e.target.dataset.speed && send("speed", { value: +e.target.dataset.speed });
});

function startTraining(resume) {
  const keys = $$("#train-tracks input:checked").map((i) => i.value);
  if (!keys.length) return toast("Marca al menos una pista en «Pistas de entrenamiento»", true);
  send("train", { tracks: keys, resume });
}
$("#btn-train").onclick = () => startTraining(false);
$("#btn-resume").onclick = () => startTraining(true);
$("#train-tracks").addEventListener("change", updateTracksCount);
function updateTracksCount() {
  const n = $$("#train-tracks input:checked").length;
  $("#tracks-count").textContent = `(${n} marcada${n === 1 ? "" : "s"})`;
}
$("#btn-pause").onclick = () => send("pause");
$("#btn-next").onclick = () => send("next_gen");
$("#btn-stop").onclick = () => send("stop");
$$(".stop").forEach((b) => (b.onclick = () => send("stop")));
$("#btn-champions").onclick = () => send("champions");
$("#btn-watch").onclick = () => send("watch", { track: $("#watch-track").value });
$("#btn-evaluate").onclick = () => send("evaluate");
$("#btn-manual").onclick = () => { send("manual", { track: $("#manual-track").value }); world.focus(); };

const keys = { ArrowLeft: 0, ArrowRight: 0, ArrowUp: 0, ArrowDown: 0 };
function sendKeys() { send("keys", { steer: keys.ArrowRight - keys.ArrowLeft, throttle: keys.ArrowUp - keys.ArrowDown }); }
window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  if (tab === "editor" && (e.ctrlKey || e.metaKey) && e.key === "z") { e.preventDefault(); edUndo(); return; }
  if (tab !== "manual") return;
  if (e.key in keys) { e.preventDefault(); if (!keys[e.key]) { keys[e.key] = 1; sendKeys(); } }
  if (e.key === "r" || e.key === "R") send("restart");
});
window.addEventListener("keyup", (e) => {
  if (tab === "manual" && e.key in keys) { keys[e.key] = 0; sendKeys(); }
});

// ------------------------------------------------------------------ vista 2D / 3D

let view = localStorage.getItem("view") || "2d";
let view3dMounted = false;

function use3d() { return view === "3d" && tab !== "editor" && window.View3D; }

function applyView() {
  if (view === "3d" && window.View3D && !view3dMounted) {
    window.View3D.mount($("#world3d"));
    view3dMounted = true;
  }
  const three = !!use3d();
  $("#world").hidden = three;
  $("#world3d").hidden = !three;
  $("#view-controls").hidden = tab === "editor";
  $("#cam-toggle").hidden = view !== "3d";
  $("#cam2d-toggle").hidden = view === "3d";
  $$("#view-toggle button").forEach((b) => setActive(b, b.dataset.view === view));
  const cam = window.View3D ? window.View3D.cameraMode : localStorage.getItem("cam3d") || "tv";
  $$("#cam-toggle button").forEach((b) => setActive(b, b.dataset.cam === cam));
  $$("#cam2d-toggle button").forEach((b) => setActive(b, b.dataset.cam2d === cam2d));
  if (three) window.View3D.resize();
}

$("#cam2d-toggle").onclick = (e) => {
  if (!e.target.dataset.cam2d) return;
  cam2d = e.target.dataset.cam2d;
  localStorage.setItem("cam2d", cam2d);
  applyView();
};
// Rueda del mouse en 2D: acercar / alejar (pasa a modo "Seguir")
world.addEventListener("wheel", (e) => {
  if (tab === "editor" || view === "3d") return;
  e.preventDefault();
  zoom2d = Math.min(3, Math.max(0.08, zoom2d * (e.deltaY > 0 ? 0.88 : 1.14)));
  localStorage.setItem("zoom2d", zoom2d);
  if (cam2d !== "follow") { cam2d = "follow"; localStorage.setItem("cam2d", cam2d); applyView(); }
}, { passive: false });

$("#view-toggle").onclick = (e) => {
  const v = e.target.dataset.view;
  if (!v) return;
  if (v === "3d" && !window.View3D) {
    toast(window.view3dFailed ? "No se pudo cargar el 3D (necesita internet para descargar Three.js)" : "Cargando el 3D...", !!window.view3dFailed);
    if (window.view3dFailed) return;
  }
  view = v;
  localStorage.setItem("view", v);
  applyView();
};
$("#cam-toggle").onclick = (e) => {
  if (!e.target.dataset.cam || !window.View3D) return;
  window.View3D.setCamera(e.target.dataset.cam);
  applyView();
};
window.addEventListener("view3d-ready", applyView);
setTimeout(() => {   // sin internet: volvemos a 2D
  if (view === "3d" && !window.View3D) {
    view = "2d"; applyView();
    toast("No se pudo cargar el 3D (necesita internet). Usando 2D.", true);
  }
}, 8000);

function draw3d() {
  const layer = frame && frame.track ? trackLayer(frame.track) : null;
  window.View3D.update(frame, layer ? layer.geo : null);
}

// ------------------------------------------------------------------ arranque

function loop() {
  if (tab === "editor") drawEditor();
  else if (use3d()) draw3d();
  else drawRace();
  requestAnimationFrame(loop);
}
buildLab();
applyView();
loadPresets();
loadStatsMeta();
loadTracks();
connect();
drawChart();
loop();

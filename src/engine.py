"""Motor de la app web: corre la simulación en un hilo propio y genera "fotos" para el navegador.

Modos:
  idle    nada corriendo
  train   entrenamiento (la pista rota cada generación)
  watch   los campeones guardados corren juntos en una pista
  manual  tú manejas con el teclado
"""
import json
import re
import threading
import time
import traceback
import unicodedata

import numpy as np

import config
from src.genetics import PRESETS, GeneticSettings
from src.simulation import Simulation
from src.track import Track, list_tracks
from src.trainer import Trainer, evaluate, load_champions, results_table

SPLITS = ("train", "test", "custom")
CHAMPION_COLORS = ["#FACC15", "#F472B6", "#22C55E", "#38BDF8", "#C084FC"]   # paleta de la web
_KEY_RE = re.compile(r"^(train|test|custom)/[A-Za-z0-9_\-]+$")


# ---------------------------------------------------------------- pistas

def track_path(key):
    if not _KEY_RE.match(key or ""):
        raise ValueError(f"Pista inválida: {key}")
    return config.TRACKS_DIR / f"{key}.json"


def load_track(key):
    path = track_path(key)
    if not path.exists():
        raise ValueError(f"No existe la pista {key}")
    return Track.load(path)


def all_tracks():
    out = []
    for split in SPLITS:
        for path in list_tracks(split):
            try:
                t = Track.load(path)
                walls = np.vstack([t.left, t.right])
                editable = bool(walls[:, 0].max() <= config.TRACK_AREA_WIDTH and walls[:, 1].max() <= config.HEIGHT)
                out.append({"key": t.key, "split": split, "name": t.name, "country": t.country,
                            "length_m": round(t.length / config.PX_PER_M),
                            "editable": editable})   # cabe en el lienzo del editor
            except Exception as e:          # una pista rota no debe tumbar la app
                out.append({"key": f"{split}/{path.stem}", "split": split,
                            "name": path.stem, "error": str(e)})
    return out


def slugify(name):
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_").lower()
    return s or "pista"


def save_track(name, split, width, points, overwrite=False):
    if split not in SPLITS:
        raise ValueError("Carpeta inválida")
    data = {"name": name.strip() or "Mi pista", "width": float(width),
            "points": [[round(float(x), 1), round(float(y), 1)] for x, y in points], "fit": False}
    problems = Track(data).problems()
    if problems:
        return None, problems
    key = f"{split}/{slugify(data['name'])}"
    path = track_path(key)
    if path.exists() and not overwrite:
        return None, [f"Ya existe una pista llamada así en {split}/ (marca 'sobrescribir')"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return key, []


def _saved_champions_generation():
    """Generación en la que se guardaron los campeones (None si no hay)."""
    info = config.CHAMPIONS_DIR / "champions.json"
    if not load_champions():
        return None
    try:
        return json.loads(info.read_text(encoding="utf-8")).get("generation")
    except (OSError, ValueError):
        return 0


# ---------------------------------------------------------------- motor

class Engine:
    def __init__(self):
        self.lock = threading.RLock()
        self.mode = "idle"
        self.sim = None
        self.trainer = None
        self.speed = 1
        self.paused = False
        self.keys = (0.0, 0.0)
        self.status = ""
        self.busy = None              # texto mientras corre un trabajo largo (campeones, evaluación)
        self.history_version = 0
        self.results = None
        self.results_version = 0
        self.watch_names = []
        self.watch_last = []
        self.settings = GeneticSettings()     # el laboratorio genético edita este objeto
        self.last_history = []                # historial del último entrenamiento terminado
        self._queue = []                      # trabajos en espera (p. ej. "terminar" durante un autoguardado)
        self._finishing = False
        self.champions_gen = _saved_champions_generation()
        threading.Thread(target=self._loop, daemon=True).start()

    # ----- laboratorio genético

    def set_settings(self, values):
        with self.lock:
            if self.trainer:
                return self.trainer.update_settings(values)
            return self.settings.update(values)

    def apply_preset(self, name):
        if name not in PRESETS:
            raise ValueError(f"Preset desconocido: {name}")
        return self.set_settings(PRESETS[name]["values"])

    # ----- comandos (los llama el servidor)

    def start_training(self, keys, resume=False):
        if self.busy:
            raise ValueError("Espera a que termine: " + self.busy)
        if not keys:
            raise ValueError("Elige al menos una pista de entrenamiento")
        tracks = [load_track(k) for k in keys]
        if resume and not load_champions():
            raise ValueError("No hay campeones guardados para continuar")
        with self.lock:
            self.trainer = Trainer(tracks, resume, self.settings)
            self.sim = self.trainer.new_simulation()
            self.mode, self.paused = "train", False
            self.history_version += 1

    def finish_training(self, then=None):
        """Termina el entrenamiento guardando antes a los campeones (y luego ejecuta `then`)."""
        trainer = self.trainer
        if not trainer:
            if then:
                then()
            return
        with self.lock:
            if self._finishing:            # ya se está terminando (doble clic)
                return
            self._finishing = True
            self.paused = True
        # Si el entrenamiento casi no avanzó, no hay campeones que valga la pena guardar
        save = trainer.generation > 1

        def job():
            try:
                result = None
                if save:
                    result = {"kind": "champions", "auto": True, **trainer.select_champions()}
                with self.lock:
                    if result:
                        self.champions_gen = result["generation"]
                    self.last_history = list(trainer.history)
                    self.trainer, self.sim, self.mode, self.paused = None, None, "idle", False
                    self.history_version += 1
            finally:
                self._finishing = False
            if then:
                then()
            return result
        self._background("Guardando a los campeones..." if save else "Terminando...", job, queue=True)

    def watch(self, key):
        if self.mode == "train" and self.trainer:
            return self.finish_training(then=lambda: self.watch(key))
        champions = load_champions()
        if not champions:
            raise ValueError("Todavía no hay campeones: entrena un rato primero.")
        track = load_track(key)
        with self.lock:
            self.sim = Simulation(track, champions)
            self.watch_names = [f"Campeon {i + 1}" for i in range(len(champions))]
            self.watch_last = [None] * len(champions)
            self.mode, self.paused = "watch", False

    def manual(self, key):
        if self.mode == "train" and self.trainer:
            return self.finish_training(then=lambda: self.manual(key))
        track = load_track(key)
        with self.lock:
            self.sim = Simulation(track)
            self.mode, self.paused, self.status = "manual", False, "Usa las flechas"

    def stop(self):
        if self.mode == "train" and self.trainer:
            return self.finish_training()
        with self.lock:
            self.mode, self.sim = "idle", None

    def set_speed(self, value):
        with self.lock:
            self.speed = int(np.clip(value, 1, 1000))

    def toggle_pause(self):
        with self.lock:
            self.paused = not self.paused

    def next_generation(self):
        with self.lock:
            if self.mode == "train" and self.sim:
                self.sim.cars.alive[:] = False

    def set_keys(self, steer, throttle):
        with self.lock:
            self.keys = (float(np.clip(steer, -1, 1)), float(np.clip(throttle, -1, 1)))

    def restart_manual(self):
        with self.lock:
            if self.mode == "manual" and self.sim:
                self.sim = Simulation(self.sim.track)
                self.status = "Usa las flechas"

    def save_champions(self):
        if self.mode != "train" or not self.trainer:
            raise ValueError("Primero inicia un entrenamiento")
        trainer = self.trainer
        self._background("Eligiendo campeones (todas las pistas de entrenamiento)...",
                         lambda: {"kind": "champions", **trainer.select_champions()})

    def evaluate_test(self, keys=None):
        champions = load_champions()
        if not champions:
            raise ValueError("Todavía no hay campeones guardados")
        tracks = [load_track(k) for k in keys] if keys else [Track.load(p) for p in list_tracks("test")]

        def job():
            return {"kind": "test", **results_table(*evaluate(champions, tracks), tracks,
                                                     brains=champions)}
        self._background("Evaluando campeones en pistas que nunca vieron...", job)

    def _background(self, label, fn, queue=False):
        """Corre `fn` en otro hilo. Con queue=True, si hay otro trabajo, espera su turno."""
        with self.lock:
            if self.busy:
                if not queue:
                    raise ValueError("Espera a que termine: " + self.busy)
                self._queue.append((label, fn))
                return
            self.busy = label

        def run():
            try:
                result = fn()
            except Exception as e:      # el error se muestra en la web
                traceback.print_exc()
                result = {"kind": "error", "message": str(e)}
            with self.lock:
                self.busy = None
                if result is not None:
                    self.results = result
                    self.results_version += 1
                    if result.get("kind") == "champions":
                        self.champions_gen = result.get("generation")
                queued = self._queue.pop(0) if self._queue else None
            if queued:
                self._background(*queued, queue=True)
        threading.Thread(target=run, daemon=True).start()

    def _autosave(self):
        """Cada N generaciones se guardan los campeones en segundo plano (sin pausar)."""
        trainer = self.trainer
        self._background("Guardando campeones (automático)...",
                         lambda: {"kind": "champions", "auto": True, **trainer.select_champions()})

    # ----- bucle de simulación

    def _loop(self):
        while True:
            t0 = time.perf_counter()
            with self.lock:
                if self.sim is not None and not self.paused and self.mode != "idle":
                    steps = self.speed if self.mode != "manual" else 1
                    try:
                        for _ in range(steps):
                            self._step()
                            if time.perf_counter() - t0 > 0.05:   # no congelar la vista
                                break
                    except Exception as e:
                        # Que un error no mate el hilo en silencio: pausamos y lo mostramos en la web
                        traceback.print_exc()
                        self.paused = True
                        self.results = {"kind": "error", "message": f"Error en la simulación: {e}"}
                        self.results_version += 1
            time.sleep(max(0.0, 1 / config.FPS - (time.perf_counter() - t0)))

    def _step(self):
        sim = self.sim
        if self.mode == "train":
            if sim.done:
                stats = self.trainer.end_generation(sim)
                self.history_version += 1
                if stats["gen"] % config.AUTOSAVE_GENS == 0 and not self.busy:
                    self._autosave()
                self.sim = sim = self.trainer.new_simulation()
            sim.step()
        elif self.mode == "watch":
            if sim.done:
                laps = sim.lap_frames / config.FPS
                self.watch_last = [round(float(laps[i]), 2) if sim.finished[i]
                                   else f"{sim.progress()[i] * 100:.0f}%" for i in range(sim.cars.n)]
                self.sim = sim = Simulation(sim.track, sim.brains)
            sim.step()
        elif self.mode == "manual" and not sim.done:
            sim.step(self.keys)
            if sim.finished[0]:
                self.status = f"¡Vuelta en {sim.best_lap_seconds():.2f} s! (R para repetir)"
            elif sim.crashed[0]:
                self.status = "¡Chocaste! (R para reintentar)"
            elif not sim.cars.alive[0]:
                self.status = "Demasiado lento (R para reintentar)"

    # ----- foto del estado para el navegador

    def snapshot(self):
        with self.lock:
            snap = {"type": "frame", "mode": self.mode, "paused": self.paused, "speed": self.speed,
                    "busy": self.busy, "history_version": self.history_version,
                    "results_version": self.results_version, "settings": self.settings.to_dict(),
                    "champions_gen": self.champions_gen,
                    "training": None if not self.trainer else ("paused" if self.paused else "running")}
            if self.trainer:
                snap["lab"] = {"pending": self.trainer.pending_changes,
                               "evolution": self.trainer.population.last_info,
                               "boost": self.trainer.population.boost}
            sim = self.sim
            if sim is None:
                return snap
            cars = sim.cars
            state = np.where(sim.finished, 2, np.where(cars.alive, 1, 0))
            leader = sim.leader()
            snap.update({
                "track": sim.track.key, "track_name": sim.track.name,
                "time": round(sim.frame / config.FPS, 2),
                # x, y, ángulo, estado (0 fuera, 1 corriendo, 2 terminó), altura de la pista (m),
                # altura del puente bajo el coche (m; > 0 = va por encima de otro tramo)
                "cars": np.round(np.column_stack([cars.x, cars.y, cars.angle, state, sim.heights(),
                                                  sim.track.bridge[(sim.next_cp - 1) % sim.track.n_checkpoints]]),
                                 2).tolist(),
                "leader": leader, "alive": int(cars.alive.sum()), "total": cars.n,
                "sensors": np.round(sim.sensors[leader], 3).tolist(),
                "sensor_angles": config.SENSOR_ANGLES_DEG, "sensor_length": config.SENSOR_LENGTH,
                "leader_progress": round(float(sim.progress()[leader]), 3),
                "leader_speed": round(float(cars.speed[leader]), 2),
                "leader_stats": np.round(cars.points[leader], 1).tolist(),
            })
            if sim.brains is not None:
                brain = sim.brains[leader]
                if brain.activations:
                    snap["brain"] = {"layers": brain.layers,
                                     "weights": [np.round(w, 2).tolist() for w in brain.weights],
                                     "activations": [np.round(a, 2).tolist() for a in brain.activations]}
            if self.mode == "train":
                t = self.trainer
                snap["train"] = {
                    "gen": t.generation,
                    "track_index": (t.generation - 1) % len(t.tracks) + 1,
                    "n_tracks": len(t.tracks),
                    "last": t.history[-1] if t.history else None,
                    "records": [{"track": k, "lap": round(v[0], 2), "gen": v[1]}
                                for k, v in t.records.items()],
                }
            elif self.mode == "watch":
                progress = sim.progress()
                snap["racers"] = [{
                    "name": name, "color": CHAMPION_COLORS[i % len(CHAMPION_COLORS)],
                    "stats": np.round(cars.points[i], 1).tolist(),
                    "state": int(state[i]), "progress": round(float(progress[i]), 3),
                    "lap": round(float(sim.lap_frames[i] / config.FPS), 2) if sim.finished[i] else None,
                    "last": self.watch_last[i],
                } for i, name in enumerate(self.watch_names)]
            elif self.mode == "manual":
                snap["status"] = self.status
            return snap

    def history(self):
        with self.lock:
            return list(self.trainer.history) if self.trainer else list(self.last_history)

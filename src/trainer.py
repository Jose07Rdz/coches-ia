"""Entrenamiento por generaciones, campeones y evaluación en pistas no vistas.

- Cada generación corre en una pista distinta (van rotando), así la red no se aprende
  una pista de memoria: tiene que aprender a *manejar*.
- Los "campeones" se eligen corriendo a toda la población en TODAS las pistas de
  entrenamiento y quedándose con los de mejor promedio (los más generalistas).
- La evaluación final usa pistas que nunca vieron durante el entrenamiento.
"""
import csv
import json

import numpy as np

import config
from src.brain import Brain
from src.evolution import Population
from src.genetics import GeneticSettings
from src.simulation import Simulation


def run(track, brains):
    """Corre una simulación completa sin dibujar y la devuelve terminada."""
    sim = Simulation(track, brains)
    while not sim.done:
        sim.step()
    return sim


def evaluate(brains, tracks):
    """Corre cada cerebro en cada pista. Devuelve (fitness, progreso, vuelta_s) de forma (cerebros, pistas)."""
    fit = np.zeros((len(brains), len(tracks)))
    prog = np.zeros_like(fit)
    lap = np.full_like(fit, np.nan)
    for j, track in enumerate(tracks):
        sim = run(track, brains)
        fit[:, j] = sim.fitness()
        prog[:, j] = sim.progress()
        lap[sim.finished, j] = sim.lap_frames[sim.finished] / config.FPS
    return fit, prog, lap


def save_champions(brains, scores):
    folder = config.CHAMPIONS_DIR
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("champion_*.npz"):
        old.unlink()
    for i, brain in enumerate(brains, 1):
        brain.save(folder / f"champion_{i}.npz")
    (folder / "champions.json").write_text(json.dumps(scores, indent=1), encoding="utf-8")


def load_champions():
    files = sorted(config.CHAMPIONS_DIR.glob("champion_*.npz"))
    return [Brain.load(f) for f in files]


def results_table(fit, prog, lap, tracks, names=None, brains=None):
    """Resultados como lista de filas (para mostrar en consola o en la web).

    Con `brains`, cada fila incluye también las estadísticas de ese coche.
    """
    names = names or [f"Campeon {i + 1}" for i in range(len(fit))]
    rows = []
    for i, name in enumerate(names):
        cells = []
        for j in range(len(tracks)):
            cells.append({"lap": None if np.isnan(lap[i, j]) else round(float(lap[i, j]), 2),
                          "progress": round(float(prog[i, j]), 3)})
        row = {"name": name, "cells": cells,
               "completed": int(np.sum(~np.isnan(lap[i]))),
               "score": round(float(fit[i].mean()), 3)}
        if brains is not None:
            row["stats"] = np.round(brains[i].stats, 1).tolist()
        rows.append(row)
    return {"tracks": [t.name for t in tracks], "rows": rows}


def format_table(table):
    head = f"{'':12}" + "".join(f"{t[:14]:>16}" for t in table["tracks"]) + f"{'vueltas':>9}"
    lines = [head, "-" * len(head)]
    def cell(c):
        return f"{c['lap']:.2f} s" if c["lap"] else f"{c['progress'] * 100:.0f}% (choca)"

    for row in table["rows"]:
        cells = "".join(f"{cell(c):>16}" for c in row["cells"])
        lines.append(f"{row['name']:12}{cells}{row['completed']:>6}/{len(table['tracks'])}")
    return "\n".join(lines)


class Trainer:
    def __init__(self, tracks, resume=False, settings=None):
        if not tracks:
            raise ValueError("No hay pistas de entrenamiento")
        self.tracks = tracks
        self.settings = settings or GeneticSettings()   # se puede cambiar en vivo
        self.pending_changes = []    # cambios de ajustes que se aplicarán en la próxima generación
        champions = load_champions() if resume else []
        self.population = Population(self.settings.population, seed_brains=champions or None,
                                     settings=self.settings)
        self.history = []
        self.records = {}          # nombre de pista -> (mejor vuelta s, generación)
        config.SAVES_DIR.mkdir(exist_ok=True)
        if not resume or not config.HISTORY_FILE.exists():
            with open(config.HISTORY_FILE, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["generation", "track", "best_fitness", "mean_fitness",
                                        "finished", "best_lap_s", "mutation_rate", "changes"])

    @property
    def generation(self):
        return self.population.generation

    @property
    def current_track(self):
        return self.tracks[(self.generation - 1) % len(self.tracks)]

    def new_simulation(self):
        return Simulation(self.current_track, self.population.brains)

    def end_generation(self, sim):
        fit = sim.fitness()
        lap = sim.best_lap_seconds()
        name = sim.track.name
        if lap is not None and (name not in self.records or lap < self.records[name][0]):
            self.records[name] = (lap, self.generation)
        stats = {"gen": self.generation, "track": name, "best": float(fit.max()),
                 "mean": float(fit.mean()), "finished": int(sim.finished.sum()), "lap": lap}
        # Estadísticas promedio: de toda la población y del 10% con mejor fitness
        points = np.array([b.stats for b in self.population.brains])
        top = np.argsort(fit)[::-1][:max(1, len(fit) // 10)]
        stats["stats_mean"] = np.round(points.mean(axis=0), 2).tolist()
        stats["stats_top"] = np.round(points[top].mean(axis=0), 2).tolist()
        # Los cambios hechos durante esta generación se aplican al crear la siguiente
        stats["changes"], self.pending_changes = self.pending_changes, []
        stats["evolution"] = self.population.evolve(fit, self.settings, name)
        self.history.append(stats)
        with open(config.HISTORY_FILE, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([stats["gen"], name, f"{stats['best']:.3f}", f"{stats['mean']:.3f}",
                                    stats["finished"], f"{lap:.3f}" if lap else "",
                                    stats["evolution"]["rate"], "; ".join(stats["changes"])])
        return stats

    def update_settings(self, values):
        changes = self.settings.update(values)
        self.pending_changes += changes
        return changes

    def select_champions(self, k=config.N_CHAMPIONS):
        """Prueba a toda la población en varias pistas de entrenamiento y guarda los k mejores.

        Con muchas pistas se usan como mucho config.CHAMPION_TRACKS, repartidas en la lista
        (probar 100 coches en 16 pistas completas tardaría varios minutos).
        """
        brains = self.population.brains
        tracks = self.tracks
        if len(tracks) > config.CHAMPION_TRACKS:
            pick = np.linspace(0, len(tracks) - 1, config.CHAMPION_TRACKS).round().astype(int)
            tracks = [tracks[i] for i in pick]
        fit, prog, lap = evaluate(brains, tracks)
        best = np.argsort(fit.mean(axis=1))[::-1][:k]
        champions = [brains[i] for i in best]
        table = results_table(fit[best], prog[best], lap[best], tracks, brains=champions)
        save_champions(champions, {"generation": self.generation, "train": table})
        return {**table, "generation": self.generation}


def summary_line(stats):
    lap = f"{stats['lap']:.2f}s" if stats["lap"] else "-"
    body = ""
    if "stats_top" in stats:
        body = " | top10% " + " ".join(f"{k[:3]}{v:3.0f}" for k, v in zip(STAT_SHORT, stats["stats_top"]))
    return (f"Gen {stats['gen']:4d} | {stats['track'][:18]:18} | mejor {stats['best']:.2f} | "
            f"media {stats['mean']:.2f} | vueltas {stats['finished']:3d} | mejor vuelta {lap}{body}")


STAT_SHORT = ("Vel", "Acc", "Fre", "Aga", "Vis")

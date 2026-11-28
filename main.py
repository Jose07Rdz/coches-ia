"""Coches que aprenden a correr una pista con redes neuronales + algoritmo genético.

Modos:
  python main.py --manual              conduce tú con las flechas (para probar pista y sensores)
  python main.py --train               entrena viendo la simulación
  python main.py --train --headless    entrena sin ventana (mucho más rápido)
  python main.py --best                mira correr al mejor coche guardado
  python main.py --plot                gráfica de la evolución del entrenamiento
"""
import argparse
import csv
import sys

import numpy as np

import config
from src.brain import Brain
from src.evolution import Population
from src.simulation import Simulation
from src.track import Track

SPEEDS = [1, 2, 5, 10, 25, 100]


# ---------------------------------------------------------------- estadísticas

class Trainer:
    """Lleva la cuenta entre generaciones: récords, guardado y archivo de historial."""

    def __init__(self, track, resume=False):
        self.track = track
        seed = Brain.load(config.BEST_BRAIN_FILE) if resume and config.BEST_BRAIN_FILE.exists() else None
        if resume and seed is None:
            print("No hay cerebro guardado; empiezo de cero.")
        self.population = Population(seed_brain=seed)
        self.best_fitness = -np.inf
        self.best_lap = None
        self.best_lap_gen = None
        self.last = {}
        config.SAVES_DIR.mkdir(exist_ok=True)
        if not resume or not config.HISTORY_FILE.exists():
            with open(config.HISTORY_FILE, "w", newline="") as f:
                csv.writer(f).writerow(["generation", "best_fitness", "mean_fitness",
                                        "finished", "best_lap_s"])

    def new_simulation(self):
        return Simulation(self.track, self.population.brains)

    def end_generation(self, sim):
        fit = sim.fitness()
        gen = self.population.generation
        best_i = int(np.argmax(fit))
        lap = sim.best_lap_seconds()
        if fit[best_i] > self.best_fitness:
            self.best_fitness = fit[best_i]
            self.population.brains[best_i].save(config.BEST_BRAIN_FILE)
        if lap is not None and (self.best_lap is None or lap < self.best_lap):
            self.best_lap, self.best_lap_gen = lap, gen
        self.last = {"best": fit.max(), "mean": fit.mean(),
                     "finished": int(sim.finished.sum()), "lap": lap}
        with open(config.HISTORY_FILE, "a", newline="") as f:
            csv.writer(f).writerow([gen, f"{fit.max():.2f}", f"{fit.mean():.2f}",
                                    self.last["finished"], f"{lap:.3f}" if lap else ""])
        self.population.evolve(fit)
        return self.last

    def summary_line(self, gen, stats):
        lap = f"{stats['lap']:.2f}s" if stats["lap"] else "-"
        return (f"Gen {gen:4d} | mejor {stats['best']:7.1f} | media {stats['mean']:6.1f} | "
                f"vueltas {stats['finished']:3d} | mejor vuelta {lap}")


# ---------------------------------------------------------------- modos

def train_headless(args):
    track = Track(args.track)
    trainer = Trainer(track, args.resume)
    for _ in range(args.gens):
        gen = trainer.population.generation
        sim = trainer.new_simulation()
        while not sim.done:
            sim.step()
        print(trainer.summary_line(gen, trainer.end_generation(sim)), flush=True)
    rec = f"{trainer.best_lap:.2f}s (gen {trainer.best_lap_gen})" if trainer.best_lap else "ninguna"
    print(f"\nRécord de vuelta: {rec}. Cerebro guardado en {config.BEST_BRAIN_FILE}")


def train_visual(args):
    import pygame
    from src.render import Renderer

    screen, clock = init_window("Coches IA - entrenamiento")
    track = Track(args.track)
    trainer = Trainer(track, args.resume)
    renderer = Renderer(screen, track)
    sim = trainer.new_simulation()
    speed_i, paused, show_sensors, show_all = 0, False, True, True

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    speed_i = min(speed_i + 1, len(SPEEDS) - 1)
                elif e.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    speed_i = max(speed_i - 1, 0)
                elif e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_s:
                    show_sensors = not show_sensors
                elif e.key == pygame.K_v:
                    show_all = not show_all
                elif e.key == pygame.K_n:
                    sim.cars.alive[:] = False      # terminar la generación ya

        if not paused:
            for _ in range(SPEEDS[speed_i]):
                if sim.done:
                    gen = trainer.population.generation
                    print(trainer.summary_line(gen, trainer.end_generation(sim)), flush=True)
                    sim = trainer.new_simulation()
                sim.step()

        leader = sim.leader()
        renderer.draw_world(sim, leader, show_sensors, show_all)
        last = trainer.last
        record = f"{trainer.best_lap:.2f}s (gen {trainer.best_lap_gen})" if trainer.best_lap else "-"
        renderer.draw_panel([
            f"Generacion: {trainer.population.generation}",
            f"Vivos: {int(sim.cars.alive.sum())}/{sim.cars.n}",
            f"Tiempo: {sim.frame / config.FPS:5.1f} s",
            f"Velocidad: x{SPEEDS[speed_i]}" + ("  (PAUSA)" if paused else ""),
            None,
            f"Lider: {sim.fitness()[leader]:.0f} checkpoints",
            f"Gen anterior: {last.get('best', 0):.0f} / {last.get('finished', 0)} vueltas",
            f"Record vuelta: {record}",
            None,
            "  +/-  velocidad simulacion",
            "  ESPACIO pausa   N siguiente gen",
            "  S sensores      V ver todos",
            "  ESC salir (se guarda el mejor)",
        ], sim.brains[leader])
        pygame.display.flip()
        clock.tick(config.FPS)


def watch_best(args):
    import pygame
    from src.render import Renderer

    if not config.BEST_BRAIN_FILE.exists():
        sys.exit("No hay cerebro guardado todavía. Entrena primero con: python main.py --train")
    brain = Brain.load(config.BEST_BRAIN_FILE)
    screen, clock = init_window("Coches IA - campeon")
    track = Track(args.track)
    renderer = Renderer(screen, track)
    sim = Simulation(track, [brain])
    last_result = "-"

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
        if sim.done:
            lap = sim.best_lap_seconds()
            last_result = f"vuelta en {lap:.2f} s" if lap else "no termino la vuelta"
            print("Campeon:", last_result)
            sim = Simulation(track, [brain])
        sim.step()
        renderer.draw_world(sim, 0)
        renderer.draw_panel([
            "Campeon guardado",
            f"Tiempo: {sim.frame / config.FPS:5.2f} s",
            f"Checkpoints: {sim.cp_passed[0]}/{track.n_checkpoints}",
            f"Velocidad: {sim.cars.speed[0]:.1f}",
            None,
            f"Ultimo intento: {last_result}",
            None,
            "  ESC salir",
        ], brain)
        pygame.display.flip()
        clock.tick(config.FPS)


def manual(args):
    import pygame
    from src.render import Renderer

    screen, clock = init_window("Coches IA - modo manual")
    track = Track(args.track)
    renderer = Renderer(screen, track)
    sim = Simulation(track)
    status = "conduciendo"

    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN and e.key == pygame.K_r:
                sim, status = Simulation(track), "conduciendo"
        keys = pygame.key.get_pressed()
        steer = keys[pygame.K_RIGHT] - keys[pygame.K_LEFT]
        throttle = keys[pygame.K_UP] - keys[pygame.K_DOWN]
        if not sim.done:
            sim.step((steer, throttle))
            if sim.finished[0]:
                status = f"vuelta en {sim.best_lap_seconds():.2f} s"
            elif sim.crashed[0]:
                status = "CHOCASTE"
            elif not sim.cars.alive[0]:
                status = "muy lento (timeout)"
        renderer.draw_world(sim, 0)
        renderer.draw_panel([
            "Modo manual",
            f"Tiempo: {sim.frame / config.FPS:5.2f} s",
            f"Checkpoints: {sim.cp_passed[0]}/{track.n_checkpoints}",
            f"Velocidad: {sim.cars.speed[0]:.1f}",
            f"Estado: {status}",
            None,
            "Sensores (lo que ve la IA):",
            *[f"  {a:+4d} grados: {v:.2f}" for a, v in zip(config.SENSOR_ANGLES_DEG, sim.sensors[0])],
            None,
            "  Flechas conducir   R reiniciar",
            "  ESC salir",
        ])
        pygame.display.flip()
        clock.tick(config.FPS)


def plot(_args):
    import matplotlib.pyplot as plt

    if not config.HISTORY_FILE.exists():
        sys.exit("No hay historial todavía. Entrena primero.")
    with open(config.HISTORY_FILE) as f:
        rows = list(csv.DictReader(f))
    gens = [int(r["generation"]) for r in rows]
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.plot(gens, [float(r["best_fitness"]) for r in rows], label="Mejor fitness")
    ax1.plot(gens, [float(r["mean_fitness"]) for r in rows], label="Fitness medio")
    ax1.set_xlabel("Generacion")
    ax1.set_ylabel("Fitness")
    ax1.legend(loc="upper left")
    laps = [(g, float(r["best_lap_s"])) for g, r in zip(gens, rows) if r["best_lap_s"]]
    if laps:
        ax2 = ax1.twinx()
        ax2.plot(*zip(*laps), "g.", label="Mejor vuelta (s)")
        ax2.set_ylabel("Tiempo de vuelta (s)")
        ax2.legend(loc="lower right")
    ax1.set_title("Evolucion del entrenamiento")
    fig.tight_layout()
    fig.savefig(config.PLOT_FILE, dpi=120)
    print(f"Grafica guardada en {config.PLOT_FILE}")
    plt.show()


def init_window(title):
    import pygame
    pygame.init()
    screen = pygame.display.set_mode((config.WIDTH, config.HEIGHT))
    pygame.display.set_caption(title)
    return screen, pygame.time.Clock()


def main():
    p = argparse.ArgumentParser(description="Coches que aprenden a correr con redes neuronales")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--manual", action="store_true", help="conducir tú con el teclado")
    mode.add_argument("--train", action="store_true", help="entrenar (modo por defecto)")
    mode.add_argument("--best", action="store_true", help="ver al mejor coche guardado")
    mode.add_argument("--plot", action="store_true", help="gráfica del entrenamiento")
    p.add_argument("--headless", action="store_true", help="entrenar sin ventana (más rápido)")
    p.add_argument("--gens", type=int, default=50, help="generaciones en modo --headless")
    p.add_argument("--resume", action="store_true", help="continuar desde el mejor cerebro guardado")
    p.add_argument("--track", default=config.DEFAULT_TRACK, help="archivo JSON de la pista")
    args = p.parse_args()

    if args.manual:
        manual(args)
    elif args.best:
        watch_best(args)
    elif args.plot:
        plot(args)
    elif args.headless:
        train_headless(args)
    else:
        train_visual(args)


if __name__ == "__main__":
    main()

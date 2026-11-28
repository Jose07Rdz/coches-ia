"""Coches que aprenden a correr pistas con redes neuronales + algoritmo genético.

Modos:
  python main.py                         abre la app en el navegador (http://localhost:8000)
  python main.py --headless --gens 100   entrena sin interfaz (más rápido), elige campeones y los evalúa
  python main.py --headless --resume     continúa desde los campeones guardados
  python main.py --headless --preset explorador   usa un preset del laboratorio genético
  python main.py --test                  evalúa a los campeones en las pistas de prueba
  python main.py --plot                  gráfica de la evolución del entrenamiento
"""
import argparse
import csv
import sys

import config
from src.genetics import PRESETS, GeneticSettings
from src.track import load_tracks
from src.trainer import (Trainer, evaluate, format_table, load_champions, results_table,
                         summary_line)


def train_headless(args):
    tracks = load_tracks("train")
    print("Pistas de entrenamiento:", ", ".join(t.name for t in tracks), "\n")
    settings = GeneticSettings()
    settings.update(PRESETS[args.preset]["values"])
    print(f"Laboratorio genético: preset '{args.preset}'")
    trainer = Trainer(tracks, args.resume, settings)
    for _ in range(args.gens):
        sim = trainer.new_simulation()
        while not sim.done:
            sim.step()
        print(summary_line(trainer.end_generation(sim)), flush=True)

    print("\nRécords por pista:")
    for name, (lap, gen) in trainer.records.items():
        print(f"  {name:22} {lap:6.2f} s  (gen {gen})")
    print(f"\nEligiendo a los {config.N_CHAMPIONS} campeones (promedio en todas las pistas de entrenamiento)...")
    print(format_table(trainer.select_champions()))
    test(args)


def test(_args):
    champions = load_champions()
    if not champions:
        sys.exit("No hay campeones guardados. Entrena primero.")
    tracks = load_tracks("test")
    print(f"\nEvaluación en pistas que NUNCA vieron: {', '.join(t.name for t in tracks)}")
    print(format_table(results_table(*evaluate(champions, tracks), tracks)))


def plot(_args):
    import matplotlib.pyplot as plt

    if not config.HISTORY_FILE.exists():
        sys.exit("No hay historial todavía. Entrena primero.")
    with open(config.HISTORY_FILE, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    gens = [int(r["generation"]) for r in rows]
    ax1.plot(gens, [float(r["best_fitness"]) for r in rows], label="Mejor")
    ax1.plot(gens, [float(r["mean_fitness"]) for r in rows], label="Media")
    ax1.axhline(1, color="gray", ls=":", lw=1)
    ax1.set_ylabel("Fitness (1 = vuelta completa)")
    ax1.legend()
    for track in sorted({r["track"] for r in rows}):
        pts = [(int(r["generation"]), float(r["best_lap_s"])) for r in rows
               if r["track"] == track and r["best_lap_s"]]
        if pts:
            ax2.plot(*zip(*pts), "o-", ms=3, label=track)
    ax2.set_ylabel("Mejor vuelta (s)")
    ax2.set_xlabel("Generacion")
    ax2.legend(fontsize=8)
    fig.suptitle("Evolucion del entrenamiento")
    fig.tight_layout()
    config.SAVES_DIR.mkdir(exist_ok=True)
    fig.savefig(config.PLOT_FILE, dpi=120)
    print(f"Grafica guardada en {config.PLOT_FILE}")
    plt.show()


def serve(args):
    from src.server import run_server
    run_server(open_browser=not args.no_browser)


def main():
    p = argparse.ArgumentParser(description="Coches que aprenden a correr con redes neuronales")
    p.add_argument("--headless", action="store_true", help="entrenar sin interfaz")
    p.add_argument("--gens", type=int, default=100, help="generaciones en modo --headless")
    p.add_argument("--resume", action="store_true", help="continuar desde los campeones guardados")
    p.add_argument("--preset", choices=list(PRESETS), default="normal",
                   help="ajustes del algoritmo genético en modo --headless")
    p.add_argument("--test", action="store_true", help="evaluar campeones en pistas de prueba")
    p.add_argument("--plot", action="store_true", help="gráfica del entrenamiento")
    p.add_argument("--no-browser", action="store_true", help="no abrir el navegador automáticamente")
    args = p.parse_args()

    if args.headless:
        train_headless(args)
    elif args.test:
        test(args)
    elif args.plot:
        plot(args)
    else:
        serve(args)


if __name__ == "__main__":
    main()

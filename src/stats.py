"""Estadísticas del coche: su "cuerpo", que evoluciona junto con su cerebro.

Cada coche reparte un presupuesto de 100 puntos entre 5 estadísticas (máximo 60 en cada una):

    Velocidad   -> velocidad máxima
    Aceleración -> cuánto gana de velocidad al acelerar
    Frenos      -> cuánto pierde al frenar
    Agarre      -> qué tan cerrado puede girar
    Visión      -> alcance de los sensores

Con 20 puntos en cada una, el coche es exactamente el "clásico" (los valores de config.py).
Como el presupuesto es fijo, subir una estadística obliga a bajar otras: la evolución tiene
que encontrar el equilibrio que mejor funcione en todas las pistas.
"""
import numpy as np

import config

KEYS = ("speed", "accel", "brake", "grip", "vision")
NAMES = {"speed": "Velocidad", "accel": "Aceleración", "brake": "Frenos",
         "grip": "Agarre", "vision": "Visión"}
N = len(KEYS)
BUDGET = 100.0
MAX_POINTS = 60.0
DEFAULT = BUDGET / N          # 20 puntos cada una

# Cómo muta cada estadística (desviación estándar en puntos)
MODES = ("locked", "low", "normal", "high", "random")
MODE_NAMES = {"locked": "bloqueada", "low": "poca", "normal": "normal", "high": "mucha",
              "random": "al azar"}
SIGMA = {"low": 2.0, "normal": 5.0, "high": 10.0}


def physics(points):
    """Puntos (n, 5) -> parámetros físicos de cada coche. Con 20 puntos = valores clásicos."""
    p = np.asarray(points, dtype=float).reshape(-1, N)
    d = p - DEFAULT          # diferencia respecto al coche clásico
    factor = lambda q: 0.25 + 0.0375 * q      # 0 pts -> x0.25, 20 pts -> x1, 60 pts -> x2.5
    return {
        "max_speed": config.MAX_SPEED + 0.15 * d[:, 0],                 # 4 .. 13 px/frame
        "accel": config.ACCELERATION * factor(p[:, 1]),                 # 0.04 .. 0.38
        "brake": config.BRAKE * factor(p[:, 2]),                        # 0.08 .. 0.75
        "turn_rate": np.radians(config.TURN_RATE_DEG + 0.15 * d[:, 3]),  # 2 .. 11 grados/frame
        "sensor_length": config.SENSOR_LENGTH + 6 * d[:, 4],            # 80 .. 440 px
    }


def describe(points):
    """Valores físicos legibles (para la ficha de un coche)."""
    ph = physics(points)
    return {"Velocidad máx.": f"{ph['max_speed'][0] * config.FPS:.0f} px/s",
            "Aceleración": f"{ph['accel'][0]:.2f}",
            "Frenos": f"{ph['brake'][0]:.2f}",
            "Giro": f"{np.degrees(ph['turn_rate'][0]):.1f}°/frame",
            "Visión": f"{ph['sensor_length'][0]:.0f} px"}


def project(points, free=None):
    """Ajusta los puntos para que sumen el presupuesto, cada uno entre 0 y MAX_POINTS.

    Solo se tocan las estadísticas "libres" (las bloqueadas se quedan como están).
    """
    p = np.clip(np.asarray(points, dtype=float), 0, MAX_POINTS)
    free = np.ones(N, dtype=bool) if free is None else np.asarray(free, dtype=bool)
    if not free.any():
        return p
    for _ in range(20):
        excess = p.sum() - BUDGET
        if abs(excess) < 1e-6:
            break
        # Solo se reparte entre las libres que todavía pueden moverse en esa dirección
        movable = free & ((p > 0) if excess > 0 else (p < MAX_POINTS))
        if not movable.any():
            break
        p[movable] -= excess / movable.sum()
        p = np.clip(p, 0, MAX_POINTS)
    return p


def random_stats(rng):
    """Estadísticas al azar que suman el presupuesto."""
    return project(rng.dirichlet(np.ones(N)) * BUDGET)


def initial_stats(rng, how="random"):
    return random_stats(rng) if how == "random" else np.full(N, DEFAULT)


def blend(a, b, rng):
    """Hijo de dos padres: un punto intermedio entre ambos (mantiene el presupuesto)."""
    t = rng.random()
    return project(t * np.asarray(a) + (1 - t) * np.asarray(b))


def mutate(points, modes, rng):
    """Muta cada estadística según su modo y vuelve a ajustar al presupuesto."""
    p = np.array(points, dtype=float)
    free = np.array([modes.get(k, "normal") != "locked" for k in KEYS])
    for i, k in enumerate(KEYS):
        mode = modes.get(k, "normal")
        if mode == "random":
            p[i] = rng.uniform(0, MAX_POINTS)
        elif mode in SIGMA:
            p[i] += rng.normal(0, SIGMA[mode])
    return project(p, free)


def default_modes():
    return {k: "normal" for k in KEYS}

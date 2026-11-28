"""La pista: se define con unos pocos puntos de control de la línea central.

A partir de ellos se calcula:
  - una curva suave (spline Catmull-Rom) que pasa por todos los puntos
  - puntos repartidos a distancia uniforme sobre esa curva
  - los dos bordes (paredes), desplazando la línea central hacia cada lado
  - los checkpoints: líneas que cruzan la pista de borde a borde
"""
import json
from pathlib import Path

import numpy as np

import config


def catmull_rom_closed(points, samples_per_segment):
    """Curva suave cerrada que pasa por todos los puntos de control."""
    n = len(points)
    t = np.linspace(0, 1, samples_per_segment, endpoint=False)[:, None]
    out = []
    for i in range(n):
        p0, p1, p2, p3 = (points[(i + k) % n] for k in (-1, 0, 1, 2))
        out.append(0.5 * (
            2 * p1
            + (-p0 + p2) * t
            + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
            + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3
        ))
    return np.vstack(out)


def resample_closed(curve, spacing):
    """Reparte puntos a la misma distancia (spacing) a lo largo de una curva cerrada."""
    closed = np.vstack([curve, curve[:1]])
    seg_len = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg_len)])
    total = cum[-1]
    n = max(int(total // spacing), 3)
    s = np.linspace(0, total, n, endpoint=False)
    return np.column_stack([np.interp(s, cum, closed[:, 0]), np.interp(s, cum, closed[:, 1])])


class Track:
    def __init__(self, path=config.DEFAULT_TRACK):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.name = data.get("name", Path(path).stem)
        self.width = float(data["width"])

        control = np.array(data["points"], dtype=float)
        dense = catmull_rom_closed(control, 20)
        self.center = resample_closed(dense, config.CHECKPOINT_SPACING)

        # Dirección de la pista en cada punto y su perpendicular (normal)
        tangent = np.roll(self.center, -1, axis=0) - np.roll(self.center, 1, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])

        half = self.width / 2
        self.left = self.center + normal * half
        self.right = self.center - normal * half

        # Paredes: todos los segmentos de ambos bordes (cerrados)
        self.wall_a = np.vstack([self.left, self.right])
        self.wall_b = np.vstack([np.roll(self.left, -1, axis=0), np.roll(self.right, -1, axis=0)])

        # Checkpoint i = línea que cruza la pista en el punto central i
        self.cp_a = self.left
        self.cp_b = self.right
        self.n_checkpoints = len(self.center)

        self.start_pos = self.center[0].copy()
        d = self.center[1] - self.center[0]
        self.start_angle = float(np.arctan2(d[1], d[0]))

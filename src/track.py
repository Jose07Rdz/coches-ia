"""La pista: se define con unos pocos puntos de control de la línea central.

A partir de ellos se calcula:
  - un escalado para que la pista quepa en la zona de dibujo (puedes usar cualquier escala)
  - una curva suave (spline Catmull-Rom) que pasa por todos los puntos
  - puntos repartidos a distancia uniforme sobre esa curva
  - los dos bordes (paredes), desplazando la línea central hacia cada lado
  - los checkpoints: líneas que cruzan la pista de borde a borde

El orden de los puntos marca el sentido de la carrera; el primero es la meta.
"""
import json
from pathlib import Path

import numpy as np

import config
from src.geometry import segments_cross_matrix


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


def fit_to_area(points, margin, width=config.TRACK_AREA_WIDTH, height=config.HEIGHT):
    """Escala y centra los puntos para que ocupen la zona de dibujo dejando un margen."""
    mn, mx = points.min(axis=0), points.max(axis=0)
    size = np.maximum(mx - mn, 1e-9)
    scale = min((width - 2 * margin) / size[0], (height - 2 * margin) / size[1])
    offset = (np.array([width, height]) - size * scale) / 2
    return (points - mn) * scale + offset


class Track:
    def __init__(self, data, name=None, path=None):
        """`data` es el dict del JSON: {"name", "width", "points": [[x, y], ...]}."""
        self.path = Path(path) if path else None
        self.name = data.get("name") or name or "Pista"
        self.country = data.get("country", "")
        self.width = float(data.get("width", config.TRACK_WIDTH))
        self.raw_points = [list(map(float, p)) for p in data["points"]]
        if len(self.raw_points) < 4:
            raise ValueError("Una pista necesita al menos 4 puntos")

        control = np.array(self.raw_points)
        if data.get("fit", True):
            control = fit_to_area(control, self.width / 2 + 25)
        self.control = control             # puntos de control ya en coordenadas de pantalla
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
        self.length = self.n_checkpoints * config.CHECKPOINT_SPACING

        self.start_pos = self.center[0].copy()
        d = self.center[1] - self.center[0]
        self.start_angle = float(np.arctan2(d[1], d[0]))

    @property
    def key(self):
        """Identificador tipo 'train/monza' (carpeta/archivo)."""
        return f"{self.path.parent.name}/{self.path.stem}" if self.path else self.name

    @classmethod
    def load(cls, path):
        path = Path(path)
        return cls(json.loads(path.read_text(encoding="utf-8-sig")), name=path.stem, path=path)

    def problems(self):
        """Lista de problemas de la pista (vacía = pista válida)."""
        probs = []
        n = self.n_checkpoints

        # 1) Tramos distintos de la pista que pasan demasiado cerca (se encimarían)
        d = np.linalg.norm(self.center[:, None] - self.center[None], axis=2)
        idx = np.arange(n)
        gap = np.abs(idx[:, None] - idx[None])
        gap = np.minimum(gap, n - gap) * config.CHECKPOINT_SPACING
        bad = (gap > self.width * 2) & (d < self.width * 1.25)
        if bad.any():
            i, j = np.argwhere(bad)[0]
            probs.append(f"Dos tramos se enciman (cerca del punto {self.center[i].round().tolist()})")

        # 2) Un borde que se cruza consigo mismo (curva demasiado cerrada para el ancho)
        for border in (self.left, self.right):
            a, b = border, np.roll(border, -1, axis=0)
            cross = segments_cross_matrix(a, b, a, b)
            cross &= gap > config.CHECKPOINT_SPACING      # los vecinos comparten esquina
            if cross.any():
                i, _ = np.argwhere(cross)[0]
                probs.append(f"Curva demasiado cerrada (cerca de {border[i].round().tolist()})")
                break

        # 3) Bordes izquierdo y derecho que se tocan
        if segments_cross_matrix(self.left, np.roll(self.left, -1, axis=0),
                                 self.right, np.roll(self.right, -1, axis=0)).any():
            probs.append("Los dos bordes se cruzan")

        # 4) Fuera de la zona de dibujo
        walls = np.vstack([self.left, self.right])
        if (walls.min() < 0 or walls[:, 0].max() > config.TRACK_AREA_WIDTH
                or walls[:, 1].max() > config.HEIGHT):
            probs.append("La pista se sale de la zona de dibujo")
        return probs

    def geometry(self):
        """Datos para dibujar la pista en el navegador."""
        r = lambda a: np.round(a, 1).tolist()
        return {"key": self.key, "name": self.name, "country": self.country, "width": self.width,
                "left": r(self.left), "right": r(self.right), "center": r(self.center),
                "start": r(self.start_pos), "start_angle": self.start_angle,
                "control": r(self.control), "length": self.length}


def list_tracks(split):
    """Pistas de una carpeta: 'train', 'test' o 'custom'."""
    folder = config.TRACKS_DIR / split
    return sorted(folder.glob("*.json")) if folder.exists() else []


def load_tracks(split):
    return [Track.load(p) for p in list_tracks(split)]

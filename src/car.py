"""Los coches: física simple, sensores y choques.

Una sola clase guarda a TODOS los coches en arrays (x, y, ángulo, velocidad...).
Así podemos mover y medir 100 coches a la vez con numpy.
Los métodos reciben `idx`: los índices de los coches a procesar (normalmente los vivos).

Cada coche tiene sus propias estadísticas (ver src/stats.py): velocidad máxima, aceleración,
frenos, agarre y alcance de visión. Sin estadísticas, todos son el coche "clásico".
"""
import numpy as np

import config
from src import stats as st
from src.geometry import ray_distances_local, segments_cross_any_local

# Paredes que se revisan alrededor del próximo checkpoint de cada coche (en checkpoints de 7.5 m)
SENSOR_BEHIND, SENSOR_AHEAD = 4, 20     # los sensores ven hasta ~150 m adelante
WALL_BEHIND, WALL_AHEAD = 3, 3          # para chocar solo importan las paredes inmediatas


class Cars:
    def __init__(self, n, start_pos, start_angle, points=None):
        self.n = n
        self.x = np.full(n, float(start_pos[0]))
        self.y = np.full(n, float(start_pos[1]))
        self.angle = np.full(n, float(start_angle))   # radianes; 0 = hacia la derecha
        self.speed = np.zeros(n)
        self.alive = np.ones(n, dtype=bool)
        self.sensor_angles = np.radians(config.SENSOR_ANGLES_DEG)
        self.points = np.full((n, st.N), st.DEFAULT) if points is None else np.asarray(points, float)
        ph = st.physics(self.points)
        self.max_speed, self.accel, self.brake = ph["max_speed"], ph["accel"], ph["brake"]
        self.turn_rate, self.sensor_length = ph["turn_rate"], ph["sensor_length"]

    def positions(self, idx):
        return np.column_stack([self.x[idx], self.y[idx]])

    def sensor_dirs(self, idx):
        """Vectores unitarios de cada rayo: forma (len(idx), n_sensores, 2)."""
        a = self.angle[idx][:, None] + self.sensor_angles[None, :]
        return np.stack([np.cos(a), np.sin(a)], axis=-1)

    def read_sensors(self, track, idx, next_cp):
        """Distancia (en px) hasta la pared en cada dirección: (len(idx), n_sensores).

        Cada coche ve hasta donde le alcanza su visión, y solo "ve" las paredes de su tramo
        (así un puente o un tramo vecino no lo confunden).
        """
        dirs = self.sensor_dirs(idx)
        k, s, _ = dirs.shape
        origins = np.repeat(self.positions(idx)[:, None, :], s, axis=1)
        reach = np.repeat(self.sensor_length[idx][:, None], s, axis=1)
        seg_a, seg_b = track.local_walls(next_cp, SENSOR_BEHIND, SENSOR_AHEAD)
        return ray_distances_local(origins, dirs, seg_a, seg_b, reach)

    def move(self, idx, steer, throttle):
        """Aplica volante y acelerador (valores entre -1 y 1) y avanza un frame."""
        steer = np.clip(steer, -1, 1)
        throttle = np.clip(throttle, -1, 1)
        v = self.speed[idx]
        v = v + np.where(throttle > 0, throttle * self.accel[idx], throttle * self.brake[idx])
        v = np.clip(v * (1 - config.DRAG), 0, self.max_speed[idx])
        # Solo se puede girar si el coche se mueve (como un coche de verdad)
        grip = np.minimum(1.0, v / 2.0)
        self.angle[idx] += steer * self.turn_rate[idx] * grip
        self.speed[idx] = v
        self.x[idx] += np.cos(self.angle[idx]) * v
        self.y[idx] += np.sin(self.angle[idx]) * v

    def corners(self, idx):
        """Las 4 esquinas del rectángulo de cada coche: (len(idx), 4, 2)."""
        a = self.angle[idx]
        fwd = np.column_stack([np.cos(a), np.sin(a)]) * (config.CAR_LENGTH / 2)
        side = np.column_stack([-np.sin(a), np.cos(a)]) * (config.CAR_WIDTH / 2)
        c = self.positions(idx)
        return np.stack([c + fwd + side, c + fwd - side, c - fwd - side, c - fwd + side], axis=1)

    def hits_wall(self, track, idx, next_cp):
        """¿Algún lado del coche toca una pared de su tramo? (len(idx),) bool."""
        corners = self.corners(idx)
        p2 = np.roll(corners, -1, axis=1)
        seg_a, seg_b = track.local_walls(next_cp, WALL_BEHIND, WALL_AHEAD)
        return segments_cross_any_local(corners, p2, seg_a, seg_b).any(axis=1)

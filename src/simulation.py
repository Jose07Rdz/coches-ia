"""Una generación (o una partida manual): mueve los coches, cuenta checkpoints y decide quién sigue.

Fitness (lo que los coches intentan maximizar), normalizado para comparar pistas de distinto largo:
  - de 0 a 1 según la fracción de la vuelta completada (checkpoints cruzados en orden)
  - si completa la vuelta: de 1 a 2, más alto cuanto MENOS tiempo haya tardado
"""
import numpy as np

import config
from src.car import Cars
from src.geometry import segments_cross_pairwise


class Simulation:
    def __init__(self, track, brains=None, n_cars=1):
        self.track = track
        self.brains = brains
        n = len(brains) if brains is not None else n_cars
        points = np.array([b.stats for b in brains]) if brains is not None else None
        self.cars = Cars(n, track.start_pos, track.start_angle, points)
        self.next_cp = np.ones(n, dtype=int)       # el checkpoint 0 es la meta
        self.cp_passed = np.zeros(n, dtype=int)
        self.since_cp = np.zeros(n, dtype=int)     # frames desde el último checkpoint
        self.finished = np.zeros(n, dtype=bool)
        self.crashed = np.zeros(n, dtype=bool)
        self.lap_frames = np.zeros(n, dtype=int)
        self.sensors = np.ones((n, len(config.SENSOR_ANGLES_DEG)))   # normalizados 0..1
        self.frame = 0
        # Tiempo máximo según el largo de la pista (una vuelta en Spa dura mucho más)
        self.max_frames = max(config.MAX_FRAMES, int(track.length / config.MIN_AVG_SPEED))

    @property
    def done(self):
        return not self.cars.alive.any() or self.frame >= self.max_frames

    def inputs(self, idx):
        """Lo que 've' la red: sensores + velocidad.

        Los sensores se miden en unidades de 200 px (0 = pared pegada, 1 = a 200 px): un coche
        con mucha visión puede ver valores mayores que 1, uno con poca nunca llega a 1.
        """
        return np.column_stack([self.sensors[idx], self.cars.speed[idx] / config.MAX_SPEED])

    def step(self, controls=None):
        """Avanza un frame. `controls` = (volante, gas) para modo manual; si no, deciden las redes."""
        idx = np.flatnonzero(self.cars.alive)
        if idx.size == 0:
            return
        self.sensors[idx] = self.cars.read_sensors(self.track, idx, self.next_cp[idx]) / config.SENSOR_LENGTH

        if controls is None:
            inputs = self.inputs(idx)
            out = np.array([self.brains[i].forward(x) for i, x in zip(idx, inputs)])
            steer, throttle = out[:, 0], out[:, 1]
        else:
            steer, throttle = controls

        old = self.cars.positions(idx)
        self.cars.move(idx, steer, throttle)
        new = self.cars.positions(idx)

        # ¿Cruzó su siguiente checkpoint?
        cp = self.next_cp[idx]
        crossed = segments_cross_pairwise(old, new, self.track.cp_a[cp], self.track.cp_b[cp])
        self.since_cp[idx] += 1
        hit = idx[crossed]
        self.cp_passed[hit] += 1
        self.next_cp[hit] = (self.next_cp[hit] + 1) % self.track.n_checkpoints
        self.since_cp[hit] = 0

        # ¿Terminó la vuelta? (cruzó todos los checkpoints, incluida la meta)
        lap = hit[self.cp_passed[hit] >= self.track.n_checkpoints]
        self.finished[lap] = True
        self.lap_frames[lap] = self.frame + 1

        # ¿Chocó o se quedó atascado?
        crash = self.cars.hits_wall(self.track, idx, self.next_cp[idx])
        self.crashed[idx[crash]] = True
        stuck = self.since_cp[idx] > config.CHECKPOINT_TIMEOUT
        out_of_race = crash | stuck | self.finished[idx]
        self.cars.alive[idx[out_of_race]] = False
        self.frame += 1

    def progress(self):
        """Fracción de la vuelta completada (0..1)."""
        return np.minimum(self.cp_passed / self.track.n_checkpoints, 1.0)

    def fitness(self):
        speed_bonus = (self.max_frames - self.lap_frames) / self.max_frames
        return np.where(self.finished, 1 + speed_bonus, self.progress())

    def heights(self):
        """Altura de la pista (m) bajo cada coche, para dibujarlos en 3D."""
        idx = np.arange(self.cars.n)
        return self.track.height_at(self.next_cp - 1, self.cars.positions(idx))

    def leader(self):
        """Índice del mejor coche ahora mismo (prefiere los que siguen vivos)."""
        f = self.fitness()
        if self.cars.alive.any():
            f = np.where(self.cars.alive, f, -np.inf)
        return int(np.argmax(f))

    def best_lap_seconds(self):
        if not self.finished.any():
            return None
        return self.lap_frames[self.finished].min() / config.FPS

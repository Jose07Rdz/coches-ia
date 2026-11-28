"""Todo lo que se dibuja en pantalla con pygame."""
import numpy as np
import pygame

import config

GRASS = (34, 105, 50)
ASPHALT = (60, 60, 66)
WALL = (235, 235, 235)
CHECKPOINT = (85, 85, 95)
PANEL_BG = (22, 24, 30)
TEXT = (230, 230, 235)
TEXT_DIM = (150, 150, 160)
CAR = (80, 170, 255)
LEADER = (255, 210, 0)
FINISHED = (0, 230, 120)
SENSOR = (255, 120, 60)


class Renderer:
    def __init__(self, screen, track):
        self.screen = screen
        self.track = track
        self.font = pygame.font.SysFont("consolas", 18)
        self.small = pygame.font.SysFont("consolas", 14)
        self.track_surface = self._build_track_surface()

    def _build_track_surface(self):
        t = self.track
        surf = pygame.Surface((config.TRACK_AREA_WIDTH, config.HEIGHT))
        surf.fill(GRASS)
        n = len(t.center)
        for i in range(n):
            j = (i + 1) % n
            pygame.draw.polygon(surf, ASPHALT, [t.left[i], t.left[j], t.right[j], t.right[i]])
        for i in range(n):
            pygame.draw.line(surf, CHECKPOINT, t.cp_a[i], t.cp_b[i], 1)
        for border in (t.left, t.right):
            pygame.draw.lines(surf, WALL, True, border.tolist(), 3)
        # Línea de meta a cuadros
        a, b = t.cp_a[0], t.cp_b[0]
        for k in range(8):
            p = a + (b - a) * k / 8
            q = a + (b - a) * (k + 1) / 8
            pygame.draw.line(surf, (255, 255, 255) if k % 2 == 0 else (0, 0, 0), p, q, 6)
        return surf

    def draw_world(self, sim, leader=None, show_sensors=True, show_all=True):
        self.screen.blit(self.track_surface, (0, 0))
        cars = sim.cars
        alive = np.flatnonzero(cars.alive)
        if show_all and alive.size:
            for poly in cars.corners(alive):
                pygame.draw.polygon(self.screen, CAR, poly)
        for i in np.flatnonzero(sim.finished):
            pygame.draw.polygon(self.screen, FINISHED, cars.corners([i])[0])
        if leader is not None:
            if show_sensors and cars.alive[leader]:
                self.draw_sensors(sim, leader)
            pygame.draw.polygon(self.screen, LEADER, cars.corners([leader])[0])

    def draw_sensors(self, sim, i):
        origin = sim.cars.positions([i])[0]
        dirs = sim.cars.sensor_dirs([i])[0]
        for d, value in zip(dirs, sim.sensors[i]):
            end = origin + d * value * config.SENSOR_LENGTH
            pygame.draw.line(self.screen, SENSOR, origin, end, 1)
            pygame.draw.circle(self.screen, SENSOR, end.astype(int), 3)

    def draw_panel(self, lines, brain=None):
        x0 = config.TRACK_AREA_WIDTH
        pygame.draw.rect(self.screen, PANEL_BG, (x0, 0, config.PANEL_WIDTH, config.HEIGHT))
        y = 16
        for line in lines:
            if line is None:          # separador
                y += 10
                continue
            dim = line.startswith("  ")
            img = (self.small if dim else self.font).render(line, True, TEXT_DIM if dim else TEXT)
            self.screen.blit(img, (x0 + 16, y))
            y += 18 if dim else 24
        if brain is not None and brain.activations:
            self.draw_network(brain, pygame.Rect(x0 + 16, config.HEIGHT - 330,
                                                 config.PANEL_WIDTH - 32, 300))

    def draw_network(self, brain, rect):
        """Dibuja la red: líneas verdes = peso positivo, rojas = negativo; nodos brillan según su valor."""
        title = self.small.render("Red neuronal del lider", True, TEXT_DIM)
        self.screen.blit(title, (rect.x, rect.y - 20))
        layers = brain.layers
        xs = np.linspace(rect.left + 10, rect.right - 10, len(layers))
        pos = [[(x, rect.top + (k + 1) * rect.height / (n + 1)) for k in range(n)]
               for x, n in zip(xs, layers)]
        for li, W in enumerate(brain.weights):
            scale = np.abs(W).max() or 1
            for a in range(W.shape[0]):
                for b in range(W.shape[1]):
                    w = W[a, b] / scale
                    if abs(w) < 0.25:
                        continue
                    c = (40, int(80 + 175 * w), 60) if w > 0 else (int(80 - 175 * w), 40, 50)
                    pygame.draw.line(self.screen, c, pos[li][a], pos[li + 1][b], 1)
        for li, acts in enumerate(brain.activations):
            for k, v in enumerate(acts):
                g = int(127 + 127 * float(np.clip(v, -1, 1)))
                pygame.draw.circle(self.screen, (g, g, g), (int(pos[li][k][0]), int(pos[li][k][1])), 7)
                pygame.draw.circle(self.screen, TEXT_DIM, (int(pos[li][k][0]), int(pos[li][k][1])), 7, 1)
        for k, name in enumerate(("volante", "gas")):
            x, y = pos[-1][k]
            self.screen.blit(self.small.render(name, True, TEXT_DIM), (x - 28, y - 26))

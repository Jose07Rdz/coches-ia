"""Algoritmo genético: crea la siguiente generación a partir de la actual.

1. Élite: los mejores pasan intactos (para no perder lo aprendido).
2. El resto son hijos: se eligen padres por torneo (gana el mejor de unos cuantos al azar),
   se cruzan (a veces) y se mutan.
"""
import numpy as np

import config
from src.brain import Brain


class Population:
    def __init__(self, size=config.POPULATION, seed_brains=None, rng=None):
        self.size = size
        self.rng = rng or np.random.default_rng(config.SEED)
        if seed_brains:
            # Continuar desde cerebros guardados: ellos + variaciones de ellos
            self.brains = [b.copy() for b in seed_brains[:size]]
            while len(self.brains) < size:
                parent = seed_brains[len(self.brains) % len(seed_brains)]
                self.brains.append(parent.mutate(rng=self.rng))
        else:
            self.brains = [Brain(rng=self.rng) for _ in range(size)]
        self.generation = 1

    def _tournament(self, fitness):
        candidates = self.rng.choice(len(fitness), config.TOURNAMENT_SIZE, replace=False)
        return self.brains[candidates[np.argmax(fitness[candidates])]]

    def evolve(self, fitness):
        fitness = np.asarray(fitness, dtype=float)
        order = np.argsort(fitness)[::-1]
        new = [self.brains[i].copy() for i in order[:config.ELITE]]
        while len(new) < self.size:
            parent = self._tournament(fitness)
            if self.rng.random() < config.CROSSOVER_RATE:
                parent = Brain.crossover(parent, self._tournament(fitness), self.rng)
            new.append(parent.mutate(rng=self.rng))
        self.brains = new
        self.generation += 1

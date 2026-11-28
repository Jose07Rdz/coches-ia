"""Algoritmo genético: crea la siguiente generación a partir de la actual.

Todo se controla con GeneticSettings (ver src/genetics.py), que se puede cambiar en vivo:
1. Élite: los N mejores pasan intactos (para no perder lo aprendido).
2. Inmigrantes: un % de coches nuevos totalmente aleatorios (aporta diversidad).
3. El resto son hijos: se eligen padres (torneo, ruleta o solo los mejores), a veces se
   cruzan (por peso, por neurona o promediando) y siempre se mutan.
4. Mutación adaptativa (opcional): si la población se estanca en una pista, la mutación
   sube sola; cuando vuelve a mejorar, baja.
"""
import numpy as np

import config
from src import stats
from src.brain import Brain
from src.genetics import GeneticSettings

MAX_BOOST = 2.0            # la mutación adaptativa como mucho duplica la mutación elegida
BOOST_UP, BOOST_DOWN = 1.25, 0.8
MAX_ADAPTIVE_RATE = 0.5    # aunque suba, nunca muta más de la mitad de las conexiones...
MAX_ADAPTIVE_STRENGTH = 1.5  # ...ni con un empujón más fuerte que esto (salvo que tú lo pongas)


class Population:
    def __init__(self, size=config.POPULATION, seed_brains=None, rng=None, settings=None):
        self.rng = rng or np.random.default_rng(config.SEED)
        s = settings or GeneticSettings()
        if seed_brains:
            # Continuar desde cerebros guardados: ellos + variaciones de ellos
            self.brains = [b.copy() for b in seed_brains[:size]]
            while len(self.brains) < size:
                parent = seed_brains[len(self.brains) % len(seed_brains)]
                child = parent.mutate(rng=self.rng)
                child.stats = stats.mutate(child.stats, s.stat_modes, self.rng)
                self.brains.append(child)
        else:
            self.brains = [self._new_brain(s) for _ in range(size)]
        self.generation = 1
        self.boost = 1.0               # multiplicador de la mutación adaptativa
        self.best_by_track = {}        # mejor fitness visto en cada pista (para detectar estancamiento)
        self.last_info = None

    def _new_brain(self, s):
        """Un coche nuevo: cerebro al azar y estadísticas al azar (o iguales, según el ajuste)."""
        return Brain(rng=self.rng, stats=stats.initial_stats(self.rng, s.stats_init))

    # ----- selección de padres

    def _select(self, fitness, order, s):
        n = len(fitness)
        if s.selection == "roulette":
            # Probabilidad proporcional al fitness (los peores casi nunca, pero a veces sí)
            w = fitness - fitness.min() + 1e-3
            return self.brains[self.rng.choice(n, p=w / w.sum())]
        if s.selection == "top":
            k = max(2, int(round(n * s.top_percent)))
            return self.brains[order[self.rng.integers(min(k, n))]]
        k = min(s.tournament_size, n)
        candidates = self.rng.choice(n, k, replace=False)
        return self.brains[candidates[np.argmax(fitness[candidates])]]

    # ----- mutación adaptativa

    def _adapt(self, fitness, s, track_key):
        best = float(fitness.max())
        previous = self.best_by_track.get(track_key)
        improved = previous is None or best > previous + 0.005
        if previous is None or best > previous:
            self.best_by_track[track_key] = best
        if not s.adaptive:
            self.boost = 1.0
        elif improved:
            self.boost = max(1.0, self.boost * BOOST_DOWN)
        else:
            self.boost = min(MAX_BOOST, self.boost * BOOST_UP)
        return self.boost

    # ----- nueva generación

    def evolve(self, fitness, settings=None, track_key=None):
        s = settings or GeneticSettings()
        fitness = np.asarray(fitness, dtype=float)
        order = np.argsort(fitness)[::-1]
        boost = self._adapt(fitness, s, track_key)
        rate, strength = s.mutation_rate, s.mutation_strength
        if boost > 1:
            # El extra adaptativo nunca pasa de los topes (pero respeta valores altos puestos a mano)
            rate = max(rate, min(rate * boost, MAX_ADAPTIVE_RATE))
            strength = max(strength, min(strength * boost, MAX_ADAPTIVE_STRENGTH))

        size = s.population
        n_elite = min(s.elite, size, len(self.brains))
        n_immigrants = min(int(round(s.immigrants * size)), size - n_elite)

        new = [self.brains[i].copy() for i in order[:n_elite]]
        new += [self._new_brain(s) for _ in range(n_immigrants)]
        n_crossed = 0
        while len(new) < size:
            parent = self._select(fitness, order, s)
            child_stats = parent.stats
            if s.crossover != "none" and self.rng.random() < s.crossover_rate:
                other = self._select(fitness, order, s)
                child_stats = stats.blend(parent.stats, other.stats, self.rng)
                parent = Brain.crossover(parent, other, self.rng, s.crossover)
                n_crossed += 1
            child = parent.mutate(rate, strength, self.rng, s.mutation_type)
            # Las estadísticas se heredan (mezcla de los padres) y mutan según su modo
            child.stats = stats.mutate(child_stats, s.stat_modes, self.rng)
            new.append(child)

        self.brains = new
        self.generation += 1
        self.last_info = {"rate": round(rate, 3), "strength": round(strength, 3),
                          "boost": round(boost, 2), "elite": n_elite,
                          "immigrants": n_immigrants, "crossed": n_crossed,
                          "children": size - n_elite - n_immigrants}
        return self.last_info

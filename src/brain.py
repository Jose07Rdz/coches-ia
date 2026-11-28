"""Red neuronal feed-forward hecha a mano con numpy.

No se entrena con backpropagation: sus pesos los mejora el algoritmo genético
(mutando y cruzando las redes de los coches que mejor lo hicieron).

    entradas (sensores + velocidad) -> capa oculta -> capa oculta -> salidas (volante, gas)

Cada capa hace:  salida = tanh(entrada · W + b)
"""
import numpy as np

import config
from src import stats as st

_default_rng = np.random.default_rng()


class Brain:
    """El "genoma" de un coche: su red neuronal + sus estadísticas físicas (src/stats.py)."""

    def __init__(self, layers=None, weights=None, biases=None, rng=None, stats=None):
        self.layers = list(layers or config.LAYERS)
        rng = rng or _default_rng
        if weights is None:
            pairs = list(zip(self.layers[:-1], self.layers[1:]))
            weights = [rng.normal(0, 1, (n_in, n_out)) for n_in, n_out in pairs]
            biases = [rng.normal(0, 1, n_out) for _, n_out in pairs]
        self.weights = weights
        self.biases = biases
        # Puntos de cada estadística; por defecto, el coche clásico (20 en cada una)
        self.stats = np.full(st.N, st.DEFAULT) if stats is None else np.array(stats, dtype=float)
        self.activations = []   # valores de cada capa en la última llamada (para dibujar)

    def forward(self, x):
        a = np.asarray(x, dtype=float)
        self.activations = [a]
        for W, b in zip(self.weights, self.biases):
            a = np.tanh(a @ W + b)
            self.activations.append(a)
        return a

    def copy(self):
        return Brain(self.layers, [w.copy() for w in self.weights], [b.copy() for b in self.biases],
                     stats=self.stats.copy())

    def mutate(self, rate=config.MUTATION_RATE, strength=config.MUTATION_STRENGTH, rng=None,
               kind="gauss"):
        """Devuelve una copia con algunos pesos alterados al azar.

        rate:     probabilidad de que cada peso mute (0.1 = 10% de los pesos)
        strength: cuánto cambia un peso al mutar
        kind:     "gauss" = se le suma ruido (un empujón)
                  "reset" = se reemplaza por un valor nuevo al azar (olvida lo que sabía)
        """
        rng = rng or _default_rng
        child = self.copy()
        for p in child.weights + child.biases:
            mask = rng.random(p.shape) < rate
            if kind == "reset":
                p[mask] = rng.normal(0, 1, int(mask.sum()))
            else:
                p += mask * rng.normal(0, strength, p.shape)
        return child

    @staticmethod
    def crossover(a, b, rng=None, kind="uniform"):
        """Hijo de dos padres.

        "uniform": cada peso se toma al azar de uno de los padres
        "neuron":  cada neurona se hereda COMPLETA (sus pesos de entrada + su sesgo) de un padre
        "average": cada peso es un promedio ponderado de los dos padres
        """
        rng = rng or _default_rng
        weights, biases = [], []
        for wa, wb, ba, bb in zip(a.weights, b.weights, a.biases, b.biases):
            if kind == "neuron":
                from_a = rng.random(wa.shape[1]) < 0.5        # una decisión por neurona
                weights.append(np.where(from_a[None, :], wa, wb))
                biases.append(np.where(from_a, ba, bb))
            elif kind == "average":
                t = rng.random()
                weights.append(t * wa + (1 - t) * wb)
                biases.append(t * ba + (1 - t) * bb)
            else:
                weights.append(np.where(rng.random(wa.shape) < 0.5, wa, wb))
                biases.append(np.where(rng.random(ba.shape) < 0.5, ba, bb))
        return Brain(a.layers, weights, biases)

    def save(self, path):
        arrays = {f"w{i}": w for i, w in enumerate(self.weights)}
        arrays.update({f"b{i}": b for i, b in enumerate(self.biases)})
        np.savez(path, layers=np.array(self.layers), stats=self.stats, **arrays)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        layers = data["layers"].tolist()
        n = len(layers) - 1
        stats = data["stats"] if "stats" in data.files else None   # archivos viejos: coche clásico
        return cls(layers, [data[f"w{i}"] for i in range(n)], [data[f"b{i}"] for i in range(n)],
                   stats=stats)

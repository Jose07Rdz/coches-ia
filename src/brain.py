"""Red neuronal feed-forward hecha a mano con numpy.

No se entrena con backpropagation: sus pesos los mejora el algoritmo genético
(mutando y cruzando las redes de los coches que mejor lo hicieron).

    entradas (sensores + velocidad) -> capa oculta -> capa oculta -> salidas (volante, gas)

Cada capa hace:  salida = tanh(entrada · W + b)
"""
import numpy as np

import config

_default_rng = np.random.default_rng()


class Brain:
    def __init__(self, layers=None, weights=None, biases=None, rng=None):
        self.layers = list(layers or config.LAYERS)
        rng = rng or _default_rng
        if weights is None:
            pairs = list(zip(self.layers[:-1], self.layers[1:]))
            weights = [rng.normal(0, 1, (n_in, n_out)) for n_in, n_out in pairs]
            biases = [rng.normal(0, 1, n_out) for _, n_out in pairs]
        self.weights = weights
        self.biases = biases
        self.activations = []   # valores de cada capa en la última llamada (para dibujar)

    def forward(self, x):
        a = np.asarray(x, dtype=float)
        self.activations = [a]
        for W, b in zip(self.weights, self.biases):
            a = np.tanh(a @ W + b)
            self.activations.append(a)
        return a

    def copy(self):
        return Brain(self.layers, [w.copy() for w in self.weights], [b.copy() for b in self.biases])

    def mutate(self, rate=config.MUTATION_RATE, strength=config.MUTATION_STRENGTH, rng=None):
        """Devuelve una copia con algunos pesos alterados al azar."""
        rng = rng or _default_rng
        child = self.copy()
        for p in child.weights + child.biases:
            mask = rng.random(p.shape) < rate
            p += mask * rng.normal(0, strength, p.shape)
        return child

    @staticmethod
    def crossover(a, b, rng=None):
        """Hijo que toma cada peso al azar de uno de los dos padres."""
        rng = rng or _default_rng
        pick = lambda x, y: np.where(rng.random(x.shape) < 0.5, x, y)
        return Brain(a.layers,
                     [pick(x, y) for x, y in zip(a.weights, b.weights)],
                     [pick(x, y) for x, y in zip(a.biases, b.biases)])

    def save(self, path):
        arrays = {f"w{i}": w for i, w in enumerate(self.weights)}
        arrays.update({f"b{i}": b for i, b in enumerate(self.biases)})
        np.savez(path, layers=np.array(self.layers), **arrays)

    @classmethod
    def load(cls, path):
        data = np.load(path)
        layers = data["layers"].tolist()
        n = len(layers) - 1
        return cls(layers, [data[f"w{i}"] for i in range(n)], [data[f"b{i}"] for i in range(n)])

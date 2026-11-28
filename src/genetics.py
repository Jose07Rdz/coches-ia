"""Ajustes del algoritmo genético que se pueden cambiar en vivo desde el laboratorio de la web.

Cada ajuste tiene límites: lo que llegue fuera de rango se recorta, y una opción desconocida se ignora.
"""
from dataclasses import asdict, dataclass

import config

SELECTIONS = ("tournament", "roulette", "top")
CROSSOVERS = ("uniform", "neuron", "average", "none")
MUTATION_TYPES = ("gauss", "reset")

# campo -> (mínimo, máximo, tipo)
LIMITS = {
    "population": (10, 300, int),
    "elite": (0, 30, int),
    "tournament_size": (2, 20, int),
    "top_percent": (0.02, 1.0, float),
    "crossover_rate": (0.0, 1.0, float),
    "mutation_rate": (0.0, 1.0, float),
    "mutation_strength": (0.0, 3.0, float),
    "immigrants": (0.0, 0.5, float),
}
CHOICES = {"selection": SELECTIONS, "crossover": CROSSOVERS, "mutation_type": MUTATION_TYPES}

# Para describir los cambios en la gráfica ("mutación 10% → 20%")
_pct = lambda v: f"{v * 100:.0f}%"
DESCRIBE = {
    "population": ("coches", str),
    "elite": ("élite", str),
    "selection": ("selección", {"tournament": "torneo", "roulette": "ruleta", "top": "solo los mejores"}.get),
    "tournament_size": ("tamaño de torneo", str),
    "top_percent": ("top", _pct),
    "crossover": ("hijos", {"uniform": "mezcla por peso", "neuron": "mezcla por neurona",
                            "average": "promedio", "none": "clon"}.get),
    "crossover_rate": ("% con dos padres", _pct),
    "mutation_rate": ("mutación", _pct),
    "mutation_strength": ("fuerza", lambda v: f"{v:.2f}"),
    "mutation_type": ("tipo de mutación", {"gauss": "empujón", "reset": "reinicio"}.get),
    "adaptive": ("adaptativa", lambda v: "sí" if v else "no"),
    "immigrants": ("inmigrantes", _pct),
}


@dataclass
class GeneticSettings:
    population: int = config.POPULATION
    elite: int = config.ELITE
    selection: str = "tournament"
    tournament_size: int = config.TOURNAMENT_SIZE
    top_percent: float = 0.2
    crossover: str = "uniform"
    crossover_rate: float = config.CROSSOVER_RATE
    mutation_rate: float = config.MUTATION_RATE
    mutation_strength: float = config.MUTATION_STRENGTH
    mutation_type: str = "gauss"
    adaptive: bool = False
    immigrants: float = 0.0

    def to_dict(self):
        return asdict(self)

    def update(self, values):
        """Aplica los valores válidos y devuelve la lista de cambios en texto."""
        changes = []
        for key, value in (values or {}).items():
            if not hasattr(self, key):
                continue
            if key in LIMITS:
                lo, hi, kind = LIMITS[key]
                try:
                    value = kind(min(max(float(value), lo), hi))
                except (TypeError, ValueError):
                    continue
                if kind is float:
                    value = round(value, 3)
            elif key in CHOICES:
                if value not in CHOICES[key]:
                    continue
            elif key == "adaptive":
                value = bool(value)
            old = getattr(self, key)
            if value != old:
                setattr(self, key, value)
                label, fmt = DESCRIBE[key]
                changes.append(f"{label} {fmt(old)} → {fmt(value)}")
        return changes


PRESETS = {
    "normal": {
        "label": "Normal", "help": "Los valores de siempre: equilibrado.",
        "values": GeneticSettings().to_dict(),
    },
    "conservador": {
        "label": "Conservador", "help": "Cuida lo aprendido: muchos élite, mutaciones pequeñas.",
        "values": {**GeneticSettings().to_dict(), "elite": 10, "selection": "tournament",
                   "tournament_size": 8, "crossover": "neuron", "crossover_rate": 0.3,
                   "mutation_rate": 0.05, "mutation_strength": 0.15, "mutation_type": "gauss",
                   "adaptive": False, "immigrants": 0.0},
    },
    "explorador": {
        "label": "Explorador", "help": "Busca ideas nuevas: más mutación, cruce y algunos inmigrantes.",
        "values": {**GeneticSettings().to_dict(), "elite": 3, "selection": "tournament",
                   "tournament_size": 3, "crossover": "neuron", "crossover_rate": 0.7,
                   "mutation_rate": 0.2, "mutation_strength": 0.5, "mutation_type": "gauss",
                   "adaptive": True, "immigrants": 0.1},
    },
    "caos": {
        "label": "Caos", "help": "Casi todo al azar. Para ver qué pasa (spoiler: se olvida de manejar).",
        "values": {**GeneticSettings().to_dict(), "elite": 1, "selection": "roulette",
                   "crossover": "average", "crossover_rate": 0.9, "mutation_rate": 0.5,
                   "mutation_strength": 1.0, "mutation_type": "reset", "adaptive": False,
                   "immigrants": 0.25},
    },
}

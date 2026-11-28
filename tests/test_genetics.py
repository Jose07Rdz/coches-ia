import numpy as np
import pytest

from src.brain import Brain
from src.evolution import Population
from src.genetics import PRESETS, GeneticSettings


def test_settings_clamp_and_describe_changes():
    s = GeneticSettings()
    changes = s.update({"mutation_rate": 5, "elite": -3, "selection": "inventado", "nope": 1,
                        "adaptive": True})
    assert s.mutation_rate == 1.0
    assert s.elite == 0
    assert s.selection == "tournament"          # opción inválida ignorada
    assert s.adaptive is True
    assert any("mutación" in c and "100%" in c for c in changes)
    assert s.update({"mutation_rate": 1.0}) == []   # sin cambio, sin registro


@pytest.mark.parametrize("name", list(PRESETS))
def test_presets_are_valid_settings(name):
    s = GeneticSettings()
    s.update(PRESETS[name]["values"])
    assert s.to_dict() == {**GeneticSettings().to_dict(), **PRESETS[name]["values"]}


@pytest.mark.parametrize("kind", ["uniform", "neuron", "average"])
def test_crossover_kinds_produce_valid_children(kind):
    rng = np.random.default_rng(0)
    a, b = Brain([4, 5, 2], rng=rng), Brain([4, 5, 2], rng=rng)
    child = Brain.crossover(a, b, rng, kind)
    assert [w.shape for w in child.weights] == [w.shape for w in a.weights]
    if kind == "neuron":
        # cada neurona (columna) viene completa de un solo padre
        for wc, wa, wb in zip(child.weights, a.weights, b.weights):
            for j in range(wc.shape[1]):
                assert np.array_equal(wc[:, j], wa[:, j]) or np.array_equal(wc[:, j], wb[:, j])


def test_reset_mutation_replaces_values():
    brain = Brain([4, 3, 2], rng=np.random.default_rng(1))
    child = brain.mutate(rate=1.0, strength=0.0, rng=np.random.default_rng(2), kind="reset")
    assert not np.allclose(child.weights[0], brain.weights[0])
    same = brain.mutate(rate=1.0, strength=0.0, rng=np.random.default_rng(2), kind="gauss")
    assert np.allclose(same.weights[0], brain.weights[0])   # empujón de fuerza 0 = sin cambio


@pytest.mark.parametrize("selection", ["tournament", "roulette", "top"])
def test_evolve_respects_population_elite_and_immigrants(selection):
    pop = Population(20, rng=np.random.default_rng(3))
    s = GeneticSettings(population=30, elite=5, immigrants=0.2, selection=selection)
    fitness = np.arange(20, dtype=float)
    best = pop.brains[19]
    info = pop.evolve(fitness, s, "pista")
    assert len(pop.brains) == 30
    assert info["elite"] == 5 and info["immigrants"] == 6 and info["children"] == 19
    assert np.array_equal(pop.brains[0].weights[0], best.weights[0])   # el mejor pasa intacto


def test_trainer_logs_settings_changes_in_history(tmp_path, monkeypatch):
    import config
    from src.track import load_tracks
    from src.trainer import Trainer

    monkeypatch.setattr(config, "SAVES_DIR", tmp_path)
    monkeypatch.setattr(config, "HISTORY_FILE", tmp_path / "history.csv")
    trainer = Trainer(load_tracks("train")[:1], settings=GeneticSettings(population=10))
    trainer.update_settings({"mutation_rate": 0.35, "elite": 2})
    sim = trainer.new_simulation()
    sim.cars.alive[:] = False                      # termina la generación al instante
    stats = trainer.end_generation(sim)
    assert stats["changes"] == ["mutación 10% → 35%", "élite 4 → 2"]
    assert trainer.pending_changes == []
    assert "→" in (tmp_path / "history.csv").read_text(encoding="utf-8")


def test_adaptive_mutation_grows_when_stuck_and_shrinks_when_improving():
    pop = Population(10, rng=np.random.default_rng(4))
    s = GeneticSettings(population=10, adaptive=True, mutation_rate=0.1)
    pop.evolve(np.full(10, 0.5), s, "a")           # primera vez en la pista
    assert pop.boost == 1.0
    pop.evolve(np.full(10, 0.5), s, "a")           # no mejoró -> sube
    assert pop.boost == 1.25
    info = pop.evolve(np.full(10, 0.5), s, "a")
    assert pop.boost == pytest.approx(1.5625) and info["rate"] == pytest.approx(0.156)
    for _ in range(10):                            # estancado mucho tiempo -> tope x2
        info = pop.evolve(np.full(10, 0.5), s, "a")
    assert pop.boost == 2.0 and info["rate"] == pytest.approx(0.2)
    pop.evolve(np.full(10, 0.9), s, "a")           # mejoró -> baja
    assert pop.boost == pytest.approx(1.6)


def test_adaptive_mutation_respects_safety_caps():
    pop = Population(10, rng=np.random.default_rng(5))
    s = GeneticSettings(population=10, adaptive=True, mutation_rate=0.4, mutation_strength=1.0)
    for _ in range(12):
        info = pop.evolve(np.full(10, 0.5), s, "a")
    assert info["rate"] == 0.5 and info["strength"] == 1.5     # topes de seguridad
    s.update({"mutation_rate": 0.8})                            # un valor alto puesto a mano se respeta
    assert pop.evolve(np.full(10, 0.5), s, "a")["rate"] == 0.8

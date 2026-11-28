import numpy as np
import pytest

import config
from src import stats as st
from src.brain import Brain
from src.evolution import Population
from src.genetics import PRESETS, GeneticSettings
from src.simulation import Simulation
from src.track import load_tracks


def test_default_points_are_the_classic_car():
    ph = st.physics(np.full(st.N, st.DEFAULT))
    assert ph["max_speed"][0] == pytest.approx(config.MAX_SPEED)
    assert ph["accel"][0] == pytest.approx(config.ACCELERATION)
    assert ph["brake"][0] == pytest.approx(config.BRAKE)
    assert ph["turn_rate"][0] == pytest.approx(np.radians(config.TURN_RATE_DEG))
    assert ph["sensor_length"][0] == pytest.approx(config.SENSOR_LENGTH)


def test_every_car_can_still_move_with_zero_points():
    ph = st.physics(np.zeros(st.N))
    assert ph["accel"][0] > 0 and ph["max_speed"][0] > 0 and ph["sensor_length"][0] > 0


@pytest.mark.parametrize("seed", range(5))
def test_random_blend_and_mutate_respect_budget(seed):
    rng = np.random.default_rng(seed)
    a, b = st.random_stats(rng), st.random_stats(rng)
    for p in (a, b, st.blend(a, b, rng),
              st.mutate(a, {k: "high" for k in st.KEYS}, rng),
              st.mutate(a, {k: "random" for k in st.KEYS}, rng)):
        assert p.sum() == pytest.approx(st.BUDGET)
        assert p.min() >= 0 and p.max() <= st.MAX_POINTS + 1e-9


def test_locked_stats_never_change():
    rng = np.random.default_rng(0)
    p = np.array([30.0, 10, 20, 25, 15])
    modes = {"speed": "locked", "accel": "high", "brake": "high", "grip": "locked", "vision": "high"}
    for _ in range(50):
        p = st.mutate(p, modes, rng)
    assert p[0] == 30 and p[3] == 25 and p.sum() == pytest.approx(st.BUDGET)


def test_stats_settings_validation_and_presets_do_not_touch_them():
    s = GeneticSettings()
    changes = s.update({"stat_modes": {"speed": "locked", "vision": "inventado", "nope": "high"},
                        "stats_init": "equal"})
    assert s.stat_modes["speed"] == "locked" and s.stat_modes["vision"] == "normal"
    assert s.stats_init == "equal"
    assert "velocidad normal → bloqueada" in changes
    s.update(PRESETS["caos"]["values"])
    assert s.stat_modes["speed"] == "locked" and s.stats_init == "equal"


def test_population_starts_random_and_children_inherit_stats():
    rng = np.random.default_rng(1)
    pop = Population(20, rng=rng, settings=GeneticSettings(population=20))
    points = np.array([b.stats for b in pop.brains])
    assert points.std(axis=0).min() > 1                       # cada coche distinto
    s = GeneticSettings(population=20, stat_modes={k: "locked" for k in st.KEYS}, immigrants=0)
    pop.evolve(np.arange(20.0), s, "x")
    for b in pop.brains:
        assert b.stats.sum() == pytest.approx(st.BUDGET)
    equal = Population(5, rng=rng, settings=GeneticSettings(stats_init="equal"))
    assert all(np.allclose(b.stats, st.DEFAULT) for b in equal.brains)


def test_stats_are_saved_and_old_files_load_as_classic(tmp_path):
    brain = Brain([8, 4, 2], stats=[40, 10, 10, 30, 10])
    brain.save(tmp_path / "b.npz")
    assert np.allclose(Brain.load(tmp_path / "b.npz").stats, [40, 10, 10, 30, 10])
    old = {f"w{i}": w for i, w in enumerate(brain.weights)} | {f"b{i}": b for i, b in enumerate(brain.biases)}
    np.savez(tmp_path / "old.npz", layers=np.array(brain.layers), **old)   # formato viejo, sin stats
    assert np.allclose(Brain.load(tmp_path / "old.npz").stats, st.DEFAULT)


def test_faster_car_really_goes_faster():
    track = load_tracks("train")[0]
    sim = Simulation(track, [Brain(stats=[20] * 5), Brain(stats=[60, 20, 0, 20, 0])])
    top = np.zeros(2)
    for _ in range(120):
        sim.step(controls=(0.0, 1.0))                      # acelerador a fondo, sin girar
        top = np.maximum(top, sim.cars.speed)
    assert sim.cars.max_speed[1] > sim.cars.max_speed[0]
    assert top[1] > top[0]                                 # y de verdad llega más rápido

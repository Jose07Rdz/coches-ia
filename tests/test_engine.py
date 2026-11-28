import time

import pytest

import config


@pytest.fixture
def engine(tmp_path, monkeypatch):
    # Todo lo que se guarde va a una carpeta temporal, no a tus saves/
    monkeypatch.setattr(config, "SAVES_DIR", tmp_path)
    monkeypatch.setattr(config, "CHAMPIONS_DIR", tmp_path / "champions")
    monkeypatch.setattr(config, "HISTORY_FILE", tmp_path / "history.csv")
    monkeypatch.setattr(config, "AUTOSAVE_GENS", 3)
    from src.engine import Engine
    e = Engine()
    e.set_settings({"population": 10})
    e.set_speed(1000)
    return e


def wait_until(cond, timeout=60):
    t0 = time.time()
    while not cond():
        assert time.time() - t0 < timeout, "tardó demasiado"
        time.sleep(0.05)


def test_finish_training_saves_champions_and_goes_idle(engine):
    assert engine.champions_gen is None
    engine.start_training(["train/monza", "train/spa"])
    wait_until(lambda: engine.trainer and engine.trainer.generation >= 3)
    engine.finish_training()
    wait_until(lambda: engine.busy is None and engine.mode == "idle")
    assert engine.trainer is None
    assert engine.champions_gen is not None and engine.champions_gen >= 3
    assert len(list(config.CHAMPIONS_DIR.glob("champion_*.npz"))) == 5
    assert engine.history()            # el historial sigue visible tras terminar
    snap = engine.snapshot()
    assert snap["training"] is None and snap["champions_gen"] == engine.champions_gen


def test_autosave_every_n_generations(engine):
    engine.start_training(["train/monza"])
    wait_until(lambda: engine.champions_gen is not None)   # se guardó solo en la gen 3
    assert engine.mode == "train"                          # sin detener el entrenamiento
    assert engine.results["auto"] is True
    engine.stop()
    wait_until(lambda: engine.mode == "idle" and engine.busy is None)


def test_finish_during_autosave_waits_its_turn(engine):
    engine.start_training(["train/monza"])
    wait_until(lambda: engine.busy is not None)       # empezó el autoguardado de la gen 3
    engine.finish_training()                          # no debe dar error: espera su turno
    engine.finish_training()                          # doble clic: se ignora
    wait_until(lambda: engine.mode == "idle" and engine.busy is None)
    assert engine.trainer is None and engine._queue == []


def test_watch_during_training_finishes_it_first(engine):
    engine.start_training(["train/monza"])
    wait_until(lambda: engine.trainer and engine.trainer.generation >= 2)
    engine.watch("test/bahrain")
    wait_until(lambda: engine.mode == "watch" and engine.busy is None)
    assert engine.trainer is None and len(engine.watch_names) == 5

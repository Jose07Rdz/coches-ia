import numpy as np

from src.brain import Brain
from src.geometry import ray_distances, segments_cross_any, segments_cross_pairwise
from src.track import Track


def test_ray_hits_wall_in_front():
    # Pared vertical en x=10, rayo desde el origen hacia la derecha
    d = ray_distances(np.array([[0.0, 0.0]]), np.array([[1.0, 0.0]]),
                      np.array([[10.0, -5.0]]), np.array([[10.0, 5.0]]), max_len=100)
    assert np.isclose(d[0], 10)


def test_ray_ignores_wall_behind_and_caps_length():
    d = ray_distances(np.array([[0.0, 0.0], [0.0, 0.0]]), np.array([[-1.0, 0.0], [0.0, 1.0]]),
                      np.array([[10.0, -5.0]]), np.array([[10.0, 5.0]]), max_len=50)
    assert np.allclose(d, [50, 50])


def test_ray_picks_nearest_wall():
    a = np.array([[10.0, -5.0], [4.0, -5.0]])
    b = np.array([[10.0, 5.0], [4.0, 5.0]])
    d = ray_distances(np.array([[0.0, 0.0]]), np.array([[1.0, 0.0]]), a, b, max_len=100)
    assert np.isclose(d[0], 4)


def test_segments_cross():
    walls_a, walls_b = np.array([[0.0, -1.0]]), np.array([[0.0, 1.0]])
    p1 = np.array([[-1.0, 0.0], [1.0, 0.0]])
    p2 = np.array([[1.0, 0.0], [2.0, 0.0]])
    assert segments_cross_any(p1, p2, walls_a, walls_b).tolist() == [True, False]
    assert segments_cross_pairwise(p1, p2, np.repeat(walls_a, 2, 0), np.repeat(walls_b, 2, 0)).tolist() == [True, False]


def test_brain_output_shape_and_range():
    brain = Brain([8, 12, 8, 2])
    out = brain.forward(np.ones(8))
    assert out.shape == (2,)
    assert np.all(np.abs(out) <= 1)


def test_mutation_changes_copy_not_original(tmp_path):
    brain = Brain([8, 4, 2])
    before = brain.weights[0].copy()
    child = brain.mutate(rate=1.0, strength=1.0)
    assert np.array_equal(brain.weights[0], before)
    assert not np.array_equal(child.weights[0], before)
    path = tmp_path / "b.npz"
    child.save(path)
    loaded = Brain.load(path)
    assert np.array_equal(loaded.weights[0], child.weights[0])


def test_track_start_is_clear_of_walls():
    track = Track()
    d = ray_distances(track.start_pos[None, :], np.array([[np.cos(track.start_angle + np.pi / 2),
                                                              np.sin(track.start_angle + np.pi / 2)]]),
                      track.wall_a, track.wall_b, max_len=1000)
    assert np.isclose(d[0], track.width / 2, atol=1)

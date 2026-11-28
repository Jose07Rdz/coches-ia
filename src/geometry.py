"""Geometría vectorizada con numpy.

Todo funciona con arrays para calcular muchos coches/rayos a la vez (mucho más rápido
que hacer bucles en Python).

Idea base: un punto sobre un rayo es  O + t·D  y un punto sobre un segmento es  A + u·E.
Resolviendo O + t·D = A + u·E con productos cruz obtenemos t y u:
  - el rayo toca el segmento si t >= 0 y 0 <= u <= 1
  - t es la distancia (si D tiene largo 1)
"""
import numpy as np


def _cross(a, b):
    """Producto cruz 2D (un número) para arrays de forma (..., 2)."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _solve(O, D, A, E):
    """Devuelve (t, u, denom) para O + t·D = A + u·E (con broadcasting)."""
    denom = _cross(D, E)
    AO = A - O
    with np.errstate(divide="ignore", invalid="ignore"):
        t = _cross(AO, E) / denom
        u = _cross(AO, D) / denom
    return t, u, denom


def ray_distances(origins, dirs, seg_a, seg_b, max_len):
    """Distancia de cada rayo al segmento más cercano.

    origins, dirs: (M, 2)  — dirs deben ser vectores unitarios
    seg_a, seg_b:  (S, 2)  — extremos de los segmentos (paredes)
    Devuelve (M,) con la distancia, limitada a max_len.
    """
    t, u, denom = _solve(
        origins[:, None, :], dirs[:, None, :],
        seg_a[None, :, :], (seg_b - seg_a)[None, :, :],
    )
    hit = (denom != 0) & (t >= 0) & (u >= 0) & (u <= 1)
    t = np.where(hit, t, np.inf)
    return np.minimum(t.min(axis=1), max_len)


def segments_cross_matrix(p1, p2, seg_a, seg_b):
    """Matriz (M, S) bool: ¿el segmento i (p1->p2) cruza al segmento j (seg_a->seg_b)?"""
    t, u, denom = _solve(
        p1[:, None, :], (p2 - p1)[:, None, :],
        seg_a[None, :, :], (seg_b - seg_a)[None, :, :],
    )
    return (denom != 0) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)


def segments_cross_any(p1, p2, seg_a, seg_b):
    """¿Cada segmento p1->p2 cruza ALGUNO de los segmentos seg_a->seg_b?

    p1, p2: (M, 2); seg_a, seg_b: (S, 2). Devuelve (M,) bool.
    """
    return segments_cross_matrix(p1, p2, seg_a, seg_b).any(axis=1)


def ray_distances_local(origins, dirs, seg_a, seg_b, max_len):
    """Como ray_distances, pero cada coche tiene SUS propias paredes cercanas.

    origins, dirs: (k, r, 2)   — k coches, r rayos cada uno
    seg_a, seg_b:  (k, s, 2)   — s segmentos de pared para cada coche
    max_len:       (k, r)
    Devuelve (k, r).
    """
    t, u, denom = _solve(
        origins[:, :, None, :], dirs[:, :, None, :],
        seg_a[:, None, :, :], (seg_b - seg_a)[:, None, :, :],
    )
    hit = (denom != 0) & (t >= 0) & (u >= 0) & (u <= 1)
    t = np.where(hit, t, np.inf)
    return np.minimum(t.min(axis=2), max_len)


def segments_cross_any_local(p1, p2, seg_a, seg_b):
    """¿El segmento m de cada coche cruza alguna de SUS paredes? p: (k, m, 2), seg: (k, s, 2) -> (k, m)."""
    t, u, denom = _solve(
        p1[:, :, None, :], (p2 - p1)[:, :, None, :],
        seg_a[:, None, :, :], (seg_b - seg_a)[:, None, :, :],
    )
    hit = (denom != 0) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    return hit.any(axis=2)


def segments_cross_pairwise(p1, p2, a, b):
    """¿El segmento i (p1->p2) cruza el segmento i (a->b)? Todos (M, 2). Devuelve (M,) bool."""
    t, u, denom = _solve(p1, p2 - p1, a, b - a)
    return (denom != 0) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)

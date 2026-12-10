import numpy as np

from fullprint import printfile


def _square_mesh(n=4):
    g = np.linspace(0, 100, n + 1)
    photo = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    tris = []
    for r in range(n):
        for c in range(n):
            a = r * (n + 1) + c
            tris += [[a, a + 1, a + n + 2], [a, a + n + 2, a + n + 1]]
    return photo, np.array(tris)


def test_squashed_tris_flags_flat_and_flipped():
    photo, tris = _square_mesh()
    T = photo * 20.0  # the fit: a plain scale, nothing squashed
    assert not printfile.squashed_tris(T, photo, tris).any()
    # a hem corner pinned onto one template point: the corner vertex's triangles collapse
    T2 = T.copy()
    T2[24] = T2[18]
    bad = printfile.squashed_tris(T2, photo, tris)
    assert bad.any() and bad.sum() <= 4
    # a vertex pulled across its neighbours flips a triangle
    T3 = T.copy()
    T3[12] = T[18] + (T[18] - T[12])
    assert printfile.squashed_tris(T3, photo, tris).any()

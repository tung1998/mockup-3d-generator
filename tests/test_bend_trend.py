"""grid_labels mode=bend left out the reference's overall shift always (the image model does not keep the garment's
geometry). On a hoodie front the reference is right where the machine is off: it hides the neckline inside the hood
and its rows sit ~33 px above the machine's, which pins the neck on the hood's edge (gen0023, the person 2026-12-08:
"ảnh codex generate vẫn ổn"). keep_trend takes that shift; by default it is still left out."""
import numpy as np

from fullprint import printfile


class _Mesh:
    def __init__(self, n=21, size=400.0):
        g = np.linspace(0, size, n)
        X, Y = np.meshgrid(g, g)
        self._v = np.c_[X.ravel(), Y.ravel()]
        t = []
        for r in range(n - 1):
            for c in range(n - 1):
                a = r * n + c
                t += [[a, a + 1, a + n + 1], [a, a + n + 1, a + n]]
        self._t = np.array(t)

    def verts(self):
        return self._v

    def tris(self):
        return self._t


def _labels(shift):
    pts = [(x, y) for x in (120.0, 200.0, 280.0) for y in (120.0, 200.0, 280.0)]
    return [[[x, y], [x + shift[0], y + shift[1]]] for x, y in pts]


def test_overall_shift_left_out_by_default():
    m = _Mesh()
    T = m.verts().copy()
    out = printfile.bend_fit(T, m, _labels((0, -20)))
    c = 10 * 21 + 10  # the middle vertex
    assert np.abs(out[c] - T[c]).max() < 2


def test_keep_trend_takes_the_shift():
    m = _Mesh()
    T = m.verts().copy()
    out = printfile.bend_fit(T, m, _labels((0, -20)), keep_trend=True)
    c = 10 * 21 + 10
    # the photo point (200, 200) now shows the template point the label read 20 px higher sits on: T + 20 down
    assert out[c, 1] - T[c, 1] > 12


def test_bend_parts_reads_both_forms():
    assert printfile._bend_parts([[1, 2]]) == ([[1, 2]], False)
    assert printfile._bend_parts({"points": [[1, 2]], "keep_trend": True}) == ([[1, 2]], True)

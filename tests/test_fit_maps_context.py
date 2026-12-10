from fullprint import printfile
from fullprint.template import Layer, TriMesh


def _layer(piece):
    pts = [[0, 0], [10, 0], [10, 10], [0, 10]]
    mesh = TriMesh(base=pts, points=pts, rest=pts, triangles=[(0, 1, 2), (0, 2, 3)], boundary=[0, 1, 2, 3])
    return Layer(piece=piece, mesh=mesh)


def test_a_sleeve_fitted_alone_takes_the_back_half_on_a_back_view(monkeypatch):
    seen = {}
    monkeypatch.setattr(printfile, "harmonic_map", lambda *a, vis=None, **k: seen.setdefault("vis", vis) and None)
    monkeypatch.setattr(printfile, "fit_map", lambda *a, vis=None, **k: seen.setdefault("vis", vis) and None)
    spec = {"pieces": {"lsleeve": {"polygon": [[0, 0], [1, 0], [1, 1]]}}}
    sleeve, back = _layer("L"), _layer("B")
    printfile.fit_maps(spec, [sleeve], {"L": [0, 0, 10, 10]}, context=[back, sleeve])
    assert seen["vis"] == printfile.sleeve_span("L", printfile.SLEEVE_TURNS["back"])

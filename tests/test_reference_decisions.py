import json
from types import SimpleNamespace

import numpy as np
import pytest

from fullprint import checks
from fullprint.service import AopError, Service


def _svc(tmp_path, pieces=("F", "L", "R", "collar")):
    svc = Service(tmp_path)
    d = tmp_path / "t"
    d.mkdir()
    t = SimpleNamespace(printKind="tee", layers=[SimpleNamespace(piece=p, printable=True) for p in pieces])
    svc._load = lambda tid: (t, d)
    svc.publish = lambda *a, **k: None
    return svc, d


def test_every_fit_piece_needs_a_reference_decision(tmp_path):
    svc, d = _svc(tmp_path)
    assert {p: v["state"] for p, v in svc.reference_decisions("t").items()} == \
        {"F": "missing", "L": "missing", "R": "missing"}  # the collar is no fit piece
    (d / Service.BEND_FILE).write_text(json.dumps({"F": {"kind": "tee", "labels": [{"label": "F54", "x": 1, "y": 2}]}}))
    svc.grid_reference_skip("t", "L", "Codex drew 4 sleeve rows, the template has 2")
    st = svc.reference_decisions("t")
    assert st["F"] == {"state": "bend", "labels": 1}
    assert st["L"]["state"] == "skip" and "4 sleeve rows" in st["L"]["reason"]
    assert st["R"]["state"] == "missing"


def test_a_skip_needs_a_reason_and_drops_the_bend(tmp_path):
    svc, d = _svc(tmp_path)
    with pytest.raises(AopError):
        svc.grid_reference_skip("t", "F", "bad")
    with pytest.raises(AopError):
        svc.grid_reference_skip("t", "collar", "Codex drew the collar wrong")
    (d / Service.BEND_FILE).write_text(json.dumps({"F": {"kind": "tee", "labels": [{"label": "F54", "x": 1, "y": 2}]}}))
    svc.grid_reference_skip("t", "F", "the bend squeezed 6.7k px of the print")
    f = json.loads((d / Service.BEND_FILE).read_text())["F"]
    assert f["labels"] == [] and f["history"] == [[{"label": "F54", "x": 1, "y": 2}]]


def test_bunched_lattice_nodes_are_counted_and_fail_the_piece():
    g = np.stack(np.meshgrid(np.arange(5) * 20.0, np.arange(4) * 20.0), -1).reshape(-1, 2)
    assert checks.bunched_nodes(g, 4, 3) == 0
    fan = g.reshape(4, 5, 2).copy()
    fan[:, -1] = [80.0, 60.0]  # the right column on one corner px (gen0011 F)
    assert checks.bunched_nodes(fan.reshape(-1, 2), 4, 3) == 4
    c = {"coverage": 1.0, "print": {"piece_px": 1000, "flip_px": 0, "tear_px": 0}, "bunched": 4}
    s = checks.score_grid(c)
    assert not s["ok"] and s["score"] < 100
    assert checks.score_grid({**c, "bunched": 0})["ok"]

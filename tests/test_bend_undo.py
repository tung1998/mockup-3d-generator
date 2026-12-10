import json

from fullprint.service import Service


def _svc(tmp_path):
    svc = Service(tmp_path)
    d = tmp_path / "t"
    d.mkdir()
    svc._load = lambda tid: (None, d)
    svc.publish = lambda *a, **k: None
    svc.grid_check = lambda tid, piece: {"piece": piece}
    svc._grid_history = lambda tid, piece: d / f"hist-{piece}.json"
    return svc, d


def test_grid_undo_takes_back_a_bend_when_no_lattice_was_saved(tmp_path):
    svc, d = _svc(tmp_path)
    old = [{"label": "F54", "x": 1, "y": 2}]
    new = [{"label": "F66", "x": 3, "y": 4}]
    (d / Service.BEND_FILE).write_text(json.dumps({"F": {"kind": "sweat", "labels": new, "history": [old]}}))
    svc.grid_undo("t", "F")
    assert json.loads((d / Service.BEND_FILE).read_text())["F"]["labels"] == old
    svc.grid_undo("t", "F")
    assert json.loads((d / Service.BEND_FILE).read_text())["F"]["labels"] == []


def test_grid_reset_drops_the_bend_and_undo_brings_it_back(tmp_path):
    svc, d = _svc(tmp_path)
    svc.print_grid = lambda tid, piece: {"saved": False}
    svc.set_print_grid = lambda tid, piece, body: {"reset": True}
    labels = [{"label": "F54", "x": 1, "y": 2}]
    (d / Service.BEND_FILE).write_text(json.dumps({"F": {"kind": "sweat", "labels": labels, "history": []}}))
    svc.grid_reset("t", "F")
    assert json.loads((d / Service.BEND_FILE).read_text())["F"]["labels"] == []
    svc.grid_undo("t", "F")
    assert json.loads((d / Service.BEND_FILE).read_text())["F"]["labels"] == labels

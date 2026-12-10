"""grid_labels mode=bend over a saved lattice (round 31): the old code dropped the lattice with grid_reset AFTER writing
the new labels, which cleared them too, and kept a bend worse than the lattice it replaced, so the agent redid
grid_auto and its edits. Now the lattice goes first, the labels stay, and a worse bend puts both back."""
import json
from types import SimpleNamespace

from fullprint import checks, gridref
from fullprint.service import Service

LAT = {"cols": 2, "rows": 2, "points": [[0, 0], [1, 0], [0, 1], [1, 1]], "saved": True}
LABELS = [{"label": f"F{n}", "x": n, "y": n} for n in (54, 55, 56)]


def _svc(tmp_path, monkeypatch, bent_score):
    svc = Service(tmp_path)
    d = tmp_path / "t"
    d.mkdir()
    state = {"grid": dict(LAT)}
    layer = SimpleNamespace(piece="F", printable=True)
    svc._load = lambda tid: (SimpleNamespace(layers=[layer], printKind="tee"), d)
    svc.publish = lambda *a, **k: None
    svc.print_template = lambda kind: {}
    svc._grid_history = lambda tid, piece: d / f"hist-{piece}.json"
    svc.print_grid = lambda tid, piece, *a: dict(state["grid"]) if state["grid"] else {"saved": False}

    def set_grid(tid, piece, body):
        state["grid"] = None if body.get("reset") else dict(body)
        return {}
    svc.set_print_grid = set_grid

    def check(tid, piece):
        f = d / Service.BEND_FILE
        bent = (json.loads(f.read_text()).get("F") or {}).get("labels") if f.is_file() else None
        return {"score": 95 if state["grid"] else (bent_score if bent else 60)}
    svc.grid_check = check
    monkeypatch.setattr(checks, "score_grid", lambda c: {"score": c["score"]})
    monkeypatch.setattr(gridref, "label_point", lambda spec, label, piece: (0, 0))
    return svc, d, state


def test_a_bend_over_a_saved_lattice_keeps_its_labels(tmp_path, monkeypatch):
    svc, d, state = _svc(tmp_path, monkeypatch, bent_score=99)
    out = svc.grid_bend("t", "F", LABELS)
    assert not out.get("kept_previous")
    assert json.loads((d / Service.BEND_FILE).read_text())["F"]["labels"]  # the old code cleared them
    assert state["grid"] is None


def test_a_worse_bend_puts_the_saved_lattice_back(tmp_path, monkeypatch):
    svc, d, state = _svc(tmp_path, monkeypatch, bent_score=40)
    out = svc.grid_bend("t", "F", LABELS)
    assert out["kept_previous"] and out["tried_score"] == 40
    assert state["grid"] and state["grid"]["points"] == LAT["points"]
    assert not (json.loads((d / Service.BEND_FILE).read_text()).get("F") or {}).get("labels")

import json

import pytest

from fullprint import prompt_rules as pr


def test_rows_add_update_remove_and_reach_the_prompt(tmp_path):
    (tmp_path / pr.LEGACY_REF).write_text(json.dumps(["old lesson"]))
    assert pr.texts(tmp_path, "reference") == ["old lesson"]  # the old lessons file is taken in
    r = pr.add(tmp_path, "split", "Paint the side seam where the side panels meet.", note="dfe2")
    assert pr.add(tmp_path, "split", "Paint the side seam where the side panels meet.")["id"] == r["id"]
    assert pr.suffix(tmp_path, "split").endswith("- Paint the side seam where the side panels meet.")
    pr.update(tmp_path, r["id"], {"on": False})
    assert pr.suffix(tmp_path, "split") == ""
    pr.update(tmp_path, r["id"], {"on": True, "text": "New text"})
    assert pr.texts(tmp_path, "split") == ["New text"]
    pr.remove(tmp_path, r["id"])
    assert pr.texts(tmp_path, "split") == []
    with pytest.raises(pr.RuleError):
        pr.add(tmp_path, "nope", "x")
    assert pr.suffix(None, "white") == ""

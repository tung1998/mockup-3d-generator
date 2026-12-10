"""A generated mockup starts white: its photo (original.png / image.png) IS step 1's white.png (the person,
2026-12-10). Only an uploaded photo is normalised by step 1."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import mockup_round  # noqa: E402


class FakeCodex:
    def __init__(self, **_):
        pass

    def generate_image(self, prompt):
        assert "white" in prompt
        return Image.new("RGB", (40, 50), (250, 250, 250))

    def edit_image(self, *_a, **_k):  # a printed edit must not be asked for
        raise AssertionError("no printed edit for a generated photo")


def test_a_generated_photo_is_the_white_photo(tmp_path, monkeypatch):
    import fullprint.ai.codex as codex
    monkeypatch.setattr(codex, "CodexClient", FakeCodex)
    monkeypatch.setattr(mockup_round, "_white_ok", lambda tid: {"ok": True})
    out = mockup_round.generate_photo(tmp_path, 7)
    d = tmp_path / "templates" / out["id"]
    pics = [np.asarray(Image.open(d / n)) for n in ("original.png", "image.png", "white.png")]
    assert all((p == pics[0]).all() for p in pics)
    assert out["step1"]["white_is_original"]

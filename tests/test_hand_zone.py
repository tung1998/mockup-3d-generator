"""labels_apply keeps what was changed by hand since the last build (the person 2026-12-07: the agent put the cuff /
hem seam on its stitches, labels_apply's snap_all + even_bands moved it back every time)."""
import numpy as np
from PIL import Image

from fullprint import pixels


def test_no_build_no_zone(tmp_path):
    assert pixels.hand_zone(tmp_path, np.zeros((20, 20), np.int32)) is None


def test_hand_change_kept_with_a_small_margin(tmp_path):
    built = np.zeros((40, 40), np.uint8)
    built[10:30, 10:30] = 1
    Image.fromarray(built).save(tmp_path / pixels.BUILT)
    lab = built.astype(np.int32).copy()
    lab[20, 30:33] = 1  # the agent dragged the border 3 px out
    z = pixels.hand_zone(tmp_path, lab)
    assert z[20, 30:33].all() and z[20, 34] and not z[20, 36]
    assert not z[5, 5]
    harnessed = np.where(lab > 0, 2, 0)  # whatever the harness did
    out = np.where(z, lab, harnessed)
    assert (out[20, 30:33] == 1).all() and out[15, 15] == 2


def test_a_hand_edit_survives_a_second_apply(tmp_path, monkeypatch):
    """The build mark is what the harness alone makes: saved with the kept hand edit in it, the edit counted as
    "built" after one labels_apply and the next one snapped it back (agent_feedback a24e243110, gen0029)."""
    from fullprint import auto
    from fullprint.layers import NAMES
    f = NAMES.index("F") + 1
    lab = np.zeros((40, 40), np.int32)
    lab[10:30, 10:30] = f
    lab[20, 30:33] = f  # the agent's edit
    harnessed = lab.copy()
    harnessed[20, 30:33] = 0  # the harness would take it back
    monkeypatch.setattr(pixels, "harness", lambda lab_, rgb: harnessed.copy())

    class Svc:
        def _load(self, tid):
            return None, tmp_path
    a = auto.Auto.__new__(auto.Auto)
    a.svc = Svc()
    keep = np.zeros(lab.shape, bool)
    keep[20, 30:33] = True
    try:
        a.from_labels("x", lab, np.ones(lab.shape, np.float32), np.zeros(lab.shape + (3,), np.uint8),
                      publish=False, keep=keep)
    except Exception:  # noqa: BLE001 - only the two maps written first matter here
        pass
    saved = np.asarray(Image.open(tmp_path / "labels.png"))
    assert (saved[20, 30:33] == f).all()  # the edit kept this time
    built = np.asarray(Image.open(tmp_path / pixels.BUILT))
    z = pixels.hand_zone(tmp_path, saved.astype(np.int32))
    assert built[20, 31] == 0 and z is not None and z[20, 31]  # ... and the next apply keeps it again


def test_unchanged_map_has_no_zone(tmp_path):
    built = np.zeros((10, 10), np.uint8)
    Image.fromarray(built).save(tmp_path / pixels.BUILT)
    assert pixels.hand_zone(tmp_path, built.astype(np.int32)) is None

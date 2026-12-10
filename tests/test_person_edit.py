"""The person's own border (saved from the editor) is not judged by the placement checks (gen0043, 2026-12-10)."""
import numpy as np

from fullprint import pixels


def test_person_zone_follows_their_edit_and_ends_when_the_map_changes(tmp_path):
    before = np.zeros((40, 40), np.int32)
    before[:, :20] = 1
    after = before.copy()
    after[10:20, 20:24] = 1  # they moved the border 4 px right on rows 10-19
    pixels.mark_person(tmp_path, before, after)
    z = pixels.person_zone(tmp_path, after)
    assert z is not None and z[15, 22] and not z[35, 22]
    other = after.copy()
    other[10:20, 20:24] = 0  # something else moved it back: their edit no longer holds
    assert pixels.person_zone(tmp_path, other) is None


def test_no_edit_no_zone(tmp_path):
    lab = np.ones((10, 10), np.int32)
    pixels.mark_person(tmp_path, lab, lab)
    assert pixels.person_zone(tmp_path, lab) is None
    assert "off_seam" in pixels.PERSON_KINDS and "skin_in" not in pixels.PERSON_KINDS

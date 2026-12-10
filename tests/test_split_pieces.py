"""Step 2 scored per piece (the person: "đánh giá điểm cho việc tách mảnh từng mảnh"): a small piece wrong all round
hid in the whole garment's 1% budget, and only the k worst boxes were counted."""
import numpy as np

from fullprint import checks
from fullprint.layers import NAMES


def _labels():
    lab = np.zeros((400, 400), np.uint8)
    lab[20:380, 20:300] = NAMES.index("F") + 1
    lab[300:340, 300:360] = NAMES.index("cuff") + 1  # 2400 px
    return lab


def test_a_cuff_wrong_all_round_fails_though_the_garment_passes():
    lab = _labels()
    bad = np.zeros(lab.shape, bool)
    bad[300:330, 300:302] = True  # 60 px along the cuff's border: 2.5% of the cuff, 0.06% of the garment
    c = checks.split_summary([], lab, {"off_edge": bad})
    assert c["pieces"]["cuff"]["flagged"] == 60
    s = checks.score_split(c, int((lab > 0).sum()))
    assert s["score"] >= 90  # the whole map alone passes
    assert s["pieces"]["cuff"]["score"] < 90 and not s["pieces"]["cuff"]["ok"]
    assert s["pieces"]["F"]["ok"]
    assert not s["ok"] and "cuff" in s["issues"][0]


def test_flagged_px_off_the_garment_belong_to_the_nearest_piece():
    lab = _labels()
    out = np.zeros(lab.shape, bool)
    out[341:343, 310:350] = True  # just under the cuff, off the garment
    c = checks.split_summary([], lab, {"cloth_out": out})
    assert c["pieces"]["cuff"]["flagged"] == 80 and c["pieces"]["F"]["flagged"] == 0


def test_every_flagged_px_counts_not_only_the_worst_boxes():
    lab = _labels()
    m = np.zeros(lab.shape, bool)
    m[20:380:20, 30:290:20] = True  # many scattered small faults
    c = checks.split_summary([], lab, {"nick": m})
    assert c["flagged_px"] == int(m.sum())

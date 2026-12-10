import numpy as np

from fullprint.checks import white_check, white_garment


def _photo():
    img = np.full((200, 200, 3), (200, 180, 150), np.uint8)  # beige wall
    img[40:160, 50:150] = (245, 245, 245)  # white tee
    img[160:200, 60:140] = (90, 120, 180)  # jeans
    img[10:40, 85:115] = (200, 150, 120)  # skin
    return img


def test_white_garment_takes_the_tee_not_the_skin_or_jeans():
    g = white_garment(_photo())
    assert g[100, 100] and not g[180, 100] and not g[20, 100]
    assert abs(int(g.sum()) - 120 * 100) < 600


def test_white_garment_counts_a_print_left_inside():
    img = _photo()
    img[80:110, 80:120] = (200, 30, 30)  # print left on the tee
    g = white_garment(img)
    assert g[95, 100]
    out = white_check(img, img)
    assert out["colour_left"] > 0.05


def test_changed_garment_takes_the_recoloured_shirt_on_a_light_backdrop():
    from fullprint.checks import changed_garment
    orig = np.full((200, 200, 3), 215, np.uint8)  # light grey backdrop
    orig[40:180, 50:150] = (160, 30, 30)  # red sweatshirt
    white = orig.copy()
    white[40:180, 50:150] = (225, 225, 225)  # white in shade: close to the backdrop
    white[90:110, 90:110] = (160, 30, 30)  # print left
    g = changed_garment(orig, white)
    assert g[100, 100] and g[170, 60] and not g[20, 20]
    assert white_check(orig, white)["colour_left"] > 0.01


def test_changed_garment_is_none_when_the_shirt_was_white():
    from fullprint.checks import changed_garment
    img = _photo()
    assert changed_garment(img, img) is None


def test_marks_count_thin_print_lines_not_soft_folds():
    img = np.full((300, 300, 3), (200, 180, 150), np.uint8)
    img[20:290, 30:270] = 240
    fold = img.copy()
    for x in range(100, 200):  # a soft wide fold shadow
        fold[60:260, x] = 240 - int(60 * np.exp(-((x - 150) / 18) ** 2))
    g = np.zeros((300, 300), bool)
    g[20:290, 30:270] = True
    assert white_check(fold, fold, g)["marks_left"] < 0.01
    lines = img.copy()
    for y in range(70, 250, 12):  # print left: thin dark lines
        lines[y:y + 2, 80:220] = 60
    assert white_check(lines, lines, g)["marks_left"] > 0.01

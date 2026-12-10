"""Mockup loop rounds (workflow `lap-mockup`).

  python scripts/mockup_round.py next [--root jobs/aop]   -> a NEW garment photo drawn by Codex (0đ), prints JSON
  python scripts/mockup_round.py next --copy              -> clean copy of the next sample photo instead
  python scripts/mockup_round.py done '<json>' | -       -> appends the round's result to the log, prints verdict

State: <root>/_rounds/state.json. The loop stops when <root>/_rounds/STOP exists.
A new photo is drawn white first, then printed by an edit of it (the white one becomes step 1's white.png
always: the agent never runs step 1 on a generated mockup). It varies garment kind, print, pose, view, background and model (seeded by the round, so a rerun
of the same round asks for the same picture); its id is gen<round, 4 digits><6 hex>.
A clean copy keeps only the photo (original.png, image.png, template.json without layers / seams / light);
its id is <first 4 chars of the source>c0de<round, 4 digits> so it shows in the app.
"""
from __future__ import annotations

import argparse
import json
import random
import urllib.request
import uuid
import shutil
import sys
import time
from pathlib import Path

from PIL import Image

SOURCES = ["69f8da3f904f", "cfe02355dcb4", "da6b54a67a4e", "dfe27ac5d768", "9129f3083542", "b9b86f833b35"]


KINDS = {
    "tee": "a short-sleeve crew-neck T-shirt",
    "sweat": "a long-sleeve crew-neck sweatshirt with ribbed collar, cuffs and hem band",
    "hoodie": "a pullover hoodie with hood, kangaroo pocket, ribbed cuffs and hem band",
}
PRINTS = ["tropical leaves and hibiscus flowers on navy", "green-brown woodland camouflage",
          "colourful geometric triangles", "pastel tie-dye swirl", "red and black buffalo plaid",
          "small white daisies on mustard yellow", "abstract paint splashes on white", "purple galaxy with stars",
          "black and white zebra stripes", "blue paisley", "orange and teal retro waves", "grey marble texture",
          "watercolour koi fish on light blue", "neon graffiti letters on black", "beige and brown leopard spots"]
VIEWS = ["seen straight from the front", "seen straight from the front", "seen from the front, body turned about "
         "20 degrees to one side", "seen from the back (we see the back of the garment and of the head)"]
POSES = ["arms hanging relaxed at the sides", "both hands on the hips", "one forearm crossing in front of the body",
         "one hand in a trouser pocket, the other arm hanging", "arms folded across the chest",
         "one hand touching the back of the neck", "hands in the hoodie's front pocket"]
BACKS = ["plain light grey studio backdrop", "white studio wall", "warm beige wall", "red brick wall",
         "city street, softly blurred", "green park, softly blurred", "dark charcoal studio backdrop"]
MODELS = ["an adult man with short dark hair", "an adult woman with long hair falling over one shoulder",
          "an adult woman with hair tied back", "an adult man with a beard", "an older adult man with grey hair",
          "an adult woman with curly shoulder-length hair"]
FRAMES = ["framed from the thighs up, the whole garment in the picture",
          "framed from the waist up, the garment's hem cut off by the bottom edge of the picture",
          "framed from the knees up"]


def photo_spec(rnd: int) -> dict:
    r = random.Random(rnd * 7919)
    kind = r.choice(list(KINDS))
    poses = [p for p in POSES if kind == "hoodie" or "hoodie" not in p]
    spec = {"kind": kind, "print": r.choice(PRINTS), "view": r.choice(VIEWS), "pose": r.choice(poses),
            "background": r.choice(BACKS), "model": r.choice(MODELS), "frame": r.choice(FRAMES)}
    if "back" in spec["view"]:
        spec["pose"] = "arms hanging relaxed at the sides"
    return spec


def white_prompt(s: dict) -> str:
    """The same scene with the garment in plain white fabric: drawn FIRST, the printed photo is an edit of it, so
    step 1's white photo comes with the mockup (no agent run for step 1)."""
    return (f"A realistic e-commerce product photo, portrait 4:5. {s['model'].capitalize()} wears "
            f"{KINDS[s['kind']]} made of plain matte white cotton, no print, no logo, no colour: every panel "
            f"(body, sleeves{', hood' if s['kind'] == 'hoodie' else ''}) is white, the sewn seams (shoulders, "
            f"armholes, side seams{', cuffs and hem band' if s['kind'] != 'tee' else ''}) show as thin stitched "
            f"lines. The person is {s['view']}, {s['pose']}, {s['frame']}. Background: {s['background']}. Natural "
            "soft light with real fabric folds and shadows, sharp focus, no text, no watermark, no other people.")


def print_prompt(s: dict) -> str:
    """Edit of the white photo: the print goes on, nothing else moves."""
    return (f"Edit this photo: the white {s['kind']} becomes a cut-and-sew all-over print, every panel (body, "
            f"sleeves{', hood' if s['kind'] == 'hoodie' else ''}) printed edge to edge with {s['print']}; the print "
            "breaks at the sewn seams like a real sewn garment and follows every fold, with the same light and "
            "shadows. Keep EVERYTHING else exactly as it is: the person, pose, hands, hair, garment outline and "
            "size, seams, folds, background, framing and picture size. No text, no logo, no watermark.")


def line_up(photo: Image.Image, white: Image.Image) -> tuple[bool, Image.Image | None, dict]:
    """The white photo moved onto the printed one with step 1's own check (normalize.align, then its fallbacks)."""
    import cv2
    import numpy as np
    from fullprint.steps.normalize import FALLBACKS, align
    white = white.convert("RGB").resize(photo.size, Image.LANCZOS)
    ok, warp, info = align(photo, white)
    for fallback in FALLBACKS:
        if ok:
            break
        ok, warp, more = fallback(photo, white)
        info = {**info, **{f"fallback_{k}": v for k, v in more.items()}}
    if not ok:
        return False, None, info
    moved = cv2.warpAffine(np.asarray(white), warp, photo.size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
    return True, Image.fromarray(moved), info


def _white_ok(tid: str) -> dict:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:8090/templates/{tid}/scores/white", timeout=120) as f:
            j = json.loads(f.read())
        return {"ok": bool(j.get("ok")), "score": j.get("score")}
    except Exception as exc:  # noqa: BLE001 - server down: let the agent run step 1
        return {"ok": False, "error": str(exc)[:120]}


def generate_photo(root: Path, rnd: int) -> dict:
    """Codex (0đ, never a paid image provider) draws the white garment first, then prints on it: the printed photo
    is the mockup (original.png), the white one is step 1's white.png (save_white), always."""
    from fullprint.ai.codex import CodexClient
    spec = photo_spec(rnd)
    client = CodexClient(cache_dir=Path(".cache/codex"))
    white = client.generate_image(white_prompt(spec)).convert("RGB")
    img = client.edit_image(white, print_prompt(spec)).convert("RGB")
    new_id = f"gen{rnd:04d}{uuid.uuid4().hex[:6]}"
    d = root / "templates" / new_id
    d.mkdir(parents=True)
    img.save(d / "original.png")
    img.save(d / "image.png")
    name = f"[Lặp {rnd}] Ảnh mới: {spec['kind']}, {spec['print']}, {spec['view'].split(',')[0]}"
    (d / "template.json").write_text(json.dumps(
        {"id": new_id, "name": name, "image": "image.png", "unit": "cm", "pxPerUnit": 14.5, "layers": [],
         "seams": [], "printKind": spec["kind"]}, ensure_ascii=False))
    (d / "photo_spec.json").write_text(json.dumps(
        {**spec, "white_prompt": white_prompt(spec), "prompt": print_prompt(spec)}, ensure_ascii=False))
    white.save(d / "white_drawn.png")  # as drawn, before lining up (to look at when step 1 is not skipped)
    step1 = save_white(d, img, white)
    step1.update(_white_ok(new_id))  # reported only: the white photo is never dropped nor drawn again
    return {"id": new_id, "name": name, "spec": spec, "size": list(img.size), "white_ready": True, "step1": step1}


def save_white(d: Path, img: Image.Image, white: Image.Image) -> dict:
    """The white photo Codex drew first IS step 1's white.png (the person's rule, 2026-12-09: no step 1 for a
    generated mockup): lined up onto the printed edit when step 1's own check can, else as drawn at its size."""
    ok, moved, info = line_up(img, white)
    (moved if ok else white.convert("RGB").resize(img.size, Image.LANCZOS)).save(d / "white.png")
    return {"lined_up": ok, "align": {k: v for k, v in info.items() if isinstance(v, (int, float, bool))}}


def _scores(tid: str) -> dict:
    out = {}
    for step in ("white", "split", "fit"):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:8090/templates/{tid}/scores/{step}", timeout=60) as f:
                j = json.loads(f.read())
            out[step] = j.get("score")
            if j.get("pieces"):
                out[step] = {"all": j.get("score"), **{k: v.get("score") for k, v in j["pieces"].items()}}
        except Exception as exc:  # noqa: BLE001 - a step not done yet
            out[step] = f"n/a ({str(exc)[:60]})"
    return out


def _state(root: Path) -> dict:
    p = root / "_rounds" / "state.json"
    if p.exists():
        return json.loads(p.read_text())
    return {"round": 2, "next": 0, "log": []}


def _save(root: Path, st: dict) -> None:
    p = root / "_rounds" / "state.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(st, ensure_ascii=False, indent=1))


def clean_copy(root: Path, src: str, new_id: str, name: str) -> Path:
    s, d = root / "templates" / src, root / "templates" / new_id
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    shutil.copy(s / "original.png", d / "original.png")
    shutil.copy(s / "original.png", d / "image.png")
    t = json.loads((s / "template.json").read_text())
    t.update(id=new_id, name=name, layers=[], seams=[])
    for k in ("shading", "highlight", "colorRegionMask"):
        t.pop(k, None)
    (d / "template.json").write_text(json.dumps(t, ensure_ascii=False))
    return d


def cmd_next(root: Path, copy: bool = False) -> dict:
    st = _state(root)
    st["round"] += 1
    if not copy:
        made = generate_photo(root, st["round"])
        st["id"] = made["id"]
        _save(root, st)
        return {"round": st["round"], "new_photo": True, **made, "previous": st["log"][-3:]}
    src = SOURCES[st["next"] % len(SOURCES)]
    st["next"] += 1
    src_name = json.loads((root / "templates" / src / "template.json").read_text()).get("name", src)
    new_id = f"{src[:4]}c0de{st['round']:04d}"
    name = f"[Lặp {st['round']}] {src_name} (chạy lại từ đầu)"
    clean_copy(root, src, new_id, name)
    st["id"] = new_id
    _save(root, st)
    return {"round": st["round"], "source": src, "id": new_id, "name": name,
            "previous": st["log"][-3:]}


def cmd_done(root: Path, result: str) -> dict:
    st = _state(root)
    try:
        r = json.loads(result)
    except ValueError:
        r = {"text": result[-2000:]} if result.strip() and "{{" not in result else {}
    tid = st.get("id")
    st["log"].append({"round": st["round"], "at": time.strftime("%Y-%m-%d %H:%M"), "id": tid,
                      "scores": _scores(tid) if tid else None, **r})
    _save(root, st)
    stop = (root / "_rounds" / "STOP").exists()
    return {"verdict": "stop" if stop else "continue", "round": st["round"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["next", "done"])
    ap.add_argument("result", nargs="?", default="")
    ap.add_argument("--root", default="jobs/aop")
    ap.add_argument("--copy", action="store_true", help="copy a sample photo instead of drawing a new one")
    a = ap.parse_args()
    root = Path(a.root)
    res = sys.stdin.read() if a.result == "-" else a.result
    out = cmd_next(root, a.copy) if a.cmd == "next" else cmd_done(root, res)
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main())

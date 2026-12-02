"""The AOP layer-split optimisation loop: the automatic build against hand-checked panel maps (gold), round after
round, for the office workflow `toi-uu-tach-lop`. Run from the project root.

    .venv/bin/python scripts/aop_loop.py gold SRC_ROOT [ids...]   save SRC_ROOT/templates/<id> (labels.png checked by
                                                                 hand + original / white / template) as gold
    .venv/bin/python scripts/aop_loop.py run [--max-rounds 10]     one round: rebuild every gold photo with the
                                                                 current code, compare, write the round's images, print
                                                                 JSON {round, templates, mean, best, verdict}
    .venv/bin/python scripts/aop_loop.py try '{"repaint_borders": 24}' [ids...]   trial options vs gold, no round

The build is the real one (fullprint/auto.py run_paint with its defaults): the image model's white photo is
taken from gold (white.png: no new call); its panel map is the Codex call on the original, answered from Codex's
cache unless the prompt changed (then a real call, 0đ on Codex, ~45 s).

Against gold, per photo:
- errors     px whose panel differs from gold AND lie more than 2 px from gold's nearest border (a border off by
             1-2 px is not counted: that is the photo's own blended edge). The target is 0.
- missed / extra  garment px gold has and the build lacks / the build has and gold lacks (beyond 2 px)
- wrong_panel     garment in both, other panel (beyond 2 px)
- bf2        boundary F-score at 2 px (1 = every border where gold has it)
- iou        garment IoU
Images in jobs/aop/_loop/round-NN/: <id>-errors.png (the photo, errors red = extra / yellow = missed /
magenta = wrong panel, gold borders white) and <id>-worst.png (the 6 worst spots, 4x).
State (rounds, best) in jobs/aop/_loop/state.json."""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path("jobs/aop")
GOLD = ROOT / "_gold"
LOOP = ROOT / "_loop"
# build options a round measures on top of auto.AUTO_OPTS (a direction under trial, not yet the default); delete
# the file or empty it ({}) to measure the defaults
TRIAL = Path(__file__).with_name("aop_loop_trial.json")
FILES = ("labels.png", "original.png", "white.png", "image.png", "template.json")


def borders(lab: np.ndarray) -> np.ndarray:
    b = np.zeros(lab.shape, bool)
    b[:, :-1] |= lab[:, :-1] != lab[:, 1:]
    b[:, 1:] |= lab[:, :-1] != lab[:, 1:]
    b[:-1] |= lab[:-1] != lab[1:]
    b[1:] |= lab[:-1] != lab[1:]
    return b


def compare(lab: np.ndarray, gold: np.ndarray, tol: float = 2.0) -> tuple[dict, dict]:
    gb, ab = borders(gold), borders(lab)
    dg = cv2.distanceTransform((~gb).astype(np.uint8), cv2.DIST_L2, 3)
    da = cv2.distanceTransform((~ab).astype(np.uint8), cv2.DIST_L2, 3)
    far = dg > tol
    diff = (lab != gold) & far
    extra = diff & (lab > 0) & (gold == 0)
    missed = diff & (lab == 0) & (gold > 0)
    wrong = diff & (lab > 0) & (gold > 0)
    prec = float((dg[ab] <= tol).mean()) if ab.any() else 0.0
    rec = float((da[gb] <= tol).mean()) if gb.any() else 0.0
    g, a = gold > 0, lab > 0
    # what a person sees first, whatever gold says: staircases / spurs on any border (px off the label's own
    # smoothed shape) and specks (parts of a panel under 40 px) - the tile repaint lowered `errors` while making
    # the borders visibly jagged (rejected 2026-12-01)
    jag = np.zeros(lab.shape, bool)
    specks = 0
    for v in np.unique(lab):
        mv = (lab == v).astype(np.uint8)
        if mv.sum() < 50:
            continue
        sm = cv2.GaussianBlur(mv.astype(np.float32), (0, 0), 1.5) > 0.5
        jag |= sm ^ (mv > 0)
        n, _, st, _ = cv2.connectedComponentsWithStats(mv, connectivity=8)
        specks += int(st[1:, cv2.CC_STAT_AREA][st[1:, cv2.CC_STAT_AREA] < 40].sum()) if n > 2 else 0
    gold_jag = np.zeros(lab.shape, bool)
    for v in np.unique(gold):
        mv = (gold == v).astype(np.uint8)
        if mv.sum() >= 50:
            gold_jag |= (cv2.GaussianBlur(mv.astype(np.float32), (0, 0), 1.5) > 0.5) ^ (mv > 0)
    jagged = max(0, int(jag.sum()) - int(gold_jag.sum()))  # beyond what the hand-checked map has
    m = {"errors": int(diff.sum()) + jagged + specks, "border_errors": int(diff.sum()), "jagged": jagged,
         "specks": specks, "extra": int(extra.sum()), "missed": int(missed.sum()),
         "wrong_panel": int(wrong.sum()), "bf2": round(2 * prec * rec / max(prec + rec, 1e-9), 4),
         "iou": round(float((g & a).sum() / max((g | a).sum(), 1)), 5),
         "errors_pct_of_garment": round(100 * float(diff.sum()) / max(int(g.sum()), 1), 4)}
    return m, {"extra": extra, "missed": missed, "wrong": wrong, "gold_border": gb}


def error_images(photo: np.ndarray, maps: dict, out: Path, tid: str) -> None:
    img = photo.copy()
    img[maps["gold_border"]] = (255, 255, 255)
    for k, c in (("extra", (255, 0, 0)), ("missed", (255, 220, 0)), ("wrong", (255, 0, 255))):
        img[maps[k]] = c
    Image.fromarray(img).save(out / f"{tid}-errors.png")
    acc = (maps["extra"] | maps["missed"] | maps["wrong"]).astype(np.float32)
    half = 48
    score = cv2.boxFilter(acc, -1, (2 * half, 2 * half), normalize=False)
    h, w = acc.shape
    tiles = []
    for _ in range(6):
        y, x = (int(v) for v in np.unravel_index(int(np.argmax(score)), score.shape))
        if score[y, x] < 3:
            break
        box = (max(0, x - half), max(0, y - half), min(w, x + half), min(h, y + half))
        score[max(0, y - 2 * half):y + 2 * half, max(0, x - 2 * half):x + 2 * half] = 0
        a = Image.fromarray(photo).crop(box).resize((384, 384), Image.NEAREST)
        b = Image.fromarray(img).crop(box).resize((384, 384), Image.NEAREST)
        t = Image.new("RGB", (384, 790), "white")
        t.paste(a, (0, 0))
        t.paste(b, (0, 406))
        tiles.append((t, box))
    if tiles:
        sheet = Image.new("RGB", (394 * len(tiles), 790), "white")
        for i, (t, _) in enumerate(tiles):
            sheet.paste(t, (394 * i, 0))
        sheet.save(out / f"{tid}-worst.png")
    (out / f"{tid}-worst.json").write_text(json.dumps([b for _, b in tiles]))


def cmd_gold(src: Path, ids: list[str]) -> None:
    GOLD.mkdir(parents=True, exist_ok=True)
    for tid in ids or [p.name for p in (src / "templates").iterdir() if (p / "labels.png").is_file()]:
        d = src / "templates" / tid
        g = GOLD / tid
        g.mkdir(parents=True, exist_ok=True)
        for f in FILES:
            if (d / f).is_file():
                shutil.copy2(d / f, g / f)
        print("gold", tid)


class _White:
    def __init__(self, d: Path):
        self.d = d

    def __call__(self, client, photo):
        return Image.open(self.d / "white.png").convert("RGB"), {"attempts": [1], "from": "gold"}


def build_one(tid: str, client, work: Path, over: dict | None = None) -> np.ndarray:
    from fullprint.auto import AUTO_OPTS, Auto
    from fullprint.service import Service
    import fullprint.steps.normalize as normalize
    g = GOLD / tid
    d = work / "templates" / tid
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    t = json.loads((g / "template.json").read_text())
    t = {k: v for k, v in t.items() if k in ("id", "name", "unit", "sizes")}
    t.update({"id": tid, "image": "image.png", "layers": []})
    (d / "template.json").write_text(json.dumps(t))
    shutil.copy2(g / "original.png", d / "image.png")
    shutil.copy2(g / "original.png", d / "original.png")
    shutil.copy2(g / "white.png", d / "white.png")
    normalize.normalize = _White(g)
    svc = Service(str(work))
    Auto(svc, client).run_paint(tid, publish=False, whiten=True, opts={**AUTO_OPTS, **(over or {})} if over else None)
    return np.asarray(Image.open(d / "labels.png"), np.int32)


def cmd_try(over: dict, ids: list[str]) -> None:
    """A trial of build options against gold, without recording a round: per-photo errors and the total, also
    saved as jobs/aop/_loop/try-<time>.json."""
    from fullprint.ai import make_client
    client = make_client("codex")
    rows, t0 = {}, time.time()
    for g in sorted(p for p in GOLD.iterdir() if (p / "labels.png").is_file() and (not ids or p.name in ids)):
        gold = np.asarray(Image.open(g / "labels.png"), np.int32)
        try:
            lab = build_one(g.name, client, LOOP / "work-try", over)
            rows[g.name] = compare(lab, gold)[0] if lab.shape == gold.shape else {"error": "shape"}
        except Exception as exc:  # noqa: BLE001
            rows[g.name] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        print(g.name, json.dumps(rows[g.name]), flush=True)
    rec = {"opts": over, "s": round(time.time() - t0), "templates": rows,
           "total_errors": sum(r.get("errors", 0) for r in rows.values())}
    (LOOP / f"try-{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec))


def cmd_run(max_rounds: int, gen: int = 1) -> None:
    from fullprint.ai import make_client
    LOOP.mkdir(parents=True, exist_ok=True)
    state_f = LOOP / "state.json"
    state = json.loads(state_f.read_text()) if state_f.is_file() else {"rounds": [], "best": None}
    if gen < state.get("gen", 1):  # a newer run of the loop took over: this one stops
        print(json.dumps({"verdict": "stop", "reason": f"superseded by generation {state['gen']}"}))
        return
    state["gen"] = gen
    n = len(state["rounds"]) + 1
    out = LOOP / f"round-{n:02d}"
    out.mkdir(parents=True, exist_ok=True)
    client = make_client("codex")
    rows = {}
    t0 = time.time()
    trial = json.loads(TRIAL.read_text()) if TRIAL.is_file() else {}  # options under trial, over AUTO_OPTS
    for g in sorted(p for p in GOLD.iterdir() if (p / "labels.png").is_file()):
        tid = g.name
        gold = np.asarray(Image.open(g / "labels.png"), np.int32)
        try:
            lab = build_one(tid, client, LOOP / "work", trial or None)
        except Exception as exc:  # noqa: BLE001 - a failed build is a result
            rows[tid] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            continue
        if lab.shape != gold.shape:
            rows[tid] = {"error": f"shape {lab.shape} != gold {gold.shape}"}
            continue
        m, maps = compare(lab, gold)
        photo = np.asarray(Image.open(g / "original.png").convert("RGB").resize(gold.shape[::-1]))
        error_images(photo, maps, out, tid)
        rows[tid] = m
    ok = [r for r in rows.values() if "errors" in r]
    mean = {k: round(float(np.mean([r[k] for r in ok])), 4) for k in ("errors", "errors_pct_of_garment", "bf2", "iou")} \
        if ok else {}
    total = sum(r["errors"] for r in ok) if ok and len(ok) == len(rows) else None
    rec = {"round": n, "at": time.strftime("%Y-%m-%d %H:%M"), "s": round(time.time() - t0), "trial": trial,
           "templates": rows,
           "mean": mean, "total_errors": total, "images": str(out)}
    state["rounds"].append(rec)
    if total is not None and (state["best"] is None or total < state["best"]["total_errors"]):
        state["best"] = {"round": n, "total_errors": total, "mean": mean}
    done = total == 0 or len([r for r in state["rounds"] if r.get("gen", 1) == gen]) >= max_rounds
    rec["gen"] = gen
    rec["verdict"] = "stop" if done else "continue"
    state_f.write_text(json.dumps(state, indent=1))
    (out / "result.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({**rec, "best": state["best"], "history": [
        {"round": r["round"], "total_errors": r["total_errors"], "bf2": r["mean"].get("bf2")} for r in state["rounds"]]}))


def _opts(s: str) -> dict:
    """JSON, or k=v[,k=v] (a launcher without a shell drops the quotes JSON needs): values read as JSON if they can."""
    if s.lstrip().startswith("{"):
        return json.loads(s)
    out = {}
    for part in filter(None, s.split(",")):
        k, _, v = part.partition("=")
        try:
            out[k.strip()] = json.loads(v)
        except ValueError:
            out[k.strip()] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gold")
    g.add_argument("src")
    g.add_argument("ids", nargs="*")
    r = sub.add_parser("run")
    r.add_argument("--max-rounds", type=int, default=10)
    r.add_argument("--gen", type=int, default=1, help="loop generation: an older one stops when a newer ran")
    tr = sub.add_parser("try")
    tr.add_argument("opts", help='build options over the defaults: JSON or k=v[,k=v], e.g. repaint_borders=24')
    tr.add_argument("ids", nargs="*")
    tr.add_argument("--root", help="jobs/aop folder to use (default: ./jobs/aop)")
    a = ap.parse_args()
    if getattr(a, "root", None):
        global ROOT, GOLD, LOOP
        ROOT = Path(a.root)
        GOLD, LOOP = ROOT / "_gold", ROOT / "_loop"
    if a.cmd == "gold":
        cmd_gold(Path(a.src), a.ids)
    elif a.cmd == "try":
        cmd_try(_opts(a.opts), a.ids)
    else:
        cmd_run(a.max_rounds, a.gen)


if __name__ == "__main__":
    main()

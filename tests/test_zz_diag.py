"""Offline check of the AOP layer split against gold (jobs/aop/_gold), from each photo's cached paint map in
jobs/aop/_loop/work (no AI call). Opt-in: AOP_GOLD_EVAL=1 .venv/bin/pytest -q -s tests/test_zz_diag.py"""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("AOP_GOLD_ROOT", ROOT))  # a worktree has no jobs/: point at the project
GOLD = DATA / "jobs/aop/_gold"
WORK = DATA / "jobs/aop/_loop/work/templates"
_skip = pytest.mark.skipif(os.environ.get("AOP_GOLD_EVAL") != "1" or not GOLD.is_dir(),
                           reason="opt-in offline gold eval (AOP_GOLD_EVAL=1)")


@_skip
def test_gold_eval():
    gold_eval()


@pytest.mark.skipif(not GOLD.is_dir() or os.environ.get("AOP_CROPS") == "0", reason="needs jobs/aop/_gold")
def test_crops_merge():
    """Direction 'finer paint' (gen 3): 4 overlapping crops (0.6 of the photo) painted at the photo's full size
    (20 Codex calls on first run, cached after), merged by layers.merge_crops; base vs merged errors vs gold.
    AOP_CROP_BUDGET=n limits new Codex calls a run (a photo with crops still missing is reported pending)."""
    import cv2
    sys.path.insert(0, str(ROOT / "scripts"))
    from aop_loop import compare

    from fullprint.ai import codex as cx
    from fullprint import auto
    from fullprint.layers import PAINT_PROMPT, build, classify, clean, crop_boxes, merge_crops, to_colours
    calls = []
    budget = int(os.environ.get("AOP_CROP_BUDGET", "1000"))

    def runner(args, stdin, cwd):
        if len(calls) >= budget:
            raise RuntimeError("budget")
        calls.append(1)
        return cx._run(args, stdin, cwd, 600)
    client = cx.CodexClient(cache_dir=DATA / ".cache/codex", runner=runner)
    opts = {k: v for k, v in auto.AUTO_OPTS.items() if k not in ("geometry", "shading", "paint_on")}
    tots: dict = {}
    for g in sorted(p for p in GOLD.iterdir() if (p / "labels.png").is_file()):
        gold = np.asarray(Image.open(g / "labels.png"), np.int32)
        white = Image.open(g / "white.png").convert("RGB")
        orig = np.asarray(Image.open(g / "original.png").convert("RGB"))
        rgb = np.asarray(Image.fromarray(orig).resize(white.size, Image.LANCZOS))
        h, w = rgb.shape[:2]
        p1 = np.asarray(Image.open(WORK / g.name / "paint.png").convert("RGB"))
        full = clean(classify(cv2.resize(p1, (w, h), interpolation=cv2.INTER_NEAREST)))
        crops = []
        try:
            for (x0, y0, x1, y1) in crop_boxes(h, w):
                im = Image.fromarray(rgb[y0:y1, x0:x1]).resize((w, h), Image.LANCZOS)
                q = np.asarray(client.edit_image(im, PAINT_PROMPT).convert("RGB"))
                crops.append(((x0, y0, x1, y1), clean(classify(q))))
        except RuntimeError:
            print("CROPS", g.name[:4], f"pending ({len(crops)}/4 painted)", flush=True)
            continue
        res = {}
        for name, mp in (("base", None), ("crops", merge_crops(full, crops))):
            r = build(rgb, p1 if mp is None else to_colours(mp), original=orig, opts=opts, white=np.asarray(white))
            res[name] = compare(r["labels"], gold)[0]["errors"]
            tots[name] = tots.get(name, 0) + res[name]
        print("CROPS", g.name[:4], res, flush=True)
    print("CROPS TOTAL", tots)


@_skip
def test_error_pairs():
    """Errors per (gold panel -> build panel) of the default build; the build is cached in /tmp/aop_base15.pkl."""
    import pickle
    sys.path.insert(0, str(ROOT / "scripts"))
    from aop_loop import compare

    from fullprint import auto
    from fullprint.layers import NAMES, build
    opts = {k: v for k, v in auto.AUTO_OPTS.items() if k not in ("geometry", "shading", "paint_on")}
    cache = Path("/tmp/aop_base15.pkl")
    base = pickle.loads(cache.read_bytes()) if cache.is_file() else {}
    nm = ["none"] + NAMES
    for g in sorted(p for p in GOLD.iterdir() if (p / "labels.png").is_file()):
        gold = np.asarray(Image.open(g / "labels.png"), np.int32)
        if g.name not in base:
            white = Image.open(g / "white.png").convert("RGB")
            orig = np.asarray(Image.open(g / "original.png").convert("RGB"))
            rgb = np.asarray(Image.fromarray(orig).resize(white.size, Image.LANCZOS))
            paint = np.asarray(Image.open(WORK / g.name / "paint.png").convert("RGB"))
            r = build(rgb, paint, original=orig, opts=opts, white=np.asarray(white))
            base[g.name] = (r["labels"], rgb)
        lab = base[g.name][0]
        m, maps = compare(lab, gold)
        bad = maps["wrong"] | maps["extra"] | maps["missed"]
        pairs = {}
        for gv, bv in zip(gold[bad], lab[bad]):
            k = f"{nm[gv]}->{nm[bv]}"
            pairs[k] = pairs.get(k, 0) + 1
        print("PAIRS", g.name[:4], m["errors"], sorted(pairs.items(), key=lambda kv: -kv[1])[:8], flush=True)
    cache.write_bytes(pickle.dumps(base))


@_skip
def test_tmp_trust():  # skin_trust_map n on the white tee (9129), with error images in /tmp/aop_trust<n>
    sys.path.insert(0, str(ROOT / "scripts"))
    from aop_loop import compare

    from fullprint import auto
    from fullprint.layers import build
    opts = {k: v for k, v in auto.AUTO_OPTS.items() if k not in ("geometry", "shading", "paint_on")}
    from aop_loop import error_images
    tots: dict = {}
    for g in sorted(p for p in GOLD.iterdir() if (p / "labels.png").is_file() and p.name.startswith("9129")):
        gold = np.asarray(Image.open(g / "labels.png"), np.int32)
        white = Image.open(g / "white.png").convert("RGB")
        orig = np.asarray(Image.open(g / "original.png").convert("RGB"))
        rgb = np.asarray(Image.fromarray(orig).resize(white.size, Image.LANCZOS))
        paint = np.asarray(Image.open(WORK / g.name / "paint.png").convert("RGB"))
        row = {}
        for n in (2, 3, 5):
            r = build(rgb, paint, original=orig, opts={**opts, "skin_trust_map": n or None}, white=np.asarray(white))
            m, maps = compare(r["labels"], gold)
            out = Path(f"/tmp/aop_trust{n}")
            out.mkdir(exist_ok=True)
            error_images(np.asarray(Image.fromarray(orig).resize(gold.shape[::-1])), maps, out, g.name)
            row[n] = (m["errors"], m["missed"], m["extra"])
            tots[n] = tots.get(n, 0) + m["errors"]
            Image.fromarray(r["labels"].astype(np.uint8)).save(f"/tmp/aop_trust{n}_{g.name}.png")
        print("TRUST", g.name[:4], row, flush=True)
    print("TRUST TOTAL", tots)


@pytest.mark.skipif(not GOLD.is_dir() or os.environ.get("AOP_FLIP_VOTE") != "1",
                    reason="needs jobs/aop/_gold (project folder); 5 Codex calls, cached after the first run")
def test_flip_vote():
    """Direction 'second paint + vote' (gen 3): the photo painted again mirrored (one Codex call each, cached),
    mirrored back, and layers.vote_maps of the two maps built; base / flip-only / vote errors vs gold."""
    import pickle
    sys.path.insert(0, str(ROOT / "scripts"))
    from aop_loop import compare

    from fullprint import auto
    from fullprint.layers import build
    data = DATA
    gold_d, work = GOLD, WORK
    cache = Path("/tmp/aop_seams.pkl")
    base = pickle.loads(cache.read_bytes()) if cache.is_file() else {}
    opts = {k: v for k, v in auto.AUTO_OPTS.items() if k not in ("geometry", "shading", "paint_on")}
    for g in sorted(p for p in gold_d.iterdir() if (p / "labels.png").is_file()):
        if g.name in base:
            continue
        white = Image.open(g / "white.png").convert("RGB")
        orig = np.asarray(Image.open(g / "original.png").convert("RGB"))
        rgb = np.asarray(Image.fromarray(orig).resize(white.size, Image.LANCZOS))
        paint = np.asarray(Image.open(work / g.name / "paint.png").convert("RGB"))
        r = build(rgb, paint, original=orig, opts=opts, white=np.asarray(white))
        base[g.name] = (r["labels"], rgb)
    cache.write_bytes(pickle.dumps(base))
    import cv2

    from fullprint.ai.codex import CodexClient
    from fullprint.layers import PAINT_PROMPT, classify, clean, to_colours, vote_maps
    client = CodexClient(cache_dir=data / ".cache/codex")
    tots: dict = {}
    for g in sorted(p for p in gold_d.iterdir() if (p / "labels.png").is_file()):
        tid = g.name
        lab0, rgb = base[tid]
        gold = np.asarray(Image.open(g / "labels.png"), np.int32)
        h, w = rgb.shape[:2]
        orig = np.asarray(Image.open(g / "original.png").convert("RGB"))
        white = Image.open(g / "white.png").convert("RGB")
        p1 = np.asarray(Image.open(work / tid / "paint.png").convert("RGB"))
        p2 = np.asarray(client.edit_image(Image.fromarray(rgb[:, ::-1].copy()), PAINT_PROMPT).convert("RGB"))
        Image.fromarray(p2).save(f"/tmp/aop_flip_{tid}.png")
        m1 = clean(classify(cv2.resize(p1, (w, h), interpolation=cv2.INTER_NEAREST)))
        m2 = clean(classify(cv2.resize(p2, (w, h), interpolation=cv2.INTER_NEAREST)))[:, ::-1].copy()
        res = {}
        res["base"] = compare(lab0, gold)[0]
        variants = [(f"gap{gp}", vote_maps([m1, m2], max_gap=gp)) for gp in (6, 12)]
        for name, mp in variants:
            r = build(rgb, to_colours(mp), original=orig, opts=opts, white=np.asarray(white))
            res[name] = compare(r["labels"], gold)[0]
            Image.fromarray(r["labels"].astype(np.uint8)).save(f"/tmp/aop_{name}_{tid}.png")
        for k, v in res.items():
            tots[k] = tots.get(k, 0) + v["errors"]
        print("FLIP", tid[:4], {k: v["errors"] for k, v in res.items()}, flush=True)
    print("TOTAL", tots)


def cache_only_codex():
    """Codex answering only from the project's cache (a miss raises at once instead of a ~45 s call)."""
    from fullprint.ai.codex import CodexClient

    def miss(*a, **k):
        raise RuntimeError("not in the Codex cache")
    return CodexClient(cache_dir=DATA / ".cache/codex", runner=miss)


def dump_repaint(tid, out=Path("/tmp/aop_rp"), max_tiles=12):
    """Run the real build of gold photo `tid` (cache-only Codex) and save, at the border repaint step, the map
    before it, the photo, the tiles and gold to out/<tid>.pkl: merge rules (pixels.merge_tiles) can then be tried in a second."""
    import pickle
    sys.path.insert(0, str(ROOT / "scripts"))
    import aop_loop
    from fullprint import pixels
    aop_loop.GOLD = GOLD
    real = pixels.repaint_tiles
    seen = {}

    def rec(client, lab, photo, *a, **k):
        t = real(client, lab, photo, *a, **k)
        seen.update(lab=lab.copy(), photo=photo.copy(), tiles=t)
        return t
    pixels.repaint_tiles = rec
    try:
        aop_loop.build_one(tid, cache_only_codex(), out / "work", {"repaint_borders": max_tiles})
    finally:
        pixels.repaint_tiles = real
    out.mkdir(parents=True, exist_ok=True)
    seen["gold"] = np.asarray(Image.open(GOLD / tid / "labels.png"), np.int32)
    (out / f"{tid}.pkl").write_bytes(pickle.dumps(seen))
    return seen


def gold_eval(over=None):
    sys.path.insert(0, str(ROOT / "scripts"))
    from aop_loop import compare

    from fullprint import auto
    from fullprint.layers import build
    opts = {k: v for k, v in auto.AUTO_OPTS.items() if k not in ("geometry", "shading", "paint_on")}
    opts.update(over or {})
    total = 0
    for g in sorted(p for p in GOLD.iterdir() if (p / "labels.png").is_file() and (WORK / p.name / "paint.png").is_file()):
        white = Image.open(g / "white.png").convert("RGB")
        orig = np.asarray(Image.open(g / "original.png").convert("RGB"))
        rgb = np.asarray(Image.fromarray(orig).resize(white.size, Image.LANCZOS))
        paint = np.asarray(Image.open(WORK / g.name / "paint.png").convert("RGB"))
        r = build(rgb, paint, original=orig, opts=opts, white=np.asarray(white))
        m, _ = compare(r["labels"], np.asarray(Image.open(g / "labels.png"), np.int32))
        total += m["errors"]
        print(g.name, m)
    print("total", total)

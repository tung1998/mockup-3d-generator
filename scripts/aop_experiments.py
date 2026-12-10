"""Compare ways of turning the AI's panel map into the template's layers, on templates already built (their
original.png, white.png and paint.png are reused: 0 AI calls). Results are kept to compare runs.

    .venv/bin/python scripts/aop_experiments.py ROOT [--out DIR] [--variants a,b] [--ids id1,id2]

ROOT is an AOP root (ROOT/templates/<id>/...). Writes DIR/<stamp>/results.json (every metric per template and
variant), results.md (the table, means per variant, best first) and sheets/<id>-<variant>.jpg (the worst spots:
top row the garment recoloured dark, bottom row the defects painted).
The metrics are fullprint/quality.py's (pixels, measured on the original photo)."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fullprint import layers, quality  # noqa: E402

VARIANTS = {
    "v0_old": {"gaps": False, "skin_unmix": False},                  # before 2026-11-30
    "v1_base": {},                                                    # current default
    "v2_guide_orig": {"guide": "original"},
    "v3_guide_both": {"guide": "both"},
    "v4_grabcut": {"edge": "grabcut"},
    "v5_unmix": {"edge": "unmix"},
    "v6_grabcut_unmix": {"edge": "grabcut+unmix"},
    "v7_orig_grabcut_unmix": {"guide": "original", "edge": "grabcut+unmix"},
    "v8_orig_gc16": {"guide": "original", "edge": "grabcut", "edge_band": 16},
    "v9_orig_gc16_unmix": {"guide": "original", "edge": "grabcut+unmix", "edge_band": 16},
    "v10_orig_gc24_unmix": {"guide": "original", "edge": "grabcut+unmix", "edge_band": 24},
    "v11_gc24_s1_unmix": {"guide": "original", "edge": "grabcut+unmix", "edge_band": 24, "smooth": 1.0},
    "v12_gc24_s2_unmix": {"guide": "original", "edge": "grabcut+unmix", "edge_band": 24, "smooth": 2.0},
    "v13_gc24_s2_unmix1": {"guide": "original", "edge": "grabcut+unmix", "edge_band": 24, "smooth": 2.0,
                           "unmix_band": 1},
    "v14_gc24_s2": {"guide": "original", "edge": "grabcut", "edge_band": 24, "smooth": 2.0},
    "v15_gc24_s2_g1": {"guide": "original", "edge": "grabcut", "edge_band": 24, "smooth": 2.0, "grow": 1},
    "v16_gc24_s2_g2": {"guide": "original", "edge": "grabcut", "edge_band": 24, "smooth": 2.0, "grow": 2},
    "v15b_noskincut": {"guide": "original", "edge": "grabcut", "edge_band": 24, "smooth": 2.0, "grow": 1,
                       "skin_cut": False},
    "v18_v15_union": {"guide": "original", "edge": "grabcut", "edge_band": 24, "smooth": 2.0, "grow": 1,
                      "union_white": True},
    "v17_gc24_s2_g1_unmix1": {"guide": "original", "edge": "grabcut+unmix", "edge_band": 24, "smooth": 2.0,
                              "grow": 1, "unmix_band": 1},
}
KEYS = ["score", "fringe", "uncovered", "bleed", "jagged", "specks", "holes"]


def load(d: Path):
    rgb = lambda n: np.asarray(Image.open(d / n).convert("RGB"))  # noqa: E731
    white, original, paint = rgb("white.png"), rgb("original.png"), rgb("paint.png")
    if original.shape != white.shape:
        original = np.asarray(Image.fromarray(original).resize(white.shape[1::-1], Image.LANCZOS))
    return white, original, paint


def harness_diag(root: Path, ids: str, step: str) -> None:
    """How many px one harness step (a function of fullprint.pixels taking (labels, white photo) and returning a
    px mask) would change on each built template, and where: ROOT/templates/<id>/labels.png + white.png."""
    from fullprint import pixels
    fn = getattr(pixels, step, None)
    for d in sorted((root / "templates").iterdir()):
        if ids and d.name not in ids.split(","):
            continue
        if not ((d / "labels.png").is_file() and (d / "white.png").is_file()):
            continue
        white = np.asarray(Image.open(d / "white.png").convert("RGB"))
        lab = pixels.load_labels(d, (white.shape[1], white.shape[0]))
        if os.environ.get("AOP_LABELS"):  # an older panel map (labels_history/<t>.png) instead of labels.png
            lab = np.asarray(Image.open(d / os.environ["AOP_LABELS"]).convert("L"), np.int32)
        if step in ("off_seam", "extend_bands"):  # the traced-stitch steps: need seamlines.png
            if not (d / "seamlines.png").is_file():
                continue
            from fullprint import seamlines
            sl = np.asarray(Image.open(d / "seamlines.png").convert("L"))
            if step == "off_seam":
                fn = lambda lab_, _w, sl=sl: seamlines.off_lines(lab_, sl)  # noqa: E731
            else:
                fn = lambda lab_, _w, sl=sl: seamlines.extend_bands(lab_, sl) != lab_  # noqa: E731
        t0 = time.perf_counter()
        m = fn(lab, white)
        ms = round((time.perf_counter() - t0) * 1000)
        n = int(m.sum())
        box = ""
        if n:
            ys, xs = np.nonzero(m)
            box = f" box=[{xs.min()},{ys.min()},{xs.max() + 1},{ys.max() + 1}]"
            # a picture: the white photo, the garment outline dimmed, the step's px in red
            img = white.copy()
            img[lab == 0] = (img[lab == 0] * 0.6).astype(np.uint8)
            img[m] = (255, 0, 0)
            out = root / "_experiments" / "harness"
            out.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(out / f"{d.name}-{step}.png")
            # each spot zoomed 4x, the step's px tinted (not covered) so the cloth under them shows
            n_, cc = cv2.connectedComponents(cv2.dilate(m.astype(np.uint8), np.ones((25, 25), np.uint8)))
            for i in range(1, min(n_, 7)):
                ys_, xs_ = np.nonzero(cc == i)
                x0, y0 = max(0, xs_.min() - 15), max(0, ys_.min() - 15)
                x1, y1 = xs_.max() + 16, ys_.max() + 16
                z = white[y0:y1, x0:x1].copy()
                z[m[y0:y1, x0:x1]] = (z[m[y0:y1, x0:x1]] * [1.0, 0.55, 0.55]).astype(np.uint8)
                edge = (lab[y0:y1, x0:x1] == 0)
                z[edge] = (z[edge] * 0.85).astype(np.uint8)
                Image.fromarray(z).resize(((x1 - x0) * 4, (y1 - y0) * 4), Image.NEAREST).save(
                    out / f"{d.name}-{step}-{i}.png")
        print(f"{d.name} {step} px={n}{box} ms={ms}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="jobs/aop/_experiments")
    ap.add_argument("--variants", default="")
    ap.add_argument("--ids", default="")
    ap.add_argument("--harness", default="", help="only report what this pixels.<step>(labels, white) mask holds")
    ap.add_argument("--apply", action="store_true",
                    help="labels_apply each --ids template with this checkout's code, then print its split / fit scores "
                         "(to try a harness change before the server runs it)")
    ap.add_argument("--scores", action="store_true", help="like --apply but only score (changes nothing)")
    ap.add_argument("--review", action="store_true", help="read-only scores, grid_check and print_review; images under --out")
    ap.add_argument("--view", default="", help="with --scores: also save this piece's grid_check picture")
    ap.add_argument("--print-spots", action="store_true",
                    help="each template's pieces: the largest squeezed / stretched print spot (grid_check, read-only)")
    ap.add_argument("--undo", default="", help="grid_undo this piece on each --ids template (this checkout's code)")
    ap.add_argument("--grid-auto", default="",
                    help="piece[:cols:rows]: grid_auto (snap) this piece on each --ids template (this checkout's code)")
    ap.add_argument("--labels", default="", help="with --harness: an older panel map of the template "
                                                  "(e.g. labels_history/<t>.png) instead of labels.png")
    ap.add_argument("--copy-to", default="",
                    help="first copy the --ids templates (and print-templates, settings) of ROOT into this new root and "
                         "work there: --apply / --grid-auto without touching ROOT's data")
    a = ap.parse_args()
    if a.review:
        from fullprint.service import Service
        svc = Service(Path(a.root))
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        for tid in [i for i in a.ids.split(",") if i]:
            for step in ("white", "split", "reference", "fit"):
                print(tid, step, json.dumps(svc.step_score(tid, step), ensure_ascii=False), flush=True)
            t, _ = svc._load(tid)
            for piece in [None] + [lay.piece for lay in t.layers if lay.printable]:
                data, info = svc.print_review(tid, piece=piece)
                (out / f"{tid}-print-{piece or 'all'}.png").write_bytes(data)
                print(tid, piece, "print_review", json.dumps(info), flush=True)
                if piece:
                    data, info = svc.grid_view(tid, piece)
                    (out / f"{tid}-grid-{piece}.png").write_bytes(data)
                    print(tid, piece, "grid_check", json.dumps(svc.grid_check(tid, piece)), flush=True)
            data, info = svc.pixel_view(tid, base="white", fill=0.25)
            (out / f"{tid}-split.png").write_bytes(data)
        return
    if a.copy_to:
        import shutil
        src, dst = Path(a.root), Path(a.copy_to)
        for name in ("print-templates", "settings.json", "prompt_rules.json"):
            if (src / name).exists() and not (dst / name).exists():
                (shutil.copytree if (src / name).is_dir() else shutil.copy2)(src / name, dst / name)
        for tid in [i for i in a.ids.split(",") if i]:
            if not (dst / "templates" / tid).exists():
                shutil.copytree(src / "templates" / tid, dst / "templates" / tid,
                                ignore=shutil.ignore_patterns("versions", "labels_history", "agent"))
        a.root = str(dst)
    if a.labels:
        os.environ["AOP_LABELS"] = a.labels
    if a.grid_auto:
        from fullprint.service import Service
        svc = Service(Path(a.root))
        piece, *cr = a.grid_auto.split(":")
        cols, rows = (int(cr[0]), int(cr[1])) if len(cr) == 2 else (None, None)
        for tid in [i for i in a.ids.split(",") if i]:
            c = svc.grid_auto(tid, piece, cols=cols, rows=rows, snap=True)
            print(tid, piece, json.dumps({k: c.get(k) for k in ("score", "coverage", "folds", "issues")},
                                         ensure_ascii=False))
        return
    if a.undo:
        from fullprint.service import Service
        svc = Service(Path(a.root))
        for tid in [i for i in a.ids.split(",") if i]:
            c = svc.grid_undo(tid, a.undo)
            print(tid, a.undo, "undone", c.get("print"))
        return
    if a.print_spots:
        from fullprint.service import Service
        svc = Service(Path(a.root))
        tids = [i for i in a.ids.split(",") if i] or sorted(
            p.name for p in (Path(a.root) / "templates").iterdir() if (p / "labels.png").is_file())
        for tid in tids:
            try:
                s = svc.step_score(tid, "fit")
            except Exception as e:  # noqa: BLE001 - a broken sample must not stop the survey
                print(tid, "error", e, flush=True)
                continue
            for piece in (s.get("pieces") or {}):
                try:
                    c = svc.grid_check(tid, piece)
                except Exception as e:  # noqa: BLE001
                    print(tid, piece, "error", e, flush=True)
                    continue
                pr = c.get("print") or {}
                n = max(1, pr.get("piece_px") or 1)
                print(tid, piece, json.dumps({"ok": (c.get("verdict") or {}).get("ok"),
                                              "score": (c.get("verdict") or {}).get("score"),
                                              "piece_px": n, "warp_spot_px": pr.get("warp_spot_px"),
                                              "share": round((pr.get("warp_spot_px") or 0) / n, 5)}), flush=True)
        return
    if a.view:
        from fullprint.service import Service
        svc = Service(Path(a.root))
        out = Path(a.root) / "_experiments" / "harness"
        out.mkdir(parents=True, exist_ok=True)
        for tid in [i for i in a.ids.split(",") if i]:
            c = svc.grid_check(tid, a.view)
            print(tid, a.view, json.dumps({k: c.get(k) for k in ("score", "coverage", "folds", "seam_to_edge_px",
                                                                  "issues", "sides", "print")}, ensure_ascii=False))
            png, _ = svc.grid_view(tid, a.view)
            (out / f"{tid}-grid-{a.view}.png").write_bytes(png)
        return
    if a.apply or a.scores:
        from fullprint.service import Service
        svc = Service(Path(a.root))
        for tid in [i for i in a.ids.split(",") if i]:
            if a.apply:
                svc.labels_apply(tid)
            for step in (("white", "split", "fit") if a.scores else ("split", "fit")):
                s = svc.step_score(tid, step)
                print(tid, step, s.get("score"), json.dumps(
                    {k: v.get("score") for k, v in (s.get("pieces") or {}).items()}) if s.get("pieces") else
                    s.get("issues", [])[:8], flush=True)
        return
    if a.harness:
        harness_diag(Path(a.root), a.ids, a.harness)
        return
    names = [v for v in a.variants.split(",") if v] or list(VARIANTS)
    tdirs = sorted(p for p in (Path(a.root) / "templates").iterdir()
                   if (p / "paint.png").is_file() and (p / "white.png").is_file() and (p / "original.png").is_file())
    if a.ids:
        tdirs = [p for p in tdirs if p.name in a.ids.split(",")]
    out = Path(a.out) / time.strftime("%Y%m%d-%H%M%S")
    (out / "sheets").mkdir(parents=True)
    rows = []
    for d in tdirs:
        white, original, paint = load(d)
        meta = json.loads((d / "template.json").read_text())
        for name in names:
            t0 = time.perf_counter()
            res = layers.build(white, paint, original=original, opts=VARIANTS[name])
            ms = round((time.perf_counter() - t0) * 1000)
            m, defects = quality.measure_template(original, res["labels"], res["garment"])
            rows.append({"template": d.name, "name": meta.get("name"), "variant": name, "ms": ms, **m})
            sh = quality.sheet(original, res["garment"], defects) if defects else None
            if sh is not None:
                sh.convert("RGB").save(out / "sheets" / f"{d.name}-{name}.jpg", quality=88)
            print(f"{d.name} {name:24s} " + " ".join(f"{k}={m.get(k)}" for k in KEYS) + f" ms={ms}", flush=True)
    (out / "results.json").write_text(json.dumps({"variants": {n: VARIANTS[n] for n in names}, "rows": rows}, indent=1))
    means = []
    for n in names:
        rs = [r for r in rows if r["variant"] == n and "score" in r]
        means.append((n, {k: round(float(np.mean([r[k] for r in rs])), 2) for k in KEYS + ["ms"]}))
    means.sort(key=lambda x: -x[1]["score"])
    lines = ["| variant | " + " | ".join(KEYS + ["ms"]) + " |", "|" + "---|" * (len(KEYS) + 2)]
    lines += [f"| {n} | " + " | ".join(str(v[k]) for k in KEYS + ["ms"]) + " |" for n, v in means]
    lines += ["", "Per template:", "", "| template | variant | " + " | ".join(KEYS) + " |", "|" + "---|" * (len(KEYS) + 2)]
    lines += [f"| {r['name'] or r['template']} | {r['variant']} | " + " | ".join(str(r.get(k)) for k in KEYS) + " |"
              for r in rows]
    (out / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[: len(means) + 2]))
    print(out)


if __name__ == "__main__":
    main()

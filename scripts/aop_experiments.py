"""Compare ways of turning the AI's panel map into the template's layers, on templates already built (their
original.png, white.png and paint.png are reused: 0 AI calls). Results are kept to compare runs.

    .venv/bin/python scripts/aop_experiments.py ROOT [--out DIR] [--variants a,b] [--ids id1,id2]

ROOT is an AOP root (ROOT/templates/<id>/...). Writes DIR/<stamp>/results.json (every metric per template and
variant), results.md (the table, means per variant, best first) and sheets/<id>-<variant>.jpg (the worst spots:
top row the garment recoloured dark, bottom row the defects painted).
The metrics are fullprint/quality.py's (pixels, measured on the original photo)."""
import argparse
import json
import sys
import time
from pathlib import Path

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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="jobs/aop/_experiments")
    ap.add_argument("--variants", default="")
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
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

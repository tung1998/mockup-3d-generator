"""New mesh baseball cap (trucker, the `cap` template) mockups drawn by Codex (0đ): the white cap first, then the print as an edit of it (like
scripts/mockup_round.py for garments). The white one is step 1's white.png, always (no step 1).

  python scripts/cap_photo.py <id> <spec index> [--root jobs/aop]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mockup_round import _white_ok, save_white  # noqa: E402

SPECS = [
    {"print": "red and black buffalo plaid", "view": "seen from the front, turned about 30 degrees to the left",
     "scene": "worn by an adult man with a short beard, framed from the chest up, warm beige wall"},
    {"print": "tropical leaves and hibiscus flowers on navy", "view": "seen from the side (profile), the brim "
     "pointing to the right", "scene": "worn by an adult woman with a ponytail through the back, framed head and "
     "shoulders, softly blurred green park"},
    {"print": "colourful geometric triangles", "view": "seen straight from the front, slightly from above",
     "scene": "lying on its own on a light grey studio table, no person"},
]

CAP = ("a mesh baseball cap (trucker cap): a structured foam front panel, a curved brim, mesh side and back "
       "panels, a top button and a snapback strap")
MESH = ["black", "navy", "white", "black", "dark grey"]


def white_prompt(s: dict) -> str:
    return (f"A realistic e-commerce product photo, portrait 4:5. {CAP.capitalize()}. The foam front panel, the top "
            f"of the brim and the underside of the brim are plain matte white, no print, no logo; the mesh side and "
            f"back panels are {s['mesh']} mesh with visible holes. The brim has rows of stitching. The cap is "
            f"{s['view']}, {s['scene']}. Natural soft light with real shading, sharp focus, no text, no watermark.")


def print_prompt(s: dict) -> str:
    return (f"Edit this photo: print {s['print']} edge to edge on the cap's white foam front panel, the top of the "
            "brim and the underside of the brim, following their curves with the same light and shadows. The mesh "
            "side and back panels stay as they are, unprinted. Keep EVERYTHING else exactly as it is: the person or "
            "table, pose, hair, cap outline and size, seams, background, framing and picture size. No text, no "
            "logo, no watermark.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("id")
    ap.add_argument("spec", type=int)
    ap.add_argument("--root", default="jobs/aop")
    a = ap.parse_args()
    from fullprint.ai.codex import CodexClient
    s = {**SPECS[a.spec], "mesh": MESH[a.spec % len(MESH)]}
    client = CodexClient(cache_dir=Path(".cache/codex"))
    white = client.generate_image(white_prompt(s)).convert("RGB")
    img = client.edit_image(white, print_prompt(s)).convert("RGB")
    d = Path(a.root) / "templates" / a.id
    d.mkdir(parents=True)
    img.save(d / "original.png")
    img.save(d / "image.png")
    white.save(d / "white_drawn.png")
    name = f"Mũ: {s['print']}, {s['view'].split(',')[0]}"
    (d / "template.json").write_text(json.dumps(
        {"id": a.id, "name": name, "image": "image.png", "unit": "cm", "pxPerUnit": 14.5, "layers": [],
         "seams": [], "printKind": "cap"}, ensure_ascii=False))
    (d / "photo_spec.json").write_text(json.dumps(
        {**s, "white_prompt": white_prompt(s), "prompt": print_prompt(s)}, ensure_ascii=False))
    step1 = save_white(d, img, white)
    step1.update(_white_ok(a.id))  # reported only
    print(json.dumps({"id": a.id, "name": name, "step1": step1}, ensure_ascii=False))


if __name__ == "__main__":
    main()

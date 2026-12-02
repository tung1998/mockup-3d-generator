"""The phase-1 test assets of the all-over-print (AOP) trial, drawn by Codex's image tool (paid, ~3 images):
a plain white long-sleeve sweatshirt on a model, a seamless test pattern and a numbered checkerboard.

    .venv/bin/python scripts/aop_assets.py [out_dir] [--only sweatshirt,pattern,checker]

Generic pictures only (no customer data). Already present files are kept (delete one to redraw it)."""
import sys
from pathlib import Path

from fullprint.ai.codex import CodexClient

PROMPTS = {
    "sweatshirt": "A studio product photo: an adult model standing straight, facing the camera, arms hanging relaxed a "
                  "little away from the body, wearing a plain pure white crew-neck long-sleeve sweatshirt with ribbed "
                  "cuffs, collar and hem, no print, no logo. Dark plain trousers. Neutral light grey seamless "
                  "background, soft even lighting, the whole sweatshirt visible including both full sleeves, "
                  "the head cropped at the chin. Portrait 1024x1536.",
    "pattern": "A seamless tileable all-over print pattern, square 1024x1024: colourful flat geometric shapes "
               "(circles, triangles, wavy stripes) in teal, coral, mustard and navy on cream. It must tile with no "
               "visible seam on any edge. No text.",
    "sweatshirt_red_cross": "A studio product photo: an adult model standing facing the camera, wearing a plain solid "
                            "brick-red crew-neck long-sleeve sweatshirt with ribbed cuffs, collar and hem, no print, "
                            "no logo. The model's right arm is bent and crosses in front of the torso at waist "
                            "height (the forearm and sleeve covering part of the front of the sweatshirt), the left "
                            "arm hangs relaxed at the side. Dark plain trousers. Neutral light grey seamless "
                            "background, soft lighting with visible natural fabric folds, the whole sweatshirt "
                            "visible, the head cropped at the chin. Portrait 1024x1536.",
    "checker": "A flat square 1024x1024 checkerboard test texture: 9 columns by 7 rows of alternating black and "
               "white squares, each square labelled in its centre with its coordinate in a contrasting colour, "
               "columns A to I and rows 1 to 7 (A1 top left, I7 bottom right), clean sans-serif font, thin red "
               "border. Nothing else.",
}


def main(argv: list[str]) -> None:
    out = Path(argv[0]) if argv and not argv[0].startswith("--") else Path("docs/samples")
    only = set(PROMPTS)
    if "--only" in argv:
        only = set(argv[argv.index("--only") + 1].split(","))
    out.mkdir(parents=True, exist_ok=True)
    client = CodexClient()
    for name in PROMPTS:
        path = out / f"{name}.png"
        if name not in only or path.exists():
            continue
        client.generate_image(PROMPTS[name]).save(path)
        print(path, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

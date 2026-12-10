from pathlib import Path

from PIL import Image

from fullprint.ai.codex import CodexClient


def test_an_empty_codex_run_is_tried_again():
    calls = []

    def runner(args, stdin, cwd):
        calls.append(1)
        if len(calls) == 2:  # the second run makes the picture
            Image.new("RGB", (4, 4), "white").save(Path(cwd) / "output.png")
            return 0, "", ""
        return 1, "", "Reading prompt from stdin..."

    out = CodexClient(runner=runner).edit_image(Image.new("RGB", (4, 4)), "make it white")
    assert out.size == (4, 4) and len(calls) == 2

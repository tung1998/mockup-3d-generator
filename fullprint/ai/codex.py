"""Codex CLI (`codex exec`, signed in with ChatGPT) as the vision/JSON model: same interface as GeminiClient.

Codex reads images and answers JSON (analyze, locate, check, review, refine), and it edits/draws photos itself
with its built-in image generation tool (codex-cli feature `image_generation`): the tool saves the picture
under $CODEX_HOME/generated_images/<thread id>/, which we read back. `image_client` (Gemini or OpenAI, set with
MOCKGEN_CODEX_IMAGE) takes the photo edits instead when given. Calls bill the ChatGPT plan, not per token: they
are logged with their tokens at 0đ.

Each call: images to a temp dir, `codex exec --output-schema … -o answer.json --json -i … -` with the prompt on
stdin, read-only sandbox, no user config (no MCP servers, no project rules), nothing saved to the session list."""
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

from PIL import Image

_FRESH = threading.local()


@contextmanager
def fresh(on: bool = True):
    """Within it (this thread), image calls skip the cache's answer and draw anew (the new picture is cached)."""
    prev = getattr(_FRESH, "on", False)
    _FRESH.on = bool(on) or prev
    try:
        yield
    finally:
        _FRESH.on = prev

from fullprint.ai import usage
from fullprint.ai.gemini import GeminiError

EFFORT = "medium"  # codex default reasoning when the step does not ask for one
IMAGE_TRIES = 2  # runs of `codex exec` per picture before giving up (an empty run fails a 0đ job for nothing)
# Runner(args, stdin, cwd) -> (returncode, stdout, stderr)
Runner = Callable[[list[str], str, Path], tuple[int, str, str]]


class CodexError(GeminiError):
    """Subclasses GeminiError so the steps' existing `except GeminiError` handles it too."""


def installed() -> bool:
    return shutil.which(os.environ.get("CODEX_BIN", "codex")) is not None


def ready() -> bool:
    """The CLI is installed and signed in (`codex login` wrote auth.json under CODEX_HOME). In Docker the host's
    login dir is mounted there; without it the CLI is in the image but cannot run."""
    return installed() and (codex_home() / "auth.json").is_file()


def _json_schema(schema):
    """Gemini schema -> strict JSON Schema (OpenAI structured output: every object closed, every key required)."""
    if isinstance(schema, list):
        return [_json_schema(v) for v in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: (v.lower() if k == "type" and isinstance(v, str) else _json_schema(v)) for k, v in schema.items()}
    if out.get("type") == "object":
        out["additionalProperties"] = False
        out["required"] = list(out.get("properties", {}))
    return out


def _usage(stdout: str) -> dict:
    tokens = {"input": 0, "output": 0, "thinking": 0, "image_output": 0}
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        u = event.get("usage") if event.get("type") == "turn.completed" else None
        if u:
            tokens["input"] += u.get("input_tokens", 0)
            tokens["thinking"] += u.get("reasoning_output_tokens", 0)
            tokens["output"] += u.get("output_tokens", 0)
    return tokens


def _thread_id(stdout: str) -> str | None:
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "thread.started":
            return event.get("thread_id")
    return None


def codex_home() -> Path:
    return Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")


def generated_images_dir() -> Path:
    return codex_home() / "generated_images"


IMAGE_PROMPT = ("Use your image generation tool to {what}. Instructions for the picture:\n{prompt}\n\n"
                "Make exactly one picture with the tool; do not write code or draw it any other way. Then copy "
                "the generated PNG file to {out} and reply with its path only.")


def _failure(stdout: str, stderr: str) -> str:
    for line in reversed(stdout.splitlines()):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "turn.failed":
            return (event.get("error") or {}).get("message", "turn failed")
        if event.get("type") == "error":
            return event.get("message", "error")
    return stderr.strip()[-300:] or "no answer"


def _run(args: list[str], stdin: str, cwd: Path, timeout: int) -> tuple[int, str, str]:
    p = subprocess.run(args, input=stdin, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


class CodexClient:
    def __init__(self, image_client=None, runner: Runner | None = None, cache_dir: Path | None = None,
                 model: str | None = None, timeout: int = 600):
        self.image_client = image_client
        self.runner = runner or (lambda args, stdin, cwd: _run(args, stdin, cwd, timeout))
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.model = model or os.environ.get("CODEX_MODEL") or None  # None: the plan's default model
        self.text_model = f"codex/{self.model or 'default'}"
        self.usage: list[dict] = []  # one record per call, read by the pipeline per step
        if image_client is not None:  # one list, so the pipeline sees the photo edit's cost in the same step
            self.usage = image_client.usage
        self._prices = usage.load_prices()

    @property
    def transparent_images(self) -> bool:
        return getattr(self.image_client, "transparent_images", False)

    def generate_image(self, prompt: str, attempt: int = 0, **kwargs) -> Image.Image:
        if self.image_client is not None:
            return self.image_client.generate_image(prompt, attempt=attempt, **kwargs)
        return self._image(None, prompt, attempt)

    def edit_image(self, image: Image.Image, prompt: str, attempt: int = 0, **kwargs) -> Image.Image:
        if self.image_client is not None:
            return self.image_client.edit_image(image, prompt, attempt=attempt, **kwargs)
        return self._image(image, prompt, attempt)

    def edit_images(self, images: list[Image.Image], prompt: str, attempt: int = 0) -> Image.Image:
        """The first image edited by `prompt`, the others attached as references (Codex only)."""
        return self._image(list(images), prompt, attempt)

    def _image(self, image, prompt: str, attempt: int) -> Image.Image:
        """One picture from Codex's image generation tool: `image` (or a list: the first is edited, the rest are
        references) edited by `prompt`, or drawn from it."""
        with tempfile.TemporaryDirectory(prefix="mockgen-codex-img-") as tmp:
            tmp = Path(tmp)
            cache_file = None
            images = [] if image is None else (image if isinstance(image, list) else [image])
            names = ["input.png"] + [f"ref{i}.png" for i in range(1, len(images))]
            for im, n in zip(images, names):
                im.convert("RGB").save(tmp / n)
            image = images[0] if images else None
            if self.cache_dir:
                h = hashlib.sha256(f"image|{self.text_model}|{attempt}|{prompt}".encode())
                for n in names[:len(images)]:
                    h.update((tmp / n).read_bytes())
                cache_file = self.cache_dir / f"{h.hexdigest()}.png"
                if cache_file.exists() and not getattr(_FRESH, "on", False):
                    self._log({"input": 0, "output": 0, "thinking": 0, "image_output": 0}, cached=True, kind="image")
                    return Image.open(cache_file).convert("RGB")
            out = tmp / "output.png"
            what = ("edit the first attached image (the others are references)" if len(images) > 1 else
                    "edit the attached image" if image is not None else "draw a new picture")
            args = [os.environ.get("CODEX_BIN", "codex"), "exec", "--skip-git-repo-check", "--ephemeral",
                    "--ignore-user-config", "--ignore-rules", "--sandbox", "workspace-write", "--color", "never", "--json",
                    "-C", str(tmp), "-c", 'model_reasoning_effort="low"']
            if self.model:
                args += ["-m", self.model]
            for n in names[:len(images)]:
                args += ["-i", str(tmp / n)]
            args.append("-")
            for _ in range(IMAGE_TRIES):  # Codex sometimes exits at once with nothing but "Reading prompt from stdin"
                code, stdout, err = self.runner(args, IMAGE_PROMPT.format(what=what, prompt=prompt, out=out), tmp)
                found = out if out.is_file() else None
                thread = _thread_id(stdout)
                if found is None and thread:  # Codex did not copy it: take what the tool saved for this thread
                    saved = sorted((generated_images_dir() / thread).glob("*.png"), key=lambda p: p.stat().st_mtime)
                    found = saved[-1] if saved else None
                if found is not None:
                    break
            if found is None:
                raise CodexError(f"codex made no image: {_failure(stdout, err) if code else 'no file saved'}")
            result = Image.open(found).convert("RGB")
            if cache_file:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                result.save(cache_file)
        self._log(_usage(stdout), cached=False, kind="image")
        return result

    def vision_json(self, images: list[Image.Image], prompt: str, schema: dict, attempt: int = 0,
                    thinking: str | None = None):
        effort = thinking or EFFORT
        strict = _json_schema(schema)
        with tempfile.TemporaryDirectory(prefix="mockgen-codex-") as tmp:
            tmp = Path(tmp)
            paths = []
            for i, img in enumerate(images):
                paths.append(tmp / f"image_{i + 1}.png")
                img.convert("RGB").save(paths[-1])
            cache_file = None
            if self.cache_dir:
                h = hashlib.sha256(f"{self.text_model}|{effort}|{attempt}|{prompt}|{json.dumps(strict, sort_keys=True)}"
                                   .encode())
                for p in paths:
                    h.update(p.read_bytes())
                cache_file = self.cache_dir / f"{h.hexdigest()}.json"
                if cache_file.exists():
                    resp = json.loads(cache_file.read_text())
                    self._log(resp["tokens"], cached=True)
                    return resp["answer"]
            (tmp / "schema.json").write_text(json.dumps(strict))
            args = [os.environ.get("CODEX_BIN", "codex"), "exec", "--skip-git-repo-check", "--ephemeral",
                    "--ignore-user-config", "--ignore-rules", "--sandbox", "read-only", "--color", "never",
                    "--json", "--output-schema", str(tmp / "schema.json"), "-o", str(tmp / "answer.json"),
                    "-c", f'model_reasoning_effort="{effort}"']
            if self.model:
                args += ["-m", self.model]
            for p in paths:
                args += ["-i", str(p)]
            args.append("-")  # the prompt comes on stdin (-i takes every argument after it)
            code, out, err = self.runner(args, prompt, tmp)
            answer = tmp / "answer.json"
            if code != 0 or not answer.is_file():
                raise CodexError(f"codex exec failed: {_failure(out, err)}")
            text = answer.read_text()
        tokens = _usage(out)
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CodexError(f"Codex returned invalid JSON: {text[:300]}") from exc
        if cache_file:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps({"answer": data, "tokens": tokens}))
        self._log(tokens, cached=False)
        return data

    def _log(self, tokens: dict, cached: bool, kind: str = "exec") -> None:
        rec = usage.record("codex", self.text_model, kind, tokens, cached, self._prices)
        rec["cost_usd"] = 0.0  # billed to the ChatGPT plan, not per token
        self.usage.append(rec)

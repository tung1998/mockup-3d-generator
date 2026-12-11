#!/usr/bin/env bash
# One-shot setup after a fresh clone: Python env, the data root seeded from seed/aop, a quick check.
# Safe to run again: it never overwrites files already in the data root.
#   scripts/setup.sh            # root = $MOCKGEN_AOP_DIR or jobs/aop
#   scripts/setup.sh --no-test  # skip pytest
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="${MOCKGEN_AOP_DIR:-jobs/aop}"
TEST=1; [[ "${1:-}" == "--no-test" ]] && TEST=0

say() { printf '\n== %s\n' "$*"; }

say "1/4 uv + Python 3.11+"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
uv --version

say "2/4 .venv + package (editable, with dev extras)"
[[ -d .venv ]] || uv venv --python 3.11
uv pip install --python .venv/bin/python -e '.[dev]'

say "3/4 data root: $ROOT (seeded from seed/aop, existing files kept)"
mkdir -p "$ROOT"
# cp -n: no clobber, so a root that already has data (or the person's own rules) stays as it is
cp -Rn seed/aop/. "$ROOT"/
mkdir -p "$ROOT/templates" "$ROOT/print-designs"
ls "$ROOT/print-templates"

say "4/4 check"
.venv/bin/fullprint --help >/dev/null && echo "fullprint CLI ok"
if [[ $TEST == 1 ]]; then
  .venv/bin/pytest -q -x
fi
for c in codex claude; do
  if command -v "$c" >/dev/null 2>&1; then echo "$c: $(command -v "$c")"; else echo "$c: NOT FOUND (see SETUP.md step 3)"; fi
done

cat <<EOF

Done. Start the server:
  .venv/bin/fullprint serve --port 8090 --root $ROOT --read-root docs/samples --reload
then open http://127.0.0.1:8090/app#/setup
EOF

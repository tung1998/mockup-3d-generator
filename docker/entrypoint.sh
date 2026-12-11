#!/usr/bin/env bash
# First start: the seed data (print templates, prompt rules) into the data volume, never over files already there.
set -euo pipefail
: "${MOCKGEN_AOP_TOKEN:?set MOCKGEN_AOP_TOKEN (every request sends Authorization: Bearer <token>)}"
cp -Rn /app/seed/aop/. "${MOCKGEN_AOP_DIR}/"
exec fullprint serve --host 0.0.0.0 --port 8090 --root "${MOCKGEN_AOP_DIR}" --read-root /app/docs/samples "$@"

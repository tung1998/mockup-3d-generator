# fullprint (tool mockup 3D): one container, one process. See docs/DEPLOY.md.
FROM node:20-bookworm-slim AS node

FROM python:3.11-slim-bookworm
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MOCKGEN_AOP_DIR=/data MOCKGEN_VISION=off
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git curl libglib2.0-0 tini \
    && rm -rf /var/lib/apt/lists/*

# Node.js for the two CLIs the server calls: codex (draws, ChatGPT plan) and claude (the agent, Claude plan)
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
    && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx \
    && npm i -g @openai/codex @anthropic-ai/claude-code && npm cache clean --force

RUN useradd -m -u 1000 app && mkdir -p /data && chown app:app /data
WORKDIR /app
COPY --chown=app:app . .
# editable: the agent runs claude / codex in /app to find .claude/skills (agent.REPO = the package's parent)
RUN pip install -e .
RUN chmod +x docker/entrypoint.sh

USER app
EXPOSE 8090
VOLUME ["/data", "/home/app/.codex", "/home/app/.claude"]
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD curl -fs -o /dev/null -H "Authorization: Bearer $MOCKGEN_AOP_TOKEN" http://127.0.0.1:8090/print-templates || exit 1
ENTRYPOINT ["tini", "--", "docker/entrypoint.sh"]

"""The standalone AOP server (`fullprint serve`): the REST routes at `/` and the MCP tools at `/mcp` (streamable
HTTP, stateless JSON) and the web editor at `/editor`, no database. With a token (`--token` / MOCKGEN_AOP_TOKEN) every call needs
`Authorization: Bearer <token>`; without one it is meant for 127.0.0.1 only."""
import hmac
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from starlette.concurrency import run_in_threadpool

from fullprint import api, mcp_tools
from fullprint.service import AopError, Service


def _allowed(header: str | None, token: str | None) -> bool:
    if not token:
        return True
    given = header[7:].strip() if header and header[:7].lower() == "bearer " else ""
    return hmac.compare_digest(given.encode(), token.encode())


def app_from_env() -> FastAPI:
    """`fullprint serve --reload`'s app factory: the options from FULLPRINT_SERVE (JSON, set by the CLI)."""
    import json
    import os

    o = json.loads(os.environ["FULLPRINT_SERVE"])
    return create_app(Path(o["root"]), [Path(r) for r in o["read_roots"]], o.get("token"))


def create_app(root: Path, read_roots: list[Path] | None = None, token: str | None = None,
               service: Service | None = None) -> FastAPI:
    svc = service or Service(root, read_roots)
    if token:  # the agents this server starts (claude / codex) call its MCP back with it
        os.environ["MOCKGEN_AOP_TOKEN"] = token
    server = MCPServer("fullprint", title="Full-print (AOP) mockups", instructions=mcp_tools.INSTRUCTIONS,
                       log_level="WARNING")

    async def guard(ctx, fn):
        if not _allowed(ctx.request_context.request.headers.get("authorization"), token):
            raise AopError("unauthorized", 401)
        return await run_in_threadpool(fn)

    mcp_tools.register(server, lambda: svc, guard)

    def auth(request: Request) -> None:
        if not _allowed(request.headers.get("authorization"), token):
            raise AopError("unauthorized", 401)

    @asynccontextmanager
    async def lifespan(app):
        async with server.session_manager.run():
            yield
        svc.close()

    app = FastAPI(title="mockup-generate-fullprint", lifespan=lifespan)
    app.state.aop = svc

    @app.exception_handler(AopError)
    async def _refused(request, exc: AopError):
        return JSONResponse({"error": exc.message}, status_code=exc.status)

    app.include_router(api.make_router(lambda request: request.app.state.aop, dependencies=[Depends(auth)]))

    api.editor_route(app, "/editor")

    @app.get("/", include_in_schema=False)
    async def home():
        from fastapi.responses import RedirectResponse
        return RedirectResponse("/app")

    @app.get("/health")
    async def health():
        return {"ok": True}

    # no token: only a localhost Host (no DNS rebinding from a web page); a token is the guard otherwise
    security = (TransportSecuritySettings(enable_dns_rebinding_protection=False) if token else
                TransportSecuritySettings(allowed_hosts=["127.0.0.1:*", "localhost:*", "127.0.0.1", "localhost"],
                                          allowed_origins=["http://127.0.0.1:*", "http://localhost:*"]))
    sub = server.streamable_http_app(streamable_http_path="/mcp", stateless_http=True, json_response=True,
                                     transport_security=security)
    app.router.routes.extend(sub.routes)
    return app

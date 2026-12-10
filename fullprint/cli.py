"""`fullprint`: the full-print (all-over-print, cut-and-sew) mockup tool - serve, import, print-template, render."""
import argparse
import json
import os
from pathlib import Path


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fullprint", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    root_help = "templates + job files (default MOCKGEN_AOP_DIR or jobs/aop)"
    serve = sub.add_parser("serve", help="the REST API + web app (/app) + MCP (/mcp), no database")
    serve.add_argument("--port", type=int, default=8090)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--root", type=Path, default=None, help=root_help)
    serve.add_argument("--read-root", type=Path, action="append", default=[],
                       help="a folder local image paths may be read from (repeatable; default none)")
    serve.add_argument("--token", default=None, help="require Authorization: Bearer <token> (or MOCKGEN_AOP_TOKEN)")
    serve.add_argument("--reload", action="store_true", help="dev: restart on code changes under fullprint/")
    imp = sub.add_parser("import", help="register a template JSON (its relative paths read from its folder)")
    imp.add_argument("template", type=Path)
    imp.add_argument("--root", type=Path, default=None, help=root_help)
    pt = sub.add_parser("print-template", help="split a printer's template PSD (AOP-<kind>-template.psd) into "
                                               "<root>/print-templates/<kind>/: seam boxes, overlays, sample design; or a "
                                               "flat PNG of the pieces with --kind cap")
    pt.add_argument("psd", type=Path, nargs="+")
    pt.add_argument("--kind", default=None, help="default: from the file name (AOP-<kind>-template.psd)")
    pt.add_argument("--root", type=Path, default=None, help=root_help)
    rend = sub.add_parser("render", help="render one mockup of a registered template to a PNG")
    rend.add_argument("template_id")
    rend.add_argument("--design", required=True, help="design JSON, e.g. '{\"mode\":\"pattern\",\"image\":"
                                                      "\"docs/samples/pattern.png\",\"tile\":18}'")
    rend.add_argument("--color", default=None)
    rend.add_argument("--out", type=Path, default=Path("fullprint-mockup.png"))
    rend.add_argument("--root", type=Path, default=None, help=root_help)
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    root = args.root or Path(os.environ.get("MOCKGEN_AOP_DIR") or "jobs/aop")
    if args.cmd == "serve":
        import uvicorn

        from fullprint.server import create_app

        token = args.token or os.environ.get("MOCKGEN_AOP_TOKEN") or None
        if not token and args.host not in ("127.0.0.1", "localhost"):
            raise SystemExit("a server on a public address needs --token (or MOCKGEN_AOP_TOKEN)")
        if args.reload:  # uvicorn reloads an import string: hand the options over through the environment
            os.environ["FULLPRINT_SERVE"] = json.dumps({"root": str(root), "read_roots": [str(r) for r in args.read_root],
                                                        "token": token})
            uvicorn.run("fullprint.server:app_from_env", factory=True, host=args.host, port=args.port, reload=True,
                        timeout_graceful_shutdown=2,  # an open MCP stream would hold a reload forever
                        reload_dirs=[str(Path(__file__).parent)])
            return 0
        uvicorn.run(create_app(root, args.read_root, token), host=args.host, port=args.port)
        return 0
    if args.cmd == "print-template":
        from fullprint.printfile import OUTLINE_KINDS, import_outline_png, import_psd

        for psd in args.psd:
            if psd.suffix.lower() == ".png":
                if args.kind not in OUTLINE_KINDS:
                    raise SystemExit(f"a PNG template needs --kind {' | '.join(OUTLINE_KINDS)}")
                spec = import_outline_png(psd, root, args.kind)
            else:
                spec = import_psd(psd, root, args.kind if len(args.psd) == 1 else None)
            print(f"{spec['kind']}: {', '.join(spec['pieces'])} -> {root / 'print-templates' / spec['kind']}")
        return 0
    from fullprint.service import AopError, Service

    svc = Service(root, [Path.cwd()])
    try:
        if args.cmd == "import":
            body = json.loads(args.template.read_text())
            print(json.dumps(svc.create_template(body, base=args.template.parent), indent=1))
        else:
            data, ms = svc.render({"templateId": args.template_id, "design": json.loads(args.design),
                                   "color": args.color})
            args.out.write_bytes(data)
            print(f"{args.out} ({ms:.0f} ms)")
    except AopError as exc:
        raise SystemExit(f"error: {exc.message}")
    finally:
        svc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

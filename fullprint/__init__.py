"""All-over-print (cut-and-sew) mockups: from one garment photo to mockups and print files, 0đ (no AI call).

- `template.py`: the template (photo, pieces as z-ordered layers with outline / mesh / pins / placement / blocks,
  seam links) and the per-layer rasterisation (photo pixel -> design-canvas point / piece uv).
- `segment.py`: garment vs background (GrabCut, skin out) and the shadow / highlight maps (any garment colour).
- `geometry.py`: the outline snap (magnetic lasso), the mesh fitted to an outline, the ARAP pin solve, seam links.
- `blocks.py`: real pattern blocks from SVG / DXF (cut line, notches).
- `render.py`: designs (pattern / artwork / perPiece / checker), the mockup, previews, print files.
- `service.py`: templates on disk (draft + published versions), editing, image sources, jobs, batch.
- `api.py` / `mcp_tools.py` / `static/editor.html`: the REST routes, the MCP tools and the web editor.
- `server.py`: the standalone app (`fullprint serve`); `mockgen service` mounts the same routes, tools and editor.
See docs/README.md."""

// Warp grid ("lưới", like Photoshop's warp): a grid of points over one piece, drawn on the mockup; dragging a point
// moves the design under it to where it is dropped, the cloth round it follows smoothly (the server's ARAP solve with
// pins: PUT /templates/{id}/pieces/{piece}/pins, src = piece uv, dst = photo px), the piece's outline stays put.
// Edits go to the draft (the preview renders the draft); "Lưu lưới" publishes them.
// A drag shows at once: the image under the grid is bent here (each cell's two triangles, piecewise affine from where
// the points were when the image was drawn to where they are now, the neighbours following with a falloff); the
// server's smooth solve replaces it when it comes. Drags never wait for it: the latest pins go once it is free.
//
// AopWarp.open(host, {api, blobUrl, templateId, piece, body: () => render request body or null, onSaved})
window.AopWarp = (() => {
  const css = `
  .aw { display: flex; flex-direction: column; gap: 8px; height: 100%; }
  .aw-bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .aw-bar .sp { flex: 1; } .aw-bar .msg { font-size: 12px; opacity: .8; }
  .aw-stage { position: relative; flex: 1; min-height: 420px; background: #1e1e1e; border-radius: 10px; overflow: hidden; }
  .aw-stage canvas { position: absolute; inset: 0; width: 100%; height: 100%; touch-action: none; }
  .aw-hint { position: absolute; left: 10px; bottom: 8px; color: #ddd; background: #0009; padding: 4px 8px; border-radius: 6px; font-size: 12px; pointer-events: none; }`;
  let styled = false;

  function open(host, o) {
    if (host._awOff) host._awOff();  // opened again on the same host (another piece): the old one's listeners go
    if (!styled) { const s = document.createElement('style'); s.textContent = css; document.head.appendChild(s); styled = true; }
    host.innerHTML = `<div class="aw">
      <div class="aw-bar"><b>Lưới · ${o.title || o.piece}</b>
        <label>Ô lưới <select data-k="n"><option>4</option><option>6</option><option selected>8</option><option>10</option><option>14</option></select></label>
        <button data-k="undo" title="Hoàn tác (Ctrl+Z)">↶ Hoàn tác</button><button data-k="redo" title="Làm lại (Ctrl+Shift+Z / Ctrl+Y)">↷ Làm lại</button><button data-k="reset">Đặt lại</button>
        <span class="sp"></span><span class="msg" data-k="msg"></span>
        <button data-k="save" class="primary">Lưu lưới</button><button data-k="close">Đóng</button></div>
      <div class="aw-stage"><canvas></canvas><div class="aw-hint">Kéo điểm: design uốn ngay · mép mảnh giữ nguyên · thả chuột thì máy làm mượt lại (kéo tiếp không cần chờ)</div></div></div>`;
    const q = k => host.querySelector(`[data-k="${k}"]`), cv = host.querySelector('canvas'), ctx = cv.getContext('2d');
    const say = m => q('msg').textContent = m;
    let layer = null, img = null, scale = 1, ox = 0, oy = 0, nodes = [], pins = [], hist = [], fut = [], drag = null, busy = false, dirty = false;
    let srcPos = new Map(), again = false, queued = false;  // the points where the shown image has them; a newer edit waiting
    const nkey = nd => nd.i + ',' + nd.j;

    async function loadLayer() {
      const t = await o.api('GET', `/templates/${o.templateId}`);
      layer = t.layers.find(l => l.piece === o.piece);
      pins = (layer.pins || []).map(p => ({src: p.src.slice(), dst: p.dst.slice()}));
    }
    // a piece uv (0..1 of its rest box) -> photo px, through the mesh (rest triangle -> solved points)
    function uvToPhoto(u, v) {
      const m = layer.mesh, R = m.rest, P = m.points;
      let lx = Infinity, ly = Infinity, hx = -Infinity, hy = -Infinity;
      for (const [x, y] of R) { lx = Math.min(lx, x); ly = Math.min(ly, y); hx = Math.max(hx, x); hy = Math.max(hy, y); }
      const tx = lx + u * (hx - lx), ty = ly + v * (hy - ly);
      for (const [a, b, c] of m.triangles) {
        const [ax, ay] = R[a], [bx, by] = R[b], [cx, cy] = R[c];
        const d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy); if (Math.abs(d) < 1e-12) continue;
        const w1 = ((by - cy) * (tx - cx) + (cx - bx) * (ty - cy)) / d, w2 = ((cy - ay) * (tx - cx) + (ax - cx) * (ty - cy)) / d, w3 = 1 - w1 - w2;
        if (w1 >= -1e-6 && w2 >= -1e-6 && w3 >= -1e-6)
          return [w1 * P[a][0] + w2 * P[b][0] + w3 * P[c][0], w1 * P[a][1] + w2 * P[b][1] + w3 * P[c][1]];
      }
      return null;  // outside the piece
    }
    function buildNodes() {
      const n = +q('n').value; nodes = [];
      for (let j = 0; j <= n; j++) for (let i = 0; i <= n; i++) {
        const u = i / n, v = j / n, p = uvToPhoto(u, v);
        if (p) nodes.push({u, v, i, j, p});
      }
      for (const pin of pins) {  // pins off the grid (another size, older edits) stay draggable too
        if (!nodes.some(nd => Math.abs(nd.u - pin.src[0]) < 1e-4 && Math.abs(nd.v - pin.src[1]) < 1e-4))
          nodes.push({u: pin.src[0], v: pin.src[1], i: -1, j: -1, p: pin.dst.slice()});
      }
      for (const nd of nodes) { const pin = pins.find(x => Math.abs(x.src[0] - nd.u) < 1e-4 && Math.abs(x.src[1] - nd.v) < 1e-4); nd.pinned = !!pin; if (pin) nd.p = pin.dst.slice(); }
    }
    const snapshot = () => { srcPos = new Map(nodes.filter(nd => nd.i >= 0).map(nd => [nkey(nd), nd.p.slice()])); };
    async function render() {
      const b = await o.body(); if (!b) { say('Chọn một design cho mảnh này trước'); return; }
      say('đang vẽ…');
      const res = await o.api('POST', '/render', {...b, version: 'draft'}, true);
      const u = URL.createObjectURL(await res.blob()); const im = new Image(); im.src = u; await im.decode();
      if (img) URL.revokeObjectURL(img.src); img = im; snapshot(); say(dirty ? 'chưa lưu' : ''); draw();
    }
    function fit() {
      const r = cv.getBoundingClientRect(), dpr = devicePixelRatio || 1;
      cv.width = r.width * dpr; cv.height = r.height * dpr;
      if (!img) return;
      // zoom to the piece: its nodes' box with a margin, but the whole photo when that is smaller anyway
      const pts = layer.mesh.points, xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);  // the whole piece in view
      const k0 = img.naturalWidth / (o.photoW || img.naturalWidth);  // preview px per photo px
      let bx0 = Math.min(...xs), by0 = Math.min(...ys), bx1 = Math.max(...xs), by1 = Math.max(...ys);
      const m = Math.max(bx1 - bx0, by1 - by0) * 0.08; bx0 -= m; by0 -= m; bx1 += m; by1 += m;
      scale = Math.min(r.width / ((bx1 - bx0) * k0), r.height / ((by1 - by0) * k0)) * k0;
      ox = r.width / 2 - (bx0 + bx1) / 2 * scale; oy = r.height / 2 - (by0 + by1) / 2 * scale;
    }
    // one triangle of the image, from where its corners were (s, photo px) to where they are (d)
    function tri(pw, ph, s0, s1, s2, d0, d1, d2) {
      const den = (s1[0] - s0[0]) * (s2[1] - s0[1]) - (s2[0] - s0[0]) * (s1[1] - s0[1]); if (Math.abs(den) < 1e-9) return;
      const a = ((d1[0] - d0[0]) * (s2[1] - s0[1]) - (d2[0] - d0[0]) * (s1[1] - s0[1])) / den,
        c = ((d2[0] - d0[0]) * (s1[0] - s0[0]) - (d1[0] - d0[0]) * (s2[0] - s0[0])) / den,
        b = ((d1[1] - d0[1]) * (s2[1] - s0[1]) - (d2[1] - d0[1]) * (s1[1] - s0[1])) / den,
        d = ((d2[1] - d0[1]) * (s1[0] - s0[0]) - (d1[1] - d0[1]) * (s2[0] - s0[0])) / den;
      const e = d0[0] - a * s0[0] - c * s0[1], f = d0[1] - b * s0[0] - d * s0[1];
      const cx = (d0[0] + d1[0] + d2[0]) / 3, cy = (d0[1] + d1[1] + d2[1]) / 3, g = q => [q[0] + (q[0] - cx) * 0.02, q[1] + (q[1] - cy) * 0.02];
      ctx.save(); ctx.beginPath(); ctx.moveTo(...g(d0)); ctx.lineTo(...g(d1)); ctx.lineTo(...g(d2)); ctx.closePath(); ctx.clip();
      ctx.transform(a, b, c, d, e, f); ctx.drawImage(img, 0, 0, pw, ph); ctx.restore();
    }
    function draw() { if (queued) return; queued = true; requestAnimationFrame(() => { queued = false; drawNow(); }); }
    function drawNow() {
      const dpr = devicePixelRatio || 1; ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, cv.width, cv.height);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (img) {
        const pw = o.photoW || img.naturalWidth, ph = img.naturalHeight / img.naturalWidth * pw;
        ctx.drawImage(img, ox, oy, pw * scale, ph * scale);
        const moved = nodes.some(nd => { const s = srcPos.get(nkey(nd)); return nd.i >= 0 && s && (s[0] !== nd.p[0] || s[1] !== nd.p[1]); });
        if (moved) {  // the cells around the moved points, bent here until the server's solve comes back
          ctx.save(); ctx.translate(ox, oy); ctx.scale(scale, scale);
          const at = new Map(nodes.filter(nd => nd.i >= 0).map(nd => [nkey(nd), nd]));
          for (const nd of at.values()) {
            const q = [nd, at.get((nd.i + 1) + ',' + nd.j), at.get((nd.i + 1) + ',' + (nd.j + 1)), at.get(nd.i + ',' + (nd.j + 1))];
            if (q.some(x => !x || !srcPos.has(nkey(x)))) continue;
            if (!q.some(x => { const s = srcPos.get(nkey(x)); return s[0] !== x.p[0] || s[1] !== x.p[1]; })) continue;
            const S = q.map(x => srcPos.get(nkey(x))), D = q.map(x => x.p);
            tri(pw, ph, S[0], S[1], S[2], D[0], D[1], D[2]); tri(pw, ph, S[0], S[2], S[3], D[0], D[2], D[3]);
          }
          ctx.restore();
        }
      }
      const S = p => [ox + p[0] * scale, oy + p[1] * scale];
      const n = +q('n').value, at = (i, j) => nodes.find(nd => nd.i === i && nd.j === j);
      ctx.strokeStyle = 'rgba(80,160,255,.85)'; ctx.lineWidth = 1.2;
      for (const nd of nodes) {
        if (nd.i < 0) continue;
        for (const [di, dj] of [[1, 0], [0, 1]]) { const o2 = at(nd.i + di, nd.j + dj); if (!o2 || nd.i + di > n || nd.j + dj > n) continue;
          const a = S(nd.p), b = S(o2.p); ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke(); }
      }
      for (const nd of nodes) {
        const [x, y] = S(nd.p); ctx.beginPath(); ctx.arc(x, y, nd === drag?.node ? 7 : 5.5, 0, 7);
        ctx.fillStyle = nd.pinned ? '#ffb020' : '#fff'; ctx.fill(); ctx.strokeStyle = '#1d4ed8'; ctx.lineWidth = 2; ctx.stroke();
      }
    }
    const toPhoto = e => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left - ox) / scale, (e.clientY - r.top - oy) / scale]; };
    cv.onpointerdown = e => {
      const p = toPhoto(e); let best = null, bd = 12 / scale;
      for (const nd of nodes) { const d = Math.hypot(nd.p[0] - p[0], nd.p[1] - p[1]); if (d < bd) { bd = d; best = nd; } }
      if (!best) return; cv.setPointerCapture(e.pointerId);
      // the points round it follow (falloff over ~2 cells of the grid), not the pinned ones or the outline's
      const n = +q('n').value, R = 2.2 / n, near = [];
      for (const nd of nodes) { if (nd === best || nd.pinned || nd.i < 0) continue;
        const r = Math.hypot(nd.u - best.u, nd.v - best.v) / R; if (r < 1) near.push({nd, w: (1 - r * r) ** 2, from: nd.p.slice()}); }
      drag = {node: best, from: best.p.slice(), near}; draw();
    };
    cv.onpointermove = e => {
      if (!drag) { cv.style.cursor = 'default'; return; }
      const p = toPhoto(e), dx = p[0] - drag.from[0], dy = p[1] - drag.from[1];
      drag.node.p = p; for (const {nd, w, from} of drag.near) nd.p = [from[0] + dx * w, from[1] + dy * w]; draw();
    };
    cv.onpointerup = async () => {
      if (!drag) return; const drag0 = drag, nd = drag.node, moved = Math.hypot(nd.p[0] - drag.from[0], nd.p[1] - drag.from[1]) > 0.5; drag = null;
      if (!moved) { for (const {nd, from} of drag0.near) nd.p = from; draw(); return; }
      hist.push(pins.map(p => ({src: p.src.slice(), dst: p.dst.slice()}))); fut = [];
      pins = pins.filter(x => !(Math.abs(x.src[0] - nd.u) < 1e-4 && Math.abs(x.src[1] - nd.v) < 1e-4));
      pins.push({src: [nd.u, nd.v], dst: [Math.round(nd.p[0] * 10) / 10, Math.round(nd.p[1] * 10) / 10]});
      await apply();
    };
    async function apply() {  // the latest pins to the server; an edit made meanwhile goes right after (no waiting)
      dirty = true;
      if (busy) { again = true; return; }
      busy = true;
      do {
        again = false; say('đang uốn…');
        try {
          await o.api('PUT', `/templates/${o.templateId}/pieces/${o.piece}/pins`, {pins: pins.map(p => ({src: p.src, dst: p.dst})), anchorOutline: true});
          if (again) continue;  // a newer edit: skip drawing this one
          await loadLayer();
          if (drag || again) continue;  // the user is dragging: its pointerup sends again (and redraws)
          buildNodes(); await render();
        } catch (e) { say('Lỗi: ' + e.message); }
      } while (again);
      busy = false;
    }
    q('undo').onclick = async () => { if (!hist.length) return; fut.push(pins); pins = hist.pop(); await apply(); };
    q('redo').onclick = async () => { if (!fut.length) return; hist.push(pins); pins = fut.pop(); await apply(); };
    q('reset').onclick = async () => { if (!pins.length) return; hist.push(pins); fut = []; pins = []; await apply(); };
    q('n').onchange = () => { buildNodes(); snapshot(); fit(); draw(); };
    q('save').onclick = async () => {
      if (busy) return; busy = true; say('đang lưu…');
      try { await o.api('POST', `/templates/${o.templateId}/publish`, {note: `lưới ${o.piece}`}); dirty = false; say('✓ đã lưu'); o.onSaved && o.onSaved(); }
      catch (e) { say('Lỗi: ' + e.message); }
      busy = false;
    };
    q('close').onclick = () => { if (dirty && !confirm('Lưới chưa lưu — đóng vẫn giữ trong bản nháp. Đóng?')) return; host._awOff && host._awOff(); host.innerHTML = ''; o.onClose && o.onClose(); };
    const key = e => {
      if (!(e.ctrlKey || e.metaKey) || !host.isConnected || !host.querySelector('.aw')) return;
      const kk = e.key.toLowerCase();
      if (kk === 'z') { e.preventDefault(); q(e.shiftKey ? 'redo' : 'undo').click(); }
      else if (kk === 'y') { e.preventDefault(); q('redo').click(); }
    };
    addEventListener('keydown', key);
    const ro = new ResizeObserver(() => { fit(); draw(); }); ro.observe(host.querySelector('.aw-stage'));
    host._awOff = () => { removeEventListener('keydown', key); ro.disconnect(); host._awOff = null; };
    (async () => { try { await loadLayer(); buildNodes(); await render(); fit(); draw(); } catch (e) { say('Lỗi: ' + e.message); } })();
  }
  return {open};
})();

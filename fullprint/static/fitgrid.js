// Step 3 "Ghép template": one piece of the printer's template (its box of structure.jpg: seams, numbered grid) is
// the background, warped by a lattice of nodes; the mockup's piece (its cut-out of the photo) lies on top, see-through.
// Dragging the nodes lays the template on the piece - each cell's two triangles piecewise affine, drawn at once.
// The machine places the nodes first (the seam outline fitted to the piece's outline); "Lưu" keeps the grid as this
// piece's fit: every design of the template follows it (GET|PUT /templates/{id}/print-grid/{piece}).
//
// AopFitGrid.open(host, {api, blobUrl, templateId, piece, title, onSaved})
window.AopFitGrid = (() => {
  const css = `
  .fg { display: flex; flex-direction: column; gap: 8px; height: 100%; }
  .fg-bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: 13px; }
  .fg-bar .sp { flex: 1; } .fg-bar .msg { font-size: 12px; opacity: .8; }
  .fg-bar input[type=range] { width: 90px; vertical-align: middle; }
  .fg-stage { position: relative; flex: 1; min-height: 420px; background: #2a2a2a; border-radius: 10px; overflow: hidden; }
  .fg-stage canvas { position: absolute; inset: 0; width: 100%; height: 100%; touch-action: none; cursor: grab; }
  .fg-hint { position: absolute; left: 10px; bottom: 8px; color: #ddd; background: #0009; padding: 4px 8px; border-radius: 6px; font-size: 12px; pointer-events: none; }`;
  let styled = false, tplCache = {};

  function open(host, o) {
    if (host._fgOff) host._fgOff();
    if (!styled) { const s = document.createElement('style'); s.textContent = css; document.head.appendChild(s); styled = true; }
    host.innerHTML = `<div class="fg">
      <div class="fg-bar"><b>${o.title || o.piece}</b>
        <label>Ô <select data-k="n"><option value="4x6">4×6</option><option value="6x8">6×8</option><option value="8x10">8×10</option><option value="10x14">10×14</option></select></label>
        <label title="Độ trong của mảnh mockup phủ trên template">Mảnh mockup <input type="range" data-k="op" min="0" max="100" value="55"></label>
        <label title="Viền mảnh mockup (đỏ)"><input type="checkbox" data-k="edge" checked> Viền</label>
        <label title="Kéo một điểm thì các điểm quanh nó đi theo trong bán kính này (số ô)">Vùng kéo <input type="range" data-k="rad" min="0" max="30" value="10"></label>
        <button data-k="undo" title="Hoàn tác (Ctrl+Z)">↶ Hoàn tác</button>
        <button data-k="auto" title="Đặt lưới về vị trí máy tự ghép">Máy tự ghép lại</button>
        <span class="sp"></span><span class="msg" data-k="msg"></span>
        <button data-k="save" class="primary">Lưu lưới</button></div>
      <div class="fg-stage"><canvas></canvas><div class="fg-hint">Nền: mảnh template · trên: mảnh mockup (trong suốt) · kéo điểm lưới cho template khớp mảnh · lăn chuột: phóng to · kéo chỗ trống: di chuyển · Shift: chỉ một điểm</div></div></div>`;
    const q = k => host.querySelector(`[data-k="${k}"]`), cv = host.querySelector('canvas'), ctx = cv.getContext('2d');
    const say = m => q('msg').textContent = m;
    let G = null, pts = [], tpl = null, piece = null, edge = null, hist = [], dirty = false, k = 1, ox = 0, oy = 0, drag = null, queued = false, alive = true;

    const off = [];
    const on = (t, ev, fn, opt) => { t.addEventListener(ev, fn, opt); off.push(() => t.removeEventListener(ev, fn, opt)); };
    host._fgOff = () => { alive = false; off.forEach(f => f()); off.length = 0; host._fgOff = null; };

    async function loadTemplate(kind) {  // structure.jpg is the canvas at half size
      if (!tplCache[kind]) tplCache[kind] = new Promise(async (res, rej) => {
        const im = new Image(); im.onload = () => res(im); im.onerror = rej;
        im.src = await o.blobUrl(`/print-templates/${kind}/files/structure.jpg`);
      });
      return tplCache[kind];
    }
    async function loadPiece() {
      let files = []; try { files = await o.api('GET', `/templates/${o.templateId}/layers`); } catch (e) {}
      const f = files.includes(o.piece) ? o.piece : files.find(x => x.startsWith(o.piece) && /^[LR]?\d*$/.test(x.slice(o.piece.length)));
      if (!f) return null;
      return new Promise(async res => { const im = new Image(); im.onload = () => res(im); im.onerror = () => res(null);
        im.src = await o.blobUrl(`/templates/${o.templateId}/layers/${f}`); });
    }
    async function load(n) {
      say('đang tải…');
      const qs = n ? `?cols=${n[0]}&rows=${n[1]}` : '';
      G = await o.api('GET', `/templates/${o.templateId}/print-grid/${o.piece}${qs}`);
      if (!alive) return;
      pts = G.points.map(p => p.slice()); hist = []; dirty = false;
      q('n').value = `${G.cols}x${G.rows}`;
      if (![...q('n').options].some(x => x.value === q('n').value)) q('n').insertAdjacentHTML('beforeend', `<option value="${q('n').value}" selected>${G.cols}×${G.rows}</option>`);
      const [im, pc] = await Promise.all([loadTemplate(G.kind), piece ? piece : loadPiece()]);
      if (!alive) return;
      if (pc && pc !== piece) edge = outline(pc);
      piece = pc;
      // the piece's box of the template, at the structure picture's scale
      const sc = im.naturalWidth / G.canvas[0], [x, y, w, h] = G.crop;
      tpl = document.createElement('canvas'); tpl.width = Math.max(1, Math.round(w * sc)); tpl.height = Math.max(1, Math.round(h * sc));
      tpl.getContext('2d').drawImage(im, x * sc, y * sc, w * sc, h * sc, 0, 0, tpl.width, tpl.height);
      fitView(); say(G.saved ? 'lưới đã lưu' : 'máy tự ghép (chưa lưu)'); draw();
    }
    function outline(im) {  // the piece's edge in red (alpha 50% crossed), drawn over everything
      const w = im.naturalWidth, h = im.naturalHeight, c = document.createElement('canvas'); c.width = w; c.height = h;
      const x = c.getContext('2d'); x.drawImage(im, 0, 0);
      const a = x.getImageData(0, 0, w, h), d = a.data, out = x.createImageData(w, h), o2 = out.data, r = Math.max(1, Math.round(w / 900));
      const A = (i, j) => (i < 0 || j < 0 || i >= w || j >= h) ? 0 : d[(j * w + i) * 4 + 3];
      for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
        if (A(i, j) < 128) continue;
        if (A(i - r, j) < 128 || A(i + r, j) < 128 || A(i, j - r) < 128 || A(i, j + r) < 128) {
          const n = (j * w + i) * 4; o2[n] = 255; o2[n + 1] = 40; o2[n + 2] = 40; o2[n + 3] = 255;
        }
      }
      x.clearRect(0, 0, w, h); x.putImageData(out, 0, 0); return c;
    }
    function fitView() {
      const r = cv.getBoundingClientRect(), dpr = devicePixelRatio || 1;
      cv.width = Math.max(1, r.width * dpr); cv.height = Math.max(1, r.height * dpr);
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      for (const [x, y] of pts) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
      const pad = 40;
      k = Math.min((r.width - 2 * pad) / Math.max(x1 - x0, 1), (r.height - 2 * pad) / Math.max(y1 - y0, 1));
      ox = (r.width - (x1 - x0) * k) / 2 - x0 * k; oy = (r.height - (y1 - y0) * k) / 2 - y0 * k;
    }
    const idx = (i, j) => j * (G.cols + 1) + i;
    function tri(s0, s1, s2, d0, d1, d2) {  // the template triangle s (tpl px) drawn onto d (photo px)
      const den = (s1[0] - s0[0]) * (s2[1] - s0[1]) - (s2[0] - s0[0]) * (s1[1] - s0[1]); if (Math.abs(den) < 1e-9) return;
      const a = ((d1[0] - d0[0]) * (s2[1] - s0[1]) - (d2[0] - d0[0]) * (s1[1] - s0[1])) / den,
        c = ((d2[0] - d0[0]) * (s1[0] - s0[0]) - (d1[0] - d0[0]) * (s2[0] - s0[0])) / den,
        b = ((d1[1] - d0[1]) * (s2[1] - s0[1]) - (d2[1] - d0[1]) * (s1[1] - s0[1])) / den,
        d = ((d2[1] - d0[1]) * (s1[0] - s0[0]) - (d1[1] - d0[1]) * (s2[0] - s0[0])) / den;
      const e = d0[0] - a * s0[0] - c * s0[1], f = d0[1] - b * s0[0] - d * s0[1];
      const cx = (d0[0] + d1[0] + d2[0]) / 3, cy = (d0[1] + d1[1] + d2[1]) / 3, g = p => [p[0] + (p[0] - cx) * 0.01, p[1] + (p[1] - cy) * 0.01];
      ctx.save(); ctx.beginPath(); ctx.moveTo(...g(d0)); ctx.lineTo(...g(d1)); ctx.lineTo(...g(d2)); ctx.closePath(); ctx.clip();
      ctx.transform(a, b, c, d, e, f); ctx.drawImage(tpl, 0, 0); ctx.restore();
    }
    function draw() { if (queued) return; queued = true; requestAnimationFrame(() => { queued = false; if (alive) drawNow(); }); }
    function drawNow() {
      const dpr = devicePixelRatio || 1;
      ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, cv.width, cv.height);
      if (!G || !tpl) return;
      ctx.setTransform(dpr * k, 0, 0, dpr * k, dpr * ox, dpr * oy);
      const tw = tpl.width / G.cols, th = tpl.height / G.rows;
      for (let j = 0; j < G.rows; j++) for (let i = 0; i < G.cols; i++) {
        const s00 = [i * tw, j * th], s10 = [(i + 1) * tw, j * th], s11 = [(i + 1) * tw, (j + 1) * th], s01 = [i * tw, (j + 1) * th];
        const d00 = pts[idx(i, j)], d10 = pts[idx(i + 1, j)], d11 = pts[idx(i + 1, j + 1)], d01 = pts[idx(i, j + 1)];
        tri(s00, s10, s11, d00, d10, d11); tri(s00, s11, s01, d00, d11, d01);
      }
      const op = q('op').value / 100;
      if (piece && op > 0) { ctx.globalAlpha = op; ctx.drawImage(piece, 0, 0); ctx.globalAlpha = 1; }
      if (edge && q('edge').checked) ctx.drawImage(edge, 0, 0);
      // the lattice
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const S = p => [p[0] * k + ox, p[1] * k + oy];
      ctx.lineWidth = 1; ctx.strokeStyle = 'rgba(0,170,255,.9)'; ctx.beginPath();
      for (let j = 0; j <= G.rows; j++) for (let i = 0; i <= G.cols; i++) {
        const p = S(pts[idx(i, j)]);
        if (i < G.cols) { ctx.moveTo(...p); ctx.lineTo(...S(pts[idx(i + 1, j)])); }
        if (j < G.rows) { ctx.moveTo(...p); ctx.lineTo(...S(pts[idx(i, j + 1)])); }
      }
      ctx.stroke();
      for (let n = 0; n < pts.length; n++) {
        const [x, y] = S(pts[n]);
        ctx.beginPath(); ctx.arc(x, y, drag && drag.n === n ? 6 : 4.5, 0, 7);
        ctx.fillStyle = drag && drag.n === n ? '#ff3b30' : '#fff'; ctx.fill(); ctx.strokeStyle = '#0a84ff'; ctx.lineWidth = 2; ctx.stroke();
      }
    }
    const toPhoto = ev => { const r = cv.getBoundingClientRect(); return [(ev.clientX - r.left - ox) / k, (ev.clientY - r.top - oy) / k]; };
    on(cv, 'pointerdown', ev => {
      if (!G) return;
      const r = cv.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
      let best = -1, bd = 12 * 12;
      pts.forEach((p, n) => { const dx = p[0] * k + ox - mx, dy = p[1] * k + oy - my, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = n; } });
      cv.setPointerCapture(ev.pointerId);
      if (best < 0) { drag = {pan: true, x: mx, y: my, ox, oy}; cv.style.cursor = 'grabbing'; return; }
      hist.push(pts.map(p => p.slice())); if (hist.length > 60) hist.shift();
      const rad = ev.shiftKey ? 0 : q('rad').value / 10, bi = best % (G.cols + 1), bj = Math.floor(best / (G.cols + 1));
      const wts = pts.map((_, n) => {  // the neighbours follow, a smooth falloff over `rad` cells
        if (n === best) return 1; if (!rad) return 0;
        const d = Math.hypot(n % (G.cols + 1) - bi, Math.floor(n / (G.cols + 1)) - bj);
        return d >= rad + 1 ? 0 : 0.5 * (1 + Math.cos(Math.PI * d / (rad + 1)));
      });
      drag = {n: best, start: toPhoto(ev), base: pts.map(p => p.slice()), wts};
      draw();
    });
    on(cv, 'pointermove', ev => {
      if (!drag) return;
      if (drag.pan) { const r = cv.getBoundingClientRect(); ox = drag.ox + ev.clientX - r.left - drag.x; oy = drag.oy + ev.clientY - r.top - drag.y; draw(); return; }
      const [x, y] = toPhoto(ev), dx = x - drag.start[0], dy = y - drag.start[1];
      pts = drag.base.map((p, n) => drag.wts[n] ? [p[0] + dx * drag.wts[n], p[1] + dy * drag.wts[n]] : p);
      dirty = true; say('chưa lưu'); draw();
    });
    const up = () => { if (drag && drag.pan) cv.style.cursor = ''; drag = null; draw(); };
    on(cv, 'pointerup', up); on(cv, 'pointercancel', up);
    on(cv, 'wheel', ev => {
      ev.preventDefault();
      const r = cv.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top, f = Math.exp(-ev.deltaY * 0.0015);
      ox = mx - (mx - ox) * f; oy = my - (my - oy) * f; k *= f; draw();
    }, {passive: false});
    on(window, 'resize', () => { const r = cv.getBoundingClientRect(), dpr = devicePixelRatio || 1; cv.width = r.width * dpr; cv.height = r.height * dpr; draw(); });
    on(window, 'keydown', ev => { if ((ev.ctrlKey || ev.metaKey) && ev.key === 'z' && host.isConnected) { ev.preventDefault(); undo(); } });
    function undo() { if (!hist.length) return; pts = hist.pop(); dirty = true; say('chưa lưu'); draw(); }
    q('undo').onclick = undo;
    q('op').oninput = draw; q('edge').onchange = draw;
    q('auto').onclick = () => { if (!G) return; hist.push(pts.map(p => p.slice())); pts = G.auto.map(p => p.slice()); dirty = true; say('máy tự ghép (chưa lưu)'); draw(); };
    q('n').onchange = () => {
      if (dirty && !confirm('Đổi số ô sẽ bỏ các chỉnh chưa lưu. Tiếp tục?')) { q('n').value = `${G.cols}x${G.rows}`; return; }
      load(q('n').value.split('x').map(Number)).catch(e => say(e.message));
    };
    q('save').onclick = async () => {
      say('đang lưu…');
      try {
        await o.api('PUT', `/templates/${o.templateId}/print-grid/${o.piece}`, {cols: G.cols, rows: G.rows, points: pts});
        await o.api('POST', `/templates/${o.templateId}/publish`, {note: `ghép template ${o.piece}`});  // all mockups / runs use it
        G.saved = true; dirty = false; say('đã lưu'); o.onSaved && o.onSaved();
      } catch (e) { say(e.message); }
    };
    load().catch(e => say(e.message));
    return {get dirty() { return dirty; }, close: () => host._fgOff && host._fgOff()};
  }
  return {open};
})();

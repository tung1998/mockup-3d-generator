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
.fg-dims { position: relative; display: inline-flex; align-items: center; }
.fg-dims { gap: 4px; }
.fg-dims input { width: 52px; text-align: center; -moz-appearance: textfield; }
.fg-dims input::-webkit-inner-spin-button, .fg-dims input::-webkit-outer-spin-button { -webkit-appearance: none; margin: 0; }
.fg-dims .x { color: var(--txt-2); }
.fg-dims > button { height: 26px; min-width: 0; padding: 0 6px; border: 0 !important; background: transparent !important; box-shadow: none; color: var(--txt-2); font-size: 12px; }
.fg-dims ul { position: absolute; top: calc(100% + 4px); left: 0; z-index: 50; margin: 0; padding: 4px; list-style: none; min-width: 100%;
  background: var(--panel); border: 1px solid var(--line-2); border-radius: var(--r-2); box-shadow: 0 6px 18px #0008; }
.fg-dims li { padding: 5px 10px; border-radius: var(--r-1); cursor: pointer; white-space: nowrap; } .fg-dims li:hover, .fg-dims li.on { background: var(--sel); }
  .fg-bar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; font-size: 13px; }
  .fg-bar .sp { flex: 1; } .fg-bar .msg { font-size: 12px; opacity: .8; width: 200px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; text-align: right; }
  .fg-bar .info { cursor: help; opacity: .7; padding: 0 4px; }
  .fg-bar input[type=range] { width: 140px; vertical-align: middle; }
  .fg-stage { position: relative; flex: 1; min-height: 420px; background: #2a2a2a; border-radius: 10px; overflow: hidden; }
  .fg-stage canvas { position: absolute; inset: 0; width: 100%; height: 100%; touch-action: none; cursor: grab; }
  .fg-pop { position: absolute; z-index: 20; display: flex; gap: 4px; padding: 4px; background: var(--bg-2, #1e1e1e); border: 1px solid var(--line-2, #444); border-radius: 8px; box-shadow: 0 6px 18px #0008; }
  .fg-pop button { font-size: 12px; padding: 4px 10px; }
  .fg-seg { display: inline-flex; border-radius: 7px; overflow: hidden; border: 1px solid #0003; }
  .fg-seg button { border: 0; border-radius: 0; margin: 0; }
  .fg-seg button.on { background: #0a84ff; color: #fff; }
`;
  let styled = false, tplCache = {};

  function open(host, o) {
    if (host._fgOff) host._fgOff();
    if (!styled) { const s = document.createElement('style'); s.textContent = css; document.head.appendChild(s); styled = true; }
    host.innerHTML = `<div class="fg">
      <div class="fg-bar"><b>${o.title || o.piece}</b>
        <span class="fg-seg"><button data-k="k-lat" title="Lưới ô vuông: cột × hàng; bấm đúp lên cạnh để thêm cả cột / hàng">▦ Ô vuông</button><button data-k="k-tri" title="Lưới tam giác: thêm / xoá điểm ở bất kỳ đâu — bấm đúp trong một tam giác hoặc lên một cạnh để thêm điểm, bấm đúp lên điểm để xoá">◭ Tam giác</button></span>
        <label>Ô <span class="fg-dims"><input data-k="nc" type="number" min="1" max="80" title="Số cột (1–80), Enter để áp" aria-label="Số cột"><span class="x">×</span><input data-k="nr" type="number" min="1" max="80" title="Số hàng (1–80), Enter để áp" aria-label="Số hàng"><button type="button" data-k="nList" tabindex="-1" aria-label="Chọn số ô">▾</button><ul data-k="nMenu" hidden></ul></span></label>
        <label title="Lớp mảnh phủ mờ lên template để so: mảnh in đánh số = ảnh lưới tham chiếu (Codex) cắt theo mảnh — số trên đó phải trùng số của template">Lớp mảnh <select data-k="layer"><option value="off">Tắt</option><option value="white">Mảnh trắng</option><option value="ref">Mảnh in đánh số</option></select></label>
        <label title="Độ mờ của lớp mảnh">Độ hiện <input type="range" data-k="op" min="0" max="100" value="50"></label>
        <label title="Viền mảnh mockup (đỏ)"><input type="checkbox" data-k="edge" checked> Viền</label>
        <label data-k="radl" title="Kéo một điểm thì các điểm quanh nó đi theo trong bán kính này (số ô)">Vùng kéo <input type="range" data-k="rad" min="0" max="160" value="50"></label>
        <span data-k="lines" class="fg-seg"><button data-k="straight" title="Các điểm đã chọn nằm thẳng hàng giữa hai điểm đầu cuối của mỗi hàng / cột (giữ khoảng cách tương đối) · phím L">⟋ Thẳng hàng</button><button data-k="curve" title="Uốn các điểm đã chọn theo một đường cong mượt (hai đầu giữ nguyên, khử chỗ gãy khúc) · phím C">⌒ Uốn mượt</button></span>
        <button data-k="bendbtn" title="Cong / giãn / duỗi các hàng, cột và Cầu (phồng như mặt cầu) cho nhóm điểm đã chọn (không chọn: cả lưới) — hai đầu mỗi hàng / cột giữ nguyên · phím B">⌓ Cong / giãn / cầu</button>
        <button data-k="undo" title="Hoàn tác (Ctrl+Z)">↶ Hoàn tác</button><button data-k="redo" title="Làm lại (Ctrl+Shift+Z / Ctrl+Y)">↷ Làm lại</button>
        <button data-k="auto" title="Đặt lưới về vị trí máy tự ghép">Máy tự ghép lại</button>
        <button data-k="flat" title="Lưới phẳng: ô đều, giữ đúng tỉ lệ khung template, phủ kín mảnh mockup">Reset phẳng</button>
        <span class="info" data-k="hint" tabindex="0" role="img">ⓘ</span>
        <span class="sp"></span><span class="msg" data-k="msg"></span>
        <button data-k="save" class="primary">Lưu lưới</button></div>
      <div class="fg-bar" data-k="bendbar" style="display:none">
        <b>⌓</b><span data-k="bendwho" style="opacity:.75"></span>
        <label title="Uốn mỗi hàng thành vòm đối xứng (hai đầu giữ nguyên): kéo phải = giữa hàng xuống, trái = lên">Hàng cong <input type="range" data-k="bR" min="-30" max="30" value="0"></label>
        <label title="Dồn / giãn ô dọc mỗi hàng, đối xứng qua giữa: phải = ô giữa to ra, ô hai bên nhỏ lại; trái = ngược lại">Hàng giãn <input type="range" data-k="sR" min="-80" max="80" value="0"></label>
        <label title="Uốn mỗi cột thành vòm đối xứng: phải = giữa cột sang phải, trái = sang trái">Cột cong <input type="range" data-k="bC" min="-30" max="30" value="0"></label>
        <label title="Dồn / giãn ô dọc mỗi cột: phải = ô giữa cao ra, ô trên dưới thấp lại">Cột giãn <input type="range" data-k="sC" min="-80" max="80" value="0"></label>
        <label title="Duỗi thẳng mỗi hàng (bỏ độ cong, hai đầu giữ nguyên): kéo phải = thẳng hơn">Duỗi hàng <input type="range" data-k="tR" min="0" max="100" value="0"></label>
        <label title="Duỗi thẳng mỗi cột">Duỗi cột <input type="range" data-k="tC" min="0" max="100" value="0"></label>
        <label title="Hiệu ứng mặt cầu trong hình elip của nhóm: phải = phồng (ô giữa to, ô ra mép nhỏ dần), trái = lõm; mép elip giữ nguyên">Cầu <input type="range" data-k="dm" min="-90" max="90" value="0"></label>
        <span data-k="bendval" style="font-size:12px;opacity:.8;min-width:150px"></span>
        <button data-k="bendok" title="Giữ kết quả, đặt các thanh về 0 để chỉnh tiếp">Xong</button></div>
      <div class="fg-stage"><canvas></canvas><div class="fg-pop" data-k="pop" hidden><button data-k="delC">Xoá cột</button><button data-k="delR">Xoá hàng</button></div></div></div>`;
    const q = k => host.querySelector(`[data-k="${k}"]`), cv = host.querySelector('canvas'), ctx = cv.getContext('2d');
    const say = m => q('msg').textContent = m;
    // the undo stack: every new edit pushes onto it and so drops what Ctrl+Shift+Z could redo
    const newHist = () => { const h = []; h.push = function (...a) { fut.length = 0; setTimeout(() => { if (typeof undoBtns === 'function') undoBtns(); }); return Array.prototype.push.apply(this, a); }; return h; };
    let TRI = null;  // triangle mode: {st: each point's template fraction, tris: [a, b, c] point indices}; null = lattice
    let G = null, pts = [], tpl = null, shut = null, dartD = null, piece = null, edge = null, box = null, space = false, hist = newHist(), fut = [], dirty = false, k = 1, ox = 0, oy = 0, drag = null, queued = false, alive = true, mode = 'warp', sel = -1, selAng = -Math.PI / 2, group = null;

    const off = [];
    const on = (t, ev, fn, opt) => { t.addEventListener(ev, fn, opt); off.push(() => t.removeEventListener(ev, fn, opt)); };
    host._fgOff = () => { alive = false; off.forEach(f => f()); off.length = 0; host._fgOff = null; };

    async function loadTemplate(kind) {  // numbered.jpg is the canvas at half size
      if (!tplCache[kind]) tplCache[kind] = new Promise(async (res, rej) => {
        const im = new Image(); im.onload = () => res(im); im.onerror = rej;
        im.src = await o.blobUrl(`/print-templates/${kind}/files/numbered.jpg`);  // the numbered squares (as the preview)
      });
      return tplCache[kind];
    }
    let layerFile = null, refImg = null;
    async function loadPiece() {
      let files = []; try { files = await o.api('GET', `/templates/${o.templateId}/layers`); } catch (e) {}
      const f = files.includes(o.piece) ? o.piece : files.find(x => x.startsWith(o.piece) && /^[LR]?\d*$/.test(x.slice(o.piece.length)));
      if (!f) return null;
      layerFile = f;
      return new Promise(async res => { const im = new Image(); im.onload = () => res(im); im.onerror = () => res(null);
        im.src = await o.blobUrl(`/templates/${o.templateId}/layers/${f}`); });
    }
    async function loadRef() {  // the reference picture (numbered squares, by the image model) cut to the piece
      if (refImg !== null || !layerFile) return refImg;
      refImg = await new Promise(async res => { const im = new Image(); im.onload = () => res(im); im.onerror = () => res(false);
        try { im.src = await o.blobUrl(`/templates/${o.templateId}/layers/${layerFile}?src=ref`); } catch (e) { res(false); } });
      return refImg;
    }
    // the grid size: pick a preset or type cols x rows (1..80 each)
    const DIMS = [[4, 6], [6, 8], [8, 10], [10, 14], [15, 19], [20, 25], [30, 38], [48, 4]];
    const dimTxt = (c, r) => `${c}×${r}`;
    const parseDims = t => { const m = String(t).match(/^\s*(\d{1,2})\s*[x×*,\s]\s*(\d{1,2})\s*$/i); if (!m) return null;
      const n = [+m[1], +m[2]]; return n.every(v => v >= 1 && v <= 80) ? n : null; };
    function showDims() { q('nc').value = G.cols; q('nr').value = G.rows; q('nc').classList.remove('bad'); q('nr').classList.remove('bad'); }
    const typedDims = () => { const n = [+q('nc').value, +q('nr').value]; return n.every(v => Number.isInteger(v) && v >= 1 && v <= 80) ? n : null; };
    // the lattice's column / row fractions on the template (0..1): even, until a line is inserted / removed
    const even = n => Array.from({length: n + 1}, (_, i) => i / n);
    const isEven = f => f.every((v, i) => Math.abs(v - i / (f.length - 1)) < 1e-6);
    const tagged = () => Object.assign(pts.map(p => p.slice()), {dims: [G.cols, G.rows], us: G.us.slice(), vs: G.vs.slice(),
      tri: TRI ? {st: TRI.st.map(p => p.slice()), tris: TRI.tris.map(t => t.slice())} : null});  // an undo step that knows its lattice
    const subdiv = (f, k) => { if (k <= 1) return f; const o = [f[0]]; for (let i = 0; i < f.length - 1; i++) for (let m = 1; m <= k; m++) o.push(f[i] + (f[i + 1] - f[i]) * m / k); return o; };
    // checks.refine_lattice: every cell split fc x fr, the new nodes on Catmull-Rom curves through the old ones (a
    // bend / dome on a block of few cells only moved the nodes apart, the lines between them stayed straight: the
    // person, "đường dẫn không cong ... ít điểm quá")
    const WARP_MIN_CELLS = 16, LATTICE_MAX = 80;
    function catmull(lines, f) {  // lines: arrays of points; each made f times as dense
      return lines.map(L => {
        const n = L.length - 1, e = k => k < 0 ? [2 * L[0][0] - L[1][0], 2 * L[0][1] - L[1][1]] : k > n ? [2 * L[n][0] - L[n - 1][0], 2 * L[n][1] - L[n - 1][1]] : L[k];
        const out = [];
        for (let k = 0; k < n; k++) for (let m = 0; m < f; m++) {
          const t = m / f, p0 = e(k - 1), p1 = e(k), p2 = e(k + 1), p3 = e(k + 2);
          out.push([0, 1].map(d => 0.5 * (2 * p1[d] + (p2[d] - p0[d]) * t + (2 * p0[d] - 5 * p1[d] + 4 * p2[d] - p3[d]) * t * t
            + (3 * p1[d] - p0[d] - 3 * p2[d] + p3[d]) * t * t * t)));
        }
        out.push(L[n].slice()); return out;
      });
    }
    function refineGrid(fc, fr) {  // pts, G.cols / G.rows and the chosen group on the finer lattice
      const C = G.cols + 1;
      let rowsA = []; for (let j = 0; j <= G.rows; j++) rowsA.push(pts.slice(j * C, (j + 1) * C));
      if (fc > 1) rowsA = catmull(rowsA, fc);
      const nc = rowsA[0].length;
      let colsA = []; for (let i = 0; i < nc; i++) colsA.push(rowsA.map(r => r[i]));
      if (fr > 1) colsA = catmull(colsA, fr);
      const nr = colsA[0].length, out = [];
      for (let j = 0; j < nr; j++) for (let i = 0; i < nc; i++) out.push(colsA[i][j]);
      if (group) {
        const [c0, c1, r0, r1] = bendBlock(group), g = [];
        for (let j = r0 * fr; j <= r1 * fr; j++) for (let i = c0 * fc; i <= c1 * fc; i++) g.push(j * nc + i);
        group = g;
      }
      G.us = subdiv(G.us, fc); G.vs = subdiv(G.vs, fr);
      pts = out; G.cols = nc - 1; G.rows = nr - 1; sel = -1; showDims();
    }
    async function load(n) {
      say('đang tải…');
      const qs = n ? `?cols=${n[0]}&rows=${n[1]}` : '';
      G = await o.api('GET', `/templates/${o.templateId}/print-grid/${o.piece}${qs}`);
      if (!alive) return;
      pts = G.points.map(p => p.slice()); hist = newHist(); fut = []; undoBtns(); dirty = false; sel = -1; group = null; G.dims0 = [G.cols, G.rows];
      G.us = G.us || even(G.cols); G.vs = G.vs || even(G.rows);
      TRI = G.tri ? {st: G.tri.st, tris: G.tri.tris} : null;
      if (TRI) pts = G.tri.points.map(p => p.slice());
      showDims(); kindUi();
      const [im, pc] = await Promise.all([loadTemplate(G.kind), piece ? piece : loadPiece()]);
      if (!alive) return;
      if (pc && pc !== piece) { edge = outline(pc); box = alphaBox(pc); }
      piece = pc;
      if (!q('layer').dataset.set) {  // first load: the numbered piece when there is a reference picture
        q('layer').dataset.set = 1;
        const ri = await loadRef(); if (!alive) return;
        q('layer').value = ri ? 'ref' : 'white';
        if (!ri) q('layer').querySelector('option[value="ref"]').disabled = true;
      }
      // the piece's box of the template, at the structure picture's scale
      const sc = im.naturalWidth / G.canvas[0], [x, y, w, h] = G.crop;
      tpl = document.createElement('canvas'); tpl.width = Math.max(1, Math.round(w * sc)); tpl.height = Math.max(1, Math.round(h * sc));
      tpl.getContext('2d').drawImage(im, x * sc, y * sc, w * sc, h * sc, 0, 0, tpl.width, tpl.height);
      shut = G.dart ? dartShut(tpl, sc) : null;
      fitView(); say(G.saved ? 'lưới đã lưu' : 'máy tự ghép (chưa lưu)'); drawNow();
    }
    // a cap front's V dart is sewn shut: the template is drawn with the notch closed (its two sides meet on the
    // centre seam), so a cell across the seam shows the fabric on both sides, not the notch's cut lines
    function dartFrame() {  // printfile._dart_frame
      if (dartD && dartD.G === G) return dartD;
      const A = G.dart.apex, a = G.dart.a, b = G.dart.b, dot = (p, q) => p[0] * q[0] + p[1] * q[1];
      let up = [(a[0] + b[0]) / 2 - A[0], (a[1] + b[1]) / 2 - A[1]]; const l = Math.hypot(...up) || 1; up = [up[0] / l, up[1] / l];
      let n = [-up[1], up[0]]; const va = [a[0] - A[0], a[1] - A[1]], vb = [b[0] - A[0], b[1] - A[1]];
      if (dot(va, n) < 0) n = [-n[0], -n[1]];
      const ta = Math.max(0, dot(va, n) / Math.max(dot(va, up), 1e-9)), tb = Math.max(0, -dot(vb, n) / Math.max(dot(vb, up), 1e-9));
      return (dartD = { G, A, up, n, ta, tb, L: 1.7 * Math.hypot(a[0] - b[0], a[1] - b[1]) });
    }
    function dartMove(p, inverse) {  // canvas px: sew the dart shut (inverse: open it again), as printfile.dart_close
      const D = dartFrame(), v = [p[0] - D.A[0], p[1] - D.A[1]];
      const h = v[0] * D.up[0] + v[1] * D.up[1], t = v[0] * D.n[0] + v[1] * D.n[1], hp = Math.max(h, 0), wa = hp * D.ta, wb = hp * D.tb, L = D.L;
      let nt;
      if (inverse) nt = t >= 0 ? wa + t * (L - wa) / L : -(wb + (-t) * (L - wb) / L);
      else nt = t >= 0 ? Math.max(t - wa, 0) * L / Math.max(L - wa, 1e-6) : -Math.max(-t - wb, 0) * L / Math.max(L - wb, 1e-6);
      return [D.A[0] + h * D.up[0] + nt * D.n[0], D.A[1] + h * D.up[1] + nt * D.n[1]];
    }
    function dartShut(src, sc) {  // the template box with the dart closed (same box, tpl px)
      const w = src.width, h = src.height, [x0, y0] = G.crop;
      const sd = src.getContext('2d').getImageData(0, 0, w, h).data;
      const c = document.createElement('canvas'); c.width = w; c.height = h;
      const cx = c.getContext('2d'), out = cx.createImageData(w, h), od = out.data;
      for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
        const q = dartMove([x0 + (i + 0.5) / sc, y0 + (j + 0.5) / sc], true);
        const u = Math.floor((q[0] - x0) * sc), v = Math.floor((q[1] - y0) * sc);
        if (u < 0 || v < 0 || u >= w || v >= h) continue;
        const a = (v * w + u) * 4, b = (j * w + i) * 4;
        od[b] = sd[a]; od[b + 1] = sd[a + 1]; od[b + 2] = sd[a + 2]; od[b + 3] = sd[a + 3];
      }
      cx.putImageData(out, 0, 0); return c;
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
    function alphaBox(im) {  // the piece's bounding box (photo px) from its alpha
      const w = im.naturalWidth, h = im.naturalHeight, c = document.createElement('canvas'); c.width = w; c.height = h;
      const x = c.getContext('2d'); x.drawImage(im, 0, 0); const d = x.getImageData(0, 0, w, h).data;
      let x0 = w, y0 = h, x1 = -1, y1 = -1;
      for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) if (d[(j * w + i) * 4 + 3] >= 128) {
        if (i < x0) x0 = i; if (i > x1) x1 = i; if (j < y0) y0 = j; if (j > y1) y1 = j;
      }
      return x1 < 0 ? null : [x0, y0, x1 + 1, y1 + 1];
    }
    function flatGrid() {  // an even lattice at the template box's own aspect, covering the piece's box, centred
      let [x0, y0, x1, y1] = box || [Infinity, Infinity, -Infinity, -Infinity];
      if (!box) for (const [x, y] of pts) { x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y); }
      const s = Math.max((x1 - x0) / G.crop[2], (y1 - y0) / G.crop[3]), w = G.crop[2] * s, h = G.crop[3] * s;
      const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
      x0 = cx - w / 2; x1 = cx + w / 2; y0 = cy - h / 2; y1 = cy + h / 2;
      const out = [];
      if (TRI) return TRI.st.map(([u, v]) => [x0 + (x1 - x0) * u, y0 + (y1 - y0) * v]);
      for (let j = 0; j <= G.rows; j++) for (let i = 0; i <= G.cols; i++) out.push([x0 + (x1 - x0) * G.us[i], y0 + (y1 - y0) * G.vs[j]]);
      return out;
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
      ctx.transform(a, b, c, d, e, f); ctx.drawImage(shut || tpl, 0, 0); ctx.restore();
    }
    function draw() { if (queued) return; queued = true; requestAnimationFrame(() => { queued = false; if (alive) drawNow(); }); }
    function drawNow() {
      if (G && q('bendbar').style.display !== 'none' && !bendSt) bendWho();
      const dpr = devicePixelRatio || 1;
      ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, cv.width, cv.height);
      if (!G || !tpl) return;
      ctx.setTransform(dpr * k, 0, 0, dpr * k, dpr * ox, dpr * oy);
      const tw = tpl.width, th = tpl.height, U = G.us, V = G.vs;
      // with a sewn dart the lattice is laid evenly on the template sewn shut (printfile.lattice_open): each cell
      // takes its own square of the closed picture (a node in the notch used to fall onto the seam and the cells
      // round the apex drew a grey smear of it)
      const SH = (u, v) => [u, v];
      if (TRI) for (const [a, b, c] of TRI.tris) tri(SH(TRI.st[a][0] * tw, TRI.st[a][1] * th), SH(TRI.st[b][0] * tw, TRI.st[b][1] * th),
        SH(TRI.st[c][0] * tw, TRI.st[c][1] * th), pts[a], pts[b], pts[c]);
      else for (let j = 0; j < G.rows; j++) for (let i = 0; i < G.cols; i++) {
        const s00 = SH(U[i] * tw, V[j] * th), s10 = SH(U[i + 1] * tw, V[j] * th), s11 = SH(U[i + 1] * tw, V[j + 1] * th), s01 = SH(U[i] * tw, V[j + 1] * th);
        const d00 = pts[idx(i, j)], d10 = pts[idx(i + 1, j)], d11 = pts[idx(i + 1, j + 1)], d01 = pts[idx(i, j + 1)];
        tri(s00, s10, s11, d00, d10, d11); tri(s00, s11, s01, d00, d11, d01);
      }
      const op = q('op').value / 100, lay = q('layer').value, over = lay === 'ref' ? refImg : lay === 'white' ? piece : null;
      if (over && op > 0) { ctx.globalAlpha = op; ctx.drawImage(over, 0, 0); ctx.globalAlpha = 1; }
      if (edge && q('edge').checked) ctx.drawImage(edge, 0, 0);
      // the lattice
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const S = p => [p[0] * k + ox, p[1] * k + oy];
      ctx.lineWidth = 1; ctx.strokeStyle = 'rgba(0,170,255,.9)'; ctx.beginPath();
      if (TRI) for (const [a, b] of triEdges()) { ctx.moveTo(...S(pts[a])); ctx.lineTo(...S(pts[b])); }
      else for (let j = 0; j <= G.rows; j++) for (let i = 0; i <= G.cols; i++) {
        const p = S(pts[idx(i, j)]);
        if (i < G.cols) { ctx.moveTo(...p); ctx.lineTo(...S(pts[idx(i + 1, j)])); }
        if (j < G.rows) { ctx.moveTo(...p); ctx.lineTo(...S(pts[idx(i, j + 1)])); }
      }
      ctx.stroke();
      q('lines').style.display = mode === 'warp' && group && !TRI ? '' : 'none';
      if (mode === 'warp') {
        const inG = group ? new Set(group) : null;
        for (let n = 0; n < pts.length; n++) {
          const [x, y] = S(pts[n]), on = (drag && drag.n === n) || n === sel, g = inG && inG.has(n);
          ctx.beginPath(); ctx.arc(x, y, on || g ? 6 : 4.5, 0, 7);
          ctx.fillStyle = on ? '#ff3b30' : g ? '#ff9f0a' : '#fff'; ctx.fill(); ctx.strokeStyle = '#0a84ff'; ctx.lineWidth = 2; ctx.stroke();
        }
        if (group) drawBox(handles(group));
        if (drag && drag.marq) {  // the selection rectangle being dragged
          const [x0, y0] = drag.a, [x1, y1] = drag.b;
          ctx.fillStyle = 'rgba(255,159,10,.12)'; ctx.fillRect(Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0));
          ctx.strokeStyle = '#ff9f0a'; ctx.lineWidth = 1; ctx.setLineDash([4, 3]);
          ctx.strokeRect(Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0)); ctx.setLineDash([]);
        }
        if (sel >= 0) {  // the twirl handle: a bar out of the chosen node, its knob turns the nodes around it
          const c = S(pts[sel]), kb = knob();
          ctx.strokeStyle = '#ff9f0a'; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(...c); ctx.lineTo(...kb); ctx.stroke();
          ctx.beginPath(); ctx.arc(...kb, 8, 0, 7); ctx.fillStyle = '#ff9f0a'; ctx.fill(); ctx.strokeStyle = '#fff'; ctx.stroke();
          ctx.fillStyle = '#fff'; ctx.font = 'bold 11px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText('↻', ...kb);
        }
        return;
      }
      drawBox(handles());
    }
    function drawBox(H) {  // a transform box (turned with the grid), 8 scale handles, a rotate knob
      ctx.strokeStyle = '#ff9f0a'; ctx.lineWidth = 1.5; ctx.setLineDash([6, 4]); ctx.beginPath();
      [0, 1, 2, 3, 0].forEach((c, i) => { const p = H.pts[c].s; i ? ctx.lineTo(...p) : ctx.moveTo(...p); }); ctx.stroke(); ctx.setLineDash([]);
      ctx.beginPath(); ctx.moveTo(...H.pts[4].s); ctx.lineTo(...H.knob); ctx.stroke();
      for (const h of H.pts) { ctx.fillStyle = '#fff'; ctx.fillRect(h.s[0] - 5, h.s[1] - 5, 10, 10); ctx.strokeRect(h.s[0] - 5, h.s[1] - 5, 10, 10); }
      ctx.beginPath(); ctx.arc(...H.knob, 7, 0, 7); ctx.fillStyle = '#ff9f0a'; ctx.fill(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.stroke();
      ctx.fillStyle = '#fff'; ctx.font = 'bold 11px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText('↻', ...H.knob);
    }
    // --- transform helpers: the grid's own frame (its top row's direction), its box there, the handles on screen ---
    function frame(ids) {  // ids: the nodes boxed (default all)
      const a = pts[corner(0, 0)], b = pts[corner(1, 0)], ang = Math.atan2(b[1] - a[1], b[0] - a[0]), c = Math.cos(ang), s = Math.sin(ang);
      const L = p => [p[0] * c + p[1] * s, -p[0] * s + p[1] * c], W = u => [u[0] * c - u[1] * s, u[0] * s + u[1] * c];
      let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
      for (const p of ids ? ids.map(n => pts[n]) : pts) { const [u, v] = L(p); x0 = Math.min(x0, u); y0 = Math.min(y0, v); x1 = Math.max(x1, u); y1 = Math.max(y1, v); }
      return {ang, L, W, x0, y0, x1, y1, cx: (x0 + x1) / 2, cy: (y0 + y1) / 2};
    }
    const S = p => [p[0] * k + ox, p[1] * k + oy];
    function handles(ids) {  // 0..3 corners (tl tr br bl), 4..7 edge middles (t r b l); hx, hy in -1 / 0 / 1
      const F = frame(ids), hw = (F.x1 - F.x0) / 2, hh = (F.y1 - F.y0) / 2;
      const spec = [[-1, -1], [1, -1], [1, 1], [-1, 1], [0, -1], [1, 0], [0, 1], [-1, 0]];
      const out = spec.map(([hx, hy]) => { const w = F.W([F.cx + hx * hw, F.cy + hy * hh]); return {hx, hy, w, s: S(w)}; });
      const up = F.W([0, -1]), t = out[4].s;
      return {F, pts: out, knob: [t[0] + up[0] * 30, t[1] + up[1] * 30]};
    }
    function knob() { const c = S(pts[sel]); return [c[0] + Math.cos(selAng) * 48, c[1] + Math.sin(selAng) * 48]; }
    // where a node sits on the template, in cells of the lattice (triangle mode: its fraction x cols / rows)
    const cellAt = n => TRI ? [TRI.st[n][0] * G.cols, TRI.st[n][1] * G.rows] : [n % (G.cols + 1), Math.floor(n / (G.cols + 1))];
    const corner = (u, v) => { if (!TRI) return idx(u * G.cols, v * G.rows); let b = 0, bd = Infinity;
      TRI.st.forEach((p, n) => { const d = Math.hypot(p[0] - u, p[1] - v); if (d < bd) { bd = d; b = n; } }); return b; };
    function weights(best, rad) {  // the nodes around `best` follow with a smooth falloff over `rad` cells
      if (TRI) { const b = cellAt(best); return pts.map((_, n) => { if (n === best) return 1; if (!rad) return 0;
        const c = cellAt(n), d = Math.hypot(c[0] - b[0], c[1] - b[1]); return d >= rad + 1 ? 0 : 0.5 * (1 + Math.cos(Math.PI * d / (rad + 1))); }); }
      const bi = best % (G.cols + 1), bj = Math.floor(best / (G.cols + 1));
      return pts.map((_, n) => {
        if (n === best) return 1; if (!rad) return 0;
        const d = Math.hypot(n % (G.cols + 1) - bi, Math.floor(n / (G.cols + 1)) - bj);
        return d >= rad + 1 ? 0 : 0.5 * (1 + Math.cos(Math.PI * d / (rad + 1)));
      });
    }
    function groupWeights(ids, rad) {  // the group moves whole; the nodes around it follow, fading over `rad` cells
      const g = ids.map(cellAt), inG = new Set(ids);
      return pts.map((_, n) => {
        if (inG.has(n)) return 1; if (!rad) return 0;
        const [i, j] = cellAt(n);
        let d = Infinity; for (const [a, b] of g) d = Math.min(d, Math.hypot(i - a, j - b));
        return d >= rad + 1 ? 0 : 0.5 * (1 + Math.cos(Math.PI * d / (rad + 1)));
      });
    }
    function xfHit(mx, my, ids) {
      const H = handles(ids);
      if (Math.hypot(mx - H.knob[0], my - H.knob[1]) < 11) return {rot: true, H};
      for (const h of H.pts) if (Math.abs(mx - h.s[0]) < 8 && Math.abs(my - h.s[1]) < 8) return {h, H};
      const [u, v] = H.F.L([(mx - ox) / k, (my - oy) / k]);
      if (u >= H.F.x0 && u <= H.F.x1 && v >= H.F.y0 && v <= H.F.y1) return {move: true, H};
      return null;
    }
    function affine(fn) {  // every node through fn (photo px -> photo px), kept as one undo step
      hist.push(pts.map(p => p.slice())); if (hist.length > 60) hist.shift();
      pts = pts.map(fn); dirty = true; say('chưa lưu'); draw();
    }
    // one mode (the person: "bỏ chế độ biến đổi, bôi toàn bộ là biến đổi rồi"): a chosen group - a box dragged
    // round nodes, or Ctrl+A for all - gets the transform box (move / scale / turn); the old whole-template mode went
    function setMode() {
      sel = -1; group = null;
      const tip = ('Kéo điểm = uốn (Shift: chỉ một điểm) · bấm một điểm rồi kéo nút tròn cam = xoáy · kéo chỗ trống = khoanh một nhóm điểm (Shift/⌘: thêm) · Ctrl/⌘+A: chọn toàn bộ điểm · ⌘/Ctrl + bấm điểm = thêm/bỏ điểm khỏi nhóm · khung cam của nhóm: kéo trong khung = dời, ô vuông góc = co giãn giữ tỉ lệ (Shift: tự do, Alt: quanh tâm), ô vuông cạnh = giãn một chiều, nút tròn = xoay (Shift: 15°); các điểm quanh nhóm đi theo mượt (Vùng kéo) · mũi tên: dời nhóm / điểm đang chọn 1 px (Shift: 10) · L: nhóm thẳng hàng · C: uốn mượt · Esc: bỏ chọn' +
        ' · ô vuông: bấm đúp lên cạnh = thêm cột / hàng, bấm đúp trong ô = thêm cả cột và hàng, bấm đúp lên điểm = xoá cột / hàng, Delete = xoá các cột / hàng được chọn trọn · tam giác: bấm đúp trong tam giác / lên cạnh = thêm điểm, bấm đúp lên điểm hoặc Delete = xoá các điểm đã chọn · lăn chuột: phóng to · Space + kéo / chuột giữa: di chuyển khung nhìn · Ctrl+Z: hoàn tác').split(' · ').join('\n');
      q('hint').dataset.tip = tip; q('hint').setAttribute('aria-label', tip);
      draw();
    }
    const toPhoto = ev => { const r = cv.getBoundingClientRect(); return [(ev.clientX - r.left - ox) / k, (ev.clientY - r.top - oy) / k]; };
    on(cv, 'pointerdown', ev => {
      if (!G) return;
      if (bendSt) bendDone();
      const r = cv.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
      // left button: on a node (10 px) moves that node, elsewhere moves the whole template grid (the mockup piece
      // stays); middle / right button or Space + drag pans the view
      const pan = ev.button !== 0 || space;
      if (!pan && group) {  // the chosen group: its box moves / scales / turns it, the neighbours following
        const hit = xfHit(mx, my, group);
        if (hit) {
          ev.preventDefault(); cv.setPointerCapture(ev.pointerId);
          hist.push(pts.map(p => p.slice())); if (hist.length > 60) hist.shift();
          drag = {xf: hit, start: toPhoto(ev), base: pts.map(p => p.slice()), F: hit.H.F, wts: groupWeights(group, q('rad').value / 10)};
          return;
        }
      }
      if (!pan && sel >= 0) {
        const kb = knob();
        if (Math.hypot(mx - kb[0], my - kb[1]) < 12) {  // twirl: turn the chosen node's neighbourhood around it
          ev.preventDefault(); cv.setPointerCapture(ev.pointerId);
          hist.push(pts.map(p => p.slice())); if (hist.length > 60) hist.shift();
          const c = pts[sel], m0 = toPhoto(ev);
          drag = {twirl: true, acc: 0, c: c.slice(), a0: Math.atan2(m0[1] - c[1], m0[0] - c[0]), ang0: selAng,
                  base: pts.map(p => p.slice()), wts: weights(sel, q('rad').value / 10)};
          return;
        }
      }
      let best = -1, bd = 10 * 10;
      if (!pan) pts.forEach((p, n) => { const dx = p[0] * k + ox - mx, dy = p[1] * k + oy - my, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = n; } });
      ev.preventDefault(); cv.setPointerCapture(ev.pointerId);
      const add = ev.shiftKey || ev.metaKey || ev.ctrlKey;  // Shift / Cmd (Ctrl): add to the group
      if (!pan && best >= 0 && (ev.metaKey || ev.ctrlKey)) {  // Cmd/Ctrl + click a node: put it in / take it out of the group
        const ids = group ? group.slice() : sel >= 0 ? [sel] : [], at = ids.indexOf(best);
        if (at >= 0) ids.splice(at, 1); else ids.push(best);
        group = ids.length >= 2 ? ids : null; sel = ids.length === 1 ? ids[0] : -1; selAng = -Math.PI / 2;
        say(group ? `đã chọn ${group.length} điểm: kéo trong khung cam để dời, ô vuông để co giãn, nút tròn để xoay` : '');
        draw(); return;
      }
      if (best < 0 && !pan) {  // drag a rectangle round the nodes to move together
        const keep = add ? (group || (sel >= 0 ? [sel] : [])) : null;
        sel = -1; group = keep && keep.length ? keep : null;
        drag = {marq: true, a: [mx, my], b: [mx, my], add}; draw(); return;
      }
      if (group && !group.includes(best)) group = null;
      if (best < 0) { drag = {pan: true, x: mx, y: my, ox, oy}; cv.style.cursor = 'grabbing'; return; }
      hist.push(pts.map(p => p.slice())); if (hist.length > 60) hist.shift();
      if (sel !== best) { sel = best; selAng = -Math.PI / 2; }
      const wts = weights(best, ev.shiftKey ? 0 : q('rad').value / 10);
      drag = {n: best, start: toPhoto(ev), base: pts.map(p => p.slice()), wts};
      draw();
    });
    on(cv, 'pointermove', ev => {
      if (!drag) return;
      if (drag.marq) { const r = cv.getBoundingClientRect(); drag.b = [ev.clientX - r.left, ev.clientY - r.top]; draw(); return; }
      if (drag.pan) { const r = cv.getBoundingClientRect(); ox = drag.ox + ev.clientX - r.left - drag.x; oy = drag.oy + ev.clientY - r.top - drag.y; draw(); return; }
      const [x, y] = toPhoto(ev), st = drag.start || [x, y], dx = x - st[0], dy = y - st[1];
      if (drag.all) { pts = drag.base.map(p => [p[0] + dx, p[1] + dy]); dirty = true; say('chưa lưu'); draw(); return; }
      if (drag.xf) { xfMove(drag, [x, y], ev); return; }
      if (drag.twirl) {
        const now = Math.atan2(y - drag.c[1], x - drag.c[0]), dd = now - drag.a0;
        drag.acc += Math.atan2(Math.sin(dd), Math.cos(dd)); drag.a0 = now;  // summed: past a half turn keeps going
        let a = drag.acc;
        if (ev.shiftKey) a = Math.round(a / (Math.PI / 12)) * (Math.PI / 12);
        const C = drag.c;
        pts = drag.base.map((p, n) => {
          const t = a * drag.wts[n]; if (!t) return p;
          const c = Math.cos(t), s = Math.sin(t), dx = p[0] - C[0], dy = p[1] - C[1];
          return [C[0] + dx * c - dy * s, C[1] + dx * s + dy * c];
        });
        selAng = drag.ang0 + a; dirty = true; say(`xoáy ${Math.round(a * 180 / Math.PI)}° (chưa lưu)`); draw(); return;
      }
      pts = drag.base.map((p, n) => drag.wts[n] ? [p[0] + dx * drag.wts[n], p[1] + dy * drag.wts[n]] : p);
      dirty = true; say('chưa lưu'); draw();
    });
    function xfMove(d, m, ev) {
      const F = d.F, hit = d.xf, C = F.W([F.cx, F.cy]), what = d.wts ? 'nhóm điểm' : 'template';
      const apply = T => d.base.map((p, n) => {  // each node part way by its weight (a group's neighbours fade out)
        const w = d.wts ? d.wts[n] : 1; if (!w) return p;
        const t = T(p); return w === 1 ? t : [p[0] + (t[0] - p[0]) * w, p[1] + (t[1] - p[1]) * w];
      });
      if (hit.move) { const dx = m[0] - d.start[0], dy = m[1] - d.start[1]; pts = apply(p => [p[0] + dx, p[1] + dy]); say(`dời ${what} (chưa lưu)`); }
      else if (hit.rot) {
        let a = Math.atan2(m[1] - C[1], m[0] - C[0]) - Math.atan2(d.start[1] - C[1], d.start[0] - C[0]);
        if (ev.shiftKey) { const tot = F.ang + a, snap = Math.round(tot / (Math.PI / 12)) * (Math.PI / 12); a = snap - F.ang; }
        const c = Math.cos(a), s = Math.sin(a);
        pts = apply(p => { const dx = p[0] - C[0], dy = p[1] - C[1]; return [C[0] + dx * c - dy * s, C[1] + dx * s + dy * c]; });
        say(`xoay ${Math.round((F.ang + a) * 180 / Math.PI)}° (chưa lưu)`);
      } else {
        const {hx, hy} = hit.h, hw = (F.x1 - F.x0) / 2, hh = (F.y1 - F.y0) / 2;
        const A = ev.altKey ? [F.cx, F.cy] : [F.cx - hx * hw, F.cy - hy * hh];  // the fixed point (local frame)
        const Hl = [F.cx + hx * hw, F.cy + hy * hh], Ml = F.L(m);
        let sx = hx ? (Ml[0] - A[0]) / ((Hl[0] - A[0]) || 1) : 1, sy = hy ? (Ml[1] - A[1]) / ((Hl[1] - A[1]) || 1) : 1;
        const corner = hx && hy;
        if (corner && !ev.shiftKey) sx = sy = Math.abs(sx - 1) > Math.abs(sy - 1) ? sx : sy;  // keep the template's ratio
        else if (!corner && ev.shiftKey) { if (hx) sy = sx; else sx = sy; }
        sx = Math.sign(sx || 1) * Math.max(0.02, Math.abs(sx)); sy = Math.sign(sy || 1) * Math.max(0.02, Math.abs(sy));
        pts = apply(p => { const u = F.L(p); return F.W([A[0] + (u[0] - A[0]) * sx, A[1] + (u[1] - A[1]) * sy]); });
        say(corner && !ev.shiftKey ? `tỉ lệ ${Math.round(sx * 100)}% (chưa lưu)` : `ngang ${Math.round(sx * 100)}% · dọc ${Math.round(sy * 100)}% (chưa lưu)`);
      }
      dirty = true; draw();
    }
    on(cv, 'pointermove', ev => {  // the cursor tells what a drag would do
      if (drag || !G || space || !group) return;
      const r = cv.getBoundingClientRect(), hit = xfHit(ev.clientX - r.left, ev.clientY - r.top, group);
      cv.style.cursor = !hit ? '' : hit.rot ? 'alias' : hit.move ? 'move' : (hit.h.hx && hit.h.hy) ? ((hit.h.hx === hit.h.hy) ? 'nwse-resize' : 'nesw-resize') : hit.h.hx ? 'ew-resize' : 'ns-resize';
    });
    const up = () => {
      if (drag && drag.marq) {  // the nodes inside the rectangle become the group
        const [x0, x1] = [drag.a[0], drag.b[0]].sort((a, b) => a - b), [y0, y1] = [drag.a[1], drag.b[1]].sort((a, b) => a - b);
        const got = [];
        if (x1 - x0 > 3 || y1 - y0 > 3) pts.forEach((p, n) => { const [x, y] = S(p); if (x >= x0 && x <= x1 && y >= y0 && y <= y1) got.push(n); });
        const all = [...new Set([...(drag.add && group ? group : []), ...got])];
        group = all.length >= 2 ? all : null;
        say(group ? `đã chọn ${group.length} điểm: kéo trong khung cam để dời, ô vuông để co giãn, nút tròn để xoay` : '');
      }
      if (drag && (drag.pan || drag.all || drag.xf)) cv.style.cursor = ''; drag = null; draw(); };
    on(cv, 'pointerup', up); on(cv, 'pointercancel', up);
    on(cv, 'wheel', ev => {
      ev.preventDefault();
      const r = cv.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top, f = Math.exp(-ev.deltaY * 0.0015);
      ox = mx - (mx - ox) * f; oy = my - (my - oy) * f; k *= f; draw();
    }, {passive: false});
    // the canvas's pixels follow its box whenever the box changes (not only the window: the bar wrapping, a panel
    // opening) - else the picture is stretched by CSS while the pointer is read in the new box, and clicks miss
    const resync = () => { const r = cv.getBoundingClientRect(), dpr = devicePixelRatio || 1,
      w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
      if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; drawNow(); } };  // at once: resizing clears it, a frame late flickers
    on(window, 'resize', resync);
    const ro = new ResizeObserver(resync); ro.observe(cv); off.push(() => ro.disconnect());
    on(cv, 'contextmenu', ev => ev.preventDefault());
    // Space held: drag pans the view. Taken in the capture phase so a focused button (just clicked) or slider does
    // not swallow it (a button would click again); only typing in a text field keeps it.
    const typing = () => { const a = document.activeElement; return a && (a.tagName === 'TEXTAREA' || a.isContentEditable ||
      (a.tagName === 'INPUT' && !/^(range|checkbox|button|radio)$/.test(a.type))); };
    on(window, 'keyup', ev => { if (ev.code === 'Space' && space) { space = false; ev.preventDefault(); if (!drag) cv.style.cursor = ''; } }, true);
    on(window, 'keydown', ev => {
      if (ev.code !== 'Space' || !host.isConnected || typing()) return;
      ev.preventDefault(); ev.stopPropagation();
      if (!space) { space = true; if (document.activeElement && document.activeElement !== document.body) document.activeElement.blur(); if (!drag) cv.style.cursor = 'grab'; }
    }, true);
    on(window, 'blur', () => { space = false; });
    on(window, 'keydown', ev => {
      if (!(ev.ctrlKey || ev.metaKey) || !host.isConnected || typing()) return;
      const kk = ev.key.toLowerCase();
      if (kk === 'z') { ev.preventDefault(); ev.shiftKey ? redo() : undo(); }
      else if (kk === 'a' && G) { ev.preventDefault(); bendDone(); sel = -1; group = pts.map((_, n) => n);  // all: the transform box
        say(`đã chọn toàn bộ ${pts.length} điểm: kéo trong khung cam để dời, ô vuông để co giãn, nút tròn để xoay`); draw(); }
      else if (kk === 'y') { ev.preventDefault(); redo(); }
    });
    on(window, 'keydown', ev => {
      if (!host.isConnected || !G || typing() || ev.ctrlKey || ev.metaKey || ev.altKey) return;
      if (ev.key === 'Escape') { group = null; sel = -1; draw(); return; }
      if (ev.key === 'Delete' || ev.key === 'Backspace') { ev.preventDefault(); deleteChosen(); return; }
      if (ev.key === 'l' || ev.key === 'L') { lineTool('straight'); return; }
      if (ev.key === 'c' || ev.key === 'C') { lineTool('curve'); return; }
      if (ev.key === 'b' || ev.key === 'B') { bendToggle(); return; }
      const mv = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[ev.key];
      if (!mv || /SELECT/.test(document.activeElement?.tagName || '')) return;
      ev.preventDefault();
      const st = (ev.shiftKey ? 10 : 1) / k;  // screen px; the group, else the chosen node, else every node
      const only = group ? new Set(group) : sel >= 0 ? new Set([sel]) : null;
      affine((p, n) => !only || only.has(n) ? [p[0] + mv[0] * st, p[1] + mv[1] * st] : p);
    });
    // --- line tools on the chosen group: each row (and column) run of >= 3 chosen nodes laid straight between its two
    // ends, or on a smooth curve through them (ends kept); the nodes around the group follow, fading over `Vùng kéo` ---
    function groupLines(ids) {
      const C = G.cols + 1, inG = new Set(ids), out = [];
      const runs = (fixed, n, at) => {  // consecutive chosen nodes along one row / column
        let cur = [];
        for (let t = 0; t <= n; t++) { const id = at(fixed, t); if (inG.has(id)) cur.push(id); else { if (cur.length >= 3) out.push(cur); cur = []; } }
        if (cur.length >= 3) out.push(cur);
      };
      const rows = new Set(ids.map(n => Math.floor(n / C))), cols = new Set(ids.map(n => n % C));
      for (const j of rows) runs(j, G.cols, (j, i) => idx(i, j));
      const byRow = out.length;
      for (const i of cols) runs(i, G.rows, (i, j) => idx(i, j));
      // a single row picked: its columns are 1 long; a block: both ways (rows first)
      return {lines: out, byRow};
    }
    function arcT(P) {
      const t = [0]; for (let m = 1; m < P.length; m++) t.push(t[m - 1] + Math.hypot(P[m][0] - P[m - 1][0], P[m][1] - P[m - 1][1]));
      const L = t[t.length - 1] || 1; return t.map(v => v / L);
    }
    function layLine(P, how) {  // new points for one run (ends kept)
      const n = P.length, A = P[0], B = P[n - 1], t = arcT(P);
      const chord = u => [A[0] + (B[0] - A[0]) * u, A[1] + (B[1] - A[1]) * u];
      if (how === 'straight') return t.map(chord);
      // smooth: p(t) = chord(t) + t(1-t)(a + b t [+ c t^2]), least squares through the inner points
      const deg = n <= 4 ? 1 : n <= 7 ? 2 : 3, M = [], R = [[], []];
      for (let m = 1; m < n - 1; m++) {
        const u = t[m], w = u * (1 - u), row = []; for (let d = 0; d < deg; d++) row.push(w * u ** d);
        const c = chord(u); M.push(row); R[0].push(P[m][0] - c[0]); R[1].push(P[m][1] - c[1]);
      }
      const solve = r => {  // normal equations, tiny ridge so a short run stays sane
        const N = Array.from({length: deg}, (_, a) => Array.from({length: deg}, (_, b) => M.reduce((s, row) => s + row[a] * row[b], 0) + (a === b ? 1e-6 : 0)));
        const y = Array.from({length: deg}, (_, a) => M.reduce((s, row, m) => s + row[a] * r[m], 0));
        for (let a = 0; a < deg; a++) {  // Gauss
          let piv = a; for (let b = a + 1; b < deg; b++) if (Math.abs(N[b][a]) > Math.abs(N[piv][a])) piv = b;
          [N[a], N[piv]] = [N[piv], N[a]]; [y[a], y[piv]] = [y[piv], y[a]];
          for (let b = a + 1; b < deg; b++) { const f = N[b][a] / (N[a][a] || 1e-12); for (let c = a; c < deg; c++) N[b][c] -= f * N[a][c]; y[b] -= f * y[a]; }
        }
        const x = Array(deg).fill(0);
        for (let a = deg - 1; a >= 0; a--) { let v = y[a]; for (let c = a + 1; c < deg; c++) v -= N[a][c] * x[c]; x[a] = v / (N[a][a] || 1e-12); }
        return x;
      };
      const cx = solve(R[0]), cy = solve(R[1]);
      // even spacing along the new curve keeps the cells from bunching: sample it finely, place the nodes by arc length
      const f = u => { const c = chord(u), w = u * (1 - u); let dx = 0, dy = 0; for (let d = 0; d < deg; d++) { dx += cx[d] * u ** d; dy += cy[d] * u ** d; } return [c[0] + w * dx, c[1] + w * dy]; };
      const S = 200, Q = Array.from({length: S + 1}, (_, m) => f(m / S)), qt = arcT(Q);
      return t.map(u => { let m = 1; while (m < S && qt[m] < u) m++; const a = qt[m - 1], b = qt[m], r = b > a ? (u - a) / (b - a) : 0;
        return [Q[m - 1][0] + (Q[m][0] - Q[m - 1][0]) * r, Q[m - 1][1] + (Q[m][1] - Q[m - 1][1]) * r]; });
    }
    function lineTool(how) {
      if (TRI) return say('lưới tam giác: không có hàng / cột để thẳng hàng');
      if (mode !== 'warp' || !group) { say('chọn một nhóm điểm trước (kéo khung quanh các điểm)'); return; }
      const {lines} = groupLines(group);
      if (!lines.length) { say('cần ít nhất 3 điểm liền nhau trên một hàng hoặc cột'); return; }
      const before = pts.map(p => p.slice()), now = pts.map(p => p.slice());
      for (const ids of lines) { const np = layLine(ids.map(n => now[n]), how); ids.forEach((n, m) => { now[n] = np[m]; }); }
      // the neighbours follow: each takes the shift of its nearest chosen node, fading over the drag radius
      const C = G.cols + 1, rad = q('rad').value / 10, g = group.map(n => [n % C, Math.floor(n / C), n]), inG = new Set(group);
      hist.push(before); if (hist.length > 60) hist.shift();
      pts = now.map((p, n) => {
        if (inG.has(n) || !rad) return inG.has(n) ? p : before[n];
        const i = n % C, j = Math.floor(n / C); let d = Infinity, near = -1;
        for (const [a, b, id] of g) { const e = Math.hypot(i - a, j - b); if (e < d) { d = e; near = id; } }
        if (d >= rad + 1) return before[n];
        const w = 0.5 * (1 + Math.cos(Math.PI * d / (rad + 1)));
        return [before[n][0] + (now[near][0] - before[near][0]) * w, before[n][1] + (now[near][1] - before[near][1]) * w];
      });
      dirty = true; say(`${how === 'straight' ? 'thẳng hàng' : 'uốn mượt'} ${lines.length} đường (chưa lưu)`); draw();
    }
    q('straight').onclick = () => lineTool('straight'); q('curve').onclick = () => lineTool('curve');
    // --- "Cong / giãn": every row (column) of the chosen block bowed and / or spread symmetrically about its middle,
    // its two ends kept (checks.bend_spread, grid_edit op bend / spread); live from a snapshot while the sliders move,
    // one undo step; the nodes round the block follow, fading over `Vùng kéo` ---
    let bendSt = null;
    function runShift(run, bend, spread, flip, straight) {  // new points of one run
      const n = run.length; if (n < 3) return run.map(p => p.slice());
      let out = run.map(p => p.slice());
      if (straight) {  // each node's offset off the chord taken away by this share
        const dx = run[n - 1][0] - run[0][0], dy = run[n - 1][1] - run[0][1], L2 = dx * dx + dy * dy;
        if (L2 > 1e-9) out = run.map(p => {
          const t = ((p[0] - run[0][0]) * dx + (p[1] - run[0][1]) * dy) / L2, cx = run[0][0] + t * dx, cy = run[0][1] + t * dy;
          return [p[0] - straight * (p[0] - cx), p[1] - straight * (p[1] - cy)];
        });
      }
      const src = out;
      if (spread) out = src.map((_, m) => {
        const u = m / (n - 1), s = Math.min(1, Math.max(0, u - spread * Math.sin(2 * Math.PI * u) / (2 * Math.PI))) * (n - 1);
        const k0 = Math.min(Math.floor(s), n - 2), f = s - k0;
        return [src[k0][0] * (1 - f) + src[k0 + 1][0] * f, src[k0][1] * (1 - f) + src[k0 + 1][1] * f];
      });
      if (bend) {
        const dx = run[n - 1][0] - run[0][0], dy = run[n - 1][1] - run[0][1], L = Math.hypot(dx, dy) || 1, sg = flip ? -1 : 1;
        const nx = -dy / L * sg, ny = dx / L * sg;
        out = out.map((p, m) => { const u = m / (n - 1), h = bend * L * 4 * u * (1 - u); return [p[0] + nx * h, p[1] + ny * h]; });
      }
      return out;
    }
    function bendBlock(ids) {
      const C = G.cols + 1; if (!ids) return [0, G.cols, 0, G.rows];
      let c0 = Infinity, c1 = -1, r0 = Infinity, r1 = -1;
      for (const n of ids) { const i = n % C, j = Math.floor(n / C); c0 = Math.min(c0, i); c1 = Math.max(c1, i); r0 = Math.min(r0, j); r1 = Math.max(r1, j); }
      return [c0, c1, r0, r1];
    }
    function domeWarp(now, [c0, c1, r0, r1], a) {  // checks.dome_warp: a ball under the block's ellipse
      const C = G.cols + 1, hi = (c1 - c0) / 2, hj = (r1 - r0) / 2, ic = (c0 + c1) / 2, jc = (r0 + r1) / 2;
      if (hi < 1 || hj < 1 || !a) return now;
      const out = now.map(p => p.slice());
      for (let j = r0; j <= r1; j++) for (let i = c0; i <= c1; i++) {
        const u = (i - ic) / hi, v = (j - jc) / hj, r = Math.hypot(u, v);
        if (r <= 1e-9 || r >= 1) continue;
        const k = Math.pow(r, 1 - a) / r, x = ic + u * k * hi, y = jc + v * k * hj;
        const i0 = Math.min(Math.floor(x), G.cols - 1), j0 = Math.min(Math.floor(y), G.rows - 1), fx = x - i0, fy = y - j0;
        const P = (ii, jj) => now[jj * C + ii];
        out[j * C + i] = [0, 1].map(d => P(i0, j0)[d] * (1 - fx) * (1 - fy) + P(i0 + 1, j0)[d] * fx * (1 - fy)
          + P(i0 + 1, j0 + 1)[d] * fx * fy + P(i0, j0 + 1)[d] * (1 - fx) * fy);
      }
      return out;
    }
    function bendApply() {
      const v = k2 => +q(k2).value / 100, bR = v('bR'), sR = v('sR'), bC = v('bC'), sC = v('sC'), tR = v('tR'), tC = v('tC'), dm = v('dm');
      if (!bendSt) {
        if (!bR && !sR && !bC && !sC && !tR && !tC && !dm) return;
        const [b0, b1, b2, b3] = bendBlock(group);
        const fc = Math.max(1, Math.min(Math.ceil(WARP_MIN_CELLS / Math.max(b1 - b0, 1)), Math.floor(LATTICE_MAX / G.cols)));
        const fr = Math.max(1, Math.min(Math.ceil(WARP_MIN_CELLS / Math.max(b3 - b2, 1)), Math.floor(LATTICE_MAX / G.rows)));
        hist.push(tagged()); if (hist.length > 60) hist.shift();
        if (fc > 1 || fr > 1) { refineGrid(fc, fr); bendWho(); }
        bendSt = {base: pts.map(p => p.slice()), blk: bendBlock(group)};
      }
      const [c0, c1, r0, r1] = bendSt.blk, C = G.cols + 1;
      let now = bendSt.base.map(p => p.slice());
      if (bR || sR || tR) for (let j = r0; j <= r1; j++) {
        const ids = []; for (let i = c0; i <= c1; i++) ids.push(j * C + i);
        runShift(ids.map(n => now[n]), bR, sR, false, tR).forEach((p, m) => { now[ids[m]] = p; });
      }
      if (bC || sC || tC) for (let i = c0; i <= c1; i++) {
        const ids = []; for (let j = r0; j <= r1; j++) ids.push(j * C + i);
        runShift(ids.map(n => now[n]), bC, sC, true, tC).forEach((p, m) => { now[ids[m]] = p; });
      }
      if (dm) now = domeWarp(now, bendSt.blk, dm);
      const rad = q('rad').value / 10, base = bendSt.base;
      pts = base.map((p, n) => {
        const i = n % C, j = Math.floor(n / C), ci = Math.min(c1, Math.max(c0, i)), cj = Math.min(r1, Math.max(r0, j));
        const d = Math.hypot(i - ci, j - cj), near = cj * C + ci;
        if (!d) return now[n];
        if (!rad || d >= rad + 1) return p;
        const w = 0.5 * (1 + Math.cos(Math.PI * d / (rad + 1)));
        return [p[0] + (now[near][0] - base[near][0]) * w, p[1] + (now[near][1] - base[near][1]) * w];
      });
      const pc = x => `${x > 0 ? '+' : ''}${Math.round(x * 100)}%`;
      q('bendval').textContent = [bR && `hàng cong ${pc(bR)}`, sR && `hàng giãn ${pc(sR)}`, bC && `cột cong ${pc(bC)}`, sC && `cột giãn ${pc(sC)}`, tR && `duỗi hàng ${pc(tR)}`, tC && `duỗi cột ${pc(tC)}`, dm && `cầu ${pc(dm)}`].filter(Boolean).join(' · ');
      dirty = true; say('cong / giãn / cầu (chưa lưu)'); draw();
    }
    function bendDone() { bendSt = null; ['bR', 'sR', 'bC', 'sC', 'tR', 'tC', 'dm'].forEach(k2 => { q(k2).value = 0; }); q('bendval').textContent = ''; }
    function bendWho() {
      const b = bendBlock(group);
      q('bendwho').textContent = group ? `nhóm ${group.length} điểm (c${b[0]}–${b[1]}, r${b[2]}–${b[3]})` : 'cả lưới (chọn nhóm điểm ở Uốn lưới để chỉ cong một phần)';
    }
    function bendToggle() { if (TRI) return say('lưới tam giác: không có Cong / giãn / cầu (dùng lưới ô vuông)'); const bar = q('bendbar'), show = bar.style.display === 'none'; bendDone(); bar.style.display = show ? '' : 'none'; if (show) bendWho(); }
    ['bR', 'sR', 'bC', 'sC', 'tR', 'tC', 'dm'].forEach(k2 => { q(k2).oninput = bendApply; q(k2).ondblclick = () => { q(k2).value = 0; bendApply(); }; });
    q('bendok').onclick = () => { bendDone(); bendWho(); };
    q('bendbtn').onclick = bendToggle;
    // insert / remove a lattice line (like the seam graph's points): double-click a cell edge = a new column (an
    // edge along a row) or row (an edge along a column) through that spot, its nodes on the edges it crosses so
    // the lines stay joined to the nodes round them; double-click a node = remove its column or row
    function edgeAt(mx, my) {  // the lattice edge nearest the screen point (within 8 px): {dir: 'c'|'r', i, j, t}
      let best = null, bd = 8 * 8;
      const S = p => [p[0] * k + ox, p[1] * k + oy];
      const test = (a, b, info) => {
        const [ax, ay] = S(a), [bx, by] = S(b), vx = bx - ax, vy = by - ay, l2 = vx * vx + vy * vy || 1;
        const t = Math.max(0, Math.min(1, ((mx - ax) * vx + (my - ay) * vy) / l2)), dx = ax + vx * t - mx, dy = ay + vy * t - my, d = dx * dx + dy * dy;
        if (d < bd && t > 0.08 && t < 0.92) { bd = d; best = {...info, t}; }
      };
      for (let j = 0; j <= G.rows; j++) for (let i = 0; i <= G.cols; i++) {
        if (i < G.cols) test(pts[idx(i, j)], pts[idx(i + 1, j)], {dir: 'c', i, j});
        if (j < G.rows) test(pts[idx(i, j)], pts[idx(i, j + 1)], {dir: 'r', i, j});
      }
      return best;
    }
    const lerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
    function relattice(fn, note) {  // one undo step that may change the lattice
      bendDone(); hist.push(tagged()); if (hist.length > 60) hist.shift();
      fn(); group = null; sel = -1; hidePop(); showDims(); dirty = true; say(note); draw();
    }
    function addCol(i, t) {  // a column through cell column i at t (0..1 across it), its nodes on the row edges
      const C = G.cols + 1, out = [];
      for (let j = 0; j <= G.rows; j++) { const row = pts.slice(j * C, (j + 1) * C); row.splice(i + 1, 0, lerp(row[i], row[i + 1], t)); out.push(...row); }
      G.us.splice(i + 1, 0, G.us[i] + (G.us[i + 1] - G.us[i]) * t); pts = out; G.cols++;
    }
    function addRow(j, t) {
      const C = G.cols + 1, row = [];
      for (let i = 0; i < C; i++) row.push(lerp(pts[idx(i, j)], pts[idx(i, j + 1)], t));
      pts.splice((j + 1) * C, 0, ...row);
      G.vs.splice(j + 1, 0, G.vs[j] + (G.vs[j + 1] - G.vs[j]) * t); G.rows++;
    }
    function insertLine(e) {
      if (e.dir === 'c') {
        if (G.cols >= LATTICE_MAX) return say(`tối đa ${LATTICE_MAX} cột`);
        relattice(() => addCol(e.i, e.t), `đã thêm cột (${G.cols + 1} cột, chưa lưu)`);
      } else {
        if (G.rows >= LATTICE_MAX) return say(`tối đa ${LATTICE_MAX} hàng`);
        relattice(() => addRow(e.j, e.t), `đã thêm hàng (${G.rows + 1} hàng, chưa lưu)`);
      }
    }
    function insertCross(mx, my) {  // a double-click inside a cell: a column and a row through that spot
      const x = [(mx - ox) / k, (my - oy) / k], C = G.cols + 1;
      for (let j = 0; j < G.rows; j++) for (let i = 0; i < G.cols; i++) {
        const a = j * C + i;
        for (const t of [[a, a + 1, a + C + 1], [a, a + C + 1, a + C]]) {
          const w = bary(pts, t, x); if (Math.min(...w) < -1e-9) continue;
          const u = t.reduce((s, n, m) => s + w[m] * G.us[n % C], 0), v = t.reduce((s, n, m) => s + w[m] * G.vs[Math.floor(n / C)], 0);
          const fu = (u - G.us[i]) / (G.us[i + 1] - G.us[i]), fv = (v - G.vs[j]) / (G.vs[j + 1] - G.vs[j]);
          const okC = G.cols < LATTICE_MAX && fu > 0.08 && fu < 0.92, okR = G.rows < LATTICE_MAX && fv > 0.08 && fv < 0.92;
          if (!okC && !okR) return say('quá sát đường lưới');
          relattice(() => { if (okC) addCol(i, fu); if (okR) addRow(j, fv); },
            `đã thêm${okC ? ' cột' : ''}${okC && okR ? ' và' : ''}${okR ? ' hàng' : ''} (${G.cols + (okC ? 1 : 0)}×${G.rows + (okR ? 1 : 0)}, chưa lưu)`);
          return;
        }
      }
      say('bấm đúp trong lưới để thêm');
    }
    function removeLines(cols, rows) {  // interior column / row indices
      const cs = new Set(cols), rs = new Set(rows), C = G.cols + 1;
      pts = pts.filter((_, m) => !cs.has(m % C) && !rs.has(Math.floor(m / C)));
      G.us = G.us.filter((_, i) => !cs.has(i)); G.vs = G.vs.filter((_, j) => !rs.has(j));
      G.cols -= cs.size; G.rows -= rs.size;
    }
    function removeLine(dir, n) {
      if (dir === 'c') relattice(() => removeLines([n], []), `đã xoá cột (${G.cols - 1} cột, chưa lưu)`);
      else relattice(() => removeLines([], [n]), `đã xoá hàng (${G.rows - 1} hàng, chưa lưu)`);
    }
    function deleteChosen() {  // Delete / Backspace: the chosen points (triangles), or whole chosen columns / rows (lattice)
      const ids = group ? group.slice() : sel >= 0 ? [sel] : [];
      if (!ids.length) return say('chọn điểm trước (bấm điểm, kéo khung hoặc Ctrl+A)');
      if (TRI) {
        let done = 0, kept = 0;
        relattice(() => { for (const v of ids.sort((a, b) => b - a)) { if (triCut(v)) done++; else kept++; } },
          `đã xoá ${ids.length} điểm (chưa lưu)`);
        if (!done) { undo(); fut.length = 0; undoBtns(); }
        return say(done ? `đã xoá ${done} điểm${kept ? `, giữ ${kept} điểm (góc template / không lấp được lỗ)` : ''} (chưa lưu)` : 'không xoá được điểm nào (góc template / không lấp được lỗ)');
      }
      const C = G.cols + 1, set = new Set(ids), cols = [], rows = [];
      for (let i = 1; i < G.cols; i++) { let all = true; for (let j = 0; j <= G.rows && all; j++) all = set.has(j * C + i); if (all) cols.push(i); }
      for (let j = 1; j < G.rows; j++) { let all = true; for (let i = 0; i <= G.cols && all; i++) all = set.has(j * C + i); if (all) rows.push(j); }
      if (!cols.length && !rows.length) return say('lưới ô vuông: chọn trọn một cột / hàng (kéo khung dọc theo nó) để xoá, hoặc bấm đúp lên điểm');
      relattice(() => removeLines(cols, rows), `đã xoá ${cols.length} cột, ${rows.length} hàng (chưa lưu)`);
    }
    function hidePop() { q('pop').hidden = true; }
    on(cv, 'dblclick', ev => {
      if (!G) return;
      ev.preventDefault();
      drag = null;
      // the two clicks before it pushed undo steps that changed nothing: drop them
      const same = a => !a.dims && a.length === pts.length && a.every((p, n) => p[0] === pts[n][0] && p[1] === pts[n][1]);
      while (hist.length && same(hist[hist.length - 1])) hist.pop();
      undoBtns();
      const r = cv.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
      if (TRI) return triDbl(mx, my);
      let best = -1, bd = 10 * 10;
      pts.forEach((p, n) => { const dx = p[0] * k + ox - mx, dy = p[1] * k + oy - my, d = dx * dx + dy * dy; if (d < bd) { bd = d; best = n; } });
      if (best >= 0) {  // a node: a small menu, its column / its row (an outer one stays: it is the template's edge)
        const i = best % (G.cols + 1), j = Math.floor(best / (G.cols + 1)), pop = q('pop');
        const okC = i > 0 && i < G.cols, okR = j > 0 && j < G.rows;
        if (!okC && !okR) return say('điểm ở góc / mép ngoài: không xoá được');
        q('delC').disabled = !okC; q('delR').disabled = !okR;
        q('delC').title = okC ? `Xoá cột ${i}` : 'Cột mép ngoài: không xoá được'; q('delR').title = okR ? `Xoá hàng ${j}` : 'Hàng mép ngoài: không xoá được';
        q('delC').onclick = () => removeLine('c', i); q('delR').onclick = () => removeLine('r', j);
        pop.hidden = false; pop.style.left = `${Math.min(mx + 10, r.width - 170)}px`; pop.style.top = `${Math.min(my + 10, r.height - 40)}px`;
        sel = best; draw(); return;
      }
      const e = edgeAt(mx, my);
      if (e) insertLine(e); else insertCross(mx, my);
    });
    on(cv, 'pointerdown', () => hidePop());
    on(window, 'keydown', ev => { if (ev.key === 'Escape') hidePop(); });
    // --- triangle mode: points anywhere. The triangles cover the template box (st); a new point splits the
    // triangle (or the edge) it lands on, a removed point's hole is filled again (ear clipping on the template)
    function triEdges() { const seen = new Set(), out = [];
      for (const t of TRI.tris) for (let m = 0; m < 3; m++) { const a = t[m], b = t[(m + 1) % 3], key = a < b ? a + ',' + b : b + ',' + a;
        if (!seen.has(key)) { seen.add(key); out.push([a, b]); } }
      return out; }
    const cross = (P, a, b, c) => (P[b][0] - P[a][0]) * (P[c][1] - P[a][1]) - (P[b][1] - P[a][1]) * (P[c][0] - P[a][0]);
    function kindUi() {
      const t = !!TRI;
      q('k-lat').classList.toggle('on', !t); q('k-tri').classList.toggle('on', t);
      ['nc', 'nr', 'nList', 'bendbtn'].forEach(k2 => { q(k2).disabled = t; });
      if (t) { q('bendbar').style.display = 'none'; bendDone(); }
    }
    function triMesh() {  // a real triangle mesh over the template box: staggered rows, near-equilateral triangles
      const W = G.crop[2], H = G.crop[3], a = W / G.cols;  // the side: about a lattice cell's width
      const nr = Math.max(1, Math.round(H / (a * Math.sqrt(3) / 2))), rowsP = [], st = [];
      for (let j = 0; j <= nr; j++) {
        const v = j / nr, off = j % 2 ? 0.5 : 0, row = [];
        const add = u => { row.push(st.length); st.push([u, v]); };
        add(0);
        for (let i = off ? 0.5 : 1; i < G.cols - 1e-6; i += 1) add(i / G.cols);
        add(1); rowsP.push(row);
      }
      const tris = [], len = (x, y) => Math.hypot((st[x][0] - st[y][0]) * W, (st[x][1] - st[y][1]) * H);
      for (let j = 0; j < nr; j++) {  // zip two rows: always the shorter diagonal
        const A = rowsP[j], B = rowsP[j + 1]; let i = 0, m = 0;
        while (i < A.length - 1 || m < B.length - 1) {
          const takeA = m >= B.length - 1 || (i < A.length - 1 && len(A[i + 1], B[m]) <= len(A[i], B[m + 1]));
          if (takeA) { tris.push([A[i], A[i + 1], B[m]]); i++; } else { tris.push([A[i], B[m + 1], B[m]]); m++; }
        }
      }
      return {st, tris};
    }
    // the coarse piece mesh gets points where the lattice bends: every edge whose middle prints more than TRI_TOL
    // px off the lattice is split (worst first), so switching to triangles does not move the print (a 12-across
    // mesh over a 30 x 38 fit moved it up to 17 px; an even 30-across one needs 590 points)
    const TRI_TOL = 3, TRI_TOL_RIM = Infinity, TRI_MAX = 1500;
    const inPoly = (P, x) => { let c = false; for (let i = 0, j = P.length - 1; i < P.length; j = i++) {
      if ((P[i][1] > x[1]) !== (P[j][1] > x[1]) && x[0] < (P[j][0] - P[i][0]) * (x[1] - P[i][1]) / (P[j][1] - P[i][1]) + P[i][0]) c = !c; } return c; };
    function refineTo(M, np, lst, outline) {  // not on the rim round the piece (nothing prints there; the lattice
      // folds off the cloth and following it took the mesh to the 1500-point cap, 1200 at 8 px)
      for (let round = 0; round < 12; round++) {
        const seen = new Set(), E = [];
        for (const t of M.tris) for (let m = 0; m < 3; m++) { const a = t[m], b = t[(m + 1) % 3], key = a < b ? a * 1e6 + b : b * 1e6 + a;
          if (!seen.has(key)) { seen.add(key); E.push([a, b]); } }
        const cand = [];
        for (const [a, b] of E) {
          const mp = lerp(np[a], np[b], 0.5);
          const tol = outline && !inPoly(outline, mp) ? TRI_TOL_RIM : TRI_TOL;
          const sm = lerp(M.st[a], M.st[b], 0.5), tp = latAt(sm);
          const err = Math.hypot(tp[0] - mp[0], tp[1] - mp[1]);
          if (err > tol) cand.push([err / tol, a, b, sm, tp]);
        }
        if (!cand.length || np.length >= TRI_MAX) break;
        cand.sort((x, y) => y[0] - x[0]);
        const touched = new Set(); let split = 0;
        const faceOf = new Map(); M.tris.forEach((t, i) => t.forEach(v => { if (!faceOf.has(v)) faceOf.set(v, []); faceOf.get(v).push(i); }));
        for (const [, a, b, sm, tp] of cand) {
          if (np.length >= TRI_MAX) break;
          const faces = faceOf.get(a).filter(i => M.tris[i].includes(b));
          if (faces.some(i => touched.has(i))) continue;
          const m = np.length; np.push(tp); M.st.push(sm);
          for (const i of faces) {
            const t = M.tris[i], j = [0, 1, 2].find(j => (t[j] === a && t[(j + 1) % 3] === b) || (t[j] === b && t[(j + 1) % 3] === a));
            const x = t[j], y = t[(j + 1) % 3], z = t[(j + 2) % 3];
            M.tris[i] = [x, m, z]; M.tris.push([m, y, z]); touched.add(i); touched.add(M.tris.length - 1);
          }
          split++;
        }
        if (!split) break;
      }
    }
    function toTri() {
      if (TRI) return;
      const C = G.cols + 1, lst = [], ltris = [];
      for (let j = 0; j <= G.rows; j++) for (let i = 0; i <= G.cols; i++) lst.push([G.us[i], G.vs[j]]);
      for (let j = 0; j < G.rows; j++) for (let i = 0; i < G.cols; i++) { const a = j * C + i;  // as the render splits a cell
        ltris.push([a, a + 1, a + C + 1], [a, a + C + 1, a + C]); }
      TRI = {st: lst, tris: ltris};  // the lattice as triangles: maps between the photo and the template now
      let M, np;
      if (G.piece_mesh) {  // a mesh on the piece's outline (as step 2's piece meshes): each point's template spot
        np = G.piece_mesh.points.map(p => p.slice());
        M = {st: np.map(p => triAt(p, pts, lst)), tris: G.piece_mesh.tris.map(t => t.slice())};
        refineTo(M, np, lst, G.piece_mesh.outline);
      } else { M = triMesh(); np = M.st.map(u => triAt(u, lst, pts)); }  // else over the template box
      TRI = null;
      bendDone(); hist.push(tagged()); TRI = M; pts = np; group = null; sel = -1; kindUi(); dirty = true;
      say('lưới tam giác: bấm đúp để thêm / xoá điểm (chưa lưu)'); draw();
    }
    function toLattice() {
      if (!TRI) return;
      const lattice = TRI.st.length === (G.cols + 1) * (G.rows + 1) && TRI.st.every((p, n) => p[0] === G.us[n % (G.cols + 1)] && p[1] === G.vs[Math.floor(n / (G.cols + 1))]);
      if (!lattice && !confirm(`Về lưới ô vuông ${G.cols}×${G.rows}: các điểm được lấy mẫu lại từ lưới tam giác, điểm thêm tay sẽ mất. Tiếp tục?`)) return;
      hist.push(tagged());
      if (!lattice) {  // sample the triangles at the lattice nodes
        const out = [];
        for (let j = 0; j <= G.rows; j++) for (let i = 0; i <= G.cols; i++) out.push(triAt([G.us[i], G.vs[j]], TRI.st, pts));
        pts = out;
      }
      TRI = null; group = null; sel = -1; kindUi(); dirty = true; say('lưới ô vuông (chưa lưu)'); draw();
    }
    function bary(P, t, x) {  // barycentric of x in triangle t over points P
      const A = P[t[0]], B = P[t[1]], C = P[t[2]];
      const d = ((B[0] - A[0]) * (C[1] - A[1]) - (B[1] - A[1]) * (C[0] - A[0])) || 1e-12;
      const wa = ((B[0] - x[0]) * (C[1] - x[1]) - (B[1] - x[1]) * (C[0] - x[0])) / d;
      const wb = ((x[0] - A[0]) * (C[1] - A[1]) - (x[1] - A[1]) * (C[0] - A[0])) / d;
      return [wa, wb, 1 - wa - wb];
    }
    function latAt(u) {  // a template spot -> photo px through the lattice (its cell found directly; render's split)
      const find = (f, x) => { let lo = 0, hi = f.length - 2; while (lo < hi) { const m = (lo + hi + 1) >> 1; if (f[m] <= x) lo = m; else hi = m - 1; } return lo; };
      const i = find(G.us, u[0]), j = find(G.vs, u[1]), C = G.cols + 1, a = j * C + i, L = [];
      const st = n => [G.us[n % C], G.vs[Math.floor(n / C)]], S = {[a]: st(a), [a + 1]: st(a + 1), [a + C]: st(a + C), [a + C + 1]: st(a + C + 1)};
      let t = [a, a + 1, a + C + 1], w = bary(S, t, u);
      if (Math.min(...w) < -1e-9) { const t2 = [a, a + C + 1, a + C], w2 = bary(S, t2, u); if (Math.min(...w2) > Math.min(...w)) { t = t2; w = w2; } }
      return [0, 1].map(d => w[0] * pts[t[0]][d] + w[1] * pts[t[1]][d] + w[2] * pts[t[2]][d]);
    }
    function triAt(x, from, to) {  // x in `from` space -> `to` space through the triangle holding it (else the least outside)
      let best = null, bw = -Infinity;
      for (const t of TRI.tris) { const w = bary(from, t, x), m = Math.min(...w); if (m > bw) { bw = m; best = [t, w]; } }
      const [t, w] = best; return [0, 1].map(d => w[0] * to[t[0]][d] + w[1] * to[t[1]][d] + w[2] * to[t[2]][d]);
    }
    function triDbl(mx, my) {
      const sp = pts.map(p => [p[0] * k + ox, p[1] * k + oy]);
      let best = -1, bd = 10 * 10;
      sp.forEach((p, n) => { const d = (p[0] - mx) ** 2 + (p[1] - my) ** 2; if (d < bd) { bd = d; best = n; } });
      if (best >= 0) return triRemove(best);
      let e = null, ed = 8 * 8;  // an edge: split it (a point inside a thin triangle would make slivers)
      for (const [a, b] of triEdges()) {
        const vx = sp[b][0] - sp[a][0], vy = sp[b][1] - sp[a][1], l2 = vx * vx + vy * vy || 1;
        const t = ((mx - sp[a][0]) * vx + (my - sp[a][1]) * vy) / l2; if (t < 0.08 || t > 0.92) continue;
        const d = (sp[a][0] + vx * t - mx) ** 2 + (sp[a][1] + vy * t - my) ** 2; if (d < ed) { ed = d; e = [a, b, t]; }
      }
      if (e) return triSplitEdge(...e);
      const x = [(mx - ox) / k, (my - oy) / k];
      const t = TRI.tris.find(t => Math.min(...bary(pts, t, x)) >= -1e-9);
      if (!t) return say('bấm đúp trong lưới để thêm điểm');
      const w = bary(pts, t, x), u = [0, 1].map(d => w[0] * TRI.st[t[0]][d] + w[1] * TRI.st[t[1]][d] + w[2] * TRI.st[t[2]][d]);
      relattice(() => {
        const m = pts.length; pts.push(x); TRI.st.push(u);
        const [a, b, c] = t; TRI.tris.splice(TRI.tris.indexOf(t), 1, [a, b, m], [b, c, m], [c, a, m]);
      }, `đã thêm điểm (${pts.length + 1} điểm, chưa lưu)`);
      sel = pts.length - 1; draw();
    }
    function triSplitEdge(a, b, t) {
      relattice(() => {
        const m = pts.length; pts.push(lerp(pts[a], pts[b], t)); TRI.st.push(lerp(TRI.st[a], TRI.st[b], t));
        const out = [];
        for (const f of TRI.tris) {
          const i = [0, 1, 2].find(i => (f[i] === a && f[(i + 1) % 3] === b) || (f[i] === b && f[(i + 1) % 3] === a));
          if (i === undefined) { out.push(f); continue; }
          const x = f[i], y = f[(i + 1) % 3], c = f[(i + 2) % 3]; out.push([x, m, c], [m, y, c]);
        }
        TRI.tris = out;
      }, `đã thêm điểm trên cạnh (${pts.length + 1} điểm, chưa lưu)`);
      sel = pts.length - 1; draw();
    }
    function earclip(poly, P, sign) {  // a simple polygon (point indices, turning `sign`) -> triangles, or null
      const V = poly.slice(), out = [];
      const inside = (d, a, b, c) => cross(P, a, b, d) * sign > 1e-12 && cross(P, b, c, d) * sign > 1e-12 && cross(P, c, a, d) * sign > 1e-12;
      while (V.length > 3) {
        let cut = false;
        for (let i = 0; i < V.length; i++) {
          const a = V[(i + V.length - 1) % V.length], b = V[i], c = V[(i + 1) % V.length];
          if (cross(P, a, b, c) * sign <= 1e-12) continue;
          if (V.some(d => d !== a && d !== b && d !== c && inside(d, a, b, c))) continue;
          out.push([a, b, c]); V.splice(i, 1); cut = true; break;
        }
        if (!cut) return null;
      }
      if (cross(P, V[0], V[1], V[2]) * sign <= 1e-12) return null;
      out.push(V); return out;
    }
    function triRemove(v) {
      const [u0, v0] = TRI.st[v], E = 1e-9;
      if ((u0 < E || u0 > 1 - E) && (v0 < E || v0 > 1 - E)) return say('điểm góc của template: không xoá được');
      if (!triFill(v)) return say('không xoá được điểm này (lỗ không lấp lại được)');
      relattice(() => triCut(v), `đã xoá điểm (${pts.length - 1} điểm, chưa lưu)`);
    }
    function triCut(v) {  // remove point v and fill its hole; false (nothing changed) for a box corner / a hole it cannot fill
      const [u0, v0] = TRI.st[v], E = 1e-9;
      if ((u0 < E || u0 > 1 - E) && (v0 < E || v0 > 1 - E)) return false;
      const fill = triFill(v); if (!fill) return false;
      const fix = i => i > v ? i - 1 : i;
      TRI.tris = [...TRI.tris.filter(t => !t.includes(v)), ...fill].map(t => t.map(fix));
      pts.splice(v, 1); TRI.st.splice(v, 1);
      return true;
    }
    function triFill(v) {  // the triangles that fill point v's hole (ear clipping on the template), or null
      const faces = TRI.tris.filter(t => t.includes(v));
      if (!faces.length) return null;
      const next = new Map(), sign = Math.sign(cross(TRI.st, ...faces[0])) || 1;
      for (const f of faces) { const i = f.indexOf(v); next.set(f[(i + 1) % 3], f[(i + 2) % 3]); }
      const ends = new Set(next.values());
      let start = [...next.keys()].find(a => !ends.has(a));  // an open link: the point is on the box's edge
      const ring = [];
      if (start === undefined) start = next.keys().next().value;
      for (let a = start, n = 0; a !== undefined && n <= next.size; n++) { ring.push(a); a = next.get(a); if (a === start) break; }
      return earclip(ring, TRI.st, sign);
    }
    q('k-lat').onclick = toLattice; q('k-tri').onclick = toTri;
    function step(from, to) {  // one snapshot from `from` back into the lattice, the current one onto `to`
      if (!from.length) return; bendDone(); Array.prototype.push.call(to, tagged()); pts = from.pop();
      if (pts.dims && (pts.dims[0] !== G.cols || pts.dims[1] !== G.rows)) { [G.cols, G.rows] = pts.dims; group = null; sel = -1; showDims(); }
      if (pts.us) { G.us = pts.us; G.vs = pts.vs; }
      if ('tri' in pts) { TRI = pts.tri; kindUi(); }
      hidePop();
      dirty = true; say('chưa lưu'); draw(); undoBtns();
    }
    function undo() { step(hist, fut); }
    function redo() { step(fut, hist); }
    function undoBtns() { q('undo').disabled = !hist.length; q('redo').disabled = !fut.length; }
    q('undo').onclick = undo; q('redo').onclick = redo;
    setMode();
    q('op').oninput = draw; q('edge').onchange = draw;
    q('layer').onchange = async () => { if (q('layer').value === 'ref') await loadRef(); draw(); };
    q('auto').onclick = () => { if (!G) return; hist.push(tagged()); [G.cols, G.rows] = G.dims0; G.us = even(G.cols); G.vs = even(G.rows); TRI = null; kindUi(); group = null; sel = -1; showDims(); pts = G.auto.map(p => p.slice()); dirty = true; say('máy tự ghép (chưa lưu)'); draw(); };
    q('flat').onclick = () => { if (!G) return; hist.push(pts.map(p => p.slice())); pts = flatGrid(); dirty = true; say('lưới phẳng (chưa lưu)'); draw(); };
    function setDims(n) {
      q('nMenu').hidden = true;
      if (!n) { ['nc', 'nr'].forEach(k2 => { const v = +q(k2).value; q(k2).classList.toggle('bad', !(Number.isInteger(v) && v >= 1 && v <= 80)); }); say('số cột, số hàng: 1–80'); return; }
      if (n[0] === G.cols && n[1] === G.rows) return showDims();
      if (dirty && !confirm('Đổi số ô sẽ bỏ các chỉnh chưa lưu. Tiếp tục?')) return showDims();
      load(n).catch(e => say(e.message));
    }
    // two boxes, typed one at a time: applied on Enter, or once the focus leaves both (tabbing from cols to rows
    // does not reload the grid half-typed)
    ['nc', 'nr'].forEach(k2 => {
      const inp = q(k2);
      inp.onkeydown = e => { if (e.key === 'Enter') { e.preventDefault(); setDims(typedDims()); inp.blur(); }
        else if (e.key === 'Escape') { showDims(); q('nMenu').hidden = true; inp.blur(); } };
      inp.onfocus = () => inp.select();
    });
    q('nc').closest('.fg-dims').addEventListener('focusout', e => {
      if (e.relatedTarget && e.currentTarget.contains(e.relatedTarget)) return;
      if (G && (+q('nc').value !== G.cols || +q('nr').value !== G.rows)) setDims(typedDims());
    });
    function openDims() {
      const m = q('nMenu');
      m.innerHTML = DIMS.map(([c, r]) => `<li data-v="${c}x${r}" class="${c === G.cols && r === G.rows ? 'on' : ''}">${dimTxt(c, r)}</li>`).join('');
      m.hidden = false;
    }
    q('nList').onmousedown = e => { e.preventDefault(); if (q('nMenu').hidden) openDims(); else q('nMenu').hidden = true; };
    q('nMenu').onmousedown = e => { const li = e.target.closest('li'); if (!li) return; e.preventDefault(); setDims(parseDims(li.dataset.v)); };
    const dimsAway = e => { if (!host.isConnected) return document.removeEventListener('mousedown', dimsAway);
      if (!e.target.closest('.fg-dims')) q('nMenu').hidden = true; };
    document.addEventListener('mousedown', dimsAway);
    q('save').onclick = async () => {
      say('đang lưu…');
      try {
        await o.api('PUT', `/templates/${o.templateId}/print-grid/${o.piece}`, TRI ? {cols: G.cols, rows: G.rows, points: pts, st: TRI.st, tris: TRI.tris}
          : {cols: G.cols, rows: G.rows, points: pts, us: isEven(G.us) ? null : G.us, vs: isEven(G.vs) ? null : G.vs});
        await o.api('POST', `/templates/${o.templateId}/publish`, {note: `ghép template ${o.piece}`});  // all mockups / runs use it
        G.saved = true; dirty = false; say('đã lưu'); o.onSaved && o.onSaved();
      } catch (e) { say(e.message); }
    };
    load().catch(e => say(e.message));
    return {get dirty() { return dirty; }, close: () => host._fgOff && host._fgOff()};
  }
  return {open};
})();

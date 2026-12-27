/* MLG study companion — core: page registry, router, and shared interactive components.
   Topic files call MLG.page({...}) and use MLG.graph / MLG.matrix / MLG.plot / MLG.la. */
(function () {
  'use strict';
  const pages = [];
  const byId = {};
  const SVGNS = 'http://www.w3.org/2000/svg';

  // ---------- small utilities ----------
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  function el(tag, attrs = {}, parent) {
    const isSvg = ['svg', 'g', 'circle', 'line', 'path', 'text', 'rect', 'polygon', 'polyline', 'marker', 'defs', 'ellipse', 'tspan', 'title'].includes(tag);
    const e = isSvg ? document.createElementNS(SVGNS, tag) : document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v == null) continue;
      if (k === 'text') e.textContent = v;
      else if (k === 'html') e.innerHTML = v;
      else if (k === 'class') e.setAttribute('class', v);
      else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
      else e.setAttribute(k, v);
    }
    if (parent) parent.appendChild(e);
    return e;
  }
  const store = {
    get(k, d) { try { const v = localStorage.getItem('mlg:' + k); return v == null ? d : JSON.parse(v); } catch (e) { return d; } },
    set(k, v) { try { localStorage.setItem('mlg:' + k, JSON.stringify(v)); } catch (e) { /* storage unavailable */ } }
  };
  function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
  const fmt = (x, d = 2) => (Math.abs(x) < 1e-9 ? 0 : x).toFixed(d);

  // seeded RNG (mulberry32) so "random" examples are reproducible
  function rng(seed = 1) {
    let a = seed >>> 0;
    const r = () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
    r.normal = () => { let u = 0, v = 0; while (u === 0) u = r(); while (v === 0) v = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };
    r.int = (n) => Math.floor(r() * n);
    r.pick = (arr) => arr[Math.floor(r() * arr.length)];
    return r;
  }

  // ---------- colour helpers ----------
  function hexToRgb(h) {
    h = h.replace('#', '');
    if (h.length === 3) h = h.split('').map(c => c + c).join('');
    const n = parseInt(h, 16); return [n >> 16 & 255, n >> 8 & 255, n & 255];
  }
  function mix(c1, c2, t) {
    const a = hexToRgb(c1), b = hexToRgb(c2);
    return 'rgb(' + a.map((x, i) => Math.round(x + (b[i] - x) * t)).join(',') + ')';
  }
  const color = {
    cat(i) { return css('--c' + ((i % 6) + 1)); },                       // categorical class colour
    seq(t) { t = Math.max(0, Math.min(1, t)); return mix(css('--sunk'), css('--node'), t); },   // 0..1 → pale → blue
    div(t) { t = Math.max(-1, Math.min(1, t)); return t >= 0 ? mix(css('--sunk'), css('--node'), t) : mix(css('--sunk'), css('--mark'), -t); }, // -1..1 → peach ↔ blue
    token: css
  };

  // ---------- linear algebra (dense, small) ----------
  const la = {
    zeros: (n, m = n) => Array.from({ length: n }, () => new Array(m).fill(0)),
    eye: (n) => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => +(i === j))),
    T: (A) => A[0].map((_, j) => A.map(r => r[j])),
    mul(A, B) {
      if (!Array.isArray(B[0])) return A.map(r => r.reduce((s, x, j) => s + x * B[j], 0));
      const n = A.length, m = B[0].length, k = B.length, C = la.zeros(n, m);
      for (let i = 0; i < n; i++) for (let t = 0; t < k; t++) { const a = A[i][t]; if (a) for (let j = 0; j < m; j++) C[i][j] += a * B[t][j]; }
      return C;
    },
    add: (A, B, s = 1) => A.map((r, i) => Array.isArray(r) ? r.map((x, j) => x + s * B[i][j]) : r + s * B[i]),
    scale: (A, s) => A.map(r => Array.isArray(r) ? r.map(x => x * s) : r * s),
    dot: (a, b) => a.reduce((s, x, i) => s + x * b[i], 0),
    norm: (a) => Math.sqrt(a.reduce((s, x) => s + x * x, 0)),
    // symmetric eigen-decomposition (Jacobi). returns {values, vectors} with vectors[k] = k-th eigenvector, ascending order
    eigSym(A0) {
      const n = A0.length, A = A0.map(r => r.slice()), V = la.eye(n);
      for (let sweep = 0; sweep < 100; sweep++) {
        let off = 0;
        for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += A[i][j] * A[i][j];
        if (off < 1e-18) break;
        for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
          if (Math.abs(A[p][q]) < 1e-14) continue;
          const th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
          const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1));
          const c = 1 / Math.sqrt(t * t + 1), s = t * c;
          for (let k = 0; k < n; k++) { const akp = A[k][p], akq = A[k][q]; A[k][p] = c * akp - s * akq; A[k][q] = s * akp + c * akq; }
          for (let k = 0; k < n; k++) { const apk = A[p][k], aqk = A[q][k]; A[p][k] = c * apk - s * aqk; A[q][k] = s * apk + c * aqk; }
          for (let k = 0; k < n; k++) { const vkp = V[k][p], vkq = V[k][q]; V[k][p] = c * vkp - s * vkq; V[k][q] = s * vkp + c * vkq; }
        }
      }
      const idx = A.map((_, i) => i).sort((a, b) => A[a][a] - A[b][b]);
      return { values: idx.map(i => A[i][i]), vectors: idx.map(i => V.map(r => r[i])) };
    },
    adj(n, edges, directed = false) {
      const A = la.zeros(n);
      edges.forEach(e => { const [s, t, w] = Array.isArray(e) ? e : [e.s, e.t, e.w]; A[s][t] = w ?? 1; if (!directed) A[t][s] = w ?? 1; });
      return A;
    },
    degrees: (A) => A.map(r => r.reduce((s, x) => s + x, 0)),
    softmax(v) { const m = Math.max(...v); const e = v.map(x => Math.exp(x - m)); const s = e.reduce((a, b) => a + b, 0); return e.map(x => x / s); },
    cos: (a, b) => la.dot(a, b) / (la.norm(a) * la.norm(b) || 1)
  };

  // ---------- layouts and sample graphs ----------
  const layout = {
    circle(n, w = 400, h = 300, pad = 40) {
      const r = Math.min(w, h) / 2 - pad;
      return Array.from({ length: n }, (_, i) => ({ x: w / 2 + r * Math.cos(2 * Math.PI * i / n - Math.PI / 2), y: h / 2 + r * Math.sin(2 * Math.PI * i / n - Math.PI / 2) }));
    },
    // Fruchterman–Reingold style force layout, deterministic for a given seed
    force(n, edges, { w = 520, h = 340, iters = 300, seed = 3, pad = 30 } = {}) {
      const R = rng(seed);
      const P = Array.from({ length: n }, () => ({ x: R() * w, y: R() * h }));
      const E = edges.map(e => Array.isArray(e) ? e : [e.s, e.t]);
      const k = Math.sqrt((w * h) / n) * 0.75;
      for (let it = 0; it < iters; it++) {
        const temp = (1 - it / iters) * w * 0.1;
        const D = P.map(() => ({ x: 0, y: 0 }));
        for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
          let dx = P[i].x - P[j].x, dy = P[i].y - P[j].y; const d = Math.max(Math.hypot(dx, dy), .01);
          const f = k * k / d; dx /= d; dy /= d;
          D[i].x += dx * f; D[i].y += dy * f; D[j].x -= dx * f; D[j].y -= dy * f;
        }
        E.forEach(([a, b]) => {
          if (a === b) return;
          let dx = P[a].x - P[b].x, dy = P[a].y - P[b].y; const d = Math.max(Math.hypot(dx, dy), .01);
          const f = d * d / k; dx /= d; dy /= d;
          D[a].x -= dx * f; D[a].y -= dy * f; D[b].x += dx * f; D[b].y += dy * f;
        });
        P.forEach((p, i) => {
          const d = Math.max(Math.hypot(D[i].x, D[i].y), .01);
          p.x += D[i].x / d * Math.min(d, temp); p.y += D[i].y / d * Math.min(d, temp);
          p.x += (w / 2 - p.x) * 0.01; p.y += (h / 2 - p.y) * 0.01;
        });
      }
      // fit to box
      const xs = P.map(p => p.x), ys = P.map(p => p.y);
      const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
      return P.map(p => ({ x: pad + (p.x - x0) / ((x1 - x0) || 1) * (w - 2 * pad), y: pad + (p.y - y0) / ((y1 - y0) || 1) * (h - 2 * pad) }));
    }
  };
  const samples = {
    // the 7-node digraph used throughout the lecture-2 notes (A..G)
    notesDigraph() {
      const ids = ['A', 'B', 'C', 'D', 'E', 'F', 'G'];
      const pos = { A: [150, 50], B: [330, 50], C: [70, 160], D: [130, 270], E: [400, 150], F: [260, 190], G: [410, 260] };
      const E = [['A', 'B'], ['A', 'C'], ['A', 'F'], ['B', 'D'], ['B', 'E'], ['B', 'F'], ['C', 'D'], ['D', 'C'], ['E', 'G'], ['F', 'F'], ['F', 'B'], ['G', 'E']];
      return { nodes: ids.map(id => ({ id, x: pos[id][0], y: pos[id][1] })), edges: E.map(([s, t]) => ({ s, t })), directed: true };
    },
    // two-community stochastic block model, reproducible
    sbm({ sizes = [10, 10], pin = 0.45, pout = 0.04, seed = 7 } = {}) {
      const R = rng(seed); const n = sizes.reduce((a, b) => a + b, 0); const block = [];
      sizes.forEach((s, b) => { for (let i = 0; i < s; i++) block.push(b); });
      const edges = [];
      for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) if (R() < (block[i] === block[j] ? pin : pout)) edges.push({ s: i, t: j });
      const pos = layout.force(n, edges, { seed });
      return { nodes: pos.map((p, i) => ({ id: i, x: p.x, y: p.y, label: String(i), group: block[i] })), edges, block };
    },
    // small undirected "friends" graph good for walks / similarity
    friends() {
      const ids = ['Ann', 'Bob', 'Cat', 'Dan', 'Eve', 'Fay', 'Gus', 'Hal'];
      const pos = [[90, 70], [210, 40], [180, 160], [70, 200], [320, 130], [440, 80], [430, 210], [310, 250]];
      const E = [[0, 1], [0, 2], [0, 3], [1, 2], [2, 3], [2, 4], [4, 5], [4, 6], [5, 6], [6, 7], [4, 7]];
      return { nodes: ids.map((id, i) => ({ id: i, label: id.slice(0, 2), name: id, x: pos[i][0], y: pos[i][1] })), edges: E.map(([s, t]) => ({ s, t })) };
    }
  };

  // ---------- graph component ----------
  /* MLG.graph(container, {nodes:[{id,x,y,label?}], edges:[{s,t,w?,label?}] or [[s,t]], directed?},
                {width, height, r, drag, edgeLabels, weightWidth})
     returns api: nodeStyle(fn), edgeStyle(fn), badge(id,text), onClick(fn), onHover(fn), pos(id), redraw() */
  function graph(container, data, opts = {}) {
    const W = opts.width || 480, H = opts.height || 300, R0 = opts.r || 15;
    const nodes = data.nodes.map(n => ({ ...n }));
    const idx = new Map(nodes.map((n, i) => [n.id, i]));
    const edges = data.edges.map(e => Array.isArray(e) ? { s: e[0], t: e[1], w: e[2] } : { ...e });
    const directed = !!data.directed;
    const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, role: 'img', 'aria-label': opts.label || 'graph' });
    const uid = 'g' + Math.random().toString(36).slice(2, 8);
    const defs = el('defs', {}, svg);
    ['', '-hot'].forEach(suf => {
      const m = el('marker', { id: uid + 'arr' + suf, viewBox: '0 0 10 10', refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto-start-reverse' }, defs);
      el('path', { d: 'M0,1 L10,5 L0,9 z', class: suf ? 'g-arrow-hot' : 'g-arrow' }, m);
    });
    const gE = el('g', {}, svg), gEL = el('g', {}, svg), gN = el('g', {}, svg);
    const has = new Set(edges.map(e => e.s + '→' + e.t));
    const eEls = edges.map(e => {
      const p = el('path', { class: 'g-edge' }, gE);
      if (directed) p.setAttribute('marker-end', `url(#${uid}arr)`);
      if (opts.weightWidth && e.w != null) p.style.strokeWidth = 1 + 2.5 * e.w;
      const lab = (opts.edgeLabels && (e.label ?? e.w) != null) ? el('text', { class: 'g-elab', text: e.label ?? e.w }, gEL) : null;
      return { p, lab };
    });
    const nEls = nodes.map((n, i) => {
      const g = el('g', { class: 'g-node', tabindex: opts.focusable ? 0 : null }, gN);
      const ring = el('circle', { class: 'ring', r: (n.r || R0) + 5, style: 'display:none' }, g);
      const c = el('circle', { class: 'body', r: n.r || R0 }, g);
      const t = el('text', { class: 'lab', text: n.label ?? n.id }, g);
      const b = el('text', { class: 'badge', y: -((n.r || R0) + 9), style: 'display:none' }, g);
      if (n.name) el('title', { text: n.name }, g);
      return { g, c, t, b, ring };
    });
    function edgePath(e, i) {
      const a = nodes[idx.get(e.s)], b = nodes[idx.get(e.t)];
      const ra = (a.r || R0), rb = (b.r || R0);
      if (e.s === e.t) { // self loop
        const x = a.x, y = a.y - ra;
        return { d: `M${x - 7},${y + 2} C${x - 26},${y - 34} ${x + 26},${y - 34} ${x + 7},${y + 2}`, mx: x, my: y - 26 };
      }
      let dx = b.x - a.x, dy = b.y - a.y; const d = Math.hypot(dx, dy) || 1; const ux = dx / d, uy = dy / d;
      const bend = (directed && has.has(e.t + '→' + e.s)) ? 18 : (e.bend || 0);
      const end = rb + (directed ? 3 : 0);
      if (!bend) {
        const x1 = a.x + ux * ra, y1 = a.y + uy * ra, x2 = b.x - ux * end, y2 = b.y - uy * end;
        return { d: `M${x1},${y1} L${x2},${y2}`, mx: (x1 + x2) / 2, my: (y1 + y2) / 2 };
      }
      const nx = -uy, ny = ux, cx = (a.x + b.x) / 2 + nx * bend, cy = (a.y + b.y) / 2 + ny * bend;
      const s1x = cx - a.x, s1y = cy - a.y, l1 = Math.hypot(s1x, s1y); const s2x = b.x - cx, s2y = b.y - cy, l2 = Math.hypot(s2x, s2y);
      const x1 = a.x + s1x / l1 * ra, y1 = a.y + s1y / l1 * ra, x2 = b.x - s2x / l2 * end, y2 = b.y - s2y / l2 * end;
      return { d: `M${x1},${y1} Q${cx},${cy} ${x2},${y2}`, mx: (a.x + b.x) / 2 + nx * bend / 2, my: (a.y + b.y) / 2 + ny * bend / 2 };
    }
    function redraw() {
      edges.forEach((e, i) => { const { d, mx, my } = edgePath(e, i); eEls[i].p.setAttribute('d', d); if (eEls[i].lab) { eEls[i].lab.setAttribute('x', mx); eEls[i].lab.setAttribute('y', my); } });
      nodes.forEach((n, i) => nEls[i].g.setAttribute('transform', `translate(${n.x},${n.y})`));
    }
    redraw();
    container.appendChild(svg);

    const handlers = { click: [], hover: [] };
    nEls.forEach((ne, i) => {
      ne.g.addEventListener('click', () => { if (!ne.g._dragged) handlers.click.forEach(f => f(nodes[i].id, nodes[i])); });
      ne.g.addEventListener('keydown', (ev) => { if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); handlers.click.forEach(f => f(nodes[i].id, nodes[i])); } });
      ne.g.addEventListener('pointerenter', () => handlers.hover.forEach(f => f(nodes[i].id, nodes[i])));
      ne.g.addEventListener('pointerleave', () => handlers.hover.forEach(f => f(null, null)));
      if (opts.drag !== false) {
        ne.g.addEventListener('pointerdown', (ev) => {
          ev.preventDefault(); ne.g._dragged = false; ne.g.setPointerCapture(ev.pointerId); ne.g.classList.add('drag');
          const pt = svg.createSVGPoint();
          const move = (mv) => {
            pt.x = mv.clientX; pt.y = mv.clientY; const p = pt.matrixTransform(svg.getScreenCTM().inverse());
            const nx = Math.max(10, Math.min(W - 10, p.x)), ny = Math.max(10, Math.min(H - 10, p.y));
            if (Math.hypot(nx - nodes[i].x, ny - nodes[i].y) > 1.5) ne.g._dragged = true;
            nodes[i].x = nx; nodes[i].y = ny; redraw();
          };
          const up = () => { ne.g.removeEventListener('pointermove', move); ne.g.removeEventListener('pointerup', up); ne.g.classList.remove('drag'); setTimeout(() => { ne.g._dragged = false; }, 0); };
          ne.g.addEventListener('pointermove', move); ne.g.addEventListener('pointerup', up);
        });
      }
    });

    const api = {
      svg, nodes, edges,
      el: (id) => nEls[idx.get(id)],
      // fn(node, i) -> {fill, r, ring:bool, dim:bool, label, light:bool}
      nodeStyle(fn) {
        nodes.forEach((n, i) => {
          const s = fn(n, i) || {}; const ne = nEls[i];
          ne.c.style.fill = s.fill || ''; ne.c.setAttribute('r', s.r || n.r || R0);
          ne.ring.setAttribute('r', (s.r || n.r || R0) + 5); ne.ring.style.display = s.ring ? '' : 'none';
          ne.g.classList.toggle('dim', !!s.dim); ne.g.classList.toggle('light', !!s.light);
          if (s.label != null) ne.t.textContent = s.label;
        });
        return api;
      },
      // fn(edge, i) -> {hot, dim, color, width}
      edgeStyle(fn) {
        edges.forEach((e, i) => {
          const s = fn(e, i) || {}; const p = eEls[i].p;
          p.classList.toggle('hot', !!s.hot); p.classList.toggle('dim', !!s.dim);
          p.style.stroke = s.color || ''; p.style.strokeWidth = s.width ? s.width : (opts.weightWidth && e.w != null ? 1 + 2.5 * e.w : '');
          if (directed) p.setAttribute('marker-end', `url(#${uid}arr${s.hot ? '-hot' : ''})`);
          if (eEls[i].lab && s.label != null) eEls[i].lab.textContent = s.label;
        });
        return api;
      },
      badge(id, text) { const ne = nEls[idx.get(id)]; ne.b.textContent = text ?? ''; ne.b.style.display = text == null || text === '' ? 'none' : ''; return api; },
      badges(fn) { nodes.forEach((n, i) => api.badge(n.id, fn(n, i))); return api; },
      onClick(f) { handlers.click.push(f); nEls.forEach(ne => ne.g.setAttribute('tabindex', 0)); return api; },
      onHover(f) { handlers.hover.push(f); return api; },
      neighbors(id, dir = 'out') {
        return edges.filter(e => directed ? (dir === 'out' ? e.s === id : dir === 'in' ? e.t === id : e.s === id || e.t === id) : (e.s === id || e.t === id))
          .map(e => (e.s === id ? e.t : e.s));
      },
      index: (id) => idx.get(id),
      redraw
    };
    return api;
  }

  // ---------- matrix component ----------
  /* MLG.matrix(container, M, {rows, cols, fmt:(x)=>str, heat:bool|'div', hot:(i,j)=>bool, on:(i,j,x)=>bool}) */
  function matrix(container, M, o = {}) {
    const rows = o.rows || M.map((_, i) => i), cols = o.cols || (M[0] || []).map((_, j) => j);
    const f = o.fmt || (x => Number.isInteger(x) ? x : fmt(x));
    let max = 0; M.forEach(r => r.forEach(x => { max = Math.max(max, Math.abs(x)); }));
    let h = '<div class="stage"><table class="mat"><tr><th></th>' + cols.map(c => `<th>${c}</th>`).join('') + '</tr>';
    M.forEach((r, i) => {
      h += `<tr><th>${rows[i]}</th>` + r.map((x, j) => {
        const cls = [(o.on ? o.on(i, j, x) : (!o.heat && x === 1)) ? 'on' : '', o.hot && o.hot(i, j) ? 'hot' : ''].join(' ').trim();
        let st = '';
        if (o.heat && max > 0) { const bg = o.heat === 'div' ? color.div(x / max) : color.seq(Math.abs(x) / max); st = ` style="background:${bg};${Math.abs(x) / max > .6 ? 'color:#fff' : ''}"`; }
        return `<td class="${cls}"${st}>${f(x)}</td>`;
      }).join('') + '</tr>';
    });
    h += '</table></div>';
    container.innerHTML = h;
  }

  // ---------- simple plot (lines + scatter) ----------
  /* MLG.plot(container, {width,height, x:[min,max], y:[min,max], xlabel, ylabel,
       lines:[{pts:[[x,y]...], color, dash}], points:[{x,y,color,r,label}]}) */
  function plot(container, o) {
    const W = o.width || 460, H = o.height || 260, m = { l: 44, r: 14, t: 14, b: 34 };
    const [x0, x1] = o.x, [y0, y1] = o.y;
    const sx = x => m.l + (x - x0) / (x1 - x0) * (W - m.l - m.r), sy = y => H - m.b - (y - y0) / (y1 - y0) * (H - m.t - m.b);
    const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, width: W, role: 'img', 'aria-label': o.label || 'plot' });
    const ticks = (a, b, n = 5) => { const st = (b - a) / n; return Array.from({ length: n + 1 }, (_, i) => a + i * st); };
    const tf = o.tickFmt || (v => Math.abs(v) >= 100 || Number.isInteger(v) ? Math.round(v) : v.toFixed(1));
    ticks(y0, y1, o.yticks || 4).forEach(v => { el('line', { class: 'p-grid', x1: m.l, x2: W - m.r, y1: sy(v), y2: sy(v) }, svg); el('text', { class: 'p-tick', x: m.l - 6, y: sy(v) + 3, 'text-anchor': 'end', text: tf(v) }, svg); });
    ticks(x0, x1, o.xticks || 5).forEach(v => el('text', { class: 'p-tick', x: sx(v), y: H - m.b + 14, 'text-anchor': 'middle', text: tf(v) }, svg));
    el('line', { class: 'p-axis', x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b }, svg);
    el('line', { class: 'p-axis', x1: m.l, x2: m.l, y1: m.t, y2: H - m.b }, svg);
    if (o.xlabel) el('text', { class: 'p-tick', x: (W + m.l) / 2, y: H - 4, 'text-anchor': 'middle', text: o.xlabel }, svg);
    if (o.ylabel) el('text', { class: 'p-tick', x: 10, y: (H - m.b + m.t) / 2, 'text-anchor': 'middle', transform: `rotate(-90 10 ${(H - m.b + m.t) / 2})`, text: o.ylabel }, svg);
    (o.lines || []).forEach(L => {
      const p = el('path', { class: 'p-line', d: L.pts.map((q, i) => (i ? 'L' : 'M') + sx(q[0]) + ',' + sy(q[1])).join(' ') }, svg);
      if (L.color) p.style.stroke = L.color; if (L.dash) p.setAttribute('stroke-dasharray', L.dash); if (L.width) p.style.strokeWidth = L.width;
    });
    (o.points || []).forEach(P => {
      const c = el('circle', { cx: sx(P.x), cy: sy(P.y), r: P.r || 5 }, svg); c.style.fill = P.color || css('--node'); c.style.stroke = css('--surface'); c.style.strokeWidth = 1.5;
      if (P.title) el('title', { text: P.title }, c);
      if (P.label) el('text', { class: 'p-label', x: sx(P.x) + 8, y: sy(P.y) + 4, text: P.label }, svg);
    });
    container.innerHTML = ''; container.appendChild(svg);
    return { svg, sx, sy };
  }

  // ---------- math ----------
  function typeset(root) {
    if (window.MathJax && MathJax.typesetPromise) {
      MathJax.typesetClear && MathJax.typesetClear([root]);
      return MathJax.typesetPromise([root]).catch(() => {});
    }
    // MathJax still loading: retry shortly
    setTimeout(() => typeset(root), 300);
  }

  // ---------- quiz ----------
  function renderQuiz(container, qs, pageId) {
    const wrap = el('div', { class: 'quiz' }, container);
    let answered = 0, right = 0;
    const score = el('p', { class: 'qscore', text: `0 / ${qs.length} answered` });
    qs.forEach((q, qi) => {
      const card = el('div', { class: 'qcard' }, wrap);
      el('div', { class: 'qn', text: `Question ${qi + 1}` }, card);
      el('div', { class: 'qq', html: q.q }, card);
      const opts = el('div', { class: 'qopts' }, card);
      const why = el('div', { class: 'qwhy', hidden: '' }, card);
      q.a.forEach((txt, ai) => {
        const b = el('button', { class: 'qopt', html: txt, type: 'button' }, opts);
        b.addEventListener('click', () => {
          if (card.dataset.done) return;
          card.dataset.done = 1; answered++;
          const ok = ai === q.correct; if (ok) right++;
          $$('.qopt', opts).forEach((o, k) => { o.setAttribute('disabled', ''); if (k === q.correct) o.classList.add('right'); });
          if (!ok) b.classList.add('wrong');
          why.innerHTML = (ok ? '<strong>Right.</strong> ' : '<strong>Not quite.</strong> ') + (q.why || '');
          why.classList.toggle('miss', !ok); why.hidden = false; typeset(why);
          score.textContent = `${right} / ${qs.length} correct` + (answered < qs.length ? ` · ${qs.length - answered} to go` : ' · all done');
        });
      });
    });
    wrap.appendChild(score);
    const reset = el('button', { class: 'btn ghost', type: 'button', text: 'Reset quiz' }, wrap);
    reset.style.alignSelf = 'flex-start';
    reset.addEventListener('click', () => { container.innerHTML = ''; renderQuiz(container, qs, pageId); typeset(container); });
  }

  // ---------- registry, nav, router ----------
  function page(def) { pages.push(def); byId[def.id] = def; }
  const done = new Set(store.get('done', []));
  function setDone(id, v) { v ? done.add(id) : done.delete(id); store.set('done', [...done]); buildNav(); }

  const PART_ORDER = [];
  function ordered() { return pages.filter(p => p.kind !== 'home').sort((a, b) => (a.order ?? 99) - (b.order ?? 99)); }

  function buildNav() {
    const nav = $('#nav'); if (!nav) return;
    const cur = location.hash.slice(1);
    const parts = [];
    ordered().forEach(p => { let part = parts.find(x => x.name === p.part); if (!part) parts.push(part = { name: p.part, items: [] }); part.items.push(p); });
    nav.innerHTML = parts.map(pt => `<div class="navpart"><span>${pt.name}</span>${pt.items.map(p =>
      `<a class="navlink${p.id === cur ? ' active' : ''}${done.has(p.id) ? ' done' : ''}" href="#${p.id}"><i></i><span>${p.short || p.title}${p.lectures ? `<em>${p.lectures}</em>` : ''}</span></a>`).join('')}</div>`).join('');
  }

  function render() {
    const id = location.hash.slice(1);
    const p = byId[id] || pages.find(x => x.kind === 'home');
    const main = $('#main');
    const list = ordered(); const i = list.indexOf(p);
    let h = '<article class="page">';
    if (p.kind !== 'home') {
      h += `<header class="phead"><div class="eyebrow">${p.part}${p.lectures ? ' · ' + p.lectures : ''}</div><h1>${p.title}</h1>${p.blurb ? `<p class="blurb">${p.blurb}</p>` : ''}`;
      if (p.prereqs && p.prereqs.length) h += `<div class="chips"><span class="chip">builds on</span>${p.prereqs.filter(x => byId[x]).map(x => `<a class="chip" href="#${x}">${byId[x].short || byId[x].title}</a>`).join('')}</div>`;
      h += '<nav class="toc" aria-label="On this page"></nav></header>';
    }
    h += (typeof p.html === 'function' ? p.html() : p.html || '');
    if (p.quiz && p.quiz.length) h += '<h2 id="check">Check yourself</h2><div id="quiz"></div>';
    if (p.kind !== 'home') {
      const prev = list[i - 1], next = list[i + 1];
      h += `<footer class="pfoot"><button class="btn ${done.has(p.id) ? 'ghost' : ''} donebtn" id="donebtn" type="button">${done.has(p.id) ? '✓ Studied — click to unmark' : 'Mark this topic as studied'}</button>
        <div class="pnav">${prev ? `<a href="#${prev.id}"><small>Previous</small>${prev.short || prev.title}</a>` : '<span></span>'}${next ? `<a class="next" href="#${next.id}"><small>Next</small>${next.short || next.title}</a>` : ''}</div></footer>`;
    }
    h += '</article>';
    main.innerHTML = h;
    document.title = (p.kind === 'home' ? '' : (p.short || p.title) + ' · ') + 'MLG Study Companion';

    const toc = $('.toc', main);
    if (toc) {
      const hs = $$('.page > h2', main);
      if (hs.length < 2) toc.remove();
      else hs.forEach(hh => { const b = el('button', { type: 'button', text: hh.textContent }, toc); b.addEventListener('click', () => hh.scrollIntoView({ block: 'start' })); });
    }
    if (p.quiz && p.quiz.length) renderQuiz($('#quiz', main), p.quiz, p.id);
    const db = $('#donebtn', main); if (db) db.addEventListener('click', () => { setDone(p.id, !done.has(p.id)); render(); });
    try { p.init && p.init(main); } catch (err) { console.error('init failed for', p.id, err); }
    typeset(main);
    buildNav();
    window.scrollTo(0, 0);
    $('.side')?.classList.remove('open'); $('.scrim')?.remove();
  }

  /* Light by default, whatever the computer uses; the button switches and remembers. */
  function setTheme(t) {
    document.documentElement.dataset.theme = t;
    const b = $('#themebtn'); if (b) b.textContent = t === 'dark' ? '☀ Light mode' : '☾ Dark mode';
  }
  function addThemeButton() {
    const nav = $('#nav'); if (!nav || $('#themebtn')) return;
    const b = document.createElement('button'); b.id = 'themebtn'; b.type = 'button'; b.className = 'btn ghost';
    b.style.alignSelf = 'flex-start';
    nav.before(b);
    b.addEventListener('click', () => {
      const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark', y = window.scrollY;
      store.set('theme', t); setTheme(t);
      render(); // figures read their colours when they are drawn
      requestAnimationFrame(() => window.scrollTo({ top: y, behavior: 'instant' }));
    });
  }

  function boot() {
    addThemeButton();
    setTheme(store.get('theme', 'light') === 'dark' ? 'dark' : 'light');
    buildNav();
    render();
    window.addEventListener('hashchange', render);
    const tb = $('#menubtn');
    tb && tb.addEventListener('click', () => {
      const side = $('.side'); side.classList.add('open');
      const s = el('div', { class: 'scrim' }, document.body); s.addEventListener('click', () => { side.classList.remove('open'); s.remove(); });
    });
  }

  window.MLG = { page, pages, byId, boot, graph, matrix, plot, la, layout, samples, rng, color, el, $, $$, fmt, typeset, store, done };
})();

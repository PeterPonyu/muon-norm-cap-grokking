/* Two weights of one neuron, trained in the browser with the step rule of Muon, once freely and once under a cap.
   For a 1 x 2 matrix the orthogonalised update is the update divided by its length, so every step has the length ETA.
   After a step the capped weights are scaled back to k times the starting length if they are longer; never the other way.
   The fourteen points are invented. Nothing here is data of the study. */
(() => {
  'use strict';
  const $ = (s) => document.querySelector(s), N = 80, ETA = 0.1, BETA = 0.9, TAU = 2 * Math.PI, rad = Math.PI / 180;
  const S = (tag, at = {}, ...kids) => { const e = document.createElementNS('http://www.w3.org/2000/svg', tag); for (const k in at) e.setAttribute(k, at[k]); e.append(...kids); return e; };
  const turn = ([x, y], a = -38 * rad) => [x * Math.cos(a) - y * Math.sin(a), x * Math.sin(a) + y * Math.cos(a)];
  const X = [[2.9, 0.7], [2.4, 1], [3.3, 0.4], [2, 0.2], [0.25, 0.75], [0.05, 1.05], [1.1, 0.55], [-3, -0.5], [-2.5, -1.1], [-3.4, -0.8], [-1.9, -0.35], [-0.2, -0.95], [0.05, -0.8], [-1.2, -0.7]].map((p) => turn(p)), Y = X.map((_, i) => (i < 7 ? 1 : -1));
  function train(angle, cap) {
    let w = [Math.cos(angle), Math.sin(angle)], b = [0, 0]; const out = [w];
    for (let s = 0; s < N; s++) {
      const g = [0, 0]; X.forEach((x, i) => { const p = Y[i] / (1 + Math.exp(Y[i] * (w[0] * x[0] + w[1] * x[1]))); g[0] -= p * x[0]; g[1] -= p * x[1]; });
      b = [BETA * b[0] + g[0], BETA * b[1] + g[1]]; const u = [g[0] + BETA * b[0], g[1] + BETA * b[1]], l = Math.hypot(...u) || 1;
      w = [w[0] - ETA * u[0] / l, w[1] - ETA * u[1] / l]; const n = Math.hypot(...w); if (cap && n > cap) w = [w[0] * cap / n, w[1] * cap / n]; out.push(w);
    }
    return out;
  }
  const st = { k: 2, angle: 158 * rad, t: N }, kIn = $('#k'), tIn = $('#t'), OTHERS = Array.from({ length: 24 }, (_, i) => (i * 15 + 8) * rad), freeOthers = OTHERS.map((a) => train(a, 0));
  let free, capped, cappedOthers, G; const len = (w) => Math.hypot(...w), f1 = (x) => x.toFixed(1);
  const solve = () => { free = train(st.angle, 0); capped = train(st.angle, st.k); cappedOthers = OTHERS.map((a) => train(a, st.k)); };

  /* ---- the plate ---- */
  const plate = $('#plate'), svg = S('svg'), back = S('g', { 'aria-hidden': 'true' }), main = S('g', { 'aria-hidden': 'true' });
  const knob = S('g', { class: 'knob', 'aria-hidden': 'true' }, S('circle', { class: 'r', r: 9 }), S('circle', { class: 'hit', r: 25 }));
  const tip = S('g', { class: 'knob', role: 'slider', tabindex: 0, 'aria-label': 'Starting direction', 'aria-valuemin': 0, 'aria-valuemax': 359 }, S('circle', { class: 'foc', r: 17 }), S('circle', { class: 'w', r: 8 }), S('circle', { class: 'hit', r: 25 }));
  svg.append(back, main, knob, tip); plate.append(svg);
  const P = ([x, y]) => [G.x + x * G.u, G.y - y * G.u], path = (pts) => 'M' + pts.map((p) => P(p).map((v) => v.toFixed(1)).join(' ')).join('L'), dots = (pts) => pts.map((p) => 'M' + P(p).map((v) => v.toFixed(1)).join(' ') + 'h0').join('');
  function layout() {
    const W = Math.max(280, plate.clientWidth), small = W < 560, u = W / (small ? 9.4 : 12.7), H = Math.round(u * (small ? 8.9 : 8.7)); G = { W, H, u, x: u * (small ? 4.42 : 4.5), y: H / 2, small };
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`); draw();
  }
  function draw() {
    const { W, H, u, x, y, small } = G, r = st.k * u, a = small ? 4 : 6; let f = '';
    for (let i = -Math.floor(x / u); x + i * u < W; i++) for (let j = -Math.floor(y / u); y + j * u < H; j++) f += `M${x + i * u - a} ${y + j * u}h${2 * a}m${-a} ${-a}v${2 * a}`;
    back.replaceChildren(S('path', { class: 'fid', d: f }), S('path', { class: 'f0', d: freeOthers.map(path).join('') }), S('circle', { class: 'body', cx: x, cy: y, r: r + 5 }), S('circle', { class: 'edge', cx: x, cy: y, r: r + 1.5 }), S('circle', { class: 'edge', cx: x, cy: y, r: r + 8.5 }), S('circle', { class: 'start', cx: x, cy: y, r: u }), S('path', { class: 'f1', d: cappedOthers.map(path).join('') }));
    const A = free.slice(0, st.t + 1), B = capped.slice(0, st.t + 1), pa = P(A[st.t]), pb = P(B[st.t]), [sx, sy] = P(free[0]), ang = Math.atan2(sy - y, sx - x), h = small ? 9 : 13;
    main.replaceChildren(S('path', { class: 'free', d: path(A) }), S('path', { class: 'fd', d: dots(A), style: small ? 'stroke-width:3.4' : '' }), S('path', { class: 'capd', d: path(B) }), S('path', { class: 'cd', d: dots(B), style: small ? 'stroke-width:4.6' : '' }),
      S('path', { class: 'arrow', d: `M${x} ${y}L${sx - 10 * Math.cos(ang)} ${sy - 10 * Math.sin(ang)}m${-h * Math.cos(ang - 0.5)} ${-h * Math.sin(ang - 0.5)}L${sx - 6 * Math.cos(ang)} ${sy - 6 * Math.sin(ang)}L${sx - 10 * Math.cos(ang) - h * Math.cos(ang + 0.5)} ${sy - 10 * Math.sin(ang) - h * Math.sin(ang + 0.5)}` }),
      S('circle', { class: 'tipc', cx: pb[0], cy: pb[1], r: small ? 6 : 8 }), S('circle', { class: 'tipf', cx: pa[0], cy: pa[1], r: small ? 5 : 6.5 }));
    const ka = 135 * rad, kx = x + (r + 5) * Math.cos(ka), ky = y - (r + 5) * Math.sin(ka), e = P(capped[N]), far = st.k > 3.2, busy = [];
    free.concat(capped).forEach((w) => busy.push([...P(w), 3])); for (let i = 0; i < 9; i++) busy.push([x + (sx - x) * i / 8, y + (sy - y) * i / 8, 4]);
    for (let i = 0; i < 72; i++) busy.push([x + (r + 5) * Math.cos(i * 5 * rad), y + (r + 5) * Math.sin(i * 5 * rad), 1]); freeOthers.concat(cappedOthers).forEach((t) => t.forEach((w, i) => i % 3 || busy.push([...P(w), 0.12])));
    const text = (s, c) => { const t = S('text', { class: 'lab ' + c, style: small ? 'font-size:14px' : 'font-size:17px' }, s); main.append(t); return t; };
    const place = (t, spots) => { const w = t.getComputedTextLength(), h = small ? 14 : 17; let best = [Infinity]; spots.forEach(([a, b], n) => { if (a < 8 || b < h + 6 || a + w > W - 8 || b > H - 10) return; let c = n * 0.4; for (const [p, q, v] of busy) if (p > a - 7 && p < a + w + 7 && q > b - h - 4 && q < b + 9) c += v; if (c < best[0]) best = [c, a, b]; }); if (best[1]) { t.setAttribute('x', best[1]); t.setAttribute('y', best[2]); } return w; };
    const cap = text(`cap ${f1(st.k)}`, 'stl'), cw = cap.getComputedTextLength(); cap.setAttribute('x', far ? kx + 16 : kx - 14 - cw); cap.setAttribute('y', far ? ky + 24 : ky - 12); busy.push([kx - 14 - cw / 2, ky - 16, 20], [kx, ky, 20]);
    const tw = text('with the cap', 'cop'), wo = text('without a cap', ''), l1 = tw.getComputedTextLength(), l2 = wo.getComputedTextLength(), R = r + 22, ring = (d) => [x + R * Math.cos(d * rad), y - R * Math.sin(d * rad) + 6];
    place(tw, [[e[0] - 16 - l1, e[1] + 5], [e[0] - 16 - l1, e[1] - 16], [e[0] - 16 - l1, e[1] + 32], ring(-42), ring(-60), ring(48), ring(62), [x - l1 / 2, y + R + 14], [x - l1 / 2, y - R - 4]]);
    place(wo, [0.62, 0.7, 0.8, 0.52, 0.9, 0.42].flatMap((v) => { const q = P(free[Math.round(N * v)]); return [[q[0] + 14, q[1] + 26], [Math.min(q[0] + 14, W - l2 - 10), q[1] + 30], [q[0] - l2 - 12, q[1] - 12], [Math.min(q[0] - 10, W - l2 - 10), q[1] - 24]]; }));
    knob.setAttribute('transform', `translate(${kx} ${ky})`); tip.setAttribute('transform', `translate(${sx} ${sy})`); const deg = Math.round(((st.angle / rad) % 360 + 360) % 360); tip.setAttribute('aria-valuenow', deg); tip.setAttribute('aria-valuetext', `${deg} degrees`);
    norm(); points(); $('#kOut').textContent = f1(st.k); $('#tOut').textContent = st.t; if (+kIn.value !== st.k) kIn.value = st.k; if (+tIn.value !== st.t) tIn.value = st.t;
  }
  /* ---- length against step ---- */
  function norm() {
    const el = $('#norm'), W = Math.max(280, el.clientWidth), small = W < 560, H = small ? 200 : 262, L = 26, Rr = small ? 12 : 116, T = 12, B = H - 26, sx = (s) => L + (W - L - Rr) * s / N, sy = (v) => B - (B - T) * v / 9.2, line = (w) => 'M' + w.map((p, i) => `${sx(i).toFixed(1)} ${sy(len(p)).toFixed(1)}`).join('L'), s = S('svg', { viewBox: `0 0 ${W} ${H}` }); let g = '';
    for (const v of [0, 2, 4, 6, 8]) { g += `M${L} ${sy(v)}H${W - Rr}`; s.append(S('text', { x: L - 8, y: sy(v) + 5, 'text-anchor': 'end' }, String(v))); }
    for (let i = 0; i <= N; i += 20) s.append(S('text', { x: sx(i), y: H - 6, 'text-anchor': i === N && small ? 'end' : 'middle' }, i ? String(i) : 'step 0'));
    const a = len(free[st.t]), b = len(capped[st.t]), end = len(free[N]);
    s.append(S('path', { class: 'grid', d: g }), S('path', { class: 'f0', d: freeOthers.map(line).join('') }), S('path', { class: 'capl', d: `M${L} ${sy(st.k)}H${W - Rr}` }), S('path', { class: 'now', d: `M${sx(st.t)} ${T - 6}V${B}` }), S('path', { class: 'free', d: line(free), style: 'stroke-width:3' }), S('path', { class: 'capd', d: line(capped), style: 'stroke-width:3.4' }), S('circle', { class: 'tipf', cx: sx(st.t), cy: sy(a), r: 5.5 }), S('circle', { class: 'tipc', cx: sx(st.t), cy: sy(b), r: 5.5 }));
    const t = (x, y, v, c, an) => S('text', { class: 'lab p ' + c, x, y, 'text-anchor': an }, v);
    if (small) s.append(t(L + 6, sy(7) + 5, `without a cap ${f1(a)}`, '', 'start'), t(sx(N) - 4, sy(st.k) + (st.k > 1.6 ? 21 : -10), `with the cap ${f1(b)}`, 'cop', 'end')); else s.append(t(sx(N) + 12, sy(end) + 5, `no cap ${f1(a)}`, '', 'start'), t(sx(N) + 12, sy(st.k) + 5, `cap ${f1(b)}`, 'cop', 'start'));
    el.replaceChildren(s); el.setAttribute('aria-label', `Length of the weights in units of the start. At step ${st.t}: ${f1(a)} without a cap, ${f1(b)} with a cap of ${f1(st.k)}.`);
  }
  /* ---- the points and the line between them ---- */
  function points() {
    const el = $('#pts'), W = Math.max(260, el.clientWidth), H = 206, u = Math.min(W / 8, H / 6.6), c = [W / 2, H / 2], q = (p) => [c[0] + p[0] * u, c[1] - p[1] * u], s = S('svg', { viewBox: `0 0 ${W} ${H}` });
    const cut = (w) => { const l = len(w) || 1, d = [-w[1] / l * 9, w[0] / l * 9]; return `M${q(d).map(f1).join(' ')}L${q([-d[0], -d[1]]).map(f1).join(' ')}`; };
    s.append(S('path', { class: 'free', d: cut(free[st.t]), style: 'stroke-width:6' }), S('path', { class: 'capd', d: cut(capped[st.t]), style: 'stroke-width:2.6' }));
    X.forEach((p, i) => { const [x, y] = q(p); s.append(S('circle', { class: Y[i] > 0 ? 'pa' : 'pb', cx: x, cy: y, r: 6 })); }); el.replaceChildren(s);
    const right = (w) => X.filter((p, i) => Y[i] * (w[0] * p[0] + w[1] * p[1]) > 0).length; el.setAttribute('aria-label', `Fourteen points of two groups and the lines between them. At step ${st.t} the free weights separate ${right(free[st.t])} points correctly, the capped weights ${right(capped[st.t])}.`);
  }
  /* ---- from gradient to step ---- */
  function turns() {
    const el = $('#turns'), W = Math.max(280, el.clientWidth), cols = W < 560 ? 3 : 6, w = W / cols, h = w * 0.94 + 34, r = w * 0.36, s = S('svg', { viewBox: `0 0 ${W} ${h * (6 / cols)}` }); let v = [0.954, 0.3];
    for (let i = 0; i < 6; i++) { const x = (i % cols + 0.5) * w, y = Math.floor(i / cols) * h + w * 0.47, a = -28 * rad, at = (t) => { const p = [v[0] * Math.cos(t), v[1] * Math.sin(t)]; return [x + r * (p[0] * Math.cos(a) - p[1] * Math.sin(a)), y + r * (p[0] * Math.sin(a) + p[1] * Math.cos(a))]; };
      s.append(S('circle', { class: 'start', cx: x, cy: y, r })); for (let j = 0; j < 12; j++) { const [px, py] = at(j * TAU / 12); s.append(S('path', { class: i === 5 ? 'capd' : 'free', d: `M${x} ${y}L${px} ${py}`, style: 'stroke-width:1' }), S('circle', { class: i === 5 ? 'tipc' : 'tipf', cx: px, cy: py, r: 2.6 })); }
      s.append(S('ellipse', { class: i === 5 ? 'capd' : 'free', cx: x, cy: y, rx: r * v[0], ry: r * v[1], transform: `rotate(-28 ${x} ${y})`, style: 'stroke-width:3' }), S('text', { x, y: y + w * 0.47 + 16, 'text-anchor': 'middle', style: 'font-size:15px' }, `${v[0].toFixed(2)} · ${v[1].toFixed(2)}`)); v = v.map((q) => (3 * q - q ** 3) / 2); }
    el.replaceChildren(s);
  }
  /* ---- the cap on many arrows ---- */
  function fan() {
    const el = $('#fan'), W = Math.max(260, el.clientWidth), R = Math.min(W * 0.27, 128), H = R * 1.62 + 30, x = W / 2, y = H - 24, s = S('svg', { viewBox: `0 0 ${W} ${H}` }), at = (d, l) => [x + R * l * Math.cos(d * rad), y - R * l * Math.sin(d * rad)];
    s.append(S('path', { class: 'body', d: `M${x - R - 4} ${y}A${R + 4} ${R + 4} 0 0 1 ${x + R + 4} ${y}` }), S('path', { class: 'axis', d: `M${x - R * 1.62} ${y}H${x + R * 1.62}` }));
    [1.5, 0.55, 1.28, 0.82, 1.46, 0.4, 1.2, 0.7, 1.52, 0.6, 1.34].forEach((l, i) => { const d = 165 - i * 15, over = l > 1, [a, b] = at(d, Math.min(l, 1)), [p, q] = at(d, l), v = d * rad, h = 8, c = over ? 'capd' : 'free';
      if (over) s.append(S('path', { class: 'now', d: `M${a} ${b}L${p} ${q}`, style: 'stroke-width:1.4' }), S('circle', { class: 'pb', cx: p, cy: q, r: 4 }));
      s.append(S('path', { class: c, d: `M${x} ${y}L${a} ${b}M${a - h * Math.cos(v - 0.45)} ${b + h * Math.sin(v - 0.45)}L${a} ${b}L${a - h * Math.cos(v + 0.45)} ${b + h * Math.sin(v + 0.45)}`, style: 'stroke-width:2.4;stroke-linecap:round;stroke-linejoin:round' })); });
    s.append(S('text', { x: x - R - 4, y: y + 18, 'text-anchor': 'middle', class: 'stl', style: 'font-weight:600' }, 'cap'), S('text', { x: x + R + 4, y: y + 18, 'text-anchor': 'middle', class: 'stl', style: 'font-weight:600' }, 'cap')); el.replaceChildren(s);
  }
  /* ---- controls ---- */
  const setK = (k) => { st.k = Math.round(Math.min(4, Math.max(1, k)) * 10) / 10; solve(); draw(); }, setA = (a) => { st.angle = a; solve(); draw(); };
  let raf; const stop = () => { cancelAnimationFrame(raf); raf = 0; };
  const run = () => { stop(); if (matchMedia('(prefers-reduced-motion: reduce)').matches) { st.t = N; draw(); return; } const t0 = performance.now(), f = (now) => { st.t = Math.min(N, Math.max(0, Math.floor((now - t0) / 24))); draw(); raf = st.t < N ? requestAnimationFrame(f) : 0; }; raf = requestAnimationFrame(f); };
  kIn.addEventListener('input', () => setK(+kIn.value)); tIn.addEventListener('input', () => { stop(); st.t = +tIn.value; draw(); }); $('#run').addEventListener('click', run);
  const at = (e) => { const r = svg.getBoundingClientRect(); return [((e.clientX - r.left) * G.W / r.width - G.x) / G.u, (G.y - (e.clientY - r.top) * G.H / r.height) / G.u]; };
  for (const [el, go] of [[knob, (p) => setK(len(p) - 5 / G.u)], [tip, (p) => setA(Math.round(Math.atan2(p[1], p[0]) / rad) * rad)]]) {
    let on = false; el.addEventListener('pointerdown', (e) => { if (e.button) return; e.preventDefault(); stop(); st.t = N; on = true; svg.classList.add('hand'); el.setPointerCapture(e.pointerId); if (el === tip) el.focus({ preventScroll: true }); });
    el.addEventListener('pointermove', (e) => { if (on) go(at(e)); }); for (const t of ['pointerup', 'pointercancel', 'lostpointercapture']) el.addEventListener(t, () => { on = false; }); }
  tip.addEventListener('keydown', (e) => { const d = { ArrowLeft: 5, ArrowUp: 5, ArrowRight: -5, ArrowDown: -5 }[e.key]; if (d) { e.preventDefault(); svg.classList.remove('hand'); stop(); st.t = N; setA(st.angle + d * rad); } });
  let last = 0; new ResizeObserver(() => { const w = plate.clientWidth; if (w && w !== last) { last = w; layout(); turns(); fan(); } }).observe(plate); const still = matchMedia('(prefers-reduced-motion: reduce)').matches; solve(); if (!still) st.t = 0; layout(); turns(); fan(); if (!still) setTimeout(run, 350);
})();

// Drawing helpers. Every frame is a pure function of time, so renders are repeatable.
const W = 1920, H = 1080;
const C = { bg: '#0B1C28', bg2: '#10293A', ink: '#EAF2F7', mute: '#93ADBC', line: '#31506200', rule: '#2C4A5C',
  opt: '#5AA9E6', sar: '#F2994A', ours: '#6FE0B7', warn: '#F4C95D', box: '#17354A', dim: '#24465B' };
const HEAD = '"Space Grotesk", Arial, sans-serif', BODY = 'Inter, Arial, sans-serif';
let x;               // canvas context
const IMG = {};
const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const ease = p => p < .5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2;
const out = p => 1 - Math.pow(1 - p, 3);
const P = (t, a, d = .7, f = out) => f(clamp((t - a) / d));   // progress of a step starting at a, lasting d
const lerp = (a, b, p) => a + (b - a) * p;
function withA(a, fn) { if (a <= 0.002) return; x.save(); x.globalAlpha *= a; fn(); x.restore(); }
function rr(X, Y, w, h, r = 10) { x.beginPath(); x.roundRect(X, Y, w, h, r); }
function text(s, X, Y, o = {}) {
  const { size = 32, w = 400, f = BODY, c = C.ink, al = 'left', a = 1, dy = 0 } = o;
  withA(a, () => { x.font = `${w} ${size}px ${f}`; x.fillStyle = c; x.textAlign = al; x.textBaseline = 'alphabetic'; x.fillText(s, X, Y + dy); });
}
function lines(arr, X, Y, o = {}) { const lh = o.lh || (o.size || 32) * 1.36; arr.forEach((s, i) => text(s, X, Y + i * lh, o)); }
function rise(s, X, Y, t, at, o = {}) { const p = P(t, at, o.d || .6); text(s, X, Y, { ...o, a: (o.a ?? 1) * p, dy: (1 - p) * 18 }); }
function title(s, t, at = .15) { const p = P(t, at, .7); text(s, 120, 168, { size: 58, w: 600, f: HEAD, a: p, dy: (1 - p) * 24 }); withA(p, () => { x.fillStyle = C.ours; x.fillRect(120, 192, 120 * p, 5); }); }
function box(X, Y, w, h, o = {}) {
  const { fill = C.box, st = null, r = 12, a = 1, lab, sub, c = C.ink, size = 28, p = 1, lw = 2.5, ss = 24 } = o;
  withA(a * clamp(p * 1.4), () => {
    const k = .92 + .08 * p; x.save(); x.translate(X + w / 2, Y + h / 2); x.scale(k, k); x.translate(-w / 2, -h / 2);
    rr(0, 0, w, h, r); x.fillStyle = fill; x.fill(); if (st) { x.strokeStyle = st; x.lineWidth = lw; x.stroke(); }
    if (lab) { const two = !!sub; text(lab, w / 2, h / 2 + (two ? -6 : size * .35), { size, w: 600, al: 'center', c }); if (two) text(sub, w / 2, h / 2 + ss + 4, { size: ss, al: 'center', c }); }
    x.restore();
  });
}
function glow(X, Y, w, h, c, a, r = 12) { withA(a, () => { x.shadowColor = c; x.shadowBlur = 34; rr(X, Y, w, h, r); x.strokeStyle = c; x.lineWidth = 4; x.stroke(); }); }
function plen(pts) { let L = 0; for (let i = 1; i < pts.length; i++) L += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); return L; }
function at(pts, d) { for (let i = 1; i < pts.length; i++) { const l = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); if (d <= l || i === pts.length - 1) { const k = l ? clamp(d / l) : 0; return [lerp(pts[i - 1][0], pts[i][0], k), lerp(pts[i - 1][1], pts[i][1], k), Math.atan2(pts[i][1] - pts[i - 1][1], pts[i][0] - pts[i - 1][0])]; } d -= l; } }
// arrow along a polyline, drawn on by p; optional moving pulses
function arrow(pts, o = {}) {
  const { p = 1, c = C.mute, lw = 4, dash = null, head = true, pulse = null, pc = c, a = 1 } = o; if (p <= 0) return;
  const L = plen(pts), D = L * p;
  withA(a, () => {
    x.strokeStyle = c; x.lineWidth = lw; x.lineJoin = 'round'; x.lineCap = dash ? 'butt' : 'round'; if (dash) x.setLineDash(dash);
    x.beginPath(); x.moveTo(...pts[0]); let left = D - (head ? 8 * Math.min(1, p) : 0);
    for (let i = 1; i < pts.length && left > 0; i++) { const l = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); const k = clamp(left / l); x.lineTo(lerp(pts[i - 1][0], pts[i][0], k), lerp(pts[i - 1][1], pts[i][1], k)); left -= l; }
    x.stroke(); x.setLineDash([]);
    if (head && p > .05) { const [hx, hy, th] = at(pts, D); x.save(); x.translate(hx, hy); x.rotate(th); x.beginPath(); x.moveTo(0, 0); x.lineTo(-18, -9); x.lineTo(-18, 9); x.closePath(); x.fillStyle = c; x.fill(); x.restore(); }
    if (pulse !== null && p >= 1) { const u = ((pulse % 1) + 1) % 1, [px, py] = at(pts, L * u); x.beginPath(); x.arc(px, py, 7, 0, 7); x.fillStyle = pc; x.shadowColor = pc; x.shadowBlur = 18; x.fill(); }
  });
}
function img(n, X, Y, w, h, o = {}) { const { a = 1, r = 10, st = null } = o; withA(a, () => { x.save(); rr(X, Y, w, h, r); x.clip(); x.drawImage(IMG[n], X, Y, w, h); x.restore(); if (st) { rr(X, Y, w, h, r); x.strokeStyle = st; x.lineWidth = 3; x.stroke(); } }); }
// show image b over image a up to fraction p from the left, with a divider
function wipe(a, b, X, Y, s, p, c = C.ink) { img(a, X, Y, s, s); x.save(); rr(X, Y, s, s, 10); x.clip(); x.beginPath(); x.rect(X, Y, s * p, s); x.clip(); x.drawImage(IMG[b], X, Y, s, s); x.restore(); if (p > 0.002 && p < .998) { x.fillStyle = c; x.fillRect(X + s * p - 2, Y, 4, s); } }
function eq(n, X, Y, h, o = {}) { const i = IMG['eq_' + n], w = i.width * h / i.height; withA(o.a ?? 1, () => x.drawImage(i, o.al === 'center' ? X - w / 2 : X, Y, w, h)); return w; }
function pill(s, X, Y, o = {}) { const { c = C.ours, a = 1, size = 26, al = 'left' } = o; x.font = `600 ${size}px ${BODY}`; const w = x.measureText(s).width + 36, h = size + 24; const L = al === 'center' ? X - w / 2 : X; withA(a, () => { rr(L, Y, w, h, h / 2); x.fillStyle = c; x.fill(); text(s, L + w / 2, Y + h / 2 + size * .35, { size, w: 600, al: 'center', c: '#0B1C28' }); }); return w; }
function caption(s, t, a, b) { const p = P(t, a, .5) * (1 - P(t, b - .4, .4)); withA(p, () => { x.font = `500 30px ${BODY}`; const w = x.measureText(s).width + 72; rr(W / 2 - w / 2, 940, w, 62, 10); x.fillStyle = 'rgba(8,20,30,.82)'; x.fill(); text(s, W / 2, 981, { size: 30, w: 500, al: 'center' }); }); }
const num = (v, d = 4) => v.toFixed(d);
function backdrop(T) {
  const g = x.createLinearGradient(0, 0, W, H); g.addColorStop(0, C.bg); g.addColorStop(1, C.bg2); x.fillStyle = g; x.fillRect(0, 0, W, H);
  x.strokeStyle = 'rgba(120,170,200,.05)'; x.lineWidth = 1; const o = (T * 6) % 60;
  for (let i = -60 + o; i < W; i += 60) { x.beginPath(); x.moveTo(i, 0); x.lineTo(i, H); x.stroke(); }
  for (let j = -60 + o * .5; j < H; j += 60) { x.beginPath(); x.moveTo(0, j); x.lineTo(W, j); x.stroke(); }
}

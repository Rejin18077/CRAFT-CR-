const DUR = 420, FPS = 30, SECT = [['Introduction', 0, 30], ['Dataset', 30, 60], ['Baseline', 60, 180], ['Innovations', 180, 420]];
let TELE = [], GUIDE = false;
function chrome(T) {
  const s = SECT.find(([, a, b]) => T >= a && T < b) || SECT[3];
  if (T > 6) text(s[0].toUpperCase(), 120, 92, { size: 24, w: 600, c: C.mute });
  const X0 = 120, w = 1680, Y = 1042;
  SECT.forEach(([n, a, b]) => { const xa = X0 + w * a / DUR + 3, xb = X0 + w * b / DUR - 3; x.fillStyle = '#1E3C4F'; rr(xa, Y, xb - xa, 8, 4); x.fill(); const q = clamp((T - a) / (b - a)); if (q > 0) { x.fillStyle = C.ours; rr(xa, Y, Math.max(8, (xb - xa) * q), 8, 4); x.fill(); } });
}
function guide(T) {
  const k = TELE.findIndex(v => T >= v.s && T < v.e), v = TELE[k], next = TELE.find(q => q.s > T);
  x.save(); x.fillStyle = 'rgba(4,10,16,.93)'; x.fillRect(0, 872, W, 160);
  if (v) {
    x.fillStyle = C.warn; x.fillRect(0, 872, W * clamp((T - v.s) / (v.e - v.s)), 5);
    text(`SPEAKER ${v.sp}`, 40, 910, { size: 24, w: 600, c: C.warn }); text(`${Math.ceil(v.e - T)} s`, 1880, 910, { size: 24, w: 600, al: 'right', c: C.warn });
    x.font = `500 34px ${BODY}`; const words = v.x.split(' '), rows = ['']; for (const w of words) { const c = rows[rows.length - 1], q = c ? c + ' ' + w : w; if (x.measureText(q).width > 1540) rows.push(w); else rows[rows.length - 1] = q; }
    const size = rows.length > 2 ? 30 : 34; rows.forEach((s, i) => text(s, 230, (rows.length > 2 ? 912 : 926) + i * 42, { size, w: 500 }));
  } else if (next) text(`Speaker ${next.sp} starts in ${Math.ceil(next.s - T)} s`, 40, 930, { size: 28, c: C.warn });
  if (next && v && next.sp !== v.sp) text(`Next: Speaker ${next.sp}`, 40, 1012, { size: 22, w: 600, c: C.sar });
  x.restore();
}
function draw(T) {
  x.setTransform(1, 0, 0, 1, 0, 0); x.globalAlpha = 1; x.shadowBlur = 0; x.setLineDash([]); backdrop(T);
  for (const [s, e, fn] of SC) if (T >= s && T < e) { const a = Math.min(1, (T - s) / .45, (e - T) / .35); withA(s === 0 && T < .45 ? 1 : a, () => fn(T - s)); }
  chrome(T); if (GUIDE) guide(T);
  if (T > DUR - .6) { x.fillStyle = `rgba(0,0,0,${clamp((T - DUR + .6) / .6)})`; x.fillRect(0, 0, W, H); }
}
async function start() {
  const q = new URLSearchParams(location.search), cv = document.getElementById('c'); x = cv.getContext('2d', { alpha: false }); x.imageSmoothingQuality = 'high';
  try {
    await Promise.all(['400 30px Inter', '500 30px Inter', '600 30px Inter', '600 30px "Space Grotesk"'].map(f => document.fonts.load(f, 'Aα')));
    if (!document.fonts.check('600 30px "Space Grotesk"') || !document.fonts.check('600 30px Inter')) throw new Error('fonts missing');
    const names = await (await fetch('/list')).json(); await Promise.all(names.map(n => new Promise((ok, no) => { const i = new Image(); i.onload = () => { IMG[n.replace(/\.png$/, '')] = i; ok(); }; i.onerror = no; i.src = '/img/' + n; })));
    TELE = await (await fetch('/tele.json')).json(); GUIDE = q.get('guide') === '1';
    if (q.get('still')) { for (const s of q.get('still').split(',')) { draw(+s); const b = await new Promise(r => cv.toBlob(r, 'image/jpeg', .9)); await fetch('/still?t=' + s, { method: 'POST', body: b }); } await fetch('/done', { method: 'POST', body: 'stills' }); return; }
    let buf = [], err = null, desc = null;
    const enc = new VideoEncoder({ output: (c, m) => { if (m?.decoderConfig?.colorSpace?.fullRange) err = new Error('full-range output'); if (m?.decoderConfig?.description) desc = new Uint8Array(m.decoderConfig.description); const d = new Uint8Array(c.byteLength); c.copyTo(d); buf.push([c.type === 'key' ? 1 : 0, c.timestamp, d]); }, error: e => { err = e; } });
    enc.configure({ codec: 'avc1.640028', width: W, height: H, bitrate: 7e6, framerate: FPS, bitrateMode: 'variable', latencyMode: 'quality', hardwareAcceleration: 'prefer-software', avc: { format: 'avc' } });
    const A = +(q.get('from') || 0) * FPS, N = +(q.get('to') || DUR) * FPS; const flush = async () => { if (!buf.length) return; const b = buf; buf = []; const head = new DataView(new ArrayBuffer(4 + b.length * 16)); head.setUint32(0, b.length); b.forEach(([k, ts, d], i) => { head.setUint32(4 + i * 16, d.length); head.setUint32(8 + i * 16, k); head.setFloat64(12 + i * 16, ts); }); await fetch('/chunks', { method: 'POST', body: new Blob([head.buffer, ...b.map(v => v[2])]) }); };
    for (let i = A; i < N; i++) { if (err) throw err; draw(i / FPS); const f = new VideoFrame(cv, { timestamp: Math.round(i * 1e6 / FPS), duration: Math.round(1e6 / FPS) }); enc.encode(f, { keyFrame: (i - A) % 60 === 0 }); f.close(); while (enc.encodeQueueSize > 6) await new Promise(r => setTimeout(r, 1)); if (i % 120 === 119) { await flush(); await fetch('/progress?i=' + (i + 1), { method: 'POST' }); } }
    await enc.flush(); await flush(); await fetch('/desc', { method: 'POST', body: desc }); await fetch('/done', { method: 'POST', body: 'ok' });
  } catch (e) { await fetch('/done', { method: 'POST', body: 'ERROR ' + (e.stack || e) }); }
}

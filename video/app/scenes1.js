// Introduction, Dataset, Baseline (0:00 to 3:00)
const F = 'fall_26_p792';
const SC = [];
const scene = (s, e, fn) => SC.push([s, e, fn]);

scene(0, 6, t => {
  const p = P(t, .2, 1);
  text('CRAFT-CR', 120, 470, { size: 150, w: 600, f: HEAD, a: p, dy: (1 - p) * 40 });
  withA(P(t, .8), () => { x.fillStyle = C.ours; x.fillRect(124, 510, 420 * P(t, .8, 1), 7); });
  rise('Removing clouds from satellite images', 124, 590, t, 1.1, { size: 46, w: 400 });
  rise('with gated radar and optical fusion', 124, 650, t, 1.35, { size: 46, w: 400 });
  rise('Sukrit   ·   Rejin   ·   Rithwik   ·   Anand   ·   Advika', 124, 760, t, 1.7, { size: 34, w: 600, c: C.ours });
  withA(P(t, .5, 1), () => { wipe(F + '_cloudy_input', F + '_ground_truth', 1130, 210, 660, ease(clamp((t - 1.8) / 3))); });
  text('Cloudy input and clear target, same place', 1460, 915, { size: 26, al: 'center', c: C.mute, a: P(t, 1.6) });
});

scene(6, 30, t => {
  title('What goes in, what comes out', t);
  const inP = P(t, .8, 1.2, ease), sP = P(t, 2.2, 1, ease), mP = P(t, 3.6), oP = P(t, 5.2, 1);
  for (let i = 12; i >= 0; i--) withA(inP * (i ? .5 : 1), () => { const o = i * 8 * inP; img(F + '_cloudy_input', 120 + o, 300 - o * .45, 270, 270, { r: 6, st: i ? 'rgba(90,169,230,.6)' : C.opt }); });
  rise('Cloudy Sentinel-2', 120, 622, t, 1.2, { size: 32, w: 600, c: C.opt }); rise('13 bands × 256 × 256', 120, 660, t, 1.4, { size: 27, c: C.mute });
  for (let i = 1; i >= 0; i--) withA(sP * (i ? .6 : 1), () => { const o = i * 14 * sP; img(F + '_sar', 120 + o, 712 - o * .45, 170, 170, { r: 6, st: C.sar }); });
  rise('Sentinel-1 radar', 330, 790, t, 2.6, { size: 32, w: 600, c: C.sar }); rise('2 channels × 256 × 256', 330, 828, t, 2.8, { size: 27, c: C.mute });
  box(720, 430, 320, 180, { p: mP, a: mP, fill: '#1B3F57', st: C.ours, lab: 'CRAFT-CR', sub: 'predicts a correction', size: 38, ss: 27 });
  arrow([[510, 435], [610, 435], [610, 490], [712, 490]], { p: P(t, 3.9, .8), c: C.opt, pulse: t * .6, });
  arrow([[312, 735], [660, 735], [660, 555], [712, 555]], { p: P(t, 4.2, .8), c: C.sar, pulse: t * .6 + .3 });
  arrow([[1046, 520], [1180, 520]], { p: P(t, 5, .6), c: C.ours, pulse: t * .9 });
  withA(oP, () => { x.beginPath(); x.arc(1216, 520, 32, 0, 7); x.strokeStyle = C.ink; x.lineWidth = 4; x.stroke(); text('+', 1216, 537, { size: 52, al: 'center', w: 600 }); });
  arrow([[390, 268], [1216, 268], [1216, 482]], { p: P(t, 6, 1.4, ease), c: C.opt, dash: [14, 10], pulse: t * .35 });
  text('cloudy image added back', 880, 252, { size: 26, al: 'center', c: C.opt, a: P(t, 6.6) });
  arrow([[1252, 520], [1352, 520]], { p: P(t, 7.2, .6), c: C.ours, pulse: t * .9 + .5 });
  img(F + '_ground_truth', 1362, 330, 380, 380, { a: P(t, 7.6, 1), st: C.ours });
  rise('Target: the same 13 bands', 1362, 762, t, 8, { size: 32, w: 600, c: C.ours }); rise('without the cloud', 1362, 802, t, 8.2, { size: 32, w: 600, c: C.ours });
  withA(P(t, 8.8), () => eq('res', 1362, 830, 52));
});

scene(30, 45, t => {
  title('768 matched triplets, split by scene', t);
  const n = Math.floor(768 * P(t, .8, 3.4, ease)), col = i => i < 512 ? C.opt : i < 640 ? C.warn : C.ours;
  for (let i = 0; i < n; i++) { const cx = Math.floor(i / 16), cy = i % 16; x.fillStyle = col(i); x.globalAlpha *= .92; x.fillRect(120 + cx * 34 + (i >= 512 ? 14 : 0) + (i >= 640 ? 14 : 0), 262 + cy * 25, 28, 19); x.globalAlpha /= .92; }
  const c = [[120, 'Training', 512, 16, C.opt, 1.2, 1088], [1222, 'Validation', 128, 8, C.warn, 3.2, 272], [1508, 'Test', 128, 4, C.ours, 3.8, 272]];
  c.forEach(([X, nme, k, s, cc, a]) => { const p = P(t, a, 1.4); text(String(Math.round(k * p)), X, 772, { size: 80, w: 600, f: HEAD, c: cc, a: p }); rise(nme, X, 822, t, a, { size: 32, w: 600 }); rise(`${s} scenes`, X, 862, t, a + .2, { size: 28, c: C.mute }); });
  if (t > 5) { const p = P(t, 5); pill('No scene appears in two splits', 440, 752, { a: p, c: C.ink }); pill('No pretraining: all models start from random weights', 440, 820, { a: P(t, 5.6), c: C.ink }); }
});

scene(45, 60, t => {
  title('What we noticed in the data', t);
  const k = [96, 96, 96, 96, 16, 16, 16, 16, 8, 8, 8, 8, 8, 8, 8, 8];
  text('Training patches per scene', 120, 290, { size: 30, w: 600, a: P(t, .5) });
  k.forEach((v, i) => { const p = P(t, .7 + i * .06, .8), h = v * 4.2 * p, hi = i < 4; x.fillStyle = hi ? C.warn : C.opt; rr(120 + i * 60, 760 - h, 44, h, 5); x.fill(); text(String(v), 142 + i * 60, 750 - h, { size: 22, al: 'center', c: C.mute, a: p }); });
  withA(P(t, 2), () => { x.strokeStyle = C.warn; x.lineWidth = 3; x.beginPath(); x.moveTo(120, 785); x.lineTo(344, 785); x.stroke(); });
  rise('4 of 16 scenes supply 75%', 120, 830, t, 2.1, { size: 34, w: 600, c: C.warn });
  text('Mean clear reflectance', 1200, 290, { size: 30, w: 600, a: P(t, 3.2) });
  [['Training', .205, C.opt], ['Validation', .135, C.warn], ['Test', .162, C.ours]].forEach(([n, v, c], i) => { const p = P(t, 3.5 + i * .3, 1), Y = 350 + i * 130; text(n, 1200, Y, { size: 28, a: p }); x.fillStyle = c; rr(1200, Y + 16, 2300 * v * p, 46, 6); x.fill(); text((v * p).toFixed(3), 1212 + 2300 * v * p, Y + 50, { size: 30, w: 600, a: p }); });
  rise('The splits differ in brightness', 1200, 760, t, 4.8, { size: 34, w: 600 });
  rise('No cloud masks: any cloud cue', 1200, 826, t, 5.4, { size: 32, w: 600 }); rise('must be learned', 1200, 868, t, 5.5, { size: 32, w: 600 });
});

// ---- Baseline -----------------------------------------------------------------
scene(60, 102, t => {
  title('Baseline: ATT-CR (Wu et al., IEEE JSTARS 2025)', t);
  const pu = t * .8;
  box(90, 300, 220, 70, { p: P(t, .8), a: P(t, .8), fill: '#163A57', st: C.opt, lab: 'Optical, 13', size: 28 });
  box(90, 400, 220, 70, { p: P(t, 1.2), a: P(t, 1.2), fill: '#4A2E16', st: C.sar, lab: 'Radar, 2', size: 28 });
  box(390, 320, 220, 130, { p: P(t, 2), a: P(t, 2), lab: 'Concatenate', sub: '15 ch, 3×3 conv', st: C.mute });
  arrow([[310, 335], [384, 335]], { p: P(t, 1.8, .5), c: C.opt, pulse: pu }); arrow([[310, 435], [384, 435]], { p: P(t, 1.8, .5), c: C.sar, pulse: pu });
  const st = [['Stage 1', '1 block, 48 ch', 700, 320, 3, '256²'], ['Stage 2', '2 blocks, 96 ch', 700, 530, 4.4, '128²'], ['Stage 3', '8 blocks, 192 ch', 925, 740, 5.8, '64²'], ['Stage 4', '2 blocks, 96 ch', 1150, 530, 7.6, '128²'], ['Stage 5', '1 block, 96 ch', 1150, 320, 9, '256²']];
  st.forEach(([a, b, X, Y, s, r], i) => { box(X, Y, 250, 130, { p: P(t, s), a: P(t, s), lab: a, sub: b, st: i < 3 ? C.opt : C.ours }); text(r, X + 125, Y + 160, { size: 22, al: 'center', c: C.mute, a: P(t, s + .3) * (i === 2 ? 1 : 0) }); });
  arrow([[610, 385], [694, 385]], { p: P(t, 2.8, .5), pulse: pu });
  arrow([[825, 450], [825, 524]], { p: P(t, 4.1, .5), pulse: pu }); text('halve size', 840, 496, { size: 24, c: C.mute, a: P(t, 4.3) });
  arrow([[825, 660], [825, 805], [919, 805]], { p: P(t, 5.4, .6), pulse: pu });
  arrow([[1175, 805], [1275, 805], [1275, 666]], { p: P(t, 7.1, .6), pulse: pu });
  arrow([[1275, 530], [1275, 456]], { p: P(t, 8.7, .5), pulse: pu }); text('restore size', 1290, 498, { size: 24, c: C.mute, a: P(t, 8.9) });
  arrow([[950, 385], [1144, 385]], { p: P(t, 10, .8), dash: [12, 9], pulse: pu * .6 }); arrow([[950, 595], [1144, 595]], { p: P(t, 10.4, .8), dash: [12, 9], pulse: pu * .6 });
  text('skip', 1047, 372, { size: 24, al: 'center', c: C.mute, a: P(t, 10.4) }); text('skip', 1047, 582, { size: 24, al: 'center', c: C.mute, a: P(t, 10.8) });
  box(1490, 320, 250, 130, { p: P(t, 11.4), a: P(t, 11.4), lab: '3×3 conv', sub: 'correction', st: C.ours }); arrow([[1400, 385], [1484, 385]], { p: P(t, 11.2, .5), pulse: pu });
  withA(P(t, 12.4), () => { x.beginPath(); x.arc(1615, 560, 34, 0, 7); x.strokeStyle = C.ink; x.lineWidth = 4; x.stroke(); text('+', 1615, 578, { size: 54, al: 'center', w: 600 }); });
  arrow([[1615, 450], [1615, 520]], { p: P(t, 12.2, .5), pulse: pu });
  arrow([[200, 300], [200, 254], [1810, 254], [1810, 560], [1655, 560]], { p: P(t, 12.8, 2, ease), c: C.opt, dash: [14, 10], pulse: t * .25 }); text('cloudy optical added back', 1000, 242, { size: 24, al: 'center', c: C.opt, a: P(t, 13.6) });
  arrow([[1615, 596], [1615, 660]], { p: P(t, 14.8, .5), c: C.ours, pulse: pu }); box(1490, 668, 250, 90, { p: P(t, 15), a: P(t, 15), fill: '#1B4A44', st: C.ours, lab: 'Clear, 13 bands' });
  // voice-over part: walk the stages, then reveal the gap
  const hi = [[700, 320], [700, 530], [925, 740], [1150, 530], [1150, 320]];
  hi.forEach(([X, Y], i) => { const a = P(t, 18 + i * 2.6, .5) * (1 - P(t, 20.4 + i * 2.6, .5)); glow(X, Y, 250, 130, C.warn, a); });
  const g = P(t, 32.5, .8); glow(390, 320, 220, 130, C.sar, g);
  rise('The gap: radar and cloudy pixels', 90, 620, t, 32.8, { size: 32, w: 600, c: C.sar }); rise('are mixed in the first layer.', 90, 664, t, 33, { size: 32, w: 600, c: C.sar });
  rise('Nothing chooses between sensors.', 90, 724, t, 34, { size: 30 });
  text('6.94M parameters', 90, 860, { size: 28, c: C.mute, a: P(t, 16) });
});

scene(102, 124, t => {
  title('Inside one transformer block', t);
  const pu = t * .7, Y = 520;
  const b = (X, w, l, s, a, st, o = {}) => box(X, o.y ?? Y - 55, w, o.h ?? 110, { p: P(t, a), a: P(t, a), lab: l, sub: s, st, size: o.size ?? 27, ss: 22 });
  text('X', 100, Y + 12, { size: 40, w: 600, a: P(t, .6) });
  arrow([[138, Y], [196, Y]], { p: P(t, .8, .4), pulse: pu }); b(200, 140, 'Layer', 'norm', .9, C.mute);
  arrow([[340, Y], [390, Y], [390, 400], [434, 400]], { p: P(t, 1.5, .5), pulse: pu }); arrow([[390, Y], [434, Y]], { p: P(t, 1.5, .4), pulse: pu }); arrow([[390, Y], [390, 640], [434, 640]], { p: P(t, 1.5, .5), pulse: pu });
  b(438, 210, 'Query', '1×1 conv', 1.8, C.opt, { y: 350, h: 100 }); b(438, 210, 'Keys, values', '3×3 depthwise', 2.2, C.opt, { y: 470, h: 100 }); b(438, 210, 'Keys, values', '5×5 depthwise', 2.6, C.opt, { y: 590, h: 100 });
  text('multi-scale tokens', 543, 728, { size: 24, al: 'center', c: C.mute, a: P(t, 2.8) });
  [[495, 520, 3.4], [615, 640, 3.6]].forEach(([y, cy, a], i) => { arrow([[648, cy], [716, cy]], { p: P(t, a, .4), pulse: pu }); b(720, 230, 'Triangular', 'attention', a + .2, C.warn, { y: cy - 50, h: 100 }); });
  arrow([[648, 400], [835, 400], [835, 466]], { p: P(t, 3.8, .6), c: C.opt, dash: [10, 8], pulse: pu * .6 });
  arrow([[950, 520], [1014, 520]], { p: P(t, 4.6, .4), pulse: pu }); arrow([[950, 640], [980, 640], [980, 545], [1014, 545]], { p: P(t, 4.7, .5), pulse: pu });
  b(1018, 150, 'Project', 'concat', 4.9, C.mute); arrow([[1168, Y], [1238, Y]], { p: P(t, 5.4, .4), pulse: pu });
  withA(P(t, 5.7), () => { x.beginPath(); x.arc(1272, Y, 30, 0, 7); x.strokeStyle = C.ours; x.lineWidth = 4; x.stroke(); x.beginPath(); x.arc(1272, Y, 7, 0, 7); x.fillStyle = C.ours; x.fill(); });
  arrow([[390, 400], [390, 300], [700, 300]], { p: P(t, 6.2, .6), c: C.ours, pulse: pu * .6 }); b(704, 360, 'FSGM: feature gate', '1×1, 3×3, 1×1 conv', 6.4, C.ours, { y: 250, h: 100 }); arrow([[1064, 300], [1272, 300], [1272, 484]], { p: P(t, 6.9, .7), c: C.ours, pulse: pu * .6 });
  arrow([[1302, Y], [1366, Y]], { p: P(t, 7.6, .4), pulse: pu }); b(1370, 150, '1×1 conv', '+ skip', 7.8, C.mute);
  arrow([[1520, Y], [1576, Y]], { p: P(t, 8.4, .4), pulse: pu }); b(1580, 250, 'GDFN', 'gated feed-forward', 8.6, C.opt);
  rise('Attention finds related pixels.', 438, 830, t, 4.2, { size: 30, c: C.warn, w: 600 }); rise('The gate reweights what attention returns.', 1000, 830, t, 7, { size: 30, c: C.ours, w: 600 });
  glow(720, 470, 230, 100, C.warn, .5 + .5 * Math.sin(t * 2.4) > .5 && t > 10 && t < 15 ? .8 : 0); glow(704, 250, 360, 100, C.ours, t > 15 && t < 20 ? .5 + .4 * Math.sin(t * 2.4) : 0);
});

function grid(X, Y, n, s, fn) { for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { const v = fn(i, j); x.fillStyle = 'rgba(255,255,255,.05)'; x.fillRect(X + j * s, Y + i * s, s - 3, s - 3); if (v[1] > 0) { x.save(); x.globalAlpha *= v[1]; x.fillStyle = v[0]; x.fillRect(X + j * s, Y + i * s, s - 3, s - 3); x.restore(); } } }
scene(124, 148, t => {
  title('Triangular attention: look back, look ahead', t);
  const n = 10, s = 34, k = clamp((t - .8) / 2.6) * 100;
  text('Full attention', 120, 290, { size: 30, w: 600, a: P(t, .6) }); grid(120, 320, n, s, (i, j) => [C.mute, clamp(k - (i * n + j)) * .8]);
  rise('cost grows with N²', 120, 700, t, 2.6, { size: 28, c: C.mute }); rise('N = 65,536 pixels', 120, 738, t, 3, { size: 28, c: C.mute });
  text('Lower heads', 620, 290, { size: 30, w: 600, c: C.opt, a: P(t, 4) }); const r1 = ((t - 4.2) * 2.2); grid(620, 320, n, s, (i, j) => [C.opt, j <= i ? clamp(r1 - i) * (t > 9 && Math.floor(t * 1.5) % n === i ? 1 : .6) : 0]);
  rise('pixel i sees pixels j ≤ i', 620, 700, t, 5, { size: 28, c: C.opt });
  text('Upper heads', 1080, 290, { size: 30, w: 600, c: C.sar, a: P(t, 6) }); const r2 = ((t - 6.2) * 2.2); grid(1080, 320, n, s, (i, j) => [C.sar, j >= i ? clamp(r2 - i) * (t > 9 && Math.floor(t * 1.5) % n === i ? 1 : .6) : 0]);
  rise('pixel i sees pixels j ≥ i', 1080, 700, t, 7, { size: 28, c: C.sar });
  withA(P(t, 8.4), () => { eq('low', 620, 740, 130); eq('up', 1080, 740, 130); eq('phi', 120, 790, 54); });
  withA(P(t, 10), () => { rr(1500, 330, 330, 300, 14); x.fillStyle = C.box; x.fill(); text('Why triangular?', 1530, 386, { size: 30, w: 600, c: C.warn }); lines(['Cost stays linear in N', 'Triangular maps keep', 'full rank, which plain', 'linear attention loses'], 1530, 440, { size: 27 }); });
});

scene(148, 162, t => {
  title('Loss: L1 over all 13 bands', t);
  withA(P(t, .6), () => eq('loss', 120, 270, 150));
  const pr = [.62, .4, .75, .33, .52, .68, .28, .58, .45, .7, .36, .5, .6], gt = [.5, .46, .6, .38, .6, .55, .35, .5, .52, .6, .42, .44, .66];
  const x0 = 760, w = 78;
  gt.forEach((v, i) => { const p = P(t, 1 + i * .07, .6), h = v * 420 * p; x.fillStyle = C.ours; rr(x0 + i * w, 760 - h, 26, h, 4); x.fill(); const q = P(t, 2 + i * .07, .6), h2 = pr[i] * 420 * q; x.fillStyle = C.opt; rr(x0 + 30 + i * w, 760 - h2, 26, h2, 4); x.fill(); const r = P(t, 3.4 + i * .07, .5), lo = Math.min(v, pr[i]), hi = Math.max(v, pr[i]); withA(r, () => { x.strokeStyle = C.sar; x.lineWidth = 5; x.beginPath(); x.moveTo(x0 + 28 + i * w, 760 - lo * 420); x.lineTo(x0 + 28 + i * w, 760 - hi * 420); x.stroke(); }); });
  rise('true', 760, 820, t, 1.4, { size: 28, w: 600, c: C.ours }); rise('predicted', 850, 820, t, 2.4, { size: 28, w: 600, c: C.opt }); rise('absolute error, averaged', 1010, 820, t, 3.6, { size: 28, w: 600, c: C.sar });
  text('Illustration: bar heights are not data', 1774, 820, { size: 22, al: 'right', c: C.mute, a: P(t, 1.4) });
  lines(['V marks valid pixels'], 120, 500, { size: 30, a: P(t, 4.4) }); lines(['No cloud-mask term'], 120, 552, { size: 30, a: P(t, 4.9) });
  lines(['Paper’s Eq. 21 shows', 'squared error. Its training', 'section and code use L1.'], 120, 640, { size: 28, c: C.mute, a: P(t, 5.6) });
});

scene(162, 180, t => {
  title('Baselines on our split: test MAE, lower is better', t);
  const d = [['Cloudy input, unchanged', .1101, C.dim, ''], ['CR-Former-L, 13 bands', .0540, C.warn, 'optical only, 26.16M'], ['One fixed image', .0494, C.mute, 'training median per band'], ['ATT-CR', .0433, C.opt, 'optical + radar, 6.94M']];
  d.forEach(([n, v, c, s], i) => { const p = P(t, .6 + i * .5, 1), Y = 280 + i * 125; text(n, 120, Y + 34, { size: 32, w: 600, a: p }); text(s, 120, Y + 72, { size: 24, c: C.mute, a: p }); x.fillStyle = c; rr(560, Y, 9800 * v * p, 72, 8); x.fill(); text(num(v * p), 580 + 9800 * v * p, Y + 48, { size: 34, w: 600, a: p }); });
  withA(P(t, 3), () => { rr(120, 790, 1680, 100, 12); x.fillStyle = C.box; x.fill(); text('Same 512 triplets, seed 42, 20 epochs, L1. ATT-CR beats a fixed image by only 12%, so there is room to improve.', 150, 832, { size: 28 }); text('Published ATT-CR: 0.024 on full SEN12MS-CR, trained on over 200 times more data. Not comparable.', 150, 870, { size: 26, c: C.mute }); });
});

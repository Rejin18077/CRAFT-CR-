// Innovations (3:00 to 7:00)
scene(180, 204, t => {
  title('Our intuition: choose the sensor, pixel by pixel', t);
  const s = 540, X = 740, Y = 270, u = t < 3 ? 0 : .5 + .42 * Math.sin((t - 3) * .7 - 1.2) * Math.min(1, (t - 3) / 2);
  withA(P(t, .4), () => wipe(F + '_cloudy_input', F + '_sar', X, Y, s, t < 3 ? 0 : clamp(u), C.warn));
  rise('Optical', 120, 340, t, .8, { size: 44, w: 600, f: HEAD, c: C.opt }); rise('carries colour', 120, 396, t, 1.1, { size: 34 }); rise('13 spectral bands', 120, 444, t, 1.3, { size: 30, c: C.mute }); rise('fails under cloud', 120, 520, t, 1.8, { size: 34, c: C.warn });
  rise('Radar', 1340, 340, t, 2.8, { size: 44, w: 600, f: HEAD, c: C.sar }); rise('passes through cloud', 1340, 396, t, 3.1, { size: 34 }); rise('2 channels, speckled', 1340, 444, t, 3.3, { size: 30, c: C.mute }); rise('has no colour', 1340, 520, t, 3.8, { size: 34, c: C.warn });
  rise('So: keep them apart, then', 120, 690, t, 5.2, { size: 34, w: 600, c: C.ours }); rise('decide how much of each to use.', 120, 738, t, 5.4, { size: 34, w: 600, c: C.ours });
});

const mini = {
  B(X, Y, p) { box(X + 20, Y, 120, 60, { a: p, st: C.opt, lab: 'optical', size: 22 }); box(X + 20, Y + 90, 120, 60, { a: p, st: C.sar, lab: 'radar', size: 22 }); arrow([[X + 140, Y + 30], [X + 196, Y + 60]], { p }); arrow([[X + 140, Y + 120], [X + 196, Y + 90]], { p }); box(X + 200, Y + 45, 150, 60, { a: p, st: C.mute, lab: 'concat', size: 22 }); },
  G(X, Y, p, m, r, t) { box(X + 20, Y, 120, 60, { a: p, st: C.opt, lab: 'optical', size: 22 }); box(X + 20, Y + 90, 120, 60, { a: p, st: C.sar, lab: 'radar', size: 22 }); arrow([[X + 140, Y + 30], [X + 206, Y + 60]], { p, pulse: t }); arrow([[X + 140, Y + 120], [X + 206, Y + 90]], { p, pulse: t + .4 }); box(X + 210, Y + 40, 140, 70, { a: p, fill: '#1B4A44', st: C.ours, lab: 'gate G', size: 24 }); if (m) { box(X + 210, Y + 160, 64, 54, { a: p, st: C.warn, lab: 'M', size: 26 }); arrow([[X + 242, Y + 160], [X + 242, Y + 116]], { p, c: C.warn }); } if (r) { box(X + 286, Y + 160, 64, 54, { a: p, st: C.sar, lab: 'R', size: 26 }); arrow([[X + 318, Y + 160], [X + 318, Y + 116]], { p, c: C.sar }); } },
};
scene(204, 228, t => {
  title('Four versions, built step by step', t);
  const card = [['B', 'Separate encoders', 'Let each sensor form', 'its own features first', 'b'], ['C1', 'Learned gate G', 'Weigh optical and radar', 'per pixel and channel', 'c1'], ['C2', 'Cloud score M', 'Tell the gate where', 'cloud may be', 'c2'], ['C3', 'Reliability map R', 'Tell the gate how far', 'to trust radar', 'c3']];
  card.forEach(([n, h, l1, l2, e], i) => { const a = .6 + i * 2.1, p = P(t, a, .8), X = 90 + i * 440, Y = 260 + (1 - p) * 40; withA(p, () => { rr(X, Y, 410, 620, 16); x.fillStyle = C.box; x.fill(); if (i === 2) { x.strokeStyle = C.ours; x.lineWidth = 4; x.stroke(); } text(n, X + 28, Y + 76, { size: 60, w: 600, f: HEAD, c: i === 2 ? C.ours : C.ink }); text(h, X + 28, Y + 128, { size: 32, w: 600 }); text(l1, X + 28, Y + 178, { size: 27, c: C.mute }); text(l2, X + 28, Y + 214, { size: 27, c: C.mute }); const q = P(t, a + .6, .7); if (i === 0) mini.B(X + 20, Y + 270, q); else mini.G(X + 20, Y + 270, q, i >= 2, i === 3, t * .7); withA(q, () => { const im = IMG['eq_' + e], h2 = Math.min(50, 354 * im.height / im.width); x.drawImage(im, X + 28, Y + 530, im.width * h2 / im.height, h2); }); }); });
  text('Fixed from B to C3: encoders, decoder, attention blocks, L1 loss, data, seed and schedule', 960, 922, { size: 27, al: 'center', c: C.mute, a: P(t, 9.5) });
});

scene(228, 264, t => {
  title('C2: two encoders, gated fusion at three scales', t);
  const pu = t * .7, X = [380, 700, 1020], ch = ['48 ch', '96 ch', '192 ch'], bl = ['1 block', '2 blocks', '8 blocks'], rs = ['256²', '128²', '64²'];
  const yo = 280, yf = 480, ys = 690, G1 = '#1B4A44';
  box(90, yo, 210, 100, { p: P(t, .7), a: P(t, .7), fill: '#163A57', st: C.opt, lab: 'Optical', sub: '13 bands' });
  box(90, ys, 210, 100, { p: P(t, 1.1), a: P(t, 1.1), fill: '#4A2E16', st: C.sar, lab: 'Radar', sub: '2 channels' });
  X.forEach((v, i) => {
    const a = 2 + i * 1.1; box(v, yo, 230, 100, { p: P(t, a), a: P(t, a), st: C.opt, lab: `Optical ${i + 1}`, sub: `${bl[i]}, ${ch[i]}` }); arrow([[i ? X[i - 1] + 230 : 300, yo + 50], [v - 6, yo + 50]], { p: P(t, a - .3, .5), c: C.opt, pulse: pu });
    const b = 5.6 + i * .9; box(v, ys, 230, 100, { p: P(t, b), a: P(t, b), fill: '#4A2E16', st: C.sar, lab: `Radar ${i + 1}`, sub: `conv, ${ch[i]}` }); arrow([[i ? X[i - 1] + 230 : 300, ys + 50], [v - 6, ys + 50]], { p: P(t, b - .3, .5), c: C.sar, pulse: pu });
    const c = 10 + i * .7; box(v, yf, 230, 110, { p: P(t, c), a: P(t, c), fill: G1, st: C.ours, lab: `Gated fusion ${i + 1}`, sub: rs[i], size: 27 });
    arrow([[v + 115, yo + 100], [v + 115, yf - 6]], { p: P(t, c + .2, .5), c: C.opt, pulse: pu + i * .3 }); arrow([[v + 115, ys], [v + 115, yf + 116]], { p: P(t, c + .2, .5), c: C.sar, pulse: pu + i * .3 });
    arrow([[v + 45, 640], [v + 45, yf + 116]], { p: P(t, 9.4 + i * .25, .4), c: C.warn, dash: [10, 8], pulse: pu * .8 + i * .2 });
  });
  box(90, yf, 210, 110, { p: P(t, 8), a: P(t, 8), fill: '#4A3F16', st: C.warn, lab: 'Cloud score M', sub: '2 conv layers', size: 26 }); arrow([[195, yo + 100], [195, yf - 6]], { p: P(t, 7.8, .5), c: C.opt, pulse: pu });
  arrow([[195, yf + 110], [195, 640], [X[2] + 45, 640]], { p: P(t, 8.7, 1, ease), c: C.warn, dash: [10, 8], head: false });
  box(1330, yf, 220, 110, { p: P(t, 13), a: P(t, 13), st: C.mute, lab: 'Decoder 2', sub: '2 blocks, 96 ch' }); arrow([[1250, yf + 55], [1324, yf + 55]], { p: P(t, 12.8, .4), c: C.ours, pulse: pu });
  box(1330, yo, 220, 100, { p: P(t, 14), a: P(t, 14), st: C.mute, lab: 'Decoder 1', sub: '1 block, 48 ch' }); arrow([[1480, yf], [1480, yo + 106]], { p: P(t, 13.7, .5), c: C.ours, pulse: pu });
  arrow([[X[1] + 190, yf], [X[1] + 190, 440], [1385, 440], [1385, yf - 6]], { p: P(t, 13.2, .8), c: C.ours, pulse: pu * .6 }); arrow([[X[0] + 190, yf], [X[0] + 190, 412], [1385, 412], [1385, yo + 106]], { p: P(t, 14.2, .9), c: C.ours, pulse: pu * .5 });
  box(1640, yo, 190, 100, { p: P(t, 15.2), a: P(t, 15.2), fill: G1, st: C.ours, lab: 'Output', sub: '13 bands' }); arrow([[1550, yo + 50], [1634, yo + 50]], { p: P(t, 15, .4), c: C.ours, pulse: pu });
  arrow([[195, yo], [195, 240], [1735, 240], [1735, yo - 6]], { p: P(t, 15.8, 1.6, ease), c: C.opt, dash: [14, 10], pulse: t * .22 }); text('cloudy optical added back', 960, 230, { size: 24, al: 'center', c: C.opt, a: P(t, 16.6) });
  withA(P(t, 17), () => { text('Green, orange and yellow blocks are new', 1330, 690, { size: 26, w: 600, c: C.ours }); text('7.53M active parameters', 1330, 734, { size: 26 }); text('(ATT-CR: 6.94M)', 1330, 770, { size: 26, c: C.mute }); text('Also different from ATT-CR: decoder width,', 1330, 826, { size: 23, c: C.mute }); text('resizing, attention kernels, input scaling', 1330, 856, { size: 23, c: C.mute }); });
  [[90, yo, 1160, 100, C.opt, 19], [90, ys, 1160, 100, C.sar, 22], [90, yf, 210, 110, C.warn, 25], [380, yf, 870, 110, C.ours, 28]].forEach(([a, b, w, h, c, s]) => glow(a - 8, b - 8, w + 16, h + 16, c, P(t, s, .5) * (1 - P(t, s + 2.4, .5)) * .9));
});

scene(264, 312, t => {
  title('The gated fusion module, step by step', t);
  const s1 = t < 14, rowY = [262, 402, 542, 682], lab = ['1  Score the cloud', '2  Align features', '3  Compute the gate', '4  Blend'], e = ['m', 'proj', 'g', 'f'], hh = [58, 58, 58, 58], st = [.8, 14, 22, 32], col = [C.warn, C.opt, C.ours, C.ink];
  rowY.forEach((Y, i) => { withA(P(t, .6) * (1 - P(t, st[i], .8)), () => { rr(90, Y - 10, 1180, 122, 12); x.strokeStyle = 'rgba(147,173,188,.28)'; x.lineWidth = 2; x.setLineDash([10, 10]); x.stroke(); x.setLineDash([]); text(lab[i], 124, Y + 34, { size: 29, w: 600, c: 'rgba(147,173,188,.55)' }); }); const p = P(t, st[i], .8), on = t >= st[i] && (i === 3 || t < st[i + 1]); withA(p, () => { rr(90, Y - 10, 1180, 122, 12); x.fillStyle = on ? '#1B3F57' : C.box; x.fill(); x.fillStyle = col[i]; x.fillRect(90, Y - 10, 7, 122); text(lab[i], 124, Y + 34, { size: 29, w: 600, c: col[i] }); eq(e[i], 124, Y + 48, hh[i]); }); });
  const RX = 1320, sz = 300;
  if (t < 14) {
    withA(P(t, 1.2), () => { img(F + '_cloudy_input', RX, 270, 240, 240, { st: C.opt }); text('X', RX + 120, 548, { size: 28, w: 600, al: 'center', c: C.opt }); });
    arrow([[RX + 250, 390], [RX + 284, 390]], { p: P(t, 2.4, .5), c: C.warn, pulse: t }); withA(P(t, 3, 1.2), () => { img(F + '_M', RX + 290, 270, 240, 240, { st: C.warn }); text('M, from trained C2', RX + 410, 548, { size: 26, w: 600, al: 'center', c: C.warn }); });
    lines(['One value per pixel, between 0 and 1,', 'computed from the cloudy image only.', 'It is learned from the L1 loss:', 'there are no cloud labels.'], RX, 620, { size: 28, a: P(t, 4.4) });
  } else if (t < 22) {
    const q = t - 14; box(RX, 290, 160, 80, { a: P(q, .4), st: C.opt, lab: 'O' }); box(RX, 450, 160, 80, { a: P(q, .6), st: C.sar, lab: 'S' });
    box(RX + 210, 290, 130, 80, { a: P(q, .9), lab: '1×1', st: C.mute }); box(RX + 210, 450, 130, 80, { a: P(q, 1.1), lab: '1×1', st: C.mute }); box(RX + 390, 290, 140, 80, { a: P(q, 1.6), fill: '#163A57', st: C.opt, lab: 'õ' }); box(RX + 390, 450, 140, 80, { a: P(q, 1.8), fill: '#4A2E16', st: C.sar, lab: 's̃' });
    [330, 490].forEach((y, i) => { const c = i ? C.sar : C.opt; arrow([[RX + 160, y], [RX + 206, y]], { p: P(q, .8 + i * .2, .4), c, pulse: t }); arrow([[RX + 340, y], [RX + 386, y]], { p: P(q, 1.4 + i * .2, .4), c, pulse: t + .4 }); });
    lines(['Both sensors are projected', 'into a shared feature space,', 'separately at each scale l.'], RX, 620, { size: 28, a: P(q, 2.4) });
  } else if (t < 32) {
    const q = t - 22; ['õ', 's̃', 'M'].forEach((s, i) => { box(RX, 280 + i * 84, 110, 68, { a: P(q, .3 + i * .25), st: [C.opt, C.sar, C.warn][i], lab: s }); arrow([[RX + 110, 314 + i * 84], [RX + 176, 398]], { p: P(q, .9 + i * .1, .4), c: [C.opt, C.sar, C.warn][i], pulse: t + i * .3 }); });
    box(RX + 180, 330, 150, 136, { a: P(q, 1.3), st: C.mute, lab: 'Conv', sub: 'GELU, conv, σ', size: 28, ss: 20 }); arrow([[RX + 330, 398], [RX + 376, 398]], { p: P(q, 1.8, .4), c: C.ours, pulse: t });
    for (let k = 4; k >= 0; k--) withA(P(q, 2 + (4 - k) * .12), () => { rr(RX + 384 + k * 12, 330 - k * 10, 110, 130, 6); x.fillStyle = ['#1B4A44', '#225a50', '#1B4A44', '#225a50', '#2a6b5f'][k]; x.fill(); x.strokeStyle = C.ours; x.lineWidth = 2; x.stroke(); }); text('G', RX + 440, 412, { size: 40, w: 600, al: 'center', a: P(q, 2.6) });
    lines(['One weight per pixel and channel.', 'Its bias starts at −1, so G begins', 'near σ(−1) ≈ 0.27: mostly optical.'], RX, 620, { size: 28, a: P(q, 3) });
  } else {
    const q = t - 32, g = t < 46 ? .5 - .5 * Math.cos(Math.max(0, q - 1.5) * .9) : .27, gx = RX + 30;
    withA(P(q, .4), () => { text(`G = ${g.toFixed(2)}`, RX + 260, 320, { size: 46, w: 600, al: 'center', f: HEAD, c: C.ours }); x.fillStyle = C.opt; rr(gx, 370, 460 * (1 - g), 64, 8); x.fill(); x.fillStyle = C.sar; rr(gx + 460 * (1 - g), 370, 460 * g, 64, 8); x.fill(); text('optical', gx, 474, { size: 26, w: 600, c: C.opt }); text('radar', gx + 460, 474, { size: 26, w: 600, al: 'right', c: C.sar }); text(`F = ${(1 - g).toFixed(2)} õ + ${g.toFixed(2)} s̃`, RX + 260, 540, { size: 36, w: 600, al: 'center' }); text('Illustration of the formula', RX + 260, 580, { size: 22, al: 'center', c: C.mute }); });
    lines(['G near 0 keeps optical features.', 'G near 1 uses radar features.', 'C1 sets M to zero. C3 adds R, built', 'from the same three inputs.'], RX, 650, { size: 28, a: P(q, 2) });
  }
  text('Loss unchanged: L1 only', 120, 858, { size: 28, w: 600, c: C.mute, a: P(t, 36) });
});

scene(312, 336, t => {
  title('Looking inside the trained C2', t);
  const c = [['_cloudy_input', 'Cloudy input', C.opt, .5], ['_M', 'Cloud score M', C.warn, 1.4], ['_G1', 'Gate G, 256²', C.sar, 2.4], ['_G2', 'Gate G, 128²', C.sar, 3], ['_G3', 'Gate G, 64²', C.sar, 3.6]];
  const ids = [F, 'spring_40_p91'], k = t < 12.5 ? 0 : 1, fade = k ? P(t, 12.5, .6) : 1 - P(t, 12, .5) * .0;
  c.forEach(([s, l, col, a], i) => { const X = 90 + i * 350; withA(P(t, a, .8) * fade, () => img(ids[k] + s, X, 262, 320, 320, { st: col })); text(l, X, 620, { size: 28, w: 600, c: col, a: P(t, a) }); });
  text(k ? 'Spring test image' : 'Fall test image', 90, 250, { size: 24, c: C.mute, a: P(t, .5) });
  const g = x.createLinearGradient(790, 0, 1450, 0); g.addColorStop(0, 'rgb(20,50,95)'); g.addColorStop(.5, 'rgb(150,110,90)'); g.addColorStop(1, 'rgb(246,190,120)');
  withA(P(t, 4.2), () => { x.fillStyle = g; rr(790, 644, 660, 18, 9); x.fill(); text('0.17 less radar', 790, 690, { size: 23, c: C.mute }); text('0.28 more radar', 1450, 690, { size: 23, al: 'right', c: C.mute }); });
  withA(P(t, 4.2), () => { text('0.50 to 0.68', 440, 656, { size: 23, c: C.mute }); });
  FIND.forEach(([s, col, a], i) => { const p = P(t, a, .7); withA(p, () => { x.fillStyle = col; x.beginPath(); x.arc(104, 748 + i * 50, 7, 0, 7); x.fill(); }); text(s, 128, 758 + i * 50, { size: 30, w: i === 3 ? 600 : 400, a: p, c: i === 3 ? C.warn : C.ink }); });
});

const RES = [['CR-Former-L', .0538, .0540, 'optical only'], ['ATT-CR (A1)', .0522, .0433, 'early concat'], ['B', .0376, .0498, 'two encoders'], ['C1', .0419, .0434, 'gate'], ['C2 (final)', .0372, .0389, 'gate + M'], ['C3', .0472, .0389, 'gate + M + R']];
scene(336, 362, t => {
  title('Results: C2 has the lowest validation error', t);
  x.fillStyle = C.mute; withA(P(t, .5), () => { x.fillStyle = '#4F7389'; x.fillRect(560, 232, 30, 22); text('validation MAE', 602, 252, { size: 24 }); x.fillStyle = C.opt; x.fillRect(800, 232, 30, 22); text('test MAE', 842, 252, { size: 24 }); text('shorter is better', 980, 252, { size: 24, c: C.mute }); });
  RES.forEach(([n, v, s, d], i) => { const p = P(t, .7 + i * .55, .9), Y = 280 + i * 82, hi = i === 4; if (hi) withA(P(t, 5), () => { rr(80, Y - 10, 1200, 82, 10); x.fillStyle = 'rgba(111,224,183,.12)'; x.fill(); x.strokeStyle = C.ours; x.lineWidth = 3; x.stroke(); }); text(n, 110, Y + 30, { size: 31, w: 600, a: p, c: hi ? C.ours : C.ink }); text(d, 110, Y + 60, { size: 22, a: p, c: C.mute }); x.fillStyle = '#4F7389'; rr(380, Y, 13000 * v * p, 26, 4); x.fill(); x.fillStyle = hi ? C.ours : C.opt; rr(380, Y + 31, 13000 * s * p, 30, 4); x.fill(); text(num(v), 392 + 13000 * v * p, Y + 22, { size: 23, a: p, c: C.mute }); text(num(s), 392 + 13000 * s * p, Y + 56, { size: 26, w: 600, a: p }); });
  const k = [['−10%', 'test MAE against ATT-CR', 6.2, 0], ['−28%', 'test MAE against CR-Former-L', 7.2, 1], ['104 / 128', 'test images better than ATT-CR', 8.2, 2]];
  k.forEach(([b, l, a, i]) => { const p = P(t, a, .8), Y = 350 + i * 152; text(b, 1360, Y, { size: 82, w: 600, f: HEAD, c: C.ours, a: p, dy: (1 - p) * 20 }); text(l, 1362, Y + 44, { size: 27, a: p }); });
  withA(P(t, 9.4), () => { rr(80, 788, 1750, 104, 12); x.fillStyle = C.box; x.fill(); text('Test set:   ATT-CR  PSNR 25.36, SAM 9.74, SSIM 0.786     C2  PSNR 26.16, SAM 8.80, SSIM 0.787     C3  PSNR 26.29, SAM 8.99, SSIM 0.774', 110, 832, { size: 25 }); text('One seed (42), 128 images from four scenes. CR-Former-L has no radar input.', 110, 872, { size: 25, c: C.mute }); });
});

scene(362, 384, t => {
  title('What each added component changed', t);
  const D = [['ATT-CR → B', 'separate encoders', -.0146, .0065, 'Unclear', 'other layers changed too'], ['B → C1', 'learned gate G', .0043, -.0064, 'Unproven alone', 'mixed result'], ['C1 → C2', 'cloud score M', -.0047, -.0045, 'Keep', 'better on both'], ['C2 → C3', 'reliability map R', .0100, .00003, 'Drop', 'no gain for 0.87M']];
  const X0 = 930, k = 23000; withA(P(t, .4), () => { x.strokeStyle = C.mute; x.lineWidth = 2; x.beginPath(); x.moveTo(X0, 270); x.lineTo(X0, 840); x.stroke(); text('lower error', X0 - 24, 258, { size: 25, al: 'right', c: C.ours }); text('higher error', X0 + 24, 258, { size: 25, c: C.sar }); });
  D.forEach(([a, b, v, s, h, n], i) => { const at0 = 1 + i * 1.7, p = P(t, at0, .9, ease), Y = 296 + i * 136; text(a, 120, Y + 34, { size: 34, w: 600, a: P(t, at0 - .3), c: i === 2 ? C.ours : C.ink }); text(b, 120, Y + 72, { size: 27, c: C.mute, a: P(t, at0 - .3) }); [[v, '#4F7389', 0], [s, C.opt, 42]].forEach(([q, c, o]) => { const w = Math.max(3, Math.abs(q) * k) * p; x.fillStyle = c; x.fillRect(q < 0 ? X0 - w : X0, Y + o, w, 36); const lab = Math.abs(q) < .0001 ? '≈ 0' : (q > 0 ? '+' : '−') + Math.abs(q).toFixed(4); text(lab, q < 0 ? X0 - w - 12 : X0 + w + 12, Y + o + 27, { size: 25, al: q < 0 ? 'right' : 'left', a: p }); }); const r = P(t, at0 + .7); text(h, 1420, Y + 34, { size: 34, w: 600, a: r, c: i === 2 ? C.ours : C.ink }); text(n, 1420, Y + 72, { size: 27, c: C.mute, a: r }); });
  withA(P(t, 1), () => { x.fillStyle = '#4F7389'; x.fillRect(600, 862, 30, 24); text('validation', 642, 883, { size: 25 }); x.fillStyle = C.opt; x.fillRect(800, 862, 30, 24); text('test', 842, 883, { size: 25 }); text('change in MAE', 930, 883, { size: 25, c: C.mute }); });
  glow(90, 282 + 2 * 136, 1740, 108, C.ours, P(t, 8.4) * (.5 + .3 * Math.sin(t * 2)));
});

scene(384, 404, t => {
  title('Output images: typical sample from each test scene', t);
  const ids = [['spring_40_p91', 'Spring', .0397, .0380], ['summer_40_p870', 'Summer', .0232, .0242], ['fall_26_p792', 'Fall', .0455, .0404], ['winter_61_p82', 'Winter', .0609, .0524]];
  const step = ['_cloudy_input', '_A1', '_C2', '_ground_truth'], nm = ['Cloudy input', 'ATT-CR', 'C2', 'Clear target'], col = [C.mute, C.opt, C.ours, C.ink], ph = [0, 2.6, 5.6, 8.6];
  const k = t < ph[1] ? 0 : t < ph[2] ? 1 : t < ph[3] ? 2 : 3, p = ease(clamp((t - ph[k]) / 1.2));
  ids.forEach(([id, n, a, c], i) => { const X = 110 + i * 435, s = 395; withA(P(t, .2 + i * .15), () => { if (t < 11.5) { if (k === 0) img(id + step[0], X, 270, s, s); else wipe(id + step[k - 1], id + step[k], X, 270, s, p, col[k]); } else { const h = s / 2 - 4; [0, 1, 2, 3].forEach(q => { img(id + step[q], X + (q % 2) * (h + 8), 270 + Math.floor(q / 2) * (h + 8), h, h, { r: 6, st: q === 2 ? C.ours : null }); }); } text(n, X, 714, { size: 30, w: 600 }); }); withA(P(t, 5.8), () => { text(`ATT-CR ${num(a)}`, X, 760, { size: 28, w: a < c ? 600 : 400, c: C.opt }); text(`C2 ${num(c)}`, X + 232, 760, { size: 28, w: c < a ? 600 : 400, c: C.ours }); }); });
  pill(t < 11.5 ? nm[k] : 'Cloudy, ATT-CR, C2, target', 110, 208, { c: t < 11.5 ? col[k] : C.ink, size: 24 });
  rise('C2 is better in three of these four. Both models remove brightness,', 110, 830, t, 9.6, { size: 32, w: 600 }); rise('but cloud texture stays and the ground is not restored.', 110, 876, t, 9.9, { size: 32, w: 600, c: C.warn });
});

scene(404, 420, t => {
  title('What we found, and what limits it', t);
  text('Test MAE', 120, 280, { size: 30, w: 600, a: P(t, .4) });
  [['CR-Former-L', .0540, C.warn], ['ATT-CR', .0433, C.opt], ['C2', .0389, C.ours]].forEach(([n, v, c], i) => { const p = P(t, .6 + i * .35, .9), Y = 306 + i * 74; text(n, 120, Y + 38, { size: 30, w: 600, a: p, c: i === 2 ? C.ours : C.ink }); x.fillStyle = c; rr(340, Y, 9000 * v * p, 54, 8); x.fill(); text(num(v), 356 + 9000 * v * p, Y + 38, { size: 30, w: 600, a: p }); });
  rise('C2 beats both baselines on our test set', 1060, 340, t, 1.6, { size: 34, w: 600, c: C.ours });
  CONC.forEach((s, i) => rise(s, 1060, 396 + i * 50, t, 2.1 + i * .4, { size: 30 }));
  withA(P(t, 3), () => { rr(90, 566, 1740, 226, 14); x.fillStyle = C.box; x.fill(); x.fillStyle = C.warn; x.fillRect(90, 566, 7, 226); });
  text('Limits', 124, 616, { size: 32, w: 600, f: HEAD, c: C.warn, a: P(t, 3) });
  ['One seed. Two CR-Former-L runs differed by 0.006, more than C2’s 0.0044 lead over ATT-CR.', '512 training triplets and four test scenes. Thick cloud is not recovered.', 'CR-Former-L had no radar, and neither baseline used its published schedule.'].forEach((s, i) => rise(s, 124, 664 + i * 48, t, 3.3 + i * .5, { size: 29 }));
  rise('Next: more seeds, more data, and cloud labels to supervise M', 120, 870, t, 5.4, { size: 34, w: 600, c: C.opt });
  withA(P(t, 11.5, .8), () => text('Thank you', 1800, 872, { size: 56, w: 600, f: HEAD, al: 'right' }));
});

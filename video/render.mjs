// node render.mjs --seg FROM TO OUTBASE [guide]   or   node render.mjs --mux OUT.mp4 SEG1 SEG2 ...   or   node render.mjs --still t1,t2,... OUTDIR [guide]
import { spawn } from 'node:child_process'; import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import { fileURLToPath } from 'node:url';
const HERE = path.dirname(fileURLToPath(import.meta.url)), APP = path.join(HERE, 'app'), a = process.argv.slice(2), still = a[0] === '--still';
const seg = a[0] === '--seg', out = still ? a[2] : seg ? a[3] : a[1], guide = a.includes('guide'); const find = fs.readFileSync(path.join(APP, 'find.js'), 'utf8');
const html = `<!doctype html><meta charset=utf-8><link rel=stylesheet href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300..700&family=Inter:wght@400;500;600&display=block"><canvas id=c width=1920 height=1080></canvas><script>${find}</script><script src=/lib.js></script><script src=/scenes1.js></script><script src=/scenes2.js></script><script src=/main.js></script><script>start()</script>`;
const raw = seg ? fs.openSync(out + '.h264', 'w') : null; let meta = [], desc = null, size = 0, t0 = Date.now(), ch;
const body = q => new Promise(r => { const b = []; q.on('data', d => b.push(d)); q.on('end', () => r(Buffer.concat(b))); });
if (a[0] === '--mux') { mux(a.slice(2)); process.exit(0); }
const srv = http.createServer(async (q, s) => {
  const u = new URL(q.url, 'http://x');
  if (q.method === 'GET') {
    if (u.pathname === '/') { s.setHeader('content-type', 'text/html'); return s.end(html); }
    if (u.pathname === '/list') return s.end(JSON.stringify(fs.readdirSync(path.join(APP, 'img')).filter(f => f.endsWith('.png'))));
    const f = path.normalize(path.join(APP, decodeURIComponent(u.pathname))); if (!f.startsWith(APP) || !fs.existsSync(f)) { s.statusCode = 404; return s.end(); }
    s.setHeader('content-type', f.endsWith('.js') ? 'text/javascript' : f.endsWith('.png') ? 'image/png' : 'application/json'); return s.end(fs.readFileSync(f));
  }
  const b = await body(q);
  if (u.pathname === '/chunks') { const n = b.readUInt32BE(0); let o = 4 + n * 16; for (let i = 0; i < n; i++) { const len = b.readUInt32BE(4 + i * 16); meta.push([len, b.readUInt32BE(8 + i * 16), b.readDoubleBE(12 + i * 16)]); o += len; } fs.writeSync(raw, b, 4 + n * 16, o - 4 - n * 16); size += o - 4 - n * 16; }
  else if (u.pathname === '/desc') desc = b;
  else if (u.pathname === '/still') fs.writeFileSync(path.join(out, `f_${u.searchParams.get('t').padStart(5, '0')}.jpg`), b);
  else if (u.pathname === '/progress') { const i = +u.searchParams.get('i'); if (i % 1800 === 0) console.log(`${i / 30} s rendered, ${(size / 1e6).toFixed(0)} MB, ${(i / ((Date.now() - t0) / 1000)).toFixed(0)} fps`); }
  else if (u.pathname === '/done') { s.end(); ch.kill(); srv.close(); console.log(b.toString()); if (b.toString().startsWith('ERROR')) process.exit(1); if (seg) { fs.closeSync(raw); fs.writeFileSync(out + '.json', JSON.stringify({ meta, desc: desc.toString('hex') })); console.log(`${out}: ${meta.length} frames, ${(size / 1e6).toFixed(1)} MB, ${((Date.now() - t0) / 1000).toFixed(0)} s`); } setTimeout(() => process.exit(0), 300); return; }
  s.end();
}).listen(0, '127.0.0.1', () => {
  const qs = still ? `?still=${a[1]}` : `?from=${a[1]}&to=${a[2]}`; ch = spawn('C:/Program Files/Google/Chrome/Application/chrome.exe', ['--headless=new', '--no-first-run', '--disable-extensions', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--user-data-dir=' + path.join(HERE, 'chrome-profile'), `http://127.0.0.1:${srv.address().port}/${qs}${guide ? '&guide=1' : ''}`], { stdio: 'ignore' });
});
function mux(segs) {
  const parts = segs.map(s => JSON.parse(fs.readFileSync(s + '.json'))); if (new Set(parts.map(p => p.desc)).size !== 1) throw new Error('segments use different encoder settings');
  desc = Buffer.from(parts[0].desc, 'hex'); meta = parts.flatMap(p => p.meta); size = meta.reduce((s, m) => s + m[0], 0); const u32 = n => { const b = Buffer.alloc(4); b.writeUInt32BE(n >>> 0); return b; }, u16 = n => { const b = Buffer.alloc(2); b.writeUInt16BE(n); return b; };
  const bx = (t, ...p) => { const d = Buffer.concat(p.map(v => Buffer.isBuffer(v) ? v : Buffer.from(v))); return Buffer.concat([u32(d.length + 8), Buffer.from(t), d]); }, full = (t, v, f, ...p) => bx(t, u32(v * 2 ** 24 + f), ...p);
  for (let i = 1; i < meta.length; i++) if (meta[i][2] <= meta[i - 1][2]) throw new Error('frames out of order');
  const N = meta.length, TS = 30000, D = 1000, dur = N * D, mat = [65536, 0, 0, 0, 65536, 0, 0, 0, 1073741824].map(u32), ftyp = bx('ftyp', 'isom', u32(512), 'isomiso2avc1mp41');
  const build = base => {
    const keys = meta.map((m, i) => m[1] ? i + 1 : 0).filter(Boolean);
    const avc1 = bx('avc1', Buffer.alloc(6), u16(1), Buffer.alloc(16), u16(1920), u16(1080), u32(0x480000), u32(0x480000), u32(0), u16(1), Buffer.alloc(32), u16(24), Buffer.from([255, 255]), bx('avcC', desc), bx('colr', 'nclx', u16(1), u16(1), u16(1), Buffer.from([0])));
    const stbl = bx('stbl', full('stsd', 0, 0, u32(1), avc1), full('stts', 0, 0, u32(1), u32(N), u32(D)), full('stss', 0, 0, u32(keys.length), ...keys.map(u32)), full('stsc', 0, 0, u32(1), u32(1), u32(N), u32(1)), full('stsz', 0, 0, u32(0), u32(N), ...meta.map(m => u32(m[0]))), full('stco', 0, 0, u32(1), u32(base)));
    const minf = bx('minf', full('vmhd', 0, 1, Buffer.alloc(8)), bx('dinf', full('dref', 0, 0, u32(1), full('url ', 0, 1))), stbl);
    const mdia = bx('mdia', full('mdhd', 0, 0, u32(0), u32(0), u32(TS), u32(dur), u16(0x55c4), u16(0)), full('hdlr', 0, 0, u32(0), 'vide', Buffer.alloc(12), 'Video\0'), minf);
    return bx('moov', full('mvhd', 0, 0, u32(0), u32(0), u32(TS), u32(dur), u32(65536), u16(256), Buffer.alloc(10), ...mat, Buffer.alloc(24), u32(2)), bx('trak', full('tkhd', 0, 3, u32(0), u32(0), u32(1), u32(0), u32(dur), Buffer.alloc(8), u16(0), u16(0), u16(0), u16(0), ...mat, u32(1920 * 65536), u32(1080 * 65536)), mdia));
  };
  const moov = build(ftyp.length + build(0).length + 8), o = fs.openSync(out, 'w'); fs.writeSync(o, ftyp); fs.writeSync(o, moov); fs.writeSync(o, u32(size + 8)); fs.writeSync(o, Buffer.from('mdat'));
  const b = Buffer.alloc(4 << 20); for (const s of segs) { const r = fs.openSync(s + '.h264', 'r'); let n; while ((n = fs.readSync(r, b)) > 0) fs.writeSync(o, b, 0, n); fs.closeSync(r); } fs.closeSync(o);
  console.log(`${out}: ${N} frames, ${(N / 30).toFixed(2)} s, ${(fs.statSync(out).size / 1e6).toFixed(1)} MB`);
}
setTimeout(() => { console.log('TIMEOUT'); ch?.kill(); process.exit(1); }, 3000000);

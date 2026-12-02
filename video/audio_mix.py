"""Second mix: learned noise removal for Speakers 4 and 5, quieter and steadier music, fuller transitions."""
import json, os, subprocess, sys, wave
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter1d
from scipy.signal import butter, istft, sosfilt, sosfiltfilt, stft

A, FF = sys.argv[1:3]
SR, N = 48000, 420 * 48000
rms = lambda z: float(np.sqrt((z ** 2).mean()) + 1e-12)
db = lambda v: 20 * np.log10(max(float(v), 1e-9))


def rd(p):
    w = wave.open(p); a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64) / 32768
    return a.reshape(-1, w.getnchannels())


def wr(p, a):
    a = a if a.ndim == 2 else a[:, None]
    with wave.open(p, "wb") as w:
        w.setnchannels(a.shape[1]); w.setsampwidth(2); w.setframerate(SR); w.writeframes((np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes())


def levels(a):
    n = 960; f = 20 * np.log10(np.sqrt((a[:len(a) // n * n].reshape(-1, n) ** 2).mean(1)) + 1e-9)
    return np.percentile(f, 5), np.percentile(f, 90)


def denoise(a, strength=1.5, floor=10 ** (-22 / 20)):
    """Wiener-style reduction against a noise spectrum learned from the clip's own quietest moments."""
    f, t, Z = stft(a, SR, nperseg=2048, noverlap=1536); P = np.abs(Z) ** 2
    e = uniform_filter1d(10 * np.log10(P[(f > 120) & (f < 8000)].mean(0) + 1e-14), 9)
    quiet = e <= np.percentile(e, 8) + 1.5
    noise = P[:, quiet].mean(1, keepdims=True)
    G = np.zeros_like(P); prev = np.ones(len(f))
    for k in range(P.shape[1]):  # decision-directed estimate avoids watery artefacts
        post = P[:, k] / (strength * noise[:, 0] + 1e-14)
        prior = .96 * prev + .04 * np.maximum(post - 1, 0)
        g = prior / (1 + prior); G[:, k] = g; prev = g ** 2 * post
    G = np.maximum(gaussian_filter(G, (1.0, 1.2)), floor)
    return istft(Z * G, SR, nperseg=2048, noverlap=1536)[1][:len(a)], float(quiet.mean())


clips = [("Speaker_1_beg", .8, 60.8, -.1, 0), ("Speaker_2", .8, 85.3, 60.4, 0), ("Speaker_1", .2, 78.0, 148.1, 0),
         ("Speaker_4", .7, 84.7, 228.1, 1), ("Speaker_5", 1.4, 93.0, 312.4, 1), ("Speaker_1_end", 1.2, 17.05, 403.8, 0)]
voice = np.zeros(N)
for f, a, b, t, clean in clips:
    x = rd(f"{A}/{f}.wav")[:, 0]; lo0, hi0 = levels(x[int(a * SR):int(b * SR)])
    if clean:
        x, q = denoise(sosfiltfilt(butter(3, 85, "high", fs=SR, output="sos"), x)); x = x * 10 ** ((hi0 - levels(x[int(a * SR):int(b * SR)])[1]) / 20)
    if clean:
        r0 = rd(f'{A}/{f}.wav')[:, 0]; n_ = 960; L = min(len(r0), len(x)) // n_ * n_; hp = lambda z: sosfiltfilt(butter(3, 85, 'high', fs=SR, output='sos'), z[:L]); e0 = 20 * np.log10(np.sqrt((hp(r0).reshape(-1, n_) ** 2).mean(1)) + 1e-9); e1 = 20 * np.log10(np.sqrt((hp(x).reshape(-1, n_) ** 2).mean(1)) + 1e-9); base = np.percentile(e0, 5); sp_ = e0 > base + 9; print(f'{f}: clear speech frames weakened by more than 6 dB: {np.mean((e0 - e1)[sp_] > 6) * 100:.1f}%, median change {np.median((e1 - e0)[sp_]):+.1f} dB; hiss change {np.median((e1 - e0)[e0 < base + 2]):+.1f} dB')
    src = f"{A}/{f}_d.wav"; wr(src, x * min(1, .98 / np.abs(x).max()))
    # a soft expander after cleaning keeps pauses quiet once compression raises the level
    pre = f"atrim={a}:{b},asetpts=PTS-STARTPTS,highpass=f=85," + ("agate=threshold=-46dB:ratio=1.6:range=0.45:attack=8:release=320:knee=6," if clean else "afftdn=nr=10:nf=-38,") + "acompressor=threshold=-24dB:ratio=2.6:attack=8:release=160:makeup=1.6"
    o = subprocess.run([FF, "-hide_banner", "-i", src, "-af", pre + ",loudnorm=I=-17:TP=-2:LRA=7:print_format=json", "-f", "null", "-"], capture_output=True, text=True).stderr
    g = -17 - float(json.loads(o[o.rindex("{"):o.rindex("}") + 1])["input_i"])
    subprocess.run([FF, "-v", "error", "-y", "-i", src, "-af", f"{pre},volume={g}dB,alimiter=limit=0.75:level=false,afade=t=in:d=0.04,afade=t=out:st={b - a - .12}:d=0.12", "-ar", "48000", "-ac", "1", f"{A}/{f}_c2.wav"], check=True); os.remove(src)
    c = rd(f"{A}/{f}_c2.wav")[:, 0]; old = rd(f"{A}/{f}_c.wav")[:, 0]; l1, h1 = levels(c); l0, h0 = levels(old)
    print(f"{f:14} speech-to-noise: original {hi0 - lo0:4.1f} dB, previous mix {h0 - l0:4.1f} dB, now {h1 - l1:4.1f} dB" + ("  (cleaned)" if clean else ""))
    i = int(t * SR); c = c[max(0, -i):]; i = max(i, 0); c = c[:N - i]; voice[i:i + len(c)] += c

# song: soften the vocal, steady its loud and quiet passages, loop with crossfades
s = rd(A + "/song.wav"); k = np.where(np.abs(s).max(1) > .02)[0]; s = s[k[0]:k[-1]]; mid, side = s.mean(1), (s[:, 0] - s[:, 1]) / 2
sf = lambda fr, kind, z: sosfiltfilt(butter(2, fr, kind, fs=SR, output="sos"), z, axis=0)
m = mid * .34 + sf(180, "low", mid) * .4 + sf(6500, "high", mid) * .18; s = np.stack([m + side * 1.25, m - side * 1.25], 1)
X = 5 * SR; music = np.zeros((N + len(s), 2)); p = 0
while p < N:
    c = s.copy(); c[-X:] *= np.cos(np.linspace(0, np.pi / 2, X))[:, None]
    if p: c[:X] *= np.sin(np.linspace(0, np.pi / 2, X))[:, None]
    music[p:p + len(c)] += c; p += len(c) - X
music = music[:N]; q = music - .65 * sf([900, 4500], "band", music)


def short(z, sec):  # smoothed level curve, in dB, one point every 10 ms
    e = (z ** 2).mean(1)[:N // 480 * 480].reshape(-1, 480).mean(1); return 10 * np.log10(uniform_filter1d(e, int(sec * 100)) + 1e-10)


lv = short(q, 3); before = np.percentile(lv, 95) - np.percentile(lv, 20)
corr = np.clip(-24 - lv, -24, 14); corr = uniform_filter1d(corr, 200); grid = np.arange(N); up = lambda c: np.interp(grid, np.arange(len(c)) * 480, c)
q = q * 10 ** (up(corr) / 20)[:, None]; pk = 10 ** (-11 / 20); q = np.tanh(q / pk) * pk; lv = short(q, 3)
q *= 10 ** ((-24 - db(rms(q))) / 20)
print(f"song loudness spread: {before:.1f} dB before, {np.percentile(lv, 95) - np.percentile(lv, 20):.1f} dB after levelling")
on = (np.abs(voice[:N // 480 * 480].reshape(-1, 480)).max(1) > .035).astype(float)
act = np.clip(uniform_filter1d(on, 160) * 3.5, 0, 1); act = uniform_filter1d(act, 130)  # slow ducking, no pumping
ramp = np.ones(N); ramp[:SR] = np.linspace(0, 1, SR); ramp[-4 * SR:] = np.linspace(1, 0, 4 * SR) ** 1.3
A2 = up(act); q *= (10 ** ((-7.5 - 8.5 * A2) / 20) * ramp)[:, None]

# transition sounds, all synthesised here
rng = np.random.default_rng(11); fx = np.zeros((N, 2))


def put(z, t):
    i = int(t * SR); a = max(0, -i); i = max(i, 0); z = z[a:N - i + a] if i + len(z) - a > N else z[a:]; fx[i:i + len(z)] += z


def whoosh(t, d, amp, f0=300, f1=4200, peak=.55, flip=False):
    n = int(d * SR); z = rng.standard_normal((n, 2)); o = np.zeros((n + 2048, 2)); B = 2048; w = np.hanning(B)[:, None]; fr = np.fft.rfftfreq(B, 1 / SR)
    for i in range(0, n - B, B // 4):
        u = (i + B / 2) / n; v = np.sin(np.pi / 2 * min(u / peak, (1 - u) / (1 - peak))); fc = f0 * (f1 / f0) ** v
        h = np.exp(-(np.log((fr + 20) / fc) / .55) ** 2)[:, None]; o[i:i + B] += np.fft.irfft(np.fft.rfft(z[i:i + B] * w, axis=0) * h, axis=0) * w
    u = np.linspace(0, 1, n); e = np.where(u < peak, (u / peak) ** 2.2, ((1 - u) / (1 - peak)) ** 1.6); o = o[:n] * e[:, None]; pan = np.stack([1 - .55 * u, .45 + .55 * u], 1)
    put(o * (pan[:, ::-1] if flip else pan) * amp / np.abs(o).max(), t - d * peak)


def impact(t, amp):
    n = int(1.5 * SR); u = np.arange(n) / SR; z = np.sin(2 * np.pi * (46 * u + 30 * (1 - np.exp(-u * 16)) / 16)) * np.exp(-u * 3.4)
    r = sosfilt(butter(2, 900, "low", fs=SR, output="sos"), rng.standard_normal(n)) * np.exp(-u * 11); put((amp * (z + .5 * r))[:, None] * [1, 1], t)


def riser(t, d, amp):
    n = int(d * SR); u = np.linspace(0, 1, n); z = sosfilt(butter(2, [500, 5000], "band", fs=SR, output="sos"), rng.standard_normal((n, 2)), axis=0); put(z / np.abs(z).max() * (amp * u ** 2.6)[:, None], t - d)


def pop(t, amp, f=620):
    n = int(.12 * SR); u = np.arange(n) / SR; put((amp * np.sin(2 * np.pi * (f * u - f * .9 * u ** 2)) * np.exp(-u * 38) * np.minimum(1, u * 400))[:, None] * [1, 1], t)


def chime(t, amp):
    n = int(1.6 * SR); u = np.arange(n) / SR; put((amp * sum(a * np.sin(2 * np.pi * f * u) * np.exp(-u * k) for f, a, k in ((659.3, 1, 3.2), (987.8, .55, 4), (1318.5, .3, 5.5))) * np.minimum(1, u * 120))[:, None] * [1, 1], t)


for n, t in enumerate((6, 45, 102, 124, 148, 162, 204, 228, 264, 312, 336, 362, 384)): whoosh(t, 1.0, .13, flip=bool(n % 2))
for n, t in enumerate((278, 286, 296)): whoosh(t, .6, .075, 500, 5200, flip=bool(n % 2))
for t in (30, 60, 180, 404): riser(t, 1.1, .06); whoosh(t, 1.4, .17, 220, 3600, .6); impact(t, .17)
for t in (1.8, 386.6, 389.6, 392.6): whoosh(t + .5, .9, .06, 600, 3800)                       # image wipes
for t in (8.2, 9.6, 204.6, 206.7, 208.8, 210.9, 342.2, 343.2, 344.2): pop(t, .06)             # cards and numbers
for t, f in ((247, 520), (250, 560), (253, 600), (256, 640), (78, 520), (80.6, 545), (83.2, 570), (85.8, 595), (88.4, 620)): pop(t, .04, f)  # glows
chime(.8, .05); chime(92.5, .035); chime(415.5, .05)

v = np.stack([voice, voice], 1); w = A2 > .95; gap = A2 < .1; old = rd(A + "/music_pre.wav") / .8
print(f"voice over music while speaking: {db(rms(v[w])) - db(rms(q[w])):.1f} dB (was 18.1); music in gaps is {db(rms(q[gap])) - db(rms(q[w])):.1f} dB louder than under speech (was 10.3)")
loud = short(q, 1); sp = act > .95; print(f"loudest second of music under speech: {loud[:len(sp)][sp].max() - db(rms(v[w])):.1f} dB relative to the voice")
for name, mix in (("music", v + q + fx), ("nomusic", v + fx)):
    wr(f"{A}/{name}_pre2.wav", mix * .8)
    o = subprocess.run([FF, "-hide_banner", "-i", f"{A}/{name}_pre2.wav", "-af", "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"], capture_output=True, text=True).stderr
    g = -16 - float(json.loads(o[o.rindex("{"):o.rindex("}") + 1])["input_i"])
    subprocess.run([FF, "-v", "error", "-y", "-i", f"{A}/{name}_pre2.wav", "-af", f"volume={g}dB,alimiter=limit=0.82:level=false:attack=4:release=60", "-ar", "48000", "-c:a", "aac", "-b:a", "192k", f"{A}/{name}2.m4a"], check=True); os.remove(f"{A}/{name}_pre2.wav")
    print(name, f"final gain {g:+.1f} dB")

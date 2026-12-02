"""Build the production script (PDF source, Markdown, captions, teleprompter data) from script2.json."""
import base64, html, json, re, sys, wave
from pathlib import Path
import cv2
import numpy as np

W, O = Path(sys.argv[1]), Path(sys.argv[2])
F = 184 / 160  # measured voice pace divided by the presenter pace
d = json.loads((W / "script2.json").read_text(encoding="utf-8"))
m = lambda s: f"{int(s) // 60}:{int(s) % 60:02d}"
mt = lambda s: f"{int(round(s * 10)) // 600}:{(int(round(s * 10)) % 600) / 10:04.1f}"
ts = lambda s: f"{int(s) // 3600:02d}:{int(s) // 60 % 60:02d}:{int(s) % 60:02d},{int(round((s % 1) * 1000)) % 1000:03d}"
bold = lambda t: re.sub(r"\*(.+?)\*", r"<b>\1</b>", html.escape(t))


def dur(f):
    with wave.open(str(f)) as w:
        a = np.abs(np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(int)); r = w.getframerate()
    k = np.where(a > 300)[0]
    return (k[-1] - k[0]) / r


cap = cv2.VideoCapture(str(O / "CRAFT-CR_video.mp4"))
i, over, srt, tele, sp = 0, 0, [], [], {}
for n, s in enumerate(d):
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(s["f"] * 30)); ok, im = cap.read(); assert ok
    s["img"] = base64.b64encode(cv2.imencode(".jpg", cv2.resize(im, (760, 428), interpolation=cv2.INTER_AREA), [1, 86])[1]).decode()
    s["c"] = [[c[0], re.sub(r"(?<![\d.])\d{2,3}\.\d(?!\d)", lambda k: mt(float(k[0])) if s["s"] <= float(k[0]) <= s["e"] else k[0], c[1])] for c in s["c"]]
    s["row"] = []
    for k, (t, x) in enumerate(s["l"]):
        e = s["l"][k + 1][0] if k + 1 < len(s["l"]) else s["e"]
        v = dur(W / f"tts2/b{i}.wav") * F; i += 1; over += v > e - t
        cues = [c for c in s["c"] if (c[0] >= t or k == 0) and (c[0] < e or k == len(s["l"]) - 1)]
        s["row"].append((t, e, x, v, cues)); srt.append((t, min(e - .1, t + v + .5), x.replace("*", "")))
        tele.append({"s": t, "e": e, "sp": s["sp"], "x": x.replace("*", "")})
    z = sp.setdefault(s["sp"], [0, 0]); z[0] += s["e"] - s["s"]; z[1] += sum(len(r[2].split()) for r in s["row"])
    s["next"] = d[n + 1]["sp"] if n + 1 < len(d) and d[n + 1]["sp"] != s["sp"] else None
words = sum(z[1] for z in sp.values()); ncue = sum(len(s["c"]) for s in d)
assert all(sum(len(r[4]) for r in s["row"]) == len(s["c"]) for s in d)

span = {1: "0:00 to 1:00 and 6:44 to 7:00", 2: "1:00 to 2:28", 3: "2:28 to 3:48", 4: "3:48 to 5:12", 5: "5:12 to 6:44"}
topic = {1: "Introduction, dataset, conclusion", 2: "ATT-CR network, block, attention", 3: "Loss, baseline results, intuition, versions",
         4: "C2 architecture, gate equations", 5: "Model check, results, components, images"}
qa = [("Is C2 really better?", "It has the lowest validation error, and a test MAE 10% below ATT-CR. C3 ties it on test MAE. But it is one seed, and two CR-Former-L runs differed by 0.0063, more than C2’s 0.0044 lead over ATT-CR."),
      ("Does the gate use radar under cloud?", "No. At the finest scale it averages 0.195 under bright cloud and 0.221 in clear areas. Only the coarsest scale is slightly higher under cloud, 0.265 against 0.262."),
      ("Does C2 need radar?", "Its fine detail barely matters. With each image’s radar replaced by its flat average, test MAE goes from 0.0389 to 0.0393."),
      ("Then why is C2 better?", "We can’t attribute the gain to the gate choosing radar. Separating the cause needs more seeds and a version trained without radar."),
      ("Is M a cloud detector?", "Not verified. It has no cloud labels, and it mostly follows brightness (correlation 0.94)."),
      ("Why drop R if C3 has a higher PSNR?", "C3’s test PSNR is 0.13 dB higher, but its MAE is tied, its SAM and SSIM are slightly worse, and its validation error is higher. We chose on validation."),
      ("Why is the published ATT-CR score, 0.024, so much lower?", "It used 114,325 training pairs and a different test set. Ours used 512, so they are not comparable."),
      ("Did you use a cloud-mask loss?", "No. All models use L1 only.")]

H, last = [], None
for s in d:
    if s["sec"] != last:
        a = min(q["s"] for q in d if q["sec"] == s["sec"]); b = max(q["e"] for q in d if q["sec"] == s["sec"])
        H.append(f'<h2>{s["sec"]}<span>{m(a)} to {m(b)}, {m(b - a)} long</span></h2>'); last = s["sec"]
    rows = ""
    for t, e, x, v, cs in s["row"]:
        an = "".join(f"<div><i>{mt(c[0])}</i>{html.escape(c[1])}</div>" for c in cs) or '<div class="h">Animation holds, dots keep moving</div>'
        rows += f'<tr><td class="tm"><b>{mt(t)}</b><br>to {mt(e)}<td class="an">{an}<td class="sy">{bold(x)}<div class="pc">{len(x.split())} words, about {v:.0f} s of speech in {e - t:.0f} s</div>'
    extra = f'<p><b>Behind it.</b> {html.escape(s["q"])}</p>' if s["q"] else ""
    hand = f'<p class="ho">Hand over to Speaker {s["next"]}</p>' if s["next"] else ""
    H.append(f'<div class="sc"><div class="hd"><b>Scene {s["id"]}</b> {html.escape(s["t"])}<span>{m(s["s"])} to {m(s["e"])} · {s["e"] - s["s"]} s · Speaker {s["sp"]}</span></div>'
             f'<div class="bd"><div class="lf"><img src="data:image/jpeg;base64,{s["img"]}"><div class="fc">Frame at {mt(s["f"])}</div><p><b>Delivery.</b> {html.escape(s["n"])}</p>{extra}{hand}</div>'
             f'<table><tr><th class="tm">Time<th class="an">Animation on screen<th class="sy">Narration{rows}</table></div></div>')
tab = "".join(f"<tr><td>{k}<td>{span[k]}<td>{topic[k]}<td>{m(sp[k][0])}<td>{sp[k][1]}" for k in sorted(sp))
run = "".join(f'<tr><td>{s["id"]}<td>{m(s["s"])}<td>{s["e"] - s["s"]} s<td>{html.escape(s["t"])}<td>{s["sp"]}<td>{len(s["c"])}<td>{sum(len(r[2].split()) for r in s["row"])}' for s in d)
css = """@page{size:A4 landscape;margin:11mm 12mm}*{box-sizing:border-box}body{font:10.5pt/1.4 Arial,sans-serif;color:#11212D;margin:0;zoom:.78}
h1{font-size:24pt;margin:0 0 4pt}h2{font-size:17pt;margin:14pt 0 8pt;break-after:avoid}h2 span{font-size:10.5pt;font-weight:400;color:#465763;margin-left:12pt}
.sc{break-inside:avoid;border:1px solid #B9CBD6;margin:0 0 11pt}.hd{background:#0E2A3A;color:#EEF3F6;padding:5pt 9pt;font-size:11.5pt}.hd b{margin-right:8pt}.hd span{float:right;font-size:10pt}
.bd{display:flex}.lf{width:30%;padding:8pt;background:#F1F5F7;font-size:9.2pt;line-height:1.35}.lf img{width:100%;display:block}.lf p{margin:5pt 0 0}.fc{font-size:8pt;color:#465763}.ho{color:#A9500B;font-weight:700}
.bd>table{width:70%;align-self:flex-start}table{border-collapse:collapse;width:100%}td,th{vertical-align:top;text-align:left;padding:5pt 8pt;border-bottom:1px solid #DDE6EB}th,th.sy{font-size:8.5pt;color:#465763;font-weight:400}
.tm{width:11%;white-space:nowrap;font-size:8.8pt;color:#465763}.tm b{color:#11212D;font-size:10pt}.an{width:42%;font-size:9pt;line-height:1.35}.an div{padding-left:34pt;text-indent:-34pt;margin-bottom:1.5pt}
.an i{display:inline-block;width:34pt;text-indent:0;font-style:normal;color:#1D5C9E;font-weight:700}.an .h{color:#465763;padding:0;text-indent:0;font-style:italic}.sy{font-size:11.3pt;line-height:1.45}.pc{font-size:8pt;color:#465763;margin-top:2pt}
.two{display:flex;gap:18pt}.two>div{flex:1}.two td,.two th{padding:3pt 5pt;font-size:9.3pt}.q{break-inside:avoid;margin:0 0 6pt}ul{margin:4pt 0;padding-left:14pt}"""
how = ["Start each line at its <b>bold time</b>. Blue times say when each animation happens.", "Words in <b>bold</b> carry the stress.",
       "Every line is timed at about 160 words a minute. If you speak slower, cut words rather than pauses.", "Finished early? Stay quiet. The animation fills the gap.",
       "Record one scene at a time, then place each clip at its scene’s start time.", "Say ATT-CR as “A T T C R”, CR-Former-L as “C R Former L”, SEN12MS-CR as “Sen twelve M S C R” and C2 as “C two”."]
(W / "script2_print.html").write_text(
    f'<!doctype html><meta charset="utf-8"><title>CRAFT-CR video script</title><style>{css}</style><h1>CRAFT-CR video: production script</h1>'
    f'<p>7:00 · {len(d)} scenes · {ncue} animation cues · {words} spoken words in {i} lines</p><div class="two"><div><h2 style="margin-top:4pt">How to use it</h2><ul>'
    + "".join(f"<li>{h}</li>" for h in how) + f'</ul><h2>Speakers</h2><table><tr><th>No.<th>Time<th>Covers<th>Length<th>Words{tab}</table></div>'
    f'<div><h2 style="margin-top:4pt">Run of show</h2><table><tr><th>Scene<th>Start<th>Length<th>Title<th>Speaker<th>Cues<th>Words{run}</table></div></div>'
    + '<div style="break-after:page"></div>' + "".join(H) + "<h2>If you are asked in the Q&amp;A</h2>" + "".join(f'<p class="q"><b>{html.escape(q)}</b> {html.escape(a)}</p>' for q, a in qa), encoding="utf-8")

md = ["# CRAFT-CR video: production script", "", f"7:00, {len(d)} scenes, {ncue} animation cues, {words} spoken words in {i} lines. Timed at about 160 words a minute.", ""]
for s in d:
    md += [f'## Scene {s["id"]}: {s["t"]} ({m(s["s"])} to {m(s["e"])}, Speaker {s["sp"]})', ""]
    for t, e, x, v, cs in s["row"]:
        md += [f"**{mt(t)}** " + x.replace("*", "**"), ""] + [f"- `{mt(c[0])}` {c[1]}" for c in cs] + [""]
    md += [f'*Delivery:* {s["n"]}', ""] + ([f'*Behind it:* {s["q"]}', ""] if s["q"] else []) + ([f'*Hand over to Speaker {s["next"]}*', ""] if s["next"] else [])
md += ["## If you are asked in the Q&A", ""] + sum([[f"**{q}** {a}", ""] for q, a in qa], [])
(O / "full_script.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
(O / "CRAFT-CR_video.srt").write_text("\n".join(f"{n + 1}\n{ts(a)} --> {ts(b)}\n{x}\n" for n, (a, b, x) in enumerate(srt)), encoding="utf-8", newline="\n")
(W / "app/tele.json").write_text(json.dumps(tele, ensure_ascii=False), encoding="utf-8")
print(len(d), "scenes", ncue, "cues", words, "words", i, "lines, over their slot:", over, {k: (m(z[0]), z[1]) for k, z in sp.items()})

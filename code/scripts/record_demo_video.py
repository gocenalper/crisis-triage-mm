"""Records the narrated usage demo of the earthquake post triage system.

Run from the repository's code/ folder, inside its virtualenv, on a machine
that has the features, the CrisisMMD images and internet access for the
encoder weights (the Mac):

    pip install "gradio>=6,<7" playwright imageio-ffmpeg
    python -m playwright install chromium        # once
    python scripts/record_demo_video.py --features features \
        --root data/CrisisMMD_v2.0 --out demo_video

What it does:
  1. trains the three demo models (python -m src.demo train) and keeps the
     real console output for the video,
  2. picks four earthquake posts from the CrisisMMD test split
     (python -m src.demo examples),
  3. runs the real predictor on every scenario first, so the narration says
     exactly what the app will show,
  4. speaks each narration line with macOS `say` or, with --tts elevenlabs,
     an ElevenLabs voice (API key in ELEVENLABS_API_KEY; --voice takes a voice id),
  5. starts the Gradio app, drives it with Playwright in a headless browser
     and films it with the Chrome screencast (sharp 1920x1080 frames),
  6. muxes frames + narration into demo_video/triage_demo.mp4 and writes
     matching captions to demo_video/triage_demo.srt.

Captions are also burned into the picture, so the video works without sound.
`--tts none` makes silent placeholder audio (only for testing the pipeline).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import wave

import numpy as np

VIEW_W, VIEW_H, SCALE = 1440, 810, 4 / 3       # layout size; frames are 1920x1080
SR = 44100
EL_MODEL = os.environ.get("ELEVENLABS_MODEL", "eleven_multilingual_v2")
EL_VOICE = "JBFqnCBsd6RMkjVDRZzb"   # default ElevenLabs narrator voice; override with --voice <voice_id>
REPO_URL = "github.com/gocenalper/crisis-triage-mm"


# ----------------------------------------------------------------------------- helpers

def ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def run_capture(cmd, cwd):
    print("$", " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    sys.stdout.write(p.stdout)
    if p.returncode:
        sys.stderr.write(p.stderr)
        raise SystemExit(f"command failed: {' '.join(cmd)}")
    return p.stdout


def pct(v):
    return f"{100 * v:.0f} percent"


def pretty(label):
    from src.demo import pretty as _p
    return _p(label)


def top(probs):
    lab = max(probs, key=probs.get)
    return lab, probs[lab]


# ----------------------------------------------------------------------------- speech

def pick_voice(want):
    if want:
        return want
    try:
        out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return None
    names = [re.split(r"\s{2,}", ln.strip())[0] for ln in out.splitlines() if ln.strip()]
    for pref in ("Ava (Premium)", "Zoe (Premium)", "Evan (Premium)", "Ava (Enhanced)",
                 "Zoe (Enhanced)", "Samantha (Enhanced)", "Samantha", "Daniel", "Alex"):
        if pref in names:
            return pref
    en = [ln for ln in out.splitlines() if "en_US" in ln or "en_GB" in ln]
    return re.split(r"\s{2,}", en[0].strip())[0] if en else None


def speak(text, path_wav, tts, voice, rate):
    """Writes mono 44.1 kHz wav, returns duration in seconds."""
    if tts == "say":
        aiff = path_wav[:-4] + ".aiff"
        cmd = ["say", "-r", str(rate), "-o", aiff]
        if voice:
            cmd += ["-v", voice]
        subprocess.run(cmd + [text], check=True)
        subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", aiff, "-ac", "1",
                        "-ar", str(SR), path_wav], check=True)
        os.remove(aiff)
    elif tts == "elevenlabs":
        import urllib.request as ur
        key = os.environ.get("ELEVENLABS_API_KEY")
        if not key:
            raise SystemExit("set ELEVENLABS_API_KEY")
        body = {"text": text, "model_id": EL_MODEL,
                "voice_settings": {"stability": 0.5, "similarity_boost": 0.75, "style": 0.0,
                                   "use_speaker_boost": True}}
        req = ur.Request(f"https://api.elevenlabs.io/v1/text-to-speech/{voice}"
                         f"?output_format=mp3_44100_128", data=json.dumps(body).encode(),
                         headers={"xi-api-key": key, "Content-Type": "application/json"})
        mp3 = path_wav[:-4] + ".mp3"
        for attempt in range(3):
            try:
                with ur.urlopen(req, timeout=120) as r:
                    open(mp3, "wb").write(r.read())
                break
            except Exception as e:  # rate limit or network hiccup
                if attempt == 2:
                    raise SystemExit(f"ElevenLabs request failed: {e}")
                time.sleep(5)
        subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", mp3, "-ac", "1",
                        "-ar", str(SR), path_wav], check=True)
    else:  # silent placeholder of a realistic length (testing only)
        n = int(SR * (0.4 + len(text.split()) / 2.6))
        with wave.open(path_wav, "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
            w.writeframes(np.zeros(n, np.int16).tobytes())
    with wave.open(path_wav) as w:
        return w.getnframes() / w.getframerate()


# ----------------------------------------------------------------------------- narration

def describe(res, both_inputs=True, lead=""):
    """Turns real predictions into one spoken paragraph."""
    li, pi = top(res["informative"]["both"])
    lh, ph = top(res["humanitarian"]["both"])
    ld, pd_ = top(res["damage"]["both"])
    s = (f"{lead}The system marks the post as {pretty(li).lower()}, at {pct(pi)}. "
         f"For the type of help, it picks {pretty(lh).lower()}, at {pct(ph)}. "
         f"For damage, it says {pretty(ld).lower()}, at {pct(pd_)}.")
    if both_inputs:
        hi, _ = top(res["humanitarian"]["image_only"])
        ht, _ = top(res["humanitarian"]["text_only"])
        if hi == ht == lh:
            s += (" Under each card, the app also shows what the image alone and the tweet alone"
                  f" would say. Here both agree on {pretty(lh).lower()}.")
        else:
            s += (" Under each card, the app shows each modality on its own. For the type of help,"
                  f" the image alone says {pretty(hi).lower()} and the tweet alone says"
                  f" {pretty(ht).lower()}. The fused model combines the two.")
    return s


def split_caption(text, max_chars=95):
    """Sentence chunks short enough for one caption, long sentences cut into
    balanced parts at a comma or colon when possible, else at a space."""
    def cut(s):
        if len(s) <= max_chars:
            return [s]
        n = -(-len(s) // max_chars)               # parts needed
        target = len(s) / n
        best = None
        for m in re.finditer(r"[,:;] |\s", s):
            pos = m.end()
            score = abs(pos - target) - (12 if m.group().strip() else 0)
            if best is None or score < best[0]:
                best = (score, pos)
        if best is None:
            return [s]
        return cut(s[:best[1]].strip()) + cut(s[best[1]:].strip())
    chunks = []
    for sent in re.split(r"(?<=[.!?])\s+", text.strip()):
        if sent:
            chunks += cut(sent)
    return chunks


# ----------------------------------------------------------------------------- page overlays

OVERLAY_JS = r"""
(() => {
  if (window.__demo) return;
  const st = document.createElement('style');
  st.textContent = `
  #demo-cap{position:fixed;left:50%;bottom:18px;transform:translateX(-50%);max-width:1180px;
    background:rgba(0,0,0,.82);color:#fff;font:500 21px/1.35 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;
    padding:9px 18px;border-radius:8px;z-index:100000;text-align:center;display:none}
  #demo-card{position:fixed;inset:0;z-index:99999;display:none;align-items:center;justify-content:center;
    background:#fafafa;color:#111;font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif}
  #demo-card .in{max-width:1100px;padding:0 40px}
  #demo-card h1{font-size:46px;margin:0 0 14px 0;font-weight:800;letter-spacing:-.5px}
  #demo-card h2{font-size:24px;margin:0 0 26px 0;font-weight:500;color:#444}
  #demo-card p{font-size:20px;color:#333;margin:6px 0}
  #demo-card ul{font-size:21px;color:#222;line-height:1.55;margin:10px 0 0 0;padding-left:26px}
  #demo-term{position:fixed;inset:0;z-index:99999;display:none;align-items:center;justify-content:center;background:#e9e9e9}
  #demo-term .win{width:1160px;background:#161616;border-radius:10px;box-shadow:0 10px 40px rgba(0,0,0,.25);overflow:hidden}
  #demo-term .bar{background:#2c2c2c;color:#bbb;font:13px -apple-system,Helvetica,Arial,sans-serif;padding:7px 14px}
  #demo-term pre{margin:0;padding:18px 22px;color:#e8e8e8;font:15.5px/1.5 Menlo,Consolas,monospace;white-space:pre-wrap;min-height:330px}
  #demo-term .cmd{color:#fff;font-weight:700}
  #demo-term .dim{color:#9a9a9a}
  .demo-hl{outline:3px solid #111 !important;outline-offset:3px;border-radius:8px;transition:outline .2s}
  `;
  document.head.appendChild(st);
  const cap = document.createElement('div'); cap.id = 'demo-cap'; document.body.appendChild(cap);
  const card = document.createElement('div'); card.id = 'demo-card'; card.innerHTML = '<div class="in"></div>'; document.body.appendChild(card);
  const term = document.createElement('div'); term.id = 'demo-term';
  term.innerHTML = '<div class="win"><div class="bar">Terminal — crisis-triage-mm/code</div><pre></pre></div>';
  document.body.appendChild(term);
  window.__timers = []; window.__tt = [];
  window.__demo = {
    caps(chunks, delays){ window.__timers.forEach(clearTimeout); window.__timers = [];
      chunks.forEach((c,i)=>window.__timers.push(setTimeout(()=>{cap.textContent=c; cap.style.display='block';}, delays[i]))); },
    hideCap(){ window.__timers.forEach(clearTimeout); cap.style.display='none'; },
    card(html){ card.querySelector('.in').innerHTML = html; card.style.display = html ? 'flex' : 'none'; },
    term(lines, stepMs){ window.__tt.forEach(clearTimeout); window.__tt = []; const pre = term.querySelector('pre'); pre.innerHTML=''; term.style.display = lines ? 'flex' : 'none';
      if(!lines) return; lines.forEach((l,i)=>window.__tt.push(setTimeout(()=>{pre.innerHTML += l + '\n';}, i*stepMs))); },
    hl(sel, on){ const e = document.querySelector(sel); if (e) e.classList.toggle('demo-hl', on); },
  };
})();
"""


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


# ----------------------------------------------------------------------------- recorder

class Recorder:
    def __init__(self, page, cdp):
        self.page, self.cdp = page, cdp
        self.frames = []          # (t, jpeg bytes)
        cdp.on("Page.screencastFrame", self._on_frame)

    def _on_frame(self, params):
        self.frames.append((time.time(), base64.b64decode(params["data"])))
        try:
            self.cdp.send("Page.screencastFrameAck", {"sessionId": params["sessionId"]})
        except Exception:
            pass

    def start(self):
        self.cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92,
                                               "maxWidth": round(VIEW_W * SCALE),
                                               "maxHeight": round(VIEW_H * SCALE),
                                               "everyNthFrame": 1})

    def stop(self):
        self.cdp.send("Page.stopScreencast")

    def tick(self, seconds):
        """Waits while keeping the page repainting, so static scenes still yield frames."""
        end = time.time() + seconds
        while time.time() < end:
            self.page.wait_for_timeout(min(250, max(10, int(1000 * (end - time.time())))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default=".", help="the repository's code/ folder")
    ap.add_argument("--features", default="features")
    ap.add_argument("--root", required=True, help="CrisisMMD_v2.0 folder (images)")
    ap.add_argument("--out", default="demo_video")
    ap.add_argument("--models", default="models")
    ap.add_argument("--examples", default="demo_examples")
    ap.add_argument("--tts", choices=["say", "elevenlabs", "none"], default="say",
                    help="say = macOS voice; elevenlabs = ElevenLabs API (needs ELEVENLABS_API_KEY)")
    ap.add_argument("--voice", default=None)
    ap.add_argument("--rate", type=int, default=172)
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--channel", default=None, help="e.g. chrome, to use the installed Chrome")
    ap.add_argument("--skip-train", action="store_true", help="reuse saved models and train log")
    a = ap.parse_args()

    code = os.path.abspath(a.code)
    sys.path.insert(0, code)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    audio_dir = os.path.join(out, "audio")
    os.makedirs(audio_dir, exist_ok=True)
    py = sys.executable

    # 1. train + examples (real console output is shown in the video)
    train_log = os.path.join(out, "train_output.txt")
    if a.skip_train and os.path.exists(train_log):
        train_out = open(train_log).read()
    else:
        train_out = run_capture([py, "-m", "src.demo", "train", "--features", a.features,
                                 "--out", a.models], code)
        open(train_log, "w").write(train_out)
    ex_dir = os.path.join(code, a.examples)
    if not os.path.exists(os.path.join(ex_dir, "examples.json")):
        run_capture([py, "-m", "src.demo", "examples", "--features", a.features, "--root", a.root,
                     "--out", a.examples], code)
    examples = json.load(open(os.path.join(ex_dir, "examples.json")))
    if len(examples) < 4:
        raise SystemExit("need 4 examples")

    # 2. real predictions for every scenario
    from PIL import Image
    from src.demo import Predictor, TASKS
    pred = Predictor(os.path.join(code, a.models))
    ex = [dict(e, image_path=os.path.join(ex_dir, e["image"])) for e in examples]
    e1, e2, e3, e4 = ex[:4]
    tr_text = e1.get("text_tr") or ""
    if not tr_text:
        raise SystemExit("example 1 has no Turkish translation (text_tr); rerun extract with --translate all")
    r1 = pred(Image.open(e1["image_path"]), e1["text"])
    r2 = pred(Image.open(e1["image_path"]), tr_text)
    r3 = pred(None, e3["text"])
    r4 = pred(Image.open(e4["image_path"]), "")
    cli_text = e2["text"]
    cli_out = run_capture([py, "-m", "src.demo", "predict", "--models", a.models,
                           "--image", os.path.relpath(e2["image_path"], code), "--text", cli_text], code)
    cli_summary = [ln for ln in cli_out.splitlines() if ln and not ln.startswith(("{", " ", "}"))][:3]
    json.dump({"scenario1": r1, "scenario2_tr": r2, "scenario3_text_only": r3,
               "scenario4_image_only": r4, "examples": examples},
              open(os.path.join(out, "predictions.json"), "w"), indent=1, ensure_ascii=False)

    ev = {"mexico_earthquake": "the 2017 Mexico earthquake",
          "iraq_iran_earthquake": "the 2017 Iran-Iraq earthquake"}
    from src.demo import load_scores
    scores = load_scores(os.path.join(code, a.models))
    f1 = {t: 100 * scores[t]["both"]["f1_macro"] for t in TASKS}

    train_lines = [ln for ln in train_out.splitlines() if ln.strip()]

    # 3. the script: (key, narration, kind)
    segs = [
        ("title", "This is a short demo of my YZM 5110 Project 2: a triage tool for social media "
                  "posts after an earthquake. It reads a tweet, its photo, or both, and answers three "
                  "questions that response teams ask."),
        ("tasks", "First, is the post useful for responders? Second, what kind of help does it concern? "
                  "And third, how severe is the damage? The models were trained on the CrisisMMD dataset."),
        ("train", "Using it takes two commands. The first one trains the three small fusion models on "
                  "features that were already extracted with frozen CLIP and multilingual text encoders. "
                  "It runs on a laptop CPU and prints the test scores: macro F1 of "
                  f"{f1['informative']:.0f}, {f1['humanitarian']:.0f} and {f1['damage']:.0f} on the three tasks."),
        ("app", "The second command starts the web app. On the left, you give a photo and the tweet text. "
                "Either one can be left empty. On the right, you get one card per question."),
        ("s1_do", f"Here is a post from {ev.get(e1['event'], 'an earthquake')}, taken from the test split, "
                  "so the model never saw it during training. I upload the photo, paste the tweet, "
                  "and press Classify."),
        ("s1_res", describe(r1)),
        ("s2_do", "The same post in Turkish. The text encoder is multilingual, so the same model takes "
                  "a Turkish tweet without any change. Here I use the machine translation from the project."),
        ("s2_res", describe(r2, lead="With the Turkish tweet: ")),
        ("s3_do", "Many posts have no photo, or the photo fails to load. I clear the form and give "
                  "only a tweet. The model was trained with modality dropout, so it can still answer."),
        ("s3_res", describe(r3, both_inputs=False, lead="With the tweet alone: ")),
        ("s4_do", "The other way round: a photo with no text at all."),
        ("s4_res", describe(r4, both_inputs=False, lead="With the image alone: ")),
        ("cli", "For many posts at once, the same models run from the command line. "
                "The predict command prints the three answers and the full probabilities as JSON, "
                "so it can sit inside a larger pipeline."),
        ("end", "To sum up: one tool, three triage answers, English or Turkish text, and it still works "
                "when a modality is missing. It is a first sorting aid and does not replace human judgement. "
                f"The code and the report are on GitHub. Thank you."),
    ]

    # 4. narration audio
    tts = a.tts
    if tts == "say" and not shutil.which("say"):
        raise SystemExit("`say` not found (macOS only); use --tts none for a silent test")
    voice = pick_voice(a.voice) if tts == "say" else (a.voice or EL_VOICE) if tts == "elevenlabs" else None
    print("voice:", voice, flush=True)
    if tts == "elevenlabs":
        print(f"ElevenLabs: about {sum(len(t) for _, t in segs)} characters", flush=True)
    clips = {}
    for key, text in segs:
        wav = os.path.join(audio_dir, f"{key}.wav")
        clips[key] = (text, wav, speak(text, wav, tts, voice, a.rate))

    # 5. start the app
    app = subprocess.Popen([py, "-m", "src.demo", "app", "--models", a.models,
                            "--port", str(a.port)], cwd=code,
                           stdout=open(os.path.join(out, "app.log"), "w"), stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{a.port}/"
    for _ in range(240):
        try:
            urllib.request.urlopen(url, timeout=2)
            break
        except Exception:
            if app.poll() is not None:
                raise SystemExit("app exited; see app.log")
            time.sleep(1)
    else:
        raise SystemExit("app did not start")

    from playwright.sync_api import sync_playwright
    marks = []   # (key, t_start, text, dur)
    with sync_playwright() as p:
        kw = {"channel": a.channel} if a.channel else {}
        browser = p.chromium.launch(headless=True, **kw)
        ctx = browser.new_context(viewport={"width": VIEW_W, "height": VIEW_H},
                                  device_scale_factor=SCALE, color_scheme="light")
        page = ctx.new_page()
        page.goto(url, wait_until="networkidle")
        page.wait_for_selector("#btn-go")
        page.evaluate(OVERLAY_JS)
        cdp = ctx.new_cdp_session(page)
        rec = Recorder(page, cdp)

        def J(fn, *args):
            page.evaluate(f"(a) => window.__demo.{fn}(...a)", list(args))

        def begin(key):
            text, _, dur = clips[key]
            chunks = split_caption(text)
            w = np.array([len(c) for c in chunks], float)
            delays = (np.concatenate([[0], np.cumsum(w)[:-1]]) / w.sum() * dur * 1000).tolist()
            t0 = time.time()
            J("caps", chunks, delays)
            marks.append((key, t0, text, dur))
            return t0

        def finish(t0, key, pad=0.7):
            rest = clips[key][2] + pad - (time.time() - t0)
            if rest > 0:
                rec.tick(rest)

        def classify():
            before = page.inner_html("#out")
            page.click("#btn-go")
            page.wait_for_function("(b) => { const o = document.querySelector('#out');"
                                   " return o && o.querySelector('#card-damage') && o.innerHTML !== b; }",
                                   arg=before, timeout=60000)

        def clear():
            page.click("#btn-clear")
            page.wait_for_function("!document.querySelector('#out #card-damage')")

        def upload(path):
            page.set_input_files("#in-image input[type=file]", path)
            page.wait_for_selector("#in-image img", timeout=30000)

        def type_text(s, total=3.5):
            page.click("#in-text textarea")
            page.keyboard.type(s, delay=max(8, min(45, int(1000 * total / max(len(s), 1)))))

        rec.start()
        rec.tick(0.4)

        # title card
        J("card", f"<h1>Post-earthquake social media triage</h1><h2>Usage demo · YZM 5110 Multimodal "
                  f"Learning, Project 2</h2><p>Alper Göçen · Yıldız Technical University</p>"
                  f"<p style='color:#666;margin-top:22px'>{REPO_URL}</p>")
        t = begin("title"); finish(t, "title")
        J("card", "<h2 style='margin-bottom:14px'>Three questions for every post</h2><ul>"
                  "<li><b>Informative</b>: is it useful for responders?</li>"
                  "<li><b>Humanitarian</b>: what kind of help does it concern? (5 classes)</li>"
                  "<li><b>Damage</b>: how severe is the damage in the photo? (3 classes)</li></ul>"
                  "<p style='margin-top:22px;color:#555'>Input: photo + tweet text (English or Turkish). "
                  "Either may be missing.</p>")
        t = begin("tasks"); finish(t, "tasks")
        J("card", "")

        # terminal: train
        tl = ['<span class="cmd">$ python -m src.demo train --features features --out models</span>']
        tl += [esc(ln) for ln in train_lines]
        tl += ['', '<span class="cmd">$ python -m src.demo app --models models</span>',
               '<span class="dim">* Running on local URL:  http://127.0.0.1:7860</span>']
        J("term", tl, 700)
        t = begin("train"); finish(t, "train", pad=1.0)
        J("term", None, 0)

        # app tour
        t = begin("app")
        rec.tick(1.2); J("hl", "#in-image", True); rec.tick(1.6); J("hl", "#in-image", False)
        J("hl", "#in-text", True); rec.tick(1.4); J("hl", "#in-text", False)
        J("hl", "#out", True); rec.tick(1.6); J("hl", "#out", False)
        finish(t, "app")

        # scenario 1: image + English tweet
        t = begin("s1_do")
        rec.tick(1.5); upload(e1["image_path"]); rec.tick(0.6); type_text(e1["text"])
        rec.tick(0.4); finish(t, "s1_do", pad=0.0); classify()
        t = begin("s1_res"); finish(t, "s1_res", pad=1.0)

        # scenario 2: Turkish
        t = begin("s2_do")
        rec.tick(0.8); page.fill("#in-text textarea", ""); type_text(tr_text)
        finish(t, "s2_do", pad=0.0); classify()
        t = begin("s2_res"); finish(t, "s2_res", pad=1.0)

        # scenario 3: tweet only
        t = begin("s3_do")
        rec.tick(2.0); clear(); rec.tick(0.8); type_text(e3["text"])
        finish(t, "s3_do", pad=0.0); classify()
        t = begin("s3_res"); finish(t, "s3_res", pad=1.0)

        # scenario 4: image only
        t = begin("s4_do")
        clear(); rec.tick(0.6); upload(e4["image_path"])
        finish(t, "s4_do", pad=0.0); classify()
        t = begin("s4_res"); finish(t, "s4_res", pad=1.0)

        # CLI predict
        cl = [f'<span class="cmd">$ python -m src.demo predict --models models \\\n'
              f'    --image {esc(os.path.relpath(e2["image_path"], code))} \\\n'
              f'    --text "{esc(cli_text)}"</span>', '']
        cl += [esc(ln) for ln in cli_summary]
        cl += ['<span class="dim">{ "informative": { "both": { ... }, "image_only": { ... }, '
               '"text_only": { ... } }, ... }</span>']
        J("term", cl, 600)
        t = begin("cli"); finish(t, "cli", pad=1.0)
        J("term", None, 0)

        # end card
        J("card", "<h1 style='font-size:38px'>Summary</h1><ul>"
                  "<li>One photo and/or tweet in, three triage answers out</li>"
                  "<li>English or Turkish text, same model</li>"
                  "<li>Still answers when the photo or the text is missing</li>"
                  "<li>A first sorting aid, not a replacement for human judgement</li></ul>"
                  f"<p style='margin-top:26px'>Code, report and experiment log: <b>{REPO_URL}</b></p>")
        t = begin("end"); finish(t, "end", pad=1.5)
        J("hideCap")
        rec.tick(0.5)
        rec.stop()
        rec.tick(0.3)
        frames = list(rec.frames)
        browser.close()
    app.terminate()

    # 6. assemble
    if not frames:
        raise SystemExit("no frames captured")
    t_base = frames[0][0]
    fdir = os.path.join(out, "frames")
    shutil.rmtree(fdir, ignore_errors=True)
    os.makedirs(fdir)
    lst = []
    for i, (tf, data) in enumerate(frames):
        fn = os.path.join(fdir, f"f{i:06d}.jpg")
        open(fn, "wb").write(data)
        dur = (frames[i + 1][0] - tf) if i + 1 < len(frames) else 1.0
        lst.append(f"file '{fn}'\nduration {max(dur, 0.001):.4f}")
    lst.append(f"file '{os.path.join(fdir, f'f{len(frames) - 1:06d}.jpg')}'")
    open(os.path.join(out, "frames.txt"), "w").write("\n".join(lst) + "\n")
    total = frames[-1][0] - t_base + 1.0

    mix = np.zeros(int(SR * (total + 1)), np.float32)
    srt = []
    for n, (key, t0, text, dur) in enumerate(marks, 1):
        with wave.open(clips[key][1]) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        s = int(SR * (t0 - t_base))
        mix[s:s + len(x)] += x[:len(mix) - s]
        chunks = split_caption(text)
        wts = np.array([len(c) for c in chunks], float)
        starts = np.concatenate([[0], np.cumsum(wts)]) / wts.sum() * dur
        for c, a0, a1 in zip(chunks, starts[:-1], starts[1:]):
            srt.append((t0 - t_base + a0, t0 - t_base + a1, c))
    peak = np.abs(mix).max()
    if peak > 0:
        mix *= 0.9 / peak
    wav_path = os.path.join(out, "narration.wav")
    with wave.open(wav_path, "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes((mix * 32767).astype(np.int16).tobytes())

    def ts(x):
        h, m = int(x // 3600), int(x % 3600 // 60)
        return f"{h:02d}:{m:02d}:{x % 60:06.3f}".replace(".", ",")
    with open(os.path.join(out, "triage_demo.srt"), "w") as fh:
        for i, (a0, a1, c) in enumerate(srt, 1):
            fh.write(f"{i}\n{ts(a0)} --> {ts(a1)}\n{c}\n\n")

    mp4 = os.path.join(out, "triage_demo.mp4")
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                    "-i", os.path.join(out, "frames.txt"), "-i", wav_path,
                    "-vf", "fps=30,scale=1920:1080:flags=lanczos,format=yuv420p",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-movflags", "+faststart",
                    "-c:a", "aac", "-b:a", "160k", "-shortest", mp4], check=True)
    shutil.rmtree(fdir)
    os.remove(os.path.join(out, "frames.txt"))
    print(f"done: {mp4}  ({total:.1f} s, {len(frames)} frames)")


if __name__ == "__main__":
    main()

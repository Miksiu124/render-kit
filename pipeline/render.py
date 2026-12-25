#!/usr/bin/env python3
"""Render one faceless YouTube episode from episode.json.

Usage:
  python render.py EPISODE_DIR OUT_DIR [--fake-tts] [--offline]

EPISODE_DIR holds episode.json (schema: see ../README.md). OUT_DIR gets:
  video.mp4, thumbnail.png, captions.srt, description.txt, credits.json, review/ (contact sheet frames)

Steps: fetch public-domain/CC images from Wikimedia Commons (licence checked and credited),
synthesize narration with Chatterbox Multilingual (MIT), draw slow camera moves + captions frame
by frame with Pillow, pipe to ffmpeg, mix a quiet synthesized music bed, loudness-normalize.
"""
import argparse
import hashlib
import html
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
FONTS = HERE / "fonts"
FPS = 30
SR = 24000
UA = "FacelessDocPipeline/1.0 (educational video renderer; contact via repository owner)"
OK_LICENCE = re.compile(r"(public domain|^pd|cc0|cc[ -]by(?![ -]nc)(?![ -]nd))", re.I)
BAD_LICENCE = re.compile(r"(\bnc\b|\bnd\b|non-?commercial|no ?deriv|fair use|copyrighted)", re.I)


# ---------------------------------------------------------------- helpers
def font(size, weight="Bold"):
    f = ImageFont.truetype(str(FONTS / "Montserrat-VF.ttf"), size)
    try:
        f.set_variation_by_name(weight)
    except Exception:
        pass
    return f


def display_font(size):
    return ImageFont.truetype(str(FONTS / "BebasNeue-Regular.ttf"), size)


def strip_html(s):
    s = re.sub(r"<[^>]+>", "", s or "")
    return html.unescape(re.sub(r"\s+", " ", s)).strip()


def line_parts(line):
    """A narration line is either 'text' or {"t": caption text, "s": spoken text}."""
    if isinstance(line, str):
        return line, line
    return line["t"], line.get("s", line["t"])


# ---------------------------------------------------------------- images
def _get(url, params=None, tries=6):
    """GET with backoff on 429/5xx (Commons throttles shared CI runners)."""
    import requests, time
    for k in range(tries):
        r = requests.get(url, params=params, headers={"User-Agent": UA}, timeout=120)
        if r.status_code == 429 or r.status_code >= 500:
            wait = int(r.headers.get("Retry-After", 0) or 0) or 15 * (k + 1)
            print(f"  {r.status_code} from {url.split('/')[2]}, waiting {min(wait, 120)}s", flush=True)
            time.sleep(min(wait, 120)); continue
        r.raise_for_status(); return r
    raise RuntimeError(f"Could not fetch {url} (rate limited)")


def fetch_commons(title, dest, offline=False):
    """Download a Commons file (scaled) and return its credit record. Refuses non-free licences.
    A file cache shared between runs (env COMMONS_CACHE, kept on the yt-out branch) avoids re-downloading."""
    import hashlib, shutil
    cache = Path(os.environ["COMMONS_CACHE"]) if os.environ.get("COMMONS_CACHE") else None
    key = hashlib.sha1(title.encode()).hexdigest()[:16]
    if cache and (cache / f"{key}.jpg").exists() and (cache / f"{key}.json").exists():
        shutil.copy(cache / f"{key}.jpg", dest)
        return json.loads((cache / f"{key}.json").read_text(encoding="utf-8"))
    rec = _fetch_commons(title, dest, offline)
    if cache and not offline:
        cache.mkdir(parents=True, exist_ok=True)
        shutil.copy(dest, cache / f"{key}.jpg")
        (cache / f"{key}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    return rec


def _fetch_commons(title, dest, offline=False):
    import requests

    if offline:
        img = Image.new("RGB", (1600, 1000), (60, 55, 50))
        d = ImageDraw.Draw(img)
        d.text((40, 40), title, font=font(40), fill=(230, 220, 200))
        img.save(dest)
        return {"file": title, "licence": "offline-placeholder", "artist": "-", "url": ""}
    r = _get("https://commons.wikimedia.org/w/api.php", params={
        "action": "query", "format": "json", "titles": title, "prop": "imageinfo",
        "iiprop": "url|extmetadata|size", "iiurlwidth": 1920, "redirects": 1})
    page = next(iter(r.json()["query"]["pages"].values()))
    if "imageinfo" not in page:
        raise RuntimeError(f"Commons file not found: {title}")
    ii = page["imageinfo"][0]
    meta = ii.get("extmetadata", {})
    lic = strip_html(meta.get("LicenseShortName", {}).get("value", ""))
    artist = strip_html(meta.get("Artist", {}).get("value", "")) or "unknown"
    artist = re.sub(r"^(.{4,}?)\1+$", r"\1", artist.strip())  # Commons sometimes repeats the name ("XX")
    if not OK_LICENCE.search(lic) or BAD_LICENCE.search(lic):
        raise RuntimeError(f"Refusing {title}: licence '{lic}' is not public domain / CC0 / CC BY(-SA)")
    url = ii.get("thumburl") or ii["url"]
    if ii.get("width", 0) <= 1920:
        # Small original: originals and odd thumbnail widths get rate-limited (429), so ask for the
        # largest standard thumbnail step below the original width (these are pre-cached by Wikimedia).
        steps = [w for w in (1280, 960, 500, 330, 250) if w < ii["width"]]
        if steps:
            r2 = _get("https://commons.wikimedia.org/w/api.php", params={
                "action": "query", "format": "json", "titles": title, "prop": "imageinfo", "iiprop": "url",
                "iiurlwidth": steps[0], "redirects": 1})
            url = next(iter(r2.json()["query"]["pages"].values()))["imageinfo"][0].get("thumburl", url)
    import time
    for attempt in range(7):
        time.sleep(1.5)
        img = requests.get(url, headers={"User-Agent": UA}, timeout=120)
        if img.status_code == 429 or img.status_code >= 500:
            wait = int(img.headers.get("Retry-After", 0) or 0) or 10 * (attempt + 1)
            print(f"  {img.status_code} on {title}, waiting {wait}s", flush=True)
            time.sleep(min(wait, 120))
            continue
        img.raise_for_status()
        break
    else:
        raise RuntimeError(f"Could not download {title} (rate limited)")
    dest.write_bytes(img.content)
    return {"file": title, "licence": lic, "artist": artist[:120], "url": ii.get("descriptionurl", "")}


def prepare_plate(src, W, H, margin=1.18, focus=(0.5, 0.5), mode="cover"):
    """Return an RGB image of size (W*margin, H*margin) to move the camera over.
    cover: crop to fill. contain: whole picture on a blurred, darkened copy of itself."""
    im = Image.open(src).convert("RGB")
    PW, PH = int(W * margin), int(H * margin)
    ar_t, ar_s = PW / PH, im.width / im.height
    if mode == "auto":
        mode = "cover" if 0.75 * ar_t < ar_s < 1.4 * ar_t else "contain"
    if mode == "cover":
        if ar_s > ar_t:  # too wide
            nh = PH; nw = round(im.width * PH / im.height)
        else:
            nw = PW; nh = round(im.height * PW / im.width)
        im = im.resize((nw, nh), Image.LANCZOS)
        x = int((nw - PW) * focus[0]); y = int((nh - PH) * focus[1])
        return im.crop((x, y, x + PW, y + PH))
    bg = im.copy()
    if ar_s > ar_t:
        bw = round(bg.width * PH / bg.height); bg = bg.resize((max(bw, PW), PH))
    else:
        bh = round(bg.height * PW / bg.width); bg = bg.resize((PW, max(bh, PH)))
    bg = bg.crop((0, 0, PW, PH)).filter(ImageFilter.GaussianBlur(40))
    bg = Image.eval(bg, lambda v: int(v * 0.45))
    s = min(PW / im.width, PH / im.height) * 0.94
    fg = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    bg.paste(fg, ((PW - fg.width) // 2, (PH - fg.height) // 2))
    bg.info["contain"] = True  # picture sits inside a blurred frame: close-ups stay on the picture
    return bg


def card_plate(card, W, H, margin=1.18):
    """Text card for chapter titles, dates, quotes. card = {"title":..., "kicker":..., "sub":...}"""
    PW, PH = int(W * margin), int(H * margin)
    img = Image.new("RGB", (PW, PH), (18, 17, 16))
    # subtle paper-like grain + vignette
    rng = np.random.default_rng(len(card.get("title", "")))
    grain = (rng.normal(0, 7, (PH, PW))).clip(-20, 20)
    yy, xx = np.mgrid[0:PH, 0:PW]
    vig = 1 - 0.55 * (((xx - PW / 2) / (PW / 2)) ** 2 + ((yy - PH / 2) / (PH / 2)) ** 2)
    base = np.array(img, dtype=np.float32)
    base += grain[..., None]
    base[..., 0] += 22 * vig; base[..., 1] += 18 * vig; base[..., 2] += 12 * vig
    img = Image.fromarray(base.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    cx, cy = PW // 2, PH // 2
    big = display_font(int(H * (0.16 if W > H else 0.085)))
    title = card.get("title", "")
    lines = wrap(title, big, PW * 0.8, d)
    total = len(lines) * big.size * 1.0
    y = cy - total / 2
    if card.get("kicker"):
        k = font(int(H * (0.032 if W > H else 0.02)), "SemiBold")
        kw = d.textlength(card["kicker"].upper(), font=k)
        d.text((cx - kw / 2, y - k.size * 2.2), card["kicker"].upper(), font=k, fill=(214, 168, 92))
    for ln in lines:
        w = d.textlength(ln, font=big)
        d.text((cx - w / 2, y), ln, font=big, fill=(240, 232, 216))
        y += big.size * 1.0
    if card.get("sub"):
        s = font(int(H * (0.034 if W > H else 0.022)), "Medium")
        for ln in wrap(card["sub"], s, PW * 0.7, d):
            w = d.textlength(ln, font=s)
            d.text((cx - w / 2, y + s.size * 0.8), ln, font=s, fill=(200, 190, 175))
            y += s.size * 1.35
    return img


def ai_credit(ep, sc):
    """On-screen and description label for a generated illustration."""
    lab = sc.get("ai_label") or ep.get("ai_label") or (
        "Ilustracja AI (Gemini), poglądowa" if ep.get("lang", "pl") == "pl" else "AI illustration (Gemini), not a period image")
    return {"file": "", "licence": "", "artist": lab, "url": "", "ai": True}


def card_layers(card, W, H, bg=None, margin=1.18):
    """Text card split in two: a background plate the camera moves over (a blurred, darkened picture from a
    neighbouring scene, or the plain paper card) and screen-space text layers that animate in on their own.
    Returns (plate, [(rgb, alpha) for kicker+rule, title+sub])."""
    if bg is not None:
        im = prepare_plate(bg, W, H, margin, mode="cover")
        small = im.resize((im.width // 4, im.height // 4), Image.BILINEAR).filter(ImageFilter.GaussianBlur(int(W * 0.004)))
        arr = np.asarray(small.resize(im.size, Image.BILINEAR), np.float32)
        gray = arr.mean(2, keepdims=True)
        arr = (gray * 0.55 + arr * 0.45) * 0.36 + np.array([12, 9, 6], np.float32)
        plate = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    else:
        plate = card_plate({"title": ""}, W, H, margin)
    vertical = H > W
    layers = [Image.new("RGBA", (W, H), (0, 0, 0, 0)) for _ in range(2)]
    dk, dt = ImageDraw.Draw(layers[0]), ImageDraw.Draw(layers[1])
    cx, cy = W // 2, H // 2
    big = display_font(int(H * (0.14 if not vertical else 0.075)))
    lines = wrap(card.get("title", ""), big, W * 0.8, dt)
    y = cy - len(lines) * big.size / 2
    accent = (214, 168, 92)
    if card.get("kicker"):
        k = font(int(H * (0.03 if not vertical else 0.019)), "SemiBold")
        kt = card["kicker"].upper()
        kw = dk.textlength(kt, font=k)
        ky = y - k.size * 2.6
        dk.text((cx - kw / 2, ky), kt, font=k, fill=accent, stroke_width=2, stroke_fill=(0, 0, 0, 160))
        rw = max(kw * 0.35, W * 0.05)
        dk.rectangle((cx - rw / 2, ky + k.size * 1.55, cx + rw / 2, ky + k.size * 1.55 + max(2, H // 400)), fill=accent)
    for ln in lines:
        w = dt.textlength(ln, font=big)
        dt.text((cx - w / 2, y), ln, font=big, fill=(244, 236, 220), stroke_width=max(2, big.size // 40),
                stroke_fill=(0, 0, 0, 170))
        y += big.size
    if card.get("sub"):
        sf = font(int(H * (0.032 if not vertical else 0.021)), "Medium")
        for ln in wrap(card["sub"], sf, W * 0.7, dt):
            w = dt.textlength(ln, font=sf)
            dt.text((cx - w / 2, y + sf.size * 0.8), ln, font=sf, fill=(214, 204, 188), stroke_width=2,
                    stroke_fill=(0, 0, 0, 160))
            y += sf.size * 1.35
    return plate, [(l.convert("RGB"), l.getchannel("A")) for l in layers]


def wrap(text, f, maxw, d):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) <= maxw or not cur:
            cur = t
        else:
            lines.append(cur); cur = w
    if cur:
        lines.append(cur)
    return lines


# ---------------------------------------------------------------- TTS
class Voice:
    model = asr = None  # loaded once and shared by every voice: a runner has no memory for several copies

    def __init__(self, ep, cache, fake=False):
        self.fake, self.cache = fake, cache
        v = ep.get("voice", {})
        self.lang = ep.get("lang", "pl")
        self.ref = v.get("ref")
        self.provider = v.get("provider", "chatterbox")
        if self.provider == "elevenlabs":
            # voice_id is required; model and settings are optional. The API key comes from ELEVENLABS_API_KEY.
            self.ref = v.get("voice_id") or self._eleven_voice(v["voice_name"])
            self.el = {"model_id": v.get("model", "eleven_multilingual_v2"),
                       "voice_settings": {"stability": v.get("stability", 0.5),
                                          "similarity_boost": v.get("similarity", 0.75),
                                          "style": v.get("style", 0.0), "use_speaker_boost": True,
                                          "speed": v.get("speed", 1.0)}}
        self.kw = {"exaggeration": v.get("exaggeration", 0.5), "cfg_weight": v.get("cfg_weight", 0.5),
                   "temperature": v.get("temperature", 0.8)}
        self.report = []

    def _wer(self, wav, text):
        """Word error rate of a speech-to-text pass against the intended text (0 = perfect)."""
        if self.asr is None:
            from faster_whisper import WhisperModel
            Voice.asr = WhisperModel("small", device="cpu", compute_type="int8")
        from scipy.signal import resample_poly
        text = re.sub(r"\[[^\]]*\]", " ", text)  # audio tags ([shouts], [laughs]) are not spoken words
        segs, _ = self.asr.transcribe(resample_poly(wav, 2, 3).astype(np.float32), language=self.lang, beam_size=1, vad_filter=False)
        hyp = norm_words(" ".join(s.text for s in segs))
        ref = norm_words(text)
        return edit_distance(ref, hyp) / max(1, len(ref)), " ".join(hyp)

    @staticmethod
    def _eleven_voice(name):
        """Look up a voice id by name among the account's voices; also log the plan's character balance."""
        import os
        import requests
        h = {"xi-api-key": os.environ["ELEVENLABS_API_KEY"]}
        try:
            sub = requests.get("https://api.elevenlabs.io/v1/user/subscription", headers=h, timeout=30).json()
            print(f"elevenlabs plan {sub.get('tier')}: {sub.get('character_count')}/{sub.get('character_limit')} characters used",
                  flush=True)
        except Exception as e:
            print(f"elevenlabs subscription lookup failed: {e}", flush=True)
        r = requests.get("https://api.elevenlabs.io/v2/voices", params={"search": name, "page_size": 100}, headers=h, timeout=30)
        r.raise_for_status()
        voices = r.json().get("voices", [])
        print("elevenlabs voices: " + "; ".join(f"{x['name']} = {x['voice_id']}" for x in voices), flush=True)
        hit = [x for x in voices if x["name"].lower().startswith(name.lower())]
        if hit:
            return hit[0]["voice_id"]
        # not in the account yet: find it in the shared Voice Library and add it
        r = requests.get("https://api.elevenlabs.io/v1/shared-voices", params={"search": name, "page_size": 30},
                         headers=h, timeout=30)
        r.raise_for_status()
        shared = r.json().get("voices", [])
        print("elevenlabs library: " + "; ".join(
            f"{x.get('name')} [{x.get('language')}/{x.get('accent')}, {x.get('cloned_by_count')} uses] = {x.get('voice_id')}"
            for x in shared[:15]), flush=True)
        hit = [x for x in shared if (x.get("name") or "").lower().startswith(name.lower())]
        if not hit:
            raise RuntimeError(f"no ElevenLabs voice named {name!r} in the account or the library")
        best = max(hit, key=lambda x: x.get("cloned_by_count") or 0)
        a = requests.post(f"https://api.elevenlabs.io/v1/voices/add/{best['public_owner_id']}/{best['voice_id']}",
                          json={"new_name": best["name"]}, headers=h, timeout=30)
        print(f"elevenlabs add {best['name']}: {a.status_code} {a.text[:200]}", flush=True)
        a.raise_for_status()
        return a.json().get("voice_id", best["voice_id"])

    def _eleven(self, text, seed=0):
        """One ElevenLabs take as float32 mono at SR (raw 16-bit PCM requested at the same rate)."""
        import os
        import time
        import requests
        body = dict(self.el, text=text, seed=seed)
        for k in range(5):
            r = requests.post(f"https://api.elevenlabs.io/v1/text-to-speech/{self.ref}",
                              params={"output_format": f"pcm_{SR}"}, json=body, timeout=120,
                              headers={"xi-api-key": os.environ["ELEVENLABS_API_KEY"]})
            if r.status_code in (429, 500, 502, 503) and k < 4:
                time.sleep(5 * (k + 1)); continue
            if r.status_code != 200:
                raise RuntimeError(f"ElevenLabs {r.status_code}: {r.text[:300]}")
            break
        wav = np.frombuffer(r.content, dtype="<i2").astype(np.float32) / 32768.0
        return trim_silence(wav)

    def _load(self):
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        try:
            Voice.model = ChatterboxMultilingualTTS.from_pretrained(device="cpu", t3_model="v3")
        except TypeError:
            Voice.model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")

    def say(self, text):
        extra = [self.el] if self.provider == "elevenlabs" else []
        key = hashlib.sha1(json.dumps([text, self.lang, self.ref, self.kw] + extra).encode()).hexdigest()[:16]
        p = self.cache / f"{key}.npy"
        if p.exists():
            side = p.with_suffix(".json")  # QA record written by a tts_shard.py job
            if side.exists():
                self.report.append(json.loads(side.read_text(encoding="utf-8")))
            return np.load(p)
        if self.fake:
            n = int(SR * (0.35 + 0.062 * len(text)))
            t = np.arange(n) / SR
            wav = (0.15 * np.sin(2 * np.pi * 180 * t) * (np.sin(2 * np.pi * 3 * t) > 0)).astype(np.float32)
        elif self.provider == "elevenlabs":
            best = None
            for attempt in range(2):  # each take costs credits: retry only a clearly bad take
                wav = self._eleven(text, seed=int(key[:8], 16) % 100000 + attempt * 7919)
                try:
                    w, heard = self._wer(wav, text)
                except Exception as e:
                    w, heard = 0.0, f"asr unavailable: {e}"
                if best is None or w < best[0]:
                    best = (w, wav, heard, attempt)
                if w <= 0.3:
                    break
            w, wav, heard, attempt = best
            self.report.append({"text": text, "wer": round(w, 3), "heard": heard, "takes": attempt + 1,
                                "seconds": round(len(wav) / SR, 2)})
            p.with_suffix(".json").write_text(json.dumps(self.report[-1], ensure_ascii=False), encoding="utf-8")
        else:
            import torch
            if self.model is None:
                self._load()
            kw = dict(self.kw)
            if self.ref:
                kw["audio_prompt_path"] = str(HERE / self.ref) if not Path(self.ref).is_absolute() else self.ref
            best = None
            for attempt in range(3):
                torch.manual_seed(int(key[:8], 16) % 100000 + attempt * 7919)
                out = self.model.generate(text, language_id=self.lang, **kw)
                wav = trim_silence(out.squeeze().cpu().numpy().astype(np.float32))
                assert self.model.sr == SR, self.model.sr
                dur_ok = 0.025 * len(text) < len(wav) / SR < 0.16 * len(text) + 1.5
                try:
                    w, heard = self._wer(wav, text)
                except Exception as e:  # ASR missing: accept the take
                    w, heard = 0.0, f"asr unavailable: {e}"
                score = w + (0 if dur_ok else 1)
                if best is None or score < best[0]:
                    best = (score, wav, w, heard, attempt)
                if score <= 0.12:
                    break
            _, wav, w, heard, attempt = best
            self.report.append({"text": text, "wer": round(w, 3), "heard": heard, "takes": attempt + 1,
                                "seconds": round(len(wav) / SR, 2)})
            p.with_suffix(".json").write_text(json.dumps(self.report[-1], ensure_ascii=False), encoding="utf-8")
        np.save(p, wav)
        return wav


def norm_words(s):
    s = s.lower().replace("-", " ")
    return re.sub(r"[^\w\s]", " ", s).split()


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def load_audio(src, cache):
    """Download (if URL) and decode any audio file to mono float32 at SR, trimmed."""
    if not cache.exists():
        import requests
        raw = cache.with_suffix(".src")
        if str(src).startswith("http"):
            r = requests.get(src, timeout=180); r.raise_for_status(); raw.write_bytes(r.content)
        else:
            raw.write_bytes(Path(src).read_bytes())
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-ac", "1", "-ar", str(SR), str(cache)],
                       check=True)
    from scipy.io import wavfile
    sr, w = wavfile.read(cache)
    w = w.astype(np.float32) / (32768.0 if w.dtype == np.int16 else 1.0)
    return trim_silence(w, thr=0.005, pad=0.1)


def trim_silence(w, thr=0.01, pad=0.06):
    idx = np.where(np.abs(w) > thr)[0]
    if len(idx) == 0:
        return w
    a = max(0, idx[0] - int(pad * SR)); b = min(len(w), idx[-1] + int(pad * SR))
    return w[a:b]


# ---------------------------------------------------------------- music bed
def music_bed(seconds, seed=1, mood="dark"):
    """Slow evolving pad: soft detuned sines on a 4-chord loop, low-passed, very quiet."""
    sr = SR
    n = int(seconds * sr) + sr
    t = np.arange(n) / sr
    rng = np.random.default_rng(seed)
    prog = {"dark": [[57, 60, 64], [53, 57, 60], [55, 59, 62], [52, 55, 59]],
            "warm": [[60, 64, 67], [57, 60, 64], [53, 57, 60], [55, 59, 62]]}[mood]
    seg = 8.0
    out = np.zeros(n, dtype=np.float64)
    for i in range(int(seconds // seg) + 2):
        chord = prog[i % len(prog)]
        a, b = int(i * seg * sr), int((i + 1) * seg * sr + 2 * sr)
        b = min(b, n)
        if a >= n:
            break
        tt = t[a:b] - t[a]
        env = np.minimum(1, tt / 2.5) * np.minimum(1, np.maximum(0, (tt[-1] - tt) / 2.5))
        for m in chord + [chord[0] - 12]:
            f = 440 * 2 ** ((m - 69) / 12)
            for det in (-0.12, 0.12):
                out[a:b] += env * np.sin(2 * np.pi * (f + det) * tt + rng.uniform(0, 6.28)) * 0.08
    # gentle low-pass (one-pole) + slow tremolo
    from scipy.signal import lfilter
    alpha = 0.04
    y = lfilter([alpha], [1, alpha - 1], out)
    y *= 0.85 + 0.15 * np.sin(2 * np.pi * 0.05 * t)
    y /= (np.abs(y).max() + 1e-9)
    return y[: int(seconds * sr)].astype(np.float32)


def whoosh(dur=0.8, seed=0, gain=0.035):
    """Filtered-noise swell (rises, peaks at ~60 %, falls): a quiet transition sound, no samples needed."""
    from scipy.signal import lfilter
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    x = rng.normal(0, 1, n)
    lo = lfilter([0.06], [1, -0.94], x)
    lo2 = lfilter([0.06], [1, -0.94], lo)
    band = lo - lo2  # rough band-pass
    tt = np.linspace(0, 1, n)
    env = np.where(tt < 0.6, (tt / 0.6) ** 2, ((1 - tt) / 0.4) ** 1.5)
    y = band * env
    return (y / (np.abs(y).max() + 1e-9) * gain).astype(np.float32)


# ---------------------------------------------------------------- captions
def chunk_caption(text, maxc):
    words, out, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if len(t) <= maxc or not cur:
            cur = t
        else:
            out.append(cur); cur = w
    if cur:
        out.append(cur)
    return out


def caption_image(words, active, W, H, vertical, highlight=None):
    """Burned-in caption. Shorts: big type, the word being spoken in the accent colour."""
    f = font(int(H * (0.042 if not vertical else 0.047)), "Bold" if not vertical else "ExtraBold")
    d0 = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    maxw = W * (0.8 if not vertical else 0.86)
    sp = d0.textlength(" ", font=f)
    lines, cur, cw = [], [], 0
    for i, w in enumerate(words):
        ww = d0.textlength(w, font=f)
        if cur and cw + sp + ww > maxw:
            lines.append(cur); cur, cw = [], 0
        cur.append((i, w, ww)); cw += (sp if len(cur) > 1 else 0) + ww
    if cur:
        lines.append(cur)
    lh = int(f.size * 1.22)
    h = lh * len(lines) + 24
    img = Image.new("RGBA", (W, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for li, ln in enumerate(lines):
        tw = sum(x[2] for x in ln) + sp * (len(ln) - 1)
        x = (W - tw) / 2; y = 12 + li * lh
        for i, w, ww in ln:
            fill = tuple(highlight) if (highlight and i == active) else (255, 255, 255)
            d.text((x, y), w, font=f, fill=fill, stroke_width=max(3, f.size // (11 if not vertical else 8)),
                   stroke_fill=(0, 0, 0))
            x += ww + sp
    return img


def hook_layer(text, W, H, accent):
    """Opening title for Shorts (first ~2.5 s): big display type near the top."""
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    f = display_font(int(H * 0.082))
    lines = wrap(text.upper(), f, W * 0.86, d)
    while len(lines) > 3 and f.size > 60:
        f = display_font(int(f.size * 0.88)); lines = wrap(text.upper(), f, W * 0.86, d)
    y = H * 0.13
    for k, ln in enumerate(lines):
        w = d.textlength(ln, font=f)
        fill = tuple(accent) if k == len(lines) - 1 else (255, 255, 255)
        d.text(((W - w) / 2, y), ln, font=f, fill=fill, stroke_width=9, stroke_fill=(0, 0, 0))
        y += f.size * 0.98
    return img.convert("RGB"), img.getchannel("A")


def fmt_srt(t):
    ms = int(round(t * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


# ---------------------------------------------------------------- main render
def voice_only(ep, work, out, fake=False):
    """Voice every narration line, no pictures. Writes voice.flac (lines back to back), voice.json (per line: text,
    start and length in seconds, words heard with their times inside the line) and qa.json."""
    from scipy.signal import resample_poly
    voice = Voice(ep, work / "tts", fake)
    asr = None
    if not fake:
        from faster_whisper import WhisperModel
        asr = WhisperModel("small", device="cpu", compute_type="int8")
    chunks, rows, pos = [], [], 0
    for si, sc in enumerate(ep["scenes"]):
        for line in sc.get("lines", []):
            shown, spoken = line_parts(line)
            wav = voice.say(spoken)
            words = []
            if asr:
                segs, _ = asr.transcribe(resample_poly(wav, 2, 3).astype(np.float32), language=voice.lang, beam_size=1,
                                         word_timestamps=True)
                words = [[w.word.strip(), round(float(w.start), 3), round(float(w.end), 3)] for s in segs for w in (s.words or [])]
            rows.append({"scene": si, "text": shown, "spoken": spoken, "start": round(pos / SR, 4),
                         "dur": round(len(wav) / SR, 4), "words": words})
            chunks.append(wav); pos += len(wav)
    pcm = (np.clip(np.concatenate(chunks), -1, 1) * 32767).astype("<i2").tobytes()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "-",
                    str(out / "voice.flac")], input=pcm, check=True)
    (out / "voice.json").write_text(json.dumps({"sr": SR, "lines": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    flagged = [r for r in voice.report if r["wer"] > 0.2]
    (out / "qa.json").write_text(json.dumps({"lines": voice.report, "flagged": flagged}, ensure_ascii=False, indent=1),
                                 encoding="utf-8")
    print(f"voice only: {len(rows)} lines, {pos / SR:.1f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode"); ap.add_argument("out")
    ap.add_argument("--fake-tts", action="store_true"); ap.add_argument("--offline", action="store_true")
    ap.add_argument("--max-scenes", type=int, default=0)
    a = ap.parse_args()
    epdir, out = Path(a.episode), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "_work"; (work / "img").mkdir(parents=True, exist_ok=True); (work / "tts").mkdir(exist_ok=True)
    ep = json.loads((epdir / "episode.json").read_text(encoding="utf-8"))
    if ep.get("kind") == "cartoon":  # drawn cartoon Shorts: see cartoon.py
        from cartoon import render_cartoon
        return render_cartoon(ep, epdir, out, fake=a.fake_tts)
    if ep.get("voice_only"):  # narration track + word times for videos that are drawn elsewhere
        return voice_only(ep, work, out, a.fake_tts)
    scenes = ep["scenes"][: a.max_scenes] if a.max_scenes else ep["scenes"]
    vertical = ep.get("format") == "short"
    W, H = (1080, 1920) if vertical else (1920, 1080)

    # 1) images. A scene shows one picture ("image"), several ("images": [...], cut between within the scene),
    # a code-drawn plate (map / choropleth / bars) or a text card (drawn over a blurred neighbouring picture).
    credits, shots_of, srcs, kinds = [], [], [], []
    seen = {}

    def commons(name):
        if name not in seen:
            dest = work / "img" / f"{len(seen):03}.jpg"
            side = work / "img" / f"{dest.stem}.json"
            if dest.exists() and side.exists():
                rec = json.loads(side.read_text())
            else:
                try:
                    rec = fetch_commons(name, dest, a.offline)
                except RuntimeError as e:
                    print(f"WARNING: {e}; skipping this picture", flush=True)
                    return None
                side.write_text(json.dumps(rec))
            seen[name] = (dest, rec); credits.append(rec)
        return seen[name]

    for i, sc in enumerate(scenes):
        names = ([sc["image"]] if isinstance(sc.get("image"), str) else []) + list(sc.get("images", []))
        focus = tuple(sc.get("focus", (0.5, 0.4)))
        shots, first = [], None
        for name in names:
            if name.startswith("File:"):
                got = commons(name)
                if not got:
                    continue
                dest, rec = got
            elif name.startswith("local:"):
                dest, rec = epdir / name[6:], sc.get("credit")
                if rec and rec not in credits:
                    credits.append(rec)
            elif name.startswith("ai:"):  # generated illustration in the episode folder: always labelled
                dest, rec = epdir / name[3:], ai_credit(ep, sc)
                if not dest.exists():
                    print(f"WARNING: missing {name}; skipping this picture", flush=True)
                    continue
                if rec not in credits:
                    credits.append(rec)
            else:
                continue
            first = first or dest
            if sc.get("thumb") and not THUMB_SRC.get("path"):
                THUMB_SRC.update(path=dest, focus=sc.get("thumb_focus", (0.5, 0.25)))
            shots.append((prepare_plate(dest, W, H, focus=focus, mode=sc.get("fit", "auto")), rec))
        if names:
            kinds.append("img")
            if not shots:  # every picture failed: reuse the previous scene's first shot
                shots = [shots_of[-1][0]] if shots_of else [(card_plate({"title": ""}, W, H), None)]
        elif "map" in sc:
            from maps import map_plate
            kinds.append("plate"); shots = [(map_plate(sc["map"], W, H, font, display_font), None)]
        elif "choropleth" in sc:
            from maps import choropleth_plate
            kinds.append("plate"); shots = [(choropleth_plate(sc["choropleth"], W, H, font, display_font), None)]
        elif "bars" in sc:
            from maps import bars_plate
            kinds.append("plate"); shots = [(bars_plate(sc["bars"], W, H, font, display_font), None)]
        else:
            kinds.append("card"); shots = []
        shots_of.append(shots); srcs.append(first)
        print(f"image {i + 1}/{len(scenes)} ready", flush=True)
    ti = ep.get("thumb_image", "")
    for pre in ("ai:", "local:"):
        if ti.startswith(pre) and (epdir / ti[len(pre):]).exists():
            THUMB_SRC.update(path=epdir / ti[len(pre):], focus=ep.get("thumb_focus", (0.5, 0.4)))
    cards = {}
    for i, sc in enumerate(scenes):
        if kinds[i] != "card":
            continue
        bg = None
        card = sc.get("card", {"title": ""})
        if ep.get("card_bg", "image") == "image" and card.get("bg", True) is not False:
            if isinstance(card.get("bg"), str) and card["bg"].startswith("ai:") and (epdir / card["bg"][3:]).exists():
                bg = epdir / card["bg"][3:]
            elif isinstance(card.get("bg"), str) and card["bg"].startswith("File:"):
                got = commons(card["bg"]); bg = got[0] if got else None
            else:
                near = sorted((j for j in range(len(scenes)) if srcs[j]), key=lambda j: (abs(j - i), j < i))
                bg = srcs[near[0]] if near else None
        plate, layers = card_layers(card, W, H, bg)
        shots_of[i] = [(plate, None)]; cards[i] = layers
    plates = [sh[0] for sh in shots_of]  # first shot per scene (thumbnail fallback)

    # 2) narration
    voice = Voice(ep, work / "tts", fake=a.fake_tts)
    GAP, SCENE_GAP, LEAD = 0.32, 0.55, 0.4
    timeline, audio = [], []  # timeline: per scene (start, end, [(cap, start, end)])
    t = LEAD
    audio.append(np.zeros(int(LEAD * SR), np.float32))
    nlines = sum(len(s.get("lines", [])) for s in scenes)
    done = 0
    narr = {}
    if ep.get("voice", {}).get("provider") == "files":
        narr = json.loads((epdir / "narration.json").read_text(encoding="utf-8"))
    for si_, sc in enumerate(scenes):
        s0, caps = t, []
        if str(si_) in narr and sc.get("lines"):
            w = load_audio(narr[str(si_)], work / "tts" / f"scene-{si_:02}.wav")
            parts = [line_parts(x) for x in sc["lines"]]
            texts = [p_[0] for p_ in parts]
            # time each line by its spoken length (digits in captions are read as words)
            tot = sum(len(p_[1]) for p_ in parts); dur = len(w) / SR; c = t
            for x, sp in parts:
                d = dur * len(sp) / tot
                caps.append((x, c, c + d)); c += d
            done += len(texts)
            spoken = " ".join(line_parts(x)[1] for x in sc["lines"])
            try:
                wer, heard = voice._wer(w, spoken)
            except Exception as e:
                wer, heard = 0.0, f"asr unavailable: {e}"
            voice.report.append({"text": spoken, "wer": round(wer, 3), "heard": heard, "takes": 1,
                                 "seconds": round(dur, 2), "scene": si_})
            print(f"narration scene {si_} ({dur:.1f}s, WER {wer:.2f})", flush=True)
            audio.append(w); audio.append(np.zeros(int(GAP * SR), np.float32))
            t += dur + GAP
        for line in ([] if str(si_) in narr else sc.get("lines", [])):
            cap, spoken = line_parts(line)
            w = voice.say(spoken)
            done += 1
            print(f"tts {done}/{nlines} ({len(w) / SR:.1f}s)", flush=True)
            caps.append((cap, t, t + len(w) / SR))
            audio.append(w); audio.append(np.zeros(int(GAP * SR), np.float32))
            t += len(w) / SR + GAP
        hold = sc.get("hold", 0 if sc.get("lines") else 2.5)
        pad = SCENE_GAP + hold
        audio.append(np.zeros(int(pad * SR), np.float32)); t += pad
        timeline.append((s0, t, caps))
    total = t + 1.0
    audio.append(np.zeros(int(1.0 * SR), np.float32))
    voice_track = np.concatenate(audio)
    (out / "qa.json").write_text(json.dumps({
        "lines": voice.report,
        "flagged": [r for r in voice.report if r["wer"] > 0.2],
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    # 3) music + mix
    bed = music_bed(len(voice_track) / SR, seed=len(ep["title"]), mood=ep.get("music", "dark"))
    n = len(voice_track)
    bed = np.pad(bed[:n], (0, max(0, n - len(bed))))
    env = np.convolve((np.abs(voice_track) > 0.02).astype(np.float32), np.ones(int(0.4 * SR)) / (0.4 * SR), "same")
    duck = 1 - 0.45 * np.clip(env * 3, 0, 1)
    mix = voice_track + bed * 0.07 * duck
    if ep.get("sfx", True):  # soft air whoosh under each scene change
        for k_ in range(1, len(timeline)):
            wv = whoosh(seed=k_)
            st = int((timeline[k_][0] - 0.45) * SR)
            if 0 <= st and st + len(wv) <= len(mix):
                mix[st:st + len(wv)] += wv
    fade = int(2 * SR); mix[-fade:] *= np.linspace(1, 0, fade)
    from scipy.io import wavfile
    wavfile.write(work / "mix.wav", SR, (np.clip(mix, -1, 1) * 32767).astype(np.int16))

    # 4) captions: chunks for the .srt; on screen each word lights up as it is spoken (time split by word length)
    maxc = 18 if vertical else 42
    cap_events, srt = [], []  # (start, end, words, word_starts)
    for _, _, caps in timeline:
        for cap, c0, c1 in caps:
            words = cap.split()
            if not words:
                continue
            wts = [len(w) + 2 for w in words]
            starts, acc = [], 0
            for wt in wts:
                starts.append(c0 + (c1 - c0) * acc / sum(wts)); acc += wt
            chunks = chunk_caption(cap, maxc)
            wi = 0
            for ch in chunks:
                n = len(ch.split())
                end = starts[wi + n] if wi + n < len(words) else c1
                cap_events.append((starts[wi], end, words[wi:wi + n], starts[wi:wi + n]))
                wi += n
    for k, (c0, c1, ws, _) in enumerate(cap_events):
        srt.append(f"{k + 1}\n{fmt_srt(c0)} --> {fmt_srt(c1)}\n{' '.join(ws)}\n")
    (out / "captions.srt").write_text("\n".join(srt), encoding="utf-8")

    # 5) frames -> ffmpeg
    nframes = int(total * FPS)
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "-", "-i", str(work / "mix.wav"),
        "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", "-movflags", "+faststart",
        str(out / "video.mp4")], stdin=subprocess.PIPE)
    credit_font = font(int(H * (0.016 if not vertical else 0.011)), "Medium")
    XF, XS = 0.6, 0.2  # crossfade between scenes / between shots inside a scene
    accent = ep.get("accent", [255, 196, 64])
    shot_len = ep.get("shot_seconds", 3.2 if vertical else 6.5)
    ROT = ["in", "out", "left", "right", "up", "in"]
    OPP = {"in": "out", "out": "in", "left": "right", "right": "left", "up": "down", "down": "up"}
    shots, scene_t0 = [], []
    for i, sc in enumerate(scenes):
        s0, s1, caps = timeline[i]
        s0 = 0 if i == 0 else s0
        scene_t0.append(s0)
        mv = sc.get("move") or ROT[i % 6]
        imgs = shots_of[i]
        n = 1
        if kinds[i] == "img":
            n = sc.get("shots") or max(1, round((s1 - s0) / shot_len))
            n = max(n, len(imgs)) if not sc.get("shots") else n
        # cut points: equal split, snapped to the nearest narration line start when one is close
        cuts = [s0 + (s1 - s0) * j / n for j in range(n + 1)]
        starts = [c[1] for c in caps]
        for j in range(1, n):
            near = min(starts, key=lambda x: abs(x - cuts[j]), default=None)
            if near is not None and abs(near - cuts[j]) < min(1.5, shot_len * 0.4) and cuts[j - 1] + 1.2 < near < cuts[j + 1] - 1.2:
                cuts[j] = near - 0.1
        det = tuple(sc.get("detail", sc.get("focus", (0.5, 0.38))))
        for j in range(n):
            plate, rec = imgs[j % len(imgs)]
            m, v = j % len(imgs), j // len(imgs)
            base = mv if m == 0 else ["out", "right", "in", "left"][m % 4]
            if kinds[i] != "img":
                path = cam_path(mv, det)
            elif plate.info.get("contain"):
                path = cam_path([base, "detail", "detail_out", OPP.get(base, "in")][v % 4], det)
            else:  # wide, close-up on the focus, close-up elsewhere in the picture, wide the other way
                alt = (0.3 if det[0] > 0.5 else 0.7, 0.55)
                path = [cam_path(base, det), cam_path("detail", det), cam_path("detail", alt),
                        cam_path(OPP.get(base, "in"), det)][v % 4]
            shots.append({"t0": cuts[j], "t1": cuts[j + 1], "plate": plate, "rec": rec, "scene": i,
                          "path": path, "xf_out": XS if j < n - 1 else XF})
    for k in range(len(shots)):
        shots[k]["xf_in"] = shots[k - 1]["xf_out"] if k else 0
    hook = None
    if vertical and ep.get("hook", ep.get("thumb_text")):
        hook = hook_layer(ep.get("hook", ep.get("thumb_text")), W, H, accent)
    moves = [sc.get("move") or ROT[i % 6] for i, sc in enumerate(scenes)]

    def cam(plate, path, p):
        PW, PH = plate.size
        e = p * p * (3 - 2 * p)  # smoothstep
        (ax, ay, aw), (bx, by, bw) = path
        wf = aw + (bw - aw) * e
        cx = min(max(ax + (bx - ax) * e, wf / 2), 1 - wf / 2)
        cy = min(max(ay + (by - ay) * e, wf / 2), 1 - wf / 2)
        vw = PW * wf; vh = vw * H / W
        x0, y0 = cx * PW - vw / 2, cy * PH - vh / 2
        sx = vw / W
        return plate.transform((W, H), Image.AFFINE, (sx, 0, x0, 0, sx, y0), resample=Image.BILINEAR)

    review = out / "review"; review.mkdir(exist_ok=True)
    review_at = {int((s0 + min(4, (s1 - s0) / 2)) * FPS): i for i, (s0, s1, _) in enumerate(timeline)}
    G.update(dict(W=W, H=H, vertical=vertical, timeline=timeline, shots=shots, shot_starts=[x["t0"] for x in shots],
                  cards=cards, scene_t0=scene_t0, hook=hook, accent=accent,
                  nframes=nframes, cap_events=cap_events, cap_starts=[c[0] for c in cap_events],
                  credit_font=credit_font, cam=cam, review=review, review_at=review_at))
    import multiprocessing as mp
    with mp.get_context("fork").Pool(max(1, (mp.cpu_count() or 2) - 1)) as pool:
        for fi, buf in enumerate(pool.imap(make_frame, range(nframes), chunksize=8)):
            ff.stdin.write(buf)
            if fi % (FPS * 30) == 0:
                print(f"frames {fi}/{nframes}", flush=True)
    ff.stdin.close(); ff.wait()
    if ff.returncode:
        raise SystemExit("ffmpeg failed")

    # 6) thumbnail
    thumb(ep, plates, scenes, out / "thumbnail.png", vertical)

    # 7) description
    desc = [ep.get("description", "").strip(), ""]
    if ep.get("chapters", True) and not vertical:
        desc.append("Rozdziały:" if ep.get("lang") == "pl" else "Chapters:")
        for i, sc in enumerate(scenes):
            if sc.get("chapter"):
                st = 0 if i == 0 else timeline[i][0]
                desc.append(f"{int(st // 60)}:{int(st % 60):02} {sc['chapter']}")
        desc.append("")
    if ep.get("sources"):
        desc.append("Źródła:" if ep.get("lang") == "pl" else "Sources:")
        desc += [f"- {s['title']}: {s['url']}" for s in ep["sources"]]
        desc.append("")
    if credits:
        desc.append("Ilustracje:" if ep.get("lang") == "pl" else "Images:")
        desc += [f"- {c['artist']}" + (f", {c['licence']}, {c.get('url', '')}" if c.get("licence") else "") for c in credits]
        desc.append("")
    desc.append(ep.get("disclosure", "Narracja: głos syntetyczny (AI). Scenariusz napisany na podstawie źródeł powyżej."
                       if ep.get("lang") == "pl" else "Narration: synthetic (AI) voice. Script written from the sources above."))
    if any(c.get("ai") for c in credits) or ep.get("thumb_image", "").startswith("ai:"):
        desc.append("Część ilustracji (oznaczonych w filmie) wygenerowano z pomocą AI (Google Gemini); mają charakter poglądowy, to nie są zdjęcia z epoki."
                    if ep.get("lang") == "pl" else
                    "Some illustrations (labelled on screen) were generated with AI (Google Gemini); they are artistic reconstructions, not period photographs.")
    (out / "description.txt").write_text("\n".join(desc), encoding="utf-8")
    (out / "credits.json").write_text(json.dumps(credits, ensure_ascii=False, indent=1), encoding="utf-8")
    meta = {"title": ep["title"], "tags": ep.get("tags", []), "duration": round(total, 1), "format": ep.get("format", "long")}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"done: {total:.1f}s video", flush=True)


def cam_path(mv, detail=(0.5, 0.38)):
    """Camera path over a plate: ((cx, cy, width) at start, at end), all as fractions of the plate."""
    fx, fy = detail
    return {"in": ((.5, .5, .98), (.5, .5, .85)), "out": ((.5, .5, .85), (.5, .5, .98)),
            "right": ((.43, .5, .86), (.57, .5, .86)), "left": ((.57, .5, .86), (.43, .5, .86)),
            "down": ((.5, .43, .86), (.5, .57, .86)), "up": ((.5, .57, .86), (.5, .43, .86)),
            "detail": ((fx, fy, .6), (fx, fy, .53)), "detail_out": ((fx, fy, .54), (fx, fy, .64)),
            "static": ((.5, .5, .95), (.5, .5, .93))}.get(mv, ((.5, .5, .98), (.5, .5, .85)))


G = {}
_CAP = {}
_VIG = {}


def make_frame(fi):
    import bisect
    W, H, nframes, cam = G["W"], G["H"], G["nframes"], G["cam"]
    S = G["shots"]
    tt = fi / FPS
    k = max(0, bisect.bisect_right(G["shot_starts"], tt) - 1)
    sh = S[k]

    def view(s_, t):
        a0 = s_["t0"] - s_["xf_in"]; a1 = s_["t1"] + s_["xf_out"]
        return cam(s_["plate"], s_["path"], min(1, max(0, (t - a0) / max(1e-3, a1 - a0))))

    frame = view(sh, tt)
    rec, alpha = sh["rec"], 0.0
    if k + 1 < len(S) and tt > sh["t1"] - sh["xf_out"]:
        alpha = min(1, max(0, (tt - (sh["t1"] - sh["xf_out"])) / sh["xf_out"]))
        frame = Image.blend(frame, view(S[k + 1], tt), alpha)
        if alpha > 0.5:
            rec = S[k + 1]["rec"]
    if S[k + 1]["scene"] == sh["scene"] if k + 1 < len(S) else False:
        alpha = 0.0  # text of a card stays up while its own shots change
    ci = sh["scene"]
    if ci in G["cards"]:
        lt = tt - G["scene_t0"][ci]
        for n_, (rgb, am) in enumerate(G["cards"][ci]):
            a_in = min(1, max(0, (lt - 0.15 - 0.3 * n_) / 0.7)); a_in = a_in * a_in * (3 - 2 * a_in)
            a = a_in * (1 - alpha)
            if a <= 0.004:
                continue
            mask = am if a >= 0.996 else am.point(lambda v, a=a: int(v * a))
            frame.paste(rgb, (0, int((1 - a_in) * H * 0.02)), mask)
    k_ = 1.0
    fade_in = 0 if G["vertical"] else 0.4
    if fade_in and fi < FPS * fade_in:
        k_ = fi / (FPS * fade_in)
    if fi > nframes - FPS * 1.5:
        k_ = min(k_, max(0, (nframes - fi) / (FPS * 1.5)))
    if k_ < 1:
        frame = Image.blend(Image.new("RGB", frame.size), frame, k_)
    if "v" not in _VIG:
        yy, xx = np.mgrid[0:H, 0:W]
        r = ((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2
        a = (np.clip(r - 0.35, 0, 1) ** 1.4 * 150).astype(np.uint8)
        v = Image.new("RGBA", (W, H), (8, 6, 4, 0)); v.putalpha(Image.fromarray(a))
        _VIG["v"] = v
    frame.paste(_VIG["v"], (0, 0), _VIG["v"])
    d = ImageDraw.Draw(frame)
    if rec and rec.get("artist"):
        ctext = f"{rec['artist'][:60]} · {rec['licence']} · Wikimedia Commons" if rec.get("url") else rec["artist"]
        tw = d.textlength(ctext, font=G["credit_font"])
        d.text((W - tw - 18, 14), ctext, font=G["credit_font"], fill=(235, 235, 235), stroke_width=2,
               stroke_fill=(0, 0, 0))
    if G["hook"] and tt < 2.6:
        a = 1.0 if tt < 2.2 else max(0, (2.6 - tt) / 0.4)
        rgb, am = G["hook"]
        frame.paste(rgb, (0, 0), am if a >= 0.996 else am.point(lambda v, a=a: int(v * a)))
    ce = G["cap_events"]
    ci = bisect.bisect_right(G["cap_starts"], tt) - 1
    if 0 <= ci < len(ce) and ce[ci][0] <= tt <= ce[ci][1]:
        c0, c1, words, wst = ce[ci]
        act = max(0, bisect.bisect_right(wst, tt) - 1)
        key = (ci, act if G["vertical"] else -1)
        if key not in _CAP:
            _CAP.clear()
            _CAP[key] = caption_image(words, act, W, H, G["vertical"], G["accent"] if G["vertical"] else None)
        cim = _CAP[key]
        yb = int(H * (0.86 if not G["vertical"] else 0.68)) - cim.height // 2
        frame.paste(cim, (0, yb), cim)
    if fi in G["review_at"]:
        frame.save(G["review"] / f"scene-{G['review_at'][fi]:02}.jpg", quality=80)
    return frame.tobytes()


THUMB_SRC = {}


def _cover(src, w, h, focus):
    """Crop-to-fill src into w x h, keeping the focus point (fractions) in view."""
    sc = max(w / src.width, h / src.height)
    im = src.resize((max(w, round(src.width * sc)), max(h, round(src.height * sc))), Image.LANCZOS)
    x = int(min(max(im.width * focus[0] - w / 2, 0), im.width - w))
    y = int(min(max(im.height * focus[1] - h / 2, 0), im.height - h))
    return im.crop((x, y, x + w, y + h))


def grade(im):
    """Thumbnail grade: black-and-white archive pictures get a warm duotone, everything gets more contrast."""
    arr = np.asarray(im.convert("RGB"), np.float32)
    if (arr.max(2) - arr.min(2)).mean() < 18:
        g = (arr.mean(2, keepdims=True) / 255) ** 0.9
        lo, hi = np.array([20, 24, 32], np.float32), np.array([255, 234, 200], np.float32)
        arr = lo + (hi - lo) * g
    arr = (arr - 128) * 1.2 + 134
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))


def thumb(ep, plates, scenes, path, vertical):
    TW, TH = (1080, 1920) if vertical else (1280, 720)
    accent = tuple(ep.get("accent", [255, 196, 64]))
    ground = np.array([16, 14, 12], np.float32)
    if vertical:
        if THUMB_SRC.get("path"):
            src = Image.open(THUMB_SRC["path"]).convert("RGB")
            im = Image.new("RGB", (TW, TH), tuple(int(x) for x in ground))
            ph = int(TH * 0.62); im.paste(grade(_cover(src, TW, ph, THUMB_SRC["focus"])), (0, TH - ph))
        else:
            idx = next((i for i, s in enumerate(scenes) if s.get("thumb")), 0)
            im = grade(_cover(plates[idx][0], TW, TH, (0.5, 0.4)))
    else:
        # picture fills the right ~68 %, a dark ground fades in from the left under the text
        if THUMB_SRC.get("path"):
            src = Image.open(THUMB_SRC["path"]).convert("RGB")
            fx, fy = THUMB_SRC["focus"]
        else:
            idx = next((i for i, s in enumerate(scenes) if s.get("thumb")), 0)
            src, (fx, fy) = plates[idx][0], (0.5, 0.4)
        pw = int(TW * 0.64)
        pic = np.asarray(grade(_cover(src, pw, TH, (fx, fy))), np.float32)
        arr = np.tile(ground, (TH, TW, 1))
        arr[:, TW - pw:] = pic
        x = np.arange(TW, dtype=np.float32)
        m = np.clip((x - TW * 0.36) / (TW * 0.2), 0, 1)[None, :, None]  # 0 = ground, 1 = picture
        arr = ground + (arr - ground) * m
        im = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    text = ep.get("thumb_text", ep["title"]).upper()
    f = display_font(int(TH * (0.25 if not vertical else 0.09)))
    tw = TW * (0.9 if vertical else 0.47)
    lines = wrap(text, f, tw, d)
    while (len(lines) > 3 or max(d.textlength(l, font=f) for l in lines) > tw * 1.08) and f.size > 40:
        f = display_font(int(f.size * 0.92)); lines = wrap(text, f, tw, d)
    x0 = TW * 0.05
    y = TH * 0.5 - len(lines) * f.size * 0.95 / 2 if not vertical else TH * 0.08
    kick = ep.get("thumb_kicker")
    if kick:
        kf = font(int(TH * (0.06 if not vertical else 0.03)), "ExtraBold")
        kw = d.textlength(kick.upper(), font=kf)
        ky = y - kf.size * 1.9
        d.rectangle((x0 - 10, ky - 8, x0 + kw + 14, ky + kf.size * 1.25), fill=accent)
        d.text((x0 + 2, ky), kick.upper(), font=kf, fill=(16, 14, 12))
    if not vertical:
        d.rectangle((x0 - 26, y + f.size * 0.08, x0 - 16, y + len(lines) * f.size * 0.95 - f.size * 0.12), fill=accent)
    for k, ln in enumerate(lines):
        fill = accent if k == len(lines) - 1 else (255, 255, 255)
        d.text((x0, y), ln, font=f, fill=fill, stroke_width=7, stroke_fill=(0, 0, 0))
        y += f.size * 0.95
    im.save(path)


if __name__ == "__main__":
    main()

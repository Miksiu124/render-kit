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
        "iiprop": "url|extmetadata|size", "iiurlwidth": 1920})
    page = next(iter(r.json()["query"]["pages"].values()))
    if "imageinfo" not in page:
        raise SystemExit(f"Commons file not found: {title}")
    ii = page["imageinfo"][0]
    meta = ii.get("extmetadata", {})
    lic = strip_html(meta.get("LicenseShortName", {}).get("value", ""))
    artist = strip_html(meta.get("Artist", {}).get("value", "")) or "unknown"
    artist = re.sub(r"^(.{4,}?)\1+$", r"\1", artist.strip())  # Commons sometimes repeats the name ("XX")
    if not OK_LICENCE.search(lic) or BAD_LICENCE.search(lic):
        raise SystemExit(f"Refusing {title}: licence '{lic}' is not public domain / CC0 / CC BY(-SA)")
    url = ii.get("thumburl") or ii["url"]
    if ii.get("width", 0) <= 1920:
        # Small original: originals and odd thumbnail widths get rate-limited (429), so ask for the
        # largest standard thumbnail step below the original width (these are pre-cached by Wikimedia).
        steps = [w for w in (1280, 960, 500, 330, 250) if w < ii["width"]]
        if steps:
            r2 = _get("https://commons.wikimedia.org/w/api.php", params={
                "action": "query", "format": "json", "titles": title, "prop": "imageinfo", "iiprop": "url",
                "iiurlwidth": steps[0]})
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
        self.model = None
        self.asr = None
        self.report = []

    def _wer(self, wav, text):
        """Word error rate of a speech-to-text pass against the intended text (0 = perfect)."""
        if self.asr is None:
            from faster_whisper import WhisperModel
            self.asr = WhisperModel("small", device="cpu", compute_type="int8")
        from scipy.signal import resample_poly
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
            self.model = ChatterboxMultilingualTTS.from_pretrained(device="cpu", t3_model="v3")
        except TypeError:
            self.model = ChatterboxMultilingualTTS.from_pretrained(device="cpu")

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


def caption_image(text, W, H, vertical):
    f = font(int(H * (0.042 if not vertical else 0.034)), "Bold")
    d0 = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    lines = wrap(text, f, W * (0.8 if not vertical else 0.84), d0)
    lh = int(f.size * 1.25)
    h = lh * len(lines) + 20
    img = Image.new("RGBA", (W, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for i, ln in enumerate(lines):
        w = d.textlength(ln, font=f)
        x = (W - w) / 2; y = 10 + i * lh
        d.text((x, y), ln, font=f, fill=(255, 255, 255), stroke_width=max(3, f.size // 11), stroke_fill=(0, 0, 0))
    return img


def fmt_srt(t):
    ms = int(round(t * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


# ---------------------------------------------------------------- main render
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
    scenes = ep["scenes"][: a.max_scenes] if a.max_scenes else ep["scenes"]
    vertical = ep.get("format") == "short"
    W, H = (1080, 1920) if vertical else (1920, 1080)

    # 1) images
    credits, plates = [], []
    seen = {}
    for i, sc in enumerate(scenes):
        img = sc.get("image")
        if isinstance(img, str) and img.startswith("File:"):
            if img not in seen:
                dest = work / "img" / f"{len(seen):03}.jpg"
                if dest.exists() and (work / "img" / f"{dest.stem}.json").exists():
                    rec = json.loads((work / "img" / f"{dest.stem}.json").read_text())
                else:
                    try:
                        rec = fetch_commons(img, dest, a.offline)
                    except RuntimeError as e:
                        print(f"WARNING: {e}; reusing the previous picture", flush=True)
                        prev = plates[-1] if plates else (card_plate({"title": ""}, W, H), None)
                        plates.append(prev)
                        continue
                    (work / "img" / f"{dest.stem}.json").write_text(json.dumps(rec))
                seen[img] = (dest, rec); credits.append(rec)
            dest, rec = seen[img]
            if sc.get("thumb"):
                THUMB_SRC.update(path=dest, focus=sc.get("thumb_focus", (0.5, 0.25)))
            plate = prepare_plate(dest, W, H, focus=tuple(sc.get("focus", (0.5, 0.4))), mode=sc.get("fit", "auto"))
            plates.append((plate, rec))
        elif isinstance(img, str) and img.startswith("local:"):
            p = epdir / img[6:]
            plates.append((prepare_plate(p, W, H, focus=tuple(sc.get("focus", (0.5, 0.4))), mode=sc.get("fit", "auto")),
                           sc.get("credit")))
            if sc.get("credit"):
                credits.append(sc["credit"])
        elif "map" in sc:
            from maps import map_plate
            plates.append((map_plate(sc["map"], W, H, font, display_font), None))
        elif "choropleth" in sc:
            from maps import choropleth_plate
            plates.append((choropleth_plate(sc["choropleth"], W, H, font, display_font), None))
        elif "bars" in sc:
            from maps import bars_plate
            plates.append((bars_plate(sc["bars"], W, H, font, display_font), None))
        else:
            plates.append((card_plate(sc.get("card", {"title": ""}), W, H), None))
        print(f"image {i + 1}/{len(scenes)} ready", flush=True)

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
    fade = int(2 * SR); mix[-fade:] *= np.linspace(1, 0, fade)
    from scipy.io import wavfile
    wavfile.write(work / "mix.wav", SR, (np.clip(mix, -1, 1) * 32767).astype(np.int16))

    # 4) captions (srt + per-chunk images)
    maxc = 30 if vertical else 48
    cap_events, srt = [], []
    for _, _, caps in timeline:
        for cap, c0, c1 in caps:
            chunks = chunk_caption(cap, maxc)
            tot = sum(len(c) for c in chunks)
            cc = c0
            for ch in chunks:
                d = (c1 - c0) * len(ch) / tot
                cap_events.append((cc, cc + d, ch)); cc += d
    for k, (c0, c1, ch) in enumerate(cap_events):
        srt.append(f"{k + 1}\n{fmt_srt(c0)} --> {fmt_srt(c1)}\n{ch}\n")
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
    XF = 0.6  # crossfade seconds
    moves = []
    for i, sc in enumerate(scenes):
        mv = sc.get("move") or ["in", "out", "left", "right", "up", "in"][i % 6]
        moves.append(mv)

    def cam(plate, mv, p):
        PW, PH = plate.size
        e = p * p * (3 - 2 * p)  # smoothstep
        if mv == "in":
            vw = PW * (0.98 - 0.13 * e); cx, cy = PW / 2, PH / 2
        elif mv == "out":
            vw = PW * (0.85 + 0.13 * e); cx, cy = PW / 2, PH / 2
        elif mv in ("left", "right"):
            vw = PW * 0.86; s = (e if mv == "right" else 1 - e)
            cx = vw / 2 + (PW - vw) * s; cy = PH / 2
        else:
            vw = PW * 0.86; vh = vw * H / W; s = (e if mv == "down" else 1 - e)
            cx = PW / 2; cy = vh / 2 + (PH - vh) * s
        vh = vw * H / W
        x0, y0 = cx - vw / 2, cy - vh / 2
        sx = vw / W
        return plate.transform((W, H), Image.AFFINE, (sx, 0, x0, 0, sx, y0), resample=Image.BILINEAR)

    review = out / "review"; review.mkdir(exist_ok=True)
    review_at = {int((s0 + min(4, (s1 - s0) / 2)) * FPS): i for i, (s0, s1, _) in enumerate(timeline)}
    G.update(dict(W=W, H=H, vertical=vertical, timeline=timeline, plates=plates, moves=moves, XF=XF, LEAD=LEAD,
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
        desc += [f"- {c['artist']}, {c['licence']}, {c.get('url', '')}" for c in credits]
        desc.append("")
    desc.append(ep.get("disclosure", "Narracja: głos syntetyczny (AI). Scenariusz napisany na podstawie źródeł powyżej."
                       if ep.get("lang") == "pl" else "Narration: synthetic (AI) voice. Script written from the sources above."))
    (out / "description.txt").write_text("\n".join(desc), encoding="utf-8")
    (out / "credits.json").write_text(json.dumps(credits, ensure_ascii=False, indent=1), encoding="utf-8")
    meta = {"title": ep["title"], "tags": ep.get("tags", []), "duration": round(total, 1), "format": ep.get("format", "long")}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"done: {total:.1f}s video", flush=True)


G = {}
_CAP = {}
_VIG = {}


def make_frame(fi):
    import bisect
    W, H, timeline, plates, moves, XF, LEAD = (G[k] for k in ("W", "H", "timeline", "plates", "moves", "XF", "LEAD"))
    nframes, cam = G["nframes"], G["cam"]
    tt = fi / FPS
    si = 0
    for k, (s0, s1, _) in enumerate(timeline):
        if tt >= s0 - (LEAD if k == 0 else 0):
            si = k
    s0, s1, _ = timeline[si]
    s0 = 0 if si == 0 else s0
    s1x = max(s1, s0 + 0.1)
    span0 = s0 - (XF if si else 0); span1 = s1x + XF
    p = min(1, max(0, (tt - span0) / (span1 - span0)))
    plate, rec = plates[si]
    frame = cam(plate, moves[si], p)
    if si + 1 < len(timeline) and tt > s1x - XF:
        nxt_plate, nrec = plates[si + 1]
        ns0 = timeline[si + 1][0]; nspan1 = max(timeline[si + 1][1], ns0 + 0.1) + XF
        q = min(1, max(0, (tt - (ns0 - XF)) / (nspan1 - (ns0 - XF))))
        nf = cam(nxt_plate, moves[si + 1], q)
        alpha = min(1, max(0, (tt - (s1x - XF)) / XF))
        frame = Image.blend(frame, nf, alpha)
        if alpha > 0.5:
            rec = nrec
    k = 1.0
    if fi < FPS * 0.8:
        k = fi / (FPS * 0.8)
    if fi > nframes - FPS * 1.5:
        k = min(k, max(0, (nframes - fi) / (FPS * 1.5)))
    if k < 1:
        frame = Image.blend(Image.new("RGB", frame.size), frame, k)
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
    ce = G["cap_events"]
    ci = bisect.bisect_right(G["cap_starts"], tt) - 1
    if 0 <= ci < len(ce) and ce[ci][0] <= tt <= ce[ci][1]:
        txt = ce[ci][2]
        if txt not in _CAP:
            _CAP.clear(); _CAP[txt] = caption_image(txt, W, H, G["vertical"])
        cim = _CAP[txt]
        yb = int(H * (0.86 if not G["vertical"] else 0.70)) - cim.height // 2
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


def thumb(ep, plates, scenes, path, vertical):
    TW, TH = (1080, 1920) if vertical else (1280, 720)
    if THUMB_SRC.get("path"):
        # picture fills the right side (landscape) or bottom (vertical); text sits on dark ground
        src = Image.open(THUMB_SRC["path"]).convert("RGB")
        im = Image.new("RGB", (TW, TH), (18, 16, 14))
        if vertical:
            ph = int(TH * 0.62); pic = _cover(src, TW, ph, THUMB_SRC["focus"]); im.paste(pic, (0, TH - ph))
        else:
            pw = int(TW * 0.5); pic = _cover(src, pw, TH, THUMB_SRC["focus"])
            fade = np.linspace(0, 1, 140)[None, :, None].repeat(TH, 0)
            arr = np.array(pic, np.float32); arr[:, :140] = arr[:, :140] * fade + np.array([18, 16, 14]) * (1 - fade)
            im.paste(Image.fromarray(arr.astype(np.uint8)), (TW - pw, 0))
    else:
        idx = next((i for i, s in enumerate(scenes) if s.get("thumb")), 0)
        plate = plates[idx][0]
        im = _cover(plate, TW, TH, (0.5, 0.4)).convert("RGB")
    # contrast + darken text side
    arr = np.array(im, np.float32)
    arr = (arr - 128) * 1.15 + 128
    grad = np.linspace(0.55, 1.0, TW)[None, :, None] if not vertical else np.linspace(1, 0.6, TH)[:, None, None]
    arr *= grad
    im = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    text = ep.get("thumb_text", ep["title"]).upper()
    f = display_font(int(TH * (0.2 if not vertical else 0.09)))
    tw = TW * (0.9 if vertical else (0.5 if THUMB_SRC.get("path") else 0.62))
    lines = wrap(text, f, tw, d)
    while len(lines) > 3 and f.size > 40:
        f = display_font(int(f.size * 0.88)); lines = wrap(text, f, tw, d)
    y = TH * 0.08
    accent = ep.get("accent", [255, 196, 64])
    for k, ln in enumerate(lines):
        fill = tuple(accent) if k == len(lines) - 1 else (255, 255, 255)
        d.text((TW * 0.05, y), ln, font=f, fill=fill, stroke_width=6, stroke_fill=(0, 0, 0))
        y += f.size * 0.95
    im.save(path)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Crude, hand-drawn-looking cartoon Shorts: big-headed doodle characters talking in simple rooms.

render.py hands over here when episode.json has "kind": "cartoon" (schema: see ../README.md, "Cartoon Shorts").
Everything is drawn in code: wobbly ink outlines that "boil" (redrawn a few times a second), flat colours,
mouths driven by the voice track, speech bubbles that fill word by word, punch-in zooms, impact text and
synthesized sound effects. Each character has its own voice (ElevenLabs or Chatterbox, see render.Voice).

Outputs (same as render.py): video.mp4, thumbnail.png, captions.srt, description.txt, meta.json, qa.json, review/.
"""
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from render import FPS, SR, Voice, fmt_srt, whoosh

HERE = Path(__file__).resolve().parent
FONTS = HERE / "fonts"
W, H = 1080, 1920
Y0 = 0                 # first visible row (a wide frame crops the top of the stage)
OUT = (1080, 1920)     # encoded frame size
TXT = 1.0              # text size factor (bigger on the wide stage, which is shown smaller)
SS = 2                 # supersampling for drawn parts
BOIL = 3               # outline variants cycled for the hand-drawn shimmer
BOIL_FPS = 8
INK = (24, 21, 19)
CW, CH = 640, 900      # character canvas at scale 1 (feet at the bottom centre)
FLOOR = 1660           # where feet stand
GAP = 0.16             # silence between lines (tight comic timing)
TAG = re.compile(r"\[[^\]]*\]\s*")


def hand(size):
    return ImageFont.truetype(str(FONTS / "PatrickHand-Regular.ttf"), int(size))


def bang(size):
    return ImageFont.truetype(str(FONTS / "Bangers-Regular.ttf"), int(size))


def hexc(c, default=(200, 200, 200)):
    if c is None:
        return default
    if isinstance(c, (list, tuple)):
        return tuple(c)
    c = c.lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def clean(text):
    return re.sub(r"\s+", " ", TAG.sub("", text)).strip()


def seed_of(*parts):
    return int(hashlib.sha1(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------- wobbly drawing
class Pen:
    """Draws on a supersampled canvas with slightly shaky ink. `rng` decides the shake of this boil frame."""

    def __init__(self, img, rng, k=SS, ox=0, oy=0):
        self.d = ImageDraw.Draw(img)
        self.rng, self.k, self.ox, self.oy = rng, k, ox, oy

    def P(self, pts, amp=1.6):
        return [((x - self.ox + self.rng.normal(0, amp)) * self.k, (y - self.oy + self.rng.normal(0, amp)) * self.k)
                for x, y in pts]

    def blob(self, cx, cy, rx, ry, fill, width=6, lumps=(), n=48, amp=1.4, rot=0.0, outline=True):
        pts = []
        for i in range(n):
            a = 2 * math.pi * i / n
            r = 1 + sum(m * math.sin(f * a + ph) for f, m, ph in lumps)
            x, y = rx * r * math.cos(a), ry * r * math.sin(a)
            pts.append((cx + x * math.cos(rot) - y * math.sin(rot), cy + x * math.sin(rot) + y * math.cos(rot)))
        q = self.P(pts, amp)
        if fill is not None:
            self.d.polygon(q, fill=fill)
        if outline and width:
            self.d.line(q + q[:2], fill=INK, width=int(width * self.k), joint="curve")
        return pts

    def poly(self, pts, fill=None, width=6, amp=1.6, closed=True, color=INK):
        dense = []
        seq = pts + ([pts[0]] if closed else [])
        for (x0, y0), (x1, y1) in zip(seq, seq[1:]):
            n = max(2, int(math.hypot(x1 - x0, y1 - y0) / 18))
            dense += [(x0 + (x1 - x0) * j / n, y0 + (y1 - y0) * j / n) for j in range(n)]
        if not closed:
            dense.append(seq[-1])
        q = self.P(dense, amp)
        if fill is not None and closed:
            self.d.polygon(q, fill=fill)
        if width:
            self.d.line(q + (q[:2] if closed else []), fill=color, width=int(width * self.k), joint="curve")
            if not closed:
                r = width * self.k / 2
                for x, y in (q[0], q[-1]):
                    self.d.ellipse((x - r, y - r, x + r, y + r), fill=color)
        return q

    def dot(self, x, y, r, fill=INK):
        k = self.k
        x += self.rng.normal(0, 0.6) - self.ox; y += self.rng.normal(0, 0.6) - self.oy
        self.d.ellipse(((x - r) * k, (y - r) * k, (x + r) * k, (y + r) * k), fill=fill)

    def curve(self, x0, y0, x1, y1, bend, width=6, color=INK):
        """Quadratic stroke from (x0,y0) to (x1,y1), bulging by `bend` (positive = downwards)."""
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2 + bend
        pts = [((1 - t) ** 2 * x0 + 2 * (1 - t) * t * mx + t * t * x1, (1 - t) ** 2 * y0 + 2 * (1 - t) * t * my + t * t * y1)
               for t in np.linspace(0, 1, 12)]
        return self.poly(pts, width=width, closed=False, amp=0.8, color=color)


# ---------------------------------------------------------------- characters
HEADS = {  # rx, ry, fixed lumps (freq, amount)
    "bean": (140, 172, [(2, 0.05), (3, 0.03)]),
    "round": (155, 150, [(3, 0.025)]),
    "potato": (150, 165, [(3, 0.06), (4, 0.04), (5, 0.03)]),
    "egg": (138, 168, [(1, 0.07), (2, 0.03)]),
    "long": (118, 190, [(2, 0.03), (3, 0.03)]),
    "square": (150, 150, [(4, 0.09)]),
}
POSES = {  # (elbow, hand) of the arm on the facing side ("front") and the other one ("back"), relative to the shoulder;
    # x is towards the facing direction
    "idle": ((25, 95), (40, 180), (-25, 95), (-40, 180)),
    "point": ((95, -5), (190, -30), (-25, 95), (-40, 180)),
    "up": ((60, -80), (85, -175), (-60, -80), (-85, -175)),
    "hips": ((75, 60), (25, 125), (-75, 60), (-25, 125)),
    "shrug": ((70, 70), (125, 10), (-70, 70), (-125, 10)),
    "facepalm": ((80, 10), (30, -175), (-25, 95), (-40, 180)),
    "phone": ((70, 70), (55, -150), (-25, 95), (-40, 180)),
    "wave": ((75, -50), (95, -150), (-25, 95), (-40, 180)),
    "think": ((70, 90), (20, -40), (-25, 95), (-40, 180)),
    "hold": ((70, 70), (140, 40), (-10, 85), (90, 60)),
    "cross": ((60, 85), (-55, 75), (-60, 85), (55, 70)),
    "fists": ((70, 40), (95, -40), (-70, 40), (-95, -40)),
}


def draw_sock(look, mood, face, boil, blink=False):
    """A sock with eyes on the same canvas as a person (it never speaks). "sandal": true puts a sandal on it."""
    img = Image.new("RGBA", (CW * SS, CH * SS), (0, 0, 0, 0))
    pen = Pen(img, np.random.default_rng(seed_of("boil", look.get("_id", "sock"), boil)))
    f = 1 if face == "right" else -1
    X = lambda x: CW / 2 + f * x
    base = CH - 40
    col, stripe = hexc(look.get("color"), (150, 152, 160)), hexc(look.get("stripe"), (210, 70, 70))
    pen.poly([(X(-150), 190), (X(60), 180), (X(70), 560), (X(190), 640), (X(230), 740), (X(190), base), (X(-110), base),
              (X(-170), 770)], fill=col, width=8)
    pen.poly([(X(-158), 130), (X(68), 120), (X(64), 215), (X(-154), 225)], fill=stripe, width=8)
    pen.poly([(X(-152), 270), (X(62), 262), (X(63), 300), (X(-154), 308)], fill=stripe, width=5)
    pen.blob(X(165), 790, 34, 44, tuple(max(0, c - 35) for c in col), width=5)  # darned toe
    for ex in (-95, 5):
        pen.blob(X(ex), 410, 40, 44, (255, 255, 255), width=6, n=30, amp=0.8)
        if blink or mood == "happy":
            pen.curve(X(ex) - 34, 415, X(ex) + 34, 415, -26, width=6)
        else:
            pen.dot(X(ex + 10), 416, 13)
        if mood == "angry":
            pen.poly([(X(ex - 40), 340 if ex < -40 else 372), (X(ex + 40), 372 if ex < -40 else 340)], width=9, closed=False)
    pen.curve(X(-85), 505, X(0), 505, 30 if mood in ("happy", "smug") else -22 if mood in ("sad", "angry") else 0, width=7)
    if look.get("sandal"):
        pen.poly([(X(-190), base - 6), (X(250), base - 6), (X(245), base + 30), (X(-185), base + 30)], fill=(110, 70, 40), width=7)
        pen.poly([(X(60), base - 4), (X(95), 640), (X(150), 625), (X(140), base - 4)], fill=(150, 95, 50), width=7)
        pen.poly([(X(-165), 700), (X(100), 660), (X(105), 705), (X(-160), 748)], fill=(150, 95, 50), width=7)
    return img


def draw_hen(look, mood, mouth, face, boil, blink=False):
    """A hen on the same canvas as a person (use "size" around 0.6)."""
    img = Image.new("RGBA", (CW * SS, CH * SS), (0, 0, 0, 0))
    pen = Pen(img, np.random.default_rng(seed_of("boil", look.get("_id", "hen"), boil)))
    f = 1 if face == "right" else -1
    X = lambda x: CW / 2 + f * x
    col = hexc(look.get("color"), (236, 226, 206))
    dark = tuple(max(0, c - 40) for c in col)
    red, beak = (214, 58, 48), (240, 170, 50)
    for lx in (-30, 45):  # legs and toes
        pen.poly([(X(lx), 740), (X(lx + 6), CH - 34)], width=10, closed=False, color=beak)
        for tx in (-34, 4, 44):
            pen.poly([(X(lx + 6), CH - 40), (X(lx + 6 + tx), CH - 24)], width=9, closed=False, color=beak)
    pen.poly([(X(-150), 560), (X(-262), 400), (X(-205), 420), (X(-215), 330), (X(-150), 380), (X(-130), 310), (X(-70), 500)],
             fill=dark, width=8)  # tail
    pen.poly([(X(150), 250), (X(168), 420), (X(210), 560), (X(160), 700), (X(30), 768), (X(-110), 748), (X(-190), 640),
              (X(-150), 520), (X(-20), 500), (X(36), 400), (X(40), 250)], fill=col, width=9)
    pen.poly([(X(-110), 570), (X(30), 560), (X(60), 620), (X(-10), 690), (X(-90), 660)], fill=dark, width=7)  # wing
    pen.blob(X(95), 250, 82, 78, col, width=8)
    for cx_, cy_, r in ((50, 168, 26), (92, 150, 30), (134, 170, 24)):
        pen.blob(X(cx_), cy_, r, r * 1.2, red, width=6, n=20)
    pen.blob(X(92), 192, 58, 22, red, width=0)
    gap = (0, 12, 26)[mouth]
    pen.poly([(X(162), 236), (X(238), 262 - gap / 3), (X(164), 270)], fill=beak, width=6)
    if gap:
        pen.poly([(X(162), 270), (X(222), 276 + gap), (X(158), 290)], fill=beak, width=6)
    pen.blob(X(150), 312, 17, 30, red, width=5, n=20)
    r = 32 if mood in ("shock", "crazy") else 25
    if blink or mood == "happy":
        pen.curve(X(112) - 22, 240, X(112) + 22, 240, -18, width=6)
    else:
        pen.blob(X(112), 236, r, r, (255, 255, 255), width=5, n=26, amp=0.7)
        pen.dot(X(118), 238, r * (0.3 if mood in ("shock", "crazy") else 0.45))
    if mood in ("tired", "smug", "sideeye", "deadinside"):
        pen.poly([(X(82), 206), (X(142), 206), (X(142), 234), (X(82), 234)], fill=col, width=0)
        pen.poly([(X(84), 234), (X(142), 234)], width=6, closed=False)
    if mood == "angry":
        pen.poly([(X(80), 188), (X(142), 214)], width=9, closed=False)
    return img


def draw_character(look, mood, mouth, pose, face, boil, blink=False):
    """One character drawing as RGBA (CW x CH * SS). mouth: 0 closed, 1 half, 2 open."""
    if look.get("kind") == "sock":
        return draw_sock(look, mood, face, boil, blink)
    if look.get("kind") == "hen":
        return draw_hen(look, mood, mouth, face, boil, blink)
    cid = look.get("_id", "x")
    shape_rng = np.random.default_rng(seed_of("shape", cid))
    rng = np.random.default_rng(seed_of("boil", cid, boil))
    img = Image.new("RGBA", (CW * SS, CH * SS), (0, 0, 0, 0))
    pen = Pen(img, rng)
    f = 1 if face == "right" else -1
    skin = hexc(look.get("skin"), (242, 201, 160))
    shirt = hexc(look.get("shirt"), (70, 120, 220))
    pants = hexc(look.get("pants"), (60, 60, 70))
    hairc = hexc(look.get("hair_color"), (60, 40, 25))
    cx = CW / 2
    hrx, hry, lumps = HEADS.get(look.get("head", "bean"), HEADS["bean"])
    hrx *= look.get("head_w", 1.0); hry *= look.get("head_h", 1.0)
    hx, hy = cx + f * 6, 60 + hry + 10
    lump = [(fr, m, shape_rng.uniform(0, 6.28)) for fr, m in lumps]
    neck_y = hy + hry * 0.92
    sh_y = neck_y + 20                               # shoulders
    FOOT = CH - 30
    hip_y = sh_y + look.get("torso", 230)
    tw = look.get("width", 1.0)
    hair = look.get("hair", "short")

    # long hair behind the head
    if hair in ("long", "pony"):
        pen.blob(hx - f * 10, hy + 40, hrx * 1.08, hry * 1.05, hairc, width=6, lumps=lump, amp=1.2)
    if look.get("cape"):
        pen.poly([(cx - 70 * tw, sh_y - 6), (cx + 70 * tw, sh_y - 6), (cx + 150 * tw, FOOT - 70), (cx - 150 * tw, FOOT - 70)],
                 fill=hexc(look["cape"], (170, 40, 50)), width=7)
    # legs
    leg_l, leg_r = cx - 42 * tw, cx + 42 * tw
    for lx, sgn in ((leg_l, -1), (leg_r, 1)):
        pen.poly([(lx, hip_y - 10), (lx + sgn * 10, FOOT - 18)], width=look.get("legs", 16), closed=False, color=pants
                 if look.get("trousers", True) else INK)
        pen.blob(lx + sgn * 6 + f * 18, FOOT - 10, 34, 16, INK, width=0, amp=0.6)
    # torso
    top, bot = 120 * tw, 150 * tw
    if look.get("dress"):
        bot *= 1.45
    torso = [(cx - top / 2, sh_y), (cx + top / 2, sh_y), (cx + bot / 2, hip_y + (60 if look.get("dress") else 0)),
             (cx - bot / 2, hip_y + (60 if look.get("dress") else 0))]
    pen.poly(torso, fill=shirt, width=6, amp=1.8)
    if look.get("apron"):
        ac = hexc(look.get("apron"), (245, 245, 240)) if isinstance(look.get("apron"), str) else (245, 245, 240)
        pen.poly([(cx - top * 0.32, sh_y + 60), (cx + top * 0.32, sh_y + 60), (cx + bot * 0.38, hip_y + 20),
                  (cx - bot * 0.38, hip_y + 20)], fill=ac, width=4)
    if look.get("tie"):
        pen.poly([(cx - 10, sh_y + 6), (cx + 10, sh_y + 6), (cx + 16, sh_y + 110), (cx, sh_y + 130), (cx - 16, sh_y + 110)],
                 fill=hexc(look["tie"], (200, 40, 40)), width=4)
    if look.get("cross"):  # big cross on a surcoat
        cc = hexc(look["cross"], INK)
        pen.poly([(cx, sh_y + 34), (cx, hip_y - 10)], width=26, closed=False, color=cc)
        pen.poly([(cx - top * 0.34, sh_y + 100), (cx + top * 0.34, sh_y + 100)], width=26, closed=False, color=cc)
    for k in range(int(look.get("stripes", 0))):  # dark bands (bee, sailor)
        yy = sh_y + 62 + k * 62
        w0 = (top + (bot - top) * (yy - sh_y) / (hip_y - sh_y)) / 2 - 4
        pen.poly([(cx - w0, yy), (cx + w0, yy), (cx + w0 + 2, yy + 28), (cx - w0 - 2, yy + 28)], fill=(42, 38, 34), width=0)
    if look.get("sash"):
        pen.poly([(cx - bot * 0.47, hip_y - 52), (cx + bot * 0.47, hip_y - 52), (cx + bot * 0.49, hip_y - 10),
                  (cx - bot * 0.49, hip_y - 10)], fill=hexc(look["sash"], (200, 60, 50)), width=5)
    if look.get("logo"):
        pen.d.text(((cx - 10) * SS, (sh_y + 70) * SS), look["logo"], font=hand(54 * SS), fill=INK, anchor="mm")

    # arms (shoulder -> elbow -> hand); "front" is the arm on the facing side
    fe, fh, be, bh = POSES.get(pose, POSES["idle"])
    hands = []
    for (e, hpt), side in (((be, bh), -1), ((fe, fh), 1)):
        sx = cx + f * side * top / 2
        sy = sh_y + 14
        ex, ey = sx + f * e[0], sy + e[1]
        hx2, hy2 = sx + f * hpt[0], sy + hpt[1]
        if pose == "wave" and side == 1:
            hx2 += (boil - 1) * 14
        sleeve = look.get("sleeves", "long")
        pen.poly([(sx, sy), (ex, ey), (hx2, hy2)], width=look.get("arms", 12), closed=False,
                 color=shirt if sleeve == "long" else INK)
        hands.append((hx2, hy2, side))

    # head
    pen.blob(cx, neck_y - 10, 22, 30, skin, width=5)
    if look.get("ruff"):  # pleated collar
        pen.blob(cx, neck_y + 8, 118, 36, (250, 250, 246), width=6, lumps=[(11, 0.09, 0)], amp=0.8)
    head_pts = pen.blob(hx, hy, hrx, hry, skin, width=7, lumps=lump, amp=1.3)
    top_y = min(p[1] for p in head_pts)

    # ears
    if look.get("ears", True) and hair not in ("long", "perm", "scarf"):
        ex_ = hx - f * hrx * 0.98
        pen.blob(ex_, hy + 10, 22, 32, skin, width=5)

    # face
    eye_dx, eye_y = 52 * look.get("eye_gap", 1.0), hy - 8
    exs = [hx + f * 18 - eye_dx, hx + f * 18 + eye_dx]
    big = {"shock": 1.35, "crazy": 1.2}.get(mood, 1.0)
    er = look.get("eye", 30) * big
    pupil_off = f * 9
    if mood == "sideeye":
        pupil_off = -f * 14
    for i, ex in enumerate(exs):
        if blink or mood == "happy":
            if mood == "happy":
                pen.curve(ex - er * 0.8, eye_y + 6, ex + er * 0.8, eye_y + 6, -er * 0.9, width=6)
            else:
                pen.curve(ex - er * 0.8, eye_y, ex + er * 0.8, eye_y, 6, width=6)
            continue
        r = er * (0.75 if (mood == "crazy" and i == 0) else 1.0)
        pen.blob(ex, eye_y, r, r * 1.08, (255, 255, 255), width=5, n=28, amp=0.7)
        pr = r * (0.28 if mood in ("shock", "crazy") else 0.4)
        pen.dot(ex + pupil_off * (r / 30), eye_y + (4 if mood not in ("shock",) else 0), pr)
        if mood in ("tired", "smug", "sideeye", "deadinside"):  # heavy lids
            lid = [(ex - r - 4, eye_y - r - 6), (ex + r + 4, eye_y - r - 6), (ex + r + 4, eye_y - r * 0.05),
                   (ex - r - 4, eye_y - r * 0.05)]
            pen.poly(lid, fill=skin, width=0)
            pen.poly([(ex - r - 2, eye_y - r * 0.05), (ex + r + 2, eye_y - r * 0.05)], width=5, closed=False)
        if mood in ("tired", "deadinside"):
            pen.curve(ex - r * 0.7, eye_y + r + 8, ex + r * 0.7, eye_y + r + 8, 8, width=3, color=(150, 110, 120))
    # brows
    by = eye_y - er - 22
    bc = hairc if look.get("brows_hair", True) else INK
    if mood == "angry":
        for ex, s in ((exs[0], 1), (exs[1], -1)):
            pen.poly([(ex - s * 34, by - 12), (ex + s * 30, by + 16)], width=10, closed=False, color=bc)
    elif mood in ("sad", "worried"):
        for ex, s in ((exs[0], 1), (exs[1], -1)):
            pen.poly([(ex - s * 32, by + 10), (ex + s * 28, by - 10)], width=8, closed=False, color=bc)
    elif mood == "shock":
        for ex in exs:
            pen.curve(ex - 30, by - 22, ex + 30, by - 22, -14, width=8, color=bc)
    elif mood == "smug":
        pen.poly([(exs[0] - 30, by + 4), (exs[0] + 28, by + 4)], width=8, closed=False, color=bc)
        pen.curve(exs[1] - 30, by - 8, exs[1] + 30, by - 14, -14, width=8, color=bc)
    elif look.get("brows", True):
        for ex in exs:
            pen.curve(ex - 28, by, ex + 28, by, -6, width=7, color=bc)
    # nose
    nx = hx + f * 40
    pen.curve(nx - f * 4, hy + 18, nx + f * 4, hy + 50, f * 0 + 10, width=5)
    if look.get("blush") or mood in ("happy",):
        for ex in exs:
            pen.blob(ex, eye_y + er + 30, 22, 11, (240, 140, 140), width=0, amp=0.4)
    # mouth
    mx, my = hx + f * 22, hy + hry * 0.52
    if look.get("beard"):
        bcol = hexc(look.get("beard") if isinstance(look.get("beard"), str) else None, hairc)
        drop = look.get("beard_len", 60)
        pen.poly([(hx - hrx * 0.93, hy + 24), (hx - hrx * 0.5, hy + hry * 0.36), (mx, my - 40), (hx + hrx * 0.62, hy + hry * 0.36),
                  (hx + hrx * 0.93, hy + 24), (hx + hrx * 0.72, hy + hry * 0.8), (hx + f * 14, hy + hry + drop),
                  (hx - hrx * 0.72, hy + hry * 0.8)], fill=bcol, width=6)
    if mouth == 0:
        if mood in ("happy", "smug", "crazy"):
            pen.curve(mx - 44, my - 6, mx + 44, my - 6 - (12 if mood == "smug" else 0), 26, width=6)
        elif mood in ("angry",):
            pen.poly([(mx - 40, my - 8), (mx + 40, my - 8), (mx + 40, my + 14), (mx - 40, my + 14)], fill=(255, 255, 255), width=5)
            pen.poly([(mx - 40, my + 3), (mx + 40, my + 3)], width=3, closed=False)
        elif mood in ("sad", "worried", "deadinside", "tired"):
            pen.curve(mx - 34, my + 6, mx + 34, my + 6, -16 if mood != "deadinside" else 0, width=6)
        elif mood == "shock":
            pen.blob(mx, my, 14, 18, (90, 20, 30), width=5, n=20, amp=0.5)
        else:
            pen.curve(mx - 30, my, mx + 30, my, 6, width=6)
    else:
        w_, h_ = (30, 16) if mouth == 1 else (44, 38)
        if mood in ("happy", "crazy"):
            h_ += 6
        if mood == "angry" and mouth == 2:
            w_ += 10
        pen.blob(mx, my, w_, h_, (90, 20, 30), width=5, n=26, amp=0.6)
        if mouth == 2:
            pen.blob(mx + 4, my + h_ * 0.5, w_ * 0.55, h_ * 0.3, (225, 95, 105), width=0, amp=0.4)
            if mood in ("angry", "happy", "crazy"):
                pen.poly([(mx - w_ * 0.7, my - h_ * 0.62), (mx + w_ * 0.7, my - h_ * 0.62), (mx + w_ * 0.6, my - h_ * 0.35),
                          (mx - w_ * 0.6, my - h_ * 0.35)], fill=(255, 255, 255), width=0, amp=0.4)
    if look.get("mustache"):
        mcol = hexc(look.get("mustache") if isinstance(look.get("mustache"), str) else None, hairc)
        pen.blob(mx - f * 4, my - 30, 52, 15, mcol, width=4, lumps=[(6, 0.12, 0)], amp=0.8)
    if look.get("stubble"):
        srng = np.random.default_rng(seed_of("stub", cid))
        for _ in range(40):
            a = srng.uniform(0.15 * math.pi, 0.85 * math.pi)
            rr = srng.uniform(0.55, 0.92)
            pen.dot(hx + math.cos(a) * hrx * rr, hy + math.sin(a) * hry * rr, 2.2, (90, 80, 75))
    if look.get("glasses"):
        for ex in exs:
            pen.blob(ex, eye_y, er + 12, er + 10, None, width=5, n=28, amp=0.5)
        pen.poly([(exs[0] + er + 10, eye_y - 4), (exs[1] - er - 10, eye_y - 4)], width=5, closed=False)

    # hair on top
    def cap(lo, hi, drop):
        arc = [(x, y) for (x, y) in head_pts if y < hy - drop]
        arc.sort(key=lambda p: math.atan2(p[1] - hy, p[0] - hx))
        return [(x + (x - hx) * 0.06, y - 10) for x, y in arc]
    if hair == "short" or hair == "long" or hair == "pony" or hair == "bun":
        arc = cap(0, 0, hry * 0.25)
        fringe = []
        n = 7
        for j in range(n + 1):
            t = j / n
            x = arc[-1][0] + (arc[0][0] - arc[-1][0]) * t
            fringe.append((x, hy - hry * 0.25 + (18 if j % 2 else -6)))
        pen.poly(arc + fringe, fill=hairc, width=6, amp=1.4)
        if hair == "bun":
            pen.blob(hx - f * 20, top_y - 40, 58, 50, hairc, width=6)
        if hair == "pony":
            pen.poly([(hx - f * hrx * 0.8, hy - 60), (hx - f * (hrx + 90), hy + 40), (hx - f * (hrx + 40), hy + 120),
                      (hx - f * hrx * 0.9, hy - 10)], fill=hairc, width=6)
    elif hair == "spiky":
        arc = cap(0, 0, hry * 0.3)
        spikes = []
        for j, (x, y) in enumerate(arc):
            if j % 3 == 1:
                spikes.append((x + (x - hx) * 0.25, y - 55 - (j % 2) * 10))
            else:
                spikes.append((x, y))
        pen.poly(spikes, fill=hairc, width=6, amp=1.4)
    elif hair == "hacked":  # home haircut gone wrong: tufts of random length with bald gaps
        arc = cap(0, 0, hry * 0.3)
        n = max(3, len(arc) // 6)
        for j in range(0, len(arc) - 2, n):
            seg = arc[j:j + max(2, n - 1)]
            up = [18, 78, 6, 46, 96][(j // n) % 5]
            root = [(hx + (x - hx) * 0.88, y + 26) for x, y in seg]  # rooted below the skull line
            pen.poly(root + [(x + (x - hx) * 0.12, y - up) for x, y in reversed(seg)], fill=hairc, width=6, amp=1.4)
    elif hair == "perm":
        prng = np.random.default_rng(seed_of("perm", cid))
        for _ in range(26):
            a = prng.uniform(math.pi * 1.0, math.pi * 2.0)
            rr = prng.uniform(0.95, 1.15)
            pen.blob(hx + math.cos(a) * hrx * rr, hy + math.sin(a) * hry * rr * 0.98, 42, 38, hairc, width=5, n=20, amp=0.8)
        for s in (-1, 1):
            pen.blob(hx + s * hrx * 1.02, hy + 10, 36, 50, hairc, width=5, n=20, amp=0.8)
    elif hair == "bald3":
        for k in (-1, 0, 1):
            x0 = hx + k * 26
            pen.curve(x0, top_y + 4, x0 + 18, top_y - 44, -10, width=4)
    elif hair == "cap":
        cc = hexc(look.get("cap_color"), (200, 50, 50))
        arc = cap(0, 0, hry * 0.35)
        pen.poly(arc + [(arc[-1][0], hy - hry * 0.35)], fill=cc, width=6)
        bx = hx + f * hrx * 0.2
        pen.poly([(bx, hy - hry * 0.38), (bx + f * 190, hy - hry * 0.32), (bx + f * 180, hy - hry * 0.22),
                  (bx, hy - hry * 0.25)], fill=cc, width=6)
    elif hair == "kolpak":  # tall cloth hat with a fur rim and a feather
        kc = hexc(look.get("cap_color"), (160, 40, 50))
        pen.poly([(hx - hrx * 0.86, hy - hry * 0.5), (hx - hrx * 0.62, top_y - 74), (hx + hrx * 0.62, top_y - 60),
                  (hx + hrx * 0.86, hy - hry * 0.5)], fill=kc, width=7)
        pen.curve(hx + f * hrx * 0.45, hy - hry * 0.66, hx + f * hrx * 1.0, top_y - 92, -30, width=11, color=(245, 245, 240))
        pen.blob(hx, hy - hry * 0.52, hrx * 1.05, 34, hexc(look.get("fur"), (96, 66, 44)), width=6, lumps=[(13, 0.06, 0)])
    elif hair == "beret":  # flat court hat with a feather
        pen.poly([(hx - hrx * 0.98, hy + 6), (hx - hrx * 0.9, hy - hry * 0.5), (hx - hrx * 0.62, hy - hry * 0.4)], fill=hairc, width=5)
        pen.poly([(hx + hrx * 0.98, hy + 6), (hx + hrx * 0.9, hy - hry * 0.5), (hx + hrx * 0.62, hy - hry * 0.4)], fill=hairc, width=5)
        pen.curve(hx - f * hrx * 0.3, top_y + 6, hx - f * hrx * 1.35, top_y - 40, -58, width=16, color=(250, 250, 246))
        pen.blob(hx, hy - hry * 0.68, hrx * 1.08, hry * 0.33, hexc(look.get("cap_color"), (60, 40, 90)), width=7, lumps=lump)
    elif hair == "helmet":  # open knight's helmet
        steel = hexc(look.get("cap_color"), (176, 184, 196))
        pen.poly([(hx - hrx * 1.08, hy + 40), (hx - hrx * 1.04, hy - hry * 0.45), (hx - hrx * 0.55, top_y - 12), (hx, top_y - 58),
                  (hx + hrx * 0.55, top_y - 12), (hx + hrx * 1.04, hy - hry * 0.45), (hx + hrx * 1.08, hy + 40),
                  (hx + hrx * 0.84, hy + 20), (hx + hrx * 0.8, hy - hry * 0.4), (hx - hrx * 0.8, hy - hry * 0.4),
                  (hx - hrx * 0.84, hy + 20)], fill=steel, width=7)
        if look.get("plume"):
            pen.curve(hx, top_y - 56, hx - f * hrx * 1.1, top_y - 6, -64, width=20, color=hexc(look["plume"], (210, 50, 50)))
    elif hair == "hardhat":
        cc = hexc(look.get("cap_color"), (245, 190, 40))
        arc = cap(0, 0, hry * 0.38)
        pen.poly(arc, fill=cc, width=7)
        pen.poly([(hx - hrx * 1.12, hy - hry * 0.4), (hx + hrx * 1.12, hy - hry * 0.4), (hx + hrx * 1.12, hy - hry * 0.28),
                  (hx - hrx * 1.12, hy - hry * 0.28)], fill=cc, width=6)
    elif hair == "scarf":  # headscarf
        sc = hexc(look.get("scarf_color"), (200, 70, 90))
        pen.blob(hx, hy - 30, hrx * 1.12, hry * 0.95, sc, width=6, lumps=lump, amp=1.2)
        pen.blob(hx, hy + 40, hrx * 0.78, hry * 0.78, skin, width=0, amp=0.5)
        pen.poly([(hx - 30, hy + hry * 0.85), (hx + 30, hy + hry * 0.85), (hx + 10, hy + hry * 1.1)], fill=sc, width=5)
    if look.get("crown"):  # sits on top of any hair
        gold = (250, 205, 60)
        w_, y_ = hrx * 0.72, top_y + 26
        pts = [(hx - w_, y_)] + [(hx - w_ * 1.12 + k * w_ * 0.56, y_ - (104 if k % 2 == 0 else 48)) for k in range(5)] + [(hx + w_, y_)]
        pen.poly(pts, fill=gold, width=7)
        for k in (0, 2, 4):
            pen.dot(hx - w_ * 1.12 + k * w_ * 0.56, y_ - 108, 11, (214, 58, 48))
    # held item in the front hand
    item = look.get("_item")
    if item:
        x, y, _ = hands[1]
        if item == "phone":
            pen.poly([(x - 18, y - 40), (x + 18, y - 40), (x + 18, y + 30), (x - 18, y + 30)], fill=(40, 40, 50), width=5)
        elif item == "cup":
            pen.poly([(x - 26, y - 34), (x + 26, y - 34), (x + 22, y + 26), (x - 22, y + 26)], fill=(240, 240, 235), width=5)
            pen.blob(x + f * 32, y - 6, 12, 16, None, width=5, n=16)
        elif item == "paper":
            pen.poly([(x - 40, y - 60), (x + 40, y - 54), (x + 36, y + 50), (x - 44, y + 44)], fill=(250, 250, 245), width=5)
            for k in range(4):
                pen.poly([(x - 28, y - 34 + k * 20), (x + 24, y - 30 + k * 20)], width=3, closed=False, color=(120, 120, 130))
        elif item == "banknote":
            pen.poly([(x - 56, y - 44), (x + 56, y - 38), (x + 54, y + 24), (x - 58, y + 18)], fill=(120, 175, 110), width=5)
            pen.blob(x, y - 10, 17, 17, (185, 215, 165), width=4, n=16)
        elif item == "remote":
            pen.poly([(x - 14, y - 50), (x + 14, y - 50), (x + 14, y + 30), (x - 14, y + 30)], fill=(30, 30, 35), width=4)
            pen.dot(x, y - 34, 6, (220, 50, 50))
        elif item == "mop":
            fy = FOOT - 2  # the head rests on the floor
            pen.poly([(x, y - 170), (x + f * 10, fy - 40)], width=8, closed=False, color=(160, 110, 60))
            for k in range(-3, 4):
                pen.curve(x + f * 10, fy - 44, x + f * 10 + k * 16, fy, k * 3, width=9, color=(150, 165, 185))
            pen.poly([(x + f * 10 - 24, fy - 52), (x + f * 10 + 24, fy - 52), (x + f * 10 + 24, fy - 36), (x + f * 10 - 24, fy - 36)], fill=(90, 130, 190), width=4)
        elif item in ("sword", "swords"):
            for dx in ((0,) if item == "sword" else (-f * 26, f * 26)):
                xx = x + dx
                pen.poly([(xx - 11, y - 18), (xx - 9, y - 250), (xx + f * 3, y - 282), (xx + 11, y - 250), (xx + 11, y - 18)],
                         fill=(214, 220, 228), width=5)
                pen.poly([(xx - 42, y - 16), (xx + 42, y - 16)], width=11, closed=False, color=(120, 86, 46))
                pen.poly([(xx, y - 14), (xx, y + 40)], width=11, closed=False, color=(120, 86, 46))
        elif item == "shovel":
            pen.poly([(x, y - 190), (x + f * 6, y + 150)], width=11, closed=False, color=(160, 110, 60))
            pen.poly([(x - 44, y + 140), (x + 56, y + 140), (x + 50, y + 235), (x + 6, y + 268), (x - 38, y + 235)],
                     fill=(150, 158, 170), width=6)
        elif item == "box":
            pen.poly([(x - 76, y - 82), (x + 76, y - 78), (x + 74, y + 46), (x - 78, y + 42)], fill=(206, 160, 104), width=6)
            pen.poly([(x, y - 80), (x - 2, y + 44)], width=12, closed=False, color=(170, 124, 74))
        elif item == "milk":  # carton with a smiling cow
            pen.poly([(x - 54, y - 112), (x + 54, y - 112), (x + 52, y + 46), (x - 54, y + 46)], fill=(248, 248, 244), width=6)
            pen.poly([(x - 54, y - 112), (x - 22, y - 156), (x + 22, y - 156), (x + 54, y - 112)], fill=(90, 150, 220), width=6)
            for s_ in (-1, 1):
                pen.blob(x + s_ * 38, y - 72, 12, 8, (60, 56, 56), width=3, n=12)
            pen.blob(x, y - 60, 30, 30, (255, 255, 255), width=4, n=20)
            pen.blob(x + 13, y - 70, 12, 13, (60, 56, 56), width=2, n=14)
            pen.dot(x - 11, y - 68, 4)
            pen.dot(x + 12, y - 68, 4, (255, 255, 255))
            pen.blob(x, y - 42, 21, 13, (245, 178, 182), width=3, n=16)
            pen.curve(x - 12, y - 45, x + 12, y - 45, 9, width=3)
        elif item == "towel":
            pen.poly([(x - 62, y - 26), (x + 62, y - 20), (x + 56, y + 168), (x - 66, y + 160)], fill=(244, 170, 190), width=6)
            for yy in (112, 132):
                pen.poly([(x - 63, y + yy), (x + 57, y + yy + 6)], width=6, closed=False, color=(255, 248, 240))
        elif item == "thermometer":
            pen.poly([(x - 12, y + 10), (x - 12, y - 128), (x + 12, y - 128), (x + 12, y + 10)], fill=(250, 250, 250), width=5)
            pen.poly([(x, y - 8), (x, y - 96)], width=8, closed=False, color=(214, 58, 48))
            pen.blob(x, y - 142, 11, 18, (170, 178, 190), width=4, n=14)
        elif item == "slab":  # stone tile
            pen.poly([(x - 92, y - 96), (x + 84, y - 104), (x + 92, y + 40), (x - 84, y + 48)], fill=(226, 224, 220), width=7)
            pen.curve(x - 60, y - 60, x + 60, y + 10, 24, width=4, color=(168, 168, 176))
        elif item == "column":
            pen.poly([(x - 34, y - 330), (x + 34, y - 330), (x + 30, y + 90), (x - 30, y + 90)], fill=(206, 120, 98), width=7)
            for yy in (-352, 88):
                pen.poly([(x - 54, y + yy), (x + 54, y + yy), (x + 54, y + yy + 34), (x - 54, y + yy + 34)], fill=(232, 226, 214), width=6)
        elif item == "sack":
            pen.blob(x, y + 26, 74, 84, (178, 140, 92), width=7, lumps=[(3, 0.06, 0.5)])
            pen.poly([(x - 28, y - 50), (x + 28, y - 50), (x + 40, y - 92), (x - 40, y - 92)], fill=(178, 140, 92), width=6)
        elif item == "wrench":
            pen.poly([(x, y + 40), (x + f * 8, y - 110)], width=17, closed=False, color=(150, 158, 170))
            pen.blob(x + f * 9, y - 130, 30, 30, (150, 158, 170), width=6, n=20)
            pen.poly([(x + f * 9 - 11, y - 168), (x + f * 9 + 11, y - 168), (x + f * 9 + 9, y - 132), (x + f * 9 - 9, y - 132)],
                     fill=(236, 238, 240), width=5)
        elif item == "scissors":
            for s_ in (-1, 1):
                pen.poly([(x + s_ * 14, y - 8), (x - s_ * 20, y - 128)], width=9, closed=False, color=(168, 176, 188))
                pen.blob(x + s_ * 20, y + 14, 19, 23, None, width=8, n=18)
        elif item == "colander":
            pen.poly([(x - 92, y - 60), (x + 92, y - 60), (x + 58, y + 40), (x - 58, y + 40)], fill=(196, 202, 210), width=7)
            pen.poly([(x - 112, y - 60), (x + 112, y - 60)], width=11, closed=False, color=(140, 148, 160))
            for a in range(3):
                for b in range(4):
                    pen.dot(x - 48 + b * 32, y - 36 + a * 26, 6)
        elif item == "spoon":
            pen.poly([(x, y + 20), (x + f * 10, y - 90)], width=7, closed=False, color=(160, 110, 60))
            pen.blob(x + f * 12, y - 110, 22, 30, (160, 110, 60), width=5)
    for x, y, side in hands:
        pen.blob(x, y, 20, 20, skin, width=5, n=20, amp=0.7)
    if mood == "sad":
        pen.blob(exs[0] - 6, eye_y + er + 26, 9, 14, (120, 180, 255), width=3, n=16, amp=0.3)
    if mood == "angry" and look.get("steam", True):
        for s in (-1, 1):
            pen.curve(hx + s * hrx * 0.9, top_y + 30, hx + s * hrx * 1.15, top_y - 40, -s * 18, width=5, color=(150, 150, 150))
    return img


# ---------------------------------------------------------------- backgrounds
WALLS = {"kitchen": (247, 226, 170), "room": (196, 214, 236), "classroom": (226, 236, 214), "office": (222, 222, 230),
         "shop": (245, 236, 220), "street": (150, 205, 240), "bus": (226, 222, 200), "urzad": (228, 220, 200),
         "plain": (243, 239, 230), "night": (40, 44, 70), "bathroom": (200, 228, 236), "stairs": (210, 196, 176), "park": (160, 215, 245),
         "castle": (206, 198, 186), "field": (176, 220, 244), "forest": (190, 220, 190), "road": (44, 52, 84),
         "manor": (236, 220, 188), "river": (186, 222, 240), "garage": (206, 212, 214), "salon": (244, 214, 220),
         "clinic": (214, 236, 232)}
FLOORS = {"kitchen": (200, 160, 120), "street": (150, 150, 155), "park": (120, 190, 100), "night": (30, 30, 45),
          "castle": (150, 140, 130), "field": (190, 196, 96), "forest": (104, 142, 80), "road": (70, 74, 70),
          "manor": (156, 112, 74), "river": (214, 196, 140), "garage": (142, 144, 148), "clinic": (188, 206, 206),
          "bus": (120, 120, 125), "stairs": (170, 150, 130), "urzad": (180, 170, 150)}


def set_format(fmt):
    """"short": 1080x1920 portrait. "long": a 3072-wide stage, cropped to 16:9 below row Y0 and encoded at 1920x1080."""
    global W, Y0, OUT, TXT
    if fmt == "long":
        W, Y0, OUT, TXT = 3072, H - 3072 * 9 // 16, (1920, 1080), 1.25
    else:
        W, Y0, OUT, TXT = 1080, 0, (1080, 1920), 1.0


def draw_background(bg, boil, opts):
    """Room at W x H. A wide stage keeps the portrait room in the middle and extends it with its mirror image
    (drawn without any text) on both sides, so the seams continue the same lines."""
    global W
    if W == 1080:
        return _room(bg, boil, opts)
    wide = W
    try:
        W = 1080
        mid = _room(bg, boil, dict(opts, _noprops=True))
        side = _room(bg, boil, dict(opts, _notext=True, _noprops=True))
    finally:
        W = wide
    img = Image.new("RGB", (W, H))
    ox = (W - 1080) // 2
    m = ImageOps.mirror(side)
    img.paste(m.crop((1080 - ox, 0, 1080, H)), (0, 0))
    img.paste(m.crop((0, 0, W - ox - 1080, H)), (ox + 1080, 0))
    img.paste(mid, (ox, 0))
    # props on the whole stage (room coordinates, shifted to the middle); a tree goes to the right edge
    lay = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
    props(Pen(lay, np.random.default_rng(seed_of("props", bg, boil)), ox=-ox), bg, dict({"tree_x": W - ox - 230}, **opts))
    lay = lay.resize((W, H), Image.LANCZOS)
    img.paste(lay, (0, 0), lay)
    return img


def props(pen, bg, opts):
    """Optional props drawn last (so the room's own strokes keep the same shake on every variant)."""
    if bg == "bathroom" and not opts.get("_notext"):
        pen.poly([(130, 1250), (950, 1250), (900, 1560), (180, 1560)], fill=(250, 250, 252), width=8)
        pen.poly([(160, 1290), (920, 1290)], width=5, closed=False, color=(90, 160, 220))
        if opts.get("fish", True):
            pen.blob(560, 1255, 120, 52, (150, 160, 120), width=6, rot=-0.12)
            pen.poly([(670, 1240), (750, 1190), (745, 1300)], fill=(150, 160, 120), width=6)
            pen.dot(480, 1238, 9)
            pen.curve(445, 1268, 470, 1272, 6, width=4)
    if opts.get("tree") and not opts.get("_notext"):
        x, base = opts.get("tree_x", 1010), FLOOR - 60
        pen.poly([(x - 12, base), (x - 12, base - 70), (x + 12, base - 70), (x + 12, base)], fill=(120, 80, 50), width=5)
        for k, (w, h) in enumerate([(170, 190), (135, 170), (95, 150)]):
            yb = base - 60 - k * 140
            pen.poly([(x - w, yb), (x, yb - h - 60), (x + w, yb)], fill=(50, 140, 70), width=6)
        lit = opts.get("lights", True)
        for k in range(14):
            lx = x + math.sin(k * 2.3) * (130 - k * 7)
            ly = base - 90 - k * 30
            pen.dot(lx, ly, 11, [(240, 60, 60), (250, 210, 60), (70, 140, 240)][k % 3] if lit else (110, 110, 110))
        star = [(x + (40 if k % 2 == 0 else 17) * math.sin(k * math.pi / 5),
                 base - 560 - (40 if k % 2 == 0 else 17) * math.cos(k * math.pi / 5)) for k in range(10)]
        pen.poly(star, fill=(255, 220, 90), width=5)
    if opts.get("table") and not opts.get("_notext"):
        pen.poly([(40, 1330), (1040, 1330), (1060, 1420), (20, 1420)], fill=(252, 252, 248), width=7)
        for k in range(5):
            px = 140 + k * 200
            pen.blob(px, 1360, 62, 20, (235, 235, 240), width=5)
            pen.blob(px, 1356, 34, 10, [(200, 120, 60), (230, 200, 120), (150, 60, 60), (240, 240, 230), (120, 90, 60)][k], width=3)
        pen.poly([(20, 1420), (1060, 1420), (1040, FLOOR - 40), (40, FLOOR - 40)], fill=(160, 110, 70), width=6)


def _room(bg, boil, opts):
    """Room drawings at 1x size W x H (drawn at SS and reduced)."""
    rng = np.random.default_rng(seed_of("bg", bg, boil))
    img = Image.new("RGB", (W * SS, H * SS), hexc(opts.get("wall"), WALLS.get(bg, WALLS["plain"])))
    pen = Pen(img, rng)
    wall = hexc(opts.get("wall"), WALLS.get(bg, WALLS["plain"]))
    floor = hexc(opts.get("floor"), FLOORS.get(bg, tuple(max(0, c - 55) for c in wall)))
    pen.poly([(-20, FLOOR - 60), (W + 20, FLOOR - 70), (W + 20, H + 20), (-20, H + 20)], fill=floor, width=7)
    notext = opts.get("_notext")
    sign = None if notext else opts.get("sign")
    if bg == "kitchen":
        for y in range(380, FLOOR - 120, 90):
            pen.poly([(0, y), (W, y + 4)], width=2, closed=False, color=tuple(c - 25 for c in wall))
        pen.poly([(780, 700), (1010, 700), (1010, FLOOR - 64), (780, FLOOR - 64)], fill=(240, 244, 248), width=7)
        pen.poly([(780, 1000), (1010, 1000)], width=6, closed=False)
        pen.poly([(805, 760), (805, 900)], width=8, closed=False)
        pen.poly([(805, 1040), (805, 1140)], width=8, closed=False)
        pen.poly([(90, 420), (420, 420), (420, 700), (90, 700)], fill=(40, 50, 90) if opts.get("night") else (170, 220, 250), width=7)
        pen.poly([(255, 420), (255, 700)], width=6, closed=False)
        pen.poly([(-20, 1180), (520, 1180), (520, FLOOR - 64), (-20, FLOOR - 64)], fill=(170, 110, 70), width=7)
        pen.blob(150, 1140, 70, 40, (90, 90, 100), width=6)
    elif bg == "room":
        pen.poly([(620, 420), (960, 420), (960, 760), (620, 760)], fill=(40, 50, 90) if opts.get("night") else (170, 220, 250), width=7)
        pen.poly([(790, 420), (790, 760)], width=6, closed=False)
        pen.poly([(120, 430), (360, 450), (350, 760), (110, 740)], fill=(90, 150, 220), width=6)
        if opts.get("poster") and not notext:
            pen.d.text((235 * SS, 600 * SS), opts["poster"], font=bang(110 * SS), fill=INK, anchor="mm")
        else:  # drawn star (the display font has no star glyph)
            star = [(235 + (70 if k % 2 == 0 else 30) * math.sin(k * math.pi / 5),
                     595 - (70 if k % 2 == 0 else 30) * math.cos(k * math.pi / 5)) for k in range(10)]
            pen.poly(star, fill=(255, 220, 90), width=6)
        pen.poly([(560, 1220), (1100, 1220), (1100, FLOOR - 40), (560, FLOOR - 40)], fill=(120, 90, 160), width=7)
        pen.blob(680, 1200, 90, 40, (250, 250, 250), width=6)
    elif bg == "classroom":
        pen.poly([(80, 360), (1000, 360), (1000, 820), (80, 820)], fill=(40, 90, 60), width=9)
        for k, t in enumerate([] if notext else opts.get("board", ["2 + 2 = ?", "sprawdzian!!!"])):
            pen.d.text((150 * SS, (430 + k * 120) * SS), t, font=hand(90 * SS), fill=(240, 240, 240))
        pen.poly([(-20, 1300), (360, 1300), (360, FLOOR - 40), (-20, FLOOR - 40)], fill=(190, 140, 90), width=7)
    elif bg == "office":
        pen.poly([(560, 1180), (1100, 1180), (1100, 1240), (560, 1240)], fill=(160, 120, 80), width=7)
        pen.poly([(700, 960), (960, 960), (960, 1160), (700, 1160)], fill=(50, 50, 60), width=7)
        pen.poly([(810, 1160), (850, 1160), (850, 1180), (810, 1180)], fill=(80, 80, 90), width=5)
        pen.poly([(100, 420), (330, 420), (330, 600), (100, 600)], fill=(250, 250, 250), width=6)
        pen.curve(120, 560, 310, 460, -20, width=6, color=(220, 60, 60))
    elif bg == "shop":
        for y in (420, 640, 860):
            pen.poly([(0, y), (W, y + 6)], width=8, closed=False)
            for k in range(9):
                x = 40 + k * 120 + rng.uniform(-8, 8)
                col = [(230, 80, 70), (90, 170, 90), (240, 200, 70), (90, 140, 220)][k % 4]
                pen.poly([(x, y - 120), (x + 80, y - 120), (x + 80, y - 6), (x, y - 6)], fill=col, width=5)
        pen.poly([(560, 1200), (1100, 1200), (1100, FLOOR - 40), (560, FLOOR - 40)], fill=(150, 100, 70), width=7)
    elif bg == "street":
        for k, (x, w, h) in enumerate([(-20, 300, 760), (300, 260, 600), (580, 320, 820), (920, 220, 660)]):
            col = [(230, 200, 160), (200, 180, 210), (240, 220, 140), (180, 200, 190)][k]
            pen.poly([(x, FLOOR - 70 - h), (x + w, FLOOR - 70 - h), (x + w, FLOOR - 70), (x, FLOOR - 70)], fill=col, width=7)
            for r in range(3):
                for c in range(2):
                    wx, wy = x + 50 + c * (w / 2 - 20), FLOOR - 70 - h + 70 + r * 170
                    if wy < FLOOR - 200:
                        pen.poly([(wx, wy), (wx + 70, wy), (wx + 70, wy + 90), (wx, wy + 90)], fill=(250, 240, 180), width=5)
        pen.blob(900, 260, 70, 70, (255, 220, 80), width=6)
    elif bg == "bus":
        for k in range(3):
            x = 60 + k * 340
            pen.poly([(x, 420), (x + 280, 420), (x + 280, 760), (x, 760)], fill=(170, 220, 250), width=7)
        pen.poly([(540, 300), (540, FLOOR - 60)], width=12, closed=False, color=(230, 190, 40))
        pen.poly([(0, 300), (W, 300)], width=10, closed=False, color=(230, 190, 40))
    elif bg == "urzad":
        pen.poly([(40, 900), (1040, 900), (1040, FLOOR - 60), (40, FLOOR - 60)], fill=(170, 140, 110), width=8)
        pen.poly([(300, 1010), (780, 1010), (780, 1150), (300, 1150)], fill=(250, 250, 245), width=7)
        if not notext:
            pen.d.text((540 * SS, 1080 * SS), opts.get("sign", "OKIENKO 3"), font=bang(96 * SS), fill=INK, anchor="mm")
        sign = None
        pen.poly([(820, 560), (1000, 560), (1000, 760), (820, 760)], fill=(250, 250, 250), width=6)
        pen.blob(910, 660, 70, 70, None, width=5)
        pen.poly([(910, 660), (910, 610)], width=5, closed=False)
        pen.poly([(910, 660), (950, 680)], width=5, closed=False)
    elif bg == "bathroom":
        for y in range(380, FLOOR - 100, 110):
            pen.poly([(0, y), (W, y + 3)], width=2, closed=False, color=(160, 190, 200))
        for x in range(60, W, 110):
            pen.poly([(x, 380), (x + 3, FLOOR - 70)], width=2, closed=False, color=(160, 190, 200))
        pen.poly([(700, 480), (940, 480), (940, 760), (700, 760)], fill=(210, 230, 245), width=7)
        pen.blob(150, 700, 50, 30, (250, 250, 250), width=5)
    elif bg == "stairs":
        for k in range(7):
            y = 520 + k * 120
            pen.poly([(560 + k * 70, y), (1100, y)], width=7, closed=False)
        pen.poly([(80, 600), (330, 600), (330, FLOOR - 64), (80, FLOOR - 64)], fill=(150, 100, 70), width=7)
        pen.dot(300, 1060, 12)
    elif bg == "park":
        for x, r in ((160, 170), (900, 200)):
            pen.poly([(x - 25, FLOOR - 70), (x - 20, FLOOR - 420), (x + 20, FLOOR - 420), (x + 25, FLOOR - 70)], fill=(140, 90, 60), width=6)
            pen.blob(x, FLOOR - 520, r, r * 0.85, (90, 170, 80), width=7, lumps=[(5, 0.08, 1.0)])
        pen.blob(820, 330, 80, 80, (255, 220, 80), width=6)
    elif bg == "castle":
        for r_, y in enumerate(range(360, FLOOR - 60, 130)):
            pen.poly([(0, y), (W, y + 4)], width=3, closed=False, color=tuple(c - 28 for c in wall))
            for x in range(90 + (r_ % 2) * 110, W, 220):
                pen.poly([(x, y), (x + 2, y + 130)], width=3, closed=False, color=tuple(c - 28 for c in wall))
        for x in (190, 890):
            sky = (40, 50, 90) if opts.get("night") else (170, 220, 250)
            pen.poly([(x - 80, 860), (x - 80, 580), (x - 56, 500), (x, 455), (x + 56, 500), (x + 80, 580), (x + 80, 860)], fill=sky, width=8)
            pen.poly([(x, 455), (x, 860)], width=6, closed=False)
            pen.poly([(x - 80, 660), (x + 80, 660)], width=6, closed=False)
        pen.poly([(455, 420), (625, 420), (625, 860), (540, 930), (455, 860)], fill=hexc(opts.get("banner"), (196, 48, 52)), width=8)
        pen.poly([(540, 520), (590, 620), (540, 740), (490, 620)], fill=(250, 245, 235), width=6)
    elif bg == "field":
        for x, r in ((180, 300), (620, 380), (1000, 260)):
            pen.blob(x, FLOOR - 40, r, r * 0.42, (150, 190, 100), width=6)
        pen.poly([(-20, FLOOR - 62), (W + 20, FLOOR - 72), (W + 20, H + 20), (-20, H + 20)], fill=floor, width=7)
        pen.blob(850, 340, 92, 92, (255, 214, 60), width=7)
        for k in range(10):
            a = k * math.pi / 5
            pen.poly([(850 + 118 * math.cos(a), 340 + 118 * math.sin(a)), (850 + 158 * math.cos(a), 340 + 158 * math.sin(a))],
                     width=8, closed=False, color=(240, 180, 40))
        for x in range(60, W, 150):
            pen.curve(x, FLOOR + 90, x + 26, FLOOR + 40, -16, width=5, color=(140, 150, 60))
        if opts.get("tents"):
            for x, w, c in ((150, 190, (238, 232, 214)), (560, 170, (206, 80, 70)), (930, 200, (238, 232, 214))):
                pen.poly([(x - w, FLOOR - 64), (x, FLOOR - 64 - w * 1.5), (x + w, FLOOR - 64)], fill=c, width=8)
                pen.poly([(x - 34, FLOOR - 64), (x, FLOOR - 64 - w * 0.75), (x + 34, FLOOR - 64)], fill=(90, 74, 60), width=6)
    elif bg in ("forest", "road"):
        leaf, trunk = ((84, 140, 76), (120, 82, 54)) if bg == "forest" else ((34, 60, 58), (40, 38, 44))
        for x, h_ in ((60, 900), (330, 780), (560, 860), (800, 760), (1020, 920)):
            pen.poly([(x - 24, FLOOR - 66), (x - 18, FLOOR - 380), (x + 18, FLOOR - 380), (x + 24, FLOOR - 66)], fill=trunk, width=6)
            for k in range(3):
                w_ = 170 - k * 42
                yb = FLOOR - 300 - k * (h_ - 380) / 3.2
                pen.poly([(x - w_, yb), (x, yb - 240), (x + w_, yb)], fill=leaf, width=7)
        if bg == "road":
            pen.blob(840, 360, 78, 78, (250, 245, 200), width=5)
            for _ in range(16):
                pen.dot(rng.uniform(0, W), rng.uniform(300, 620), rng.uniform(2, 5), (250, 250, 220))
    elif bg == "manor":
        for y in range(420, FLOOR - 60, 120):
            pen.poly([(0, y), (W, y + 5)], width=5, closed=False, color=(196, 170, 126))
        pen.poly([(120, 480), (400, 480), (400, 780), (120, 780)], fill=(170, 220, 250), width=8)
        pen.poly([(260, 480), (260, 780)], width=6, closed=False)
        pen.blob(800, 580, 96, 70, (150, 104, 66), width=7)  # antlers on a board
        for s_ in (-1, 1):
            pen.curve(800 + s_ * 20, 560, 800 + s_ * 170, 410, 40, width=13, color=(226, 206, 170))
            pen.curve(800 + s_ * 100, 510, 800 + s_ * 96, 400, 10, width=11, color=(226, 206, 170))
        pen.poly([(330, 1270), (760, 1270), (760, 1320), (330, 1320)], fill=(150, 100, 60), width=7)
        for x in (370, 720):
            pen.poly([(x, 1320), (x, FLOOR - 50)], width=16, closed=False, color=(120, 80, 50))
        pen.poly([(500, 1180), (560, 1180), (552, 1268), (508, 1268)], fill=(222, 176, 70), width=6)
    elif bg == "river":
        pen.poly([(-20, 1120), (W + 20, 1110), (W + 20, FLOOR - 66), (-20, FLOOR - 62)], fill=(96, 150, 190), width=7)
        for k in range(9):
            x = (k * 263) % W
            pen.curve(x, 1190 + k * 44, x + 110, 1190 + k * 44, -18, width=5, color=(190, 220, 236))
        for x, w, h_ in ((60, 190, 210), (300, 130, 330), (470, 220, 180), (720, 120, 380), (880, 230, 230)):
            pen.poly([(x, 1118), (x, 1118 - h_), (x + w / 2, 1118 - h_ - 90), (x + w, 1118 - h_), (x + w, 1118)], fill=(214, 176, 140), width=6)
        if opts.get("boat"):
            pen.poly([(110, 1420), (970, 1410), (880, 1590), (200, 1596)], fill=(140, 92, 56), width=9)
            pen.poly([(540, 1416), (540, 1000)], width=14, closed=False, color=(110, 72, 44))
            pen.poly([(556, 1020), (800, 1310), (556, 1330)], fill=(246, 240, 224), width=7)
    elif bg == "garage":
        for k in range(6):  # tools on the wall
            x = 90 + k * 62
            pen.poly([(x, 460), (x + 4, 580 + (k % 3) * 30)], width=13, closed=False, color=(120, 126, 136))
            pen.blob(x, 452, 19, 19, (120, 126, 136), width=5, n=18)
        pen.poly([(60, 420), (440, 420)], width=9, closed=False, color=(150, 100, 60))
        for k in range(3):  # tyres
            pen.blob(120, FLOOR - 110 - k * 92, 108, 50, (58, 58, 64), width=7)
            pen.blob(120, FLOOR - 120 - k * 92, 48, 18, (120, 122, 128), width=5)
        car = hexc(opts.get("car"), (214, 72, 60))
        pen.poly([(420, 1290), (560, 1090), (860, 1080), (985, 1280)], fill=(190, 226, 244), width=8)
        pen.poly([(705, 1086), (712, 1284)], width=8, closed=False)
        pen.poly([(330, 1300), (430, 1280), (1100, 1276), (1100, 1520), (330, 1530)], fill=car, width=9)
        pen.poly([(330, 1300), (430, 1282), (330, 1030), (262, 1052)], fill=car, width=8)  # open bonnet
        pen.blob(372, 1372, 34, 30, (255, 240, 170), width=6)
        for x in (510, 930):
            pen.blob(x, 1532, 98, 94, (50, 50, 56), width=8)
            pen.blob(x, 1532, 44, 42, (190, 194, 200), width=6)
    elif bg == "salon":
        for x in (90, 600):
            pen.poly([(x, 440), (x + 350, 440), (x + 350, 960), (x, 960)], fill=(206, 232, 242), width=10)
            pen.poly([(x + 60, 900), (x + 200, 520)], width=6, closed=False, color=(240, 250, 252))
            for k in range(4):
                pen.blob(x + 40 + k * 90, 418, 20, 20, (255, 236, 150), width=5, n=18)
        pen.poly([(-20, 1080), (1100, 1080), (1100, 1140), (-20, 1140)], fill=(250, 246, 240), width=7)
        for k, (x, h_, c) in enumerate([(70, 120, (120, 180, 210)), (150, 90, (240, 190, 90)), (225, 140, (180, 120, 190)),
                                        (850, 110, (120, 190, 140)), (930, 150, (226, 100, 110)), (1010, 90, (120, 180, 210))]):
            pen.poly([(x, 1080), (x, 1080 - h_), (x + 48, 1080 - h_), (x + 48, 1080)], fill=c, width=5)
        pen.poly([(400, 1220), (700, 1220), (690, 1430), (410, 1430)], fill=(60, 60, 70), width=8)
        pen.poly([(550, 1430), (550, FLOOR - 60)], width=22, closed=False, color=(150, 155, 165))
        pen.blob(550, FLOOR - 52, 130, 22, (150, 155, 165), width=6)
    elif bg == "clinic":
        pen.poly([(90, 440), (330, 440), (330, 740), (90, 740)], fill=(250, 250, 250), width=7)  # tooth poster
        pen.poly([(140, 540), (170, 500), (210, 520), (250, 500), (280, 540), (262, 610), (248, 690), (224, 640), (196, 640),
                  (172, 690), (158, 610)], fill=(255, 255, 255), width=7)
        pen.curve(182, 566, 238, 566, 18, width=5)
        pen.poly([(1010, 360), (840, 470), (700, 430)], width=14, closed=False, color=(150, 160, 170))
        pen.blob(660, 450, 84, 46, (240, 244, 246), width=7, rot=0.35)
        pen.blob(650, 474, 52, 22, (255, 246, 170), width=5, rot=0.35)
        ch = (92, 176, 178)
        pen.poly([(330, 1390), (720, 1390), (1000, 1080), (1050, 1130), (790, 1480), (330, 1490)], fill=ch, width=9)
        pen.poly([(560, 1490), (640, 1490), (660, FLOOR - 60), (540, FLOOR - 60)], fill=(170, 180, 186), width=7)
        pen.poly([(-20, 1160), (220, 1160), (220, 1200), (-20, 1200)], fill=(250, 250, 250), width=6)
        for k in range(4):
            pen.poly([(40 + k * 40, 1156), (52 + k * 40, 1090)], width=6, closed=False, color=(140, 150, 160))
    elif bg == "night":
        for _ in range(30):
            pen.dot(rng.uniform(0, W), rng.uniform(0, FLOOR - 300), rng.uniform(2, 5), (250, 250, 220))
        pen.blob(820, 360, 80, 80, (250, 245, 200), width=5)
    if not opts.get("_noprops"):
        props(pen, bg, opts)
    if sign:  # on the wall below the speech-bubble band
        pen.poly([(300, 700), (780, 700), (780, 830), (300, 830)], fill=(250, 250, 245), width=7)
        pen.d.text((540 * SS, 765 * SS), sign, font=bang(90 * SS), fill=INK, anchor="mm")
    return img.resize((W, H), Image.LANCZOS)


# ---------------------------------------------------------------- overlays
def text_block(text, fnt, maxw, d):
    words, lines, cur = text.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if d.textlength(t, font=fnt) <= maxw or not cur:
            cur = t
        else:
            lines.append(cur); cur = w
    if cur:
        lines.append(cur)
    return lines


def bubble_layout(text, shout, maxw=660):
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    size = int((80 if shout else 78) * TXT)
    while True:
        f = bang(size) if shout else hand(size)
        disp = text.upper() if shout else text
        lines = text_block(disp, f, maxw * (1.0 if TXT == 1 else 1.6), d)
        if len(lines) <= 3 or size < 50:
            break
        size -= 6
    lh = int(size * (1.02 if shout else 1.1))
    tw = max(d.textlength(l, font=f) for l in lines)
    return f, lines, lh, tw


def draw_bubble(text, nwords, shout, tail_to, center, boil, narrator=False):
    """Speech bubble with the first `nwords` words shown: (RGBA image, (x, y) where to paste it on the frame)."""
    f, lines, lh, tw = bubble_layout(text, shout, 860 if narrator else 660)  # the narrator box may span the frame
    bw, bh = tw + 90, lh * len(lines) + 70
    cx, cy = center
    if not narrator:
        cx = min(max(cx, bw / 2 + 30), W - 150 - bw / 2 + 120)
    x0, x1 = cx - bw * 0.78 - 12, cx + bw * 0.78 + 12
    y0, y1 = cy - bh * 0.9 - 12, cy + bh * 0.9 + 12
    if tail_to:
        x0, x1 = min(x0, tail_to[0] - 24), max(x1, tail_to[0] + 24)
        y1 = max(y1, tail_to[1] + 24)
    x0, y0, x1, y1 = int(x0), int(y0), int(x1) + 1, int(y1) + 1
    img = Image.new("RGBA", ((x1 - x0) * SS, (y1 - y0) * SS), (0, 0, 0, 0))
    rng = np.random.default_rng(seed_of("bub", text, boil))
    pen = Pen(img, rng, ox=x0, oy=y0)
    if narrator:
        pen.poly([(cx - bw / 2, cy - bh / 2), (cx + bw / 2, cy - bh / 2), (cx + bw / 2, cy + bh / 2), (cx - bw / 2, cy + bh / 2)],
                 fill=(255, 226, 90), width=7)
    elif shout:
        pts = []
        n = 26
        for i in range(n):
            a = 2 * math.pi * i / n
            r = 1.18 if i % 2 else 0.98
            pts.append((cx + bw * 0.58 * r * math.cos(a), cy + bh * 0.62 * r * math.sin(a)))
        if tail_to:
            pen.poly([(cx - 40, cy + bh * 0.45), (cx + 40, cy + bh * 0.45), tail_to], fill=(255, 255, 255), width=7)
        pen.poly(pts, fill=(255, 255, 255), width=7, amp=1.2)
    else:
        if tail_to:
            tx, ty = tail_to
            pen.poly([(cx - 34, cy + bh * 0.4), (cx + 34, cy + bh * 0.4), (tx, ty)], fill=(255, 255, 255), width=7)
        pen.blob(cx, cy, bw * 0.6, bh * 0.68, (255, 255, 255), width=7, amp=1.0)
        if tail_to:  # hide the tail's base line inside the bubble
            pen.blob(cx, cy + bh * 0.38, 44, 22, (255, 255, 255), width=0, amp=0.2)
    shown = 0
    y = cy - lh * len(lines) / 2 + (6 if shout else 0)
    meas = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    big = f.font_variant(size=f.size * SS)
    for ln in lines:
        x = cx - meas.textlength(ln, font=f) / 2
        for w in ln.split():
            if shown < nwords:
                pen.d.text(((x - x0) * SS, (y - y0) * SS), w, font=big, fill=INK)
            x += meas.textlength(w + " ", font=f); shown += 1
        y += lh
    return img.resize((x1 - x0, y1 - y0), Image.LANCZOS), (x0, y0)


def title_layer(text, accent):
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    size = 84
    while True:
        f = bang(size)
        lines = text_block(text.upper(), f, W * 0.86, d)
        if len(lines) <= 2 or size < 56:
            break
        size -= 6
    y = 105 + Y0
    for k, ln in enumerate(lines):
        w = d.textlength(ln, font=f)
        d.text(((W - w) / 2, y), ln, font=f, fill=accent if k == len(lines) - 1 else (255, 255, 255), stroke_width=9,
               stroke_fill=INK)
        y += size * 1.0
    return img


def impact_layer(text, scale, rot, color):
    f = bang(int(190 * scale))
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    lines = text_block(text.upper(), f, W * 0.9, d)
    lh = int(f.size * 0.95)
    tw = int(max(d.textlength(l, font=f) for l in lines)) + 60
    img = Image.new("RGBA", (tw, lh * len(lines) + 60), (0, 0, 0, 0))
    dd = ImageDraw.Draw(img)
    for k, ln in enumerate(lines):
        w = dd.textlength(ln, font=f)
        dd.text(((tw - w) / 2, 20 + k * lh), ln, font=f, fill=color, stroke_width=int(14 * scale), stroke_fill=INK)
    return img.rotate(rot, expand=True, resample=Image.BICUBIC)


def note_layer(text, boil):
    """Yellow fridge note shown after the last line (ep["note"]); "\\n" starts a new line, the last one is the signature."""
    *body, sign = text.split("\n")
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    f, fs = hand(64), hand(50)
    lines = [x for part in body for x in text_block(part, f, 600, d)]
    lh = 70
    w = int(max(d.textlength(x, font=f) for x in lines)) + 110
    h = lh * len(lines) + 115
    img = Image.new("RGBA", (w + 40, h + 40), (0, 0, 0, 0))
    dd = ImageDraw.Draw(img)
    j = np.random.default_rng(seed_of("note", text, boil)).normal(0, 3, 8)
    pts = [(20 + j[0], 20 + j[1]), (w + 20 + j[2], 20 + j[3]), (w + 20 + j[4], h + 20 + j[5]), (20 + j[6], h + 20 + j[7])]
    dd.polygon(pts, fill=(255, 226, 92))
    dd.line(pts + pts[:2], fill=INK, width=8, joint="curve")
    y = 40
    for x in lines:
        dd.text(((img.width - d.textlength(x, font=f)) / 2, y), x, font=f, fill=INK)
        y += lh
    dd.text((w - 25 - d.textlength(sign, font=fs), y + 2), sign, font=fs, fill=(190, 40, 40))
    return img.rotate(3, expand=True, resample=Image.BICUBIC)


def card_image(text, boil, color):
    rng = np.random.default_rng(seed_of("card", text, boil))
    img = Image.new("RGB", (W * SS, H * SS), color)
    pen = Pen(img, rng)
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    fs = int(150 * (1.6 if W > 1080 else 1))
    f = bang(fs)
    lines = text_block(text.upper(), f, W * 0.82, d)
    y = (Y0 + H) / 2 - len(lines) * fs / 2
    for ln in lines:
        w = d.textlength(ln, font=f)
        jx, jy = rng.normal(0, 3), rng.normal(0, 3)
        pen.d.text((((W - w) / 2 + jx) * SS, (y + jy) * SS), ln, font=bang(fs * SS), fill=(255, 255, 255),
                   stroke_width=int(fs / 12.5) * SS, stroke_fill=INK)
        y += fs
    return img.resize((W, H), Image.LANCZOS)


# ---------------------------------------------------------------- sounds (synthesized, no samples)
def sfx(name, seed=0):
    rng = np.random.default_rng(seed)
    t = lambda d: np.arange(int(d * SR)) / SR
    if name == "boom":
        tt = t(1.4)
        f = 70 * np.exp(-tt * 1.6) + 38
        ph = 2 * np.pi * np.cumsum(f) / SR
        y = np.sin(ph) * np.exp(-tt * 2.2) + 0.5 * np.sin(2 * ph) * np.exp(-tt * 4)
        y[: int(0.012 * SR)] += rng.normal(0, 0.8, int(0.012 * SR))
        return 0.55 * y
    if name == "pop":
        tt = t(0.09)
        return 0.35 * np.sin(2 * np.pi * np.cumsum(350 + 5000 * tt) / SR) * np.exp(-tt * 40)
    if name == "boing":
        tt = t(0.7)
        f = 180 + 120 * np.exp(-tt * 3) + 25 * np.sin(2 * np.pi * 14 * tt)
        return 0.3 * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt * 4)
    if name == "ding":
        tt = t(1.2)
        return 0.22 * sum(a * np.sin(2 * np.pi * fr * tt) * np.exp(-tt * dk) for fr, a, dk in
                          ((1318, 1, 3), (2637, 0.4, 5), (3950, 0.2, 7)))
    if name == "slap":
        tt = t(0.12)
        from scipy.signal import lfilter
        return 0.6 * lfilter([0.5], [1, -0.5], rng.normal(0, 1, len(tt))) * np.exp(-tt * 45)
    if name == "scratch":
        from scipy.signal import lfilter
        tt = t(0.45)
        x = rng.normal(0, 1, len(tt))
        y = lfilter([0.2], [1, -0.8], x) * np.sin(2 * np.pi * (6 + 20 * tt) * tt) ** 2
        return 0.5 * y * np.minimum(1, (0.45 - tt) * 8)
    if name == "crickets":
        tt = t(1.8)
        gate = ((tt * 3) % 1 < 0.18) * (np.sin(2 * np.pi * 60 * tt) > 0)
        return 0.06 * np.sin(2 * np.pi * 4300 * tt) * gate
    if name == "fail":  # three sad descending notes
        out = []
        for k, fr in enumerate((311, 294, 277, 262)):
            tt = t(0.35 if k < 3 else 0.9)
            v = 0.18 * np.sign(np.sin(2 * np.pi * fr * tt)) * np.exp(-tt * (2 if k == 3 else 4))
            from scipy.signal import lfilter
            out.append(lfilter([0.15], [1, -0.85], v))
        return np.concatenate(out)
    if name == "tada":
        tt = t(1.3)
        return 0.12 * sum(np.sin(2 * np.pi * fr * tt) for fr in (523, 659, 784, 1046)) * np.exp(-tt * 1.5) * np.minimum(1, tt * 30)
    if name == "whoosh":
        return whoosh(0.5, seed, 0.25)
    if name == "drill":  # buzzing power drill, three bursts
        tt = t(1.5)
        f = 95 + 8 * np.sin(2 * np.pi * 3 * tt)
        y = np.sign(np.sin(2 * np.pi * np.cumsum(f) / SR)) * 0.6 + 0.4 * np.sin(2 * np.pi * np.cumsum(f * 7.1) / SR)
        y += rng.normal(0, 0.25, len(tt))
        gate = np.clip(np.sin(2 * np.pi * tt / 0.5) * 6, 0, 1)
        return 0.16 * y * gate
    if name == "cluck":  # hen: three short notes and a long one
        out = []
        for d_, f0 in ((0.08, 620), (0.08, 640), (0.08, 610), (0.3, 760)):
            tt = t(d_)
            f = f0 * (1 + 0.45 * np.sin(np.pi * tt / d_))
            ph = 2 * np.pi * np.cumsum(f) / SR
            out += [0.2 * (np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.3 * np.sin(3 * ph)) * np.sin(np.pi * tt / d_) ** 0.5, np.zeros(int(0.07 * SR))]
        return np.concatenate(out)
    if name == "clang":  # metal on metal
        tt = t(0.9)
        return 0.2 * sum(np.sin(2 * np.pi * fr * tt) * np.exp(-tt * dk) for fr, dk in ((812, 7), (1370, 9), (2210, 12), (3480, 16)))
    if name == "tick":
        tt = t(0.05)
        return 0.3 * np.sin(2 * np.pi * 2000 * tt) * np.exp(-tt * 80)
    raise ValueError(f"unknown sound {name}")


def music(seconds, seed=0, bpm=112):
    """Light bouncy marimba-ish loop, quiet."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR) + SR
    out = np.zeros(n, np.float32)
    beat = 60 / bpm / 2
    prog = [[60, 64, 67], [57, 60, 64], [53, 57, 60], [55, 59, 62]]
    pat = [0, 2, 1, 2, 0, 2, 1, 0]
    tt = np.arange(int(0.35 * SR)) / SR
    k = 0
    while k * beat < seconds + 1:
        chord = prog[(k // 16) % 4]
        if rng.random() < 0.85:
            m = chord[pat[k % 8]] + (12 if k % 16 in (6, 14) else 0)
            f = 440 * 2 ** ((m - 69) / 12)
            note = (np.sin(2 * np.pi * f * tt) + 0.25 * np.sin(2 * np.pi * 4 * f * tt) * np.exp(-tt * 30)) * np.exp(-tt * 9)
            a = int(k * beat * SR)
            seg = out[a:a + len(note)]
            seg += note[:len(seg)].astype(np.float32) * 0.5
        if k % 4 == 0:  # soft bass
            f = 440 * 2 ** ((chord[0] - 24 - 69) / 12)
            bt = np.arange(int(0.5 * SR)) / SR
            b = np.sin(2 * np.pi * f * bt) * np.exp(-bt * 5)
            a = int(k * beat * SR)
            seg = out[a:a + len(b)]
            seg += b[:len(seg)].astype(np.float32) * 0.6
        k += 1
    out /= (np.abs(out).max() + 1e-9)
    return out[: int(seconds * SR)]


def repitch(wav, factor):
    """Same length, different pitch (factor 1.2 = higher): lets one narrator voice play several characters."""
    r = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", "-af",
                        f"asetrate={int(SR * factor)},aresample={SR},atempo={1 / factor:.4f}", "-f", "f32le", "-ac", "1", "-"],
                       input=wav.astype("<f4").tobytes(), capture_output=True, check=True)
    return np.frombuffer(r.stdout, dtype="<f4").astype(np.float32)


# ---------------------------------------------------------------- main
def ease(x):
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def render_cartoon(ep, epdir, out, fake=False):
    work = out / "_work"; (work / "tts").mkdir(parents=True, exist_ok=True)
    review = out / "review"; review.mkdir(exist_ok=True)
    lang = ep.get("lang", "pl")
    fmt = ep.get("format", "short")
    set_format(fmt)
    cast = ep["cast"]
    voices, shared = {}, {}  # characters with the same voice (apart from pitch) share one Voice; the speech model itself is always shared
    for cid, c in cast.items():
        cfg = {k: v for k, v in c.get("voice", {}).items() if k != "pitch"}
        key = json.dumps(cfg, sort_keys=True)
        if key not in shared:
            shared[key] = Voice({"voice": cfg, "lang": lang}, work / "tts", fake=fake)
        voices[cid] = shared[key]
    beats = ep["beats"]
    accent = hexc(ep.get("accent"), (255, 214, 60))
    scale = ep.get("char_scale", 1.0 if fmt == "long" else 1.18)

    # 1) timeline: voice every line, place sounds
    t = 0.0
    audio_parts = []      # (start, wav, gain)
    segments = []         # speech: (start, end, who, beat, line, rms envelope per frame)
    bt = []
    total_lines = sum(len(b.get("lines", [])) for b in beats)
    done = 0
    for bi, b in enumerate(beats):
        b0 = t
        if b.get("sfx"):
            audio_parts.append((t, sfx(b["sfx"], bi), 1.0))
        if b.get("card"):
            t += b.get("dur", 1.6)
            bt.append((b0, t, []))
            continue
        lines_t = []
        t += b.get("lead", 0.15)
        for li, ln in enumerate(b.get("lines", [])):
            who = ln["who"]
            say = ln.get("say", ln["text"])
            wav = voices[who].say(say) if not ln.get("silent") else np.zeros(int(SR * ln.get("dur", 1.0)), np.float32)
            pitch = float((cast[who].get("voice") or {}).get("pitch", 1.0))
            if pitch != 1.0 and not ln.get("silent"):
                wav = repitch(wav, pitch)
            done += 1
            print(f"line {done}/{total_lines} {who} ({len(wav) / SR:.1f}s)", flush=True)
            if ln.get("sfx") and ln.get("sfx_at", "start") == "start":
                audio_parts.append((t, sfx(ln["sfx"], seed_of(bi, li)), 1.0))
            if ln.get("boom"):
                audio_parts.append((t if ln.get("boom_at", "start") == "start" else t + len(wav) / SR, sfx("boom", li), 1.0))
            s = t + ln.get("delay", 0)
            audio_parts.append((s, wav, ln.get("gain", 1.0)))
            fl = max(1, int(SR / FPS))
            env = np.array([np.sqrt(np.mean(wav[k:k + fl] ** 2)) if k < len(wav) else 0 for k in range(0, len(wav), fl)])
            env = env / (env.max() + 1e-9)
            e = s + len(wav) / SR
            segments.append((s, e, who, bi, li, env))
            lines_t.append((s, e, ln))
            if ln.get("sfx") and ln.get("sfx_at") == "end":
                audio_parts.append((e, sfx(ln["sfx"], seed_of(bi, li)), 1.0))
            t = e + GAP + ln.get("pause", 0)
        t += b.get("hold", 0.2)
        bt.append((b0, t, lines_t))
    note_at = t if ep.get("note") else None
    if note_at is not None:
        audio_parts.append((note_at, sfx("pop", 0), 1.0))
    total = t + ep.get("tail", 0.4 if note_at is None else 1.7)
    reports = [r for v in shared.values() for r in v.report]
    (out / "qa.json").write_text(json.dumps({"lines": reports, "flagged": [r for r in reports if r["wer"] > 0.25]},
                                            ensure_ascii=False, indent=1), encoding="utf-8")

    # 2) mix
    n = int(total * SR) + SR
    vtrack = np.zeros(n, np.float32)
    for st, wav, g in audio_parts:
        a = int(st * SR)
        m = min(len(wav), n - a)
        vtrack[a:a + m] += wav[:m].astype(np.float32) * g
    if ep.get("music", True):
        bed = music(n / SR, seed=seed_of(ep.get("title", "")), bpm=ep.get("bpm", 112))
        bed = np.pad(bed, (0, max(0, n - len(bed))))[:n]
        speech = np.zeros(n, np.float32)
        for s, e, *_ in segments:
            speech[int(s * SR):int(e * SR)] = 1
        duck = 1 - 0.55 * np.convolve(speech, np.ones(int(0.25 * SR)) / (0.25 * SR), "same")
        vtrack += bed * ep.get("music_gain", 0.05) * duck
    fade = int(0.3 * SR); vtrack[-fade:] *= np.linspace(1, 0, fade)
    from scipy.io import wavfile
    wavfile.write(work / "mix.wav", SR, (np.clip(vtrack, -1, 1) * 32767).astype(np.int16))

    # 3) captions file (word timing split by length)
    srt, k = [], 1
    for s, e, ln in [x for _, _, lt in bt for x in lt]:
        txt = clean(ln["text"])
        if txt:
            srt.append(f"{k}\n{fmt_srt(s)} --> {fmt_srt(e)}\n{txt}\n"); k += 1
    (out / "captions.srt").write_text("\n".join(srt), encoding="utf-8")

    # 4) frames
    char_cache, bg_cache, bub_cache, title_cache = {}, {}, {}, {}

    def char_img(cid, mood, mouth, pose, face, boil, blink, item):
        key = (cid, mood, mouth, pose, face, boil, blink, item)
        if key not in char_cache:
            look = dict(cast[cid].get("look", {}), _id=cid, _item=item)
            im = draw_character(look, mood, mouth, pose, face, boil, blink)
            sz = (int(CW * scale * cast[cid].get("look", {}).get("size", 1.0)), int(CH * scale * cast[cid].get("look", {}).get("size", 1.0)))
            char_cache[key] = im.resize(sz, Image.LANCZOS)
        return char_cache[key]

    def bg_img(bi, boil):
        b = beats[bi]
        key = (json.dumps({k: b.get(k) for k in ("bg", "wall", "floor", "sign", "board", "poster", "night", "card", "color", "tree", "tree_x", "lights", "table", "fish",
                                                 "banner", "tents", "boat")}, ensure_ascii=False), boil)
        if key not in bg_cache:
            if b.get("card"):
                bg_cache[key] = card_image(b["card"], boil, hexc(b.get("color"), (230, 80, 60)))
            else:
                bg_cache[key] = draw_background(b.get("bg", "plain"), boil, b)
        return bg_cache[key]

    def char_states(bi, upto_line):
        """Mood/pose/item/face of each character in beat bi after applying lines up to index upto_line."""
        b = beats[bi]
        st = {}
        for c in b.get("chars", []):
            st[c["id"]] = {"mood": c.get("mood", "neutral"), "pose": c.get("pose", "idle"), "item": c.get("item"),
                           "face": c.get("face", "right" if c.get("x", 0.5) < 0.5 else "left"), "x": c.get("x", 0.5),
                           "y": c.get("y", 0)}
        for ln in b.get("lines", [])[:upto_line + 1]:
            if ln["who"] in st:
                for k_ in ("mood", "pose", "item", "face"):
                    if k_ in ln:
                        st[ln["who"]][k_] = ln[k_]
            for other, r in (ln.get("react") or {}).items():
                if other in st:
                    if isinstance(r, str):
                        st[other]["mood"] = r
                    else:
                        st[other].update(r)
        return st

    def head_point(st, cid):
        sc = scale * cast[cid].get("look", {}).get("size", 1.0)
        x = st["x"] * W
        hrx, hry, _ = HEADS.get(cast[cid].get("look", {}).get("head", "bean"), HEADS["bean"])
        hry *= cast[cid].get("look", {}).get("head_h", 1.0)
        top = FLOOR + st["y"] - CH * sc + (60) * sc
        top -= {"spiky": 55, "perm": 30, "bun": 60, "cap": 15}.get(cast[cid].get("look", {}).get("hair"), 0) * sc
        return x, top + hry * sc, top

    nframes = int(total * FPS)
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{OUT[0]}x{OUT[1]}", "-r", str(FPS),
        "-i", "-", "-i", str(work / "mix.wav"), "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-c:v", "libx264",
        "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-shortest", "-movflags", "+faststart", str(out / "video.mp4")], stdin=subprocess.PIPE)
    review_at = {int(((b0 + b1) / 2) * FPS): bi for bi, (b0, b1, _) in enumerate(bt)}
    thumb_frame = None
    thumb_at = int(total * ep.get("thumb_at", 0.35) * FPS)
    for fi in range(nframes):
        tt = fi / FPS
        bi = max(i for i, (b0, _, _) in enumerate(bt) if b0 <= tt + 1e-6)
        b0, b1, lines_t = bt[bi]
        b = beats[bi]
        boil = int(tt * BOIL_FPS) % BOIL
        frame = bg_img(bi, boil).copy()
        if not b.get("card"):
            # current line (speaking or the last finished one)
            cur = -1
            for k_, (s, e, ln) in enumerate(lines_t):
                if tt >= s - 0.02:
                    cur = k_
            st = char_states(bi, cur)
            speaking = None
            if cur >= 0:
                s, e, ln = lines_t[cur]
                if tt <= e + 0.05:
                    speaking = ln["who"]
            # camera: punch-in on the speaker of a "zoom" line
            zoom, zc = 1.0, (W / 2, H / 2)
            if cur >= 0 and lines_t[cur][2].get("zoom") and lines_t[cur][2]["who"] in st:
                s, e, ln = lines_t[cur]
                amt = ease((tt - s) / 0.14) * (1 if tt <= e + 0.25 else 0)
                z = ln["zoom"] if isinstance(ln["zoom"], (int, float)) and not isinstance(ln["zoom"], bool) else 1.5
                zoom = 1 + (z - 1) * amt
                hx_, hy_, _ = head_point(st[ln["who"]], ln["who"])
                zc = (hx_, hy_ + 60)
            shake = (0, 0)
            for s, e, ln in lines_t:
                if (ln.get("shake") or ln.get("boom")) and 0 <= tt - (s if ln.get("boom_at", "start") == "start" else e) < 0.35:
                    r_ = np.random.default_rng(fi)
                    shake = (int(r_.normal(0, 16)), int(r_.normal(0, 16)))
            # characters (speaker drawn last so they're in front)
            order = sorted(st, key=lambda c: (c == speaking, st[c]["x"]))
            for cid in order:
                c = st[cid]
                mouth, bob, dx = 0, 0, 0
                if cid == speaking:
                    s, e, ln = lines_t[cur]
                    seg = next(x for x in segments if x[3] == bi and x[4] == cur)
                    k_ = int((tt - seg[0]) * FPS)
                    v = seg[5][k_] if 0 <= k_ < len(seg[5]) else 0
                    mouth = 0 if v < 0.18 else (1 if v < 0.5 else 2)
                    bob = -int(8 * abs(math.sin(tt * math.pi * 4))) if mouth else 0
                    if ln.get("jump") and tt - s < 0.4:
                        p = (tt - s) / 0.4
                        bob -= int(120 * 4 * p * (1 - p))
                    if ln.get("tremble") or (c["mood"] == "angry" and ln.get("shout")):
                        dx = int(np.random.default_rng(fi + 7).normal(0, 5))
                blink = (int(tt * 10 + hash(cid) % 37) % 41) == 0 and cid != speaking
                im = char_img(cid, c["mood"], mouth, c["pose"], c["face"], boil, blink, c["item"])
                x = int(c["x"] * W - im.width / 2 + dx)
                y = int(FLOOR + c["y"] - im.height + bob)
                frame.paste(im, (x, y), im)
            if zoom > 1.001 or shake != (0, 0):
                zoom = max(zoom, 1.04)  # a shake needs a little margin to move in
                cw_, ch_ = W / zoom, H / zoom
                x0 = min(max(zc[0] - cw_ / 2 + shake[0], 0), W - cw_)
                y0 = min(max(zc[1] - ch_ / 2 + shake[1], 0), H - ch_)
                frame = frame.resize((W, H), Image.BICUBIC, box=(x0, y0, x0 + cw_, y0 + ch_))
            # speech bubble
            if speaking is not None:
                s, e, ln = lines_t[cur]
                txt = clean(ln["text"])
                if txt:
                    words = txt.split()
                    wts = np.cumsum([len(w) + 2 for w in words]) / sum(len(w) + 2 for w in words)
                    p = (tt - s) / max(0.01, e - s)
                    nw = int(np.searchsorted(wts, p, side="right")) + 1
                    nw = min(len(words), nw)
                    narr = cast[speaking].get("narrator") or speaking not in st
                    shout = bool(ln.get("shout"))
                    key = (bi, cur, nw, boil)
                    if key not in bub_cache:
                        if len(bub_cache) > 400:
                            bub_cache.clear()
                        if narr:
                            bub_cache[key] = draw_bubble(txt, nw, False, None, (W / 2, 470), boil, narrator=True)
                        else:
                            c = st[speaking]
                            hx_, hy_, top_ = head_point(c, speaking)
                            f_, lines_, lh_, tw_ = bubble_layout(txt, shout)
                            bh_ = lh_ * len(lines_) + 70
                            cy_ = max(max(330, Y0 + 70) + bh_ * 0.68, top_ - 75 - bh_ * 0.68)  # clear of hair
                            if zoom > 1.3:
                                cy_ = max(330, Y0 + 70) + bh_ * 0.68
                            tail = (hx_, max(top_ + 50, cy_ + bh_ * 0.68 + 40))
                            if zoom > 1.3:
                                tail = None
                            bx = hx_ * 0.6 + W / 2 * 0.4
                            bub_cache[key] = draw_bubble(txt, nw, shout, tail, (bx, cy_), boil)
                    bim, bpos = bub_cache[key]
                    frame.paste(bim, bpos, bim)
            # impact text
            for s, e, ln in lines_t:
                if ln.get("boom"):
                    t0 = s if ln.get("boom_at", "start") == "start" else e
                    dt = tt - t0
                    if 0 <= dt < ln.get("boom_hold", 1.1):
                        sc_ = 0.6 + 0.5 * ease(dt / 0.12) - 0.1 * ease((dt - 0.12) / 0.2)
                        key = ("boom", ln["boom"], round(sc_, 2), boil)
                        if key not in bub_cache:
                            bub_cache[key] = impact_layer(ln["boom"], sc_, -7 + boil * 2, accent)
                        im = bub_cache[key]
                        frame.paste(im, (int(W / 2 - im.width / 2), int(ep.get("boom_y", 980) - im.height / 2)), im)
        # fridge note at the very end, above the area the Shorts buttons cover
        if note_at is not None and tt >= note_at:
            if ("note", boil) not in title_cache:
                title_cache["note", boil] = note_layer(ep["note"], boil)
            im = title_cache["note", boil]
            z = 0.7 + 0.3 * ease((tt - note_at) / 0.15)
            im = im if z > 0.999 else im.resize((int(im.width * z), int(im.height * z)), Image.BILINEAR)
            frame.paste(im, (int(W / 2 - im.width / 2), int(ep.get("note_y", 1330) - im.height / 2)), im)
        # header
        head = b.get("header", ep.get("header"))
        if head and not b.get("card"):
            if head not in title_cache:
                title_cache[head] = title_layer(head, accent)
            frame.paste(title_cache[head], (0, 0), title_cache[head])
        if (W, H) != OUT:
            frame = frame.crop((0, Y0, W, H)).resize(OUT, Image.BILINEAR)
        if fi in review_at:
            frame.save(review / f"beat-{review_at[fi]:02}.jpg", quality=80)
        if fi == thumb_at:
            thumb_frame = frame.copy()
        ff.stdin.write(frame.tobytes())
    ff.stdin.close(); ff.wait()
    if ff.returncode:
        raise SystemExit("ffmpeg failed")
    thumb = thumb_frame or frame
    if ep.get("thumb_text"):
        thumb = thumb.copy()
        d = ImageDraw.Draw(thumb)
        size = int(thumb.width * 0.085)
        lines = text_block(ep["thumb_text"].upper(), bang(size), thumb.width * 0.62, d)
        y = int(thumb.height * 0.05)
        for k, ln in enumerate(lines):
            d.text((int(thumb.width * 0.04), y), ln, font=bang(size), fill=accent if k == len(lines) - 1 else (255, 255, 255),
                   stroke_width=max(6, size // 11), stroke_fill=INK)
            y += int(size * 1.0)
    thumb.save(out / "thumbnail.png")

    # 5) description + meta
    desc = [ep.get("description", "").strip(), ""]
    desc.append(ep.get("disclosure", "Animacja i scenariusz: własne. Głosy postaci: syntetyczne (AI)." if lang == "pl"
                       else "Original animation and script. Character voices: synthetic (AI)."))
    if ep.get("hashtags"):
        desc += ["", " ".join(ep["hashtags"])]
    (out / "description.txt").write_text("\n".join(desc), encoding="utf-8")
    meta = {"title": ep["title"], "tags": ep.get("tags", []), "duration": round(total, 1), "format": fmt}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"done: {total:.1f}s cartoon", flush=True)

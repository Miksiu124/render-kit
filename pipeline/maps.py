"""Code-drawn maps (Natural Earth, public domain) for faceless videos: land, borders, rivers, labelled points."""
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

NE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/{}.geojson"
CACHE = Path.home() / ".cache" / "natural-earth"


def ne(name):
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{name}.geojson"
    if not p.exists():
        import requests
        r = requests.get(NE.format(name), timeout=300)
        r.raise_for_status()
        p.write_bytes(r.content)
    return json.loads(p.read_text(encoding="utf-8"))


def _rings(geom):
    t, c = geom["type"], geom["coordinates"]
    if t == "Polygon":
        return c
    if t == "MultiPolygon":
        return [r for poly in c for r in poly]
    if t == "LineString":
        return [c]
    if t == "MultiLineString":
        return c
    return []


def map_plate(spec, W, H, font_fn, display_fn, margin=1.18):
    PW, PH = int(W * margin), int(H * margin)
    lon0, lat0, lon1, lat1 = spec["bbox"]
    # equirectangular with cos(lat) correction, fitted (cover) to the plate
    k = math.cos(math.radians((lat0 + lat1) / 2))
    bw, bh = (lon1 - lon0) * k, (lat1 - lat0)
    s = min(PW / bw, PH / bh) * 0.86
    cx, cy = (lon0 + lon1) / 2, (lat0 + lat1) / 2

    def xy(lon, lat):
        return (PW / 2 + (lon - cx) * k * s, PH / 2 - (lat - cy) * s)

    sea, land, other = (24, 30, 38), (62, 58, 50), (48, 47, 44)
    img = Image.new("RGB", (PW, PH), sea)
    d = ImageDraw.Draw(img)
    hl = set(spec.get("highlight", ["Poland"]))
    countries = ne("ne_10m_admin_0_countries")
    pad = 6
    for f in countries["features"]:
        name = f["properties"].get("NAME_EN") or f["properties"].get("NAME")
        for ring in _rings(f["geometry"]):
            xs = [p[0] for p in ring]; ys = [p[1] for p in ring]
            if max(xs) < lon0 - pad or min(xs) > lon1 + pad or max(ys) < lat0 - pad or min(ys) > lat1 + pad:
                continue
            d.polygon([xy(*p[:2]) for p in ring], fill=land if name in hl else other)
    # borders
    for f in countries["features"]:
        for ring in _rings(f["geometry"]):
            xs = [p[0] for p in ring]; ys = [p[1] for p in ring]
            if max(xs) < lon0 - pad or min(xs) > lon1 + pad or max(ys) < lat0 - pad or min(ys) > lat1 + pad:
                continue
            d.line([xy(*p[:2]) for p in ring], fill=(120, 112, 98), width=3)
    # rivers
    try:
        if not spec.get("rivers", True):
            raise RuntimeError("rivers off for this map")
        rivers = ne("ne_10m_rivers_lake_centerlines")
        for f in rivers["features"]:
            for line in _rings(f["geometry"]):
                xs = [p[0] for p in line]; ys = [p[1] for p in line]
                if max(xs) < lon0 - 1 or min(xs) > lon1 + 1 or max(ys) < lat0 - 1 or min(ys) > lat1 + 1:
                    continue
                d.line([xy(*p[:2]) for p in line], fill=(70, 98, 120), width=3)
    except Exception as e:  # rivers are decoration
        print("rivers skipped:", e)
    # grain + vignette
    arr = np.asarray(img, np.float32)
    rng = np.random.default_rng(7)
    arr += rng.normal(0, 4, arr.shape[:2])[..., None]
    yy, xx = np.mgrid[0:PH, 0:PW]
    vig = 1 - 0.35 * (((xx - PW / 2) / (PW / 2)) ** 2 + ((yy - PH / 2) / (PH / 2)) ** 2)
    arr *= vig[..., None]
    img = Image.fromarray(arr.clip(0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    f_lab = font_fn(int(H * (0.034 if W > H else 0.024)), "SemiBold")
    for p in spec.get("points", []):
        x, y = xy(*p["lonlat"])
        r = H * (0.012 if p.get("hl") else 0.008)
        col = (232, 176, 80) if p.get("hl") else (225, 220, 210)
        glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ImageDraw.Draw(glow).ellipse((x - r * 3, y - r * 3, x + r * 3, y + r * 3), fill=col + (90,))
        img.paste(glow.filter(ImageFilter.GaussianBlur(r * 1.5)), (0, 0), glow.filter(ImageFilter.GaussianBlur(r * 1.5)))
        d = ImageDraw.Draw(img)
        d.ellipse((x - r, y - r, x + r, y + r), fill=col, outline=(20, 20, 20), width=2)
        tw = d.textlength(p["name"], font=f_lab)
        side = p.get("label", "right")
        tx = x + r * 1.8 if side == "right" else x - r * 1.8 - tw
        d.text((tx, y - f_lab.size * 0.62), p["name"], font=f_lab, fill=(245, 240, 230), stroke_width=4,
               stroke_fill=(15, 15, 15))
    ft = display_fn(int(H * (0.085 if W > H else 0.05)))
    if spec.get("title"):
        d.text((PW * 0.1, PH * 0.1), spec["title"].upper(), font=ft, fill=(240, 232, 216), stroke_width=3,
               stroke_fill=(10, 10, 10))
    if spec.get("note"):
        fn = font_fn(int(H * 0.018), "Medium")
        d.text((PW * 0.1 + 4, PH * 0.1 + ft.size * 1.05), spec["note"] + " · Natural Earth", font=fn, fill=(200, 195, 185))
    return img


# ---------------------------------------------------------------- data plates (channel 2: Poland in data)
VOIV = {"PL-DS": "dolnośląskie", "PL-KP": "kujawsko-pomorskie", "PL-LU": "lubelskie", "PL-LB": "lubuskie",
        "PL-LD": "łódzkie", "PL-MA": "małopolskie", "PL-MZ": "mazowieckie", "PL-OP": "opolskie",
        "PL-PK": "podkarpackie", "PL-PD": "podlaskie", "PL-PM": "pomorskie", "PL-SL": "śląskie",
        "PL-SK": "świętokrzyskie", "PL-WN": "warmińsko-mazurskie", "PL-WP": "wielkopolskie",
        "PL-ZP": "zachodniopomorskie"}
RAMP = [(52, 50, 46), (96, 80, 52), (150, 112, 58), (204, 150, 70), (240, 196, 110)]


def _ramp(t):
    t = min(1.0, max(0.0, t)) * (len(RAMP) - 1)
    i = min(int(t), len(RAMP) - 2); f = t - i
    a, b = RAMP[i], RAMP[i + 1]
    return tuple(int(a[k] + (b[k] - a[k]) * f) for k in range(3))


def _fmt(v, spec):
    if not isinstance(v, (int, float)):
        s = str(v)
    elif spec.get("locale") == "en":  # 1,234.5
        s = spec.get("fmt", "{:,.0f}").format(v)
    else:  # Polish style: 1 234,5
        s = spec.get("fmt", "{:,.0f}").format(v).replace(",", " ").replace(".", ",")
    return s + spec.get("unit", "")


def _grain(img, seed=7, vig=0.35):
    arr = np.asarray(img, np.float32)
    PH, PW = arr.shape[:2]
    arr += np.random.default_rng(seed).normal(0, 4, (PH, PW))[..., None]
    yy, xx = np.mgrid[0:PH, 0:PW]
    arr *= (1 - vig * (((xx - PW / 2) / (PW / 2)) ** 2 + ((yy - PH / 2) / (PH / 2)) ** 2))[..., None]
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))


def _title(img, spec, W, H, font_fn, display_fn, PW, PH):
    d = ImageDraw.Draw(img)
    vertical = H > W
    ft = display_fn(int(H * (0.075 if not vertical else 0.052)))
    x, y = PW * (0.1 if not vertical else 0.12), PH * (0.1 if not vertical else 0.14)
    words, line, lines = spec.get("title", "").upper().split(), "", []
    for w_ in words:
        t = (line + " " + w_).strip()
        if d.textlength(t, font=ft) > PW * 0.76 and line:
            lines.append(line); line = w_
        else:
            line = t
    if line:
        lines.append(line)
    for ln in lines:
        d.text((x, y), ln, font=ft, fill=(240, 232, 216), stroke_width=3, stroke_fill=(10, 10, 10)); y += ft.size * 1.02
    if spec.get("note"):
        fn = font_fn(int(H * (0.018 if not vertical else 0.015)), "Medium")
        d.text((x + 4, y + ft.size * 0.15), spec["note"], font=fn, fill=(200, 195, 185))
        y += fn.size * 1.6
    return y


def choropleth_plate(spec, W, H, font_fn, display_fn, margin=1.18):
    """Poland by voivodeship. spec = {"title", "note" (source), "values": {"mazowieckie": 123, ...},
    "unit", "fmt", "labels": true, "hl": ["mazowieckie"]}.
    With "region": "europe" the units are countries, keyed by English name (Natural Earth NAME, e.g. "Czechia")."""
    if spec.get("region") == "europe":
        return _europe_choropleth(spec, W, H, font_fn, display_fn, margin)
    PW, PH = int(W * margin), int(H * margin)
    vertical = H > W
    img = Image.new("RGB", (PW, PH), (24, 30, 38))
    top = _title(img, spec, W, H, font_fn, display_fn, PW, PH)
    if vertical:
        top += PH * 0.035  # room for the legend
    lon0, lat0, lon1, lat1 = 14.0, 48.9, 24.2, 54.9
    k = math.cos(math.radians(52))
    area_t = top + PH * 0.02
    area_h = PH * (0.86 if not vertical else 0.64) - area_t
    area_w = PW * (0.80 if not vertical else 0.84)
    s = min(area_w / ((lon1 - lon0) * k), area_h / (lat1 - lat0))
    ox = PW / 2 - (lon1 - lon0) * k * s / 2
    oy = area_t + (area_h - (lat1 - lat0) * s) / 2

    def xy(lon, lat):
        return (ox + (lon - lon0) * k * s, oy + (lat1 - lat) * s)

    vals = spec["values"]
    nums = [v for v in vals.values() if isinstance(v, (int, float))]
    lo, hi = min(nums), max(nums)
    hl = set(spec.get("hl", []))
    d = ImageDraw.Draw(img)
    feats = [f for f in ne("ne_10m_admin_1_states_provinces")["features"] if f["properties"].get("admin") == "Poland"]
    cents = {}
    for f in feats:
        name = VOIV[f["properties"]["iso_3166_2"]]
        v = vals.get(name)
        col = _ramp((v - lo) / (hi - lo or 1)) if isinstance(v, (int, float)) else (48, 47, 44)
        best = None
        for ring in _rings(f["geometry"]):
            pts = [xy(*p[:2]) for p in ring]
            d.polygon(pts, fill=col)
            a = abs(sum(pts[i][0] * pts[i - 1][1] - pts[i - 1][0] * pts[i][1] for i in range(len(pts)))) / 2
            if best is None or a > best[0]:
                best = (a, pts)
        xs = [p[0] for p in best[1]]; ys = [p[1] for p in best[1]]
        cents[name] = (sum(xs) / len(xs), sum(ys) / len(ys))
    for f in feats:
        name = VOIV[f["properties"]["iso_3166_2"]]
        for ring in _rings(f["geometry"]):
            d.line([xy(*p[:2]) for p in ring] + [xy(*ring[0][:2])], fill=(20, 20, 20) if name not in hl else (250, 240, 220),
                   width=3 if name not in hl else 7)
    img = _grain(img)
    d = ImageDraw.Draw(img)
    if spec.get("labels", True):
        fl = font_fn(int(H * (0.026 if not vertical else 0.017)), "Bold")
        for name, (cx, cy) in cents.items():
            if name not in vals:
                continue
            t = _fmt(vals[name], spec)
            tw = d.textlength(t, font=fl)
            d.text((cx - tw / 2, cy - fl.size * 0.6), t, font=fl, fill=(250, 246, 238), stroke_width=4, stroke_fill=(15, 15, 15))
    # legend
    fl = font_fn(int(H * (0.018 if not vertical else 0.015)), "Medium")
    lw, lh = PW * 0.22, PH * 0.012
    lx, ly = PW * (0.1 if not vertical else 0.12), (PH * 0.9) if not vertical else (top + PH * 0.005)
    for i in range(int(lw)):
        d.line([(lx + i, ly), (lx + i, ly + lh)], fill=_ramp(i / lw))
    d.text((lx, ly + lh * 1.6), _fmt(lo, spec), font=fl, fill=(200, 195, 185))
    t = _fmt(hi, spec); d.text((lx + lw - d.textlength(t, font=fl), ly + lh * 1.6), t, font=fl, fill=(200, 195, 185))
    return img


EUROPE_BBOX = (-11.5, 34.0, 34.5, 71.5)


def _europe_choropleth(spec, W, H, font_fn, display_fn, margin=1.18):
    """Countries of Europe coloured by value; countries without a value are drawn as neutral land."""
    PW, PH = int(W * margin), int(H * margin)
    vertical = H > W
    img = Image.new("RGB", (PW, PH), (24, 30, 38))
    top = _title(Image.new("RGB", (PW, PH)), spec, W, H, font_fn, display_fn, PW, PH)  # measure only
    if vertical:
        top += PH * 0.035
    lon0, lat0, lon1, lat1 = spec.get("bbox", EUROPE_BBOX)
    k = math.cos(math.radians((lat0 + lat1) / 2))
    area_t = top + PH * 0.01
    area_h = PH * (0.86 if not vertical else 0.66) - area_t
    area_w = PW * (0.84 if not vertical else 0.9)
    s = min(area_w / ((lon1 - lon0) * k), area_h / (lat1 - lat0))
    ox = PW / 2 - (lon1 - lon0) * k * s / 2 + (PW * 0.06 if not vertical else 0)
    oy = area_t + (area_h - (lat1 - lat0) * s) / 2

    def xy(lon, lat):
        return (ox + (lon - lon0) * k * s, oy + (lat1 - lat) * s)

    def inside(ring):
        return any(lon0 - 8 <= p[0] <= lon1 + 8 and lat0 - 4 <= p[1] <= lat1 + 4 for p in ring)

    vals = spec["values"]
    nums = [v for v in vals.values() if isinstance(v, (int, float))]
    lo, hi = spec.get("range", (min(nums), max(nums)))
    hl = set(spec.get("hl", []))
    d = ImageDraw.Draw(img)
    feats = ne("ne_50m_admin_0_countries")["features"]

    def key(f):
        pr = f["properties"]
        for c in ("NAME", "NAME_EN", "ADMIN", "NAME_LONG"):
            if pr.get(c) in vals:
                return pr[c]
        return pr.get("NAME")

    cents, outlines = {}, []
    for f in feats:
        name = key(f)
        if name in ("Greenland",) and name not in vals:
            continue
        v = vals.get(name)
        col = _ramp((v - lo) / (hi - lo or 1)) if isinstance(v, (int, float)) else (44, 50, 58)
        best = None
        for ring in _rings(f["geometry"]):
            if not inside(ring):
                continue
            pts = [xy(*p[:2]) for p in ring]
            d.polygon(pts, fill=col)
            outlines.append((name, pts))
            a = abs(sum(pts[i][0] * pts[i - 1][1] - pts[i - 1][0] * pts[i][1] for i in range(len(pts)))) / 2
            if best is None or a > best[0]:
                best = (a, pts)
        if best and name in vals:
            xs = [p[0] for p in best[1]]; ys = [p[1] for p in best[1]]
            cents[name] = (sum(xs) / len(xs), sum(ys) / len(ys), best[0])
    for name, pts in outlines:
        d.line(pts + [pts[0]], fill=(16, 18, 22) if name not in hl else (250, 240, 220), width=2 if name not in hl else 6)
    img = _grain(img)
    # title over a soft dark panel, drawn after the map so land never covers it
    panel = Image.new("L", (PW, PH), 0)
    ImageDraw.Draw(panel).rectangle((0, 0, PW, top + PH * 0.01), fill=150)
    img = Image.composite(Image.new("RGB", (PW, PH), (18, 22, 28)), img, panel.filter(ImageFilter.GaussianBlur(PH * 0.03)))
    _title(img, spec, W, H, font_fn, display_fn, PW, PH)
    d = ImageDraw.Draw(img)
    if spec.get("labels", True):
        fl = font_fn(int(H * (0.022 if not vertical else 0.015)), "Bold")
        min_area = (PW * PH) * spec.get("label_min_area", 0.0005)
        for name, (cx, cy, area) in cents.items():
            if area < min_area and name not in hl:
                continue
            off = spec.get("label_offset", {}).get(name, (0, 0))
            t = _fmt(vals[name], spec)
            tw = d.textlength(t, font=fl)
            d.text((cx + off[0] * PW - tw / 2, cy + off[1] * PH - fl.size * 0.6), t, font=fl, fill=(250, 246, 238),
                   stroke_width=4, stroke_fill=(15, 15, 15))
    fl = font_fn(int(H * (0.018 if not vertical else 0.015)), "Medium")
    lw, lh = PW * 0.22, PH * 0.012
    lx, ly = PW * (0.1 if not vertical else 0.12), (PH * 0.9) if not vertical else (top + PH * 0.005)
    for i in range(int(lw)):
        d.line([(lx + i, ly), (lx + i, ly + lh)], fill=_ramp(i / lw))
    d.text((lx, ly + lh * 1.6), _fmt(lo, spec), font=fl, fill=(200, 195, 185))
    t = _fmt(hi, spec); d.text((lx + lw - d.textlength(t, font=fl), ly + lh * 1.6), t, font=fl, fill=(200, 195, 185))
    if spec.get("nodata"):
        d.rectangle((lx + lw + PW * 0.04, ly, lx + lw + PW * 0.055, ly + lh), fill=(44, 50, 58))
        d.text((lx + lw + PW * 0.06, ly - lh * 0.4), spec["nodata"], font=fl, fill=(200, 195, 185))
    return img


def bars_plate(spec, W, H, font_fn, display_fn, margin=1.18):
    """Ranked horizontal bars. spec = {"title", "note", "rows": [["label", value], ...], "unit", "fmt", "hl": ["label"]}"""
    PW, PH = int(W * margin), int(H * margin)
    vertical = H > W
    img = Image.new("RGB", (PW, PH), (22, 21, 19))
    top = _title(img, spec, W, H, font_fn, display_fn, PW, PH) + PH * 0.03
    rows = spec["rows"]
    hl = set(spec.get("hl", []))
    x0 = PW * (0.1 if not vertical else 0.12); x1 = PW * (0.9 if not vertical else 0.88)
    bottom = PH * (0.76 if not vertical else 0.60)
    step = (bottom - top) / len(rows)
    fl = font_fn(int(min(step * 0.42, H * (0.034 if not vertical else 0.024))), "SemiBold")
    d = ImageDraw.Draw(img)
    labw = max(d.textlength(r[0], font=fl) for r in rows) + PW * 0.02
    vmax = max(max(r[1] for r in rows), 0)
    vmin = min(min(r[1] for r in rows), 0)
    valw = max(d.textlength(_fmt(r[1], spec), font=fl) for r in rows) + PW * 0.02
    if vmin < 0:
        # Diverging bars: a zero axis, negatives to the left, values outside the bar ends.
        span = (x1 - x0 - labw - 2 * valw)
        zx = x0 + labw + valw + span * (-vmin) / (vmax - vmin)
        d.line((zx, top, zx, bottom), fill=(150, 142, 128), width=max(2, int(PW * 0.002)))
        for i, (lab, v) in enumerate(rows):
            y = top + i * step
            on = lab in hl
            d.text((x0, y + step * 0.5 - fl.size * 0.6), lab, font=fl, fill=(245, 238, 225) if on else (200, 194, 182))
            bw = span * abs(v) / (vmax - vmin)
            a, b = (zx, zx + bw) if v >= 0 else (zx - bw, zx)
            col = ((232, 176, 80) if v >= 0 else (214, 104, 82)) if on else ((120, 104, 78) if v >= 0 else (122, 78, 66))
            d.rectangle((a, y + step * 0.18, b, y + step * 0.82), fill=col)
            t = _fmt(v, spec)
            tx = b + PW * 0.012 if v >= 0 else a - PW * 0.012 - d.textlength(t, font=fl)
            d.text((tx, y + step * 0.5 - fl.size * 0.6), t, font=fl, fill=(245, 238, 225))
        return _grain(img, vig=0.25)
    for i, (lab, v) in enumerate(rows):
        y = top + i * step
        on = lab in hl
        d.text((x0, y + step * 0.5 - fl.size * 0.6), lab, font=fl, fill=(245, 238, 225) if on else (200, 194, 182))
        bw = (x1 - x0 - labw - valw) * v / vmax
        d.rectangle((x0 + labw, y + step * 0.18, x0 + labw + bw, y + step * 0.82), fill=(232, 176, 80) if on else (120, 104, 78))
        d.text((x0 + labw + bw + PW * 0.012, y + step * 0.5 - fl.size * 0.6), _fmt(v, spec), font=fl, fill=(245, 238, 225))
    return _grain(img, vig=0.25)

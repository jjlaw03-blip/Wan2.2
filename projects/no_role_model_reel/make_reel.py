#!/usr/bin/env python3
"""Claymation-style vertical reel (1080x1920, 60 s) built from 12 AI keyframes.

Each 5-second shot is one still from keys/ brought to life on the CPU:
  * 2.5D camera: a depth map (Depth Anything V2 small, ONNX) drives parallax
    and a depth-aware dolly, so the clay figures move against their set.
  * Light: bloom from the brightest parts of the frame, animated per shot
    (lamp warming up, TV flicker, neon pulse, camera-flash strobes).
  * Particles: dust motes, steam, fireflies, hearts, twinkling stars, haze.
  * Film grain, vignette, dissolves / flash cuts and a yellow title card.

The video has a silent audio track: add the song in Instagram or CapCut.

    python make_reel.py                    # render no_role_model_reel.mp4
    python make_reel.py --preview 2.5,13   # write preview PNGs to build/
"""
import argparse
import math
import os
import subprocess
import sys
import urllib.request
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = os.path.join(HERE, "keys")
BUILD = os.path.join(HERE, "build")
FONT = os.path.join(HERE, "fonts", "luckiest-guy-latin-400-normal.woff")
OUT = os.path.join(HERE, "no_role_model_reel.mp4")
DEPTH_URL = ("https://huggingface.co/onnx-community/depth-anything-v2-small/"
             "resolve/main/onnx/model.onnx")

W, H, FPS = 1080, 1920, 30
SHOT = 5.0
XF = 0.32          # dissolve length (s)
TITLE_TOP = "J. COLE"
TITLE_MAIN = "NO ROLE MODEL"

# Camera keys: z = zoom over a cover fit, f = focus point (fraction of the
# keyframe), p = parallax in source pixels, k = depth dolly strength.
SHOTS = [
    dict(key=0, z=(1.08, 1.24), f=((0.50, 0.52), (0.58, 0.62)), p=((-40, 0), (36, -6)), k=(0, 0.07),
         light="lampon", fx=[("motes", dict(n=26, color=(255, 200, 140)))], cut="fade"),
    dict(key=1, z=(1.08, 1.22), f=((0.48, 0.50), (0.42, 0.58)), p=((34, 0), (-30, 0)), k=(0, 0.06),
         light="tv", fx=[("glow", dict(at=(808, 1240), r=150, color=(120, 170, 255), mode="tv")),
                          ("motes", dict(n=22, color=(200, 220, 255)))]),
    dict(key=2, z=(1.34, 1.18), f=((0.50, 0.74), (0.50, 0.30)), p=((0, 10), (0, -14)), k=(0.02, 0.05),
         light="neon", fx=[("motes", dict(n=18, color=(255, 170, 220)))]),
    dict(key=3, z=(1.26, 1.08), f=((0.42, 0.56), (0.50, 0.50)), p=((-34, 0), (34, 0)), k=(0.06, 0),
         light="flicker", fx=[("steam", dict(at=(330, 1490))),
                               ("motes", dict(n=16, color=(255, 190, 120)))]),
    dict(key=4, z=(1.08, 1.24), f=((0.50, 0.50), (0.56, 0.42)), p=((30, 0), (-30, 4)), k=(0, 0.07),
         light="breathe", fx=[("motes", dict(n=30, color=(255, 215, 150)))]),
    dict(key=5, z=(1.08, 1.22), f=((0.50, 0.48), (0.50, 0.40)), p=((-46, 0), (46, 0)), k=(0, 0.08),
         light="spot", fx=[("haze", dict(color=(190, 150, 255))),
                            ("motes", dict(n=40, color=(235, 225, 255), region=(300, 0, 850, 1500)))],
         cut="flash"),
    dict(key=6, z=(1.26, 1.26), f=((0.36, 0.56), (0.70, 0.40)), p=((0, 0), (-24, 0)), k=(0.03, 0.03),
         light="club", fx=[("strobe", dict(rate=2.2, size=70))]),
    dict(key=7, z=(1.08, 1.22), f=((0.50, 0.50), (0.56, 0.56)), p=((30, 0), (-30, 0)), k=(0, 0.07),
         light="steady", fx=[("strobe", dict(rate=4.0, size=120, pts=[(102, 206), (302, 216), (512, 330), (96, 456)]))],
         cut="flash"),
    dict(key=8, z=(1.08, 1.30), f=((0.50, 0.50), (0.60, 0.38)), p=((-26, 0), (26, 0)), k=(0, 0.06),
         light="breathe", fx=[("glow", dict(at=(470, 745), r=90, color=(110, 170, 255), mode="breathe")),
                               ("hearts", dict(at=(470, 700)))]),
    dict(key=9, z=(1.30, 1.08), f=((0.56, 0.56), (0.50, 0.50)), p=((36, 0), (-36, 0)), k=(0.07, 0),
         light="steady", fx=[("stars", dict(region=(0, 0, 1152, 520))),
                              ("fireflies", dict(n=18, region=(0, 1350, 1152, 2048)))]),
    dict(key=10, z=(1.08, 1.22), f=((0.50, 0.54), (0.56, 0.60)), p=((-36, 0), (32, 0)), k=(0, 0.07),
         light="steady", fx=[("motes", dict(n=40, color=(255, 210, 130)))]),
    dict(key=11, z=(1.26, 1.08), f=((0.52, 0.62), (0.50, 0.52)), p=((30, 0), (-30, 0)), k=(0.06, 0),
         light="steady", fx=[("fireflies", dict(n=26, region=(0, 700, 1152, 2048)))]),
]
DUR = SHOT * len(SHOTS)
NF = int(round(DUR * FPS))


# ---------------------------------------------------------------- helpers
def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def lerp(a, b, t):
    return a + (b - a) * t


def ease_out(t):
    t = clamp(t)
    return 1 - (1 - t) ** 3


def spring(t, k=9.0, d=0.42):
    """0 -> 1 with a small overshoot."""
    t = max(0.0, t)
    return 1 - math.exp(-k * d * t) * math.cos(k * math.sqrt(1 - d * d) * t)


def cam_ease(u):
    u = clamp(u)
    return 0.65 * u + 0.35 * (u * u * (3 - 2 * u))


def smooth_noise(t, seed, freq=1.0):
    """Deterministic 0..1 noise built from a few incommensurate sines."""
    r = np.random.default_rng(seed)
    ph = r.uniform(0, 2 * math.pi, 4)
    fr = np.array([1.0, 1.73, 2.91, 4.37]) * freq
    v = sum(math.sin(2 * math.pi * f * t + p) / (i + 1) for i, (f, p) in enumerate(zip(fr, ph)))
    return 0.5 + 0.5 * v / 2.08


# ---------------------------------------------------------------- depth
def ensure_depth():
    os.makedirs(BUILD, exist_ok=True)
    need = [s["key"] for s in SHOTS if not os.path.exists(depth_path(s["key"]))]
    if not need:
        return
    import onnxruntime as ort
    model = os.path.join(BUILD, "depth_anything_v2_small.onnx")
    if not os.path.exists(model):
        print("downloading depth model ...", flush=True)
        urllib.request.urlretrieve(DEPTH_URL, model)
    sess = ort.InferenceSession(model)
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    for k in sorted(set(need)):
        im = Image.open(key_path(k)).convert("RGB")
        iw, ih = im.size
        w = 518
        h = int(round(ih * w / iw / 14)) * 14
        x = (np.asarray(im.resize((w, h), Image.BICUBIC), np.float32) / 255 - mean) / std
        d = sess.run(None, {"pixel_values": x.transpose(2, 0, 1)[None]})[0][0]
        lo, hi = np.percentile(d, 1), np.percentile(d, 99.5)
        d = np.clip((d - lo) / (hi - lo), 0, 1)
        Image.fromarray((d * 65535).astype(np.uint16)).resize((iw, ih), Image.BICUBIC).save(depth_path(k))
        print(f"depth {k:02d}", flush=True)


def key_path(k):
    return os.path.join(KEYS, f"key_{k:02d}.jpg")


def depth_path(k):
    return os.path.join(BUILD, f"depth_{k:02d}.png")


# ---------------------------------------------------------------- shot data
class ShotData:
    def __init__(self, idx):
        s = SHOTS[idx]
        self.s = s
        self.idx = idx
        img = cv2.cvtColor(cv2.imread(key_path(s["key"])), cv2.COLOR_BGR2RGB)
        self.img = img
        self.ih, self.iw = img.shape[:2]
        d = np.asarray(Image.open(depth_path(s["key"])), np.float32) / 65535
        # grow the near layer a little so figures carry their edges with them
        d = cv2.dilate(d, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        self.depth = cv2.GaussianBlur(d, (0, 0), 6)
        f = img.astype(np.float32) / 255
        lum = f @ np.array([0.299, 0.587, 0.114], np.float32)
        m = np.clip((lum - 0.70) / 0.30, 0, 1) ** 1.6
        bright = f * m[..., None]
        self.bloom = (cv2.GaussianBlur(bright, (0, 0), 14) * 0.9
                      + cv2.GaussianBlur(bright, (0, 0), 55) * 1.4).astype(np.float32)
        rng = np.random.default_rng(100 + idx)
        self.parts = [(name, cfg, self._init_fx(name, cfg, rng)) for name, cfg in s["fx"]]
        fx1, fy1 = s["f"][1]
        self.dfocus = float(self.depth[int(fy1 * (self.ih - 1)), int(fx1 * (self.iw - 1))])

    def _init_fx(self, name, cfg, rng):
        iw, ih = self.iw, self.ih
        if name in ("motes", "fireflies"):
            x0, y0, x1, y1 = cfg.get("region", (0, 0, iw, ih))
            n = cfg["n"]
            return dict(x=rng.uniform(x0, x1, n), y=rng.uniform(y0, y1, n),
                        vx=rng.uniform(-14, 14, n), vy=rng.uniform(-22, 6, n),
                        ph=rng.uniform(0, 6.28, n), sz=rng.uniform(1.6, 4.2, n),
                        sp=rng.uniform(0.6, 1.6, n), d=rng.uniform(0.35, 0.95, n))
        if name == "stars":
            x0, y0, x1, y1 = cfg["region"]
            n = 40
            return dict(x=rng.uniform(x0, x1, n), y=rng.uniform(y0, y1, n),
                        ph=rng.uniform(0, 6.28, n), sp=rng.uniform(1.0, 3.0, n),
                        sz=rng.uniform(1.2, 2.6, n))
        if name == "steam":
            n = 16
            return dict(t0=np.arange(n) / n * 3.2, wob=rng.uniform(0, 6.28, n), dx=rng.uniform(-30, 30, n))
        if name == "hearts":
            n = 9
            return dict(t0=np.arange(n) * 0.55 + rng.uniform(0, 0.2, n), wob=rng.uniform(0, 6.28, n),
                        dx=rng.uniform(-70, 40, n), sc=rng.uniform(0.6, 1.1, n))
        if name == "strobe":
            pts = cfg.get("pts") or self._bright_points()
            n = int(cfg["rate"] * (SHOT + XF) + 2)
            return dict(pts=pts, t=np.sort(rng.uniform(-0.1, SHOT + XF, n)),
                        which=rng.integers(0, len(pts), n))
        if name == "haze":
            n = 7
            return dict(x=rng.uniform(150, iw - 150, n), y=rng.uniform(300, ih - 500, n),
                        r=rng.uniform(150, 260, n), ph=rng.uniform(0, 6.28, n))
        return {}

    def _bright_points(self):
        lum = cv2.cvtColor(self.img, cv2.COLOR_RGB2GRAY)
        n, lab, st, cen = cv2.connectedComponentsWithStats((lum > 245).astype(np.uint8))
        order = np.argsort(-st[1:, cv2.CC_STAT_AREA])[:6] + 1
        return [tuple(cen[i]) for i in order if st[i, cv2.CC_STAT_AREA] > 40]


_CACHE = {}


def shot_data(i):
    if i not in _CACHE:
        if len(_CACHE) >= 3:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[i] = ShotData(i)
    return _CACHE[i]


# ---------------------------------------------------------------- drawing
_K = {}


def gauss(sig):
    sig = max(0.8, round(sig * 2) / 2)
    if sig not in _K:
        r = int(math.ceil(sig * 3))
        ax = np.arange(-r, r + 1, dtype=np.float32)
        _K[sig] = np.exp(-(ax[:, None] ** 2 + ax[None, :] ** 2) / (2 * sig * sig))
    return _K[sig]


def _region(frame, x, y, k):
    h, w = frame.shape[:2]
    r = k.shape[0] // 2
    x0, y0 = int(round(x)) - r, int(round(y)) - r
    ax0, ay0 = max(0, x0), max(0, y0)
    ax1, ay1 = min(w, x0 + k.shape[1]), min(h, y0 + k.shape[0])
    if ax0 >= ax1 or ay0 >= ay1:
        return None
    return (slice(ay0, ay1), slice(ax0, ax1)), k[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]


def glow(frame, x, y, sig, color, a):
    k = gauss(sig)
    reg = _region(frame, x, y, k)
    if reg:
        sl, kk = reg
        frame[sl] += kk[..., None] * (np.asarray(color, np.float32) / 255 * a)


def puff(frame, x, y, sig, color, a):
    k = gauss(sig)
    reg = _region(frame, x, y, k)
    if reg:
        sl, kk = reg
        al = (kk * a)[..., None]
        frame[sl] = frame[sl] * (1 - al) + np.asarray(color, np.float32) / 255 * al


def sprite_over(frame, spr, x, y):
    """Alpha-composite a float RGBA sprite centred at x, y."""
    sh, sw = spr.shape[:2]
    x0, y0 = int(round(x - sw / 2)), int(round(y - sh / 2))
    ax0, ay0 = max(0, x0), max(0, y0)
    ax1, ay1 = min(W, x0 + sw), min(H, y0 + sh)
    if ax0 >= ax1 or ay0 >= ay1:
        return
    s = spr[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0]
    a = s[..., 3:4]
    frame[ay0:ay1, ax0:ax1] = frame[ay0:ay1, ax0:ax1] * (1 - a) + s[..., :3] * a


def make_heart(size=90):
    S = 4
    im = Image.new("RGBA", (size * S, size * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    pts = []
    for i in range(200):
        t = i / 200 * 2 * math.pi
        x = 16 * math.sin(t) ** 3
        y = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
        pts.append((size * S / 2 + x * size * S / 38, size * S / 2.15 - y * size * S / 38))
    d.polygon(pts, fill=(255, 92, 140, 255), outline=(150, 30, 70, 255))
    d.ellipse([size * S * 0.30, size * S * 0.28, size * S * 0.42, size * S * 0.40], fill=(255, 205, 220, 230))
    im = im.resize((size, size), Image.LANCZOS)
    return np.asarray(im, np.float32) / 255


_HEART = {}


def heart(px):
    px = int(max(8, px))
    if px not in _HEART:
        base = make_heart(96)
        _HEART[px] = cv2.resize(base, (px, px), interpolation=cv2.INTER_AREA)
    return _HEART[px]


# ---------------------------------------------------------------- title
def _text_layer(text, size, color=(255, 212, 20), stroke=12):
    font = ImageFont.truetype(FONT, size)
    l, t, r, b = font.getbbox(text, stroke_width=stroke)
    pad = 40
    w, h = r - l + pad * 2, b - t + pad * 2
    shadow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).text((pad - l + 6, pad - t + 12), text, font=font, fill=(0, 0, 0, 170),
                                stroke_width=stroke, stroke_fill=(0, 0, 0, 170))
    shadow = shadow.filter(ImageFilter.GaussianBlur(7))
    fg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(fg).text((pad - l, pad - t), text, font=font, fill=color + (255,),
                            stroke_width=stroke, stroke_fill=(12, 8, 4, 255))
    out = Image.alpha_composite(shadow, fg)
    return np.asarray(out, np.float32) / 255


def _fit_size(text, max_w, size):
    font = ImageFont.truetype(FONT, size)
    while font.getlength(text) > max_w and size > 40:
        size -= 2
        font = ImageFont.truetype(FONT, size)
    return size


_TITLE = {}


def title_layers():
    if not _TITLE:
        _TITLE["top"] = _text_layer(TITLE_TOP, 78, stroke=9)
        _TITLE["main"] = _text_layer(TITLE_MAIN, _fit_size(TITLE_MAIN, W - 120, 132), stroke=12)
    return _TITLE["top"], _TITLE["main"]


def draw_title(frame, T):
    top, main = title_layers()
    # top line: slide down + fade in
    a = ease_out((T - 0.35) / 0.5)
    if a > 0:
        lay = top.copy()
        lay[..., 3] *= a
        sprite_over(frame, lay, W / 2, 262 - 26 * (1 - a))
    # main line: springy scale-up from 0.86 (never from zero)
    u = T - 0.6
    if u > 0:
        sc = 0.86 + 0.14 * spring(u)
        al = ease_out(u / 0.22)
        lay = main
        if abs(sc - 1) > 1e-3:
            lay = cv2.resize(main, None, fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR)
        if al < 1:
            lay = lay.copy()
            lay[..., 3] *= al
        sprite_over(frame, lay, W / 2, 370)


# ---------------------------------------------------------------- render
_GRID = None
_GRAIN = None
_VIG = None


def statics():
    global _GRID, _GRAIN, _VIG
    if _GRID is None:
        u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        _GRID = (u - W / 2, v - H / 2)
        rng = np.random.default_rng(7)
        _GRAIN = [cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 0.7)
                  for _ in range(6)]
        r = np.sqrt((_GRID[0] / (W / 2)) ** 2 * 0.9 + (_GRID[1] / (H / 2)) ** 2 * 0.75)
        _VIG = (1 - 0.38 * np.clip(r - 0.35, 0, None) ** 1.7).astype(np.float32)[..., None]
    return _GRID, _GRAIN, _VIG


def light_gain(kind, t, seed):
    if kind == "lampon":
        if t < 1.4:
            on = [(0.15, 0.25), (0.38, 0.44), (0.55, 0.9), (1.0, 9)]
            lit = any(a <= t < b for a, b in on)
            return 0.55 if lit else 0.05
        return 0.48 + 0.06 * smooth_noise(t, seed, 0.7)
    if kind == "tv":
        return 0.30 + 0.38 * smooth_noise(t, seed, 3.2)
    if kind == "neon":
        return 0.40 + 0.16 * (0.5 + 0.5 * math.sin(2 * math.pi * 1.1 * t))
    if kind == "flicker":
        dip = 0.0
        for c in (1.3, 1.42, 3.6):
            dip = max(dip, 1 - abs(t - c) / 0.06) if abs(t - c) < 0.06 else dip
        return 0.46 - 0.4 * dip
    if kind == "breathe":
        return 0.40 + 0.10 * math.sin(2 * math.pi * 0.35 * t)
    if kind == "spot":
        return 0.48 + 0.14 * smooth_noise(t, seed, 0.5)
    if kind == "club":
        return 0.36 + 0.2 * smooth_noise(t, seed, 1.4)
    return 0.38


def render_shot(i, t):
    """Shot i at local time t (may run XF/2 outside [0, SHOT])."""
    sd = shot_data(i)
    s = sd.s
    (gu, gv), _, _ = statics()
    e = cam_ease((t + XF / 2) / (SHOT + XF))
    z = lerp(*s["z"], e)
    fx = lerp(s["f"][0][0], s["f"][1][0], e)
    fy = lerp(s["f"][0][1], s["f"][1][1], e)
    px = lerp(s["p"][0][0], s["p"][1][0], e)
    py = lerp(s["p"][0][1], s["p"][1][1], e)
    kd = lerp(*s["k"], e)
    cover = max(W / sd.iw, H / sd.ih)
    sc = cover * z
    hx, hy = W / 2 / sc, H / 2 / sc
    m = 28
    cx = fx * sd.iw
    cy = fy * sd.ih
    cx = sd.iw / 2 if hx + m > sd.iw - hx - m else clamp(cx, hx + m, sd.iw - hx - m)
    cy = sd.ih / 2 if hy + m > sd.ih - hy - m else clamp(cy, hy + m, sd.ih - hy - m)
    bx = cx + gu / sc
    by = cy + gv / sc
    dep = cv2.remap(sd.depth, bx, by, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    rel = dep - sd.dfocus
    shrink = 1 - kd * rel
    mx = cx + (bx - cx) * shrink + px * rel
    my = cy + (by - cy) * shrink + py * rel
    frame = cv2.remap(sd.img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT).astype(np.float32) / 255
    bloom = cv2.remap(sd.bloom, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    frame += bloom * light_gain(s["light"], t, 300 + i)

    def proj(x, y, d):
        r = d - sd.dfocus
        bx_ = cx + (x - cx - px * r) / (1 - kd * r)
        by_ = cy + (y - cy - py * r) / (1 - kd * r)
        return W / 2 + (bx_ - cx) * sc, H / 2 + (by_ - cy) * sc

    expo = 0.0
    for name, cfg, st in sd.parts:
        if name == "motes":
            col = cfg["color"]
            for j in range(len(st["x"])):
                x = st["x"][j] + st["vx"][j] * t + 10 * math.sin(t * 0.8 + st["ph"][j])
                y = st["y"][j] + st["vy"][j] * t + 8 * math.cos(t * 0.6 + st["ph"][j])
                a = 0.35 + 0.35 * math.sin(t * st["sp"][j] * 2 + st["ph"][j])
                X, Y = proj(x, y, st["d"][j])
                glow(frame, X, Y, st["sz"][j] * sc, col, a)
        elif name == "fireflies":
            for j in range(len(st["x"])):
                x = st["x"][j] + 40 * math.sin(t * 0.5 * st["sp"][j] + st["ph"][j])
                y = st["y"][j] - 12 * t + 25 * math.sin(t * 0.9 + st["ph"][j] * 2)
                blink = clamp(math.sin(t * 1.6 * st["sp"][j] + st["ph"][j]) * 1.6 - 0.2)
                X, Y = proj(x, y, st["d"][j])
                glow(frame, X, Y, 9 * sc, (255, 220, 90), 0.55 * blink)
                glow(frame, X, Y, 2.6 * sc, (255, 255, 200), 1.1 * blink)
        elif name == "stars":
            for j in range(len(st["x"])):
                tw = 0.5 + 0.5 * math.sin(t * st["sp"][j] * 2 + st["ph"][j])
                X, Y = proj(st["x"][j], st["y"][j], 0.0)
                glow(frame, X, Y, st["sz"][j] * sc, (230, 240, 255), 0.25 + 0.85 * tw ** 3)
        elif name == "steam":
            x0, y0 = cfg["at"]
            d0 = float(sd.depth[int(y0), int(x0)])
            life = 3.2
            for j in range(len(st["t0"])):
                age = (t + 0.5 + st["t0"][j]) % life
                u = age / life
                x = x0 + st["dx"][j] * u + 35 * math.sin(age * 1.7 + st["wob"][j]) * u
                y = y0 - 560 * (1 - (1 - u) ** 1.6)
                a = 0.16 * math.sin(math.pi * clamp(u * 1.15)) ** 1.2
                X, Y = proj(x, y, d0)
                puff(frame, X, Y, (22 + 70 * u) * sc, (225, 220, 215), a)
        elif name == "hearts":
            x0, y0 = cfg["at"]
            d0 = float(sd.depth[int(y0), int(x0)])
            life = 2.6
            for j in range(len(st["t0"])):
                age = t - st["t0"][j] + 0.3
                age = age % (life * 2) if age > 0 else -1
                if not (0 <= age < life):
                    continue
                u = age / life
                x = x0 + st["dx"][j] * u + 22 * math.sin(age * 3 + st["wob"][j])
                y = y0 - 300 * ease_out(u)
                X, Y = proj(x, y, d0)
                size = (34 + 30 * ease_out(u * 3)) * st["sc"][j] * sc
                spr = heart(size).copy()
                spr[..., 3] *= clamp(u * 6) * (1 - clamp((u - 0.6) / 0.4))
                sprite_over(frame, spr, X, Y)
        elif name == "strobe":
            for tt, w_ in zip(st["t"], st["which"]):
                dt = t - tt
                if 0 <= dt < 0.22:
                    k = math.exp(-dt / 0.05)
                    x, y = st["pts"][w_]
                    X, Y = proj(x, y, float(sd.depth[int(y), int(x)]))
                    glow(frame, X, Y, cfg["size"] * sc * 0.5, (255, 255, 255), 1.4 * k)
                    glow(frame, X, Y, cfg["size"] * sc * 1.8, (220, 230, 255), 0.45 * k)
                    expo = max(expo, k)
        elif name == "haze":
            for j in range(len(st["x"])):
                x = st["x"][j] + 60 * math.sin(t * 0.25 + st["ph"][j])
                y = st["y"][j] + 30 * math.cos(t * 0.2 + st["ph"][j])
                X, Y = proj(x, y, 0.5)
                glow(frame, X, Y, st["r"][j] * sc * 0.5, cfg["color"],
                     0.05 + 0.03 * math.sin(t * 0.7 + st["ph"][j]))
        elif name == "glow":
            x, y = cfg["at"]
            X, Y = proj(x, y, float(sd.depth[int(y), int(x)]))
            if cfg["mode"] == "tv":
                a = 0.18 + 0.32 * smooth_noise(t, 900 + i, 4.0)
            else:
                a = 0.22 + 0.08 * math.sin(t * 2.2)
            glow(frame, X, Y, cfg["r"] * sc * 0.5, cfg["color"], a)
    if expo > 0:
        frame = frame * (1 + 0.22 * expo) + 0.05 * expo
    return frame


def render_frame(fi):
    T = fi / FPS
    i = min(len(SHOTS) - 1, int(T // SHOT))
    t = T - i * SHOT
    nxt = SHOTS[i + 1] if i + 1 < len(SHOTS) else None
    prv_cut = SHOTS[i].get("cut", "dissolve")
    frame = render_shot(i, t)
    # dissolve with the neighbouring shot near the boundaries
    if t < XF / 2 and i > 0 and prv_cut not in ("flash",):
        a = 0.5 + t / XF   # 0.5 -> 1
        frame = frame * a + render_shot(i - 1, t + SHOT) * (1 - a)
    elif t > SHOT - XF / 2 and nxt is not None and nxt.get("cut", "dissolve") not in ("flash",):
        a = 0.5 - (SHOT - t) / XF   # 0 -> 0.5
        frame = frame * (1 - a) + render_shot(i + 1, t - SHOT) * a
    # flash cuts: white burst on the cut
    if prv_cut == "flash" and i > 0 and t < 0.3:
        k = math.exp(-t / 0.08)
        frame = frame * (1 - 0.75 * k) + 0.95 * 0.75 * k
    if nxt is not None and nxt.get("cut") == "flash" and t > SHOT - 0.06:
        k = (t - (SHOT - 0.06)) / 0.06
        frame = frame * (1 - 0.5 * k) + 0.5 * k
    _, grain, vig = statics()
    frame *= vig
    frame += grain[fi % len(grain)][..., None] * 0.022
    draw_title(frame, T)
    # fade in / out
    fade = min(clamp(T / 0.6), clamp((DUR - T) / 1.4))
    frame *= ease_out(fade) if T < 1 else fade
    return (np.clip(frame, 0, 1) * 255 + 0.5).astype(np.uint8)


def render_bytes(fi):
    return render_frame(fi).tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", help="comma-separated times (s) to save as PNGs in build/")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()
    ensure_depth()
    if args.preview:
        for tt in [float(x) for x in args.preview.split(",")]:
            fi = min(NF - 1, int(round(tt * FPS)))
            p = os.path.join(BUILD, f"preview_{tt:05.2f}.png")
            Image.fromarray(render_frame(fi)).save(p)
            print(p)
        return
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
           "-map", "0:v", "-map", "1:a", "-t", f"{DUR:.3f}",
           "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
           "-profile:v", "high", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", args.out]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    with Pool(args.workers) as pool:
        for n, buf in enumerate(pool.imap(render_bytes, range(NF), chunksize=6)):
            ff.stdin.write(buf)
            if n % 150 == 0:
                print(f"frame {n}/{NF}", flush=True)
    ff.stdin.close()
    sys.exit(ff.wait())


if __name__ == "__main__":
    main()

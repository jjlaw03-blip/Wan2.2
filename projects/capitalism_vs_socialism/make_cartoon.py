#!/usr/bin/env python3
"""Fun cartoon version: Professor Lemon explains capitalism vs. socialism with lemonade stands.

Runs offline on a CPU: Piper TTS narration, Pillow drawing, synthesized music and
sound effects, ffmpeg encoding.

    pip install piper-tts pillow numpy
    python projects/capitalism_vs_socialism/make_cartoon.py
    -> projects/capitalism_vs_socialism/capitalism_vs_socialism_cartoon.mp4

    python projects/capitalism_vs_socialism/make_cartoon.py --preview 5 20 40   # still frames only
"""
import argparse
import math
import random
import subprocess
import urllib.request
import wave
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from make_free_video import tts, VOICE_URL

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build_cartoon"
W, H, FPS, SS = 1920, 1080, 30, 2
TARGET, GAP, TR = 120.0, 0.3, 0.5          # length goal, pause between lines, slide time

O = "#2B2D42"                              # outline ink
LEMON, CAP, SOC, MIX = "#FFD93B", "#F59E0B", "#14B8A6", "#9B5DE5"
PRO, CON, WOOD, LEAF = "#22C55E", "#F43F5E", "#C68B59", "#5BBF4A"
SKINS = ["#F1C27D", "#C68642", "#FFDBAC", "#8D5524", "#E0AC69"]
FONTS = {"lucky": "luckiest-guy-latin-400-normal.woff", "fred": "fredoka-latin-600-normal.woff",
         "fredb": "fredoka-latin-700-normal.woff"}

SCENES = [
    ("intro", None, None, 0.7, 0.5, [
        "Hi! I'm Professor Lemon.",
        "Today we're squeezing two big ideas: capitalism... and socialism.",
        "Both promise prosperity. They just disagree about who should own the lemonade stand."]),
    ("capitalism", "CAPITALISM", CAP, 0.9, 0.5, [
        "Under capitalism, businesses are privately owned. Meet Lily. She opens a stand and sets her own price.",
        "Then Max opens one right across the street!",
        "Now they compete. Prices drop, the lemonade gets better, and Max invents the crazy straw.",
        "Profit tells them what people want."]),
    ("capitalism_debate", "CAPITALISM: THE DEBATE", CAP, 0.9, 0.5, [
        "Fans say that's how we got innovation, choice, and growth that's lifted billions out of poverty.",
        "Critics say: hold on. Lily gets a mansion while her workers barely get by.",
        "Markets boom and bust like a roller coaster.",
        "And nobody made the factory pay for its smoke."]),
    ("socialism", "SOCIALISM", SOC, 0.9, 0.5, [
        "Socialism asks: what if the lemon grove belonged to everyone?",
        "Workers, or the state, own the big stuff together, and plan what to make.",
        "The lemonade gets shared more evenly, and everyone is promised the basics: "
        "healthcare, housing, and school."]),
    ("socialism_debate", "SOCIALISM: THE DEBATE", SOC, 0.9, 0.5, [
        "Fans say it puts people before profit, and catches you when you fall.",
        "Critics say: hold on. Planners struggle to get prices right. "
        "You get a mountain of lemons nobody wants, and a long line for sugar.",
        "If everyone gets the same cup, why work harder?",
        "And in its authoritarian forms, power piled up at the top, and freedom shrank."]),
    ("mixed", "MIXED ECONOMIES", MIX, 0.9, 0.5, [
        "In real life, almost no country picks just one.",
        "Most mix them: private stands, public parks, safety nets, and rules.",
        "The real argument is about the balance."]),
    ("outro", None, None, 0.9, 2.8, [
        "So how much should the market decide, and how much should we decide together?",
        "Where would you draw the line?",
        "Stay zesty!"]),
]

# ------------------------------------------------------------------ helpers --

def clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def ease_out(x):
    return 1 - (1 - clamp(x)) ** 3


def ease_io(x):
    x = clamp(x)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def spring(tau, freq=11.0, damp=5.0):
    """0 -> 1 with a cartoon overshoot; 0 before tau = 0."""
    return 0.0 if tau <= 0 else 1 - math.exp(-damp * tau) * math.cos(freq * tau)


def lerp(a, b, u):
    return a + (b - a) * u


def rot(pts, cx, cy, ang):
    ca, sa = math.cos(ang), math.sin(ang)
    return [(cx + x * ca - y * sa, cy + x * sa + y * ca) for x, y in pts]


def rgba(col, a):
    col = col.lstrip("#")
    return tuple(int(col[i:i + 2], 16) for i in (0, 2, 4)) + (int(255 * clamp(a)),)


_fonts = {}


def font(name, size):
    key = (name, max(4, int(size * SS)))
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(str(HERE / "fonts" / FONTS[name]), key[1])
    return _fonts[key]


class Canvas:
    def __init__(self, img):
        self.d = ImageDraw.Draw(img, "RGBA")
        self.ox, self.oy, self.al = 0.0, 0.0, 1.0

    def c(self, col, a):
        return rgba(col, a * self.al) if col else None

    def box(self, x0, y0, x1, y1):
        return [(min(x0, x1) + self.ox) * SS, (min(y0, y1) + self.oy) * SS,
                (max(x0, x1) + self.ox) * SS, (max(y0, y1) + self.oy) * SS]

    def pts(self, pts):
        return [((x + self.ox) * SS, (y + self.oy) * SS) for x, y in pts]

    def ell(self, cx, cy, rx, ry, fill=None, outline=None, w=0, a=1.0):
        if a * self.al < 0.004 or rx < 0.5 or ry < 0.5:
            return
        self.d.ellipse(self.box(cx - rx, cy - ry, cx + rx, cy + ry), fill=self.c(fill, a),
                       outline=self.c(outline, a), width=int(w * SS) if outline else 0)

    def circ(self, cx, cy, r, fill=None, outline=None, w=0, a=1.0):
        self.ell(cx, cy, r, r, fill, outline, w, a)

    def rect(self, x0, y0, x1, y1, fill=None, outline=None, w=0, r=0, a=1.0):
        if a * self.al < 0.004 or abs(x1 - x0) < 0.5 or abs(y1 - y0) < 0.5:
            return
        r = min(r, abs(x1 - x0) / 2, abs(y1 - y0) / 2)
        self.d.rounded_rectangle(self.box(x0, y0, x1, y1), radius=r * SS, fill=self.c(fill, a),
                                 outline=self.c(outline, a), width=int(w * SS) if outline else 0)

    def poly(self, pts, fill=None, outline=None, w=0, a=1.0):
        if a * self.al >= 0.004:
            self.d.polygon(self.pts(pts), fill=self.c(fill, a), outline=self.c(outline, a),
                           width=int(w * SS) if outline else 0)

    def line(self, pts, col, w, a=1.0):
        if a * self.al >= 0.004:
            self.d.line(self.pts(pts), fill=self.c(col, a), width=max(1, int(w * SS)), joint="curve")

    def arc(self, cx, cy, rx, ry, a0, a1, col, w, a=1.0):
        if a * self.al >= 0.004 and rx > 0.5 and ry > 0.5:
            self.d.arc(self.box(cx - rx, cy - ry, cx + rx, cy + ry), a0, a1, fill=self.c(col, a),
                       width=max(1, int(w * SS)))

    def chord(self, cx, cy, rx, ry, a0, a1, fill=None, outline=None, w=0, a=1.0):
        if a * self.al >= 0.004 and rx > 0.5 and ry > 0.5:
            self.d.chord(self.box(cx - rx, cy - ry, cx + rx, cy + ry), a0, a1, fill=self.c(fill, a),
                         outline=self.c(outline, a), width=int(w * SS) if outline else 0)

    def text(self, x, y, s, size, col, a=1.0, f="fred", anchor="mm", stroke=0, scol=O):
        if a * self.al >= 0.004 and size > 2:
            self.d.text(((x + self.ox) * SS, (y + self.oy) * SS), s, font=font(f, size), fill=self.c(col, a),
                        anchor=anchor, stroke_width=int(stroke * SS), stroke_fill=self.c(scol, a))

    def width(self, s, size, f="fred"):
        return font(f, size).getlength(s) / SS

    def wrap(self, s, size, maxw, f="fred"):
        lines, cur = [], ""
        for word in s.split():
            test = f"{cur} {word}".strip()
            if self.width(test, size, f) <= maxw or not cur:
                cur = test
            else:
                lines.append(cur)
                cur = word
        return lines + [cur] if cur else lines

# ----------------------------------------------------------------- characters --

def person(c, x, y, s=1.0, shirt="#FF6F59", skin=SKINS[0], hair="#4A2C1A", style="short", hat=None,
           hatcol="#FFD23F", mood="happy", la=12, ra=12, walk=None, hop=0.0, sq=0.0, blink=False,
           gaze=0.0, tie=None, glasses=False, shades=False, a=1.0):
    """Cartoon person standing with feet at (x, y). Arm angles: 0 = down, 90 = out, 160 = up."""
    y -= hop
    hip = y - 62 * s
    for i, side in enumerate((-1, 1)):
        sw = math.sin(walk + i * math.pi) if walk is not None else 0.0
        fx, fy = x + side * 15 * s + sw * 16 * s, y - max(0.0, sw) * 10 * s
        c.line([(x + side * 15 * s, hip), (fx, fy - 6 * s)], O, 13 * s, a)
        c.ell(fx + side * 5 * s, fy - 4 * s, 15 * s, 8 * s, fill=O, a=a)
    tw, th = 40 * s * (1 + sq), 98 * s * (1 - sq)
    top = hip - th
    sh = top + 20 * s
    la, ra = min(la, 145), min(ra, 145)
    c.rect(x - tw, top, x + tw, hip + 8 * s, fill=shirt, outline=O, w=4 * s, r=26 * s, a=a)
    for side, ang in ((-1, la), (1, ra)):
        sx = x + side * (tw - 8 * s)
        t_ = math.radians(ang)
        hx, hy = sx + side * math.sin(t_) * 64 * s, sh + math.cos(t_) * 64 * s
        c.line([(sx, sh), (hx, hy)], O, 17 * s, a)
        c.line([(sx, sh), (hx, hy)], shirt, 11 * s, a)
        c.circ(hx, hy, 10 * s, fill=skin, outline=O, w=3 * s, a=a)
    if tie:
        c.poly([(x - 9 * s, top + 4 * s), (x + 9 * s, top + 4 * s), (x + 6 * s, top + 60 * s), (x, top + 70 * s),
                (x - 6 * s, top + 60 * s)], fill=tie, outline=O, w=2 * s, a=a)
    hx, hy, r = x, top - 44 * s, 46 * s
    if style == "pony":
        c.circ(hx + r * 0.95, hy - r * 0.15, 20 * s, fill=hair, outline=O, w=3 * s, a=a)
    if style == "bun":
        c.circ(hx, hy - r * 1.05, 18 * s, fill=hair, outline=O, w=3 * s, a=a)
    c.circ(hx, hy, r, fill=skin, outline=O, w=4 * s, a=a)
    if style in ("short", "pony", "bun"):
        c.chord(hx, hy - 3 * s, r + 1 * s, r + 1 * s, 195, 345, fill=hair, outline=O, w=3 * s, a=a)
    elif style == "curly":
        for k in range(7):
            ang = math.pi + k * math.pi / 6
            c.circ(hx + math.cos(ang) * r * 0.85, hy + math.sin(ang) * r * 0.85, 15 * s, fill=hair, a=a)
    ex, ey = 16 * s, hy - 2 * s
    for side in (-1, 1):
        if shades:
            continue
        if blink or mood == "sleepy":
            c.line([(hx + side * ex - 8 * s, ey), (hx + side * ex + 8 * s, ey)], O, 3 * s, a)
        else:
            c.ell(hx + side * ex, ey, 9 * s, 11 * s, fill="#FFFFFF", outline=O, w=2.5 * s, a=a)
            c.circ(hx + side * ex + gaze * 4 * s, ey + 1 * s, 5 * s, fill=O, a=a)
        if mood in ("tired", "annoyed"):
            c.line([(hx + side * ex - 10 * s, ey - 10 * s + (4 if side < 0 else -4) * s * (mood == "annoyed")),
                    (hx + side * ex + 10 * s, ey - 10 * s - (4 if side < 0 else -4) * s * (mood == "annoyed"))],
                   O, 3 * s, a)
    if shades:
        c.rect(hx - 34 * s, ey - 10 * s, hx - 4 * s, ey + 10 * s, fill="#111111", r=6 * s, a=a)
        c.rect(hx + 4 * s, ey - 10 * s, hx + 34 * s, ey + 10 * s, fill="#111111", r=6 * s, a=a)
        c.line([(hx - 4 * s, ey - 4 * s), (hx + 4 * s, ey - 4 * s)], "#111111", 3 * s, a)
    if glasses:
        for side in (-1, 1):
            c.circ(hx + side * ex, ey, 14 * s, outline=O, w=3 * s, a=a)
        c.line([(hx - 2 * s, ey), (hx + 2 * s, ey)], O, 3 * s, a)
    my = hy + 21 * s
    if mood in ("surprised", "shout"):
        big = 1.6 if mood == "shout" else 1.0
        c.ell(hx, my, 7 * s * big, 9 * s * big, fill="#7A1F2B", outline=O, w=2.5 * s, a=a)
    elif mood in ("sad", "tired"):
        c.arc(hx, my + 9 * s, 12 * s, 8 * s, 205, 335, O, 3.5 * s, a)
    elif mood == "annoyed":
        c.line([(hx - 10 * s, my + 2 * s), (hx + 10 * s, my - 1 * s)], O, 3.5 * s, a)
    else:
        c.chord(hx, my - 6 * s, 15 * s, 13 * s, 10, 170, fill="#7A1F2B", outline=O, w=2.5 * s, a=a)
    c.circ(hx - 29 * s, hy + 12 * s, 7 * s, fill="#FF8FA3", a=a * 0.45)
    c.circ(hx + 29 * s, hy + 12 * s, 7 * s, fill="#FF8FA3", a=a * 0.45)
    if hat == "top":
        c.rect(hx - 32 * s, hy - r - 66 * s, hx + 32 * s, hy - r + 6 * s, fill="#1F1F2E", outline=O, w=3 * s, a=a)
        c.rect(hx - 32 * s, hy - r - 10 * s, hx + 32 * s, hy - r + 2 * s, fill=CON, a=a)
        c.rect(hx - 52 * s, hy - r + 2 * s, hx + 52 * s, hy - r + 12 * s, fill="#1F1F2E", outline=O, w=3 * s, r=4 * s, a=a)
    elif hat == "cap":
        c.chord(hx, hy - 6 * s, r + 2 * s, r + 2 * s, 180, 360, fill=hatcol, outline=O, w=3 * s, a=a)
        c.ell(hx + 34 * s, hy - 8 * s, 30 * s, 8 * s, fill=hatcol, outline=O, w=3 * s, a=a)
    elif hat == "hard":
        c.chord(hx, hy - 8 * s, r + 4 * s, r + 6 * s, 180, 360, fill="#FACC15", outline=O, w=3 * s, a=a)
        c.rect(hx - r - 10 * s, hy - 12 * s, hx + r + 10 * s, hy - 2 * s, fill="#FACC15", outline=O, w=3 * s, r=4 * s, a=a)
    return {"head": (hx, hy), "rhand": (x + (tw - 8 * s) + math.sin(math.radians(ra)) * 64 * s,
                                        sh + math.cos(math.radians(ra)) * 64 * s),
            "lhand": (x - (tw - 8 * s) - math.sin(math.radians(la)) * 64 * s,
                      sh + math.cos(math.radians(la)) * 64 * s), "top": hy - r}


def professor(c, x, y, s, talk, blink, la=25, ra=25, wink=False, a=1.0):
    for side in (-1, 1):
        c.line([(x + side * 30 * s, y + 72 * s), (x + side * 36 * s, y + 128 * s)], O, 9 * s, a)
        c.ell(x + side * 46 * s, y + 132 * s, 20 * s, 9 * s, fill=O, a=a)
    for side, ang in ((-1, la), (1, ra)):
        sx, sy = x + side * 98 * s, y + 12 * s
        t_ = math.radians(ang)
        hx, hy = sx + side * math.sin(t_) * 72 * s, sy + math.cos(t_) * 72 * s
        c.line([(sx, sy), (hx, hy)], O, 8 * s, a)
        c.circ(hx, hy, 17 * s, fill="#FFFFFF", outline=O, w=4 * s, a=a)
    for side in (-1, 1):
        c.ell(x + side * 112 * s, y, 20 * s, 13 * s, fill=LEMON, outline=O, w=5 * s, a=a)
    c.ell(x, y, 114 * s, 90 * s, fill=LEMON, outline=O, w=6 * s, a=a)
    c.ell(x - 48 * s, y - 42 * s, 24 * s, 12 * s, fill="#FFFFFF", a=a * 0.55)
    ey = y - 14 * s
    for side in (-1, 1):
        ex = x + side * 36 * s
        if blink or (wink and side > 0):
            c.arc(ex, ey + 4 * s, 13 * s, 9 * s, 200, 340, O, 4 * s, a)
        else:
            c.ell(ex, ey, 16 * s, 19 * s, fill="#FFFFFF", outline=O, w=3 * s, a=a)
            c.circ(ex + 3 * s, ey + 2 * s, 8 * s, fill=O, a=a)
            c.circ(ex + 6 * s, ey - 2 * s, 3 * s, fill="#FFFFFF", a=a)
        c.circ(ex, ey, 27 * s, outline=O, w=5 * s, a=a)
    c.line([(x - 9 * s, ey - 4 * s), (x + 9 * s, ey - 4 * s)], O, 5 * s, a)
    my = y + 40 * s
    if talk > 0.08:
        oh = (6 + 26 * talk) * s
        c.ell(x, my, 22 * s, oh, fill="#7A1F2B", outline=O, w=4 * s, a=a)
        c.chord(x, my + oh * 0.45, 13 * s, oh * 0.5, 180, 360, fill="#FF7B8A", a=a)
    else:
        c.chord(x, my - 10 * s, 26 * s, 20 * s, 15, 165, fill="#7A1F2B", outline=O, w=4 * s, a=a)
    c.circ(x - 66 * s, y + 22 * s, 11 * s, fill="#FF8FA3", a=a * 0.5)
    c.circ(x + 66 * s, y + 22 * s, 11 * s, fill="#FF8FA3", a=a * 0.5)
    c.rect(x - 40 * s, y - 112 * s, x + 40 * s, y - 86 * s, fill=O, r=6 * s, a=a)
    c.poly([(x - 78 * s, y - 112 * s), (x, y - 138 * s), (x + 78 * s, y - 112 * s), (x, y - 92 * s)], fill=O, a=a)
    c.line([(x, y - 114 * s), (x + 58 * s, y - 104 * s), (x + 62 * s, y - 70 * s)], "#FACC15", 4 * s, a)
    c.circ(x + 62 * s, y - 66 * s, 7 * s, fill="#FACC15", a=a)

# ----------------------------------------------------------------- props ------

def coin(c, x, y, r=16, a=1.0):
    c.circ(x, y, r, fill="#FFC93C", outline=O, w=3, a=a)
    c.text(x, y + 1, "$", r * 1.3, "#B7791F", a, "fredb")


def lemon(c, x, y, s=1.0, a=1.0):
    c.ell(x, y, 24 * s, 17 * s, fill=LEMON, outline=O, w=3 * s, a=a)
    c.ell(x - 8 * s, y - 6 * s, 6 * s, 3 * s, fill="#FFFFFF", a=a * 0.6)


def stand(c, x, y, s=1.0, stripe=CAP, sign="LEMONADE", price="$2.00", jar=0, sparkle=0.0, a=1.0):
    top = y - 135 * s
    for side in (-1, 1):
        c.rect(x + side * 150 * s - 8 * s, top - 225 * s, x + side * 150 * s + 8 * s, top, fill="#A0522D", outline=O, w=3 * s, a=a)
    n, w = 7, 360 * s / 7
    for i in range(n):
        col = stripe if i % 2 == 0 else "#FFFFFF"
        x0 = x - 180 * s + i * w
        c.chord(x0 + w / 2, top - 185 * s, w / 2, 20 * s, 0, 180, fill=col, outline=O, w=3 * s, a=a)
        c.rect(x0, top - 240 * s, x0 + w, top - 185 * s, fill=col, a=a)
    c.rect(x - 180 * s, top - 240 * s, x + 180 * s, top - 185 * s, outline=O, w=4 * s, a=a)
    c.rect(x - 160 * s, top, x + 160 * s, y, fill="#D9A066", outline=O, w=4 * s, a=a)
    for k in (-1, 0, 1):
        c.line([(x + k * 60 * s, top + 10 * s), (x + k * 60 * s, y - 6 * s)], "#B07A48", 3 * s, a)
    c.rect(x - 175 * s, top - 14 * s, x + 175 * s, top + 8 * s, fill="#8B5A2B", outline=O, w=4 * s, r=4 * s, a=a)
    c.rect(x - 125 * s, top + 26 * s, x + 125 * s, top + 92 * s, fill="#FFF6D5", outline=O, w=3 * s, r=12 * s, a=a)
    c.text(x, top + 61 * s, sign, 36 * s, "#E85D04", a, "lucky")
    px, py = x - 100 * s, top - 14 * s
    c.poly([(px - 28 * s, py - 70 * s), (px + 28 * s, py - 70 * s), (px + 34 * s, py), (px - 34 * s, py)], fill="#FFE66D", outline=O, w=3 * s, a=a)
    c.poly([(px + 28 * s, py - 70 * s), (px + 44 * s, py - 80 * s), (px + 32 * s, py - 58 * s)], fill="#FFE66D", outline=O, w=3 * s, a=a)
    c.arc(px - 34 * s, py - 38 * s, 18 * s, 22 * s, 90, 270, O, 5 * s, a)
    for k in range(2):
        cx = x - 30 * s + k * 50 * s
        c.poly([(cx - 16 * s, py - 44 * s), (cx + 16 * s, py - 44 * s), (cx + 12 * s, py), (cx - 12 * s, py)], fill="#FFF3B0", outline=O, w=3 * s, a=a)
    jx = x + 115 * s
    c.rect(jx - 26 * s, py - 62 * s, jx + 26 * s, py, fill="#DFF6FF", outline=O, w=3 * s, r=8 * s, a=a * 0.9)
    for k in range(min(jar, 8)):
        coin(c, jx - 9 * s + (k % 2) * 18 * s, py - 10 * s - (k // 2) * 12 * s, 9 * s, a)
    c.line([(x + 120 * s, top - 185 * s), (x + 120 * s, top - 150 * s)], O, 3 * s, a)
    c.rect(x + 70 * s, top - 150 * s, x + 170 * s, top - 106 * s, fill="#FFFFFF", outline=O, w=3 * s, r=8 * s, a=a)
    c.text(x + 120 * s, top - 128 * s, price, 30 * s, O, a, "fredb")
    if sparkle > 0:
        for k in range(4):
            ang = sparkle * 6 + k * math.pi / 2
            sx, sy = px + math.cos(ang) * 60 * s, py - 40 * s + math.sin(ang) * 50 * s
            star(c, sx, sy, 12 * s, "#FFFFFF", a * clamp(2 - sparkle))
    return {"jar": (jx, py - 40 * s), "top": top}


def star(c, x, y, r, col, a=1.0, n=4, inner=0.35, ang=0.0):
    pts = []
    for i in range(n * 2):
        rr = r if i % 2 == 0 else r * inner
        th = ang + i * math.pi / n - math.pi / 2
        pts.append((x + math.cos(th) * rr, y + math.sin(th) * rr))
    c.poly(pts, fill=col, a=a)


def burst(c, x, y, r, col, text, size, k, tcol="#FFFFFF", t=0.0):
    if k <= 0:
        return
    sc = 0.3 + 0.7 * k
    pts = []
    for i in range(24):
        rr = r * sc * (1 if i % 2 == 0 else 0.78)
        th = t * 0.6 + i * math.pi / 12
        pts.append((x + math.cos(th) * rr, y + math.sin(th) * rr))
    c.poly(pts, fill=col, outline=O, w=4, a=clamp(k * 3))
    c.text(x, y, text, size * sc, tcol, clamp(k * 3), "lucky", stroke=3)


def bubble(c, x, y, text, k, tail=None, size=34, maxw=520, think=False, col="#FFFFFF", tcol=O, f="fredb"):
    if k <= 0:
        return
    sc = 0.4 + 0.6 * k
    al = clamp(k * 4)
    fs = size * sc
    lines = c.wrap(text, size, maxw, f)
    tw = max(c.width(ln, size, f) for ln in lines) * sc
    bw, bh = tw + 56 * sc, len(lines) * fs * 1.18 + 34 * sc
    if tail:
        tx, ty = tail
        if think:
            for j, rr in enumerate((14, 9)):
                u = 0.45 + j * 0.3
                c.circ(lerp(x, tx, u), lerp(y + bh / 2, ty, u), rr * sc, fill=col, outline=O, w=3, a=al)
        else:
            bx = x + clamp((tx - x) / 3, -bw / 3, bw / 3)
            c.poly([(bx - 20 * sc, y + bh / 2 - 6), (bx + 20 * sc, y + bh / 2 - 6), (tx, ty)], fill=col, outline=O, w=4, a=al)
    c.rect(x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2, fill=col, outline=O, w=4, r=min(30 * sc, bh / 2), a=al)
    if tail and not think:
        bx = x + clamp((tail[0] - x) / 3, -bw / 3, bw / 3)
        c.poly([(bx - 16 * sc, y + bh / 2 - 8), (bx + 16 * sc, y + bh / 2 - 8), (bx, y + bh / 2 + 6)], fill=col, a=al)
    y0 = y - (len(lines) - 1) * fs * 1.18 / 2
    for i, ln in enumerate(lines):
        c.text(x, y0 + i * fs * 1.18, ln, fs, tcol, al, f)


def pill(c, x, y, text, col, k, size=40):
    if k <= 0:
        return
    sc = 0.4 + 0.6 * k
    w = c.width(text, size, "lucky") * sc + 60 * sc
    c.rect(x - w / 2, y - 34 * sc, x + w / 2, y + 30 * sc, fill=col, outline=O, w=4, r=32 * sc, a=clamp(k * 4))
    c.text(x, y, text, size * sc, "#FFFFFF", clamp(k * 4), "lucky", stroke=3)


def banner(c, text, col, k):
    if k <= 0 or not text:
        return
    y = 92 - (1 - min(k, 1.0)) * 240 + (k - 1) * 12 * (k > 1)
    size = 64 if len(text) < 16 else 52
    w = c.width(text, size, "lucky") + 90
    for side in (-1, 1):
        ex = 960 + side * w / 2
        c.poly([(ex - side * 20, y - 22), (ex + side * 70, y - 22), (ex + side * 46, y + 8), (ex + side * 70, y + 38),
                (ex - side * 20, y + 38)], fill=col, outline=O, w=4)
        c.poly([(ex - side * 20, y + 38), (ex, y + 54), (ex, y + 30)], fill=O)
    c.rect(960 - w / 2, y - 40, 960 + w / 2, y + 44, fill=col, outline=O, w=5, r=10)
    c.text(960, y + 4, text, size, "#FFFFFF", 1, "lucky", stroke=4)


def tree(c, x, y, s=1.0, t=0.0, a=1.0, lemons=True):
    sway = 4 * math.sin(t * 1.4 + x * 0.013) * s
    c.rect(x - 16 * s, y - 150 * s, x + 16 * s, y, fill="#8B5A2B", outline=O, w=4 * s, r=6 * s, a=a)
    for dx, dy, r in ((-70, -170, 66), (70, -170, 66), (0, -215, 90)):
        c.circ(x + dx * s + sway, y + dy * s, r * s, fill=LEAF, outline=O, w=4 * s, a=a)
    if lemons:
        for dx, dy in ((-40, -205), (32, -240), (62, -160), (-80, -150), (8, -168)):
            c.ell(x + dx * s + sway, y + dy * s, 13 * s, 10 * s, fill=LEMON, outline=O, w=2.5 * s, a=a)


def house(c, x, y, s=1.0, col="#FFFFFF", roof="#E76F51", a=1.0):
    c.rect(x - 80 * s, y - 120 * s, x + 80 * s, y, fill=col, outline=O, w=4 * s, a=a)
    c.poly([(x - 102 * s, y - 116 * s), (x, y - 200 * s), (x + 102 * s, y - 116 * s)], fill=roof, outline=O, w=4 * s, a=a)
    c.rect(x - 20 * s, y - 64 * s, x + 20 * s, y, fill="#8B5A2B", outline=O, w=3 * s, a=a)
    c.rect(x + 36 * s, y - 96 * s, x + 66 * s, y - 66 * s, fill="#9ED8FF", outline=O, w=3 * s, a=a)
    c.rect(x - 66 * s, y - 96 * s, x - 36 * s, y - 66 * s, fill="#9ED8FF", outline=O, w=3 * s, a=a)


def pop_at(t, t0, base=0.35):
    """Scale and alpha for a springy pop-in that starts at t0."""
    k = spring(t - t0)
    return base + (1 - base) * k, clamp((t - t0) / 0.12)

# ----------------------------------------------------------------- scenes -----
# Every scene gets a dict K of named times (from its narration beats); the same times
# drive both the drawing and the sound effects.

def at(b, i, f=0.0):
    return b[i]["s"] + f * (b[i]["e"] - b[i]["s"])


def keys_intro(sc, b):
    K = dict(name=at(b, 0, 0.1), cap=at(b, 1, 0.5), soc=at(b, 1, 0.82),
             coins=[at(b, 2, 0.02) + 0.11 * j for j in range(8)], out=at(b, 2, 0.42),
             stand=at(b, 2, 0.6), ask=at(b, 2, 0.75))
    sfx = [(K["name"], "pop"), (K["cap"], "boing"), (K["soc"], "boing"), (K["out"], "whoosh"),
           (K["stand"], "pop"), (K["ask"], "pop")] + [(t, "ding") for t in K["coins"][::2]]
    return K, sfx


def draw_intro(c, t, K):
    k = spring(t - K["name"])
    if t < K["cap"] - 0.2 + 0.4:
        out = clamp((t - (K["cap"] - 0.2)) / 0.3)
        pill(c, 960, 700, "PROFESSOR LEMON", CAP, k * (1 - out), 44)
    out = ease_io((t - K["out"]) / 0.6)
    for side, kk, col, label in ((-1, K["cap"], CAP, "CAPITALISM"), (1, K["soc"], SOC, "SOCIALISM")):
        tau = t - kk
        if tau <= 0 or out >= 1:
            continue
        drop = (1 - spring(tau, 9, 4.5)) * -650
        x = 960 + side * 610 + side * out * 900
        c.rect(x - 12, 420 + drop, x + 12, 880, fill="#A0522D", outline=O, w=4)
        c.rect(x - 230, 330 + drop, x + 230, 460 + drop, fill=col, outline=O, w=6, r=18)
        c.text(x, 398 + drop, label, 58, "#FFFFFF", 1, "lucky", stroke=4)
        for j, tc in enumerate(K["coins"]):
            u = (t - tc) / 0.9
            if 0 < u < 1 and (j % 2 == (side > 0)):
                cx = x + (j - 3.5) * 40 * (1 - u * 0.2)
                coin(c, cx, 320 + drop - 260 * (4 * u * (1 - u)), 18, 1 - max(0, u - 0.8) * 5)
    s, al = pop_at(t, K["stand"])
    if al > 0:
        stand(c, 1300, 880, s, "#FFB703", "???", "$ ?", a=al)
        bubble(c, 1300, 360, "Who should own it?", spring(t - K["ask"]), (1290, 470), 40)


def keys_cap(sc, b):
    K = dict(banner=sc["start"] + 0.25, walk0=b[0]["s"] + 0.05, walk1=at(b, 0, 0.4), lily=at(b, 0, 0.55),
             max=b[1]["s"] + 0.1, wow=b[1]["s"] + 0.45, cust=b[1]["e"] - 0.4, drop1=at(b, 2, 0.18),
             drop2=at(b, 2, 0.3), better=at(b, 2, 0.48), straw=at(b, 2, 0.72),
             coins=[b[3]["s"] - 0.2 + 0.3 * j for j in range(9)], think=at(b, 3, 0.2))
    sfx = [(K["banner"], "pop"), (K["lily"], "pop"), (K["max"], "boing"), (K["wow"], "pop"),
           (K["drop1"], "boing"), (K["drop2"], "boing"), (K["better"], "ding"), (K["straw"], "pop"),
           (K["straw"] + 0.1, "ding"), (K["think"], "pop")] + [(t + 0.6, "ding") for t in K["coins"]]
    return K, sfx


def price_at(t, t0, p0, p1):
    u = ease_out((t - t0) / 0.6)
    return f"${lerp(p0, p1, u):.2f}"


def draw_cap(c, t, K):
    u = clamp((t - K["walk0"]) / (K["walk1"] - K["walk0"]))
    lx = lerp(-150, 520, ease_io(u))
    walking = 0 < u < 1
    if t >= K["walk0"]:
        person(c, lx, 860, 1.0, "#FF6F59", SKINS[0], "#6B3E26", "pony", walk=t * 9 if walking else None,
               hop=abs(math.sin(t * 9)) * 6 if walking else 0, mood="surprised" if K["wow"] <= t < K["wow"] + 2.2 else "happy",
               blink=(t % 3.3) < 0.12, gaze=1 if t > K["max"] else 0, la=12, ra=12 + 20 * (t > K["lily"]) * math.sin(t * 2) ** 2)
    jars = [sum(1 for j, tc in enumerate(K["coins"]) if t > tc + 0.6 and j % 3 == 0),
            sum(1 for j, tc in enumerate(K["coins"]) if t > tc + 0.6 and j % 3 != 0)]
    s, al = pop_at(t, K["lily"])
    better = clamp((t - K["better"]) / 1.5) if t > K["better"] else 0
    if al > 0:
        stand(c, 520, 880, s, CAP, "LEMONADE", price_at(t, K["drop1"], 2.0, 1.5) if t > K["drop1"] else "$2.00",
              jars[0], better * 2, al)
    if t > K["wow"]:
        k = spring(t - K["wow"])
        c.text(560, 545 - 20 * k, "!", 90 * (0.4 + 0.6 * k), CON, clamp(3 - (t - K["wow"])), "lucky", stroke=4)
    tau = t - K["max"]
    if tau > 0:
        rise = (1 - spring(tau, 10, 5)) * 260
        straw = t > K["straw"]
        info = person(c, 1400, 860 + rise, 1.0, "#4D96FF", SKINS[1], "#2E1F14", "short", hat="cap", hatcol="#FFD23F",
                      ra=165 if straw else 14, la=14, blink=((t + 1.3) % 3.7) < 0.12, gaze=-1)
        s, al = pop_at(t, K["max"], 0.6)
        stand(c, 1400, 880, s, "#4D96FF", "LEMONADE", price_at(t, K["drop2"], 2.0, 1.25) if t > K["drop2"] else "$2.00",
              jars[1], better * 2, al)
        if straw:
            hx, hy = info["rhand"]
            k = spring(t - K["straw"])
            pts = [(hx + 26 * math.sin(v * 0.9) * k, hy - v * 5.2 * k) for v in range(0, 26)]
            for j in range(len(pts) - 1):
                c.line([pts[j], pts[j + 1]], CON if (j // 2) % 2 == 0 else "#FFFFFF", 10)
            burst(c, hx + 120, hy - 110, 70, "#FFD23F", "NEW!", 34, spring(t - K["straw"] - 0.1), CON, t)
    tau = t - K["cust"]
    if tau > 0:
        for j, (x0, shirt, sk, hair) in enumerate(((820, "#B5179E", SKINS[2], "#222222"), (965, PRO, SKINS[3], "#111111"),
                                                   (1110, "#F15BB5", SKINS[4], "#5A3A22"))):
            u = clamp((tau - j * 0.25) / 1.4)
            x = lerp(2100 + j * 140, x0, ease_out(u))
            pay = any(0 < t - tc < 0.35 for i, tc in enumerate(K["coins"]) if i % 3 == j)
            person(c, x, 975, 0.78, shirt, sk, hair, ["curly", "short", "bun"][j], walk=t * 10 if u < 1 else None,
                   ra=110 if pay else 15, la=15, hop=abs(math.sin(t * 3 + j)) * 5 if u >= 1 else 0,
                   gaze=-1 if j == 0 else 1, blink=((t + j) % 4.1) < 0.12)
    for j, tc in enumerate(K["coins"]):
        u = (t - tc) / 0.6
        if 0 < u < 1:
            src = (820 + 145 * (j % 3) + 30, 860)
            dst = (520 + 115, 680) if j % 3 == 0 else (1400 + 115, 680)
            coin(c, lerp(src[0], dst[0], u), lerp(src[1], dst[1], u) - 260 * 4 * u * (1 - u), 15)
    bubble(c, 1450, 300, "Note to self: people LOVE crazy straws. Make more!", spring(t - K["think"]),
           (1430, 430), 30, 430, think=True)


def keys_capdeb(sc, b):
    c0, c1 = b[2]["s"] - 0.1, b[2]["e"] + 0.35
    peaks = [(0.1155, "BOOM!"), (0.401, "BUST!"), (0.687, "BOOM!"), (0.95, "BUST!")]
    K = dict(fans=b[0]["s"], chart0=b[0]["s"], chart1=at(b, 0, 0.8), icons=[at(b, 0, f) for f in (0.22, 0.45, 0.68)],
             critics=b[1]["s"], rich=at(b, 1, 0.3), poor=at(b, 1, 0.62), c0=c0, c1=c1,
             labels=[(c0 + u * (c1 - c0), txt, u) for u, txt in peaks], fac=at(b, 3, 0.4), wilt=b[3]["s"])
    sfx = [(K["fans"], "pop"), (K["critics"], "pop"), (K["rich"], "pop"), (K["poor"], "pop"), (K["fac"], "pop")]
    sfx += [(t, "pop") for t in K["icons"]] + [(t, "boing") for t, _, _ in K["labels"]] + [(c0, "whoosh")]
    return K, sfx


def cd_fans(c, t, K):
    pill(c, 960, 215, "FANS SAY", PRO, spring(t - K["fans"]))
    x0, x1, y0 = 360, 1560, 860
    c.line([(x0, 330), (x0, y0), (x1 + 40, y0)], O, 7)
    u = ease_out((t - K["chart0"]) / (K["chart1"] - K["chart0"]))
    n = 40
    pts = [(lerp(x0 + 20, x1, i / n), y0 - 40 - 430 * (i / n) ** 1.6 - 18 * math.sin(i * 1.3)) for i in range(n + 1)]
    m = max(2, int(u * n) + 1)
    c.line(pts[:m], PRO, 12)
    tx, ty = pts[m - 1]
    dx, dy = pts[m - 1][0] - pts[m - 2][0], pts[m - 1][1] - pts[m - 2][1]
    ang = math.atan2(dy, dx)
    fl = 8 * math.sin(t * 40)
    c.poly(rot([(-30, -8), (-58 - fl, 0), (-30, 8)], tx, ty, ang), fill="#FF7B00")
    c.poly(rot([(36, 0), (12, -15), (-30, -15), (-30, 15), (12, 15)], tx, ty, ang), fill="#FFFFFF", outline=O, w=4)
    c.poly(rot([(-30, -15), (-44, -30), (-16, -15)], tx, ty, ang), fill=CON, outline=O, w=3)
    c.poly(rot([(-30, 15), (-44, 30), (-16, 15)], tx, ty, ang), fill=CON, outline=O, w=3)
    wx, wy = rot([(6, 0)], tx, ty, ang)[0]
    c.circ(wx, wy, 7, fill="#9ED8FF", outline=O, w=3)
    for (kt, label, ix, iy, kind) in zip(K["icons"], ("Innovation", "Choice", "Growth"), (560, 960, 1360),
                                         (560, 470, 330), ("bulb", "bag", "up")):
        s, al = pop_at(t, kt)
        if al <= 0:
            continue
        iy -= 30
        if kind == "bulb":
            c.circ(ix, iy - 20, 38 * s, fill="#FFE66D", outline=O, w=4, a=al)
            c.rect(ix - 16 * s, iy + 14 * s, ix + 16 * s, iy + 36 * s, fill="#9CA3AF", outline=O, w=3, a=al)
        elif kind == "bag":
            c.arc(ix, iy - 30 * s, 20 * s, 22 * s, 180, 360, O, 5, al)
            c.rect(ix - 36 * s, iy - 30 * s, ix + 36 * s, iy + 34 * s, fill="#F15BB5", outline=O, w=4, r=8, a=al)
        else:
            for j, hgt in enumerate((30, 55, 85)):
                c.rect(ix - 50 * s + j * 36 * s, iy + 34 * s - hgt * s, ix - 22 * s + j * 36 * s, iy + 34 * s,
                       fill=PRO, outline=O, w=3, a=al)
        c.text(ix, iy + 75, label, 34 * s, O, al, "fredb", stroke=0)


def cd_rich(c, t, K):
    pill(c, 960, 215, "CRITICS SAY", CON, spring(t - K["critics"]))
    x, y = 560, 880
    c.rect(x - 250, y - 330, x + 250, y, fill="#FFF1E6", outline=O, w=5)
    c.poly([(x - 285, y - 325), (x, y - 470), (x + 285, y - 325)], fill="#E9C46A", outline=O, w=5)
    coin(c, x, y - 380, 28)
    for k in range(5):
        cx = x - 200 + k * 100
        c.rect(cx - 14, y - 310, cx + 14, y - 20, fill="#FFFFFF", outline=O, w=3)
    for k in range(4):
        cx = x - 150 + k * 100
        c.rect(cx - 26, y - 280, cx + 26, y - 220, fill="#9ED8FF", outline=O, w=3)
    c.rect(x - 40, y - 120, x + 40, y, fill="#8B5A2B", outline=O, w=4, r=30)
    person(c, x + 330, y, 0.95, "#FF6F59", SKINS[0], "#6B3E26", "pony", hat="top", ra=120, la=10,
           blink=(t % 3.3) < 0.12)
    bubble(c, x + 330, 390, "Business is BOOMING!", spring(t - K["rich"]), (x + 330, 540), 32, 320)
    hx = 1520
    c.poly([(hx - 120, y), (hx - 110, y - 150), (hx + 110, y - 140), (hx + 120, y)], fill="#B08968", outline=O, w=4)
    c.poly([(hx - 140, y - 140), (hx - 10, y - 230), (hx + 140, y - 150)], fill="#7F5539", outline=O, w=4)
    c.rect(hx + 30, y - 110, hx + 80, y - 70, fill="#DDB892", outline=O, w=3)
    c.rect(hx - 70, y - 90, hx - 20, y, fill="#3E2C23", outline=O, w=3)
    person(c, hx - 230, y, 0.95, "#6C757D", SKINS[3], "#111111", "short", hat="hard", mood="tired", la=10, ra=40,
           blink=((t + 2) % 3.9) < 0.12)
    bubble(c, hx - 230, 420, "Can I get a raise?", spring(t - K["poor"]), (hx - 230, 560), 32, 300)


def track_y(u):
    return 640 - 230 * math.sin(2 * math.pi * 1.75 * u + 0.3)


def cd_coaster(c, t, K):
    pill(c, 960, 215, "CRITICS SAY", CON, 1.0)
    xs = [lerp(80, 1840, i / 120) for i in range(121)]
    ys = [track_y(i / 120) for i in range(121)]
    for i in range(0, 121, 6):
        c.line([(xs[i], ys[i]), (xs[i], 880)], "#8B5A2B", 6)
    c.line(list(zip(xs, ys)), O, 16)
    c.line(list(zip(xs, ys)), CON, 8)
    u = clamp((t - K["c0"]) / (K["c1"] - K["c0"]))
    cx, cy = lerp(80, 1840, u), track_y(u)
    slope = (track_y(u + 0.002) - track_y(u - 0.002)) / (0.004 * 1760)
    ang = math.atan(slope)
    for j, (sk, col) in enumerate(((SKINS[0], "#FF6F59"), (SKINS[1], "#4D96FF"))):
        hx, hy = rot([(-22 + j * 44, -62)], cx, cy, ang)[0]
        c.circ(hx, hy, 22, fill=sk, outline=O, w=3)
        if slope > 0.2:
            c.ell(hx, hy + 8, 6, 8, fill="#7A1F2B", outline=O, w=2)
        else:
            c.chord(hx, hy + 4, 9, 8, 10, 170, fill="#7A1F2B", outline=O, w=2)
        c.line(rot([(-30 + j * 44, -40), (-38 + j * 44, -90 - 10 * (slope > 0.2))], cx, cy, ang), O, 5)
    c.poly(rot([(-62, -42), (62, -42), (54, -6), (-54, -6)], cx, cy, ang), fill=CAP, outline=O, w=4)
    for tt, txt, uu in K["labels"]:
        k = spring(t - tt)
        burst(c, lerp(80, 1840, uu), track_y(uu) + (-120 if txt == "BOOM!" else 120), 80,
              PRO if txt == "BOOM!" else CON, txt, 34, k, t=t)


def cd_factory(c, t, K):
    pill(c, 960, 215, "CRITICS SAY", CON, 1.0)
    x, y = 640, 880
    for k, cx in enumerate((520, 640)):
        c.rect(cx - 24, y - 470, cx + 24, y - 300, fill="#9CA3AF", outline=O, w=4)
        for j in range(5):
            ph = ((t * 0.35 + j / 5 + k * 0.1) % 1)
            c.circ(cx + 520 * ph + 30 * math.sin(j + t), y - 490 - 160 * ph, 26 + 60 * ph, fill="#8D99AE", a=0.85 * (1 - ph))
    c.poly([(x - 260, y), (x - 260, y - 300), (x - 170, y - 360), (x - 170, y - 300), (x - 80, y - 360), (x - 80, y - 300),
            (x + 10, y - 360), (x + 10, y - 300), (x + 260, y - 300), (x + 260, y)], fill="#ADB5BD", outline=O, w=5)
    for side in (-1, 1):
        c.ell(x + side * 70, y - 200, 30, 34, fill="#FFFFFF", outline=O, w=4)
        c.circ(x + side * 70 + 8, y - 196, 13, fill=O)
        c.line([(x + side * 110, y - 252), (x + side * 30, y - 238)], O, 6)
    c.arc(x, y - 120, 60, 26, 10, 170, O, 7)
    c.rect(x - 40, y - 70, x + 40, y, fill="#6C757D", outline=O, w=4)
    bubble(c, x + 90, 300, "Not my problem!", spring(t - K["fac"]), (x + 40, 470), 38, 400)
    fx = 1450
    droop = clamp((t - K["wilt"]) / 2.5) * 0.9
    tip = (fx + 120 * math.sin(droop), y - 220 * math.cos(droop * 0.7))
    c.line([(fx, y), (fx + 20, y - 110), tip], LEAF, 10)
    c.ell(fx + 40, y - 100, 34, 14, fill=LEAF, outline=O, w=3)
    for k in range(8):
        ang = k * math.pi / 4
        c.circ(tip[0] + math.cos(ang) * 34, tip[1] + math.sin(ang) * 34, 22, fill="#FF8FAB", outline=O, w=3)
    c.circ(tip[0], tip[1], 26, fill="#FFD93B", outline=O, w=3)
    c.arc(tip[0], tip[1] + 12, 10, 6, 200, 340, O, 3)
    c.line([(tip[0] - 12, tip[1] - 6), (tip[0] - 4, tip[1] - 6)], O, 3)
    c.line([(tip[0] + 4, tip[1] - 6), (tip[0] + 12, tip[1] - 6)], O, 3)
    if droop > 0.3:
        c.text(tip[0] + 70, tip[1] - 50, "cough!", 30, MUTED_INK, clamp(droop * 2 - 0.6), "fredb")


MUTED_INK = "#5C6475"


def keys_soc(sc, b):
    K = dict(banner=sc["start"] + 0.25, trees=[b[0]["s"] + 0.05 + 0.16 * j for j in range(4)], sign=at(b, 0, 0.55),
             plan=b[1]["s"], hands=[at(b, 1, 0.42) + 0.14 * j for j in range(5)], pour0=b[2]["s"],
             pour1=at(b, 2, 0.5), icons=[at(b, 2, f) for f in (0.6, 0.73, 0.86)])
    sfx = [(K["banner"], "pop"), (K["sign"], "boing")] + [(t, "pop") for t in K["trees"] + K["hands"] + K["icons"]]
    return K, sfx


def so_grove(c, t, K):
    for x, kt in zip((300, 600, 1320, 1620), K["trees"]):
        s, al = pop_at(t, kt, 0.4)
        if al > 0:
            tree(c, x, 880, s * 1.15, t, al)
    tau = t - K["sign"]
    if tau > 0:
        drop = (1 - spring(tau, 9, 4.5)) * -700
        c.rect(948, 520 + drop, 972, 880, fill="#8B5A2B", outline=O, w=4)
        c.rect(700, 390 + drop, 1220, 560 + drop, fill="#DDB892", outline=O, w=6, r=14)
        c.text(960, 448 + drop, "EVERYONE'S", 56, "#7F5539", 1, "lucky")
        c.text(960, 512 + drop, "LEMON GROVE", 56, SOC, 1, "lucky", stroke=3)


def so_plan(c, t, K):
    looks = [("#E76F51", SKINS[0], "#4A2C1A", "short"), ("#2A9D8F", SKINS[3], "#111111", "curly"),
             ("#F4A261", SKINS[2], "#C08552", "bun"), ("#457B9D", SKINS[1], "#2E1F14", "short"),
             ("#8338EC", SKINS[4], "#111111", "pony")]
    for j, (shirt, sk, hair, style) in enumerate(looks):
        up = spring(t - K["hands"][j]) if t > K["hands"][j] else 0
        person(c, 380 + j * 170, 845, 0.9, shirt, sk, hair, style, hat="hard" if j % 2 else None,
               ra=lerp(15, 165, min(up, 1.1)), la=15, blink=((t + j * 0.7) % 3.6) < 0.12, gaze=1)
    c.rect(270, 742, 1190, 772, fill="#8B5A2B", outline=O, w=4, r=6)
    c.rect(290, 772, 1170, 880, fill="#A0522D", outline=O, w=4)
    ex = 1500
    for side in (-1, 1):
        c.line([(ex, 420), (ex + side * 130, 880)], "#8B5A2B", 12)
    c.rect(ex - 210, 300, ex + 210, 640, fill="#FFFFFF", outline=O, w=5, r=10)
    c.text(ex, 350, "THE PLAN", 52, SOC, 1, "lucky", stroke=0)
    for j, line in enumerate(("Lemons: 100", "Cups: 100", "Crazy straws: 0")):
        k = clamp((t - K["plan"] - 0.4 - j * 0.5) / 0.3)
        c.text(ex - 170, 430 + j * 62, line, 38, O, k, "fredb", "lm")
        c.line([(ex - 190, 430 + j * 62), (ex - 178, 430 + j * 62)], SOC, 6, k)


def pitcher(c, x, y, tilt, s=1.0):
    body = [(-44, -64), (44, -64), (54, 66), (-54, 66)]
    c.poly(rot([(p * s, q * s) for p, q in [(-48, -8), (48, -8), (54, 66), (-54, 66)]], x, y, tilt), fill="#FFE66D")
    c.poly(rot([(p * s, q * s) for p, q in body], x, y, tilt), outline=O, w=5, fill=None)
    c.poly(rot([(p * s, q * s) for p, q in [(44, -64), (70, -78), (52, -44)]], x, y, tilt), fill="#FFFFFF", outline=O, w=4)
    c.line(rot([(-48, -40), (-84, -26), (-84, 26), (-52, 40)], x, y, tilt), O, 9)


def cup(c, x, y, level, a=1.0):
    c.poly([(x - 48, y - 120), (x + 48, y - 120), (x + 36, y), (x - 36, y)], fill="#FFFFFF", a=a * 0.85)
    if level > 0:
        h = 112 * level
        hw = 36 + 12 * h / 120
        c.poly([(x - hw, y - h), (x + hw, y - h), (x + 36, y - 3), (x - 36, y - 3)], fill="#FFE66D", a=a)
    c.poly([(x - 48, y - 120), (x + 48, y - 120), (x + 36, y), (x - 36, y)], outline=O, w=4, a=a)


def so_share(c, t, K):
    xs = [460 + i * 200 for i in range(6)]
    u = clamp((t - K["pour0"]) / (K["pour1"] - K["pour0"]))
    for i, x in enumerate(xs):
        cup(c, x, 880, clamp(u * 6 - i) * 0.85)
    if 0 < u < 1:
        i = min(5, int(u * 6))
        frac = u * 6 - i
        px = xs[i] - 120 + 10 * math.sin(frac * math.pi)
        tilt = 0.9 * math.sin(clamp(frac * 1.4) * math.pi)
        c.line([(px + 70, 650), (xs[i] - 4, 880 - 112 * clamp(frac) * 0.85)], "#FFE66D", 12, clamp(tilt * 2))
        pitcher(c, px, 640, tilt)
    elif u >= 1:
        pitcher(c, 1700, 640, 0.0)
    for j, (kt, label) in enumerate(zip(K["icons"], ("Healthcare", "Housing", "School"))):
        s, al = pop_at(t, kt)
        if al <= 0:
            continue
        x, y = 620 + j * 340, 540
        if j == 0:
            c.rect(x - 95 * s, y - 150 * s, x + 95 * s, y, fill="#FFFFFF", outline=O, w=4, a=al)
            c.rect(x - 14 * s, y - 130 * s, x + 14 * s, y - 60 * s, fill=CON, a=al)
            c.rect(x - 35 * s, y - 109 * s, x + 35 * s, y - 81 * s, fill=CON, a=al)
            c.rect(x - 22 * s, y - 44 * s, x + 22 * s, y, fill="#9ED8FF", outline=O, w=3, a=al)
        elif j == 1:
            house(c, x, y, s * 0.85, "#FFFFFF", "#E76F51", al)
        else:
            c.rect(x - 100 * s, y - 130 * s, x + 100 * s, y, fill="#FFE8D6", outline=O, w=4, a=al)
            c.poly([(x - 40 * s, y - 130 * s), (x, y - 190 * s), (x + 40 * s, y - 130 * s)], fill=CON, outline=O, w=4, a=al)
            c.circ(x, y - 150 * s, 10 * s, fill=LEMON, outline=O, w=2, a=al)
            for k in (-1, 1):
                c.rect(x + k * 60 * s - 18 * s, y - 100 * s, x + k * 60 * s + 18 * s, y - 64 * s, fill="#9ED8FF", outline=O, w=3, a=al)
            c.rect(x - 20 * s, y - 50 * s, x + 20 * s, y, fill="#8B5A2B", outline=O, w=3, a=al)
        c.text(x, y + 38, label, 34 * s, O, al, "fredb")


def keys_socdeb(sc, b):
    d1 = b[1]["e"] - b[1]["s"]
    K = dict(fans=b[0]["s"], sign=b[0]["s"] + 0.25, fall=at(b, 0, 0.42), critics=b[1]["s"],
             stamps=[b[1]["s"] + 0.3 + 0.55 * j for j in range(int((d1 - 0.5) / 0.55))], pile0=at(b, 1, 0.35),
             pile1=at(b, 1, 0.6), queue=at(b, 1, 0.68), wait=at(b, 1, 0.88), hey=at(b, 2, 0.5),
             boss=b[3]["s"], shout=at(b, 3, 0.25))
    K["land"] = K["fall"] + 0.7
    sfx = [(K["fans"], "pop"), (K["sign"], "pop"), (K["fall"], "fall"), (K["land"], "boing"), (K["land"] + 0.5, "pop"),
           (K["critics"], "pop"), (K["queue"], "pop"), (K["wait"], "pop"), (K["hey"], "pop"), (K["shout"], "pop"),
           (K["shout"], "thud")] + [(t, "thud") for t in K["stamps"]]
    return K, sfx


def sd_net(c, t, K):
    pill(c, 960, 215, "FANS SAY", PRO, spring(t - K["fans"]))
    s, al = pop_at(t, K["sign"])
    c.text(960, 330, "PEOPLE  >  PROFIT", 70 * s, "#FFFFFF", al, "lucky", stroke=5)
    tau = t - K["land"]
    sag = 40 + (90 * math.exp(-3 * tau) * abs(math.cos(8 * tau)) if tau > 0 else 0)
    l, r = (760, 700), (1160, 700)
    person(c, 640, 880, 0.95, "#06D6A0", SKINS[1], "#111111", "curly", la=10, ra=75, blink=(t % 3.1) < 0.12, gaze=1)
    person(c, 1280, 880, 0.95, "#118AB2", SKINS[2], "#7F5539", "bun", la=75, ra=10, blink=((t + 1) % 3.4) < 0.12, gaze=-1)
    pts = [(lerp(l[0], r[0], i / 20), lerp(l[1], r[1], i / 20) + sag * math.sin(math.pi * i / 20)) for i in range(21)]
    ff = t - K["fall"]
    if ff > 0:
        if ff < 0.7:
            fy = lerp(-120, 700 + sag, (ff / 0.7) ** 2)
            mood, arms = "surprised", 165
        else:
            fy = 700 + sag - 160 * math.exp(-3 * tau) * abs(math.sin(6 * tau))
            mood, arms = "happy", 120
        person(c, 960, fy, 0.9, "#FFD166", SKINS[4], "#5A3A22", "short", mood=mood, la=arms, ra=arms)
        if tau > 0.5:
            k = spring(tau - 0.5)
            bubble(c, 1100, 400, "Phew!", k, (1000, 520), 40)
            hx, hy = 830, 430 - 40 * clamp(tau - 0.5)
            c.circ(hx - 14, hy, 16 * min(k, 1.2), fill=CON)
            c.circ(hx + 14, hy, 16 * min(k, 1.2), fill=CON)
            c.poly([(hx - 30 * min(k, 1.2), hy + 4), (hx + 30 * min(k, 1.2), hy + 4), (hx, hy + 34 * min(k, 1.2))], fill=CON)
    c.line(pts, O, 8)
    for i in range(0, 20, 2):
        c.line([pts[i], (pts[i + 1][0], pts[i + 1][1] + 26), pts[i + 2]], O, 3)
    c.line([(p[0], p[1] + 26) for p in pts[1:-1]], O, 4)


def sd_plan(c, t, K):
    pill(c, 960, 215, "CRITICS SAY", CON, spring(t - K["critics"]))
    down = any(0 <= t - st < 0.15 for st in K["stamps"])
    person(c, 430, 840, 0.9, "#ADB5BD", SKINS[0], "#555555", "short", glasses=True, tie=CON,
           ra=45 if down else 130, la=30, mood="happy", blink=(t % 3.0) < 0.12)
    c.rect(250, 740, 620, 770, fill="#6D597A", outline=O, w=4, r=6)
    c.rect(270, 770, 600, 880, fill="#7B6D8D", outline=O, w=4)
    for j in range(min(6, sum(1 for st in K["stamps"] if t > st))):
        c.rect(300 + j * 4, 720 - j * 8, 400 + j * 4, 740 - j * 8, fill="#FFFFFF", outline=O, w=2)
    c.text(435, 825, "PLAN: MORE LEMONS!", 28, "#FFFFFF", 1 if K["stamps"] and t > K["stamps"][0] else 0, "lucky", stroke=3)
    u = clamp((t - K["pile0"]) / (K["pile1"] - K["pile0"]))
    rows = 7
    shown = int(u * 28)
    n = 0
    for r in range(rows):
        for k in range(rows - r):
            if n >= shown:
                break
            lemon(c, 840 - (rows - r - 1) * 26 + k * 52, 860 - r * 36, 1.05)
            n += 1
    if u >= 1:
        c.rect(760, 520, 920, 600, fill="#FFFFFF", outline=O, w=4, r=10)
        c.text(840, 560, "FREE?!", 40, CON, 1, "lucky")
    s, al = pop_at(t, K["queue"], 0.6)
    if al > 0:
        sx = 1600
        c.rect(sx - 150, 600, sx + 150, 880, fill="#FFE8D6", outline=O, w=5, a=al)
        c.rect(sx - 170, 560, sx + 170, 610, fill=SOC, outline=O, w=4, a=al)
        c.text(sx, 586, "SUGAR", 42, "#FFFFFF", al, "lucky", stroke=3)
        c.rect(sx - 110, 650, sx + 110, 760, fill="#9ED8FF", outline=O, w=4, a=al)
        c.line([(sx - 100, 705), (sx + 100, 705)], O, 4, al)
        c.rect(sx - 90, 780, sx + 90, 830, fill=CON, outline=O, w=3, r=8, a=al)
        c.text(sx, 805, "SOLD OUT", 30, "#FFFFFF", al, "lucky")
        for j in range(4):
            tap = abs(math.sin(t * 6 + j)) * 4
            person(c, 1400 - j * 105, 900, 0.72, ["#EF476F", "#118AB2", "#FFD166", "#06D6A0"][j], SKINS[j + 1],
                   "#2E1F14", ["short", "bun", "curly", "pony"][j], mood=["annoyed", "tired", "annoyed", "tired"][j],
                   hop=tap * (j % 2), gaze=1, a=al)
    bubble(c, 1150, 450, "Still waiting...", spring(t - K["wait"]), (1100, 640), 32)


def sd_hammock(c, t, K):
    tree(c, 760, 880, 1.0, t, lemons=False)
    tree(c, 1300, 880, 1.0, t, lemons=False)
    l, r = (776, 700), (1284, 700)
    pts = [(lerp(l[0], r[0], i / 20), 700 + 90 * math.sin(math.pi * i / 20)) for i in range(21)]
    c.circ(880, 730, 40, fill=SKINS[2], outline=O, w=4)
    c.chord(880, 727, 41, 41, 195, 345, fill="#C08552", outline=O, w=3)
    for side in (-1, 1):
        c.line([(880 + side * 15 - 8, 730), (880 + side * 15 + 8, 730)], O, 3)
    c.arc(880, 748, 10, 6, 20, 160, O, 3)
    c.ell(1020, 770, 110, 42, fill="#F4A261", outline=O, w=4)
    c.line([(1110, 772), (1200, 748)], O, 12)
    c.line(pts, "#E76F51", 16)
    c.line(pts, O, 4)
    for j in range(3):
        ph = (t * 0.5 + j / 3) % 1
        c.text(900 + 40 * ph + j * 8, 680 - 120 * ph, "z", 30 + 30 * ph, "#FFFFFF", 1 - ph, "lucky", stroke=3)
    cup(c, 1450, 880, 0.8)
    c.text(1450, 910 + 4, "same cup", 26, O, 1, "fredb")
    sweat = abs(math.sin(t * 5))
    person(c, 360, 880, 1.0, "#E63946", SKINS[1], "#111111", "short", hat="hard", ra=165, la=165,
           mood="annoyed" if t > K["hey"] else "tired", hop=sweat * 4, blink=(t % 3.2) < 0.12, gaze=1)
    c.ell(360, 560, 90, 30, fill="#A0522D", outline=O, w=4)
    for k in range(5):
        lemon(c, 300 + k * 30, 535 - (k % 2) * 14, 0.9)
    c.circ(418, 640 + 20 * sweat, 7, fill="#9ED8FF")
    bubble(c, 520, 420, "Hey!!", spring(t - K["hey"]), (420, 560), 44)


def sd_boss(c, t, K):
    c.rect(-40, -40, 1960, 1120, fill="#1B1F3B", a=0.28)
    for j in range(5):
        c.rect(860 - j * 40, 420 + j * 92, 1060 + j * 40, 512 + j * 92, fill="#6C757D", outline=O, w=4)
    shake = 3 * math.sin(t * 60) if 0 < t - K["shout"] < 1.2 else 0
    info = person(c, 960 + shake, 420, 1.05, "#343A40", SKINS[0], "#111111", "short", tie=CON, shades=True,
                  mood="shout" if t > K["shout"] else "happy", ra=95, la=10)
    hx, hy = info["rhand"]
    c.poly([(hx - 6, hy - 14), (hx + 70, hy - 44), (hx + 70, hy + 44), (hx - 6, hy + 14)], fill="#E5E5E5", outline=O, w=4)
    bubble(c, 1450, 300, "BECAUSE I SAID SO!", spring(t - K["shout"]), (hx + 90, hy - 20), 44, 520)
    for j, x in enumerate((300, 460, 1460, 1620, 1780)):
        person(c, x, 900, 0.62, ["#EF476F", "#118AB2", "#FFD166", "#06D6A0", "#8338EC"][j], SKINS[j % 5],
               "#2E1F14", ["short", "bun", "curly", "pony", "short"][j], mood="surprised" if t > K["shout"] else "sad",
               gaze=1 if x < 960 else -1, blink=((t + j) % 3.5) < 0.12)
    bubble(c, 380, 590, "...okay?", spring(t - K["shout"] - 1.0), (380, 680), 28)


def keys_mixed(sc, b):
    K = dict(banner=sc["start"] + 0.25, menu=b[0]["s"], order=at(b, 0, 0.5), circle0=at(b, 0, 0.62),
             items=[at(b, 1, f) for f in (0.12, 0.34, 0.56, 0.76)], scale=b[2]["s"])
    sfx = [(K["banner"], "pop"), (K["order"], "pop"), (K["circle0"] + 0.4, "ding"), (K["scale"] + 0.2, "boing")]
    sfx += [(t, "pop") for t in K["items"]]
    return K, sfx


def mx_menu(c, t, K):
    c.rect(500, 270, 1320, 740, fill="#2F5D50", outline="#8B5A2B", w=18, r=10)
    c.text(910, 345, "TODAY'S MENU", 54, "#FFFFFF", 1, "lucky")
    rows = (("Pure capitalism", "rare"), ("Pure socialism", "rare"), ("The mix", "popular!"))
    for j, (item, note) in enumerate(rows):
        y = 450 + j * 95
        c.text(570, y, item, 44, "#FFFFFF", 0.95, "fred", "lm")
        c.text(1250, y, note, 40, "#FFE66D" if j == 2 else "#C9D6DF", 0.95, "fred", "rm")
    u = ease_out((t - K["circle0"]) / 0.7)
    if u > 0:
        c.arc(700, 640, 170, 52, 270, 270 + 360 * u, "#FFE66D", 6)
    person(c, 1580, 880, 1.0, "#FF9F1C", SKINS[3], "#111111", "curly", la=15, ra=100 if t > K["order"] else 15,
           blink=(t % 3.4) < 0.12, gaze=-1)
    bubble(c, 1580, 470, "I'll have the mix, please!", spring(t - K["order"]), (1560, 600), 34, 360)


def mx_street(c, t, K):
    labels = ("Private stands", "Public parks", "Safety nets", "Rules")
    for j, (kt, label) in enumerate(zip(K["items"], labels)):
        s, al = pop_at(t, kt, 0.4)
        if al <= 0:
            continue
        x = (330, 800, 1260, 1650)[j]
        pill(c, x, 500, label, (CAP, SOC, SOC, MIX)[j], spring(t - kt), 30)
        rise = (1 - min(spring(t - kt), 1.0)) * 80
        c.oy += rise
        if j == 0:
            person(c, x, 860, 0.8, "#FF6F59", SKINS[0], "#6B3E26", "pony", blink=(t % 3.3) < 0.12, a=al)
            stand(c, x, 880, 0.8, CAP, "LEMONADE", "$1.50", a=al)
        elif j == 1:
            tree(c, x - 110, 880, 0.8, t, al)
            c.ell(x + 80, 870, 110, 24, fill="#9CA3AF", outline=O, w=4, a=al)
            c.ell(x + 80, 852, 90, 18, fill="#9ED8FF", outline=O, w=3, a=al)
            for k in range(6):
                ph = (t * 0.9 + k / 6) % 1
                c.circ(x + 80 + (ph - 0.5) * 150, 850 - 170 * 4 * ph * (1 - ph), 6, fill="#9ED8FF", a=al)
            c.rect(x + 70, 700, x + 90, 850, fill="#9CA3AF", outline=O, w=3, a=al)
        elif j == 2:
            for side in (-1, 1):
                c.rect(x + side * 150 - 8, 640, x + side * 150 + 8, 880, fill="#8B5A2B", outline=O, w=3, a=al)
            pts = [(x - 150 + 300 * i / 16, 690 + 60 * math.sin(math.pi * i / 16) + 6 * math.sin(t * 3)) for i in range(17)]
            c.line(pts, O, 6, al)
            for i in range(0, 16, 2):
                c.line([pts[i], (pts[i + 1][0], pts[i + 1][1] + 24), pts[i + 2]], O, 3, al)
        else:
            info = person(c, x, 880, 0.9, "#FFFFFF", SKINS[1], "#111111", "short", ra=150, la=15, blink=(t % 3.6) < 0.12, a=al)
            for k in range(3):
                c.rect(x - 34, 720 + k * 24, x + 34, 732 + k * 24, fill=O, a=al)
            hx, hy = info["rhand"]
            c.rect(hx - 30, hy - 70, hx + 30, hy - 10, fill=MIX, outline=O, w=3, r=6, a=al)
            c.text(hx, hy - 40, "RULES", 18, "#FFFFFF", al, "lucky")
        c.oy -= rise


def mx_balance(c, t, K):
    tau = t - K["scale"]
    ang = math.radians(16) * math.exp(-0.9 * tau) * math.cos(3.4 * tau) if tau > 0 else math.radians(16)
    x, y = 960, 470
    c.poly([(x - 90, 880), (x + 90, 880), (x + 30, 840), (x - 30, 840)], fill="#ADB5BD", outline=O, w=4)
    c.rect(x - 12, y, x + 12, 845, fill="#ADB5BD", outline=O, w=4)
    L = 430
    for side, col, label, look in ((-1, CAP, "Market", ("#FF6F59", SKINS[0], "#6B3E26", "pony", None)),
                                   (1, SOC, "Together", ("#2A9D8F", SKINS[3], "#111111", "curly", "hard"))):
        ex, ey = x + side * L * math.cos(ang), y + side * L * math.sin(ang)
        c.line([(ex, ey), (ex - 110, ey + 200)], O, 4)
        c.line([(ex, ey), (ex + 110, ey + 200)], O, 4)
        person(c, ex, ey + 205, 0.62, look[0], look[1], look[2], look[3], hat=look[4], la=60, ra=60,
               blink=((t + side) % 3.3) < 0.12)
        c.chord(ex, ey + 200, 140, 45, 0, 180, fill=col, outline=O, w=4)
        c.text(ex, ey + 290, label, 40, col, 1, "lucky", stroke=3, scol="#FFFFFF")
    c.line([(x - L * math.cos(ang), y - L * math.sin(ang)), (x + L * math.cos(ang), y + L * math.sin(ang))], O, 22)
    c.line([(x - L * math.cos(ang), y - L * math.sin(ang)), (x + L * math.cos(ang), y + L * math.sin(ang))], "#E9C46A", 12)
    c.circ(x, y, 20, fill="#E9C46A", outline=O, w=4)
    k = spring(tau - 1.0)
    c.text(960, 245, "It's all about the balance!", 54 * (0.5 + 0.5 * min(k, 1.1)), "#FFFFFF", clamp(k * 3), "lucky", stroke=4)


def keys_outro(sc, b):
    K = dict(swing=b[0]["s"], stop=b[1]["s"], line=b[1]["s"] + 0.6, ask=b[1]["s"], zesty=b[2]["s"], end=sc["end"])
    return K, [(K["line"], "pop"), (K["ask"], "pop"), (K["zesty"], "pop"), (K["zesty"] + 0.05, "ding")]


def outro(c, t, K):
    x0, x1, y = 1000, 1760, 600
    n = 40
    for i in range(n):
        u = i / n
        col = "#%02X%02X%02X" % tuple(int(p + (q - p) * u) for p, q in zip((0xF5, 0x9E, 0x0B), (0x14, 0xB8, 0xA6)))
        c.rect(lerp(x0, x1, u), y - 16, lerp(x0, x1, (i + 1) / n) + 1, y + 16, fill=col)
    c.rect(x0, y - 16, x1, y + 16, outline=O, w=4, r=16)
    c.text(x0, y - 50, "MARKET", 38, CAP, 1, "lucky", "ls", stroke=3, scol="#FFFFFF")
    c.text(x1, y - 50, "TOGETHER", 38, SOC, 1, "lucky", "rs", stroke=3, scol="#FFFFFF")
    swing = (x0 + x1) / 2 + 330 * math.sin((t - K["swing"]) * 1.6)
    settle = ease_io((t - K["stop"]) / 0.9)
    kx = lerp(swing, 1300, settle)
    c.circ(kx, y, 32, fill="#FFFFFF", outline=O, w=5)
    kl = ease_out((t - K["line"]) / 0.5)
    if kl > 0:
        for yy in range(640, 640 + int(110 * kl), 28):
            c.line([(1300, yy), (1300, yy + 14)], O, 6)
    k = spring(t - K["ask"])
    if k > 0:
        for j, ln in enumerate(("WHERE WOULD YOU", "DRAW THE LINE?")):
            c.text(1380, 300 + j * 80, ln, 70 * (0.5 + 0.5 * min(k, 1.1)), "#FFFFFF", clamp(k * 3), "lucky", stroke=5)
    burst(c, 1380, 875, 115, LEMON, "STAY ZESTY!", 38, spring(t - K["zesty"]), CON, t)
    if t > K["zesty"]:
        rnd = random.Random(5)
        for j in range(26):
            x = rnd.uniform(60, 1860)
            sp = rnd.uniform(160, 300)
            yy = -60 + (t - K["zesty"]) * sp - rnd.uniform(0, 300)
            if -60 < yy < 1100:
                lemon(c, x + 20 * math.sin(t * 2 + j), yy, 0.8)


SCENE_FN = {
    "intro": (keys_intro, [draw_intro]),
    "capitalism": (keys_cap, [draw_cap]),
    "capitalism_debate": (keys_capdeb, [cd_fans, cd_rich, cd_coaster, cd_factory]),
    "socialism": (keys_soc, [so_grove, so_plan, so_share]),
    "socialism_debate": (keys_socdeb, [sd_net, sd_plan, sd_hammock, sd_boss]),
    "mixed": (keys_mixed, [mx_menu, mx_street, mx_balance]),
    "outro": (keys_outro, [outro]),
}

# ----------------------------------------------------------------- timeline ---

def build_timeline(voice):
    (BUILD / "tts").mkdir(parents=True, exist_ok=True)
    clips, sr = {}, None
    for sid, _, _, _, _, lines in SCENES:
        for i, text in enumerate(lines):
            clips[(sid, i)], sr = tts(text, BUILD / "tts" / f"{sid}_{i}.wav", voice)

    def layout(extra):
        t, scenes = 0.0, []
        for sid, title, col, lead, tail, lines in SCENES:
            start = t
            t += lead + extra / 2
            beats = []
            for i, text in enumerate(lines):
                d = len(clips[(sid, i)]) / sr
                beats.append({"s": t, "e": t + d, "text": text, "key": (sid, i)})
                t += d + GAP
            t += tail - GAP + extra / 2
            scenes.append({"id": sid, "title": title, "col": col, "start": start, "end": t, "beats": beats})
        return scenes, t

    scenes, total = layout(0.0)
    if total < TARGET:
        scenes, total = layout((TARGET - total) / len(SCENES))
    sfx = []
    for sc in scenes:
        keyfn, panels = SCENE_FN[sc["id"]]
        sc["K"], ev = keyfn(sc, sc["beats"])
        sfx += ev
        starts = [sc["start"]] if len(panels) == 1 else [sc["start"]] + [b["s"] - 0.45 for b in sc["beats"][1:len(panels)]]
        sc["panels"] = list(zip(starts, panels))
        sfx += [(s, "whoosh") for s in starts]
    return scenes, total, clips, sr, sfx

# ------------------------------------------------------------------- audio ----

def synth(kind, sr):
    t = np.arange(int(sr * {"pop": 0.12, "boing": 0.5, "ding": 0.7, "whoosh": 0.45, "thud": 0.25, "fall": 0.75}[kind])) / sr
    if kind == "pop":
        f = 900 * np.exp(-t * 18) + 250
        y = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 35) * 0.35
    elif kind == "boing":
        f = 160 + 90 * np.sin(2 * np.pi * 9 * t) * np.exp(-t * 4) + 120 * np.exp(-t * 6)
        y = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 5) * 0.35
    elif kind == "ding":
        y = (np.sin(2 * np.pi * 1568 * t) + 0.5 * np.sin(2 * np.pi * 2349 * t)) * np.exp(-t * 7) * 0.12
    elif kind == "whoosh":
        n = np.random.default_rng(1).standard_normal(len(t))
        n = np.convolve(n, np.ones(9) / 9, mode="same")
        y = n * np.sin(np.pi * t / t[-1]) ** 2 * 0.22
    elif kind == "thud":
        n = np.random.default_rng(2).standard_normal(len(t))
        y = (np.sin(2 * np.pi * 85 * t) * 0.6 + np.convolve(n, np.ones(25) / 25, mode="same") * 0.6) * np.exp(-t * 22) * 0.6
    else:
        f = 1500 - 1100 * t / t[-1]
        y = np.sin(2 * np.pi * np.cumsum(f) / sr) * 0.09 * np.minimum(1, (t[-1] - t) * 8)
    return y.astype(np.float32)


def marimba_bed(total, sr):
    """Bouncy C-G-Am-F marimba arpeggios with a soft bass, about 104 BPM."""
    n = int(total * sr)
    out = np.zeros(n, dtype=np.float32)
    beat = 60 / 104
    prog = [[60, 64, 67, 72], [55, 59, 62, 67], [57, 60, 64, 69], [53, 57, 60, 65]]
    pattern = [0, 1, 2, 3, 2, 1, 2, 1]
    note_t = np.arange(int(sr * 0.9)) / sr
    cache = {}
    step = 0
    while step * beat / 2 < total:
        bar = int(step // 8)
        chord = prog[bar % 4]
        for midi, amp, dur in ((chord[pattern[step % 8]] + 12, 0.18, 0.9), (chord[0] - 24, 0.22 if step % 4 == 0 else 0, 0.9)):
            if amp == 0:
                continue
            if midi not in cache:
                f = 440 * 2 ** ((midi - 69) / 12)
                cache[midi] = ((np.sin(2 * np.pi * f * note_t) + 0.25 * np.sin(2 * np.pi * 4 * f * note_t) * np.exp(-note_t * 18))
                               * np.exp(-note_t * (5 if midi > 50 else 3))).astype(np.float32)
            i0 = int(step * beat / 2 * sr)
            seg = cache[midi][: max(0, min(len(note_t), n - i0))]
            out[i0:i0 + len(seg)] += amp * seg
        step += 1
    out /= np.abs(out).max() + 1e-9
    tt = np.arange(n) / sr
    return out * np.minimum(1, np.minimum(tt / 2, (total - tt) / 3)).astype(np.float32)


def build_audio(scenes, total, clips, sr, sfx):
    n = int(total * sr) + sr
    voice = np.zeros(n, dtype=np.float32)
    for sc in scenes:
        for b in sc["beats"]:
            pcm = clips[b["key"]]
            i = int(b["s"] * sr)
            voice[i:i + len(pcm)] += pcm
    voice *= 0.85 / (np.abs(voice).max() + 1e-9)
    fx = np.zeros(n, dtype=np.float32)
    bank = {}
    for t, kind in sfx:
        if kind not in bank:
            bank[kind] = synth(kind, sr)
        i = int(t * sr)
        if 0 <= i < n:
            seg = bank[kind][: n - i]
            fx[i:i + len(seg)] += seg
    music = np.zeros(n, dtype=np.float32)
    music[: int(total * sr)] = marimba_bed(total, sr)
    # duck the music while the narrator speaks
    env = np.convolve(np.abs(voice), np.ones(int(sr * 0.25)) / int(sr * 0.25), mode="same")
    duck = 1 - 0.55 * np.clip(env / (env.max() * 0.25 + 1e-9), 0, 1)
    mix = np.clip(voice + fx + music * 0.09 * duck, -1, 1)
    path = BUILD / "audio.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((mix * 32767).astype(np.int16).tobytes())
    hop = sr / FPS
    rms = np.array([np.sqrt(np.mean(voice[int(i * hop): int((i + 1) * hop)] ** 2) + 1e-12) for i in range(int(total * FPS) + 2)])
    mouth = np.clip(rms / (np.percentile(rms[rms > 1e-3], 90) + 1e-9), 0, 1)
    mouth = np.convolve(mouth, [0.25, 0.5, 0.25], mode="same")
    return path, mouth

# ------------------------------------------------------------------ frames ----

G = {}


def make_background():
    img = Image.new("RGB", (W * SS, H * SS))
    sky = np.linspace(0, 1, 720 * SS)[:, None]
    top, bot = np.array([86, 189, 255]), np.array([200, 238, 255])
    arr = np.zeros((H * SS, W * SS, 3), dtype=np.uint8)
    arr[: 720 * SS] = (top + (bot - top) * sky)[:, None, :].astype(np.uint8)
    img = Image.fromarray(arr)
    c = Canvas(img)
    for x, r, col in ((250, 330, "#9ED98F"), (900, 420, "#8BD17C"), (1600, 360, "#9ED98F")):
        c.ell(x, 760, r * 1.6, r * 0.55, fill=col, outline=O, w=4)
    c.rect(-10, 740, 1930, 1090, fill="#7CC96B", outline=O, w=4)
    c.rect(-10, 900, 1930, 1090, fill="#6DBB5C")
    for k in range(28):
        rx = (k * 173) % 1900 + 10
        ry = 790 + (k * 97) % 260
        c.line([(rx, ry), (rx + 6, ry - 14)], "#5AA34A", 4)
        c.line([(rx + 10, ry), (rx + 12, ry - 12)], "#5AA34A", 4)
    return img


CLOUDS = [(180, 170, 1.0, 14), (760, 120, 0.8, 10), (1240, 230, 1.1, 12), (1780, 140, 0.7, 9)]


def prof_state(t):
    sc = {s["id"]: s for s in G["scenes"]}
    ki = sc["intro"]["K"]
    keys = [(0.0, (960, 470, 1.3)), (ki["out"], (960, 470, 1.3)), (ki["out"] + 0.7, (560, 480, 1.15)),
            (sc["capitalism"]["start"], (560, 480, 1.15)), (sc["capitalism"]["start"] + 0.7, (150, 905, 0.5)),
            (sc["outro"]["start"], (150, 905, 0.5)), (sc["outro"]["start"] + 0.8, (520, 470, 1.2))]
    for (t0, a), (t1, b) in zip(keys, keys[1:]):
        if t0 <= t < t1:
            u = ease_io((t - t0) / max(t1 - t0, 1e-6))
            return tuple(lerp(p, q, u) for p, q in zip(a, b))
    return keys[-1][1]


def draw_scene(c, t, sc):
    keyfn, _ = SCENE_FN[sc["id"]]
    K = sc["K"]
    panels = sc["panels"]
    idx = max(i for i, (s, _) in enumerate(panels) if t >= s - 1e-6) if t >= panels[0][0] else 0
    base = c.ox
    tau = t - panels[idx][0]
    if idx > 0 and tau < TR:
        e = ease_io(tau / TR)
        c.ox = base - W * e
        panels[idx - 1][1](c, t, K)
        c.ox = base + W * (1 - e)
        panels[idx][1](c, t, K)
    else:
        panels[idx][1](c, t, K)
    c.ox = base
    banner(c, sc["title"], sc["col"], spring(t - sc["start"] - 0.25) if sc["id"] in ("capitalism", "socialism", "mixed")
           else spring(t - sc["start"] - 0.1))


def render(i):
    t = i / FPS
    img = G["bg"].copy()
    c = Canvas(img)
    for x0, y0, s, sp in CLOUDS:
        x = (x0 + sp * t) % 2200 - 140
        for dx, dy, r in ((0, 0, 60), (55, 10, 48), (-55, 12, 46), (25, -30, 44)):
            c.circ(x + dx * s, y0 + dy * s, r * s, fill="#FFFFFF", a=0.95)
    c.circ(1720, 140, 70, fill="#FFE066", outline=O, w=4)
    for k in range(12):
        ang = t * 0.4 + k * math.pi / 6
        c.line([(1720 + math.cos(ang) * 88, 140 + math.sin(ang) * 88),
                (1720 + math.cos(ang) * 118, 140 + math.sin(ang) * 118)], "#FFC300", 8)
    c.arc(1720, 150, 26, 18, 20, 160, O, 5)
    c.circ(1698, 126, 6, fill=O)
    c.circ(1742, 126, 6, fill=O)
    scenes = G["scenes"]
    si = max(j for j, sc in enumerate(scenes) if t >= sc["start"] - 1e-6)
    tau = t - scenes[si]["start"]
    if si > 0 and tau < TR:
        e = ease_io(tau / TR)
        c.ox = -W * e
        draw_scene(c, t, scenes[si - 1])
        c.ox = W * (1 - e)
        draw_scene(c, t, scenes[si])
        c.ox = 0
    else:
        draw_scene(c, t, scenes[si])
    px, py, ps = prof_state(t)
    talk = float(G["mouth"][min(i, len(G["mouth"]) - 1)])
    intro = scenes[0]
    pop = spring(t - 0.25) if t < 3 else 1.0
    la = ra = 25 + 18 * talk
    if intro["beats"][0]["s"] <= t < intro["beats"][0]["e"] + 0.3:
        ra = 150 + 22 * math.sin(t * 14)
    ko = scenes[-1]["K"]
    if t > ko["zesty"]:
        la = ra = 160 + 10 * math.sin(t * 8)
    if pop > 0:
        s = ps * (0.35 + 0.65 * pop)
        professor(c, px, py + (1 - min(pop, 1)) * 60 + 4 * math.sin(t * 2.4), s, talk, (t % 3.7) < 0.12, la, ra,
                  wink=t > ko["zesty"] + 0.3)
    for sc in scenes:
        for b in sc["beats"]:
            if b["s"] - 0.05 <= t <= b["e"] + GAP:
                ka = min(clamp((t - b["s"] + 0.05) / 0.15), clamp((b["e"] + GAP - t) / 0.15))
                lines = c.wrap(b["text"], 30, 1250, "fred")
                tw = max(c.width(ln, 30, "fred") for ln in lines)
                top = 1036 - (len(lines) - 1) * 38
                c.rect(960 - tw / 2 - 24, top - 26, 960 + tw / 2 + 24, top + 26 + (len(lines) - 1) * 38,
                       fill="#14182B", a=0.62 * ka, r=14)
                for j, ln in enumerate(lines):
                    c.text(960, top + j * 38, ln, 30, "#FFFFFF", ka, "fred")
    img = img.reduce(SS) if SS > 1 else img
    f = min(clamp(t / 0.6), clamp((G["total"] - t) / 1.2))
    if f < 1:
        img = Image.eval(img, lambda v: int(v * f))
    return img.tobytes()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--voice", help="Piper .onnx voice (its .onnx.json must sit next to it)")
    p.add_argument("--out", default=str(HERE / "capitalism_vs_socialism_cartoon.mp4"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--preview", type=float, nargs="*", help="Only write PNG frames at these seconds")
    args = p.parse_args()

    BUILD.mkdir(exist_ok=True)
    voice = Path(args.voice) if args.voice else BUILD / "voices" / "en_US-ryan-high.onnx"
    if not voice.exists():
        voice.parent.mkdir(parents=True, exist_ok=True)
        for suffix in (".onnx", ".onnx.json"):
            urllib.request.urlretrieve(VOICE_URL + "en_US-ryan-high" + suffix, voice.with_suffix(suffix))

    scenes, total, clips, sr, sfx = build_timeline(voice)
    audio, mouth = build_audio(scenes, total, clips, sr, sfx)
    G.update(scenes=scenes, total=total, bg=make_background(), mouth=mouth)
    for sc in scenes:
        print(f"  {sc['id']:<18} {sc['start']:6.1f}s - {sc['end']:6.1f}s  panels at "
              + ", ".join(f"{s:.1f}" for s, _ in sc["panels"]))
    print(f"  total {total:.1f}s")

    if args.preview is not None:
        for s in args.preview:
            Image.frombytes("RGB", (W, H), render(int(s * FPS))).save(BUILD / f"preview_{s:06.2f}.png")
        return

    n = int(total * FPS)
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
         "-i", "-", "-i", str(audio), "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", "-movflags", "+faststart", args.out],
        stdin=subprocess.PIPE)
    with Pool(args.workers) as pool:
        for k, frame in enumerate(pool.imap(render, range(n), chunksize=6)):
            enc.stdin.write(frame)
            if k % (FPS * 10) == 0:
                print(f"  frame {k}/{n}", flush=True)
    enc.stdin.close()
    enc.wait()
    print(f"Done: {args.out}")


if __name__ == "__main__":
    main()

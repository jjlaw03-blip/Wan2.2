#!/usr/bin/env python3
"""Free version of the explainer: animated motion graphics instead of Wan2.2 clips.

Everything runs offline on a CPU:
  * narration: Piper TTS (pip install piper-tts) with an en_US voice
  * visuals:   drawn frame by frame with Pillow
  * music:     a soft synthesized pad
  * encoding:  ffmpeg

    python projects/capitalism_vs_socialism/make_free_video.py --voice path/to/en_US-ryan-high.onnx
    -> projects/capitalism_vs_socialism/capitalism_vs_socialism_free.mp4

The voice is downloaded from Hugging Face (rhasspy/piper-voices) when --voice is omitted.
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

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build_free"
W, H, FPS, SS = 1920, 1080, 30, 2          # SS = supersampling for smooth shapes
TARGET = 120.0                             # aim for a two-minute cut
GAP = 0.35                                 # pause between narration beats
VOICE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/ryan/high/"

BG_TOP, BG_BOT = (12, 18, 34), (22, 33, 56)
WHITE, MUTED = "#F4F1EA", "#9AA6BC"
CAP, SOC = "#F5A524", "#2EC4B6"            # capitalism amber, socialism teal
PRO, CON = "#6BCB77", "#F2668B"            # supporters green, critics rose

FONTS = {
    "black": "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf",
    "bold": "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
    "semi": "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf",
    "medium": "/usr/share/fonts/opentype/inter/Inter-Medium.otf",
}

# Narration split into beats; each beat drives one step of the animation.
SCENES = [
    ("intro", 1.0, 1.0, [
        "Two ideas have shaped the modern world more than almost any others:",
        "capitalism and socialism.",
        "Both promise prosperity.",
        "They just disagree on who should hold the keys."]),
    ("capitalism", 1.0, 1.0, [
        "Under capitalism, businesses and property are mostly privately owned.",
        "Prices are set by supply and demand,",
        "and people compete to build, sell, and earn.",
        "Profit is both the signal and the reward that tells resources where to go."]),
    ("capitalism_debate", 0.8, 1.0, [
        "Supporters point to its track record:",
        "rapid innovation, consumer choice, and economic growth that has lifted billions out of poverty.",
        "Critics point to its downsides:",
        "inequality, boom and bust cycles, and markets that can ignore costs like pollution."]),
    ("socialism", 1.0, 1.0, [
        "Socialism starts from a different question.",
        "What if the major means of production, like factories, land, and key industries, "
        "were owned collectively, by workers or the state?",
        "The goal is to share wealth more evenly",
        "and guarantee basics like healthcare, housing, and education."]),
    ("socialism_debate", 0.8, 1.0, [
        "Supporters say it puts people before profit and reduces poverty and insecurity.",
        "Critics argue that central planning struggles to set prices, weakens incentives to innovate,",
        "and in its most authoritarian forms has concentrated power and limited freedom."]),
    ("mixed", 1.0, 1.0, [
        "In practice, almost no country is purely one or the other.",
        "Most are mixed economies: private markets alongside public services, safety nets, and regulation.",
        "The real debate is about the balance."]),
    ("outro", 0.8, 2.5, [
        "So how much should the market decide,",
        "and how much should we decide together?",
        "That debate is far from over.",
        "Where would you draw the line?"]),
]

# ---------------------------------------------------------------- narration ---

def tts(text, out, voice):
    if not out.exists():
        subprocess.run(["piper", "-m", str(voice), "-f", str(out), "--length-scale", "1.05"],
                       input=text.encode(), check=True, capture_output=True)
    with wave.open(str(out)) as w:
        sr = w.getframerate()
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    nz = np.flatnonzero(np.abs(pcm) > 0.01)                  # trim silence at the edges
    if len(nz):
        pcm = pcm[max(nz[0] - int(0.03 * sr), 0): nz[-1] + int(0.08 * sr)]
    return pcm, sr


def build_timeline(voice):
    (BUILD / "tts").mkdir(parents=True, exist_ok=True)
    clips, sr = {}, None
    for sid, _, _, beats in SCENES:
        for i, text in enumerate(beats):
            clips[(sid, i)], sr = tts(text, BUILD / "tts" / f"{sid}_{i}.wav", voice)

    def layout(extra):
        t, scenes = 0.0, []
        for sid, lead, tail, beats in SCENES:
            start = t
            t += lead
            bs = []
            for i, text in enumerate(beats):
                d = len(clips[(sid, i)]) / sr
                bs.append({"s": t, "e": t + d, "text": text, "key": (sid, i)})
                t += d + GAP
            t += tail - GAP + extra
            scenes.append({"id": sid, "start": start, "end": t, "beats": bs})
        return scenes, t

    scenes, total = layout(0.0)
    if total < TARGET:
        scenes, total = layout((TARGET - total) / len(SCENES))
    return scenes, total, clips, sr


def music_pad(total, sr):
    """Slow, quiet four-chord pad (Am9, Fmaj7, Cmaj7, G6)."""
    chords = [[45, 57, 60, 64, 71], [41, 53, 57, 60, 64], [36, 48, 55, 59, 64], [43, 55, 59, 62, 64]]
    n = int(total * sr)
    t = np.arange(n) / sr
    out = np.zeros(n, dtype=np.float32)
    seg = 8.0
    for k in range(int(total / seg) + 2):
        notes = chords[k % len(chords)]
        c0, c1 = k * seg - 2.0, (k + 1) * seg + 2.0
        i0, i1 = max(int(c0 * sr), 0), min(int(c1 * sr), n)
        if i0 >= i1:
            continue
        tt = t[i0:i1]
        env = np.sin(np.clip((tt - c0) / (c1 - c0), 0, 1) * math.pi) ** 2
        sig = np.zeros_like(tt)
        for j, m in enumerate(notes):
            f = 440 * 2 ** ((m - 69) / 12)
            amp = 0.5 if j == 0 else 0.28
            for det in (0.9985, 1.0015):
                sig += amp * (np.sin(2 * math.pi * f * det * tt) + 0.25 * np.sin(4 * math.pi * f * det * tt))
        out[i0:i1] += (env * sig).astype(np.float32)
    out *= 1 + 0.15 * np.sin(2 * math.pi * 0.11 * t)
    out /= np.abs(out).max() + 1e-9
    fade = np.minimum(1, np.minimum(t / 3.0, (total - t) / 3.0))
    return out * fade * 0.07


def write_audio(scenes, total, clips, sr):
    voice = np.zeros(int(total * sr) + sr, dtype=np.float32)
    for sc in scenes:
        for b in sc["beats"]:
            pcm = clips[b["key"]]
            i = int(b["s"] * sr)
            voice[i:i + len(pcm)] += pcm
    voice *= 0.89 / (np.abs(voice).max() + 1e-9)
    mix = voice + music_pad(len(voice) / sr, sr)
    mix = np.clip(mix, -1, 1)
    path = BUILD / "audio.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((mix * 32767).astype(np.int16).tobytes())
    return path

# ---------------------------------------------------------------- drawing ----

_fonts = {}


def font(weight, size):
    key = (weight, int(size * SS))
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(FONTS[weight], key[1])
    return _fonts[key]


def rgba(col, a):
    col = col.lstrip("#")
    return tuple(int(col[i:i + 2], 16) for i in (0, 2, 4)) + (max(0, min(255, int(255 * a))),)


def clamp(x):
    return max(0.0, min(1.0, x))


def ease(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def smooth(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


class Canvas:
    def __init__(self, img):
        self.d = ImageDraw.Draw(img, "RGBA")

    def _p(self, pts):
        return [(x * SS, y * SS) for x, y in pts]

    def line(self, pts, col, a, w):
        if a > 0.004:
            self.d.line(self._p(pts), fill=rgba(col, a), width=max(1, int(w * SS)), joint="curve")

    def poly(self, pts, col, a, w=0):
        if a > 0.004:
            if w:
                self.d.polygon(self._p(pts), outline=rgba(col, a), width=int(w * SS))
            else:
                self.d.polygon(self._p(pts), fill=rgba(col, a))

    def rect(self, x0, y0, x1, y1, col, a, r=0, w=0, fill=None):
        if a > 0.004:
            box = (x0 * SS, y0 * SS, x1 * SS, y1 * SS)
            self.d.rounded_rectangle(box, radius=r * SS, fill=rgba(fill, a * 0.12) if fill else None,
                                     outline=rgba(col, a) if w else None, width=int(w * SS))
            if not w and not fill:
                self.d.rounded_rectangle(box, radius=r * SS, fill=rgba(col, a))

    def circle(self, cx, cy, r, col, a, w=0):
        if a > 0.004:
            box = ((cx - r) * SS, (cy - r) * SS, (cx + r) * SS, (cy + r) * SS)
            if w:
                self.d.ellipse(box, outline=rgba(col, a), width=int(w * SS))
            else:
                self.d.ellipse(box, fill=rgba(col, a))

    def pie(self, cx, cy, r, a0, a1, col, a):
        if a > 0.004:
            self.d.pieslice(((cx - r) * SS, (cy - r) * SS, (cx + r) * SS, (cy + r) * SS), a0, a1,
                            fill=rgba(col, a))

    def text(self, x, y, s, size, col, a, weight="semi", anchor="mm"):
        if a > 0.004:
            self.d.text((x * SS, y * SS), s, font=font(weight, size), fill=rgba(col, a), anchor=anchor)

    def width(self, s, size, weight="semi"):
        return font(weight, size).getlength(s) / SS

    def wrap(self, s, size, maxw, weight="semi"):
        lines, cur = [], ""
        for word in s.split():
            test = f"{cur} {word}".strip()
            if self.width(test, size, weight) <= maxw or not cur:
                cur = test
            else:
                lines.append(cur)
                cur = word
        return lines + [cur] if cur else lines

    def block(self, x, y, s, size, col, a, maxw, weight="semi", anchor="mm", lh=1.28):
        lines = self.wrap(s, size, maxw, weight)
        y0 = y - (len(lines) - 1) * size * lh / 2 if anchor[1] == "m" else y
        for i, ln in enumerate(lines):
            self.text(x, y0 + i * size * lh, ln, size, col, a, weight, anchor)
        return len(lines)

# ---------------------------------------------------------------- icons ------

def icon_house(c, x, y, s, col, a):
    c.poly([(x - 95 * s, y - 5 * s), (x, y - 90 * s), (x + 95 * s, y - 5 * s)], col, a, w=7)
    c.rect(x - 70 * s, y - 5 * s, x + 70 * s, y + 85 * s, col, a, w=7)
    c.rect(x - 20 * s, y + 25 * s, x + 20 * s, y + 85 * s, col, a)
    c.rect(x + 32 * s, y + 18 * s, x + 56 * s, y + 42 * s, col, a * 0.8)


def icon_chart(c, x, y, s, a, prog, t):
    c.line([(x - 100 * s, y - 90 * s), (x - 100 * s, y + 80 * s), (x + 110 * s, y + 80 * s)], MUTED, a, 5)
    p = ease(prog)
    d0, d1 = (x - 80 * s, y - 70 * s), (x + 95 * s, y + 60 * s)
    s0, s1 = (x - 80 * s, y + 60 * s), (x + 95 * s, y - 70 * s)
    lerp = lambda u, v: (u[0] + (v[0] - u[0]) * p, u[1] + (v[1] - u[1]) * p)
    c.line([d0, lerp(d0, d1)], WHITE, a, 7)
    c.line([s0, lerp(s0, s1)], CAP, a, 7)
    if prog > 0.95:
        r = 11 + 3 * math.sin(t * 4)
        c.circle(x + 7.5 * s, y - 5 * s, r, CAP, a)
        c.circle(x + 7.5 * s, y - 5 * s, r + 10, CAP, a * 0.25, w=3)


def icon_bars(c, x, y, s, a, t, prog):
    for i, ph in enumerate((0.0, 2.1, 4.2)):
        h = (60 + 45 * (0.5 + 0.5 * math.sin(t * 1.6 + ph))) * ease(prog) * s
        bx = x + (i - 1) * 62 * s
        c.rect(bx - 22 * s, y + 80 * s - 1.4 * h, bx + 22 * s, y + 80 * s, CAP if i == 1 else WHITE, a * (1 if i == 1 else 0.75), r=6)
    c.line([(x - 100 * s, y + 82 * s), (x + 100 * s, y + 82 * s)], MUTED, a, 4)


def icon_coin(c, x, y, s, a, t):
    c.circle(x, y, 62 * s, CAP, a, w=8)
    c.text(x, y + 2, "$", 76 * s, CAP, a, "black")
    for k in range(3):
        ang = -math.pi / 2 + (k - 1) * 0.9
        d = 88 + 10 * (0.5 + 0.5 * math.sin(t * 3 + k))
        p0 = (x + math.cos(ang) * 76 * s, y + math.sin(ang) * 76 * s)
        p1 = (x + math.cos(ang) * d * s, y + math.sin(ang) * d * s)
        c.line([p0, p1], WHITE, a * 0.8, 5)


def icon_key(c, x, y, s, col, a):
    c.circle(x - 70 * s, y, 34 * s, col, a, w=9)
    c.line([(x - 36 * s, y), (x + 90 * s, y)], col, a, 10)
    c.line([(x + 60 * s, y), (x + 60 * s, y + 30 * s)], col, a, 10)
    c.line([(x + 85 * s, y), (x + 85 * s, y + 22 * s)], col, a, 10)


def icon_factory(c, x, y, s, col, a, t):
    c.poly([(x - 90 * s, y + 70 * s), (x - 90 * s, y - 10 * s), (x - 45 * s, y - 40 * s), (x - 45 * s, y - 10 * s),
            (x, y - 40 * s), (x, y - 10 * s), (x + 45 * s, y - 40 * s), (x + 45 * s, y - 10 * s),
            (x + 90 * s, y - 10 * s), (x + 90 * s, y + 70 * s)], col, a, w=6)
    c.rect(x + 55 * s, y - 90 * s, x + 78 * s, y - 12 * s, col, a, w=6)
    for k in range(3):
        ph = (t * 0.6 + k / 3) % 1
        c.circle(x + 66 * s + 14 * ph * s, y - 100 * s - 50 * ph * s, (8 + 10 * ph) * s, MUTED, a * (1 - ph) * 0.8)


def icon_field(c, x, y, s, col, a):
    c.circle(x + 50 * s, y - 50 * s, 26 * s, col, a)
    c.line([(x - 100 * s, y + 5 * s), (x + 100 * s, y + 5 * s)], col, a, 6)
    for k in range(-3, 4):
        c.line([(x + k * 12 * s, y + 5 * s), (x + k * 38 * s, y + 80 * s)], col, a * 0.8, 5)


def icon_gear(c, x, y, s, col, a, ang):
    pts, teeth = [], 10
    for i in range(teeth * 4):
        th = ang + i * 2 * math.pi / (teeth * 4)
        r = (78 if (i % 4) in (1, 2) else 60) * s
        pts.append((x + r * math.cos(th), y + r * math.sin(th)))
    c.poly(pts, col, a, w=6)
    c.circle(x, y, 22 * s, col, a, w=6)


def icon_cross(c, x, y, s, col, a):
    c.rect(x - 20 * s, y - 62 * s, x + 20 * s, y + 62 * s, col, a, r=8)
    c.rect(x - 62 * s, y - 20 * s, x + 62 * s, y + 20 * s, col, a, r=8)


def icon_book(c, x, y, s, col, a):
    c.poly([(x, y - 40 * s), (x - 85 * s, y - 60 * s), (x - 85 * s, y + 50 * s), (x, y + 70 * s)], col, a, w=6)
    c.poly([(x, y - 40 * s), (x + 85 * s, y - 60 * s), (x + 85 * s, y + 50 * s), (x, y + 70 * s)], col, a, w=6)
    for k in (-1, 1):
        for j in range(3):
            yy = y - 25 * s + j * 25 * s
            c.line([(x + k * 18 * s, yy), (x + k * 66 * s, yy - 12 * s)], col, a * 0.6, 4)


def mark(c, x, y, good, a):
    c.circle(x, y, 19, PRO if good else CON, a)
    if good:
        c.line([(x - 8, y + 1), (x - 2, y + 7), (x + 9, y - 7)], "#0C1222", a, 4)
    else:
        c.line([(x - 8, y), (x + 8, y)], "#0C1222", a, 4)


def spectrum(c, x0, x1, y, a, h=26):
    n = 60
    for i in range(n):
        u = i / (n - 1)
        col = "#%02X%02X%02X" % tuple(int(p + (q - p) * u) for p, q in zip((0xF5, 0xA5, 0x24), (0x2E, 0xC4, 0xB6)))
        xa = x0 + (x1 - x0) * i / n
        xb = x0 + (x1 - x0) * (i + 1) / n + 1
        c.rect(xa, y - h / 2, xb, y + h / 2, col, a)


def balance(c, x, y, s, ang, a):
    c.poly([(x - 70 * s, y + 230 * s), (x + 70 * s, y + 230 * s), (x + 25 * s, y + 200 * s), (x - 25 * s, y + 200 * s)], WHITE, a)
    c.line([(x, y + 200 * s), (x, y - 10 * s)], WHITE, a, 9)
    c.circle(x, y - 12 * s, 14 * s, WHITE, a)
    L = 380 * s
    for side, col, label in ((-1, CAP, "Market"), (1, SOC, "Public")):
        ex = x + side * L * math.cos(ang)
        ey = y - 12 * s + side * L * math.sin(ang)
        c.line([(ex, ey), (ex - 70 * s, ey + 130 * s)], MUTED, a, 3)
        c.line([(ex, ey), (ex + 70 * s, ey + 130 * s)], MUTED, a, 3)
        c.d.chord(((ex - 95 * s) * SS, (ey + 85 * s) * SS, (ex + 95 * s) * SS, (ey + 175 * s) * SS), 0, 180, fill=rgba(col, a))
        c.text(ex, ey + 205 * s, label, 38, col, a, "bold")
    c.line([(x - L * math.cos(ang), y - 12 * s - L * math.sin(ang)), (x + L * math.cos(ang), y - 12 * s + L * math.sin(ang))], WHITE, a, 10)

# ---------------------------------------------------------------- scenes -----

def appear(t, start, d=0.6):
    return ease((t - start) / d)


def header(c, t, sc, title, col, a):
    k = appear(t, sc["start"] + 0.15, 0.7)
    c.text(960, 135 + 20 * (1 - k), title, 86, col, a * k, "black")
    w = c.width(title, 86, "black") * ease((t - sc["start"] - 0.4) / 0.8)
    c.line([(960 - w / 2, 192), (960 + w / 2, 192)], col, a * 0.7, 5)


def scene_intro(c, t, sc, a):
    b = sc["beats"]
    k = appear(t, b[0]["s"], 0.8)
    c.text(960, 330 + 15 * (1 - k), "TWO IDEAS THAT SHAPED THE MODERN WORLD", 36, MUTED, a * k, "bold")
    k = appear(t, b[1]["s"] - 0.1, 0.7)
    c.text(890 - 400 * (1 - k), 470, "CAPITALISM", 104, CAP, a * k, "black", "rm")
    c.text(1030 + 400 * (1 - k), 470, "SOCIALISM", 104, SOC, a * k, "black", "lm")
    kv = appear(t, b[1]["s"] + 0.35, 0.4)
    c.text(960, 474, "vs.", 54 + 20 * (1 - kv), WHITE, a * kv, "bold")
    k = appear(t, b[2]["s"])
    c.text(960, 620 + 15 * (1 - k), "Both promise prosperity", 50, WHITE, a * k, "semi")
    k = appear(t, b[3]["s"])
    bob = 6 * math.sin(t * 2.2)
    icon_key(c, 960, 740 + bob, 0.9, CAP, a * k)
    c.text(960, 840 + 15 * (1 - k), "...but who should hold the keys?", 46, MUTED, a * k, "semi")


CAP_CARDS = ["Private ownership", "Supply & demand set prices", "Competition", "Profit guides resources"]


def scene_capitalism(c, t, sc, a):
    header(c, t, sc, "CAPITALISM", CAP, a)
    b = sc["beats"]
    for i, label in enumerate(CAP_CARDS):
        k = appear(t, b[i]["s"] - 0.1, 0.7)
        if k <= 0:
            continue
        cx, dy = 330 + i * 420, 40 * (1 - k)
        active = b[i]["s"] - 0.1 <= t <= b[i]["e"] + GAP
        c.rect(cx - 190, 270 + dy, cx + 190, 720 + dy, CAP, a * k * (0.95 if active else 0.4), r=26, w=4, fill=CAP)
        iy = 440 + dy
        if i == 0:
            icon_house(c, cx, iy, 1.0, WHITE, a * k)
        elif i == 1:
            icon_chart(c, cx, iy, 1.0, a * k, (t - b[i]["s"]) / 1.6, t)
        elif i == 2:
            icon_bars(c, cx, iy, 1.0, a * k, t, (t - b[i]["s"]) / 0.8)
        else:
            icon_coin(c, cx, iy, 1.0, a * k, t)
        c.block(cx, 635 + dy, label, 36, WHITE, a * k, 320, "semi")


def debate(c, t, a, left_t, right_t, pros, cons, kicker, kcol):
    k = appear(t, left_t - 0.3)
    c.text(960, 120, kicker, 40, kcol, a * k, "black")
    c.text(960, 172, "Supporters vs. critics", 34, MUTED, a * k, "medium")
    c.line([(960, 250), (960, 830)], MUTED, a * k * 0.35, 3)
    for x0, good, title, items, t0 in ((170, True, "SUPPORTERS SAY", pros, left_t),
                                       (1040, False, "CRITICS SAY", cons, right_t)):
        k = appear(t, t0)
        mark(c, x0 + 19, 320, good, a * k)
        c.text(x0 + 56, 320, title, 44, PRO if good else CON, a * k, "black", "lm")
        y = 425
        for txt, ts in items:
            k = appear(t, ts, 0.5)
            lines = c.wrap(txt, 40, 660, "semi")
            dx = 30 * (1 - k)
            c.circle(x0 + 19 + dx, y, 7, PRO if good else CON, a * k)
            for j, ln in enumerate(lines):
                c.text(x0 + 56 + dx, y + j * 52, ln, 40, WHITE, a * k, "semi", "lm")
            y += len(lines) * 52 + 40


def stagger(beat, n, lead=0.2):
    span = beat["e"] - beat["s"] - lead
    return [beat["s"] + lead + span * i / n for i in range(n)]


def scene_cap_debate(c, t, sc, a):
    b = sc["beats"]
    pt = stagger(b[1], 3)
    ct = stagger(b[3], 3)
    debate(c, t, a, b[0]["s"],  b[2]["s"],
           [("Rapid innovation", pt[0]), ("Consumer choice", pt[1]),
            ("Growth that lifted billions out of poverty", pt[2])],
           [("Inequality", ct[0]), ("Boom-and-bust cycles", ct[1]),
            ("Hidden costs like pollution", ct[2])],
           "CAPITALISM", CAP)


def scene_socialism(c, t, sc, a):
    header(c, t, sc, "SOCIALISM", SOC, a)
    b = sc["beats"]
    p1 = a * (1 - smooth((t - (b[2]["s"] - 0.5)) / 0.5))
    p2 = a * smooth((t - (b[2]["s"] - 0.1)) / 0.5)
    k = appear(t, b[0]["s"])
    c.text(960, 250, "A different question:", 40, MUTED, p1 * k, "medium")
    k = appear(t, b[1]["s"] - 0.1)
    c.block(960, 345, "What if the means of production were owned collectively?", 54, WHITE, p1 * k, 1400, "bold")
    it = stagger(b[1], 4, 0.6)
    for i, (label, ts) in enumerate(zip(("Factories", "Land", "Key industries"), it)):
        k = appear(t, ts)
        x, y = 560 + i * 400, 600 + 30 * (1 - k)
        if i == 0:
            icon_factory(c, x, y, 1.0, SOC, p1 * k, t)
        elif i == 1:
            icon_field(c, x, y, 1.0, SOC, p1 * k)
        else:
            icon_gear(c, x, y, 1.0, SOC, p1 * k, t * 0.6)
        c.text(x, y + 120, label, 36, WHITE, p1 * k, "semi")
    k = appear(t, it[3])
    c.text(960, 830, "owned by workers or the state", 42, SOC, p1 * k, "bold")
    # page 2: the goals
    if p2 > 0:
        prog = (t - b[2]["s"]) / 1.4
        n = 5
        for i in range(n):
            ki = ease(prog * n - i)
            if ki > 0:
                a0 = -90 + i * 360 / n + 2
                c.pie(560, 480, 170, a0, a0 + (360 / n - 4) * ki, SOC if i % 2 == 0 else "#22958B", p2)
        k = appear(t, b[2]["s"] + 0.2)
        c.block(560, 730, "Share wealth more evenly", 42, WHITE, p2 * k, 600, "bold")
        k = appear(t, b[3]["s"] - 0.1)
        c.text(1400, 300, "Guarantee the basics", 44, SOC, p2 * k, "black")
        for i, (label, ts) in enumerate(zip(("Healthcare", "Housing", "Education"), stagger(b[3], 3, 0.3))):
            k = appear(t, ts)
            x, y = 1160 + i * 240, 475 + 30 * (1 - k)
            (icon_cross if i == 0 else icon_house if i == 1 else icon_book)(c, x, y, 0.85, SOC if i != 1 else WHITE, p2 * k)
            c.text(x, y + 130, label, 34, WHITE, p2 * k, "semi")


def scene_soc_debate(c, t, sc, a):
    b = sc["beats"]
    pt = stagger(b[0], 2, 0.5)
    ct = stagger(b[1], 2, 0.4)
    debate(c, t, a, b[0]["s"], b[1]["s"],
           [("People before profit", pt[0]), ("Less poverty and insecurity", pt[1])],
           [("Central planning struggles to set prices", ct[0]),
            ("Weaker incentives to innovate", ct[1]),
            ("Authoritarian versions concentrated power and limited freedom", b[2]["s"] + 0.2)],
           "SOCIALISM", SOC)


_rng = random.Random(7)
DOTS = [(960 + _rng.gauss(0, 120), 470 + _rng.random() * 70, _rng.random() * 0.8) for _ in range(28)]


def scene_mixed(c, t, sc, a):
    b = sc["beats"]
    k = appear(t, sc["start"] + 0.15, 0.7)
    c.text(960, 135 + 20 * (1 - k), "MIXED ECONOMIES", 86, WHITE, a * k, "black")
    w = c.width("MIXED ECONOMIES", 86, "black") * ease((t - sc["start"] - 0.4) / 0.8)
    c.line([(960 - w / 2, 192), (960, 192)], CAP, a * 0.8, 5)
    c.line([(960, 192), (960 + w / 2, 192)], SOC, a * 0.8, 5)
    p1 = a * (1 - smooth((t - (b[2]["s"] - 0.5)) / 0.5))
    p2 = a * smooth((t - (b[2]["s"] - 0.1)) / 0.5)
    k = appear(t, b[0]["s"] - 0.1, 0.8)
    spectrum(c, 260, 260 + 1400 * k, 390, p1 * k)
    c.text(260, 340, "Pure market", 36, CAP, p1 * k, "bold", "ls")
    c.text(1660, 340, "Pure state control", 36, SOC, p1 * k, "bold", "rs")
    for x, y, delay in DOTS:
        kd = ease((t - b[0]["s"] - 0.8 - delay) / 0.6)
        c.circle(x, y - 40 * (1 - kd), 9, WHITE, p1 * kd * 0.9)
    k = appear(t, b[0]["s"] + 1.8)
    c.line([(740, 565), (740, 580), (1180, 580), (1180, 565)], MUTED, p1 * k, 3)
    c.text(960, 625, "Most countries sit in between", 38, WHITE, p1 * k, "semi")
    chips = [("Private markets", CAP), ("Public services", SOC), ("Safety nets", SOC), ("Regulation", SOC)]
    widths = [c.width(s, 32, "semi") + 56 for s, _ in chips]
    total = sum(widths) + 24 * (len(chips) - 1)
    x = 960 - total / 2
    for (label, col), wd, ts in zip(chips, widths, stagger(b[1], 4, 1.0)):
        k = appear(t, ts, 0.5)
        dy = 20 * (1 - k)
        c.rect(x, 740 + dy, x + wd, 804 + dy, col, p1 * k, r=32, w=3, fill=col)
        c.text(x + wd / 2, 772 + dy, label, 32, WHITE, p1 * k, "semi")
        x += wd + 24
    if p2 > 0:
        tau = t - b[2]["s"] + 0.1
        ang = math.radians(14) * math.exp(-0.9 * tau) * math.cos(3.2 * tau)
        balance(c, 960, 360, 1.0, ang, p2)
        k = appear(t, b[2]["s"] + 0.6)
        c.text(960, 820, "It's about the balance", 56, WHITE, p2 * k, "black")


def scene_outro(c, t, sc, a):
    b = sc["beats"]
    k = appear(t, b[0]["s"] - 0.1)
    c.text(960, 250 + 15 * (1 - k), "How much should the market decide?", 56, WHITE, a * k, "bold")
    k = appear(t, b[1]["s"] - 0.1)
    c.text(960, 340 + 15 * (1 - k), "How much should we decide together?", 56, WHITE, a * k, "bold")
    k = appear(t, b[2]["s"] - 0.3, 0.8)
    spectrum(c, 360, 1560, 560, a * k, 22)
    c.text(360, 515, "Market", 32, CAP, a * k, "bold", "ls")
    c.text(1560, 515, "Together", 32, SOC, a * k, "bold", "rs")
    swing = 960 + 470 * math.sin((t - b[2]["s"]) * 1.4)
    settle = smooth((t - b[3]["s"]) / 1.2)
    kx = swing + (960 - swing) * settle
    c.circle(kx, 560, 24, WHITE, a * k)
    c.circle(kx, 560, 34, WHITE, a * k * 0.3, w=3)
    kl = appear(t, b[3]["s"] + 0.6)
    for yy in range(600, 690, 22):
        c.line([(960, yy), (960, min(yy + 12, 600 + 90 * kl))], WHITE, a * kl * 0.8, 4)
    k = appear(t, b[3]["s"])
    c.text(960, 765 + 15 * (1 - k), "Where would you draw the line?", 68, WHITE, a * k, "black")


DRAW = {"intro": scene_intro, "capitalism": scene_capitalism, "capitalism_debate": scene_cap_debate,
        "socialism": scene_socialism, "socialism_debate": scene_soc_debate, "mixed": scene_mixed,
        "outro": scene_outro}

# ---------------------------------------------------------------- frames -----

G = {}  # timeline, filled in before the worker pool starts


def background():
    y = np.linspace(0, 1, H * SS)[:, None, None]
    top, bot = np.array(BG_TOP, float), np.array(BG_BOT, float)
    img = top + (bot - top) * y
    xx = np.linspace(-1, 1, W * SS)[None, :, None]
    yy = np.linspace(-1, 1, H * SS)[:, None, None]
    img = img * (1 - 0.25 * np.clip(xx ** 2 * 0.6 + yy ** 2 * 0.8, 0, 1))
    return Image.fromarray(np.broadcast_to(img, (H * SS, W * SS, 3)).astype(np.uint8))


_prng = random.Random(3)
PARTICLES = [(_prng.random() * W, _prng.random() * H, _prng.uniform(-6, 6), _prng.uniform(-14, -4),
              _prng.uniform(1.5, 3.5), _prng.uniform(0.05, 0.16)) for _ in range(70)]


def render(i):
    t = i / FPS
    img = G["bg"].copy()
    c = Canvas(img)
    for x0, y0, vx, vy, r, al in PARTICLES:
        c.circle((x0 + vx * t) % W, (y0 + vy * t) % H, r, WHITE, al)
    for sc in G["scenes"]:
        if sc["start"] - 0.01 <= t < sc["end"]:
            fade = min(smooth((t - sc["start"]) / 0.45), smooth((sc["end"] - t) / 0.45))
            if sc["id"] == "outro":
                fade = smooth((t - sc["start"]) / 0.45)
            DRAW[sc["id"]](c, t, sc, fade)
            for bt in sc["beats"]:                       # subtitles
                if bt["s"] - 0.05 <= t <= bt["e"] + GAP:
                    ka = min(smooth((t - bt["s"] + 0.05) / 0.2), smooth((bt["e"] + GAP - t) / 0.2))
                    lines = c.wrap(bt["text"], 32, 1500, "medium")
                    tw = max(c.width(ln, 32, "medium") for ln in lines)
                    top = 1000 - (len(lines) - 1) * 21
                    c.rect(960 - tw / 2 - 26, top - 30, 960 + tw / 2 + 26, top + 30 + (len(lines) - 1) * 42,
                           "#000000", 0.45 * ka, r=14)
                    for j, ln in enumerate(lines):
                        c.text(960, top + j * 42, ln, 32, WHITE, 0.92 * ka, "medium")
    if SS > 1:
        img = img.reduce(SS)
    total = G["total"]
    f = min(clamp(t / 0.8), clamp((total - t) / 1.5))
    if f < 1:
        img = Image.eval(img, lambda v: int(v * f))
    return img.tobytes()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--voice", help="Piper .onnx voice (its .onnx.json must sit next to it)")
    p.add_argument("--out", default=str(HERE / "capitalism_vs_socialism_free.mp4"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--preview", type=float, nargs="*", help="Only write PNG frames at these seconds")
    args = p.parse_args()

    BUILD.mkdir(exist_ok=True)
    voice = Path(args.voice) if args.voice else BUILD / "voices" / "en_US-ryan-high.onnx"
    if not voice.exists():
        voice.parent.mkdir(parents=True, exist_ok=True)
        for suffix in (".onnx", ".onnx.json"):
            urllib.request.urlretrieve(VOICE_URL + "en_US-ryan-high" + suffix, voice.with_suffix(suffix))

    scenes, total, clips, sr = build_timeline(voice)
    G.update(scenes=scenes, total=total, bg=background())
    for sc in scenes:
        print(f"  {sc['id']:<18} {sc['start']:6.1f}s - {sc['end']:6.1f}s")
    print(f"  total {total:.1f}s")

    if args.preview is not None:
        for s in args.preview:
            Image.frombytes("RGB", (W, H), render(int(s * FPS))).save(BUILD / f"preview_{s:06.2f}.png")
        return

    audio = write_audio(scenes, total, clips, sr)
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

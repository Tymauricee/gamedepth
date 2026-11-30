"""Anzeige der Live-Demo: wie der Bildschirm aussieht.

Links das eigene Netz („Mein Netz – auf Spieldaten trainiert“), rechts Depth Anything V2 als Vergleich
(„State of the Art“), über beiden groß die Rechenzeit pro Bild. Oben die Frage, die Farbskala und klein
das Kamerabild, unten die Anleitung für Besucher. Gezeichnet wird in genau der Größe des Fensters bzw.
Bildschirms (alle Maße sind für 1920 × 1080 angegeben und werden umgerechnet), dadurch wird nichts
verzerrt. live_demo.py liefert pro Bild nur die Kamera- und Tiefenbilder und die Zahlen.
"""
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- Texte
TITLE = "Wie weit ist deine Hand weg?"
SUBTITLE = {1: "Ein KI-Netz schätzt aus einem einzigen Kamerabild, wie weit alles entfernt ist.",
            2: "Zwei KI-Netze schätzen aus einem einzigen Kamerabild, wie weit alles entfernt ist."}
STEPS = ("Hand vor den Körper – sie sollte heller werden.",
         "Hand hinter den Körper, auf Hüfthöhe – sie sollte dunkler werden.")
OWN_DATA = {  # Dateiname des Netzes -> Trainingsdaten (für die Beschriftung)
    "rhd": "41.000 gerenderte Bilder",
    "mix": "52.000 gerenderte Bilder (Blender + GTA V)",
    "gta": "11.000 Bilder aus GTA V",
}
REF_DATA = "62 Mio. echte Fotos"  # Depth Anything V2 Small, laut Model Card


class Panel(NamedTuple):
    """Ein großes Bild mit Beschriftung darüber."""
    title: str       # groß, z. B. „Mein Netz“
    subtitle: str    # in der Akzentfarbe, z. B. „auf Spieldaten trainiert“
    facts: str       # klein und grau, z. B. „41.000 gerenderte Bilder · 14 Mio. Parameter“
    accent: tuple    # Farbe (RGB) des Strichs links neben der Beschriftung
    timed: bool      # Rechenzeit pro Bild anzeigen


# ---------------------------------------------------------------- Aussehen
ASPECT = 5 / 4                      # Seitenverhältnis der Bilder (wie die Netz-Eingabe 320 × 256)
BG = (16, 17, 20)                   # Farben als RGB
CARD = (32, 34, 39)
TEXT = (242, 242, 244)
MUTED = (158, 162, 170)
FAINT = (96, 100, 108)
OWN = (255, 168, 38)                # warmes Orange: mein Netz
REF = (96, 178, 255)                # kühles Blau: State of the Art
CAM = (190, 194, 200)
SS = 2                              # Text und Formen doppelt so groß zeichnen, dann verkleinern (glatte Kanten)
FONTS = {
    "regular": ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
                "/usr/share/fonts/opentype/inter/Inter-Regular.otf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"],
    "semibold": ["C:/Windows/Fonts/seguisb.ttf", "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
                 "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "/System/Library/Fonts/Supplemental/Arial Bold.ttf"],
    "bold": ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
             "/usr/share/fonts/opentype/inter/Inter-Bold.otf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
             "/System/Library/Fonts/Supplemental/Arial Bold.ttf"],
}


@lru_cache(maxsize=512)
def font(weight, size):
    for path in FONTS[weight]:
        if Path(path).exists():
            return ImageFont.truetype(path, max(int(size), 6))
    return ImageFont.load_default(size=max(int(size), 6))


def bgr(rgb):
    return rgb[::-1]


def to_bgr(img):
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


@lru_cache(maxsize=256)
def text_image(text, weight, size, color, bg=BG):
    """Text als kleines Bild (BGR) und Abstand Oberkante -> Grundlinie, für Zahlen, die sich ändern."""
    f = font(weight, size * SS)
    ascent, descent = f.getmetrics()
    w = int(f.getlength(text)) + 2 * SS
    img = Image.new("RGB", (w, ascent + descent), bg)
    ImageDraw.Draw(img).text((SS, ascent), text, font=f, fill=color, anchor="ls")
    small = img.resize((max(w // SS, 1), max((ascent + descent) // SS, 1)), Image.LANCZOS)
    return to_bgr(small), ascent / SS


@lru_cache(maxsize=64)
def pill_image(text, size, color, fill, bg=BG):
    """Text in einer abgerundeten Kapsel (z. B. „4× schneller“)."""
    f = font("bold", size * SS)
    pad_x, pad_y = int(size * 0.55 * SS), int(size * 0.28 * SS)
    ascent, descent = f.getmetrics()
    w = int(f.getlength(text)) + 2 * pad_x
    h = ascent + descent + 2 * pad_y - int(descent * 0.6)
    img = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=fill)
    d.text((w / 2, h / 2), text, font=f, fill=color, anchor="mm")
    return to_bgr(img.resize((max(w // SS, 1), max(h // SS, 1)), Image.LANCZOS))


@lru_cache(maxsize=16)
def corner_alpha(r):
    """Deckkraft einer abgerundeten Ecke (oben links), 1 = Bild, 0 = Hintergrund."""
    big = Image.new("L", (r * 4, r * 4), 0)
    ImageDraw.Draw(big).ellipse((0, 0, r * 8, r * 8), fill=255)
    return np.asarray(big.resize((r, r), Image.LANCZOS), dtype=np.float32)[..., None] / 255.0


def round_corners(canvas, x, y, w, h, r, bg=BG):
    """Ecken eines eingefügten Bildes abrunden (nur die vier kleinen Eckstücke werden neu gerechnet)."""
    if r < 2:
        return
    a = corner_alpha(r)
    back = np.array(bgr(bg), np.float32)
    for ys, xs, aa in ((slice(y, y + r), slice(x, x + r), a),
                       (slice(y, y + r), slice(x + w - r, x + w), a[:, ::-1]),
                       (slice(y + h - r, y + h), slice(x, x + r), a[::-1]),
                       (slice(y + h - r, y + h), slice(x + w - r, x + w), a[::-1, ::-1])):
        patch = canvas[ys, xs].astype(np.float32)
        canvas[ys, xs] = (patch * aa + back * (1 - aa)).astype(np.uint8)


def paste(canvas, img, x, y):
    h, w = img.shape[:2]
    x, y = int(round(x)), int(round(y))
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, canvas.shape[1]), min(y + h, canvas.shape[0])
    if x1 > x0 and y1 > y0:
        canvas[y0:y1, x0:x1] = img[y0 - y:y1 - y, x0 - x:x1 - x]


class Screen:
    """Zeichnet die Anzeige in einer festen Größe (Fenster bzw. Bildschirm).

    Alles, was sich nicht ändert (Überschrift, Beschriftungen, Farbskala, Anleitung), wird einmal beim
    Anlegen gezeichnet. Pro Bild kommen nur noch die Kamera- und Tiefenbilder und die Zahlen dazu –
    das kostet wenige Millisekunden."""

    def __init__(self, size, panels, thumb):
        self.W, self.H = size
        self.panels, self.thumb = panels, thumb
        s = self.s = min(self.W / 1920, self.H / 1080)   # alle Maße sind für 1920 × 1080 angegeben
        n = len(panels)
        margin, head, cap, foot = 40 * s, 112 * s, 120 * s, 58 * s
        gap_v, gap_h = 24 * s, 40 * s
        avail_w = self.W - 2 * margin
        avail_h = self.H - 2 * margin - head - cap - foot - 2 * gap_v
        pw = min((avail_w - (n - 1) * gap_h) / n, avail_h * ASPECT)
        self.pw, self.ph = int(pw), int(pw / ASPECT)
        block_w = n * self.pw + (n - 1) * gap_h
        self.x0 = int((self.W - block_w) / 2)
        self.x1 = self.x0 + int(block_w)
        # Überschrift und Anleitung nutzen mindestens 80 % der Breite, auch wenn nur ein Bild zu sehen ist
        frame_w = max(block_w, 0.8 * avail_w)
        self.hx0 = int((self.W - frame_w) / 2)
        self.hx1 = self.hx0 + int(frame_w)
        total_h = head + gap_v + cap + self.ph + gap_v + foot
        self.y0 = int(max(margin, (self.H - total_h) / 2))
        self.head_h, self.cap_h, self.foot_h = head, cap, foot
        self.cap_y = self.y0 + head + gap_v
        self.py = int(self.cap_y + cap)
        self.px = [int(self.x0 + i * (self.pw + gap_h)) for i in range(n)]
        self.radius = max(int(14 * s), 2)
        th = int(head)
        self.thumb_box = (self.hx1 - int(th * ASPECT), self.y0, int(th * ASPECT), th) if thumb else None
        self.static = self._draw_static()
        self.chip, self.chip_alpha = self._camera_chip() if thumb else (None, None)

    # ------------------------------------------------ einmal zeichnen
    def _draw_static(self):
        s, W, H = self.s, self.W, self.H
        img = Image.new("RGB", (W * SS, H * SS), BG)
        d = ImageDraw.Draw(img)

        def P(v):
            return int(round(v * SS))

        def text(x, y, t, weight, size, fill, anchor="ls", max_w=None):
            size = fit(t, weight, size, max_w)
            d.text((P(x), P(y)), t, font=font(weight, size * SS), fill=fill, anchor=anchor)
            return font(weight, size * SS).getlength(t) / SS

        def fit(t, weight, size, max_w):
            while max_w and size > 8 and font(weight, size * SS).getlength(t) / SS > max_w:
                size -= 1
            return size

        # Überschrift links, Farbskala und Kamerabild rechts
        right = self.thumb_box[0] - 40 * s if self.thumb else self.hx1
        legend_w = self._legend(img, d, P, right, self.y0 + self.head_h / 2, s)
        text_w = right - legend_w - 48 * s - self.hx0
        text(self.hx0, self.y0 + 50 * s, TITLE, "bold", 52 * s, TEXT, max_w=text_w)
        nets = min(max(sum(p.timed for p in self.panels), 1), 2)
        text(self.hx0, self.y0 + 94 * s, SUBTITLE[nets], "regular", 25 * s, MUTED, max_w=text_w)
        if self.thumb:
            x, y, w, h = self.thumb_box
            d.rounded_rectangle((P(x), P(y), P(x + w), P(y + h)), radius=P(self.radius), fill=CARD)

        # Beschriftung über jedem Bild
        for px, panel in zip(self.px, self.panels):
            cy = self.cap_y
            d.rounded_rectangle((P(px), P(cy + 8 * s), P(px + 6 * s), P(cy + 98 * s)),
                                radius=P(3 * s), fill=panel.accent)
            tx = px + 24 * s
            time_w = 230 * s if panel.timed else 0
            max_w = self.pw - 24 * s - time_w
            text(tx, cy + 40 * s, panel.title, "bold", 38 * s, TEXT, max_w=max_w)
            text(tx, cy + 74 * s, panel.subtitle, "semibold", 25 * s, panel.accent, max_w=max_w)
            text(tx, cy + 101 * s, panel.facts, "regular", 19 * s, MUTED, max_w=self.pw - 24 * s)
            if panel.timed:
                text(px + self.pw, cy + 74 * s, "Rechenzeit pro Bild", "regular", 19 * s, MUTED, anchor="rs")
            d.rounded_rectangle((P(px), P(self.py), P(px + self.pw), P(self.py + self.ph)),
                                radius=P(self.radius), fill=CARD)

        # Anleitung unten, mittig
        fy = self.py + self.ph + 24 * s + 38 * s
        size = 27 * s
        lead = "Probier's aus:"
        parts = [(lead, "bold", TEXT)] + [(t, "regular", TEXT) for t in STEPS]
        widths = [font(wt, size * SS).getlength(t) / SS for t, wt, _ in parts]
        circle, gap = 36 * s, 34 * s
        total = sum(widths) + 2 * (circle + 12 * s) + 2 * gap
        while total > self.hx1 - self.hx0 and size > 10:   # zu breit: kleiner schreiben
            size -= 1
            widths = [font(wt, size * SS).getlength(t) / SS for t, wt, _ in parts]
            circle = 36 * s * size / (27 * s)
            total = sum(widths) + 2 * (circle + 12 * s) + 2 * gap
        x = (self.hx0 + self.hx1 - total) / 2
        text(x, fy, lead, "bold", size, TEXT)
        x += widths[0] + gap
        for i, (t, w) in enumerate(zip(STEPS, widths[1:])):
            cy = fy - size * 0.36
            d.ellipse((P(x), P(cy - circle / 2), P(x + circle), P(cy + circle / 2)), fill=OWN)
            d.text((P(x + circle / 2), P(cy)), str(i + 1), font=font("bold", size * 0.8 * SS), fill=BG, anchor="mm")
            x += circle + 12 * s
            text(x, fy, t, "regular", size, TEXT)
            x += w + gap
        small = img.resize((W, H), Image.LANCZOS)
        return to_bgr(small)

    def _legend(self, img, d, P, right, cy, s):
        """Farbskala in einer Zeile, rechtsbündig bei right: „nah [hell … dunkel] fern“. Gibt die Breite zurück."""
        f = font("semibold", 22 * s * SS)
        near_w, far_w = f.getlength("nah") / SS, f.getlength("fern") / SS
        bar_w, bar_h, gap = 230 * s, 16 * s, 14 * s
        x = right - (near_w + gap + bar_w + gap + far_w)
        d.text((P(x), P(cy)), "nah", font=f, fill=TEXT, anchor="lm")
        bx, by = x + near_w + gap, cy - bar_h / 2
        ramp = np.linspace(255, 0, max(P(bar_w), 2)).astype(np.uint8)[None].repeat(max(P(bar_h), 2), 0)
        colors = cv2.cvtColor(cv2.applyColorMap(ramp, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        mask = Image.new("L", (ramp.shape[1], ramp.shape[0]), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, ramp.shape[1] - 1, ramp.shape[0] - 1),
                                               radius=ramp.shape[0] // 2, fill=255)
        img.paste(Image.fromarray(colors), (P(bx), P(by)), mask)
        d.rounded_rectangle((P(bx), P(by), P(bx) + ramp.shape[1] - 1, P(by) + ramp.shape[0] - 1),
                            radius=ramp.shape[0] // 2, outline=(70, 72, 80), width=max(SS, 1))
        d.text((P(bx + bar_w + gap), P(cy)), "fern", font=f, fill=TEXT, anchor="lm")
        return right - x

    def _camera_chip(self):
        """Halbdurchsichtiges Schild „Kamera“ unten links im kleinen Kamerabild."""
        x, y, w, h = self.thumb_box
        size = max(15 * self.s, 9)
        f = font("semibold", size * SS)
        cw = int(f.getlength("Kamera") / SS + 28 * self.s)
        ch = int(size * 1.7)
        rgba = Image.new("RGBA", (cw * SS, ch * SS), (0, 0, 0, 0))
        ImageDraw.Draw(rgba).rounded_rectangle((0, 0, cw * SS - 1, ch * SS - 1), radius=ch * SS // 2,
                                               fill=(0, 0, 0, 190))
        small = np.asarray(rgba.resize((cw, ch), Image.LANCZOS), dtype=np.float32)
        return small[..., 2::-1].copy(), small[..., 3:] / 255.0

    # ------------------------------------------------ pro Bild
    def draw(self, images, thumb=None, ms=(), badge=None, fps=None):
        """images: ein BGR-Bild pro Panel in Panelgröße (oder None); ms: Rechenzeit je Panel mit
        Zeitanzeige; badge: Text der Kapsel neben der ersten Zeit (z. B. „4× schneller“)."""
        out = self.static.copy()
        s = self.s
        for px, img in zip(self.px, images):
            if img is not None:
                paste(out, img, px, self.py)
                round_corners(out, px, self.py, self.pw, self.ph, self.radius)
        timed = [px for px, p in zip(self.px, self.panels) if p.timed]
        for i, (px, value) in enumerate(zip(timed, ms)):
            num, ascent = text_image(f"{value:.0f} ms", "bold", round(50 * s), TEXT)
            x = px + self.pw - num.shape[1]
            paste(out, num, x, self.cap_y + 46 * s - ascent)
            if i == 0 and badge:
                pill = pill_image(badge, round(19 * s), BG, OWN)
                paste(out, pill, x - pill.shape[1] - 14 * s, self.cap_y + 28 * s - pill.shape[0] / 2)
        if self.thumb and thumb is not None:
            x, y, w, h = self.thumb_box
            paste(out, thumb, x, y)
            round_corners(out, x, y, w, h, self.radius)
            cx, cy = x + int(8 * s), y + h - self.chip.shape[0] - int(8 * s)
            ch, cw = self.chip.shape[:2]
            region = out[cy:cy + ch, cx:cx + cw].astype(np.float32)
            out[cy:cy + ch, cx:cx + cw] = (region * (1 - self.chip_alpha) + self.chip * self.chip_alpha).astype(np.uint8)
            t, ascent = text_image("Kamera", "semibold", round(max(15 * s, 9)), TEXT, bg=(0, 0, 0))
            # Text auf dunklem Grund: hell überblenden, damit der Kapselhintergrund durchscheint
            ty = int(cy + ch / 2 - t.shape[0] / 2)
            tx = int(cx + 14 * s)
            th_, tw_ = t.shape[:2]
            tw_ = min(tw_, out.shape[1] - tx)
            region = out[ty:ty + th_, tx:tx + tw_]
            np.maximum(region, t[:, :tw_], out=region)
        if fps is not None:  # für mich: Bilder pro Sekunde klein unten rechts
            t, ascent = text_image(f"{fps:.0f} Bilder/s", "regular", round(16 * s), FAINT)
            paste(out, t, self.hx1 - t.shape[1], self.H - t.shape[0] - 6 * s)
        return out


class Colorizer:
    """Nähe -> Farbbild (hell = nah). Hell/dunkel richtet sich nach dem Bild selbst (2. und 98. Perzentil);
    die Grenzen werden über die Zeit geglättet, damit das Bild nicht flackert."""

    def __init__(self, alpha=0.2):
        self.lo = self.hi = None
        self.alpha = alpha

    def __call__(self, near, size):
        lo, hi = np.percentile(near[::4, ::4], (2, 98))   # jedes 4. Pixel reicht und spart Zeit
        if self.lo is None:
            self.lo, self.hi = lo, hi
        else:
            self.lo += self.alpha * (lo - self.lo)
            self.hi += self.alpha * (hi - self.hi)
        v = np.clip((near - self.lo) / max(self.hi - self.lo, 1e-6), 0, 1)
        v = cv2.resize((v * 255).astype(np.uint8), size, interpolation=cv2.INTER_CUBIC)
        return cv2.applyColorMap(v, cv2.COLORMAP_INFERNO)


# ---------------------------------------------------------------- Beschriftung der Bilder
def own_panel(name, params):
    data = OWN_DATA.get(name, f"Netz „{name}“")
    return Panel("Mein Netz", "auf Spieldaten trainiert", f"{data} · {params}", OWN, True)


def ref_panel(params):
    return Panel("State of the Art", "Depth Anything V2", f"{REF_DATA} · {params}", REF, True)


CAM_PANEL = Panel("Kamera", "das Eingabebild", "ein normales Webcam-Bild, gespiegelt", CAM, False)

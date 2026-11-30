"""Anzeige der Live-Demo: wie der Bildschirm aussieht.

Zwei große Tiefenbilder nebeneinander – links das eigene Netz („Mein Netz, auf Spieldaten trainiert“),
rechts Depth Anything V2 („State of the Art“). Name und Rechenzeit stehen als Milchglas-Schilder direkt
auf den Bildern, damit die Bilder so groß wie möglich sein können. Oben die Frage und klein das
Kamerabild mit „Live“, unten die Anleitung in drei Schritten und die Farbskala.

Gestaltungsregeln:
  * Die einzige Farbe ist Tiefe (Farbskala „inferno“: hell = nah, dunkel = fern). Alles andere ist weiß
    bzw. grau auf sehr dunklem Violett – dem fernen Ende derselben Skala. Einzige Ausnahme: der rote
    Live-Punkt.
  * Nach der Frage ist die Rechenzeit der größte Text: Sie ist das Argument für das kleine Netz.
  * Eine Schrift (GameDepth Sans, aus Mona Sans) in drei Breiten: breit für die Frage, normal für Text,
    schmal mit gleich breiten Ziffern für Zahlen.
  * Rundungen sind konzentrisch: Bildecke 32 = Abstand 16 + Schildecke 16.

Gezeichnet wird in genau der Größe des Fensters bzw. Bildschirms (alle Maße gelten für 1920 × 1080 und
werden umgerechnet), dadurch wird nichts verzerrt. Feste Teile werden einmal vorgezeichnet; pro Bild
kommen nur die Bilder, die Glasschilder und die Zahlen dazu (wenige Millisekunden).
"""
import math
import time
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------- Texte
TITLE = "Wie weit ist deine Hand weg?"
SUBTITLE = {1: "Ein KI-Netz schätzt es live aus einem einzigen Kamerabild.",
            2: "Zwei KI-Netze schätzen es live aus einem einzigen Kamerabild."}
STEPS = {1: ("Halte eine Hand vor deinen Körper.", "Dann neben der Hüfte weit nach hinten.",
             "Merkt das Netz den Unterschied?"),
         2: ("Halte eine Hand vor deinen Körper.", "Dann neben der Hüfte weit nach hinten.",
             "Welches Netz merkt den Unterschied?")}
CREDIT = "GameDepth, Maurice Tay, Hochschule Düsseldorf"
OWN_DATA = {  # Dateiname des Netzes -> (Zahl, Art) der Trainingsbilder
    "rhd": ("41.000", "Spielbilder"),
    "mix": ("52.000", "Spielbilder"),
    "gta": ("11.000", "Bilder aus GTA V"),
}
REF_DATA = ("62 Mio.", "echte Fotos")   # Depth Anything V2 Small, laut Model Card


class Panel(NamedTuple):
    """Ein großes Bild mit Namensschild oben links und Kennzahlen darunter."""
    title: str       # z. B. „Mein Netz“
    subtitle: str    # z. B. „auf Spieldaten trainiert“
    facts: tuple     # Kennzahlen unter dem Bild, z. B. (("41.000", "Spielbilder"), ("14 Mio.", "Parameter"))
    timed: bool      # Rechenzeit pro Bild oben rechts anzeigen


def own_panel(name, params):
    """params: Größe des Netzes als Text, z. B. „14 Mio.“."""
    data = OWN_DATA.get(name, ("", f"Netz „{name}“"))
    return Panel("Mein Netz", "auf Spieldaten trainiert", (data, (params, "Parameter")), True)


def ref_panel(params):
    return Panel("State of the Art", "Depth Anything V2", (REF_DATA, (params, "Parameter")), True)


CAM_PANEL = Panel("Kamerabild", "das sieht die Kamera", (), False)

# ---------------------------------------------------------------- Farben (RGB)
INK = (14, 11, 21)              # Hintergrund: das ferne Ende der Farbskala
TILE = (22, 18, 31)             # Bildfläche, solange noch kein Bild da ist
LINE = (44, 39, 54)             # Haarlinie um Bilder und Farbskala
TEXT = (244, 241, 248)
MUTED = (160, 153, 176)
FAINT = (92, 86, 104)
ON_GLASS = (214, 208, 224)      # zweite Zeile auf Milchglas
LIVE = (255, 77, 94)            # roter Live-Punkt

# ---------------------------------------------------------------- Maße (Pixel bei 1920 × 1080)
ASPECT = 5 / 4                  # Seitenverhältnis der Bilder (wie die Netz-Eingabe 320 × 256)
MARGIN_X, MARGIN_TOP, MARGIN_BOTTOM = 72, 56, 46
HEAD, GAP_HEAD, FACTS, GAP_FOOT, FOOT, GAP = 116, 34, 46, 34, 40, 28   # FACTS: Zeile unter den Bildern
RADIUS, INSET, GLASS_R, GLASS_H = 32, 16, 16, 104   # Bildecke = Abstand + Schildecke (konzentrisch)
THUMB_R, PILL_INSET, PILL_H = 20, 7, 26             # Kamerabild: 20 = 7 + 13 (halbe Kapselhöhe)
CAP = 0.72                      # Höhe von Großbuchstaben und Ziffern im Verhältnis zur Schriftgröße
TITLE_SIZE, TITLE_BASE = 58, 54  # Frage: Schriftgröße und Grundlinie unter der Oberkante
SS = 2                          # Text und Formen doppelt so groß zeichnen, dann verkleinern (glatte Kanten)

FONT_DIR = Path(__file__).resolve().parent.parent / "fonts"
FONTS = {  # Rolle -> mitgelieferte Schrift, danach Ersatz aus dem System
    "text": ["GameDepthSans-Regular.ttf", "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    "medium": ["GameDepthSans-Medium.ttf", "C:/Windows/Fonts/seguisb.ttf", "C:/Windows/Fonts/arial.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"],
    "semibold": ["GameDepthSans-SemiBold.ttf", "C:/Windows/Fonts/seguisb.ttf", "C:/Windows/Fonts/arialbd.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
    "display": ["GameDepthSans-WideSemiBold.ttf", "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
    "numbers": ["GameDepthSans-Numbers.ttf", "C:/Windows/Fonts/seguisb.ttf", "C:/Windows/Fonts/arialbd.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"],
}


# ---------------------------------------------------------------- Schrift
@lru_cache(maxsize=512)
def font(role, size):
    size = max(int(round(size)), 6)
    for name in FONTS[role]:
        path = Path(name) if "/" in name else FONT_DIR / name
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size=size)


@lru_cache(maxsize=1024)
def width(text, role, size):
    return font(role, size * SS).getlength(text) / SS


def fit(text, role, size, max_w):
    """Schriftgröße, bei der der Text höchstens max_w breit ist."""
    while size > 8 and width(text, role, size) > max_w:
        size *= 0.97
    return size


@lru_cache(maxsize=512)
def text_mask(text, role, size):
    """Deckkraft (0..1) eines Textes und Abstand Oberkante -> Grundlinie, zum Einblenden pro Bild."""
    f = font(role, size * SS)
    ascent, descent = f.getmetrics()
    w = int(math.ceil((f.getlength(text) + 2 * SS) / SS)) * SS
    h = int(math.ceil((ascent + descent) / SS)) * SS
    img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(img).text((SS, ascent), text, font=f, fill=255, anchor="ls")
    return np.asarray(img.resize((w // SS, h // SS), Image.LANCZOS), np.float32)[..., None] / 255.0, ascent / SS


# ---------------------------------------------------------------- Bausteine
def bgr(rgb):
    return np.array(rgb[::-1], np.float32)


def blend(canvas, mask, x, y, color):
    """Farbe mit Deckkraft mask bei (x, y) einblenden."""
    h, w = mask.shape[:2]
    x, y = int(round(x)), int(round(y))
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, canvas.shape[1]), min(y + h, canvas.shape[0])
    if x1 > x0 and y1 > y0:
        m = mask[y0 - y:y1 - y, x0 - x:x1 - x]
        canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1].astype(np.float32) * (1 - m) + bgr(color) * m


def write(canvas, text, role, size, x, baseline, color, align="left"):
    """Text mit Grundlinie bei baseline schreiben; gibt die Breite zurück."""
    mask, ascent = text_mask(text, role, round(size, 1))
    if align == "right":
        x -= mask.shape[1]
    blend(canvas, mask, x, baseline - ascent, color)
    return mask.shape[1]


@lru_cache(maxsize=64)
def shape_masks(w, h, r):
    """Form eines Glasschilds (abgerundet), sein feiner Rand (oben heller) und der Lichtschimmer oben."""
    k = 4
    fill, ring = Image.new("L", (w * k, h * k), 0), Image.new("L", (w * k, h * k), 0)
    ImageDraw.Draw(fill).rounded_rectangle((0, 0, w * k - 1, h * k - 1), radius=r * k, fill=255)
    ImageDraw.Draw(ring).rounded_rectangle((0, 0, w * k - 1, h * k - 1), radius=r * k, outline=255, width=k)
    shape = np.asarray(fill.resize((w, h), Image.LANCZOS), np.float32)[..., None] / 255.0
    edge = np.asarray(ring.resize((w, h), Image.LANCZOS), np.float32)[..., None] / 255.0
    edge *= np.linspace(0.30, 0.10, h, dtype=np.float32)[:, None, None]
    sheen = np.clip(1 - np.linspace(0, 1, h, dtype=np.float32) / 0.55, 0, 1)[:, None, None] * 0.06
    return shape, edge, sheen


@lru_cache(maxsize=16)
def corner_alpha(r):
    """Deckkraft einer abgerundeten Ecke (oben links): 1 = Bild, 0 = Hintergrund."""
    big = Image.new("L", (r * 4, r * 4), 0)
    ImageDraw.Draw(big).ellipse((0, 0, r * 8, r * 8), fill=255)
    return np.asarray(big.resize((r, r), Image.LANCZOS), np.float32)[..., None] / 255.0


@lru_cache(maxsize=8)
def dot_mask(d):
    big = Image.new("L", (d * 4, d * 4), 0)
    ImageDraw.Draw(big).ellipse((0, 0, d * 4 - 1, d * 4 - 1), fill=255)
    return np.asarray(big.resize((d, d), Image.LANCZOS), np.float32)[..., None] / 255.0


def paste_rounded(out, static, img, x, y, r):
    """Bild einsetzen und Ecken abrunden; außerhalb der Rundung bleibt der vorgezeichnete Grund stehen."""
    h, w = img.shape[:2]
    out[y:y + h, x:x + w] = img
    a = corner_alpha(r)
    for ys, xs, aa in ((slice(y, y + r), slice(x, x + r), a),
                       (slice(y, y + r), slice(x + w - r, x + w), a[:, ::-1]),
                       (slice(y + h - r, y + h), slice(x, x + r), a[::-1]),
                       (slice(y + h - r, y + h), slice(x + w - r, x + w), a[::-1, ::-1])):
        out[ys, xs] = (out[ys, xs] * aa + static[ys, xs] * (1 - aa)).astype(np.uint8)


def glass(out, x, y, w, h, r):
    """Milchglas aus dem Bild darunter: stark weichgezeichnet, abgedunkelt, oben ein Hauch Licht, feiner
    heller Rand. Gibt die Fläche (float32) zurück; Text kommt darauf, dann setzt place() sie ein."""
    roi = out[y:y + h, x:x + w]
    small = cv2.resize(roi, (max(w // 12, 2), max(h // 12, 2)), interpolation=cv2.INTER_AREA)
    g = cv2.resize(cv2.GaussianBlur(small, (0, 0), 1.0), (w, h), interpolation=cv2.INTER_LINEAR)
    g = g.astype(np.float32) * 0.36 + bgr(INK) * 0.64
    _, edge, sheen = shape_masks(w, h, r)
    g += (255 - g) * sheen
    return g * (1 - edge) + 255 * edge


def place(out, g, x, y, r):
    h, w = g.shape[:2]
    shape = shape_masks(w, h, r)[0]
    roi = out[y:y + h, x:x + w]
    roi[:] = (roi * (1 - shape) + g * shape).astype(np.uint8)


# ---------------------------------------------------------------- Bildschirm
class Screen:
    """Zeichnet die Anzeige in einer festen Größe (Fenster bzw. Bildschirm)."""

    def __init__(self, size, panels, thumb):
        self.W, self.H = size
        self.panels, self.thumb = panels, thumb
        s = self.s = min(self.W / 1920, self.H / 1080)   # Maßstab gegenüber 1920 × 1080
        n = len(panels)
        avail_w = self.W - 2 * MARGIN_X * s
        avail_h = self.H - (MARGIN_TOP + MARGIN_BOTTOM + HEAD + GAP_HEAD + FACTS + GAP_FOOT + FOOT) * s
        pw = min((avail_w - (n - 1) * GAP * s) / n, avail_h * ASPECT)
        self.pw, self.ph = int(pw), int(pw / ASPECT)
        block_w = n * self.pw + (n - 1) * GAP * s
        self.px = [int((self.W - block_w) / 2 + i * (self.pw + GAP * s)) for i in range(n)]
        frame_w = max(block_w, 0.82 * avail_w)          # Kopf und Fuß breiter, wenn nur ein Bild da ist
        self.left = int((self.W - frame_w) / 2)
        self.right = self.left + int(frame_w)
        total = (HEAD + GAP_HEAD + FACTS + GAP_FOOT + FOOT) * s + self.ph
        self.top = int(MARGIN_TOP * s + max(0, (self.H - (MARGIN_TOP + MARGIN_BOTTOM) * s - total) / 2))
        self.py = int(self.top + (HEAD + GAP_HEAD) * s)
        self.facts_y = self.py + self.ph + 33 * s                       # Grundlinie der Kennzahlen
        self.foot_y = self.py + self.ph + (FACTS + GAP_FOOT + FOOT / 2) * s   # Mitte der Fußzeile
        self.radius, self.inset, self.glass_r = int(RADIUS * s), int(INSET * s), int(GLASS_R * s)
        # Kamerabild: oben bündig mit den Großbuchstaben der Frage, unten mit dem Kopfbereich
        ty = int(self.top + (TITLE_BASE - CAP * TITLE_SIZE) * s)
        th = int(self.top + HEAD * s) - ty
        self.thumb_box = (self.right - int(th * ASPECT), ty, int(th * ASPECT), th) if thumb else None
        self.nets = min(max(sum(p.timed for p in panels), 1), 2)
        self.static = self._draw_static()
        self.tags = [self._name_layout(p) for p in panels]

    # ------------------------------------------------ einmal: alles, was sich nicht bewegt
    def _draw_static(self):
        s, W, H = self.s, self.W, self.H
        img = Image.new("RGB", (W * SS, H * SS), INK)
        d = ImageDraw.Draw(img)

        def P(v):
            return int(round(v * SS))

        def text(x, y, t, role, size, fill, anchor="ls"):
            d.text((P(x), P(y)), t, font=font(role, size * SS), fill=fill, anchor=anchor)

        # Kopf: Frage und Erklärung links (Kamerabild rechts kommt pro Bild)
        room = (self.thumb_box[0] - 48 * s if self.thumb else self.right) - self.left
        text(self.left, self.top + TITLE_BASE * s, TITLE, "display", fit(TITLE, "display", TITLE_SIZE * s, room), TEXT)
        sub = SUBTITLE[self.nets]
        text(self.left, self.top + 98 * s, sub, "text", fit(sub, "text", 25 * s, room), MUTED)

        # Bildflächen mit Haarlinie knapp außerhalb (die Bilder decken die Fläche später ab)
        boxes = [(x, self.py, self.pw, self.ph, self.radius) for x in self.px]
        if self.thumb:
            boxes.append((*self.thumb_box, int(THUMB_R * s)))
        for x, y, w, h, r in boxes:
            d.rounded_rectangle((P(x - 1), P(y - 1), P(x + w + 1) - 1, P(y + h + 1) - 1), radius=P(r + 1),
                                fill=TILE, outline=LINE, width=SS)

        # Kennzahlen unter jedem Bild, in festen Spalten (links und rechts direkt vergleichbar)
        v_size, l_size, gap_vl, gap_col = 22 * s, 19 * s, 7 * s, 44 * s
        cols = max((len(p.facts) for p in self.panels), default=0)
        col_w = [max((width(p.facts[c][0], "semibold", v_size) + gap_vl + width(p.facts[c][1], "text", l_size)
                      for p in self.panels if len(p.facts) > c), default=0) for c in range(cols)]
        for x0, panel in zip(self.px, self.panels):
            x = x0 + 4 * s
            for c, (value, label) in enumerate(panel.facts):
                if value:
                    text(x, self.facts_y, value, "semibold", v_size, TEXT)
                lx = x + (width(value, "semibold", v_size) + gap_vl if value else 0)
                text(lx, self.facts_y, label, "text", l_size, MUTED)
                x += col_w[c] + gap_col

        # feine Linie trennt „was du siehst“ (Bilder, Kennzahlen) von „was du tun kannst“ (Anleitung)
        y = self.py + self.ph + (FACTS + GAP_FOOT / 2) * s
        d.line((P(self.left), P(y), P(self.right), P(y)), fill=LINE, width=SS)

        # Fuß: drei Schritte links, Farbskala rechts
        legend_w = self._legend(img, d, P)
        steps = STEPS[self.nets]
        size, gap_in, gap_out = 23 * s, 12 * s, 40 * s

        def row_width(sz):
            disc = 30 * s * sz / (23 * s)
            return sum(width(t, "text", sz) for t in steps) + len(steps) * (disc + gap_in) + (len(steps) - 1) * gap_out

        while row_width(size) > self.right - self.left - legend_w - 56 * s and size > 9:
            size *= 0.97
        disc, x, cy = 30 * s * size / (23 * s), self.left, self.foot_y
        for i, t in enumerate(steps):
            d.ellipse((P(x), P(cy - disc / 2), P(x + disc), P(cy + disc / 2)), outline=MUTED,
                      width=max(int(1.5 * s * SS), 1))
            text(x + disc / 2, cy, str(i + 1), "semibold", size * 0.78, TEXT, anchor="mm")
            x += disc + gap_in
            text(x, cy + CAP * size / 2, t, "text", size, TEXT)
            x += width(t, "text", size) + gap_out

        # ganz unten, sehr leise: wer das gebaut hat (Bilder/s rechts kommen pro Bild)
        text(self.left, H - 14 * s, CREDIT, "text", 14 * s, FAINT)
        return cv2.cvtColor(np.asarray(img.resize((W, H), Image.LANCZOS)), cv2.COLOR_RGB2BGR)

    def _legend(self, img, d, P):
        """Farbskala „nah [hell … dunkel] fern“, rechtsbündig in der Fußzeile. Gibt die Breite zurück."""
        s, cy, size = self.s, self.foot_y, 21 * self.s
        near_w, far_w = width("nah", "medium", size), width("fern", "medium", size)
        bar_w, bar_h, gap = 240 * s, 10 * s, 14 * s
        x = self.right - (near_w + gap + bar_w + gap + far_w)
        f = font("medium", size * SS)
        d.text((P(x), P(cy)), "nah", font=f, fill=TEXT, anchor="lm")
        bx, by = x + near_w + gap, cy - bar_h / 2
        ramp = np.linspace(255, 0, max(P(bar_w), 2)).astype(np.uint8)[None].repeat(max(P(bar_h), 2), 0)
        colors = cv2.cvtColor(cv2.applyColorMap(ramp, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        box = (0, 0, ramp.shape[1] - 1, ramp.shape[0] - 1)
        mask = Image.new("L", (ramp.shape[1], ramp.shape[0]), 0)
        ImageDraw.Draw(mask).rounded_rectangle(box, radius=ramp.shape[0] // 2, fill=255)
        img.paste(Image.fromarray(colors), (P(bx), P(by)), mask)
        d.rounded_rectangle((P(bx), P(by), P(bx) + box[2], P(by) + box[3]), radius=ramp.shape[0] // 2,
                            outline=LINE, width=SS)
        d.text((P(bx + bar_w + gap), P(cy)), "fern", font=f, fill=TEXT, anchor="lm")
        return self.right - x

    # ------------------------------------------------ pro Bild
    def draw(self, images, thumb=None, ms=(), badge=None, fps=None):
        """images: ein BGR-Bild pro Panel in Panelgröße (oder None); thumb: Kamerabild in Größe von
        thumb_box; ms: Rechenzeit je Panel mit Zeitanzeige; badge: Zusatz unter der ersten Zeit
        (z. B. „4× schneller“); fps: Bilder pro Sekunde."""
        s, out = self.s, self.static.copy()
        for x, img in zip(self.px, images):
            if img is not None:
                paste_rounded(out, self.static, img, x, self.py, self.radius)
        for x, panel, tag in zip(self.px, self.panels, self.tags):
            self._name_tag(out, x, panel, tag)
        for i, (x, value) in enumerate(zip([x for x, p in zip(self.px, self.panels) if p.timed], ms)):
            self._time_tag(out, x, value, badge if i == 0 and badge else "pro Bild")
        if self.thumb and thumb is not None:
            self._camera(out, thumb)
        if fps is not None:
            write(out, f"{fps:.0f} Bilder/s", "text", 14 * s, self.right, self.H - 14 * s, FAINT, align="right")
        return out

    def _name_layout(self, panel):
        """Größen des Namensschilds (einmal berechnet): Schriftgrößen, Breite, Grundlinie."""
        s, pad, gap = self.s, 22 * self.s, 31 * self.s
        room = self.pw * (0.58 if panel.timed else 0.9)
        t_size = fit(panel.title, "semibold", 32 * s, room)
        u_size = fit(panel.subtitle, "text", 20 * s, room)
        w = int(max(width(panel.title, "semibold", t_size), width(panel.subtitle, "text", u_size)) + 2 * pad)
        h = int(GLASS_H * s)
        base = (h - (CAP * t_size + gap)) / 2 + CAP * t_size    # Textblock senkrecht mittig
        return dict(w=w, h=h, pad=pad, gap=gap, base=base, t_size=t_size, u_size=u_size)

    def _name_tag(self, out, px, panel, tag):
        """Namensschild oben links: wer ist das, woraus hat es gelernt?"""
        x, y = px + self.inset, self.py + self.inset
        g = glass(out, x, y, tag["w"], tag["h"], self.glass_r)
        write(g, panel.title, "semibold", tag["t_size"], tag["pad"], tag["base"], TEXT)
        write(g, panel.subtitle, "text", tag["u_size"], tag["pad"], tag["base"] + tag["gap"], ON_GLASS)
        place(out, g, x, y, self.glass_r)

    def _time_tag(self, out, px, value, second):
        """Rechenzeit oben rechts: große Zahl, darunter „pro Bild“ bzw. „4× schneller“."""
        s = self.s
        pad, n_size, u_size, l_size, gap = 22 * s, 64 * s, 26 * s, 19 * s, 27 * s
        number = f"{value:.0f}"
        nw = text_mask(number, "numbers", round(n_size, 1))[0].shape[1]
        uw = text_mask("ms", "medium", round(u_size, 1))[0].shape[1]
        lw = text_mask(second, "medium", round(l_size, 1))[0].shape[1]
        w, h = int(max(nw + 6 * s + uw, lw) + 2 * pad), int(GLASS_H * s)
        x, y = px + self.pw - self.inset - w, self.py + self.inset
        g = glass(out, x, y, w, h, self.glass_r)
        base = (h - (CAP * n_size + gap)) / 2 + CAP * n_size
        write(g, "ms", "medium", u_size, w - pad, base, ON_GLASS, align="right")
        write(g, number, "numbers", n_size, w - pad - uw - 6 * s, base, TEXT, align="right")
        write(g, second, "medium", l_size, w - pad, base + gap, ON_GLASS, align="right")
        place(out, g, x, y, self.glass_r)

    def _camera(self, out, thumb):
        """Kleines Kamerabild oben rechts mit pulsierendem Live-Punkt."""
        s = self.s
        x, y, w, h = self.thumb_box
        paste_rounded(out, self.static, thumb, x, y, int(THUMB_R * s))
        ph, dot, size = int(PILL_H * s), int(round(8 * s)), 15 * s
        pw = int(10 * s + dot + 7 * s + width("Live", "semibold", size) + 12 * s)
        gx, gy = x + int(PILL_INSET * s), y + h - ph - int(PILL_INSET * s)
        g = glass(out, gx, gy, pw, ph, ph // 2)
        pulse = 0.72 + 0.28 * math.sin(time.perf_counter() * 2 * math.pi / 1.6)   # sanftes Pulsieren
        blend(g, dot_mask(max(dot, 2)) * pulse, 10 * s, (ph - dot) / 2, LIVE)
        write(g, "Live", "semibold", size, 10 * s + dot + 7 * s, ph / 2 + CAP * size / 2, TEXT)
        place(out, g, gx, gy, ph // 2)


# ---------------------------------------------------------------- Tiefe -> Farbe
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

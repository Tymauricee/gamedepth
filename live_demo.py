"""Live-Demo für die KI-CON: Webcam-Bild -> Tiefenkarte in Echtzeit.

  python live_demo.py --checkpoints rhd.pt mix.pt gta.pt --da2

Auf dem Bildschirm nebeneinander zwei große Tiefenbilder: links das eigene Netz („Mein Netz, auf
Spieldaten trainiert“), rechts Depth Anything V2 Small als Vergleich („State of the Art“). Name und
Rechenzeit pro Bild stehen als Milchglas-Schilder auf den Bildern, oben rechts ist klein das Kamerabild
mit „Live“. Hell = nah, dunkel = fern. Besucher halten eine Hand vor den Körper (sie wird heller) und
dann neben der Hüfte weit nach hinten (dort irrt sich das eigene Netz oft, siehe Webcam-Test). Wie die
Anzeige aussieht, steht in gamedepth/display.py.

Tasten (im Demo-Fenster):
  1, 2, 3 …  eigenes Netz wechseln (Reihenfolge wie bei --checkpoints)
  d          Depth Anything ein/aus (ohne: Kamerabild groß neben dem eigenen Netz)
  k          Kamerabild ein/aus
  f          Vollbild ein/aus
  s          Bildschirmfoto speichern (demo_<Datum>_<Uhrzeit>.png)
  q / Esc    beenden (oder Fenster schließen)

Die Anzeige wird immer in der Größe des Fensters bzw. Bildschirms gezeichnet, dadurch wird nichts
verzerrt. Ganz unten rechts stehen klein die Bilder pro Sekunde: Sie werden meist von der Kamera
begrenzt, nicht von den Netzen (siehe camera_test.py).

--offline lädt Depth Anything nur aus dem Zwischenspeicher (vorher einmal mit Internet starten),
damit die Demo ohne Netz auf der KI-CON nicht hängt.
"""
import argparse
import os
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch

from gamedepth.data import IMAGENET_MEAN, IMAGENET_STD
from gamedepth.display import ASPECT, CAM_PANEL, Colorizer, Screen, own_panel, ref_panel
from gamedepth.model import DepthUNet


# ---------------------------------------------------------------- Modelle
def to_tensor(rgb):
    x = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1)[None].copy())


def crop_to_aspect(frame):
    """Mitte des Kamerabilds auf das Seitenverhältnis 5:4 zuschneiden (keine Verzerrung)."""
    h, w = frame.shape[:2]
    if w / h > ASPECT:
        nw = int(h * ASPECT)
        return frame[:, (w - nw) // 2:(w - nw) // 2 + nw]
    nh = int(w / ASPECT)
    return frame[(h - nh) // 2:(h - nh) // 2 + nh]


def load_own(path, device):
    model = DepthUNet(pretrained=False).to(device).eval()
    model.load_state_dict(torch.load(path, map_location=device)["model"])
    return model


def load_da2(model_id, device, offline):
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"  # nur Zwischenspeicher, kein Internet nötig
    from transformers import AutoModelForDepthEstimation
    return AutoModelForDepthEstimation.from_pretrained(model_id).to(device).eval()


def millions(model):
    """Größe eines Netzes für die Anzeige, z. B. „14 Mio.“ (14,4 Mio. Parameter)."""
    return f"{sum(p.numel() for p in model.parameters()) / 1e6:.0f} Mio."


# ---------------------------------------------------------------- Fenster
def window_size(win):
    """Größe der Bildfläche im Fenster (im Vollbild: Bildschirmgröße) oder None."""
    try:
        _, _, w, h = cv2.getWindowImageRect(win)
    except (cv2.error, AttributeError):
        return None
    return (w, h) if w >= 320 and h >= 200 else None


def canvas_size(size, full):
    """Gezeichnet wird in Fenstergröße, höchstens 1920 × 1200 (größer kostet nur Zeit, OpenCV vergrößert
    dann gleichmäßig). Ohne Angabe vom Fenster: 1920 × 1080 im Vollbild, sonst 1280 × 720."""
    if size is None:
        return (1920, 1080) if full else (1280, 720)
    w, h = size
    scale = min(1.0, 1920 / w, 1200 / h)
    return int(w * scale), int(h * scale)


def window_open(win):
    """False, sobald das Fenster mit dem X geschlossen wurde (sonst würde imshow es neu öffnen)."""
    try:
        return cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


# ---------------------------------------------------------------- Ablauf
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", nargs="*", default=[], help="eigene Netze, z. B. rhd.pt mix.pt gta.pt")
    ap.add_argument("--checkpoint", help="ein einzelnes eigenes Netz (wie früher)")
    ap.add_argument("--da2", action="store_true", help="Depth Anything V2 Small zum Vergleich daneben")
    ap.add_argument("--da2-model", default="depth-anything/Depth-Anything-V2-Small-hf")
    ap.add_argument("--da2-size", default="518x420", help="Eingabe Depth Anything, Breite x Höhe (Vielfache von 14)")
    ap.add_argument("--offline", action="store_true", help="Depth Anything nur aus dem Zwischenspeicher laden")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--cam-size", default="640x480", help="gewünschte Kameraauflösung (mehr bringt nichts, kostet Bilder/s)")
    ap.add_argument("--cam-fps", type=int, default=30, help="gewünschte Bilder/s der Kamera")
    ap.add_argument("--mjpg", action="store_true", help="Kamera im Format MJPG (oft nötig für 30 Bilder/s)")
    ap.add_argument("--backend", choices=["auto", "msmf", "dshow"], default="auto",
                    help="Kamera-Schnittstelle unter Windows (siehe camera_test.py)")
    ap.add_argument("--exposure", type=float, default=None,
                    help="feste Belichtung 2^x Sekunden, z. B. -5 (siehe camera_test.py --belichtung)")
    ap.add_argument("--width", type=int, default=320, help="Eingabebreite eigenes Netz (Vielfaches von 32)")
    ap.add_argument("--height", type=int, default=256, help="Eingabehöhe eigenes Netz (Vielfaches von 32)")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--da2-fp32", action="store_true", help="Depth Anything in 32 Bit rechnen (langsamer)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    gpu = f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else " (ohne Grafikkarte, langsam)"
    print(f"Gerät: {device}{gpu}", flush=True)

    paths = ([args.checkpoint] if args.checkpoint else []) + args.checkpoints
    nets = []  # (Panel-Beschriftung, Netz)
    for p in paths:
        if Path(p).exists():
            model = load_own(p, device)
            nets.append((own_panel(Path(p).stem, millions(model)), model))
            print(f"Geladen: {p} -> Taste {len(nets)}", flush=True)
        else:
            print(f"Übersprungen, Datei fehlt: {p}", flush=True)
    if not nets:
        raise SystemExit("Kein eigenes Netz gefunden. Beispiel: python live_demo.py --checkpoints rhd.pt --da2")
    da2 = ref = None
    if args.da2:
        try:
            da2 = load_da2(args.da2_model, device, args.offline)
            ref = ref_panel(millions(da2))
            print("Geladen: Depth Anything V2 Small -> Taste d", flush=True)
        except Exception as e:  # z. B. offline und noch nie heruntergeladen
            print(f"Depth Anything nicht geladen ({type(e).__name__}): {e}\n"
                  "Einmal mit Internet und ohne --offline starten, dann ist es gespeichert.", flush=True)
    da2_w, da2_h = (int(v) for v in args.da2_size.lower().split("x"))

    backend = {"auto": cv2.CAP_ANY, "msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW}[args.backend]
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        raise SystemExit("Keine Kamera gefunden. Mit --camera 1 eine andere probieren.")
    if args.mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cam_w, cam_h = (int(v) for v in args.cam_size.lower().split("x"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_h)
    cap.set(cv2.CAP_PROP_FPS, args.cam_fps)
    if args.exposure is not None:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        cap.set(cv2.CAP_PROP_EXPOSURE, args.exposure)
    print(f"Kamera: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}, "
          f"meldet {cap.get(cv2.CAP_PROP_FPS):.0f} Bilder/s (Schnittstelle {args.backend}"
          f"{', MJPG' if args.mjpg else ''})", flush=True)
    print("Tasten: 1/2/3 Netz · D Depth Anything · K Kamerabild · F Vollbild · S Bildschirmfoto · Q Ende",
          flush=True)

    win = "GameDepth Live-Demo"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    full = args.fullscreen
    if full:
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    else:
        cv2.resizeWindow(win, 1280, 720)

    active, show_da2, show_cam = 0, da2 is not None, True
    half = device == "cuda" and not args.da2_fp32  # 16-Bit-Zahlen: schneller auf der Grafikkarte
    screen, size, next_size_check = None, canvas_size(None, full), 0.0
    shown = ((), None, None)          # Zahlen auf dem Bildschirm, nur 2-mal pro Sekunde erneuert
    next_update = 0.0
    color_own, color_da2 = Colorizer(), Colorizer()
    # Zeiten als Median der letzten 30 Bilder; die ersten Bilder nach dem Start (Grafikkarte wärmt sich auf,
    # einmaliges Laden) zählen nicht mit, sonst wirken die Zahlen anfangs viel schlechter
    t_own, t_da2, t_frame = (deque(maxlen=30) for _ in range(3))
    frame_no, warmup = 0, 10
    last = time.perf_counter()
    with torch.no_grad():
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Kamera liefert kein Bild mehr.", flush=True)
                break
            now = time.perf_counter()
            if now >= next_size_check:  # Fenstergröße geändert (oder Vollbild)? Dann neu aufbauen
                size, next_size_check = canvas_size(window_size(win), full), now + 0.5
            with_da2 = show_da2 and da2 is not None
            panels = [nets[active][0], ref] if with_da2 else ([CAM_PANEL] if show_cam else []) + [nets[active][0]]
            thumb = with_da2 and show_cam
            if screen is None or (screen.W, screen.H) != size or screen.panels != panels or screen.thumb != thumb:
                screen = Screen(size, panels, thumb)
            panel_size = (screen.pw, screen.ph)

            frame = crop_to_aspect(cv2.flip(frame, 1))  # wie ein Spiegel
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_no += 1

            t = time.perf_counter()
            x = to_tensor(cv2.resize(rgb, (args.width, args.height), interpolation=cv2.INTER_AREA)).to(device)
            near = np.exp(-nets[active][1](x)[0, 0].float().cpu().numpy())  # 1/Tiefe: groß = nah
            if frame_no > warmup:
                t_own.append((time.perf_counter() - t) * 1000)
            images = [color_own(near, panel_size)]

            if with_da2:
                t = time.perf_counter()
                x = to_tensor(cv2.resize(rgb, (da2_w, da2_h), interpolation=cv2.INTER_AREA)).to(device)
                with torch.autocast("cuda", dtype=torch.float16, enabled=half):
                    disp = da2(pixel_values=x).predicted_depth[0].float().cpu().numpy()  # groß = nah
                if half and not np.isfinite(disp).all():
                    half = False
                    print("16 Bit liefert ungültige Werte, Depth Anything rechnet ab jetzt mit 32 Bit.", flush=True)
                    continue
                if frame_no > warmup:
                    t_da2.append((time.perf_counter() - t) * 1000)
                images.append(color_da2(disp, panel_size))
            elif show_cam:
                images.insert(0, cv2.resize(frame, panel_size, interpolation=cv2.INTER_AREA))
            small = None
            if thumb:
                x, y, w, h = screen.thumb_box
                small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)

            now = time.perf_counter()
            if frame_no > warmup:
                t_frame.append(now - last)
            last = now
            if now >= next_update:  # Zahlen nur 2-mal pro Sekunde erneuern, sonst sind sie kaum lesbar
                ms = [float(np.median(t_own))] if t_own else []
                if with_da2 and t_da2:
                    ms.append(float(np.median(t_da2)))
                badge = None
                if len(ms) == 2 and ms[0] > 0 and ms[1] / ms[0] >= 1.5:
                    badge = f"{ms[1] / ms[0]:.0f}× schneller"
                fps = 1 / max(float(np.median(t_frame)), 1e-6) if t_frame else None
                shown, next_update = (ms, badge, fps), now + 0.5
            ms, badge, fps = shown
            view = screen.draw(images, small, ms if len(ms) == len([p for p in panels if p.timed]) else (),
                               badge, fps)
            cv2.imshow(win, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or not window_open(win):
                break
            if ord("1") <= key < ord("1") + len(nets):
                active = key - ord("1")
                color_own, next_update = Colorizer(), 0.0
                t_own.clear()
            elif key in (ord("d"), ord("D")) and da2 is not None:
                show_da2 = not show_da2
                color_da2, next_update = Colorizer(), 0.0
                t_da2.clear()
                t_frame.clear()
            elif key in (ord("k"), ord("K")):
                show_cam = not show_cam
                t_frame.clear()
            elif key in (ord("f"), ord("F")):
                full = not full
                cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
                next_size_check = 0.0  # neue Fenstergröße sofort übernehmen
            elif key in (ord("s"), ord("S")):
                name = f"demo_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(name, view)
                print(f"Gespeichert: {name}", flush=True)
    if args.exposure is not None:  # Automatik wiederherstellen, manche Treiber merken sich die Einstellung
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.75)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

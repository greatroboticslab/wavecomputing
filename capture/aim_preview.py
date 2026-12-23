r"""Live picture of the side camera with the laser spot measured: for aiming, zooming and focusing. Takes no data.

    python -B aim_preview.py --laser 0                              camera only; COM3 is not opened
    python -B aim_preview.py --laser 1 --out C:\wave_pilot\aim      opens the board, laser still off: key 1 switches it on

Keys in the window:   1 2 4  switch to that laser      L  laser off / on      + / -  brighter / darker
                      A  brightness by itself (on at the start)      S  save a picture      Q, Esc or closing it: finish

One laser at a time, --flash seconds per key press. It goes off when the window closes and on every error. Clipped pixels are
painted red. The spot width is where the light has fallen to 13.5 % of its peak, with the camera's tone curve taken out.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

import serial.tools.list_ports as lp

from laser_board import BoardSilent, all_off, check_board, open_board

ap = argparse.ArgumentParser()
ap.add_argument("--laser", type=int, default=0, choices=[0, 1, 2, 4])
ap.add_argument("--out", default=r"C:\wave_pilot\aim")
ap.add_argument("--scale", default=r"C:\wave_pilot\camera_scale\exposure_scale.json")
ap.add_argument("--flash", type=float, default=5.0, help="seconds of light per key press")
ap.add_argument("--seconds", type=float, default=0, help="close the window by itself (for testing)")
a = ap.parse_args()

W, H, WIN = 1280, 800, "side camera"
STEPS = ["1. Printed page on the table. TABLE CLEAR? Press 1, 2, 4 in turn (5 s of light each) and mark each dot with a pen.",
         "2. No laser needed now: move the camera and turn the T-W ring until the three marks just fill the picture.",
         "3. Turn the infinity-N ring to the highest sharpness on the print.",
         "4. Page away, press 1: SPOT should be green (40 or more). Tighten the ring screws, press Q.   (Leave C-O at O.)"]
SILENT = "Laser board silent. Unplug its USB cable, wait 5 s, plug it in again; I reconnect by myself."
order, lut, rel = list(range(-13, 1)), np.arange(256, dtype=np.float32), {}
if os.path.isfile(a.scale):
    sc = json.load(open(a.scale))
    order = sc["darkest_first"]
    rel = {int(k): v for k, v in sc["relative_light"].items()}
    x, y = 2.0 ** np.array(sc["tone_curve"]["log2_light"]), np.array(sc["tone_curve"]["level"])
    ok = np.concatenate([[True], np.diff(y) > 0.2])
    lut = np.interp(np.arange(256), y[ok], x[ok]).astype(np.float32)


def text(img, s, y, col=(255, 255, 255), size=0.85, x=14):
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, col, 2, cv2.LINE_AA)


def lin(f, e):
    """grey levels -> light, on one scale for all exposures"""
    return lut[f] / rel.get(e, 1.0)


def spot(f, e, bg):
    d = lin(f, e) - (bg if bg is not None else 0)
    d = cv2.GaussianBlur((d - np.median(d)).astype(np.float32), (0, 0), 2.0)
    _, peak, _, (cx, cy) = cv2.minMaxLoc(d)
    if peak < 3 * max(1e-3, float(np.percentile(np.abs(d), 90))):
        return None
    lab = cv2.connectedComponentsWithStats((d >= 0.135 * peak).astype(np.uint8))
    k = lab[1][cy, cx]
    return cx, cy, 2 * float(np.sqrt(lab[2][k, cv2.CC_STAT_AREA] / np.pi))


cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
rc, now_ch, light_on, lit_since, bg, idx, auto = None, a.laser, False, 0.0, None, 0, True
last, seen, sharp_log, t0, t_log, t_ping, hold, note = None, {}, [], time.time(), 0.0, 0.0, 0, ""
down, gone, t_port = False, False, 0.0


def frame():
    ok, f = cap.read()
    if not ok:
        raise RuntimeError("camera returned no frame")
    return f[..., 1]


def board(what, *args):
    """one command to the board; if it has gone silent, say so and wait for a replug"""
    global light_on, note, down, gone
    if down:
        return False
    try:
        if getattr(rc, what)(*args):
            return True
    except Exception as exc:
        print(f"board error: {exc}", flush=True)
    print(f"the board went silent at '{what}'" + (f", {time.time() - lit_since:.1f} s after laser {now_ch} came on" if light_on else "") + "; waiting for a replug", flush=True)
    rc.disconnect()
    light_on, down, gone, note = False, True, False, SILENT
    return False


def revive(now):
    """the board was silent: once its cable has been unplugged and plugged in again, connect"""
    global rc, down, gone, t_port, note
    if not down or now - t_port < 1:
        return
    t_port = now
    if not any(p.device == "COM3" for p in lp.comports()):
        gone = True
    elif gone:
        time.sleep(1.5)
        try:
            rc = open_board(tries=1)
        except BoardSilent:
            return
        check_board(rc)
        down, gone, note = False, False, "The laser board is back; all lasers are off."
        print("the board is back", flush=True)


def laser(state):
    """background picture first, then the laser, so that the room light can be taken out of the spot"""
    global light_on, lit_since, bg, note
    if rc is None:
        return
    if state:
        note = ""
        for _ in range(4):
            bg = lin(frame(), order[idx])
        lit_since = time.time()
        if not board("set_channel", now_ch, True):
            return
        light_on = True
    elif board("set_channel", now_ch, False):
        light_on = False
    print(f"laser {now_ch} {'ON' if light_on else 'off'}", flush=True)


def set_exposure():
    cap.set(cv2.CAP_PROP_EXPOSURE, float(order[idx]))


confirmed = True
try:
    if not cap.isOpened() or not (-13 <= cap.get(cv2.CAP_PROP_EXPOSURE) <= 0) or cap.get(cv2.CAP_PROP_GAIN) < 16:
        raise RuntimeError("index 1 is not the Global Shutter Camera, or it did not open")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
    cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    cap.set(cv2.CAP_PROP_GAIN, 16)
    cap.set(cv2.CAP_PROP_EXPOSURE, float(order[idx]))
    for _ in range(4):
        frame()
    if a.laser:
        try:
            rc = open_board(tries=2)
            check_board(rc)
        except BoardSilent:
            from relay_controller import RelayController
            rc, down, note = RelayController("COM3"), True, SILENT
            print("the board is silent; waiting for a replug", flush=True)
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(WIN, 60, 5)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)
    print("window open, laser off; waiting for key 1", flush=True)
    while True:
        f = frame()
        now = time.time()
        clipped = int((f >= 250).sum())
        revive(now)
        if light_on and now - t_ping > 2:                            # is the board still there?
            t_ping = now
            board("ping")
        s = spot(f, order[idx], bg) if light_on else None
        core = f[H // 4:3 * H // 4, W // 4:3 * W // 4].astype(np.float32)
        sharp = float(cv2.Laplacian(cv2.GaussianBlur(core, (0, 0), 1.0), cv2.CV_32F).std() / max(core.mean(), 1.0) * 1000)
        sharp_log = [(t, v) for t, v in sharp_log if now - t < 20] + ([(now, sharp)] if not light_on else [])
        v = np.zeros((H + 150, W, 3), np.uint8)
        v[:H] = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
        v[:H][f >= 250] = (0, 0, 255)
        if s:
            cx, cy, w = s
            seen[now_ch] = (cx, cy, w, f.copy(), order[idx])
            x0, y0 = int(np.clip(cx - 40, 0, W - 80)), int(np.clip(cy - 40, 0, H - 80))
            v[H - 330:H - 10, W - 330:W - 10] = cv2.resize(v[y0:y0 + 80, x0:x0 + 80], (320, 320), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(v, (W - 330, H - 330), (W - 10, H - 10), (255, 255, 0), 2)
            cv2.circle(v, (cx, cy), int(w / 2) + 6, (255, 255, 0), 1)
            text(v, f"SPOT {w:.0f} px wide   {'OK' if w >= 40 else 'too small, zoom in (need 40)'}", 78, (0, 255, 0) if w >= 40 else (0, 200, 255), 1.0)
        elif light_on:
            text(v, "no spot found in the picture", 78, (0, 200, 255), 1.0)
        for ch, (cx, cy, *_r) in seen.items():
            if ch != now_ch or not light_on:
                cv2.drawMarker(v, (cx, cy), (255, 160, 0), cv2.MARKER_TILTED_CROSS, 18, 2)
                text(v, f"{ch}", min(cy + 8, H - 8), (255, 160, 0), 0.7, min(cx + 14, W - 24))
        text(v, f"laser {now_ch if light_on else 'OFF'}   exposure {order[idx]}   brightest {f.max()}   clipped {clipped} px", 36,
             (0, 80, 255) if light_on else (255, 255, 255))
        if not light_on:
            text(v, f"sharpness {sharp:.0f}   (best of the last 20 s: {max((q for _, q in sharp_log), default=0):.0f})", 78, (255, 255, 0), 1.0)
        if note:
            text(v, note, 120, (0, 200, 255), 0.8)
        for i, line in enumerate(STEPS):
            text(v, line, H + 30 + 34 * i, size=0.62)
        cv2.imshow(WIN, v)
        last = (f, s, sharp, clipped)
        if now - t_log > 5:
            t_log = now
            print(f"{now - t0:5.0f} s  laser {now_ch if light_on else 'off'}  exposure {order[idx]:+d}  brightest {f.max()}  median {np.median(f):.0f}  clipped {clipped}  "
                  f"spot {'%.0f px at %d,%d' % (s[2], s[0], s[1]) if s else '-'}  sharpness {sharp:.0f}", flush=True)
        if auto:
            hold -= 1
            step = -1 if clipped > 20 else 1 if f.max() < 110 else 0
            if hold <= 0 and step and 0 <= idx + step < len(order):
                idx += step
                set_exposure()
                hold = 5
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1 or (a.seconds and now - t0 > a.seconds):
            break
        if k in (ord("l"), ord("L")):
            laser(not light_on)
        elif k in (ord("1"), ord("2"), ord("4")) and rc is not None:
            if light_on:
                laser(False)
            now_ch = int(chr(k))
            laser(True)
        elif k in (ord("a"), ord("A")):
            auto = not auto
        elif k in (ord("+"), ord("="), ord("-"), ord("_")):
            auto = False
            idx = int(np.clip(idx + (1 if k in (ord("+"), ord("=")) else -1), 0, len(order) - 1))
            set_exposure()
        elif k in (ord("s"), ord("S")):
            os.makedirs(a.out, exist_ok=True)
            fn = os.path.join(a.out, time.strftime("aim_%H%M%S") + f"_ch{now_ch if light_on else 0}_e{order[idx]:+d}.png")
            cv2.imwrite(fn, f)
            print("saved", fn, flush=True)
        if light_on and now - lit_since > a.flash:
            laser(False)
except Exception as exc:
    print(f"stopped: {type(exc).__name__}: {exc}", flush=True)
    confirmed = False
finally:
    if rc is not None and not down:
        confirmed = all_off(rc) and confirmed
        rc.disconnect()
    elif down:
        confirmed = False
        print("the board was silent at the end; unplugging its USB cable switches the lasers off", flush=True)
    cap.release()
    cv2.destroyAllWindows()
os.makedirs(a.out, exist_ok=True)
stamp = time.strftime("%H%M%S")
if last is not None:
    cv2.imwrite(os.path.join(a.out, f"aim_{stamp}_last.png"), last[0])
    print(f"finished; sharpness {last[2]:.0f}")
for ch, (cx, cy, w, f, e) in sorted(seen.items()):
    cv2.imwrite(os.path.join(a.out, f"aim_{stamp}_laser{ch}_e{e:+d}.png"), f)
    print(f"laser {ch}: last seen {w:.0f} px wide at {cx},{cy} (exposure {e:+d})")
sys.exit(0 if confirmed else 1)

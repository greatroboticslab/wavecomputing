r"""Which f-number is the C-O ring at? The ring has no numbers, so the camera measures it. No laser; COM3 is not opened.

Room light on, plain surface in view, nothing moving. Turn the ring fully to O and press O: that is the lens's widest
opening, f/1.6 as printed. Then turn towards C: the window shows how much light is left and the f-number that means
(f = 1.6 x square root of the light ratio). At the zoomed-in end the widest opening may be a little smaller than f/1.6.

    python -B iris_gauge.py            Q finishes; the result goes to C:\wave_pilot\camera_scale\iris.json
    python -B iris_gauge.py go-on 16   starts from the f-number in iris.json (ring untouched since) and aims for f/16
"""
import json
import sys
import time

import cv2
import numpy as np

SCALE = r"C:\wave_pilot\camera_scale\exposure_scale.json"
OUT = r"C:\wave_pilot\camera_scale\iris.json"
secs = 0
GO_ON = len(sys.argv) > 2 and sys.argv[1] == "go-on"
AIM = float(sys.argv[2]) if len(sys.argv) > 2 else 7.0              # "open 16": start from fully open, aim for f/16
sc = json.load(open(SCALE))
rel = {int(k): v for k, v in sc["relative_light"].items()}
x, y = 2.0 ** np.array(sc["tone_curve"]["log2_light"]), np.array(sc["tone_curve"]["level"])
ok = np.concatenate([[True], np.diff(y) > 0.2])
x, y = x[ok], y[ok]
LADDER = [(-13, 16), (-12, 16), (-5, 16), (-9, 16), (-7, 16), (-2, 16), (-1, 16), (0, 16), (0, 32), (0, 64), (0, 128), (0, 255)]
WIN = "aperture gauge"


def text(img, s, yy, col=(255, 255, 255), size=0.9):
    cv2.putText(img, s, (14, yy), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, s, (14, yy), cv2.FONT_HERSHEY_SIMPLEX, size, col, 2, cv2.LINE_AA)


cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
i, hold, ref, light, t0, recent, t_log = 0, 4, None, None, time.time(), [], 0.0
try:
    if not cap.isOpened() or not (-13 <= cap.get(cv2.CAP_PROP_EXPOSURE) <= 0) or cap.get(cv2.CAP_PROP_GAIN) < 16:
        raise RuntimeError("index 1 is not the Global Shutter Camera, or it did not open")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 800)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
    cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    cap.set(cv2.CAP_PROP_EXPOSURE, float(LADDER[i][0]))
    cap.set(cv2.CAP_PROP_GAIN, float(LADDER[i][1]))
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(WIN, 60, 20)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)
    while True:
        good, f = cap.read()
        if not good:
            raise RuntimeError("camera returned no frame")
        g = f[..., 1]
        med = float(np.median(g))
        e, gain = LADDER[i]
        hold -= 1
        if hold <= 0:
            recent = (recent + [float(np.interp(med, y, x)) / (rel[e] * gain / 16)])[-5:]
            light = float(np.mean(recent))
            step = -1 if med > 185 else 1 if med < 70 else 0
            if step and 0 <= i + step < len(LADDER):
                i += step
                cap.set(cv2.CAP_PROP_EXPOSURE, float(LADDER[i][0]))
                cap.set(cv2.CAP_PROP_GAIN, float(LADDER[i][1]))
                hold = 4
        if GO_ON and ref is None and len(recent) == 5 and 70 <= med <= 185:
            ref = light * json.load(open(OUT))["light_ratio_open_to_now"]
            print(f"starting from the last measured aperture; fully open would be {ref:.3f}", flush=True)
        v = f.copy()
        if ref is None and GO_ON:
            text(v, "measuring... leave the ring alone for a moment", 44, (0, 255, 255), 1.0)
        elif ref is None:
            text(v, "Turn the C-O ring fully to O (open), then press the letter O.", 44, (0, 255, 255), 1.0)
        elif light:
            r = max(ref / max(light, 1e-6), 1.0)
            n = 1.6 * r ** 0.5
            text(v, f"APERTURE about f/{n:.1f}     light is 1/{r:.0f} of fully open", 50, (0, 255, 0) if AIM * 0.85 <= n <= AIM * 1.15 else (0, 200, 255), 1.2)
            text(v, f"Turn the C-O ring towards C until this is green (about f/{AIM:.0f}). Tighten its screw, then press Q.", 92, size=0.8)
        if i == len(LADDER) - 1 and med < 20:
            text(v, "TOO DARK TO MEASURE: switch the room light on, and turn the C-O ring away from C.", 150, (0, 80, 255), 0.85)
        if time.time() - t_log > 5:
            t_log = time.time()
            print(f"exposure {e:+d} gain {gain}: level {med:.0f}, light {light if light is None else round(light, 4)}", flush=True)
        cv2.imshow(WIN, v)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("o"), ord("O"), ord("0")) and light:
            ref = light
            print(f"fully open: light {ref:.3f}", flush=True)
        if k in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1 or (secs and time.time() - t0 > secs):
            break
finally:
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_GAIN, 16.0)
        cap.set(cv2.CAP_PROP_EXPOSURE, -13.0)
    cap.release()
    cv2.destroyAllWindows()
if ref and light:
    r = max(ref / light, 1.0)
    json.dump({"light_ratio_open_to_now": round(r, 2), "f_number_about": round(1.6 * r ** 0.5, 1), "widest_opening_printed": 1.6,
               "measured": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(OUT, "w"), indent=1)
    print(f"aperture about f/{1.6 * r ** 0.5:.1f} (light 1/{r:.1f} of fully open)")
else:
    print(f"closed without setting the fully-open reference (light now {light})")

r"""Measure the side camera's TRUE exposure steps and its tone curve. No laser, no COM3, no Kinect.

Why. The Global Shutter Camera (ELP-USBGS800P03-MFV, 1280x800 YUY2) takes and holds a fixed exposure, but its exposure
numbers are not log2 of seconds as DirectShow says: -6 is darker than -7. The analysis needs the real light ratio
between the exposures of a bracket. The sensor's gain is a plain multiplier (16 = 1x, 32 = 2x, 64 = 4x), so a ladder of
gains at every exposure gives the tone curve and the light ratios together:

    level = f( light x true_exposure(e) x gain / 16 )      one curve f for everything

Needs steady room light and a plain, still surface in view for about 45 s.

    python -B exposure_scale.py <out folder>
"""
import csv
import datetime
import json
import os
import random
import sys
import time

import cv2
import numpy as np
from scipy.optimize import least_squares

OUT = sys.argv[1]
W, H = 1280, 800
EXPS = list(range(-13, 1))
COMBOS = [(e, g) for e in EXPS for g in (16, 32, 64, 128)] + [(-13, g) for g in (20, 25, 40, 50, 80, 101, 160, 203, 255)]
XS = [(.05, .14), (.25, .33), (.42, .50), (.55, .63), (.72, .78), (.89, .97)]


def patches(f):
    return [float(f[int(.35 * H):int(.65 * H), int(a * W):int(b * W)].mean()) for a, b in XS]


def grab(cap, drop, keep):
    for _ in range(drop):
        cap.read()
    out = []
    for _ in range(keep):
        ok, f = cap.read()
        if not ok:
            raise RuntimeError("no frame")
        out.append(patches(f[..., 1]))
    return np.mean(out, axis=0)


cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
if not cap.isOpened() or not (-13 <= cap.get(cv2.CAP_PROP_EXPOSURE) <= 0) or cap.get(cv2.CAP_PROP_GAIN) < 16:
    cap.release()
    raise SystemExit("index 1 is not the Global Shutter Camera, or it did not open; stopped")
cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
cap.set(cv2.CAP_PROP_AUTO_WB, 0)
four = (int(cap.get(cv2.CAP_PROP_FOURCC)) & 0xFFFFFFFF).to_bytes(4, "little").decode("latin1")
t0 = time.time()
rows, refs = [], []
order = COMBOS[:]
random.Random(2).shuffle(order)
try:
    for i, (e, g) in enumerate(order):
        if i % 22 == 0:                                     # the same setting again and again: is the room light steady?
            cap.set(cv2.CAP_PROP_GAIN, 16.0)
            cap.set(cv2.CAP_PROP_EXPOSURE, -7.0)
            refs.append(grab(cap, 4, 2))
        cap.set(cv2.CAP_PROP_GAIN, float(g))
        cap.set(cv2.CAP_PROP_EXPOSURE, float(e))
        if cap.get(cv2.CAP_PROP_GAIN) != g or cap.get(cv2.CAP_PROP_EXPOSURE) != e:
            raise RuntimeError(f"the camera did not take exposure {e}, gain {g}")
        rows.append((e, g, *grab(cap, 4, 2)))
finally:
    cap.set(cv2.CAP_PROP_GAIN, 16.0)
    cap.set(cv2.CAP_PROP_EXPOSURE, -13.0)
    cap.release()
refs = np.array(refs)
print(f"{four} {W}x{H}, {len(rows)} settings in {time.time() - t0:.0f} s; "
      f"repeat of (-7, gain 16) moved by at most {np.ptp(refs, axis=0).max():.1f} levels")

if np.ptp(refs, axis=0).max() > 4:
    print("THE LIGHT ON THE SURFACE CHANGED DURING THE MEASUREMENT. Nothing saved; run it again with steady light.")
    sys.exit(1)

# one tone curve + one number per exposure + one per patch; exposures that are clipped at every gain cannot be measured
R = np.array(rows)
usable = [e for e in EXPS if int(((R[R[:, 0] == e, 2:] > 1.5) & (R[R[:, 0] == e, 2:] < 248)).sum()) >= 4]
too_bright = [e for e in EXPS if e not in usable]
EXPS = usable
R = R[np.isin(R[:, 0], EXPS)]
E, G, L = R[:, 0].astype(int), R[:, 1], R[:, 2:]
knots = np.arange(-4.0, 9.01, 0.5)
u_guess = np.log2(np.array([.67, 1, 2, 4, 8, 16, 32, 64, 128]) / 4.07)
l_guess = np.array([0, 4.1, 16.5, 39.3, 76.7, 132.5, 194.5, 250, 255.0])
a0 = np.array([np.interp(np.median(L[(E == e) & (G == 16), 0]), l_guess, u_guess) for e in EXPS])
a0 -= a0[0]
b0 = np.array([np.interp(L[(E == -13) & (G == 32), p][0], l_guess, u_guess) - np.interp(L[(E == -13) & (G == 32), 0][0], l_guess, u_guess)
               for p in range(L.shape[1])])
f0 = np.interp(knots, u_guess, l_guess)
ei = np.array([EXPS.index(e) for e in E])
use = (L > 1.5) & (L < 248)


def unpack(v):
    a = np.concatenate([[0.0], v[:len(EXPS) - 1]])
    b = np.concatenate([[0.0], v[len(EXPS) - 1:len(EXPS) + L.shape[1] - 2]])
    d = v[len(EXPS) + L.shape[1] - 2:]
    return a, b, np.cumsum(d) - 40.0


def light(a, b):
    return a[ei][:, None] + np.log2(G / 16)[:, None] + b[None, :]


def resid(v):
    a, b, f = unpack(v)
    r = np.where(use, np.interp(light(a, b), knots, f) - L, 0.0)
    return np.concatenate([r.ravel(), 0.05 * np.diff(f, 2)])


d0 = np.maximum(np.diff(np.concatenate([[-40.0], f0])), 1e-3)
v0 = np.concatenate([a0[1:], b0[1:], d0])
nab = len(v0) - len(d0)
fit = least_squares(resid, v0, bounds=(np.concatenate([np.full(nab, -12.0), np.zeros(len(d0))]), np.full(len(v0), 300.0)), x_scale="jac")
a, b, f = unpack(fit.x)
rr = (np.interp(light(a, b), knots, f) - L)[use]
seen = {e: int(use[E == e].sum()) for e in EXPS}
rel = 2.0 ** (a - a.min())
print(f"one fixed curve explains all {use.sum()} readings to {rr.std():.2f} levels rms, worst {np.abs(rr).max():.1f}\n")
print("true light of each exposure number, darkest first (gain 16):")
order_e = [EXPS[i] for i in np.argsort(a)]
for i in np.argsort(a):
    print(f"   {EXPS[i]:+3d}   {rel[i]:7.2f} x     level here {np.median(L[(E == EXPS[i]) & (G == 16), 0]):5.1f}   ({seen[EXPS[i]]} readings)")
if too_bright:
    print(f"   too bright to measure in this light (clipped even at the lowest gain): {too_bright}")
if rr.std() > 2.5:
    print("THE READINGS DO NOT FIT ONE FIXED CURVE. Nothing saved.")
    sys.exit(1)
os.makedirs(OUT, exist_ok=True)
keep = (knots >= light(a, b)[use].min() - 0.5) & (knots <= light(a, b)[use].max() + 0.5)
json.dump({"camera": "ELP-USBGS800P03-MFV (Global Shutter Camera, USB 32E4:9281)", "mode": f"{four} {W}x{H}", "gain": 16,
           "measured": datetime.datetime.now().isoformat(timespec="seconds"),
           "meaning": "relative_light[e] is the true light collected at exposure number e, relative to the darkest one; "
                      "assumes the sensor gain is linear (16 = 1x)",
           "brighter_than_all_these_not_measured": too_bright,
           "relative_light": {str(e): round(float(rel[i]), 3) for i, e in enumerate(EXPS)}, "darkest_first": order_e,
           "tone_curve": {"log2_light": [round(float(k), 2) for k in knots[keep]], "level": [round(float(x), 2) for x in np.clip(f[keep], 0, 255)]},
           "fit_rms_levels": round(float(rr.std()), 3), "fit_worst_levels": round(float(np.abs(rr).max()), 2)},
          open(os.path.join(OUT, "exposure_scale.json"), "w"), indent=1)
with open(os.path.join(OUT, "exposure_scale_readings.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["exposure", "gain"] + [f"patch{i + 1}_level" for i in range(L.shape[1])])
    w.writerows([[int(r[0]), int(r[1])] + [round(float(x), 2) for x in r[2:]] for r in sorted(rows)])
print("\ntone curve (light -> level): " + ", ".join(f"{2 ** k:.2f}->{max(0, x):.0f}" for k, x in zip(knots[keep][::2], f[keep][::2])))

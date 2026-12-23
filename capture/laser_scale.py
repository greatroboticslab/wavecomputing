r"""Final light scale of the camera's exposures, from the laser photos themselves (exposure check + format check).

The same still spot was photographed at many exposures, in the normal format (YUY2) and in the compressed one (MJPG, written
here as exposure - 100: -113 is MJPG at -13). Every pixel in range at two or more exposures compares them. Writes the result
into C:\wave_pilot\camera_scale\exposure_scale.json; the room-light version is kept as exposure_scale_roomlight.json.
"""
import glob
import json
import os
import shutil

import cv2
import numpy as np

P = "C:/wave_pilot/camera_scale/exposure_scale.json"
ROOM = P.replace(".json", "_roomlight.json")
if not os.path.exists(ROOM):
    shutil.copy2(P, ROOM)
sc = json.load(open(ROOM))
rel = {int(k): v for k, v in sc["relative_light"].items()}
x, y = 2.0 ** np.array(sc["tone_curve"]["log2_light"]), np.array(sc["tone_curve"]["level"])
ok = np.concatenate([[True], np.diff(y) > 0.2])
lut = np.interp(np.arange(256), y[ok], x[ok])
sets = {}
for s in ("white_table", "bare_metal"):
    for c in (1, 2, 4):
        sets[f"check {s} laser {c}"] = {e: cv2.imread(f"C:/wave_pilot/check/{s}/check_ch{c}_e{e:+d}.png", 0) for e in (-13, -12, -5, -9, -7, -2, -1, 0)}
for c in (1, 2, 4):
    d = {}
    for four, off in (("YUY2", 0), ("MJPG", -100)):
        for p in glob.glob(f"C:/wave_pilot/check/formats/laser{c}_{four}_e*_g16_f1.png"):
            d[off + int(os.path.basename(p).split("_e")[1].split("_")[0])] = cv2.imread(p, 0)
    sets[f"formats white_table laser {c}"] = d
logs = {}
for name, fr in sets.items():
    es = sorted(fr)
    L = np.stack([fr[e] for e in es]).reshape(len(es), -1)
    good = (L >= 20) & (L <= 225)
    pix = good.sum(0) >= 2
    L, good = L[:, pix], good[:, pix]
    X = np.where(good, np.log(lut[L]), np.nan)
    k = np.array([np.log(rel.get(e, 0.3 if e < -100 else 20.0)) for e in es])
    for _ in range(200):
        q = np.nanmean(X - k[:, None], 0)
        new = np.nanmedian(X - q[None], 1)
        new -= new[es.index(-13)]
        if np.abs(new - k).max() < 1e-4:
            break
        k = new
    for e, v, n in zip(es, k, good.sum(1)):
        if n > 100:
            logs.setdefault(e, []).append(v)
out = {e: (float(np.exp(np.mean(v))), float(np.std(v)), len(v)) for e, v in logs.items()}
print("exposure      light      spread between spots   (room-light value)")
for e, (m, sd, n) in sorted(out.items(), key=lambda t: t[1][0]):
    print(f"  {'MJPG ' + format(e + 100, '+d') if e < -100 else 'YUY2 ' + format(e, '+d'):9s} {m:7.3f} x    +-{100 * sd:3.0f} %  ({n} spots)     {rel.get(e, float('nan')):.2f}")
sc["relative_light_room_light"] = sc["relative_light"]
rel.update({e: m for e, (m, _, _) in out.items()})
sc["relative_light"] = {str(e): round(v, 4) for e, v in sorted(rel.items(), key=lambda t: t[1])}
sc["relative_light_spread"] = {str(e): round(sd, 3) for e, (_, sd, _) in out.items()}
sc["darkest_first"] = [e for e, _ in sorted(rel.items(), key=lambda t: t[1]) if e > -100]
sc["brighter_than_all_these_not_measured"] = []
sc["meaning"] = ("relative_light[e] is the true light collected at exposure number e, relative to exposure -13 of the uncompressed format (YUY2). "
                 "Keys below -100 are the compressed format (MJPG) at e + 100. Measured on the laser spots; exposures not used there keep the room-light value. "
                 "Assumes the sensor gain is linear (16 = 1x) for the tone curve.")
json.dump(sc, open(P, "w"), indent=1)
print("written")

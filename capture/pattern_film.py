r"""Films of the speckle pattern: one laser stays on, many photos of each piece in a steady rhythm.

Why. A pattern that changes from photo to photo can mean that something moves inside the piece (fruit does that), or that
the laser's wavelength moves (our lasers do that, E13). The capture script switches each laser on anew for every
setting, which is the worst case for the second. Here one laser stays on for the whole series, and a dead white block is
filmed before, between and after the fruit. What the block shows is the laser's part.

NOT YET USED AT THE RIG (written 22 December 2026, tested with a simulated camera only). It uses the camera and laser
functions of wave_pilot_capture.py, which were. Copy it into the same folder as that script and laser_board.py.

    C:\KinectEnv\Scripts\python.exe pattern_film.py film --channel 2 --exposure=0 --out C:\wave_pilot\films --lens "..."
    C:\KinectEnv\Scripts\python.exe pattern_film.py look C:\wave_pilot\films\series_20270115-101500

  film   asks for the white block, switches the laser on, waits until it is warm (--warm, 5 minutes), films the block, then
         asks for one piece after the other. A piece whose name starts with "block" is the block again. An empty name ends the
         series. After each film it prints how much the pattern changed. Put a CARD IN THE BEAM before you reach in.
  look   the same numbers again from the saved photos
  selftest   three simulated films with a known answer (no hardware)

What it prints: 1 - match with the first photo, after 0.25 s, 1 s, 4 s and at the end, by distance from the beam. 0.00 means
the pattern stands still. RULE FOR THE BLOCK: at 2 to 3 mm it must stay below 0.10 to the end of the film. If it does not,
the laser still moves: wait five more minutes, or take the other red laser. Films of fruit count only between two films
of the block that pass.

Every exit switches all lasers off, Ctrl+C included. Only if the program is killed or the window is closed by force can the
laser stay on (the board has no time limit for the small lasers): then run  python -B laser_board.py off  or pull its USB
cable. --simulate runs everything with a fake camera and laser board.
"""
import argparse
import datetime
import glob
import json
import os
import sys
import time

import numpy as np

VERSION = "2026-12-22"
ZONES = ((1, 2), (2, 3), (3, 5))                                      # mm from the beam
LAGS = (0.25, 1.0, 4.0)                                                 # s; the last photo is added
BLOCK_LIMIT = 0.10
SIGMA = 12.0                                                            # px, width of the neighbourhood (E13)
USABLE = (0.35, 13.0)                                                   # light of the neighbourhood, of 16
# grey level to light, side camera, uncompressed format at gain 16 (camera_scale/tone_curve_full.json)
LIGHT = (0.157, 0.255, 0.318, 0.384, 0.511, 0.568, 0.636, 0.707, 1.0, 1.414, 2.0, 2.828, 4.0, 5.657, 8.0, 11.314, 16.0)
LEVEL = (0.0, 4.1, 6.8, 9.0, 16.5, 18.6, 22.1, 24.4, 38.5, 54.4, 75.5, 101.8, 131.2, 164.0, 196.2, 229.6, 255.0)
TABLE = np.interp(np.arange(256), LEVEL, LIGHT)
TABLE[0] = 0.0


# ---------------------------------------------------------------------------------------------------------------------
# how much the pattern changed (numpy only, so that it runs at the rig)


def blur(img, sigma):
    """three passes of a moving average, close to a Gaussian of this width"""
    n = int(round(np.sqrt(4 * sigma ** 2 + 1))) | 1
    for _ in range(3):
        for ax in (0, 1):
            p = np.concatenate([np.repeat(img.take([0], ax), n // 2 + 1, ax), img, np.repeat(img.take([-1], ax), n // 2, ax)], ax)
            c = np.cumsum(p, ax, dtype=np.float64)
            k = img.shape[ax]
            img = (c.take(range(n, n + k), ax) - c.take(range(k), ax)) / n
    return img


def centre(light):
    """middle of the bright spot: light-weighted, over the pixels above half of the smoothed maximum"""
    s = blur(light, 6.0)
    y, x = np.nonzero(s >= 0.5 * s.max())
    w = s[y, x]
    return float((w * x).sum() / w.sum()), float((w * y).sum() / w.sum())


def pattern(light, r):
    """light / neighbourhood mean - 1, with the round shape of the spot divided out first (E13), and the neighbourhood mean"""
    k = (r / 3.0).astype(int)
    p = np.bincount(k.ravel(), light.ravel()) / np.maximum(np.bincount(k.ravel()), 1)
    x = (np.arange(len(p)) + 0.5) * 3.0
    ok = p > 0
    shape = np.exp(np.interp(r, x[ok], np.log(p[ok])))
    q = light / shape
    b = np.maximum(blur(q, SIGMA), 1e-6)
    return q / b - 1, b * shape


def corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    d = np.sqrt((a * a).mean() * (b * b).mean())
    return float((a * b).mean() / d) if d > 0 else float("nan")


def change(grey, times, px_per_mm):
    """1 - match of every photo with the first one, by distance from the beam. grey: photos as 8-bit levels"""
    first = TABLE[grey[0]]
    cx, cy = centre(np.mean([TABLE[g] for g in grey[:: max(1, len(grey) // 5)]], 0))
    reach = int(np.ceil((ZONES[-1][1] + 1) * px_per_mm + 3 * SIGMA))
    y0, x0 = max(0, int(cy) - reach), max(0, int(cx) - reach)
    cut = (slice(y0, int(cy) + reach + 1), slice(x0, int(cx) + reach + 1))
    yy, xx = np.indices(first[cut].shape)
    r = np.hypot(xx + x0 - cx, yy + y0 - cy)
    p0, m0 = pattern(first[cut], r)
    zones = []
    for lo, hi in ZONES:
        z = (r >= lo * px_per_mm) & (r < hi * px_per_mm) & (m0 >= USABLE[0]) & (m0 <= USABLE[1])
        zones.append(z if z.sum() >= 400 else None)
    out = [[None if z is None else 0.0 for z in zones]]
    for g in grey[1:]:
        p, _ = pattern(TABLE[g[cut]], r)
        out.append([None if z is None else 1 - corr(p0[z], p[z]) for z in zones])
    return {"centre_px": [cx, cy], "zones_mm": ZONES, "seconds": [float(t - times[0]) for t in times], "change": out}


def report(name, c):
    """one line per film; returns the change at 2 to 3 mm at the end"""
    t = np.array(c["seconds"])
    pick = [int(np.argmin(np.abs(t - s))) for s in LAGS if s < t[-1]] + [len(t) - 1]
    f = lambda v: " -- " if v is None else "%.2f" % v                # -- = too dark or too bright there for this exposure
    print("   %-28s " % name + "   ".join("after %.1f s: %s" % (t[i], " ".join(f(v) for v in c["change"][i])) for i in pick)
          + "   (at " + ", ".join("%g to %g" % z for z in ZONES) + " mm)", flush=True)
    return c["change"][-1][1]


def verdict(name, end):
    if not name.lower().startswith("block"):
        return None
    if end is None:
        print("   NO NUMBER for the block at 2 to 3 mm: it is too dark or too bright there. Change --exposure.", flush=True)
        return False
    ok = end < BLOCK_LIMIT
    print("   the block's pattern %s (%.2f at 2 to 3 mm, limit %.2f)" % (
        "STANDS STILL: the laser is steady, films of fruit count" if ok else "MOVES: the laser is not steady. Wait five more minutes or take the other red laser",
        end, BLOCK_LIMIT), flush=True)
    return ok


# ---------------------------------------------------------------------------------------------------------------------
# simulated camera: a glowing spot with a grainy pattern that is renewed little by little


class SpeckleCamera:
    """the light field of the pattern loses its memory with a time constant: `laser` seconds on every piece while the laser is
    cold, `own` seconds in addition on a piece that lives. Match of two photos t apart: exp(-2 t / tau)"""

    def __init__(self, size=(480, 640), px_per_mm=29.5, frame_s=0.125, laser=1e9, own=1e9, seed=0):
        self.rng, self.frame_s, self.laser, self.own = np.random.default_rng(seed), frame_s, laser, own
        yy, xx = np.indices(size)
        r = np.hypot(xx - size[1] / 2 - 7, yy - size[0] / 2 + 5) / px_per_mm
        self.mean = 60 * np.exp(-2 * (r / 0.5) ** 2) + 4.0 * np.exp(-r / 1.6)
        f2 = np.fft.fftfreq(size[0])[:, None] ** 2 + np.fft.fftfreq(size[1])[None] ** 2
        self.keep = np.exp(-2 * (np.pi * 1.8) ** 2 * f2)                 # grains about 4 px wide
        self.field, self.t, self.relay, self.e = self.fresh(), 0.0, None, 0
        self.cap = self

    def fresh(self):
        n = self.rng.standard_normal(self.mean.shape) + 1j * self.rng.standard_normal(self.mean.shape)
        g = np.fft.ifft2(np.fft.fft2(n) * self.keep)
        return g / np.sqrt((np.abs(g) ** 2).mean())

    def set_exposure(self, e, gain=None):
        return {"asked": e, "accepted": True, "reported_exposure": e, "fourcc": "YUY2", "width": self.mean.shape[1], "height": self.mean.shape[0]}

    def read(self):
        self.t += self.frame_s
        a = np.exp(-self.frame_s * (1 / self.laser + 1 / self.own))
        if a < 1 - 1e-9:
            self.field = a * self.field + np.sqrt(1 - a * a) * self.fresh()
        light = self.mean * np.abs(self.field) ** 2 if self.relay and self.relay.on else 0 * self.mean
        light = np.maximum(light + self.rng.normal(0, 0.01, light.shape), 0)
        level = np.interp(light, LIGHT, LEVEL)
        return True, np.clip(np.rint(level), 0, 255).astype(np.uint8)[..., None].repeat(3, 2)

    def release(self):
        pass


# ---------------------------------------------------------------------------------------------------------------------


def film(cam, photos, every, clock, flush=1.0):
    """photos in a steady rhythm. The camera is read without a pause, so that no old picture waits in its buffer"""
    t0 = clock()
    while clock() - t0 < flush:
        cam.cap.read()
    out, times = [], []
    while len(out) < photos:
        ok, f = cam.cap.read()
        t = clock()
        if not ok:
            raise RuntimeError("the camera returned no picture")
        if not times or t >= times[0] + len(out) * every - 1e-6:
            out.append(f[..., 2].copy())                                    # the camera is black and white: the three planes are equal
            times.append(t)
    return np.array(out), times


def cmd_film(a):
    import wave_pilot_capture as w
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = os.path.join(a.out, "series_" + stamp)
    os.makedirs(folder, exist_ok=True)
    names = [v.strip() for v in a.pieces.split(",")] if a.pieces else None
    say = lambda text: None if a.simulate else input(text)
    if a.simulate:
        rc, cam = w.FakeRelay(a.port), SpeckleCamera(px_per_mm=a.px_per_mm)
        cam.relay, clock = rc, lambda: cam.t
    else:
        rc, cam = w.open_both(argparse.Namespace(simulate=False, repo=a.repo, port=a.port, cam=a.cam, cam_size=a.cam_size, gain=a.gain))
        clock = time.time
    meta = {"script_version": VERSION, "started": stamp, "laser": a.channel, "warm_s": a.warm, "card_during_warm_up": a.card, "lens": a.lens, "notes": a.notes, "gain_asked": a.gain,
            "px_per_mm": a.px_per_mm, "every_s": a.every, "simulated": bool(a.simulate), "films": []}

    def save():
        with open(os.path.join(folder, "film.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=1)

    try:
        meta["camera"] = cam.set_exposure(a.exposure)
        dark, _ = film(cam, 2, 0.1, clock)
        meta["dark_level"] = float(dark.mean())
        if meta["dark_level"] > 2:
            print("WARNING: the room is not dark (level %.0f without a laser)" % meta["dark_level"])
        say("Put the WHITE BLOCK under laser %d (lasers are still off), then press Enter. The laser comes on and STAYS on ... " % a.channel)
        if not rc.set_channel(a.channel, True):
            raise RuntimeError("laser %d did not switch on" % a.channel)
        on = said = clock()
        print("laser %d is on and warms up for %.0f s" % (a.channel, a.warm), flush=True)
        while clock() - on < a.warm:
            cam.cap.read()
            if clock() - said >= 30:
                said = clock()
                print("   %.0f s left" % (a.warm - (said - on)), flush=True)
        if a.card:
            print("\nTAKE THE CARD AWAY NOW. The film starts by itself when the spot appears.", flush=True)
            while True:
                ok, f = cam.cap.read()
                if not ok:
                    raise RuntimeError("the camera returned no picture")
                if f.max() > 60:
                    break
        print("\n1 - match with the first photo:")
        name, k = "block", 0
        while name:
            if a.simulate:
                cam.own = 1e9 if name.startswith("block") else 5.0            # a simulated fruit is alive
            grey, times = film(cam, a.photos, a.every, clock, 0.0 if a.card and not meta["films"] else 1.0)
            sub = "%02d_%s" % (len(meta["films"]) + 1, name.replace(" ", "-"))
            os.makedirs(os.path.join(folder, sub), exist_ok=True)
            for i, g in enumerate(grey):
                w.save_png(os.path.join(folder, sub, "f%03d.png" % (i + 1)), g[..., None].repeat(3, 2), a.simulate)
            c = change(grey, times, a.px_per_mm)
            end = report(name, c)
            ok = verdict(name, end)
            top = int((grey[0] >= 250).sum())
            meta["films"].append({"name": name, "folder": sub, "seconds_after_switch_on": times[0] - on, "photos": len(grey), "clipped_px": top, "block_ok": ok, **c})
            save()
            k += 1
            if names is None:
                name = input("\nCARD IN THE BEAM, change the piece, card out.\nName of the piece (block = the white block again; empty = finished): ").strip()
            else:
                name = names[k - 1] if k <= len(names) else ""
                if name:
                    say("\nCARD IN THE BEAM, put '%s' in place, card out, then press Enter ... " % name)
        if not meta["films"][-1]["name"].lower().startswith("block"):
            print("NOTE: the series does not end with the block, so the last pieces have no check after them.")
    finally:
        meta["lasers_off_confirmed"] = w.shut_down(rc, cam)
        save()
    print("saved in", folder)
    return 0


def cmd_look(a):
    from PIL import Image
    with open(os.path.join(a.folder, "film.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    print("laser %d, warmed up for %.0f s; 1 - match with the first photo:" % (meta["laser"], meta["warm_s"]))
    for m in meta["films"]:
        grey = np.array([np.asarray(Image.open(f).convert("RGB"))[..., 2] for f in sorted(glob.glob(os.path.join(a.folder, m["folder"], "f*.png")))])
        c = change(grey, m["seconds"], meta["px_per_mm"])
        verdict(m["name"], report(m["name"], c))
    return 0


def cmd_selftest(a):
    worst = 0.0
    for what, laser, own in (("nothing moves", 1e9, 1e9), ("the laser moves, 40 s", 40.0, 1e9), ("the piece moves, 6 s, and the laser, 40 s", 40.0, 6.0)):
        cam = SpeckleCamera(laser=laser, own=own, seed=3)
        cam.relay = argparse.Namespace(on={2})
        grey, times = film(cam, 41, 0.25, lambda: cam.t)
        c = change(grey, times, 29.5)
        t = np.array(c["seconds"])
        want = 1 - np.exp(-2 * t * (1 / laser + 1 / own))
        got = np.array(c["change"], float)
        off = np.abs(got - want[:, None]).max(0)
        worst = max(worst, float(off.max()))
        report(what, c)
        print("      should be: " + "  ".join("%.2f" % want[int(np.argmin(np.abs(t - s)))] for s in LAGS + (t[-1],)) + "; largest error by distance: " + " ".join("%.2f" % v for v in off))
    print("largest error anywhere: %.2f" % worst)
    return 0 if worst < 0.12 else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("film")
    p.add_argument("--channel", type=int, default=2, choices=[1, 2, 4], help="the laser that stays on (1 and 2 red, 4 green)")
    p.add_argument("--exposure", type=float, default=0.0, help="camera exposure number, uncompressed format (0 is the longest, light 40)")
    p.add_argument("--warm", type=float, default=300.0, help="seconds the laser is on before the first film")
    p.add_argument("--card", action="store_true", help="the warm-up runs with a card in the beam; the first film starts when the card is gone (does the "
                   "piece itself change when the light falls on it?)")
    p.add_argument("--photos", type=int, default=41)
    p.add_argument("--every", type=float, default=0.25, help="seconds between two photos")
    p.add_argument("--pieces", default="", help="comma list of names after the first block film, instead of typing them")
    p.add_argument("--out", default=r"C:\wave_pilot\films")
    p.add_argument("--lens", default="", help="free text: zoom, f-number, distance")
    p.add_argument("--notes", default="")
    p.add_argument("--px-per-mm", type=float, default=29.5, help="scale of the picture; 29.5 with the zoom of 22 December")
    p.add_argument("--cam", type=int, default=1)
    p.add_argument("--cam-size", default="1280x800")
    p.add_argument("--gain", type=float, default=16.0)
    p.add_argument("--port", default="COM3")
    p.add_argument("--repo", default=r"C:\Users\Robotics_Lab\3DAI\3DAI")
    p.add_argument("--simulate", action="store_true")
    q = sub.add_parser("look")
    q.add_argument("folder")
    sub.add_parser("selftest")
    a = ap.parse_args()
    sys.exit({"film": cmd_film, "look": cmd_look, "selftest": cmd_selftest}[a.mode](a))

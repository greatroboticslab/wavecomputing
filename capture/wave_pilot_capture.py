r"""Pilot capture for the wave methods on the 3DAI scanner: bracketed, manual-exposure frames of each laser spot.

Why this exists. The scanner's laser frames come from the Kinect's colour camera, whose exposure cannot be set, so the
spot core is blown out in nearly every frame (3DAI's SIDE_CAMERA.md; our lab notebook (m), (t)). The wave methods need
the opposite: a camera with MANUAL exposure, zoomed in on the spot, several exposures per laser so nothing is clipped,
two frames per setting, and lossless files. This script takes exactly that with the scanner's own laser relay board and
any camera Windows sees as a video device (the "side camera" of SIDE_CAMERA.md). The Kinect and projector are not used.

Run it on the scanner PC with the Kinect interpreter (its OpenCV has the DirectShow backend):

    C:\KinectEnv\Scripts\python.exe wave_pilot_capture.py list
    C:\KinectEnv\Scripts\python.exe wave_pilot_capture.py check   --cam 1 --channel 1
    C:\KinectEnv\Scripts\python.exe wave_pilot_capture.py capture --cam 1 --exposures=-11,-8,-5 ^
        --out D:\wave_pilot --object "white delrin 01" --material plastic --pose 1

  list     the video devices Windows offers (index and frame size)
  check    one laser on; steps through exposures, prints how many pixels clip at each, and suggests a bracket of three
  capture  for every exposure: two frames with the lasers off, then two frames under each laser; PNG files and a
           capture.json with every setting. Prints a warning if the shortest exposure still clips or the longest is dark.

Exposure is DirectShow's scale, log2 of seconds (-8 is 1/256 s, -11 is 1/2048 s). If the camera ignores it (an HDMI
capture stick does), set the exposure on the camera body and run capture once per setting with --exposures=none.
Write the list with the equals sign, as above, because its values start with a minus sign.

Every exit path switches all lasers off. `--simulate` runs the whole sequence with a fake camera and relay board (no
hardware), to test the script and the analysis on any PC.
"""
import argparse
import datetime
import json
import os
import sys
import time

import numpy as np

import laser_board

VERSION = "2026-11-30+rig-2026-12-22"   # edited at the scanner; the original is wave_pilot_capture.original.py
CLIP = 250                     # 8-bit level counted as clipped


# ---------------------------------------------------------------------------------------------------------------------
# hardware (real and simulated)


class Camera:
    def __init__(self, index, size=None, gain=None):
        import cv2
        self.cv2, self.gain = cv2, gain
        self.cap = cv2.VideoCapture(int(index), cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise RuntimeError(f"camera {index} did not open (run 'list' to see the devices)")
        if size:
            w, h = (int(v) for v in size.lower().split("x"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        self.size, self.home = (w, h) if size else None, self.fourcc()
        if gain is not None:
            self.cap.set(cv2.CAP_PROP_GAIN, float(gain))
        for prop in ("CAP_PROP_AUTO_WB", "CAP_PROP_AUTOFOCUS"):       # no automatic changes between frames
            if hasattr(cv2, prop):
                self.cap.set(getattr(cv2, prop), 0)

    def fourcc(self):
        return (int(self.cap.get(self.cv2.CAP_PROP_FOURCC)) & 0xFFFFFFFF).to_bytes(4, "little").decode("latin1")

    def set_exposure(self, e, gain=None):
        """e below -100: exposure e + 100 in the camera's compressed format (MJPG), which is about 8 times shorter"""
        cv2 = self.cv2
        ok, gain = True, self.gain if gain is None else gain
        if e is not None:
            want, e_cam = ("MJPG", e + 100) if e < -100 else (self.home, e)
            if self.size and self.fourcc() != want:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*want))
                self.cap.set(cv2.CAP_PROP_AUTO_WB, 0)
            ok = bool(self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)) and bool(self.cap.set(cv2.CAP_PROP_EXPOSURE, float(e_cam)))
            if gain is not None:
                self.cap.set(cv2.CAP_PROP_GAIN, float(gain))
        time.sleep(0.3)
        t, n = time.time(), 0
        while n < 8 or time.time() - t < 0.45:                         # drop frames taken under the old setting
            self.cap.read()
            n += 1
        if e is not None and (not ok or abs(self.cap.get(cv2.CAP_PROP_EXPOSURE) - float(e_cam)) > 0.5 or (self.size and self.fourcc() != want)):
            raise RuntimeError(f"the camera did not take exposure {e_cam} in format {want}")
        if gain is not None and abs(self.cap.get(cv2.CAP_PROP_GAIN) - gain) > 0.5:
            raise RuntimeError(f"the camera is at gain {self.cap.get(cv2.CAP_PROP_GAIN)}, not {gain}")
        return {"asked": e, "accepted": ok, "reported_exposure": self.cap.get(cv2.CAP_PROP_EXPOSURE),
                "fourcc": self.fourcc(),
                "reported_gain": self.cap.get(cv2.CAP_PROP_GAIN),
                "auto_exposure_flag": self.cap.get(cv2.CAP_PROP_AUTO_EXPOSURE),
                "width": int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}

    def grab(self):
        for _ in range(2):                                             # drop buffered frames. Must be read(): under DirectShow grab()
            self.cap.read()                                            # does nothing and the OLDEST unread frame would come back,
                                                                       # i.e. the first photo of each laser showed the laser before it
        ok, f = self.cap.read()
        if not ok:
            raise RuntimeError("camera returned no frame")
        return f                                                       # BGR, 8 bit, as the camera delivers it

    def release(self):
        self.cap.release()


class FakeCamera:
    """a spot with a faint glow on a textured table; brightness follows the exposure, so the bracket logic can be tested"""

    def __init__(self, index, size=None, gain=None):
        w, h = (640, 480) if not size else (int(v) for v in size.lower().split("x"))
        yy, xx = np.mgrid[0:h, 0:w]
        r = np.hypot(xx - w / 2, yy - h / 2)
        self.spot = np.exp(-2 * (r / 14.0) ** 2) + 0.02 * np.exp(-r / 40.0)
        self.table = 0.004 * (1 + 0.2 * np.sin(xx / 7.0) * np.cos(yy / 9.0))
        self.rng = np.random.default_rng(0)
        self.e, self.relay, self.room_light = -8.0, None, False

    def set_exposure(self, e, gain=None):
        self.e = -8.0 if e is None else float(e) if e >= -100 else e + 97.0
        return {"asked": e, "accepted": True, "reported_exposure": self.e, "reported_gain": 0.0, "auto_exposure_flag": 0.25,
                "width": self.spot.shape[1], "height": self.spot.shape[0]}

    def grab(self):
        on = self.relay.on if self.relay else set()
        lin = (self.table * (30.0 if self.room_light else 1.0))[..., None].repeat(3, 2)
        for ch in on:
            col = {1: 2, 2: 2, 3: None, 4: 1}[ch]                      # BGR index of the laser's colour; 940 nm is unseen
            if col is not None:
                lin[..., col] += self.spot
        lin = lin * 2.0 ** (self.e + 11) * 1.2
        lin = lin + self.rng.normal(0, 0.002, lin.shape) * np.sqrt(np.maximum(lin, 1e-4))
        return np.clip(255 * np.clip(lin, 0, 1) ** (1 / 2.2), 0, 255).astype(np.uint8)

    def release(self):
        pass


class FakeRelay:
    def __init__(self, port):
        self.on = set()

    def connect(self):
        return True

    def set_channel(self, ch, state):
        (self.on.add if state else self.on.discard)(ch)
        return True

    def safe_all(self):
        self.on.clear()

    def status(self):
        from types import SimpleNamespace
        return [SimpleNamespace(ch=c, configured=True, state=c in self.on) for c in (1, 2, 3, 4)]

    def disconnect(self):
        pass


def open_relay(args):
    if args.simulate:
        return FakeRelay(args.port)
    rc = laser_board.open_board(args.repo, args.port)                # the scanner's own driver
    try:
        laser_board.check_board(rc)                                  # channels 1-4 where they belong, all off
    except Exception:
        laser_board.all_off(rc)
        rc.disconnect()
        raise
    return rc


def shut_down(rc, cam):
    """lasers off, confirmed by the board; then let go of the board and the camera, whatever happens"""
    try:
        return laser_board.all_off(rc)
    finally:
        try:
            rc.disconnect()
        finally:
            cam.release()


def open_both(args):
    rc = open_relay(args)
    try:
        return rc, open_camera(args)
    except Exception:
        laser_board.all_off(rc)
        rc.disconnect()
        raise


def open_camera(args):
    return (FakeCamera if args.simulate else Camera)(args.cam, args.cam_size, args.gain)


def save_png(path, frame, simulate):
    if simulate:
        from PIL import Image
        Image.fromarray(frame[..., ::-1]).save(path)
    else:
        import cv2
        cv2.imwrite(path, frame)


def stats(frame):
    """brightest colour channel, its maximum, how many pixels are clipped in it, and the median level"""
    mx = frame.reshape(-1, 3).max(0)
    c = int(np.argmax(mx))
    return {"channel": "BGR"[c], "max": int(mx[c]), "clipped_px": int((frame[..., c] >= CLIP).sum()),
            "median": float(np.median(frame[..., c]))}


def load_scale(args):
    """measured true light of each exposure number (exposure_scale.py); this camera's numbers are not log2 of seconds"""
    if args.simulate or not os.path.isfile(args.scale):
        return None
    with open(args.scale, encoding="utf-8") as fh:
        return json.load(fh)


def tag_of(e, scale):
    """the number in the file names. With a measured scale it is log2 of the true light (camera exposure -13 stays -13.00), because
    the analysis takes 2 ** (difference of the numbers) as the light ratio; the camera's own number is in capture.json ("asked")"""
    if e is None:
        return "body"
    rel = None if scale is None else scale["relative_light"].get(f"{e:.0f}")
    return f"{e:+.0f}" if rel is None else f"{-13 + np.log2(rel):+.2f}"


def parse_exposures(text):
    return [None] if text.strip().lower() == "none" else [float(v) for v in text.split(",") if v.strip()]


# ---------------------------------------------------------------------------------------------------------------------


def cmd_list(args):
    import cv2
    for i in range(6):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            print(f"camera {i}: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
        cap.release()


def cmd_check(args):
    os.makedirs(args.out, exist_ok=True)
    rc, cam = open_both(args)
    if args.simulate:
        cam.relay = rc
    rows = []
    try:
        if not rc.set_channel(args.channel, True):
            raise RuntimeError(f"laser {args.channel} did not switch on")
        time.sleep(args.settle)
        steps = parse_exposures(args.steps) if args.steps else np.arange(args.first, args.last + 0.5, 1.0)
        for e in steps:
            st = cam.set_exposure(float(e))
            f = cam.grab()
            s = stats(f)
            save_png(os.path.join(args.out, f"check_ch{args.channel}_e{e:+.0f}.png"), f, args.simulate)
            rows.append((float(e), s, st["accepted"]))
            print(f"exposure {e:+.0f}: max {s['max']:3d} in {s['channel']}, clipped pixels {s['clipped_px']:6d}, "
                  f"median {s['median']:.0f}{'' if st['accepted'] else '   (camera did not accept the setting)'}")
    finally:
        shut_down(rc, cam)
    unclipped = [e for e, s, _ in rows if s["clipped_px"] == 0 and s["max"] >= 60]
    scale = load_scale(args)
    if unclipped and scale is not None:
        rel = {float(k): v for k, v in scale["relative_light"].items()}
        ladder = sorted((e for e, _, _ in rows if e in rel), key=rel.get)
        short = max((e for e in unclipped if e in rel), key=rel.get)
        pick = [short] + [min(ladder, key=lambda e: abs(np.log(rel[e] / rel[short] / k))) for k in (8, 64)]
        print("\nBy the measured light of each exposure number, darkest first: "
              + ", ".join(f"{e:+.0f} ({rel[e] / rel[short]:.1f}x)" for e in ladder))
        print("Suggested bracket: --exposures=" + ",".join(f"{e:.0f}" for e in pick)
              + "   (true light " + " : ".join(f"{rel[e] / rel[short]:.1f}" for e in pick) + "; the first does not clip)")
    elif unclipped:
        short = max(unclipped)
        print(f"\nSuggested bracket: --exposures={short:.0f},{short + 3:.0f},{short + 6:.0f}"
              f"   (the first is the longest exposure with no clipped pixel; each next one is 8 times longer)")
    else:
        print("\nNo exposure in this range shows the spot without clipping. Use shorter exposures (--first), lower the "
              "gain, close the lens aperture, or put a neutral-density filter in front of the lens.")


def cmd_capture(args):
    exposures = parse_exposures(args.exposures)
    name = f"{args.object.strip().replace(' ', '-')}__pose{args.pose}__{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    out = os.path.join(args.out, args.material.strip().lower(), name)
    os.makedirs(out, exist_ok=True)
    channels = [int(c) for c in args.channels.split(",") if c.strip()]
    rc, cam = open_both(args)
    if args.simulate:
        cam.relay = rc
    meta = {"script_version": VERSION, "object": args.object, "material": args.material, "pose": args.pose,
            "notes": args.notes, "lens": args.lens, "started": datetime.datetime.now().isoformat(timespec="seconds"),
            "camera_index": args.cam, "gain_asked": args.gain, "channels": channels, "frames_per_setting": args.frames,
            "settle_s": args.settle, "exposures": [], "frames": [], "simulated": bool(args.simulate)}
    scale = load_scale(args)
    if scale is not None:
        meta["camera_scale"] = scale
    warn = []
    try:
        rc.safe_all()
        for e in exposures:
            st = cam.set_exposure(e)
            tag = tag_of(e, scale)
            rel = None if scale is None or e is None else scale["relative_light"].get(f"{e:.0f}")
            meta["exposures"].append(dict(st, tag=tag, relative_light_measured=rel))
            for who in ["off"] + channels:
                if who != "off":
                    if not rc.set_channel(who, True):
                        warn.append(f"laser {who} did not switch on")
                        rc.set_channel(who, False)
                        continue
                    time.sleep(args.settle)
                else:
                    time.sleep(args.settle)
                for i in range(1, args.frames + 1):
                    f = cam.grab()
                    fn = f"{'off' if who == 'off' else f'ch{who}'}_e{tag}_f{i}.png"
                    save_png(os.path.join(out, fn), f, args.simulate)
                    s = stats(f)
                    meta["frames"].append(dict(s, file=fn, laser=who, exposure=tag, frame=i))
                    print(f"saved {fn:24s} max {s['max']:3d} ({s['channel']}), clipped pixels {s['clipped_px']}")
                if who != "off" and not rc.set_channel(who, False):
                    raise RuntimeError(f"laser {who} did not confirm that it switched off")
        if args.lit:
            # frames of the surface under room light, lasers off: the analysis divides the surface print out with them
            rc.safe_all()
            if args.simulate:
                cam.room_light = True
            else:
                input("\nSwitch the ROOM LIGHT ON (lasers stay off), then press Enter ... ")
            for e in exposures:
                st = cam.set_exposure(e, gain=args.lit_gain)
                tag = tag_of(e, scale)
                for i in range(1, args.frames + 1):
                    f = cam.grab()
                    fn = f"lit_e{tag}_f{i}.png"
                    save_png(os.path.join(out, fn), f, args.simulate)
                    s = stats(f)
                    meta["frames"].append(dict(s, file=fn, laser="lit", exposure=tag, frame=i, gain=st["reported_gain"]))
                    print(f"saved {fn:24s} max {s['max']:3d} ({s['channel']}), clipped pixels {s['clipped_px']}")
            if not args.simulate:
                print("Switch the room light OFF again before the next object.")
    finally:
        meta["lasers_off_confirmed"] = shut_down(rc, cam)
        meta["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
        with open(os.path.join(out, "capture.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=1)
    # what the frames say about the bracket
    if len(exposures) > 1 or exposures[0] is not None:
        first, last = meta["exposures"][0]["tag"], meta["exposures"][-1]["tag"]
        for ch in channels:
            a = [m for m in meta["frames"] if m["laser"] == ch and m["exposure"] == first]
            b = [m for m in meta["frames"] if m["laser"] == ch and m["exposure"] == last]
            if a and max(m["clipped_px"] for m in a) > 0:
                warn.append(f"laser {ch}: the shortest exposure still has clipped pixels; use a shorter one")
            if b and max(m["max"] for m in b) < 60:
                warn.append(f"laser {ch}: nothing bright even in the longest exposure; is this laser visible to the camera?")
    print(f"\n{len(meta['frames'])} frames in {out}")
    for w in warn:
        print("WARNING:", w)
    return 1 if warn else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["list", "check", "capture"])
    ap.add_argument("--cam", type=int, default=1, help="video device index (see 'list')")
    ap.add_argument("--cam-size", default=None, help="for example 1920x1080 (default: the device's own)")
    ap.add_argument("--gain", type=float, default=None, help="camera gain; lowest is best (0)")
    ap.add_argument("--port", default="COM3", help="serial port of the laser relay board")
    ap.add_argument("--repo", default=r"C:\Users\Robotics_Lab\3DAI\3DAI", help="the 3DAI folder on the scanner PC")
    ap.add_argument("--settle", type=float, default=0.4, help="seconds to wait after switching a laser")
    ap.add_argument("--out", default="wave_pilot")
    ap.add_argument("--simulate", action="store_true", help="fake camera and relay board, no hardware")
    # check
    ap.add_argument("--channel", type=int, default=1, choices=[1, 2, 3, 4], help="check: the laser to switch on (1 and 2 red, 4 green)")
    ap.add_argument("--first", type=float, default=-13.0, help="check: shortest exposure to try")
    ap.add_argument("--steps", default="", help="check: exact list of exposures to try instead of --first to --last")
    ap.add_argument("--last", type=float, default=-3.0, help="check: longest exposure to try")
    ap.add_argument("--scale", default=r"C:\wave_pilot\camera_scale\exposure_scale.json",
                    help="measured light of each exposure number, from exposure_scale.py")
    # capture
    ap.add_argument("--exposures", default="-11,-8,-5", help="capture: comma list, shortest first; 'none' = set on the camera body")
    ap.add_argument("--channels", default="1,2,4", help="capture: lasers to use (3 is infrared, unseen by a colour camera)")
    ap.add_argument("--frames", type=int, default=2, help="capture: frames per setting")
    ap.add_argument("--lit", action="store_true", help="capture: afterwards also take frames under room light (asks you "
                    "to switch it on); needed for objects with print, grain or labels on the surface")
    ap.add_argument("--lit-gain", type=float, default=None, help="camera gain for the room-light frames only (default: --gain)")
    ap.add_argument("--object", default="unnamed")
    ap.add_argument("--material", default="unknown")
    ap.add_argument("--pose", type=int, default=1)
    ap.add_argument("--lens", default="", help="free text: zoom setting, f-number, distance to the object")
    ap.add_argument("--notes", default="")
    a = ap.parse_args()
    if any(c.strip() not in ("", "1", "2", "3", "4") for c in a.channels.split(",")):
        ap.error("--channels takes only the four small lasers, 1 to 4")
    sys.exit({"list": cmd_list, "check": cmd_check, "capture": cmd_capture}[a.mode](a) or 0)

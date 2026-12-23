r"""The capture session in one window: asks for each object, takes both poses with wave_pilot_capture.py, checks every photo.

    python -B session_window.py --exposures=a,b,c --lens "..." [--simulate]

Pressing Enter at "table clear?" is what switches the lasers on. Everything printed also goes to C:\wave_pilot\session_<date>.log.
"""
import argparse
import datetime
import ctypes
import json
import os
import sys
import time

import wave_pilot_capture as w

ap = argparse.ArgumentParser()
ap.add_argument("--exposures", default="-113,-13,-7,0", help="-113 = the compressed format at -13")
ap.add_argument("--lit-gain", type=float, default=128)
ap.add_argument("--lens", required=True)
ap.add_argument("--out", default=r"C:\wave_pilot")
ap.add_argument("--channels", default="1,2,4")
ap.add_argument("--simulate", action="store_true")
ap.add_argument("--dry-target", action="store_true", help="test: the live picture for 4 s without a laser, then quit")
ap.add_argument("--first", default="", help='continue in the middle of an object: "cardboard 01|cardboard|2" starts at its pose 2')
ap.add_argument("--go-on", action="store_true", help="skip the questions about the lens and the ruler; they are done")
a = ap.parse_args()
MATERIALS = "metal, plastic, wood, cardboard, paper, foam, rubber, fabric, ceramic, glass, stone, leather"
os.makedirs(a.out, exist_ok=True)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


sys.stdout = Tee(sys.__stdout__, open(os.path.join(a.out, f"session_{datetime.date.today():%Y%m%d}.log"), "a", encoding="utf-8"))


def ask(prompt):
    r = input(prompt).strip()
    sys.stdout.streams[1].write(r + "\n")
    return r


def newest(root):
    found = [os.path.join(d, "capture.json") for d, _, fs in os.walk(root) if "capture.json" in fs]
    return max(found, key=os.path.getmtime) if found else None


def lit_px(path):
    import cv2
    return int((cv2.imread(path, 0) > 40).sum())


def verdict(path):
    """plain-word problems of one capture; empty list = good"""
    m = json.load(open(path, encoding="utf-8"))
    first, last = m["exposures"][0]["tag"], m["exposures"][-1]["tag"]
    bad, notes = [], []
    for ch in m["channels"]:
        a_ = [q for q in m["frames"] if q["laser"] == ch and q["exposure"] == first]
        b_ = [q for q in m["frames"] if q["laser"] == ch and q["exposure"] == last]
        if not a_ or not b_:
            bad.append(f"laser {ch}: pictures missing")
            continue
        if max(q["clipped_px"] for q in a_) > 0:
            notes.append(f"laser {ch} clips {max(q['clipped_px'] for q in a_)} px even at the shortest exposure")
        if min(q["max"] for q in b_) < 60:
            bad.append(f"laser {ch}: no spot in at least one photo")
        for t in [q["tag"] for q in m["exposures"]]:                 # the two photos of a pair must show the same thing
            pair = [lit_px(os.path.join(os.path.dirname(path), q["file"])) for q in m["frames"] if q["laser"] == ch and q["exposure"] == t]
            if max(pair) > 60 and min(pair) < 0.6 * max(pair):
                bad.append(f"laser {ch}, exposure {t}: the two photos differ ({pair[0]} and {pair[1]} lit pixels)")
    off = [q for q in m["frames"] if q["laser"] == "off" and q["exposure"] == last]
    if off and max(q["median"] for q in off) > 2 and not m["simulated"]:
        bad.append(f"the room was not dark (level {max(q['median'] for q in off):.0f} without a laser)")
    if not any(q["laser"] == "lit" for q in m["frames"]):
        bad.append("the room-light pictures are missing")
    if not m.get("lasers_off_confirmed"):
        bad.append("the laser board did not confirm that the lasers are off")
    return bad, notes


def shoot(name, material, pose, notes):
    ns = argparse.Namespace(simulate=a.simulate, port="COM3", repo=w.laser_board.REPO, cam=1, cam_size=None if a.simulate else "1280x800",
                            gain=None if a.simulate else 16.0, exposures=a.exposures, channels=a.channels, frames=2, settle=0.4, lit=True, lit_gain=None if a.simulate else a.lit_gain,
                            out=a.out, object=name, material=material, pose=pose, notes=notes, lens=a.lens, scale=r"C:\wave_pilot\camera_scale\exposure_scale.json")
    before = newest(a.out)
    try:
        w.cmd_capture(ns)
    except Exception as exc:
        print(f"\nTHE CAPTURE STOPPED: {exc}\nIf the laser board is silent: unplug its USB cable, wait 5 s, plug it in, wait 3 s, then go on.")
    p = newest(a.out)
    return (p, *verdict(p)) if p != before else (None, ["nothing was saved"], [])


SPOTS = {1: (511, 430), 2: (469, 397), 4: (560, 503)}             # where the lasers land at table height (steel captures)


def target_view(laser=1, seconds=90):
    """room light on: live picture with laser 1 switched on, so that the piece can be slid under the dots; any end switches it off"""
    import cv2
    import msvcrt
    rc = w.laser_board.open_board() if laser else None
    cam = None
    try:
        if rc is not None:
            w.laser_board.check_board(rc)
        cam = w.Camera(1, "1280x800", 16.0)
        cam.set_exposure(0, gain=a.lit_gain)
        if rc is not None and not rc.set_channel(laser, True):
            raise RuntimeError(f"laser {laser} did not answer")
        win, t0 = "slide the piece under the dots", time.time()
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(win, 985, 30)
        cv2.setWindowProperty(win, cv2.WND_PROP_TOPMOST, 1)
        while time.time() - t0 < seconds:
            ok, f = cam.cap.read()
            if not ok:
                raise RuntimeError("camera returned no frame")
            v = f.copy()
            for ch, (x, y) in SPOTS.items():
                cv2.circle(v, (x, y), 34, (0, 255, 255), 2)
                cv2.putText(v, str(ch), (x + 38, y + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            for i, line in enumerate(("Slide the piece until the circles sit on a plain, flat part.", "SPACE or Enter = it is right, dot off")):
                cv2.putText(v, line, (20, 50 + 44 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (0, 0, 0), 6, cv2.LINE_AA)
                cv2.putText(v, line, (20, 50 + 44 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow(win, cv2.resize(v, (912, 570), interpolation=cv2.INTER_AREA))
            k = cv2.waitKey(20) & 0xFF
            if k in (13, 32, 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1 or (msvcrt.kbhit() and msvcrt.getwch() in "\r \n"):
                break
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    except Exception as exc:
        print(f"targeting stopped: {exc}\nIf the laser board is silent: unplug its USB cable, wait 5 s, plug it in, wait 3 s, then try again.")
    finally:
        if rc is not None:
            w.laser_board.all_off(rc)
            rc.disconnect()
        if cam is not None:
            cam.release()


def ruler():
    """one picture of a ruler where the objects lie, room light on, same zoom: the scale in millimetres"""
    d = os.path.join(a.out, "ruler")
    os.makedirs(d, exist_ok=True)
    cam = w.FakeCamera(1) if a.simulate else w.Camera(1, "1280x800", 16.0)
    try:
        rec = []
        for e in (-7, -2, 0):
            st = cam.set_exposure(e, gain=a.lit_gain)
            f = cam.grab()
            fn = f"ruler_{datetime.datetime.now():%Y%m%d-%H%M%S}_e{e:+d}.png"
            w.save_png(os.path.join(d, fn), f, a.simulate)
            rec.append(dict(w.stats(f), file=fn, **st))
            print(f"saved {fn}: median {rec[-1]['median']:.0f}, clipped {rec[-1]['clipped_px']}")
        json.dump({"what": "ruler where the objects lie, room light on, same zoom and focus as the captures", "lens": a.lens, "frames": rec},
                  open(os.path.join(d, "ruler.json"), "w"), indent=1)
    finally:
        cam.release()


print("\n" + "=" * 78 + f"\nCAPTURE SESSION  {datetime.datetime.now():%Y-%m-%d %H:%M}   exposures {a.exposures}   lens {a.lens}\n" + "=" * 78)
if a.dry_target:
    target_view(laser=0, seconds=4)
    sys.exit(0)
os.system("mode con: cols=118 lines=50 & title Capture session")
if not a.simulate:
    ctypes.windll.user32.SetWindowPos(ctypes.windll.kernel32.GetConsoleWindow(), -1, 40, 10, 0, 0, 0x0001)
if not a.simulate and not a.go_on:
    cm = ask("Distance from the front of the lens to the table, in cm (measure along the camera's line of sight): ")
    zoom = ask("Zoom ring: fully at T, or where between T and W?  (e.g. at T / a bit before T / middle): ")
    a.lens = f"{a.lens}, zoom ring {zoom or 'not noted'}, {cm or '?'} cm from lens to table"
    print(f"noted: {a.lens}")
if not a.go_on and ask("RULER first: lay it where the lasers land, room lights ON.  Enter = take the picture,  S = skip: ").lower() != "s":
    ruler()
print("""
Then the objects, surface no more than about 1 cm above the table, two poses each:
   bare metal 01 (first!)    white plastic 01    wood 01    cardboard 01    paper 01    foam 01
   glossy plastic 01    dark plastic 01    ... 10 to 12 in all ...    bare metal 01 once more at the end
Leave the object name empty to finish.""")


def details(name="", material="", notes="", step=0):
    """name, material and notes of a piece; B at any question goes back one; Enter keeps what is in [ ]; None = finished"""
    while True:
        if step == 0:
            r = ask("\nObject name (what it is + number, e.g. wood block 01)" + (f" [{name}]" if name else "") + ": ")
            if r.lower() == "b":
                print("   (this is the first question)")
                continue
            if not r and not name:
                return None
            name, step = r or name, 1
        elif step == 1:
            r = ask(f"Material, one word ({MATERIALS})" + (f" [{material}]" if material else "") + "   (B = back): ").lower()
            if r == "b":
                step = 0
                continue
            material = r or material
            step = 2 if material else 1
        else:
            r = ask("Notes" + (f" [{notes}]   (Enter = keep, - = none, B = back): " if notes else "   (Enter = none, B = back): "))
            if r.lower() == "b":
                step = 1
                continue
            return name, material, "" if r == "-" else r or notes


def new_notes(paths, notes):
    """the same new notes in the poses of this piece that are already saved"""
    for q in paths:
        m = json.load(open(q, encoding="utf-8"))
        m["notes"] = notes
        json.dump(m, open(q, "w", encoding="utf-8"), indent=1)


stop, first = False, a.first.split("|") if a.first else None
while not stop:
    start = 1
    if first:
        start = int(first[2])
        print(f"\nGoing on with {first[0]} ({first[1]}), pose {start}.")
        note = first[3] if len(first) > 3 else ""
        got = details(first[0], first[1], "", step=2) if note == "?" else (first[0], first[1], note)
        first = None
    else:
        got = details()
    if got is None:
        break
    name, material, notes = got
    pose, saved = start, []
    while pose <= 2 and not stop:
        print(f"\n--- {name} | {material} | notes: {notes or 'none'} | pose {pose} ---")
        print("Lights ON. Put the piece down roughly where the dots land." if pose == 1 else "Lights ON. Turn the piece about a quarter turn, or show another plain part.")
        r = "t"
        while r == "t":
            r = ask("Enter = laser 1 on as a pointer, with a live picture   (B = back to notes, material, name;  S = skip this pose;  X = stop): ").lower()
            if r in ("s", "x", "b"):
                break
            if not a.simulate:
                target_view()
            r = ask("Now lights OFF, hands away. TABLE CLEAR? Enter = photos, about 35 s   (T = place it again;  B = back;  S = skip;  X = stop): ").lower()
        if r == "b":
            was = (name, material)
            got = details(name, material, notes, step=2)
            if got is not None:
                name, material, notes = got
                new_notes(saved, notes)
                if saved and was != (name, material):
                    print("   (the pose already saved keeps its old name or material; tell Claude to change it too)")
            continue
        if r == "x":
            stop = True
        elif r == "s":
            pose += 1
        else:
            path, bad, remarks = shoot(name, material, pose, notes)
            if not bad:
                print(f"\nRESULT: GOOD   {name} pose {pose}" + ("   (noted: " + "; ".join(remarks) + ")" if remarks else ""))
                saved.append(path)
                pose += 1
                continue
            print("\nRESULT: PROBLEM   " + ";  ".join(bad))
            r = ask("Enter = do this pose again,  K = keep it and go on,  X = stop and tell Claude: ").lower()
            if r == "k":
                pose += 1
            stop = r == "x"
print("\nSESSION FINISHED. All lasers are off. You can close this window.")

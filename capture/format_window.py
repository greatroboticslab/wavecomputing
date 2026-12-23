r"""Is the camera's compressed format (MJPG, exposures about 12 times shorter) good enough for the SHORT exposure of the bracket?

Step 1, lights on, printed page in view, no laser: same picture in both formats (geometry, compression).
Step 2, lights off, white table: lasers 1, 2, 4 through MJPG -13..-7 and YUY2 -13, -7, 0 (how short, still clipped?).
Pictures go to C:\wave_pilot\check\formats; the evaluation is done afterwards from the pictures.
"""
import ctypes
import os
import sys
import time

import cv2
import numpy as np

from laser_board import all_off, check_board, open_board

OUT = r"C:\wave_pilot\check\formats"
os.makedirs(OUT, exist_ok=True)
os.system("mode con: cols=100 lines=40 & title Format check")
ctypes.windll.user32.SetWindowPos(ctypes.windll.kernel32.GetConsoleWindow(), -1, 60, 20, 0, 0, 0x0001)
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
if not cap.isOpened() or not (-13 <= cap.get(cv2.CAP_PROP_EXPOSURE) <= 0) or cap.get(cv2.CAP_PROP_GAIN) < 16:
    print("camera 1 is not the Global Shutter Camera, or it did not open")
    time.sleep(5)
    sys.exit(1)


def mode(four):
    cap.set(3, 1280)
    cap.set(4, 800)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*four))
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, .25)
    cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    got = (int(cap.get(cv2.CAP_PROP_FOURCC)) & 0xFFFFFFFF).to_bytes(4, "little").decode("latin1")
    if got != four:
        raise RuntimeError(f"camera gave {got} instead of {four}")


def shoot(name, e, g, n):
    cap.set(cv2.CAP_PROP_GAIN, g)
    cap.set(cv2.CAP_PROP_EXPOSURE, e)
    t = time.time()
    k = 0
    while time.time() - t < 0.45 or k < 4:                          # past the frames taken under the old setting
        cap.read()
        k += 1
    for i in range(n):
        ok, f = cap.read()
        if not ok:
            raise RuntimeError("no frame")
        cv2.imwrite(os.path.join(OUT, f"{name}_e{e:+d}_g{g}_f{i + 1}.png"), f[..., 1])
    print(f"   {name:14s} exposure {e:+3d} gain {g:3d}: brightest {f.max():3d}, clipped {(f[..., 1] >= 250).sum():5d} px, median {np.median(f):.0f}", flush=True)


code = 0
try:
    print("STEP 1.  Printed page under the camera, room lights ON. No laser.")
    if input("Press Enter when it lies still (S = skip): ").strip().lower() != "s":
        for four, n in (("YUY2", 6), ("MJPG", 12)):
            mode(four)
            for g in (16, 64, 128):
                shoot(f"page_{four}", -2, g, n)
    print("\nSTEP 2.  Page away, nothing on the white table, room lights OFF, hands away.")
    if input("TABLE CLEAR?  Enter = lasers 1, 2, 4 one after another, about 40 s (S = skip): ").strip().lower() != "s":
        rc = open_board()
        try:
            check_board(rc)
            for ch in (1, 2, 4):
                mode("MJPG")
                if not rc.set_channel(ch, True):
                    raise RuntimeError(f"laser {ch} did not answer")
                time.sleep(0.3)
                for e in (-13, -12, -11, -10, -9, -8, -7):
                    shoot(f"laser{ch}_MJPG", e, 16, 3)
                mode("YUY2")
                for e in (-13, -7, 0):
                    shoot(f"laser{ch}_YUY2", e, 16, 2)
                if not rc.set_channel(ch, False):
                    raise RuntimeError(f"laser {ch} did not confirm that it switched off")
        finally:
            all_off(rc)
            rc.disconnect()
    print("\nDone. Room lights can go on. This window closes by itself.")
except Exception as exc:
    code = 1
    print(f"\nSTOPPED: {exc}\nIf the laser board is silent: unplug its USB cable, wait 5 s, plug it in again, and tell Claude.")
    time.sleep(8)
finally:
    cap.set(cv2.CAP_PROP_GAIN, 16)
    cap.set(cv2.CAP_PROP_EXPOSURE, -13)
    cap.release()
time.sleep(2)
sys.exit(code)

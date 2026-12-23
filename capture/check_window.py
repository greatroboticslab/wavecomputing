r"""Find the exposures: steps lasers 1, 2 and 4 through the camera's exposures on one or two surfaces. Started by the user with Enter.

    python -B check_window.py "white table" "bare metal"        pictures go to C:\wave_pilot\check\<surface>
"""
import argparse
import ctypes
import os
import sys
import time

import wave_pilot_capture as w

STEPS = "-13,-12,-5,-9,-7,-2,-1,0"                                 # darkest to brightest by the measured scale
SIM = "--simulate" in sys.argv
OUT = r"C:\wave_pilot\check" if not SIM else sys.argv[sys.argv.index("--simulate") + 1]
surfaces = [s for s in sys.argv[1:] if not s.startswith("--") and s != OUT]
os.system("mode con: cols=110 lines=60 & title Exposure check")
ctypes.windll.user32.SetWindowPos(ctypes.windll.kernel32.GetConsoleWindow(), -1, 60, 20, 0, 0, 0x0001)
os.makedirs(OUT, exist_ok=True)


class Tee:
    def __init__(self, *st):
        self.st = st

    def write(self, x):
        for s in self.st:
            s.write(x)
            s.flush()

    def flush(self):
        pass


sys.stdout = Tee(sys.__stdout__, open(os.path.join(OUT, "check_log.txt"), "a", encoding="utf-8"))
print(time.strftime("\n%Y-%m-%d %H:%M  exposure check"))
for name in surfaces:
    print("\n" + "=" * 80 + f"\nSURFACE: {name.upper()}\n" + "=" * 80)
    print("Put it where the lasers land (nothing else there).  Room lights OFF.  Hands away.")
    if input("TABLE CLEAR?  Enter = lasers 1, 2, 4 one after another, about 45 s.   S = skip: ").strip().lower() == "s":
        continue
    for ch in (1, 2, 4):
        print(f"\nlaser {ch}")
        ns = argparse.Namespace(simulate=SIM, port="COM3", repo=w.laser_board.REPO, cam=1, cam_size=None if SIM else "1280x800", gain=None if SIM else 16.0,
                                channel=ch, first=-13.0, last=0.0, steps=STEPS, settle=0.4, out=os.path.join(OUT, name.replace(" ", "_")),
                                scale=r"C:\wave_pilot\camera_scale\exposure_scale.json")
        try:
            w.cmd_check(ns)
        except Exception as exc:
            print(f"STOPPED: {exc}\nIf the laser board is silent: unplug its USB cable, wait 5 s, plug it in again, and tell Claude.")
            time.sleep(6)
            sys.exit(1)
print("\nDone, all lasers off. Room lights can go on. This window closes by itself.")
time.sleep(3)

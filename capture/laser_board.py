r"""Shared helpers for the laser relay board: open it with the scanner's own driver, check it, and switch everything off with
the board's own confirmation. Used by aim_preview.py and by the edited copy of wave_pilot_capture.py.

Only the relay channels 1-4 (the four small lasers) are ever switched. The big blue laser hangs on its own line (GPIO21,
the firmware's LASER commands); nothing here sends a LASER command, and a board where a relay channel points at that pin
is refused.

    python -B laser_board.py off      connect (this alone resets the board to all-off), send SAFE, read the state back
"""
import os
import sys
import time

REPO = r"C:\Users\Robotics_Lab\3DAI\3DAI"
BLUE_PIN = 21
SMALL_LASERS = (1, 2, 3, 4)


class BoardSilent(RuntimeError):
    """the port is there but the board does not answer (unplug and replug its USB cable)"""


def open_board(repo=REPO, port="COM3", tries=4):
    sys.path.insert(0, os.path.join(repo, "lib_3dai"))
    from relay_controller import RelayController                     # the scanner's own driver
    for n in range(tries):
        rc = RelayController(port)
        if rc.connect():
            return rc
        rc.disconnect()
        if n + 1 < tries:
            time.sleep(1.5)
    raise BoardSilent(f"no answer from the laser relay board on {port}")


def check_board(rc):
    """print what the board says about its channels; raise if it is not the arrangement we expect, or anything is on"""
    st = {c.ch: c for c in rc.status() if c.configured}
    for ch, c in sorted(st.items()):
        print(f"   channel {ch}: pin {c.pin}, state after a reset {'ON' if c.safe_on else 'OFF'}, now {'ON' if c.state else 'OFF'}", flush=True)
    bad = [f"channel {ch} is not set up on the board" for ch in SMALL_LASERS if ch not in st]
    bad += [f"channel {ch} is on the blue laser's pin {BLUE_PIN}" for ch, c in st.items() if c.pin == BLUE_PIN]
    bad += [f"channel {ch} comes up ON after a reset" for ch, c in st.items() if c.safe_on]
    bad += [f"channel {ch} is ON" for ch, c in st.items() if c.state]
    if bad:
        raise RuntimeError("the laser board is not as expected: " + "; ".join(bad))
    return st


def all_off(rc, tries=3):
    """switch everything off and have the board confirm it; returns True only if the board itself says all channels are OFF"""
    for _ in range(tries):
        try:
            rc.safe_all()
            st = [c for c in rc.status() if c.configured]
            if st and not any(c.state for c in st):
                print("lasers: all OFF, confirmed by the board", flush=True)
                return True
        except Exception as exc:
            print(f"lasers: switching off gave an error ({exc}); trying again", flush=True)
        time.sleep(0.3)
    print("\n*** The board did not confirm that the lasers are off. Unplug the laser board's USB cable. ***\n", flush=True)
    return False


if __name__ == "__main__":
    if sys.argv[1:] != ["off"]:
        raise SystemExit(__doc__)
    board = open_board()
    ok = all_off(board)
    board.disconnect()
    sys.exit(0 if ok else 1)

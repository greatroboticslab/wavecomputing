"""Wait until the laser board's USB cable has been unplugged and plugged in again, then ask it PING and STATUS. Switches nothing."""
import sys
import time

import serial
import serial.tools.list_ports as lp


def here():
    return any(p.device == "COM3" for p in lp.comports())


t0, gone = time.time(), False
while time.time() - t0 < 540:
    if not gone and not here():
        gone = True
        print(f"{time.time() - t0:.0f} s: COM3 disappeared (unplugged)", flush=True)
    if gone and here():
        print(f"{time.time() - t0:.0f} s: COM3 is back", flush=True)
        time.sleep(2.5)
        sys.path.insert(0, r"C:\Users\Robotics_Lab\3DAI\3DAI\lib_3dai")
        from relay_controller import RelayController
        for n in range(3):
            rc = RelayController("COM3")
            if rc.connect():
                print("the board answers. Its channels:", flush=True)
                for c in rc.status():
                    print("  ", c, flush=True)
                rc.disconnect()
                sys.exit(0)
            rc.disconnect()
            time.sleep(1)
        print("the board is plugged in but still does not answer", flush=True)
        sys.exit(1)
    time.sleep(0.25)
print("no replug seen in 9 minutes")
sys.exit(2)

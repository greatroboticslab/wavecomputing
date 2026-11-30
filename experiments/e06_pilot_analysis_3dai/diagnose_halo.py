"""E06, label-free: what is the flat halo of the real spots made of?

    python -P diagnose_halo.py --features $LF --images $IM --data ../../data/e06 --out ../../results/e06

For every usable spot, with the centre run_e06.py found:
  far        the laser-only image (laser frame minus lasers-off frame, linear) between 8 and 12 beam radii from the
             spot, where no light of a beam this size can be: its median is what the subtraction leaves over (a change
             of the camera's exposure, gain or white balance between the two frames, or light scattered inside the
             lens), its spread is the noise of the difference;
  whole      the same over the whole frame farther than 12 beam radii;
  ring       the brightness of the outermost ring (3.25 to 3.5 beam radii) and of the ring at 1.25 to 1.5.
All in units of the level at which a pixel clips. Uses no labels.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_e06 as e6  # noqa: E402
from common import CHANNELS, load_rgb, scan_table  # noqa: E402  (run_e06 put E03's folder on the path)


def main(args):
    scans = scan_table(args.features, args.images).set_index("scan_id")
    sp = pd.read_csv(os.path.join(args.data, "spots.csv"))
    z = np.load(os.path.join(args.data, "rings_real.npz"))
    row = {s: i for i, s in enumerate(z["scan_id"])}
    clip = (240 / 255.0) ** e6.GAMMA
    out = []
    for r in sp[sp["usable"].astype(bool)].itertuples():
        fn, col, _ = CHANNELS[r.ch]
        d = scans.loc[r.scan_id, "dir"]
        a8, d8 = load_rgb(os.path.join(d, fn))[..., col], load_rgb(os.path.join(d, "laser_dark.jpg"))[..., col]
        on, off = (e6.reencode(a8) / 255.0) ** e6.GAMMA, (e6.reencode(d8) / 255.0) ** e6.GAMMA
        D = (on - off) / clip
        ok = (e6.reencode(a8) < 240) & (e6.reencode(d8) < 240)
        yy, xx = np.indices(D.shape)
        rr = np.hypot(xx - r.cx, yy - r.cy) / r.w_px
        far, whole = (rr >= 8) & (rr <= 12) & ok, (rr > 12) & ok
        prof = z[f"profile|{r.ch}|own"][row[r.scan_id]] / clip
        out.append({"scan_id": r.scan_id, "ch": r.ch, "far_median": float(np.median(D[far])) if far.sum() > 50 else np.nan,
                    "far_spread": float(1.4826 * np.median(np.abs(D[far] - np.median(D[far])))) if far.sum() > 50 else np.nan,
                    "whole_median": float(np.median(D[whole])) if whole.sum() > 50 else np.nan,
                    "ambient_far": float(np.median(off[far]) / clip) if far.sum() > 50 else np.nan,
                    "ring_outer": float(prof[-1]), "ring_inner": float(prof[4]), "ambient_share": r.ambient_share})
    t = pd.DataFrame(out)
    t.to_csv(os.path.join(args.out, "halo_diagnosis.csv"), index=False)
    res = {}
    for ch, g in t.groupby("ch"):
        q = lambda v: [float(np.nanpercentile(v, p)) for p in (25, 50, 75)]
        ro = g["ring_outer"]
        res[ch] = {
            "spots": int(len(g)),
            "far_median_of_difference": q(g["far_median"]), "far_spread_of_difference": q(g["far_spread"]),
            "whole_frame_median_of_difference": q(g["whole_median"]),
            "outer_ring_brightness": q(ro), "ring_1.25_to_1.5_brightness": q(g["ring_inner"]),
            "outer_ring_over_far_spread": q(ro / g["far_spread"]),
            "far_median_over_outer_ring": q(g["far_median"] / ro),
            "share_of_spots_far_median_above_half_outer_ring": float(np.nanmean(g["far_median"] > 0.5 * ro)),
            "share_of_spots_outer_ring_below_3_spreads": float(np.nanmean(ro < 3 * g["far_spread"])),
            "correlation_outer_ring_with_room_light": float(np.corrcoef(np.log10(np.clip(ro, 1e-5, None))[ro.notna()],
                                                                        g["ambient_share"][ro.notna()])[0, 1])}
        print(ch, json.dumps({k: (np.round(v, 4).tolist() if isinstance(v, list) else round(v, 3)) for k, v in res[ch].items()}))
    with open(os.path.join(args.out, "halo_diagnosis.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    main(p.parse_args())

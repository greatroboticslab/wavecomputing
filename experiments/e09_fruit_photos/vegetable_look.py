"""A look at the Vegetable category of the lab's data hub (4DAI). Lab notebook entry (ao). Not a planned experiment.

    python -I vegetable_look.py --data <4dai folder> --out ../../results/e09 --qc <folder outside the repository>

The category holds phone photos of leaves and of whole vegetables with a hand-held red laser pointer on them, each
sample with a health score from 1 to 5. The question was only: what does the laser spot look like on a leaf and on a
bulky vegetable? The first photo of every sample is used. Per photo:

    spot                the place where red stands highest above green and blue (after a small blur)
    red_ceiling_px      radius of the area near the spot where red is at the camera's ceiling
    red_excess_px       radius of the area near the spot where red exceeds the larger of green and blue by more
                        than 60 of 255 counts. A crude size of everything the laser tints. It was chosen after the
                        photos had been seen, and it reads zero on a spot that is washed out to white.

`kind` is set by hand from the sample's name and from what the photo shows: the zucchini, squash, eggplant and
lettuce samples are single leaves; broccoli, cauliflower, peas, potatoes and onion are whole vegetables; the radish
samples are roots, stems and leaves of one plant and are kept apart.

The photos come from a private repository of the lab. They are read from --data and never copied into this
repository; the sheet of crops written to --qc stays outside it as well. Run with python -I on downloaded photos; the
user's own packages are added back by hand below.
"""
import argparse
import json
import os
import site

site.addsitedir(site.getusersitepackages())
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw, ImageFilter  # noqa: E402

KIND = {"zucchini": "leaf", "squash": "leaf", "boston lettuce": "leaf", "eggplant": "leaf",
        "broccoli": "bulky", "cauliflower": "bulky", "sugar snap peas": "bulky", "red potatoes": "bulky",
        "sweet potato": "bulky", "white onion": "bulky", "raddish": "radish"}
HW, ZOOM, PER_ROW = 48, 3, 7


def main(args):
    t = pd.read_parquet(os.path.join(args.data, "Vegetable.parquet"))
    rows, tiles = [], []
    for k, (sid, date, data) in enumerate(zip(t["_id"].astype(str), t["date"], t["data"])):
        rec = json.loads(data) if isinstance(data, str) else dict(data)
        name = str(rec.get("Vegetable Name:", "")).strip()
        health = rec.get("Vegetable Health Status:") or rec.get("Vegetable Health:")
        folder = os.path.join(args.data, "Vegetable", sid)
        files = sorted(os.listdir(folder))
        im = Image.open(os.path.join(folder, files[0])).convert("RGB")
        blur = np.asarray(im.filter(ImageFilter.GaussianBlur(1.5)), float)
        y, x = np.unravel_index(np.argmax(blur[..., 0] - np.maximum(blur[..., 1], blur[..., 2]) + 0.2 * blur[..., 0]), blur.shape[:2])
        raw = np.asarray(im, float)
        excess = raw[..., 0] - np.maximum(raw[..., 1], raw[..., 2])
        yy, xx = np.mgrid[:raw.shape[0], :raw.shape[1]]
        near = np.hypot(yy - y, xx - x) < 0.25 * min(raw.shape[:2])
        rows.append({"sample": sid, "date": str(date)[:10], "name": name, "kind": KIND[name.lower()], "health": str(health),
                     "photos": len(files), "w": im.size[0], "h": im.size[1], "spot_x": int(x), "spot_y": int(y),
                     "red_ceiling_px": round(float(np.sqrt(np.sum((raw[..., 0] >= 250) & near) / np.pi)), 1),
                     "red_excess_px": round(float(np.sqrt(np.sum((excess > 60) & near) / np.pi)), 1)})
        if args.qc:
            crop = im.crop((x - HW, y - HW, x + HW, y + HW)).resize((2 * HW * ZOOM, 2 * HW * ZOOM), Image.NEAREST)
            d = ImageDraw.Draw(crop)
            d.rectangle([0, 0, 150, 14], fill="black")
            d.text((3, 1), f"{k} {name[:12]} h{health}", fill="white")
            tiles.append(crop)
    r = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    r.to_csv(os.path.join(args.out, "vegetable_look.csv"), index=False, lineterminator="\n")
    summary = {"samples": int(len(r)), "photos_in_the_category": int(r["photos"].sum()), "photos_looked_at": int(len(r)),
               "dates": [r["date"].min(), r["date"].max()], "kinds": {}}
    for kind, g in r.groupby("kind"):
        e = g["red_excess_px"]
        summary["kinds"][kind] = {"samples": int(len(g)), "names": sorted(set(g["name"])),
                                  "health_scores": {str(k): int(v) for k, v in g["health"].value_counts().sort_index().items()},
                                  "photo_sizes": sorted({f"{w}x{h}" for w, h in zip(g["w"], g["h"])}),
                                  "red_excess_px": {"min": float(e.min()), "median": float(e.median()), "max": float(e.max())},
                                  "red_ceiling_px": {"min": float(g["red_ceiling_px"].min()), "median": float(g["red_ceiling_px"].median()),
                                                     "max": float(g["red_ceiling_px"].max())}}
        print(f"{kind:7s} {len(g):2d} samples: red-excess radius {e.min():.1f} to {e.max():.1f} px (median {e.median():.1f}); health {summary['kinds'][kind]['health_scores']}")
    with open(os.path.join(args.out, "vegetable_look.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=1)
    if args.qc:
        os.makedirs(args.qc, exist_ok=True)
        w = 2 * HW * ZOOM
        sheet = Image.new("RGB", (PER_ROW * w, ((len(tiles) + PER_ROW - 1) // PER_ROW) * w), "white")
        for k, c in enumerate(tiles):
            sheet.paste(c, ((k % PER_ROW) * w, (k // PER_ROW) * w))
        sheet.save(os.path.join(args.qc, "vegetable_crops.jpg"), quality=90)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="folder with Vegetable.parquet and Vegetable/<sample>/<photo>")
    p.add_argument("--out", required=True)
    p.add_argument("--qc", help="folder outside the repository for the sheet of crops")
    main(p.parse_args())

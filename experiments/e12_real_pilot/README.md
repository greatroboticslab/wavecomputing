# E12: the first real pilot capture (22 December 2026), checks and a first look

Real photos. Lab notebook entry (ap). Results: [results/e12](../../results/e12). The photos are private lab data and
are not in this repository; the scripts read them from a folder outside it and keep numbers only.

The capture is the one [`capture/README.md`](../../capture/README.md) asks for, taken at the 3D scanner with its
lasers and a side camera whose exposure can be fixed: a dark room, a lasers-off photo, each laser alone at four
exposures, two photos per setting, a room-light photo, bare steel as the reference. 20 captures of 11 pieces
(steel, cardboard, a dead and a green leaf, two white 3D-printed blocks, wood, dark plastic, two packing foams,
paper). No fruit yet. A bump of the camera after the tenth capture changed the aperture, so the captures fall into
two groups that are only compared within themselves.

| Script | What it does |
|---|---|
| [`first_look.py`](first_look.py) | reads the photos: checks of the capture (files, dark photos, clipping, stale photos, exposure scale), then per spot the total light, the share beyond 25 to 100 pixels, the brightness ring by ring, the speckle contrast in single photos and how much of the pattern two photos share |
| [`summarise.py`](summarise.py) | tables per piece, the pilot's four questions, the figure (from the result file, no photo is read) |

```bash
python -P first_look.py <folder wave_pilot> --out ../../results/e12      # about 2.5 minutes on one core
python -P summarise.py --results ../../results/e12
```

`first_look.py` uses the camera's measured light scale that came with the capture (`camera_scale`), the ring trend
and beam radius of [`analyze_pilot.py`](../e05_synthetic_pilot/analyze_pilot.py), and nothing else that came with
the photos: the tables written at the rig were not read, and its numbers were compared with them afterwards.

## Results in short

Full numbers: [results/e12/summary.json](../../results/e12/summary.json), lab notebook (ap).
"Beyond 40 px" is the share of a spot's light that lands more than 40 pixels (about 1.3 mm) from its centre, out of
the light inside 250 pixels.

- **The capture is sound.** 20 captures of 40 photos; every pixel of every lasers-off photo is at black; the red
  lasers never clip at the shortest exposure and the green laser clips 4 to 214 pixels in four captures; no stale
  photo (the spot sits within 10 pixels in the two photos of a setting, the lasers are 48 pixels or more apart); the
  same area measured at two neighbouring normal-format exposures agrees within 13% (medians 0.98 and 1.06).
- **The glow depends on the material.** Bare steel 3 to 5% beyond 40 px, cardboard 4 to 7%, wood 8 to 9%, paper 6
  to 12%, the solid white plastic 18 to 21% (red) and 13 to 14% (green), the hollow white block 41 to 53%, the foams
  28 to 79%. In the scanner's old frames the glow was the same for every material (E08).
- **The lens's own share is not pinned down.** The camera returns zero below a threshold, so a dim spot can hide
  light: on the steel up to 24% of the spot's light. The strictest bound from any spot is 13% (red) and 6.5%
  (green). The hollow block and the foams are 2.5 to 7 times above it, the solid white plastic 1.4 times (red) and
  2.0 times (green), the green leaf in green 2.6 times; cardboard, wood, paper, the dead leaf in red and the dark
  plastic are not separated from the lens.
- **The green leaf.** Red light: no glow that the camera can see (0.6 and 2.3%, with up to 129 and 51% hidden, so
  not measured). Green light: 16.5% beyond 40 px. The dead leaf: 5 to 6% in red, 10% in green. One leaf of each.
  **This is not a property of the leaf** ([E14](../e14_fruit_session)): a leaf 0.2 to 0.3 mm thick cannot carry light
  that far. Most likely it went through the leaf and came back from the white table.
- **Speckle.** On steel the two photos of a setting show the same pattern, in the glowing pieces they do not, and on
  the solid white plastic they differ more the further out one looks. The product of two photos, which E05's analysis
  uses to remove camera noise, therefore reads too low in a glow. **The numbers were corrected in
  [E13](../e13_changing_pattern)** (`recheck_e12.py`, notebook (ar)): the measure used here counted the slope of a
  narrow spot as pattern. Corrected share of the pattern that the two photos have in common: steel 0.95 to 0.99, dark
  plastic (red) 0.95 to 0.98, green leaf (red) 0.89 to 0.92, solid white plastic 0.16 to 0.31. The speckle contrast on
  narrow spots (steel, leaves, cardboard, wood, dark plastic) should not be used; in the wide glows it is good to 0.05.
  E13 also found the cause: the lasers' wavelength moves while they are on.
- **The pilot's questions.** The two red lasers: shares beyond 40 px differ by a factor 1.25 in the median (worst
  3.9, the green leaf, where the light is hidden), contrast by 0.04. Two poses: factor 1.10 in the median (worst
  1.8), contrast by 0.02. Steel reads as surface light: a compact spot, the highest contrast, a pattern that holds
  still. The order of the materials is the one expected.

![Brightness against distance from the centre, group 1](../../results/e12/figs/fig1_glow_profiles.png)

## Limits

One session, 11 pieces, one or two places each: a look, not a test, and far too little to train anything. Only the
four questions were written down in advance; the 40 pixels, the grey-level window of the speckle measure and the
bounds were chosen with the photos in view. The millimetre scale rests on a printed page whose size was not
checked. Pieces higher than about 10 mm are out of focus. The camera smooths its pictures and cuts off below a
threshold, and the lasers' stability was not measured, so the speckle numbers are for comparison inside one group.

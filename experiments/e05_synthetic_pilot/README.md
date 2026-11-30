# E05: a synthetic pilot, and the analysis for the real one

Simulation only. Plan: lab notebook entry (v), committed before the full set was generated. Results: entry (w) and
[results/e05](../../results/e05). Post hoc settings and a correction of the analysis: entries (x) and (y).

Two things in one experiment:

1. **The analysis for the real pilot capture** ([`analyze_pilot.py`](analyze_pilot.py)). It reads the folders written by
   [`capture/wave_pilot_capture.py`](../../capture/wave_pilot_capture.py): finds the camera's tone curve from the
   exposure bracket, merges the exposures, subtracts the lasers-off frames, divides surface print out with the lit
   frame, and gives the speckle contrast K^2 and the brightness in rings around the spot (as M against a bare-metal
   reference).
2. **A synthetic pilot** ([`make_synthetic.py`](make_synthetic.py), [`run_e05.py`](run_e05.py)). E04's simulator makes
   240 objects of six made-up material classes, each with its own looks (brightness, stray light, surface print), and
   records them under ten camera settings. Every setting goes through the analysis above, and a linear readout is
   tested on objects whose material parameters were never in training: does it name the class regardless of looks, and
   which camera settings does it need?

| Script | What it does |
|---|---|
| [`analyze_pilot.py`](analyze_pilot.py) | the pilot analysis (functions on arrays, and a command for a folder of captures) |
| [`make_synthetic.py`](make_synthetic.py) | synthetic objects, looks, camera settings; features of every object under every setting; `--write-pilot` also writes captures as files |
| [`run_e05.py`](run_e05.py) | scoring as planned in (v): analysis against the truth, readouts, the looks test, the camera settings |
| [`figures_e05.py`](figures_e05.py) | figures from the result file |
| [`check_centre.py`](check_centre.py) | where the analysis puts the centre of a clipped spot, before and after the correction of (x) |

Run from this folder (needs the kernel of E04 in `data/e04`):

```bash
python -P make_synthetic.py --kernel ../../data/e04/kernel_rayleigh_n1.npz --out ../../data/e05 --part 0/2 --write-pilot 1
python -P make_synthetic.py --kernel ../../data/e04/kernel_rayleigh_n1.npz --out ../../data/e05 --part 1/2 --write-pilot 1
python -P run_e05.py --data ../../data/e05 --out ../../results/e05
python -P figures_e05.py --results ../../results/e05
python -P analyze_pilot.py ../../data/e05/pilot --out ../../data/e05/pilot_results --reference "metal|metal0|0"
```

The two parts take about 15 minutes each on a 6-core desktop and can run side by side.

Classes (made-up parameter sets, not measured materials): bare metal (surface light only); "strong", "medium" and "weak"
volume scatterers (transport length 0.05 or 0.08, 0.2 or 0.3, 0.8 or 1.2 mm, each at two absorptions, 0 to 15% surface
light); "strong glossy" and "medium glossy" (the same with 30 to 50% surface light). A scene is one combination of
transport length and absorption; the test always leaves a whole scene out.

Camera settings: the pilot's standard (beam radius 20 pixels, grain 3 pixels, three exposures 8 times apart, two frames,
lasers-off and lit frames, lossless 8-bit with a tone curve, multimode laser), then one change at a time (single-frequency
laser; beam radius 10, 5, 2.5 pixels; one exposure; one exposure 40 times over; one frame; JPEG), and a Kinect-like
setting.

Limits: one laser, one pose, a circular beam and one rig for all objects; Rayleigh scatterers; the print multiplies
laser and room light alike. The accuracies are an upper bound for real data and a statement about what the camera and
the analysis must do.

## Results in short

Balanced accuracy on objects of unseen scenes, chance 0.167; ridge on the ring profile and the ring speckle unless
said otherwise. Full numbers: [results/e05](../../results/e05), lab notebook (w), (x), (y).

- The analysis against the known answer: speckle contrast per ring within 6% in the median, brightness profile within
  3%.
- Standard setting 0.80, boosted trees 0.93, controls (total brightness, print contrast) 0.27. Trained only on bright
  objects without print and tested on the others: 0.72. On 30 objects instead of 240: 0.57.
- Beam radius 10 pixels 0.84, 5 pixels 0.78, 2.5 pixels 0.47. One frame 0.77, JPEG 0.75, one unclipped exposure 0.76,
  single-frequency laser 0.74.
- A clipped core: one exposure 40 times over (clipped out to 0.4 to 1.0 beam radii) 0.78; 400 times over (1.1 to 2.5
  beam radii, as in the scanner's frames) 0.74, trees 0.74.
- Scanner-like frames (one frame, JPEG, a grain of one pixel, 400 times over) at the scanner's spot sizes of 5 and 10
  pixels: 0.61 and 0.66; on 30 objects 0.50 and 0.55. The existing scanner files are at chance, so these camera limits
  do not explain their failure.

## Post hoc settings and a correction (entries (x), (y))

```bash
python -P make_synthetic.py --kernel ../../data/e04/kernel_rayleigh_n1.npz --out ../../data/e05 --part 0/2 --conditions extra
python -P make_synthetic.py --kernel ../../data/e04/kernel_rayleigh_n1.npz --out ../../data/e05 --part 1/2 --conditions extra
python -P run_e05.py --data ../../data/e05 --out ../../results/e05 --extra
```

The planned Kinect-like setting used a beam radius of 2.5 pixels and clipped the core less than the scanner's frames
do; the extra settings repeat it at 5 and 10 pixels and with the core clipped as far as in the scanner's frames. The
first run of them showed an error in `analyze_pilot.py`: clipped pixels counted as dark when the spot centre was
searched, so the centre of a spot clipped beyond about half a beam radius landed on the rim of the clipped area (off
by 1 to 3 beam radii at 400 times over). Clipped pixels now count as the brightest part of the spot. Settings without
clipped pixels are not affected: recomputed on the same frames with the corrected code, eight of the ten planned
settings come out identical value for value, and the two with a clipped core change (one exposure 40 times over 0.74
to 0.78, Kinect-like 0.27 to 0.36; entry (y)).

Which result file is which: [results/e05/summary.json](../../results/e05/summary.json) is the run as planned (old
centre finder); [results/e05_corrected_centre](../../results/e05_corrected_centre) is the same table from the corrected
code, with the figures; [results/e05/summary_posthoc.json](../../results/e05/summary_posthoc.json) holds the settings
added after the plan.

```bash
python -P make_synthetic.py --kernel ../../data/e04/kernel_rayleigh_n1.npz --out ../../data/e05_corrected --part 0/2
python -P make_synthetic.py --kernel ../../data/e04/kernel_rayleigh_n1.npz --out ../../data/e05_corrected --part 1/2
python -P run_e05.py --data ../../data/e05_corrected --out ../../results/e05_corrected_centre
python -P figures_e05.py --results ../../results/e05_corrected_centre --posthoc ../../results/e05/summary_posthoc.json
```

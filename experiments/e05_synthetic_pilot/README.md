# E05: a synthetic pilot, and the analysis for the real one

Simulation only. Plan: lab notebook entry (v), committed before the full set was generated. Results: entry (w) and
[results/e05](../../results/e05).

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

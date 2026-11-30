# E06: the pilot analysis and E05's readout on the existing 3DAI frames

Plan: lab notebook entry (z), committed before any readout was fitted with the real labels. Results: entry (ab) and
[results/e06](../../results/e06). A correction found on the way (the scanner's beam is about half as wide as E03 took it
to be) and two post hoc steps: entry (aa) for the plan, (ac) for the results.

The question. E03 tested its own wave features on the scanner's frames (a model fit and one speckle number per spot)
and found chance. E05's simulation of frames with the scanner's limits still scored well with other features: the
brightness and the speckle contrast in rings around the spot. So were the features the reason E03 failed? Here the real
frames go through the simulation's analysis ([`analyze_pilot.py`](../e05_synthetic_pilot/analyze_pilot.py)) and the
simulation's readout, and the result is set against what the simulation predicts for a set built like the real one.

| Script | What it does |
|---|---|
| [`run_e06.py`](run_e06.py) `extract` | every usable laser spot through `analyze_pilot.analyze` (one frame, lasers-off frame subtracted, 13 rings); no labels |
| [`run_e06.py`](run_e06.py) `twin` | the simulation's prediction for a set shaped like the real one: 31 simulated objects in five classes of 16, 8, 3, 2 and 2 |
| [`run_e06.py`](run_e06.py) `score` | ridge (and boosted trees) on the ring features, leave one object out, shuffled labels; the comparison with the twin; a readout trained on the simulation and applied to the real spots; E03's validity checks |
| [`diagnose_halo.py`](diagnose_halo.py) | no labels: what the subtraction of the lasers-off frame leaves far from the spot, its noise, and the outermost ring against that noise |
| [`figures_e06.py`](figures_e06.py) | the figures |

Run from this folder (frames from `fetch_3dai_laser.py` of E02; E03's spot table and E05's simulated features in `data/`):

```bash
IM=C:/Users/adain/wavecomputing_data/3dai/6556bec6898e/dataset/images
LF=../../data/3dai/6556bec6898e/dataset/laser_features.csv
python -P run_e06.py extract --features $LF --images $IM --e03 ../../data/e03 --out ../../data/e06
python -P run_e06.py twin --e05 ../../data/e05 --out ../../results/e06
python -P run_e06.py score --features $LF --images $IM --e03 ../../data/e03 --e02 ../../data/e02/features_3dai.csv \
    --e05 ../../data/e05 --data ../../data/e06 --out ../../results/e06
python -P diagnose_halo.py --features $LF --images $IM --data ../../data/e06 --out ../../results/e06
python -P figures_e06.py --results ../../results/e06 --data ../../data/e06 --e05 ../../data/e05
```

`score --shuffle-labels` is a dry run of the scoring code with the materials dealt at random among the objects; it was
run once before the plan was committed, so that no real result was seen early.

The post hoc steps of (aa): the real frames at the corrected beam radii, and the simulation as the frames were really
taken (a beam of 3.3 or 5 pixels, room light on).

```bash
python -P run_e06.py extract --beam "ch1=3.3,ch2=5.0" --name _corrected_radii --features $LF --images $IM \
    --e03 ../../data/e03 --out ../../data/e06
cd ../e05_synthetic_pilot
python -P make_synthetic.py --kernel ../../data/e04/kernel_rayleigh_n1.npz --out ../../data/e05 --part 0/2 --conditions measured
python -P make_synthetic.py --kernel ../../data/e04/kernel_rayleigh_n1.npz --out ../../data/e05 --part 1/2 --conditions measured
python -P run_e05.py --data ../../data/e05 --out ../../results/e06 --measured
cd ../e06_pilot_analysis_3dai
python -P run_e06.py twin --e05 ../../data/e05 --out ../../results/e06
python -P run_e06.py score --name _corrected_radii --measured --primary-only --features $LF --images $IM \
    --e03 ../../data/e03 --e02 ../../data/e02/features_3dai.csv --e05 ../../data/e05 --data ../../data/e06 --out ../../results/e06
```

## Results in short

Object-level balanced accuracy over 31 objects in 5 materials, each object left out in turn; chance 0.20. Full numbers:
lab notebook (ab), (ac).

- **As planned.** Ridge on the ring profile and the ring speckle: 0.14 (red laser 1), 0.21 (red laser 2), 0.10 (three
  lasers together); none above shuffled labels. The simulation's twin of the real set (31 objects, classes of 16, 8,
  3, 2 and 2) gives a median of 0.51 and 0.55 and falls below the real values in under 1% of its draws. All four
  predictions held. The features were not the reason E03 failed.
- **The test works.** With the materials dealt at random it gives 0.08 to 0.21; on simulated features in the real
  set's shape the same code gives 0.51 and 0.54.
- **The ring features on the real frames.** The share of their variance between materials is 0.06 to 0.08 (0.13 is no
  signal, the simulation has 0.5 to 0.7); a quarter to a third of it follows the object's look at the spot. A readout
  trained on the simulation ranks the real metal objects barely above the rest (area under the curve 0.57 and 0.60).
- **Found without labels.** The scanner's beam is about half as wide as E03 took it to be (a radius of about 3.3 pixels
  for red 1, at most 5 for red 2): E03's rule measured how far the spots are overexposed. With the lasers off, the
  room light at the spot is half the level at which a pixel clips. The outermost ring holds only 1.5 to 3 times the
  pixel noise of the frame difference. The glow around the real spots falls off far more slowly than any simulated one.
- **Post hoc, at the corrected radii.** The real frames stay at chance (0.08, 0.23, 0.14). The simulation with the real
  beam size is still at 0.60 in a dark room and drops to 0.40 (3.3 pixels) and 0.49 (5 pixels) with the room light on;
  its twin of the real set gives 0.35 and 0.38. Red laser 2 falls inside that range, red laser 1 below it. So the
  camera and the way the frames were taken explain a good part of the failure, the room light most of all, and not
  everything: the glow around the real spots is still not reproduced. That is E07.

Figures: [fig1](../../results/e06/figs/fig1_real_against_twin.png) (the readout against the twin),
[fig2](../../results/e06/figs/fig2_real_against_simulated_rings.png) (ring by ring, real against simulated),
[fig3](../../results/e06/figs/fig3_corrected_radii_against_twin.png) and
[fig4](../../results/e06/figs/fig4_corrected_radii_against_as_measured.png) (the same at the corrected radii, against
the simulation with the real beam size and room light).

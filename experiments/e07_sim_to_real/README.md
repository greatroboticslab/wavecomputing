# E07: a camera for the simulation, fitted to the real frames

Plan: lab notebook entry (ad), committed before any fit. Results: entry (ae) and [results/e07](../../results/e07).

Dr. Zhang asked (30 November) to let the real images guide the simulation until it generates scattering close to the
real photos. E06 had measured where E05's simulated frames differ from the scanner's: the beam is 3.3 and 5 pixels in
radius, the room light is on, and around every real spot there is a glow that the simulated materials do not make. E07
gives the simulated camera those things and fits it to the real frames, without labels.

The camera, per object: an exposure drawn between two bounds; room light; a glow (a share g of the laser light spread
by a wide kernel (1 + r²/r0²)^(-p/2)); shot noise for a fitted full well; 8 bits with a tone curve; JPEG. It is fitted
to label-free statistics of the real spots (per ring: how often a value exists, and the quartiles of the brightness and
of the speckle number; the quartiles of the clipped radius) on half of the simulated scenes, and checked on the other
half.

| Script | What it does |
|---|---|
| [`cache_objects.py`](cache_objects.py) | E05's 240 simulated objects as noise-free images at beam radii of 3.3, 5 and 10 pixels, so that only the camera changes |
| [`sim2real.py`](sim2real.py) `targets` | the statistics of the real frames that the camera is fitted to (no labels) |
| [`sim2real.py`](sim2real.py) `fit` | random search and coordinate steps over the eight camera parameters; the same without a glow |
| [`sim2real.py`](sim2real.py) `check` | on the kept-out scenes: the mismatch, and how well a classifier tells simulated spots from real ones |
| [`sim2real.py`](sim2real.py) `readout` | E05's readout on the fitted frames, and with one thing changed at a time (room light, exposure bracket, frames, sensor, glow) |
| [`what_gives_it_away.py`](what_gives_it_away.py) | which single numbers still separate simulated spots from real ones |
| [`figures_e07.py`](figures_e07.py) | the figures |

Run from this folder (needs E04's kernel, E06's extraction at the corrected radii, and the 3DAI frames):

```bash
IM=C:/Users/adain/wavecomputing_data/3dai/6556bec6898e/dataset/images
LF=../../data/3dai/6556bec6898e/dataset/laser_features.csv
python -P cache_objects.py --kernel ../../data/e04/kernel_rayleigh_n1.npz --out ../../data/e07 --part 0/2
python -P cache_objects.py --kernel ../../data/e04/kernel_rayleigh_n1.npz --out ../../data/e07 --part 1/2
python -P sim2real.py targets --e06 ../../data/e06 --out ../../results/e07
python -P sim2real.py fit --cache ../../data/e07 --out ../../results/e07 --trials 300 --sweeps 30
python -P sim2real.py check --cache ../../data/e07 --e06 ../../data/e06 --e05 ../../data/e05 --out ../../results/e07
python -P sim2real.py readout --cache ../../data/e07 --out ../../results/e07 --n-rep 300
python -P what_gives_it_away.py --cache ../../data/e07 --e06 ../../data/e06 --out ../../results/e07
python -P figures_e07.py --cache ../../data/e07 --e06 ../../data/e06 --images $IM --features $LF --results ../../results/e07
```

## Results in short

- **The fit.** The real frames call for a glow: 17% of the laser light spread almost flat over the window, a noisy
  sensor, and exposures 30 to 7,000 times over. The mismatch with the real frames falls to about a seventh of what it
  was with the camera as measured in E06; the best camera without a glow stays 2.4 times farther off.
- **How close.** Ring by ring the fitted simulated spots follow the real ones
  ([fig2](../../results/e07/figs/fig2_rings_real_and_fitted.png)). A classifier still tells simulated from real at 0.93
  and 0.89 (0.98 before the fit; 0.5 would be "cannot tell"). What gives them away: real spots sit on real scenes
  with edges and print, their cores are smaller and not round, and an object that is bright in room light is bright
  under the laser too ([fig1](../../results/e07/figs/fig1_real_and_simulated_spots.png)).
- **The fitted simulation reproduces the failure of the real frames.** For a set of our size and shape it predicts 0.27
  (chance 0.20), and the real results (0.08 and 0.23) lie inside its range.
- **What to change, in that simulation** ([fig3](../../results/e07/figs/fig3_tell_apart_and_readout.png); 240 objects,
  six made-up classes, chance 0.17). As the scanner takes its frames: 0.31 and 0.25. Room light off: 0.46 and 0.39.
  Exposures bracketed: 0.42 and 0.55. Both: 0.56 and 0.66. With two frames and no JPEG: 0.59 and 0.76; with a quiet
  sensor too: 0.66 and 0.78. The glow itself costs little.
- **Limits.** The classes are made up and no labels were used in the fit: this says what frames like ours can carry,
  not how real materials behave. The step that follows is to put the simulated laser light onto the real lasers-off
  frames, so that the scene comes from the photographs.

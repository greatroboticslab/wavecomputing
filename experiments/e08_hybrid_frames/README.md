# E08: simulated laser light on the real lasers-off photographs

Plan: lab notebook entry (af), committed before any hybrid frame was rendered. Results: entry (ag) and
[results/e08](../../results/e08).

Dr. Zhang asked (30 November) for simulated scattering "almost identical to the real photos". E07 fitted a simulated
camera to the real frames; a classifier could still tell its spots from real ones, because a simulated spot sits on an
even ground and a real one sits on a real scene. Here the photographs supply the scene.

Every scan has a frame of the 940 nm laser, which the colour camera barely sees. It is a second lasers-off photograph
of the scene, with its own noise and its own JPEG compression. The simulated laser light of one of E07's objects is
added to that frame at the place of a real spot, with the exposure of that real spot, the frame is compressed again
with the files' own JPEG tables, and the result is analysed against the scan's real lasers-off frame exactly like a
real spot. Four generators, each one step closer to the photographs:

| Generator | What it takes from the real photographs |
|---|---|
| E07 | nothing but ring statistics: simulated scene, fitted camera |
| A1 | the scene, the noise and the exposure; the laser light is E07's, red plane only |
| A2 | also the surface's pattern under the spot and the colour response of the camera (white core, pink glow) |
| A3 | also the stray light: the average shape of the real spots, measured by stacking them, replaces E07's formula |

| Script | What it does |
|---|---|
| [`hybrid.py`](hybrid.py) `pack` | cuts the neighbourhood of every usable real red spot out of the laser's own frame, the 940 nm frame and the lasers-off frame, on the files' JPEG block grid; no labels |
| [`hybrid.py`](hybrid.py) `measure` | what the real photographs say without labels: the rings with zero laser power, the colour response, whether the light around a spot follows the surface's pattern, the common spot shape from a stack of all real spots |
| [`hybrid.py`](hybrid.py) `make` | the hybrid frames of A1 to A3 and their ring features; what is measured or fitted for one half of the real objects comes from the other half |
| [`hybrid.py`](hybrid.py) `tell` | real against generated: how well a classifier tells them apart |
| [`hybrid.py`](hybrid.py) `readout` | E05's readout on the hybrids (simulated classes on real photographs) and the twin of the real set |
| [`pattern_by_distance.py`](pattern_by_distance.py) | added after the planned results: the surface-pattern test farther out, with intervals |
| [`figures_e08.py`](figures_e08.py) | the figures |

Run from this folder (needs E06's extraction at the corrected radii, E07's cache and fit, and the 3DAI frames):

```bash
IM=C:/Users/adain/wavecomputing_data/3dai/6556bec6898e/dataset/images
LF=../../data/3dai/6556bec6898e/dataset/laser_features.csv
python -P hybrid.py pack --features $LF --images $IM --e06 ../../data/e06 --data ../../data/e08
python -P hybrid.py measure --data ../../data/e08 --out ../../results/e08
python -P hybrid.py make --data ../../data/e08 --cache ../../data/e07 --e07 ../../results/e07 --out ../../results/e08
python -P hybrid.py tell --data ../../data/e08 --cache ../../data/e07 --e07 ../../results/e07 --out ../../results/e08
python -P hybrid.py readout --data ../../data/e08 --cache ../../data/e07 --out ../../results/e08
python -P pattern_by_distance.py --data ../../data/e08 --cache ../../data/e07 --results ../../results/e08
python -P figures_e08.py --data ../../data/e08 --cache ../../data/e07 --results ../../results/e08 --e07 ../../results/e07
```

## Results in short

Full numbers, the eight predictions (two held, two held in part, four missed) and the deviations from the plan: lab
notebook (ag).

- **Closer, not almost identical** ([fig3](../../results/e08/figs/fig3_real_against_generated.png)). How well a
  classifier tells generated spots from real ones by the ring measurements (1 = always, 0.5 = cannot tell; red laser 1
  and 2): E07's simulation 0.89 and 0.86; A1 0.84 and 0.76; A2 0.76 and 0.73; A3 0.78 and 0.75. Two halves of the real
  spots against each other give 0.52 and 0.44. With ten more numbers about shape, colour and surface pattern the
  hybrids are told apart at 0.95 and 0.92.
- **What it looks like** ([fig1](../../results/e08/figs/fig1_real_and_hybrid_spots.png)). On bright surfaces a real
  spot and the hybrid at the same place are hard to tell by eye. On dark objects the real core is white in a deep red
  glow and the hybrid's is pink. Real cores are crisper and not round.
- **What still gives a hybrid away.** The variance inside a ring is 2 to 9 times larger in the real spots; the colour of
  the glow varies from spot to spot; a single real spot differs from the average spot by about a factor of 2 in
  brightness at a given place. The simulated objects are flat and lit head-on.
- **The average real spot** ([fig2](../../results/e08/figs/fig2_measured_spot_shape.png)), stacked from 79 spots per
  laser, falls 4.8-fold and 3.1-fold between 1.5 and 3.4 beam radii, where the simulated materials before any camera
  fall 8-fold to 150-fold. The first red laser's spot is stretched sideways.
- **The glow behaves like stray light made in the camera.** Between 1.5 and 9 beam radii the laser light does not
  follow the surface's pattern (slope +0.11 and -0.06 at 1.5 to 3.5 beam radii). Hybrids whose stray light is made in
  the lens return the same (0.22 and 0.11); hybrids whose glow lies on the object return two to four times more (0.57
  and 0.33), outside the real intervals at every distance. E07 could not tell the two apart. If the glow is the
  camera's, the rings beyond 1.5 beam radii mostly hold the same kernel for every material, which fits the absence of
  any material signal in E06. A bare-metal reference measures that kernel.
- **Simulated materials on real scenes read out at chance for a set like ours**
  ([fig4](../../results/e08/figs/fig4_readout_on_hybrids.png)). The twin of our 31 objects gives 0.21 and 0.19 against
  a chance of 0.20, with the real 0.08 and 0.23 inside its range. With all 240 simulated objects: 0.24 and 0.30
  against a chance of 0.17.
- **Limits.** The exposure of every hybrid is copied from a real spot. The materials are the six made-up classes. The
  pattern test cannot rule out light that travels inside a material under its surface. The colour model is crude. One
  exposure with the room light on: what a dark room or bracketed exposures would give stays with E07's simulation and
  with the pilot capture.

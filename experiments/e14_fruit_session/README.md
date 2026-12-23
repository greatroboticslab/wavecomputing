# E14: before the fruit session, what the camera can show and what can fool us (22 December 2026)

Preparation for the next session at the scanner, from the photos of [E12](../e12_real_pilot) and a simulation. Lab
notebook entries (av), the plan, and (aw), the results. Results: [results/e14](../../results/e14). **There is no fruit
in the data yet.** What is said about fruit below is a model with textbook values. It says how to measure, not what
fruit does. The plan that follows from it is [docs/FRUIT_SESSION.md](../../docs/FRUIT_SESSION.md).

![Where the light of a spot changes; compare two places on one fruit; dead pieces look alive](../../results/e14/figs/fig1_fruit_session.png)

*a, simulated red spot on fruit flesh: the brightness of each ring against firm flesh. Grey: where 8 of 10 firm fruits
lie if absorption and scattering differ by 20% from fruit to fruit. b, how often a linear discriminant tells the changed
flesh from firm flesh after 40 training fruits. Open: one place per fruit. Filled: the same place compared with a sound
place on the same fruit (the two places differ by 10% among themselves). c, real photos of dead pieces: how much the
speckle pattern changes in 0.3 s because the laser's wavelength moves (E13).*

| Script | What it does |
|---|---|
| [`fruit_camera.py`](fruit_camera.py) | simulated fruit flesh seen through the measured beam, lens, scale and threshold; accuracy by kind of change, by how much fruits differ, by number of fruits, and with a sound place on the same fruit |
| [`false_activity.py`](false_activity.py) | real photos: 1 minus the match of two photos 0.3 s apart, for every piece and laser; and how far the green light spreads on the leaf |
| [`figures.py`](figures.py) | the figure |

```bash
python -P fruit_camera.py --out ../../results/e14                              # no photos needed, about 15 seconds
python -P false_activity.py --cache <cache folder of E13> --out ../../results/e14
python -P figures.py --results ../../results/e14
```

## 1. The leaf's green glow is not the leaf's

Under the green laser the green leaf has 11.6% of its light more than 2 mm from the beam; bare steel has 1.3 to 1.7%.
A sheet of 0.2 to 0.3 mm can carry less than 0.01% of the light that far (E11's model). So the glow comes from
somewhere else. The lens explains 1 to 2 of the 11.6%. The likely source of the rest is the white table under the
leaf: light goes through the leaf, spreads in the table and comes back. This was not tested; a leaf on black card would
test it. Until then E12's number for the green leaf (16.5% beyond 1.3 mm) says nothing about the leaf.

## 2. Dead pieces show "activity" on this rig

Papers on apples film the speckle under a red laser and take 1 minus the match of two frames as the activity of the
tissue ([Adamiak et al. 2012](https://www.mdpi.com/1424-8220/12/3/3215)). The same number for our dead pieces, two photos
0.3 s apart, at 0.5 to 1 mm and at 3 to 5 mm from the beam (one number: too dark further out):

| Piece | Laser 1 (red) | Laser 2 (red) | Laser 4 (green) |
|---|---|---|---|
| Steel | 0.03 | 0.02 | 0.03 |
| Cardboard | 0.07 | 0.03 | 0.43, 0.60 |
| Wood | 0.05 | 0.09 | 0.78 |
| Hollow white block | 0.40, 0.75 | 0.38, 0.81 | 0.10 at 1 to 2 mm, 0.33 |
| Solid white block | 0.31, 0.93 | 0.34, 0.92 | 0.18 at 1 to 2 mm, 0.76 |

With the plain correlation of a 3 x 2 mm window, as those papers use it, the bright spot hides most of this: 0.01 to 0.11 on
the white blocks when the window lies on the spot, 0.06 to 0.49 when it lies beside it. A film of a fruit from this
rig therefore needs a laser that stays on and the same film of a dead block that glows, before and after.
[`capture/pattern_film.py`](../../capture/pattern_film.py) does that and says after each film of the block whether the laser is
steady.

## 3. Fruit through this camera (simulated)

The rule, written down before: a change counts as visible at 90% or more when fruits differ by 20%, as not visible below 70%.

| Change of the flesh (red light) | One place per fruit, fruits differ by 10 / 20 / 30% | Against a sound place on the same fruit | By the rule |
|---|---|---|---|
| Soft (scattering halved) | 100 / 94 / 86 | 97 | visible |
| Bruised (scattering x 0.68) | 94 / 78 / 72 | 86 | in between |
| Slightly browned (absorption x 2) | 99 / 91 / 83 | 96 | visible, only with the amount of light |
| Browned (absorption x 10) | 100 / 100 / 100 | 100 | visible |

- **Where to look.** Soft flesh is dimmer within 1.5 mm of the beam and brighter beyond 4 mm. Browned flesh loses the light
  far out first. Within 1.5 mm a skin that shines more or less does the same as a change of the flesh, so the far
  rings matter.
- **Two places on one fruit.** The differences between fruits fall out. The gain is largest for the hardest case. This was
  added after the rule was judged; the number depends on how much two sound places on one fruit differ (5%: 96 for the
  bruise, 10%: 86), and nobody has measured that here.
- **Before and after on the same places.** Better still: photograph two places on each apple, bruise one, photograph both
  again. One number per place is then enough, Q = log(mean light 3.2 to 5.1 mm out / mean light 0.7 to 1.2 mm out). In
  400 simulated sessions with ten apples the bruise is found in 96 to 100%, and something that is not there in 5 to 6%
  (two-sided t test at 5%; every place put back within 10 or 5%). On the real white blocks of the pilot two places differ by
  0.01 to 0.12 in Q; the simulated bruise moves it by 0.29. This is the session of
  [docs/FRUIT_SESSION.md](../../docs/FRUIT_SESSION.md).
- **Keep the amount of light.** The shape of the curve alone gives 85 instead of 91 on slightly browned flesh. The amount is
  usable only if the aperture and the lasers stay as they are, which a reference block in every series checks.
- **The four exposures are enough.** The camera's threshold costs about 1 point at most. Firm flesh is seen in full out to 6.6 mm.
- **How many.** 20 fruits give 77 to 93 on the three hard cases, 40 give 80 to 94, 160 give 82 to 95. More than 40 fruits
  buy little; more places per fruit buy more.

## Limits

The flesh values come from a textbook and, for the bruise, from the summary of one paper at another wavelength. The skin is a
mirror-like share of the beam and nothing else: no wax, no pores, no colour. Real skins of oranges and apples absorb and
scatter on their own. Only red light was simulated. The scatter from place to place is that of plastic and foam. One leaf
of each kind was photographed.

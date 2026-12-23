# E13: why the speckle pattern changes inside a glow (22 December 2026)

Real photos, the same capture as [E12](../e12_real_pilot). Lab notebook entries (aq) to (au). Results:
[results/e13](../../results/e13). The photos are private lab data and are not in this repository; the scripts read
them from a folder outside it and keep numbers only.

E12 found that two photos taken 0.3 s apart show the same speckle pattern on steel and different patterns inside a
glow. This experiment asks why: **is it the laser, or is it the piece?** No new photo was needed.

**Answer: the laser.** Its wavelength moves by a few picometres while it is switched on. Light that wanders through
the inside of a piece travels a longer way than light that bounces off the surface, and the longer the way, the more
its pattern feels a change of the wavelength. Steel sends the light straight back, so steel does not show it.

![The pattern goes on where it stopped; the course belongs to the laser; the change grows with distance](../../results/e13/figs/fig1_goes_on.png)

*a, laser 2 on the two white blocks: each point is one comparison of two photos. The most alike are photo 2 of one
switch-on and photo 1 of the next, 5 to 6 s later. b, one hidden number per photo describes the matches; for laser 2
it runs the same way on both blocks. c, the change of the pattern against the distance from the beam: a change of the
piece made by the light itself cannot grow like that.*

| Script | What it does |
|---|---|
| [`changing_pattern.py`](changing_pattern.py) | the measure (how alike two speckle patterns are, with the spot's own shape divided out), its self-test, tests 1 and 2, the match by distance, the zero of the measure |
| [`recheck_e12.py`](recheck_e12.py) | shows that E12's measure counted the slope of a narrow spot as pattern, and gives the corrected numbers |
| [`theory.py`](theory.py) | diffusion theory with a change of wavelength: test 3, and its check against a random walk |
| [`one_number.py`](one_number.py) | test 4: is one hidden number per photo enough? Self-test on synthetic photos, then the real ones |
| [`laser_or_piece.py`](laser_or_piece.py) | test 5: a random walk of photons that scores a change of the wavelength and a change of the piece on the same paths |
| [`hollow.py`](hollow.py) | the same for the hollow block as it is: wall, air, wall |
| [`figures.py`](figures.py) | the figure |

```bash
python -P changing_pattern.py selftest --out ../../results/e13                      # no photos needed
python -P changing_pattern.py switch <folder wave_pilot> --out ../../results/e13    # also: stay, rings, null, cache
python -P one_number.py selftest --out ../../results/e13                            # no photos needed, about a minute
python -P one_number.py real --cache <cache folder> --out ../../results/e13
python -P laser_or_piece.py --out ../../results/e13                                 # from the result files, about a minute
python -P hollow.py --out ../../results/e13
```

## The tests, with the rules written down before each one

| Test | Rule | Result |
|---|---|---|
| 1. Two photos at the same delay after switch-on against two at different delays (solid block) | all 6 spots more alike at the same delay = laser | **not settled**: 3 of 6. The delay matters on 19 of 24 comparisons on rigid blocks and on 0 of 13 on steel, but the sign depends on the laser |
| 2. A laser that stays on: does the change slow down? | the last three steps under half of the first three, on 2 of 3 lasers | **not met**: 1.3, 0.51, 1.9. Laser 2 slows down steadily, laser 1 makes one jump, laser 4 jumps and returns |
| 3a. The same one of the two red lasers changes more on every glowing piece | 7 of 8 | **met**, 7 of 8 |
| 3b. Diffusion theory with one change of wavelength fits the solid block | within 0.1, two poses within a factor 1.5 | **failed**: a uniform thick block does not describe its brightness |
| 4. One hidden number per photo explains all matches | P1: within 1.25 of the free fit on 9 of 12. P2: going back is needed on 6 of 12. P3: laser 2 goes on where it stopped, 7 of 8 | P1 **not met**, 4 of 11 (the self-test shows that the limit was too strict: 35 of 72 synthetic sets that do have one number pass it, 0 of 24 with two). P2 **met**, 7 of 11. P3 **met**, 8 of 8 |
| 5. Growth of the change from about 3 to 7 mm: can a change of the piece where the light falls reach it? | out if its largest growth is below the smallest measured one | **out**: at most 1.28 against 2.23, 2.38 and 6.88. A change of the wavelength gives 1.95 to 3.21 |
| The hollow block with its hollow | growth 5.2 to 8.6 with the wall taken from the brightness | **not met**: 3.4. The hollow explains part of the extra growth, not all |

The answer rests on tests 4 and 5, on laser 4's returns in test 2, and on the two red lasers behaving differently on
the same block 2 to 3 mm apart. The foams also move by themselves; that part is theirs.

## What it means

- **For the ring brightness, no harm.** The pattern averages out faster when it changes, so several photos per setting
  give a smoother curve.
- **For the two-photo product that removes camera noise** (E05's analysis): it reads too low in a glow. Do not use it there.
- **As a new signal.** How fast the pattern changes with distance tells how far the light has travelled inside, which
  brightness alone does not. To use it, the change of the wavelength has to be known: a block of uniform white plastic
  of known thickness in every series would be the ruler.

## Limits

One session, three lasers, two rigid glowing blocks. The wavelength itself was not measured; the picometres come from
models that do not fit every block, and are not to be used. Tests 1 to 3 did not come out as planned, and test 4 grew out
of their results; its rules and those of test 5 were written down before they were computed.

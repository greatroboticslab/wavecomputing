# Wave computing

Lasers are waves. How a surface reflects and scatters laser light depends mostly on what it is made of, not on the
object's shape. If that holds, a few lasers can recognise the material of many different objects, including objects
never seen before. The long-term aim is learning driven by wave physics that needs few or no labels: self-supervised
and contrastive learning first, quantum-inspired learning later.

This repository starts from the AGAI pipeline (`greatroboticslab/AGAI`): its models, and above all its way of testing
them. Test objects are never seen in training, every plan is written down before it is scored, and every result is
reported.

## Data

| Source | What it records | Size | Labels |
|---|---|---|---|
| 3DAI scanner | 4 lasers (635, 635, 940, 530 nm), RGB camera, Kinect infrared and depth, projector height map, one plain photo per scan | 35 objects, 80 scans with laser features | material, surface, transparency |
| Robotic arm | photos of objects with the arm's laser dot on them | 1,705 labelled images in the repo, 1,786 in the latest Roboflow export; about 2,000 more unlabelled (the arm's author, 20 November) | box per object, labelled object + material + colour |
| Others | spectrometer spectra, laser interferometry, soil-moisture images | see the inventory | |

Versions, counts and known problems: [docs/DATA.md](docs/DATA.md).

## How the AGAI pipeline carries over

| AGAI (strawberry plants) | Here (laser) |
|---|---|
| Leak-free split: near-duplicate photos grouped, test images from plants never seen in training | Split by object and capture session, so a test object is never in training |
| Classifier (SigLIP 2, ResNet-50) | Material classifier on laser readings, and on the laser spot in photos |
| Part detector (RF-DETR) | Laser-spot and object detector (the arm project already trains RF-DETR and YOLO) |
| Report writer with claim checks | A short explanation of each material call that may cite only measured laser features |
| Calibration and abstention gate | Abstain when a reading is unreliable (saturated spot, a laser that did not fire) |
| Teacher labels and self-consistency checks | Self-supervised and contrastive pretraining on the unlabelled captures, a small labelled set for testing |
| Lab notebook, plans before scoring | The same: [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) |

## Plan

1. **E01 (now).** From the 3DAI laser readings alone, name the material of objects the model never saw, and compare
   with a plain photo of the same objects. [experiments/e01_material_unseen_objects](experiments/e01_material_unseen_objects)
2. **Robotic-arm images.** The arm project's own audit found that 55% of its validation photos are near-copies of
   training photos. Rebuild the split by capture session, then name the material from the laser spot on unseen
   objects. Label the new captures (Dr. Zhang asked for help with this).
3. **Labels from the data itself.** Self-supervised and contrastive pretraining on every unlabelled laser capture,
   tested on the labelled objects.
4. **Wave physics.** Build what is known about scattering, speckle and wavelength into the model.

## Status

- 2026-11-18: repository started; E01 planned (lab notebook, entry (a)).
- 2026-11-18: E01 done (entry (b)). On 31 objects the 3DAI laser features name the material of an unseen object
  only a little better than chance (balanced accuracy 0.25, chance 0.20), the same as a photo through AGAI's image
  encoder (0.23). A random split would have shown 0.47 and 0.78. Next: more objects per material, labels for the
  surface the beam hits, and the full laser frames. [results/e01/report.md](results/e01/report.md)
- 2026-11-18: E01 re-checked independently (entry (e)): no bugs; against shuffled labels the laser's score has
  P = 0.08, a hint at most. Literature and what it means for the next collection: [docs/RELATED_WORK.md](docs/RELATED_WORK.md).
- 2026-11-18: E02 done (entries (f), (g)): trained on the scanner's red-laser spots and tested on the robotic arm's
  photos, as Dr. Zhang suggested. At chance (balanced accuracy 0.27 against 0.25; plastic against metal 0.52 against
  0.50). The spot in an ordinary photo does not separate the materials even within one rig, and the two rigs record
  the same laser very differently. [results/e02/report.md](results/e02/report.md)
- 2026-11-20: Methods for speckle, scattering and wave computing, asked for by Dr. Zhang, with what is new against
  the literature and what to capture: [docs/WAVE_METHODS.md](docs/WAVE_METHODS.md). E03 tried them on the scanner's
  GitHub previews (entries (m), (n)): there the new features fail their own checks (the two red lasers disagree, and
  the spot is clipped in 227 of 229 frames), so the test needs raw, unclipped captures. The checks themselves work and
  become the gate for new data. [results/e03/report.md](results/e03/report.md)
- 2026-11-22: E04, the math of the speckle and wave-computing methods and a wave simulation to check it (entries (r),
  (s)); no real data. Speckle contrast and the correlation between speckle frames are squared correlations of the
  light field, so a camera that records only brightness still measures them. The wave equation solved exactly for
  3,198 scatterers agrees with the path formulas within 0.06, and simulated camera frames follow them. One claim was
  corrected: the beam-step test needs a diverging beam. Write-up with the formulas and figures:
  [docs/weekly_notes/2026-11-22](docs/weekly_notes/2026-11-22); code:
  [experiments/e04_wave_sim](experiments/e04_wave_sim).
- 2026-11-30: the existing 3DAI files are exhausted (entries (t), (u)). The scanner's laser frames come from the
  Kinect, whose exposure cannot be set, so the spot cores are blown out, and the full-resolution export cannot
  change that. Ridge, boosted trees and a random forest leave the wave-method features at chance, like the
  logistic readout of E03. A capture script for a manual-exposure camera is in [capture](capture) (tested in
  simulation only).
- 2026-11-30: E05, a synthetic pilot (entries (v) to (y)); simulation only. The wave simulator makes 240 objects of
  six made-up material classes with looks drawn independently of the class, and the analysis written for the real
  pilot ([experiments/e05_synthetic_pilot](experiments/e05_synthetic_pilot)) is run on them. It recovers the known
  speckle contrast within 6%; a linear readout names the class of objects with unseen material parameters at 0.80
  (chance 0.17), boosted trees at 0.93; a beam radius of 5 pixels is enough and 2.5 is not. Frames made like the
  scanner's (clipped core, one frame, JPEG, the scanner's spot sizes) still give 0.61 to 0.66, so the camera limits
  in the simulation do not explain why the existing files are at chance: the statement above that the Kinect's
  exposure is the reason is not supported as the whole reason. An error in the analysis (the centre of a heavily
  clipped spot) was found and corrected in (x). (The "scanner's spot sizes" used here were twice too large; see the
  next entry.)
- 2026-11-30: E06, the simulation's own analysis and readout on the existing 3DAI frames (entries (z) to (ac);
  [experiments/e06_pilot_analysis_3dai](experiments/e06_pilot_analysis_3dai)). The frames stay at chance (0.14, 0.21
  and 0.10 against 0.20) where the simulation predicts about 0.5 for a set of this size and shape, so E03's features
  were not the reason it failed. Measured on the way, without labels: the scanner's beam is about half as wide as E03
  took it to be (a radius of about 3.3 and at most 5 pixels), the room light fills half the camera's range, and the
  glow around the real spots falls off far more slowly than any simulated one. With the real beam size and the room
  light in, the simulation's own prediction for our set drops to 0.35 to 0.38; the room light is the largest single
  factor found so far. So the camera and the way the frames were taken explain a good part of the failure, not all
  of it. E07 fits the simulated camera to the real frames.
- 2026-11-30: E07, a camera for the simulation fitted to the real frames (entries (ad), (ae);
  [experiments/e07_sim_to_real](experiments/e07_sim_to_real)), after Dr. Zhang's request to let the real images guide
  the simulation. Fitted without labels, the simulated camera needs a strong, nearly flat glow, a noisy sensor and
  exposures 30 to 7,000 times over; the simulated spots then follow the real ones ring by ring (a seventh of the
  earlier mismatch), though a classifier still tells them apart (0.93 and 0.89). That simulation reproduces the
  failure of the real frames (0.27 predicted for a set like ours; real 0.08 and 0.23), and in it the cure is how the
  frames are taken: room light off and bracketed exposures raise 0.25 to 0.31 to 0.56 to 0.66 at the scanner's own
  zoom. Next: simulated laser light on the real lasers-off frames.
- 2026-12-01: E08, simulated laser light on the real lasers-off photographs (entries (af), (ag);
  [experiments/e08_hybrid_frames](experiments/e08_hybrid_frames)). Each scan's 940 nm frame is a second lasers-off
  photograph with its own noise; the simulated light is added to it at the place and with the exposure of a real
  spot. A classifier tells these hybrids from real spots at 0.78 and 0.75 by the ring measurements (E07's simulation:
  0.89 and 0.86 with the same folds; 0.5 is "cannot tell"), and at 0.95 and 0.92 once shape and colour are included:
  closer, not almost identical. Measured on the way, without labels: the average real spot, stacked from 79 spots per
  laser, falls only 3-fold to 5-fold where the simulated materials fall 8-fold to 150-fold; and the glow around the
  real spots does not follow the surface's pattern, so it behaves like stray light made in the camera, the same
  kernel for every material. With real scenes under the simulated materials a set like ours is predicted at chance
  (0.21 and 0.19 against 0.20).
- 2026-12-15: E09, the fruit photographs of the lab's 4DAI data (entries (ah), (ai);
  [experiments/e09_fruit_photos](experiments/e09_fruit_photos)), after Dr. Zhang pointed to them for the crop
  direction. The photographs are in a private repository and are not here; numbers and code only. On fruit the laser
  light visibly spreads inside the object, which the plastic and metal objects never showed. The set cannot measure
  it: phone photographs at automatic exposure, no scale, no lasers-off photograph, one to three fruits per kind. The
  planned decay length could be fitted in 58 of 119 photographs and agrees only moderately between photographs of
  the same fruit (0.56).
- 2026-12-15: E10, the white centre of the simulated spots (entries (aj), (ak);
  [experiments/e10_white_centre](experiments/e10_white_centre)). Dr. Zhang noticed that the simulated spots lacked
  the bright centre of the real ones. In the real frames the white patch is about 0.45 and 0.40 of the red-clipped
  radius; E08's spots came out pink on dark surfaces. With a rule that puts the white patch where the laser alone
  would saturate the red channel, the simulated spots have it at the real size (0.38 and 0.39), and the classifier's
  score falls a little (0.76 and 0.72; with shape and colour 0.91 and 0.85). The rule was reshaped three times with
  the results in view, so this is a repair, not a clean test.
- 2026-12-15: E11, a laser spot on plant tissue from diffusion theory (entries (al) to (an);
  [experiments/e11_tissue_sim](experiments/e11_tissue_sim)), the forward model of the crop direction. The
  coefficients of diseased tissue are assumptions. On fruit flesh the glow of a 1 mm beam is millimetres wide; on a
  leaf red light is absorbed within hundredths of a millimetre and the spot is the beam itself. Through the scanner's
  camera no leaf pair can be told apart (0.47 to 0.50); browned fruit is told from firm fruit in part (0.77 and 0.64)
  and soft fruit hardly (0.55 and 0.53), below the 0.80 predicted. At the same place and exposure the browned fruit's
  rings are dimmer at 96% of places, so the glow comes through the camera; but in the scanner's frames exposure and
  background change one tissue's rings from spot to spot by as much. A fruit capture needs one fixed exposure, an
  unclipped centre, a lasers-off frame, and real healthy and diseased fruit to replace the assumed coefficients.
- 2026-12-15: a look at the data hub's vegetable photos and at the robotic arm's new capture code (entry (ao); not
  an experiment). On all 22 leaf samples the laser spot is a small sharp dot, on all 9 whole vegetables a wide glow,
  as E11's model says. The health scores vary on the leaves, where a red laser has nothing to read at this scale.
  The arm's software can now shoot one position with the lasers off and with each laser alone at a set exposure,
  which is the capture needed. What data exists: [docs/DATA.md](docs/DATA.md). Weekly note for 20 December (E09
  to E11 and this look): [docs/weekly_notes/2026-12-20](docs/weekly_notes/2026-12-20).
- 2026-12-15: first integrated draft of the paper's Methods and Results, asked for by Dr. Zhang:
  [docs/paper](docs/paper). `make_sections.py` fills its numbers from the result files of E01 to E11 and checks the
  statements made in words; nothing new was measured. Second draft the same evening, after Dr. Zhang's comments: the
  Methods follow one pipeline with a diagram, the wave simulation is described step by step, and the seven figures
  are redrawn at their printed size in large type (`make_paper_figs.py`).
- 2026-12-22: E12, the first real pilot capture (entry (ap);
  [experiments/e12_real_pilot](experiments/e12_real_pilot)). The capture that [capture/README.md](capture/README.md)
  asks for was taken at the scanner with its side camera: a dark room, a lasers-off photo, each laser alone at four
  fixed exposures, bare steel as the reference; 20 captures of 11 pieces (steel, cardboard, a dead and a green leaf,
  white plastic, wood, dark plastic, packing foam, paper), no fruit yet. The photos are private lab data and are not
  here; numbers and code only. The capture passes its checks. The glow now depends on the material: the share of a
  spot's light beyond 1.3 mm is 3 to 5% on steel, 13 to 21% on solid white plastic and 28 to 79% on the foams, where
  the scanner's old frames showed the same glow on everything (E08). The green leaf shows no glow the camera can see
  under red and 16.5% under green. Two limits found: the camera returns zero below a threshold, so a dim spot hides
  light and the lens's own share is bounded (13% red, 6.5% green), not measured; and in a glow the speckle pattern
  changes between two photos 0.3 s apart, so the two-photo product of E05's analysis reads too low there. A look at
  11 pieces, not a test. The capture script is now the copy corrected at the rig, with what the session taught.
- 2026-12-22: E13, why the speckle pattern changes inside a glow (entries (aq) to (au);
  [experiments/e13_changing_pattern](experiments/e13_changing_pattern)), from the same photos. It is the laser, not
  the piece: its wavelength moves by a few picometres while it is on. Under the second red laser, photo 2 of one
  switch-on and photo 1 of the next, 5 to 6 s later, are the most alike (0.81 on average; two photos 0.3 s apart
  0.35); that laser runs the same course on both white blocks in every pose; and the change keeps growing with the
  distance from the beam, which a change of the piece made by the light itself cannot do (random walk of photons: at
  most 1.28-fold from about 3 to 7 mm; measured 2.2 to 6.9-fold). Several of the planned rules were not met on the way, and a hollow block is not yet
  explained. It also corrects E12's pattern numbers on narrow spots. The change of the pattern carries the length of the
  light's path, which brightness does not; to use it, a reference block has to go into every series.
- 2026-12-22: E14, before the fruit session (entries (av), (aw);
  [experiments/e14_fruit_session](experiments/e14_fruit_session)). Two traps found in the photos we have: the green
  leaf's glow is not the leaf's (most likely light that came back from the white table), and dead white plastic shows
  the "activity" that papers on fruit read as life, because the lasers move. In a simulation with textbook values the
  camera can tell soft and browned flesh from firm flesh; a bruise needs a comparison on the same fruit. From that, a
  plan with its rule written down in advance: ten apples, before and after, about three hours at the scanner
  ([docs/FRUIT_SESSION.md](docs/FRUIT_SESSION.md)), and a script that films the pattern with a laser that stays on
  ([capture/pattern_film.py](capture/pattern_film.py), tested in simulation only).

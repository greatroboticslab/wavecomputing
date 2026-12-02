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

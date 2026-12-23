# Lab notebook

Dated entries, newest last. A plan is written and committed here before its experiment is scored; results come in a
later entry. Mistakes are corrected in a new dated entry, never by rewriting an old one. (Same rules as the AGAI
notebook, `greatroboticslab/AGAI`, `cluster/EXPERIMENT_LOG.md`.)

## 2026-11

- **2026-11-18, 02:40 CST. (a) Plan for E01: can laser readings name the material of an object the model never saw,
  and do they do better than a plain photo?** Written before any model was fit to the real data. Only the structure
  of the table was looked at (columns, counts, missing values, how scans match photos).
  - *Question.* Dr. Zhang's point (Discord, 2026-11-18): lasers tell the material, and there are few materials, so a
    few lasers can recognise many objects regardless of their shape. E01 tests the first half on the 3DAI scans: name
    the material of objects held out of training, from laser readings alone, against the same objects' plain photos.
  - *Data.* `greatroboticslab/3DAI` at commit 6556bec6898e13bfc47c0bec4dce59f6d0194c43, `dataset/laser_features.csv`:
    318 rows (scan x laser channel), 80 scans, 35 object labels (38 sample ids), 2 poses per object. Objects per
    material: plastic 16, metal 8, paper 3, cardboard 2, foam 2, fabric 1, fiberglass cloth press 1, stone 1, wood 1.
    Plain photos: `dataset/images/<material>/<object>__<pose>__<scan8>/color.jpg` (previews, longest side 800 px),
    matched to scans by the first 8 characters of `scan_id`; 79 of the 80 scans have one. All analyses use the scans
    that have both laser features and a photo, so every feature set sees the same scans. Files are fetched by
    `fetch_3dai.py`, which records their SHA-256.
  - *Unit, label, split group.* One scan; label `material_class`; scans are grouped by `label` (the object's name), so
    an object registered under two sample ids still stays on one side of a split.
  - *Primary set.* The materials with at least two objects (expected: cardboard, foam, metal, paper, plastic; 31
    objects). A material with one object cannot be named on an unseen object, since holding that object out removes the
    material from training; all materials are reported as an exploratory analysis.
  - *Feature sets.* **L (laser):** for each channel (1 and 2 red 635 nm, 3 near-infrared 940 nm, 4 green 530 nm) the
    main camera's spot features `core, halo_r50, halo_r10, halo_energy_10_40, speckle, add_r, add_g, add_b,
    annulus_mean, annulus_r, annulus_g, annulus_b, saturated_core` and the Kinect infrared sensor's `ir_core,
    ir_halo_r50, ir_halo_r10, ir_halo_energy_10_40, ir_speckle, ir_saturated_core`, plus the per-scan `red_green_ratio`
    and `red2_green_ratio`. A listed feature missing in more than 20% of rows is dropped (none is expected to be).
    Channels flagged `valid = false` are set missing. Left out: `cam_*` (empty), `tail_slope, tail_efold_px,
    annulus_speckle` (missing in 42-58% of rows), `flood, flood_background` (scene level, meaning unclear),
    `gain_factor, bg_noise, clip_radius` (camera and processing settings), `fringe_*` (projector white light, not
    laser). **A1 (photo colour):** mean and standard deviation of R, G, B, H, S, V over the whole photo and over its
    central box (24 values). **A2 (photo encoder):** the pooled image embedding of pretrained SigLIP 2 SO400M/16-512,
    the backbone of AGAI v2's classifier as released (no strawberry fine-tuning), photo resized to 512x512 (1152
    values; computed on Hamilton). **L+A2** (exploratory).
  - *Models,* the same for every feature set, fit on the training part only: (i, primary) median imputation,
    standardisation, multinomial logistic regression, C = 1.0, balanced class weights; (ii) random forest, 500 trees,
    balanced class weights, seed 0, median imputation.
  - *Evaluation.* Leak-free (primary): leave one object out, so each object's scans are predicted by a model that
    never saw that object. Leaky comparison: 5-fold split by scan, stratified by material, 20 repeats (seeds 0-19),
    where the object's other pose can be in training. Metrics: balanced accuracy over scans (mean recall over the
    materials; chance 0.20 with 5 materials) is primary; macro F1; object accuracy and object balanced accuracy (scan
    probabilities averaged per object). Uncertainty: 95% percentile bootstrap over objects, 2000 resamples, seed 0
    (a material absent from a resample drops out of that resample's average). Laser against photo: difference in
    balanced accuracy with the same bootstrap, and an exact McNemar test on which objects each gets right.
  - *Predictions.* **P1:** L, logistic regression, leak-free: balanced accuracy above chance, lower 95% bound > 0.20.
    **P2:** the leaky split overstates it by at least 0.10 (L, logistic regression, leaky mean minus leak-free).
    **P3:** L beats the photo encoder A2 on unseen objects (logistic regression, leak-free, point estimate; with 31
    objects the comparison has little power, so the interval and McNemar test are reported as they come out).
    **P4** (exploratory): metal or not, all objects, L, logistic regression, leak-free: object accuracy at least 0.85.
  - *Exploratory, named now.* All nine materials (L and A2); each laser channel alone (which wavelengths carry the
    information); without the two objects the 3DAI handoff flags as possibly mislabelled ("taped black metal",
    labelled paper, and "taped breadboard", labelled foam); the random-forest and L+A2 rows.
  - *Known limits.* 31 objects, 16 of them plastic; one scanner, nearly all scans from one session (2026-09-15); the
    material labels are the collector's; colour and material are linked for some objects (A1 and A2 measure how much a
    photo already gives). This is a pilot to decide what to collect next, not a result for a paper.
  - *Code.* `experiments/e01_material_unseen_objects/` (`fetch_3dai.py`, `photo_color_stats.py`, `embed_siglip2.py`,
    `run_e01.py`). `run_e01.py --synthetic` was run on made-up data with a known answer before this entry: with a
    strong per-object effect and weak photos, leak-free L 0.39 against leaky 0.98 and L above A2 and A1, as built.
- **2026-11-18, 02:55 CST. (b) E01 results: on objects held out of training the laser readings do little better than
  chance, and no better than a photo.**
  - *Run.* 79 of 80 scans (one scan has no photo); 31 objects in the five primary materials; 78 laser features, none
    dropped. Inputs (SHA-256): `laser_features.csv` b412a77dc36b90f3..., photo colour table 08abb316f6d9831d...,
    SigLIP 2 embeddings 06d9092a4f588bcf... (Hamilton, one RTX 5000 Ada, torch 2.9.1, transformers 5.20.2). Analysis
    on a Windows PC (Python 3.12.1, scikit-learn 1.9.0, numpy 2.4.6, pandas 3.0.3, scipy 1.18.0), 5 minutes. One code
    change after (a): `embed_siglip2.py` loads the model with `.float()` instead of `torch_dtype`, an argument
    transformers 5 changed; the analysis code is as committed in (a).
  - *Leak-free* (leave one object out), balanced accuracy, chance 0.20: laser L 0.249 (95% CI 0.146-0.431; object
    accuracy 0.516); photo encoder A2 0.231 (0.152-0.386; 0.516); photo colour A1 0.033 with logistic regression,
    worse than chance, and 0.184 with the random forest; laser plus photo encoder 0.237. Random forests are no better
    (L 0.214, A2 0.220).
  - *Leaky split* (5-fold by scan, 20 repeats): L 0.466, A2 0.778. Both look much better when the object's other pose
    is in training, the photo encoder most, since it recognises the object itself.
  - *Laser against photo.* Against the encoder: +0.018 (-0.118 to 0.169); each gets 3 objects right that the other
    gets wrong (McNemar P = 1). Against colour: +0.216 (0.070 to 0.423), 16 objects to 0, P = 3e-5.
  - *Metal or not,* all 35 objects: object accuracy 0.629 (exact 95% CI 0.449-0.785); recall on metal scans 0.42.
  - *Predictions.* P1 not supported (lower bound 0.146). P2 supported (0.466 - 0.249 = 0.217). P3 met by the letter of
    the rule (+0.018), but that is a tie, not a win. P4 not supported (0.629).
  - *Exploratory, named in (a).* All nine materials: L 0.110, A2 0.144. Each laser channel alone: 0.12-0.18, so no
    single wavelength carries it. Without the two possibly mislabelled objects: 0.188.
  - *Post hoc, not planned; ideas to test, not results.* The laser misses most metals whose surface is painted,
    textured or sparkly (the metal pot, "green painted"; the electronic metal backing; the unfinished metal block) and
    4 of 5 scans of the polished aluminium, where a mirror-like surface may send the beam away from the camera. It gets
    "taped black metal", labelled paper because of its masking tape, right on both scans: the beam sees the surface
    layer. The photo encoder gets the transparent and translucent plastics right more often than the laser.
  - *Reading.* On 31 objects these laser features do not name the material of a new object reliably, so this data
    cannot yet decide Dr. Zhang's claim that lasers recognise materials regardless of shape. It is small (two objects
    each for cardboard and foam), and its labels give the bulk material while the beam reports the surface. With a
    random split the same data would have looked like a working method (0.47 for the laser, 0.78 for the photo), the
    AGAI lesson again. What would make the test decisive: at least 5-10 objects per material, with mixed colours and
    finishes; a label for the surface the beam hits (paint, tape, coating) next to the bulk material; several angles
    for shiny objects; and the full-resolution laser frames from the scanner PC instead of the summary features.
    Files: `results/e01/` (`summary.json`, `report.md`, `predictions_scans.csv`).
- **2026-11-18, 02:58 CST. (c) Two notes.** Entry (b) is stamped 02:55 but was committed at 02:52 (commit 0f4d8bc);
  the stamp was written ahead. And for the next experiment: the robotic-arm dataset has more objects per material
  than 3DAI (plastic 15, metal 10, rubber 7, paper 2, foam 2; counted from its class names), so the same
  unseen-object test is possible there with larger groups, on photos where the laser spot is visible. Not planned in
  detail yet; that waits for the arm project's full image set (more than 3,000 images, many not yet labelled).
- **2026-11-18, 02:54 CST. (d) Correction to (c).** Entry (c) is stamped 02:58 but was committed at 02:53 (commit a9c26a1), the same mistake it reports about (b). From this entry on, stamps are read from the clock when the entry is written.
- **2026-11-18, 03:23 CST. (e) Independent re-check of E01, and a post hoc permutation test.**
  - An independent re-analysis, given only the plan (a) and the code, re-ran `run_e01.py` and reproduced every
    committed point estimate and a byte-identical `predictions_scans.csv`. It then rebuilt the analysis in separate
    code (its own pivot and photo lookup, leave-one-object-out with a check that the held-out object never reaches
    training, metrics, bootstrap and McNemar test): all 70 values compared match. No bugs were found.
  - Deviations from (a) it found; none touches a prediction:
    1. The random forest uses `class_weight="balanced_subsample"` (as committed with (a)); the text of (a) says
       balanced class weights. With `"balanced"`: leaky L/rf 0.581 instead of 0.369; leak-free L+A2/rf 0.280 instead
       of 0.183, A2/rf 0.247 instead of 0.220, A1/rf 0.144 instead of 0.184 (the same with forest seeds 1 and 2). No
       prediction uses the forest; the committed numbers stay the record.
    2. "Without possibly mislabelled" kept foam with a single object, whose recall is then 0 by construction, against
       (a)'s own rule for one-object materials. With the materials recounted (four, chance 0.25) it is 0.228; the same
       four materials with nothing removed give 0.311.
    3. Three objects (cardboard piece 01, polished metal 01, white breadboard 01) have 5 analysed scans, not 2, so they
       weigh 2.5 times in the scan-level metrics. With every object weighted equally, L is 0.258 and A2 0.263, so the
       sign of P3 flips; (b) already read it as a tie.
    4. Minor: `report.md` prints "20 repeats" as fixed text, and does not mark the forest and L+A2 rows as exploratory.
  - The re-analysis also showed that with materials shuffled between objects, leave-one-object-out scores about 0.16
    on average, below the nominal 0.20 (small groups, balanced weights). So 0.20 is not the right baseline.
  - *Post hoc permutation test* (not in (a); `permutation_null.py`): materials shuffled between objects, the primary
    analysis rerun. L: observed 0.249, null mean 0.168 (sd 0.052, 95th percentile 0.273, 500 shuffles), one-sided
    P = 0.084. A2: 0.231 against 0.176 (sd 0.050, 95th percentile 0.266, 200 shuffles), P = 0.10.
  - *Reading.* Unchanged. Both sit about 1.5 standard deviations above shuffled labels, which is a hint at most; neither
    clears the 95th percentile, and the verdicts of (b) stand (P1 not supported). File:
    `results/e01/permutation_null.json`.
  - Added `docs/RELATED_WORK.md`, a literature scan. Methods that work on held-out objects use 10-18 objects per
    material and near-infrared spectra, scattering measured per wavelength or several views; none of the optical ones
    reads through paint or tape.

- **2026-11-18, 16:33 CST. (f) Pre-registered: E02, train on the 3DAI scanner, test on the robotic arm** (Dr. Zhang's suggestion
  of 18 November, 16:05).
  - *Question.* Does a material classifier trained on the scanner's red-laser spots name the material under the arm's
    laser spot, on other objects and another camera?
  - *Data.* 3DAI at `6556bec` (E01's commit): the two 635 nm channels (`laser_ch1`, `laser_ch2`) of every scan of the
    four materials both rigs have, plastic 16 objects, metal 8, paper 3, foam 2. Arm (`roboticsarmAI` at `96b76af`):
    primary photos only (the `split_r` and `split_g` variants come from another, monochrome camera and are saturated),
    every labeled laser spot whose material is one of the four. The arm's material labels are Gemini appearance guesses
    and are given per spot, so an object can have parts of two materials (scissors: plastic handle, metal blade); the
    test unit is an object-part.
  - *Spots* (`experiments/e02_cross_rig/spots.py`). Scanner spot: maximum of the smoothed red excess of (laser frame
    minus `laser_dark`); arm spot: the same maximum inside the labeled box. From there both rigs are processed the same
    way: local background, half-maximum radius r50, 16 features in units of r50 (radial profile at 0.5 to 4 r50, core
    and ring chromaticity, core saturation, speckle contrast, peak over background, ellipticity, halo fraction, width
    ratio). Quality control before any scoring (`data/e02/crops_sheet.jpg`): the scanner shows a small round dot, the
    arm a large, saturated, elongated streak.
  - *Analysis* (`experiments/e02_cross_rig/run_e02.py`). Logistic regression (C = 1, balanced) trained on all scanner
    samples and applied to every arm spot; a unit's prediction is the mean probability over its spots. Primary:
    unit-level balanced accuracy over the four materials (chance 0.25) with features standardized within each rig
    separately (uses no labels); 95% bootstrap interval over units; permutation test, 1000 shuffles of the scanner's
    materials among its objects. Secondary: the same with standardization on the scanner only (raw transfer); plastic
    against metal (chance 0.5); spot-level balanced accuracy; leave-one-object-out within each rig as references.
    Sensitivity: without the 7 arm objects flagged below.
  - *Label check* (one photo per object, before scoring), for William or Finn to confirm by hand: insulated water
    bottle (spot on a painted coating), precision screwdriver (another entry of the same object says rubber), robotic
    gripper finger assembly (metal and plastic parts), slip joint pliers and scissors (the spot seems to be on the
    table in the photo checked), stapler (black surface, plastic or painted), cardboard shipping box (labeled plastic;
    the spot is on blue plastic tape).
  - *Predictions.* P1: primary balanced accuracy with a lower 95% bound above 0.25 and permutation P < 0.05; not
    expected, since the spots look very different on the two rigs. P2: leave-one-object-out within the arm above the
    cross-rig primary. P3: plastic against metal above 0.5 with P < 0.05; no expectation.
  - *Limits.* One wavelength in common (635 nm); different cameras, distances and angles; the arm's labels are
    appearance guesses; photos of one arm object are near-copies, hence the unit-level score.

- **2026-11-18, 16:38 CST. (g) E02 results: the red spot in a photo does not carry the material, and nothing transfers from the
  scanner to the arm.** As planned in (f) (`results/e02/report.md`, `results/e02/summary.json`): 129 scanner spots of
  29 objects for training, 1084 arm spots in 30 object-parts for testing.
  1. Primary (four materials, features standardized per rig): balanced accuracy 0.267 over object-parts (95% interval
     0.170 to 0.431; chance 0.25), against 0.263 for shuffled scanner labels (1000 shuffles), P = 0.48. P1 not
     supported.
  2. Standardized on the scanner only (raw transfer): 0.250, every part called the same material, P = 0.54.
  3. Plastic against metal: 0.517 (0.306 to 0.717; chance 0.50), P = 0.35. P3 not supported.
  4. Without the 7 flagged arm objects: 0.239, P = 0.59.
  5. References, leave one object out within one rig with the same 16 features: scanner 0.224, arm 0.358. Post hoc
     (not in the plan): the arm's 0.358 against shuffled arm labels has null mean 0.234 and 95th percentile 0.475,
     P = 0.16 (200 shuffles; `within_arm_null.py`, `results/e02/within_arm_null.json`). P2 holds as a number, not as
     a result.
  - *Reading.* There is nothing to transfer yet: the spot's shape, halo and colour, as an ordinary RGB camera records
    them, do not separate the four materials even within one rig (scanner 0.22; E01's per-channel laser features
    0.25), and the two rigs record the same 635 nm laser very differently (small round dot against large saturated
    streak), so features standardized per rig still do not line up. For a cross-rig test to mean something, both rigs
    need the raw laser signal (unsaturated exposures, the laser frames without the scene, several wavelengths,
    speckle) and more objects per material, as `docs/RELATED_WORK.md` recommends. The arm's material labels (Gemini
    appearance guesses, given per spot) still need the hand check listed in (f).

- **2026-11-18, 16:59 CST. (h) Correction to the label check of (f): most flags were wrong.** (f) judged each arm object from
  one photo and one box. The arm labels every laser spot by the part it lands on, and the sheet of every labeled part
  (`data/e02/flagged_7_objects.jpg`, 4 photos per part) shows: precision screwdriver = rubber grip (38 spots) and
  metal collar (23), the boxes on the matching parts in 7 of 8 photos (one rubber-labeled photo of 5 October shows a
  red handle, not this black-and-orange screwdriver); robotic gripper finger assembly = blue plastic fingers (36) and
  metal brackets (24), the plastic boxes on the blue fingers, the metal boxes on silver brackets in two photos and on a
  white part that may be plastic in one; slip joint pliers = metal jaws (24, all on metal) and yellow handle (16);
  cardboard shipping box = cardboard (40, labeled "composite") and the blue tape (12, labeled plastic), all matching;
  scissors = red plastic handle (49) and metal blade (25), matching. Still open: insulated water bottle (3 spots on a
  painted coating, labeled metal), stapler (26 spots on a black body labeled metal; paint or plastic cannot be told from
  the photos). New observation: in some photos the box surrounds a green laser dot while the red spot falls outside
  it, on the table (pliers handle 2 of 4 photos, stapler 2 of 4, scissors blade 1 of 4); E02's features are measured at
  the red maximum inside the box, so such boxes give no red spot. The E02 results of (g) stand as run; its sensitivity
  analysis rests on the flags of (f).

- **2026-11-18, 17:15 CST. (i) The two open labels of (h) settled by eye.** William looked at the objects: the insulated
  water bottle is painted metal with matte paint, the stapler painted metal with glossy paint. Both stay metal; the
  shared label list (`labels/`, which maps both datasets' labels to one list of materials without relabeling either)
  records them with detail "painted" and the paint's surface, since the laser reads the surface.

- **2026-11-18, 17:23 CST. (j) Correction: the arm's labels are its author's own, not AI guesses.** Entries (f) and (g)
  call the arm's material labels "Gemini appearance guesses". That was inferred from the arm project's code (it has a
  Gemini material labeler) and is wrong for this data: asked on 18 November (17:18), the arm's author answered that
  all current labels are his own and that no AI-suggested label has been approved or uploaded yet (the AI answers in
  `dataset/pdf_for_labels/` are suggestions; the build report kept `data.yaml` as the authority). He also confirmed
  that each box marks one laser spot; whether red or green is not recorded per box. Nothing in the results of (g)
  changes. `labels/materials.py` now names the source correctly.

- **2026-11-18, 17:24 CST. (k) On the boxes of (h).** William, who built the scanner on the same laser board: each arm box
  marks the point where both lasers aim; red or green spots outside a box come from refraction, reflection and the
  like at the surface, not from a box marking the wrong laser. So the boxes are right as labeled; for E02 it means the
  red maximum inside a box can be a secondary spot rather than the main one, which the results of (g) do not depend on.

- **2026-11-18, 17:26 CST. (l) Post hoc check of (k): the red spot is inside the box in 98% of cases.** For each arm box in
  a primary photo, the strongest smoothed red excess inside the box against the strongest in the area around it (out
  to 3 box sizes); a box counts as "red spot outside" when the outside maximum is more than 1.5 times the inside one and
  visible (above 30). 33 of 1596 boxes (2.1%): metal 13 of 263, plastic 15 of 566, rubber 2 of 303, foam, leather and
  paper 1 each, none for composite, fabric, stone or wood. So E02 measured the main red spot almost everywhere, and the
  result of (g) does not come from stray spots (`red_outside_check.py`, `results/e02/red_outside.csv`).

- **2026-11-20, 12:24 CST. (m) Pre-registered: E03, wave methods 1, 2 and 4 on the 3DAI laser frames.** Dr. Zhang
  (Discord, 20 November): make the method generalize regardless of how the data look, by looking inside the laser
  reflection and extracting the nature of the wave information; start with 1 (speckle), 2 (scattering model fit) and 4
  (wave computing), very innovative methods; 3 (polarization) needs a device his team will build. The methods are in
  `docs/WAVE_METHODS.md`. Written before any feature set was scored on the real data; only the label-free quality
  numbers below were looked at.
  - *Question.* Do features built from the physics of the reflection name the material of objects never seen in
    training, and do they measure the material rather than the laser, the pose or the object's look?
  - *Data.* 3DAI at `6556bec`, the 80 scans with laser features (E01's), frames `laser_ch1` and `laser_ch2` (635 nm),
    `laser_ch4` (530 nm) and `laser_dark`: JPEG previews, 800 px, 4:2:0 chroma. Channel 3 (940 nm) is not seen by the
    colour camera and is left out. The `laser_zoom.jpg` panels are 2x enlargements of preview-scale crops and add no
    detail. Primary set as in E01: the five materials with at least two objects, 31 objects in 72 scans (cardboard 2,
    foam 2, metal 8, paper 3, plastic 16); labels `material_class`, objects grouped by `label`.
  - *Common processing* (`experiments/e03_wave_methods/common.py`). The sRGB curve is undone so that light adds; the
    laser-only image is D = lin(laser) - lin(dark) in the laser's camera channel; pixels at 245 or more in the laser
    frame are clipped and known only to be at least the clip level.
  - *Method 2* (`m2_scatter.py`). D around the spot = A beam(r) + B (beam * R_d)(r) + c, with R_d the normalized
    diffusion profile of Christensen and Burley and the beam a Gaussian whose width is calibrated per laser without
    labels (10th percentile of single-Gaussian widths over all spots with SNR >= 5: ch1 3.09 px, ch2 5.68 px, ch4 1.70
    px); censored robust least squares in a 30 px window, noise from the frame beyond 60 px. Features per laser:
    `log_d_beam` (subsurface length in beam widths; d is capped at 400 px, meaning a halo wider than the window),
    `wing_slope` (model-free log-log slope of the unclipped halo), `aniso_excess` (elongation of the halo beyond the
    core's, for fibres); per scan, green minus mean red of `log_d_beam` and of `wing_slope`. Quality before scoring:
    spots found for 80, 79 and 78 of 80 scans (ch1, ch2, ch4), fitted 80, 79 and 70 (ch4: 4 channel-invalid, 5 below
    SNR 5). The core is clipped in 227 of the 229 fitted spots (median clipped radius 8.3, 19.7 and 7.1 px), so the
    surface fraction A/(A+B) is unidentified and is not used; d reaches its 400 px cap in 30, 64 and 13 spots.
    Changes made during development, from these quality numbers alone: d's range raised from 80 to 400 px, the flat
    offset c allowed from -0.1 to 0.3 (frame drift, or a laser's own faint glow; it was +-0.05), noise taken away from
    the spot instead of from a ring the halo reaches, the surface fraction kept only for unclipped spots, the wing
    slope added. Synthetic check (60 made-up spots, 38 clipped): Spearman 0.98 for log d, 0.86 for the surface
    fraction on the 22 unclipped (`results/e03/m2_synthetic.json`).
  - *Set S.* The per-laser features and the two differences, with E01's rule that a feature missing in more than 20%
    of rows is dropped. Clipping leaves too little halo for the wing slopes (missing 21%, 44% and 35%, the difference
    36%), so S has 7 features: `log_d_beam` and `aniso_excess` for each laser and the green-minus-red `log_d_beam`.
    Variant S_no_ch2 (exploratory): without channel 2, whose halo reaches the window edge in 64 of 79 spots.
  - *Method 4, digital stand-in* (`m4_reservoir.py`). Spot crops of 41 x 41 px around each fitted centre (clipped
    pixels at their clip level), each laser scaled to unit sum so brightness is gone; y = |W x|^2 with W complex
    Gaussian (1000 x 5043, seed 0). R_states: the 1000 outputs; R_kernel: the correlations between the outputs for each
    pair of lasers (3 values); RAW: a linear readout on the 5043 pixels themselves, without the projection.
  - *Method 1* (`m1_speckle.py`). M = 1/K_s^2, with K_s^2 = (1 + K_laser^2)/(1 + K_texture^2) - 1 in a ring around the
    spot, the texture from the lasers-off frame; with two frames per laser the noise cancels in their product. Run
    during development (`results/e03/m1_speckle_simulation.json`, 30 spots per cell): on raw frames M = 1, 2 and 4 are
    told apart perfectly (AUC 1.00); through a preview pipeline (sRGB, downscaling, JPEG quality 85 with 4:2:0) the
    separation of M = 1 from M = 2 falls to AUC 0.91 to 0.94 at 1.6x downscaling and 0.72 to 0.77 at 2.4x. How much the
    scanner downscales is not known. On the previews, with one frame per laser, in a 10 px ring just outside each
    clipped core: set SPK (log M per laser, green minus red), exploratory.
  - *Comparison sets.* E02 (E02's 16 spot features for both red lasers, 32), L (E01's 78 laser features), F (the
    projector's fringe contrast: `fringe_contrast_object`, `_object_std`, `_ratio`, `fringe_reliable_fraction`;
    projector light, not laser; exploratory).
  - *Evaluation* (`run_e03.py`), as in E01: leave one object out; median imputation, standardization, logistic
    regression (C = 1, balanced class weights). Primary metric: balanced accuracy over objects (scan probabilities
    averaged per object, so every object counts once; E01's scan-level number is reported too). 95% bootstrap over
    objects (2000); permutation test with materials shuffled among objects (S: 1000 shuffles; sets of at most 100
    features: 200; R_states and RAW: 50); exact McNemar tests on objects. Pipeline check on made-up data
    (`results/e03/run_e03_synthetic.json`): a planted signal 0.40 (P = 0.03); pure noise 0.153 on average over 10
    draws against a shuffled-label mean of 0.163, none with P < 0.05. One single noise draw had scored 0.48, by luck on
    the two-object materials, which is how much one object moves this metric.
  - *Validity checks,* on the per-laser features of S, E02, L (its 13 colour-camera features per channel) and SPK:
    (i) the two red lasers, ICC(C,1) between ch1 and ch2 on the same scans (different beams, points about 11 px apart);
    (ii) the two poses, ICC(C,1) between an object's two poses; (iii) material signal, eta^2 of object means over the
    five materials; (iv) appearance leakage, the within-material partial R^2 of the object's look at the spot (log
    brightness and two chromaticities of the lasers-off frame within 5 px). Control: the clipped radius, which
    brightness drives, should leak.
  - *Predictions.* **P1 (primary):** S above shuffled labels, one-sided P < 0.05. No firm expectation: S is measured in
    linear units with clipping handled, but E01 and E02 sat near chance on these 31 objects. **P2:** the median
    two-laser ICC of S's per-laser features (`log_d_beam`, `wing_slope`, `aniso_excess`) above the medians of E02's
    and of L's features. **P3:** the median appearance leakage of S's per-laser features below E02's. **P4:** R_states
    does not differ from RAW (exact McNemar P >= 0.05): a digital random projection adds no information, so a physical
    reservoir has to bring what the camera image does not hold (phase, coherence). **P5:** method 1 cannot be read
    from the previews: SPK's two-laser ICC below 0.5 and SPK not above shuffled labels (P >= 0.05).
  - *Exploratory, named now.* S_no_ch2; S + R_kernel; R_kernel alone; SPK; F; S on all nine materials; S without the two
    possibly mislabelled objects; material medians of the red and green subsurface lengths (expected order: metal
    shortest, foam longest).
  - *Limits.* 31 objects; previews of one frame per laser; cores clipped; channel 2's halo wider than the window; one
    session. This tests what the GitHub files allow, not the methods at full strength; the captures they need are listed
    in `docs/WAVE_METHODS.md`.

- **2026-11-20, 13:03 CST. (n) E03 results: on the GitHub previews the new features fail their own validity checks
  and do not name materials; the older features beat shuffled labels on the two cardboard objects.** As planned in (m)
  (`results/e03/report.md`, `summary.json`, `validity.csv`, `predictions_objects.csv`); 72 scans of 31 objects; run
  time 29 minutes.
  1. **P1 not supported.** S: balanced accuracy over objects 0.142 (95% CI 0.022 to 0.311) against a shuffled-label
     mean of 0.181, P = 0.57 (1000 shuffles).
  2. **P2 not supported.** Median two-laser ICC of S's per-laser features 0.07, against 0.16 for E02 and 0.68 for L.
     S's subsurface length gives -0.05 between the two red lasers and 0.13 to 0.61 between poses.
  3. **P3 met by the letter only.** S follows the look less than E02 (median partial R^2 0.13 against 0.35), but it
     carries almost no material signal (eta^2 0.08) and does not agree between lasers, so there is little to follow.
  4. **P4 supported.** R states 0.188 and RAW 0.113 (both at chance); exact McNemar 4 to 2, P = 0.69.
  5. **P5 half met.** SPK carries no material signal (0.113, P = 0.74), but its log M agrees between the two red
     lasers at 0.53, above the 0.5 the prediction allowed, between poses at 0.55, and does not follow the look (0.07).
  6. **Comparison sets,** scored per object as (m) planned: E02 0.400 (P = 0.015), L 0.304 (P = 0.040); against S,
     exact McNemar 9 to 1 (P = 0.021) and 13 to 2 (P = 0.007). E01 reported L per scan (0.249; post hoc P = 0.084 in
     (e)); counting each object once it is 0.304. Both follow the look strongly (0.35 and 0.53). E02 names both cardboard
     objects; its recall on the other four materials averages about chance.
  7. **Exploratory, named in (m).** S without channel 2 0.062; S + R kernel 0.167; R kernel 0.208 (P = 0.36); F
     (fringe contrast) 0.138; S on all nine materials 0.056; S without the two possibly mislabelled objects 0.375 over
     four materials (no permutation test). Physics check reversed: red subsurface length in beam widths, material
     medians, foam 2.83, cardboard 3.23, paper 3.52, plastic 3.58, metal 3.61, where metal shortest and foam longest
     was expected. The brightness control (clipped radius) agrees between lasers (0.72) and poses (0.77) and follows the
     look (up to 0.74), as a control should: agreement alone does not make a feature a material property.
  - *Post hoc, not planned* (`posthoc_colour.py`, `results/e03/posthoc_colour.json`, 200 shuffles each), run because E02
    and L beat shuffled labels while following the look: E02 without its 8 colour features 0.362 (P = 0.015), colour
    features only 0.342 (P = 0.10); L without its 26 colour features 0.200 (P = 0.32), colour only 0.217 (P = 0.23).
    E02 names both cardboard objects in every version. With two cardboard objects and more than a dozen sets tested,
    this is a hint that the spot's shape in E02's units separates cardboard on this scanner, not a result.
  - *Reading.* The GitHub previews cannot test methods 1 and 2. Clipping (227 of 229 cores, (m)) leaves only the far
    halo, and S is not the same quantity under the two red lasers and orders the materials against the physics. The
    validity checks showed this without any classifier, and flagged the brightness control as following the look, so
    they carry over as the gate for new captures. Leads for the full data: the model-free wing slope agrees between the
    two red lasers at 0.63, and the speckle M agrees between lasers and poses without following the look. Next: the
    full-resolution bundle from the scanner PC, then captures with unclipped spots (bracketed exposures), two frames
    per laser and an aperture that makes speckle grains at least 2 px; the older features' cardboard hits to be
    rechecked there with more cardboard objects.

- **2026-11-20, 13:31 CST. (o) Correction: the arm's "more than 3,000 images" is an unchecked figure.** Entry (c) and
  `docs/DATA.md` give the arm project's full image set as more than 3,000 images, many unlabelled, as if counted. The
  number comes from Dr. Zhang's message of 17 November (23:43); the arm's author has not given a total, and none was
  checked. The counts checked are 1,705 images in the repository and 1,786 in the public Roboflow export
  (`mtsu-2h73y/laser-assisted-computer-vision`, version 4 of 22 October, the latest of four versions; looked at on
  20 November without signing in). `docs/DATA.md` and `README.md` now say so; the total is to be confirmed with the
  arm's author. Nothing in E01 to E03 used the figure.

- **2026-11-20, 13:59 CST. (p) The arm's total, from its author.** Asked after (o), the arm's author answered
  (Discord, 20 November, 13:55) that he has about 2,000 unlabelled images besides the roughly 1,700 labelled ones, and
  that those labels need to be updated. So the full set is about 3,700 images, in line with Dr. Zhang's "more than
  3,000". What the update changes is not known yet; `docs/DATA.md` and `README.md` now give these numbers.

- **2026-11-20, 14:41 CST. (q) Three checks.**
  1. *Post hoc, on E03's SPK.* The two red lasers' log M agree (ICC 0.53 in (n)) not because the ring sits just
     outside each clipped core: after the log M of each laser is regressed on that laser's own clipped radius, the
     residuals still correlate at 0.43 (79 scans). The rank correlation of log M with the clipped radius is -0.31,
     -0.41 and 0.03 (ch1, ch2, ch4). The lead named in (n) stands; what the previews' M measures stays open.
  2. *Sources of `docs/WAVE_METHODS.md` opened:* the arXiv preprint [17] and the five patents [2, 3, 6, 9, 20] exist and
     match, except that the trinamiX patent [3] determines a material property, such as skin, from the beam profile of
     the reflected spot (speckle included), which is closer to method 2 than the doc said. Its description is
     corrected and it is now named next to method 2's related work.
  3. *A claim corrected.* The doc and the paper draft said that lengths in beam widths mean the same on the scanner and
     the arm because both use the same laser board. The beam widens with distance, so that holds only at the same
     working distance, or after one measurement of the beam's width against distance, which turns the lengths into
     millimetres on either rig. Both texts now say so.

- **2026-11-22, 23:41 CST. (r) Plan for E04: the math of methods 1 and 4, and a wave simulation to check it.** Written before any
  comparison below was scored. Seen before writing: the machinery checks of item 1, the solver's energy check, and the
  speckle contrast of one sample (1.03).
  - *Why.* Dr. Zhang (Discord, 22 November): the methods are still an idea; he asked for the math and simulated results
    in a weekly note, and for a simulation built on the wave nature of light and its interaction with materials, later
    usable as synthetic training data. E03's simulation only drew speckle with a chosen M; it did not derive M from a
    material.
  - *Three levels* (`experiments/e04_wave_sim`).
    1. **Exact wave solution** (`fullwave.py`). The scalar wave equation solved for 3,198 point scatterers (Foldy-Lax
       equations, every order of multiple scattering): a cylinder of radius 9 wavelengths, 4 mean free paths thick, k x
       mean free path = 10, lit by a Gaussian beam (waist 3.5 wavelengths); 16 random samples, 25 wavenumbers over
       +-3%, 9 beam tilts. Far-field speckle 20 to 50 degrees from backscatter.
    2. **Transport Monte Carlo** (`transport_mc.py`). Paths through a half-space of electric-dipole (Rayleigh)
       scatterers, each carrying its polarization vector; scored is the light leaving towards a distant camera, by
       distance from the entry point, path length and polarization. Lengths in mean free paths, absorption applied
       afterwards.
    3. **Speckle frames** (`synth.py`, to be written against the formulas below). Fields drawn as Gaussian random
       fields with exactly the covariance the path statistics give (across path length, polarization, laser modes and
       beam positions), passed through the lens pupil, integrated on pixels with shot and read noise, two frames per
       laser; then E03's two-frame estimator.
  - *The math, fixed here.* W(x, s) is the 2 x 2 polarization coherency of the light leaving at x after path length s
    (surface light is a term at s = 0), n the refractive index, gamma the laser's degree of temporal coherence, h the
    lens's amplitude point-spread function, K the transport kernel (radiance leaving at a distance from where it
    entered).
    - F1, one exposure: K^2(x) = integral integral tr[W(x,s) W(x,s')] |gamma(n(s - s'))|^2 ds ds' / (integral tr W ds)^2,
      and M = 1/K^2. A single-frequency laser gives K^2 = (1 + P^2)/2 with P the degree of polarization; a share f of
      surface light over depolarized volume light gives K^2 = (1 + f^2)/2.
    - F2, diffusion: the Fourier transform over path length of the diffuse reflectance equals the steady-state
      reflectance with the absorption mu_a replaced by mu_a - i n dk.
    - F3, two exposures a wavenumber step dk apart: speckle correlation = ||Gamma(dk)||^2 / ||Gamma(0)||^2 (Frobenius
      norms), Gamma(dk) = integral W(x,s) exp(i dk n s) ds.
    - F4, two exposures with the beam at a and b: field correlation at image point x is
      Gamma_ab(x) = integral F_x(x') A(x'-a) A*(x'-b) d2x', with A the beam's field and F_x = (|h|^2 * K)(x - x') the
      distribution of entry points feeding x. (a) Flat wavefront, Gaussian beam of 1/e^2 radius w: the speckle
      correlation is at least exp(-d^2/w^2) for a step d, so at least 0.91 for d <= 0.3 w, for any material. (b)
      Wavefront of radius R_c: the correlation is the squared Fourier transform of F_x at q = k d / R_c; for a Gaussian
      F_x of rms width sigma it halves at d = 0.133 lambda R_c / sigma; surface light halves at d = 0.47 R_c NA (overlap
      of the shifted pupil).
    - F5, full wave against paths: spectral correlation = mean over directions of |sum_p w_p exp(i dk L_p)|^2 /
      |sum_p w_p|^2 with L_p the whole path; tilt correlation the same with the phase change of each path under the
      tilt.
  - *Predictions.*
    1. Machinery (seen): isotropic half-space, normal-exit radiance 0.3364 per steradian (Chandrasekhar's H(1)^2 / 8 pi)
       within 1% once truncated paths are counted; radiance over flux towards the Milne value 0.4008 with distance.
       Solver: extinction equals scattering.
    2. Full wave: speckle contrast 1 +- 0.05; the spectral and the tilt correlation curves within 0.10 of F5 at every
       step.
    3. Diffusion against Monte Carlo (F2): the wavenumber step at which the field correlation halves agrees within 15%
       at 10 and 20 transport lengths from the entry point.
    4. Polarization: beyond 5 mean free paths from a pencil beam the degree of polarization is below 0.1, so a
       single-frequency laser gives M above 1.98 there.
    5. Frames against F1: ring by ring, K^2 measured with the two-frame estimator and divided by the bare-metal
       reference is within 15% of F1 (rings of 200 grains or more); M(r) stays 1 on the metal and rises with r on volume
       scatterers under a multimode laser.
    6. Beam steps (F4): frames within 0.05 of the formula. Flat wavefront: surface-only and volume-only correlations
       differ by less than 0.1 for steps up to 0.3 w. Curved wavefront: there is a step at which volume light is below
       0.5 while surface light is above 0.9.
    7. Wavelength steps (F3): frames within 0.05 of the formula.
  - *Expected correction.* Prediction 6 says the stay-or-move test as worded in `docs/WAVE_METHODS.md` 4B (a fraction of
    a millimetre, any beam) does not hold for a collimated beam; it needs a diverging or converging beam, or steps
    about as large as the beam. If the simulation agrees, 4B and the capture list are corrected.
  - *Frame parameters.* 635 nm, n = 1.4, object grid 0.025 mm, camera pixel 0.05 mm, speckle grain 0.15 mm, beam 1/e^2
    radius 1.0 mm. Materials (made-up parameter sets, not measured): bare metal (surface only); three volume
    scatterers with transport length 0.05, 0.2 and 0.8 mm and absorption 0.1, 0.05 and 0.02 per mm, each with 0% and
    30% surface light. Lasers: single-frequency, and multimode (1.0 nm wide, modes 0.15 nm apart). The rig's real laser
    spectra are not known.
  - *Not covered.* Large (Mie) particles, fibres, the exact polarization at an index-mismatched surface, the camera's
    image pipeline, and any real material: this tests the math and the estimators, not accuracy on objects. A material
    classifier trained on such frames is the step after, and anything of that kind run now is exploratory.

- **2026-11-23, 00:31 CST. (s) E04 results: the math holds in an exact wave solution and in simulated frames; four predictions
  missed in part, one claim of the methods page corrected.** Simulation only. Files: `results/e04`, figures
  `results/e04/figs`, write-up `docs/weekly_notes/2026-11-22` (also in the Overleaf project, `Weekly Note Nov22.tex`).
  1. **Machinery (held).** Isotropic half-space, normal-exit radiance 0.3349 against the
     exact 0.3364 (-0.5%), counting the
     3.2% of paths cut off at 3,000 mean free paths at the Milne value; radiance over flux beyond 30
     mean free paths 0.395 against 0.401. The wave solver conserves energy in a
     400-scatterer test (scattering over extinction 1.00003).
  2. **Exact wave solution against the path sum, F5 (held).** 3,198 scatterers, 16 samples, 3,696
     far-field directions. Speckle contrast 1.016; the intensity histogram follows the exponential law. Largest
     difference between the exact solution and the path sum: 0.058 in the wavelength-step correlation and
     0.047 in the tilt correlation (allowed: 0.10), nothing fitted. The exact solution decorrelates a little more
     slowly in the tails of both curves; at k x mean free path = 10 the path picture is expected to be off by about that.
  3. **Diffusion with complex absorption, F2 (held).** The wavenumber step that halves the field correlation: diffusion
     over Monte Carlo 1.10 at 10 and 1.02 at 19 mean free paths (allowed: within 15%). At 2 mean
     free paths diffusion is off by 57%, as expected near the entry point; the frames use the Monte Carlo kernel
     everywhere.
  4. **Polarization (missed).** Predicted: degree of polarization below 0.1 beyond 5 mean free paths from a pencil
     beam. Found: 0.15 at 5, below 0.1 from 6.3 on (largest value over the direction around the
     beam). The ring mean of (co - cross)/(co + cross) is 0.02 at 5: the pattern around the beam outlasts the
     ring mean. Co- and cross-polarized totals over the whole surface: cross/co = 0.50.
  5. **Frames against F1 (held for the single-frequency laser, missed by a point for the multimode one).** 8 objects per
     material and laser; K^2 of each ring divided by the bare-metal reference (0.652 and 0.677, the
     factor by which pixels lower every K^2). Largest relative deviation over the scored rings: 12.5%
     (single-frequency) and 15.7% (multimode; allowed 15%). The 15.7% is transport length 0.05 mm, 30% surface light at 1.88 mm,
     the dimmest ring scored there (brightness 0.0030 of the centre), where light of the bright core diffracted by the
     lens contributes finer speckle; the next largest is 11.0%. M stays at 1 on the metal. Multimode laser, formula
     (frames), ring at 0.62 mm: transport length 0.05 mm 6.3 (6.2), 0.2 mm 10.6 (10.7), 0.8 mm 12.0 (11.0);
     with 30% surface light 3.5, 4.6, 4.1; in the glow at 2.1 mm, 0.2 mm material: 18.3 (19.4). Single-frequency
     laser, same ring in the glow: 1.99 (1.93); it cannot exceed 2. With the multimode diode M levels off near twice the
     number of laser lines.
  6. **Beam steps, F4 (frames follow the formula on average; two parts missed).** 4 objects per material. Over 420
     ring-and-step values: rms difference 0.016, bias +0.002, largest 0.097, 9 above the predicted 0.05. The
     largest are bare metal under the curved wavefront (bias +0.030). *Post hoc check:* on unbinned, noise-free frames
     the metal matches the formula (0.887, 0.868, 0.853, 0.790, 0.713, 0.502 against 0.882, 0.869, 0.845, 0.798, 0.703, 0.512
     at a 0.2 mm step); binned to pixels it reads 0.02 to 0.05 higher, because pixels average the cross term less than
     the self terms. *Flat wavefront (held):* rings inside 1.5 mm, steps 0.10, 0.30, 0.50, 1.00 mm: metal 1.00, 0.99, 0.97, 0.80;
     0.05 mm 1.00, 0.98, 0.95, 0.75; 0.2 mm 1.00, 0.96, 0.89, 0.61; 0.8 mm 0.99, 0.95, 0.86, 0.56. At 0.3 beam radii surface and
     volume differ by at most 0.04. The bound exp(-d^2/w^2) written in (r) is not exact: in the
     glow the brightness profile is log-convex, and the lowest ring value at 0.3 mm is 0.906 against 0.914. *Curved
     wavefront, 300 mm (missed as worded):* steps 0.05, 0.10, 0.20, 0.40 mm: metal 0.95, 0.89, 0.80, 0.65; 0.05 mm
     0.89, 0.71, 0.48, 0.26; 0.2 mm 0.77, 0.46, 0.25, 0.13; 0.8 mm 0.72, 0.39, 0.22, 0.13. Predicted: a step with volume light below 0.5 and
     surface light above 0.9. At 0.1 mm the 0.2 and 0.8 mm materials are at 0.46 and 0.39 and the metal at
     0.89. The metal falls faster towards the spot's edge than the centre formula 0.47 R_c NA says, because the
     lens's diffraction brings in light of the core. Sideways travel (rms per axis): 0.17, 0.54, 1.50 mm.
  7. **Wavelength steps, F3 (frames follow the formula on average; the 0.05 bound missed).** 4 objects per material.
     Over 540 ring-and-step values: rms difference 0.016, bias -0.002, largest 0.090, 6 above 0.05, in the
     smallest rings. Half the correlation is lost at steps of 0.058, 0.024 and 0.019 nm (0.05, 0.2, 0.8 mm; rings
     0.5 to 1.5 mm); metal stays at 1; with 30% surface light the curves level off above zero.
  - *Not in the plan, or changed after a first look.* (i) Rings are scored only above 0.002 of the centre's brightness
    (in the code before any frame was scored, not in (r)). (ii) A first full run of the frames was discarded. Its
    frames were 7.7 times dimmer than intended (the image was not normalized for the light the pupil removes), and K^2
    read 15 to 25% low in the outer rings. A check against the known mean brightness, which does not involve F1,
    traced that to the fit of the spot's brightness trend inflating the bare-metal reference by about 15%. The trend
    is now a local parabola fit to the log of the ring means plus the cos and sin 2-phi terms of the oval glow, and the
    converter has a black-level pedestal. The numbers above are from the rerun. (iii) Objects per material: 8 for F1, 4
    for the step experiments; wavelength steps of 0.005 to 1 nm. (iv) The beam-step frames leave out the cross term
    between the two polarizations. (v) A second kernel for index 1.4 was computed and not used.
  - *Corrections made.* `docs/WAVE_METHODS.md` 4B said the beam should move a fraction of a millimetre and the speckle
    from inside would change. With a collimated beam it does not: the speckle correlation stays above 0.9 for steps of
    0.3 beam radii whatever the material. The test needs a wavefront with curvature (a beam diverging from or
    converging to a point), where the correlation against the step is the squared Fourier transform of the sideways
    travel, or steps of about the beam radius. 4B, 1A and the capture list are rewritten accordingly. I had also
    told Dr. Zhang (22 November) the test could be tried with the arm as it is; that holds only if the beam diverges.
  - *Reading.* A camera that records brightness still measures field correlations: speckle variance and the
    correlation between speckle frames are squared field correlations, and the simulation reproduces that from the
    wave equation up to camera frames. For the rig: the spot must cover many grains (beam at least 40 pixels across at
    3 pixels per grain); a multimode diode makes M a path-length meter where a single-frequency laser stops at 2, at
    the price of having to measure the diode's spectrum; beam steps need a diverging beam. None of this says anything
    yet about real materials. Next: synthetic training frames with random transport length, absorption, surface share,
    brightness and print; a pilot capture; larger particles, internal reflection and fibres in the simulator.

- **2026-11-30, 02:08 CST. (t) What the existing 3DAI files can still give; a correction about the export; plan for a model
  comparison.** Dr. Zhang asked (26 to 28 November) to get the methods working on the data already collected before
  collecting more, and sent a second Gemini chat ("Ring-Resolved Laser Speckle and Subsurface Scattering Reservoir
  Sensing") that says the existing red and green laser images can be fed in directly and recommends a ridge
  classifier, then gradient-boosted trees, then a sequence model (Mamba) once there are thousands of spots.
  - *Three checks today, none using labels.*
    1. `laser_zoom.jpg` (in 80 scan folders, not used so far) is the scanner's diagnostic sheet. Its "lit (raw, zoom
       x2)" panels are crops at the camera's own pixel scale, shown doubled (grey levels differ by 0.9 to 1.4 inside a
       2 x 2 block against 1.7 to 2.7 between neighbouring blocks). Matched against the previews, their scale is 1.25
       to 1.3 in four of five scans (1.1 in one). So the previews lost about a quarter of the resolution, not the
       factors 1.6 and 2.4 that (m)'s simulation assumed.
    2. Could the camera's other two colour channels serve as a second, weaker exposure of the clipped spot? No. In
       every clipped spot (80, 79 and 70 for channels 1, 2 and 4) the other two channels are clipped in part of the
       core too, and where the laser's own channel is unclipped the ratio of the other channels to it is not a fixed
       fraction: its median over spots runs from -0.33 to +0.56 across brightness levels, with interquartile ranges
       0.4 to 1.1 wide.
    3. The scanner's software and notes (`greatroboticslab/3DAI` at 6556bec: `SIDE_CAMERA.md`,
       `scanner_system/kinect_laser_sequence.py`). The laser frames are the Kinect's colour frames. The Kinect's
       exposure cannot be set and its automatic exposure always lands on the long setting; `SIDE_CAMERA.md`
       (19 September) measured the spot core at 7 times or more over the 8-bit ceiling and the halo at 1 to 2% of the
       core. The software already supports a second camera with manual exposure (`cam_*` frames and features), and
       those columns are empty in the dataset.
  - *Correction.* Entries (m) and (n) and my plan sent to Dr. Zhang on 22 November put the full-resolution export
    first. The export holds the same Kinect frames without JPEG: the clipping stays (227 of 229 spots) and the
    resolution rises by about a quarter. It is still worth having for the fringe stacks (method 2C), but it cannot
    make methods 1, 2A or 4 testable. What can is a camera with manual exposure, zoomed in on the spot.
  - *Done about it.* `capture/wave_pilot_capture.py`: for the scanner's relay board and any camera Windows sees as
    a video device, a bracket of three manual exposures, two frames per setting, lasers off and each laser, PNG files
    and a record of every setting; a `check` mode proposes the bracket. Tested only with its simulated camera and
    relay board, not on the rig.
  - *Plan, before running: other readouts on the existing files* (`experiments/e03_wave_methods/posthoc_models.py`).
    Same scans, objects (31 in five materials), feature sets and leave-one-object-out split as E03, with a ridge
    classifier, gradient-boosted trees and a random forest on the sets S (scattering fit), SPK (speckle M), E02 (spot
    shape) and L (the lab's own laser features); labels shuffled among objects 100 times (20 for the forest); P raw
    and with Holm's correction over the twelve tests. Exploratory. Expectation: no set with any readout exceeds 0.45
    object-level balanced accuracy (chance 0.20) or passes Holm at 0.05; E02 and L may again beat shuffled labels
    without correction, as they did in (n) with features that follow the object's look. A sequence model is not run:
    31 objects cannot train one, which that chat's own table says as well.

- **2026-11-30, 02:26 CST. (u) Other readouts on the existing 3DAI files: none passes the correction.**
  As planned in (t): 31 objects, 5 materials (chance 0.20), leave one object out,
  object-level balanced accuracy, labels shuffled among objects (100 times; 20 for the forest), Holm over the 12 tests
  (`results/e03/posthoc_models.json`).
    - S: ridge 0.183 (shuffled 0.186, P = 0.48, Holm 1.00); boosted trees 0.163 (shuffled 0.187, P = 0.63, Holm 1.00); random forest 0.237 (shuffled 0.183, P = 0.14, Holm 1.00).
    - SPK: ridge 0.200 (shuffled 0.228, P = 0.57, Holm 1.00); boosted trees 0.087 (shuffled 0.174, P = 0.97, Holm 1.00); random forest 0.125 (shuffled 0.166, P = 0.90, Holm 1.00).
    - E02: ridge 0.362 (shuffled 0.165, P = 0.02, Holm 0.24); boosted trees 0.113 (shuffled 0.181, P = 0.95, Holm 1.00); random forest 0.188 (shuffled 0.198, P = 0.71, Holm 1.00).
    - L: ridge 0.267 (shuffled 0.173, P = 0.12, Holm 1.00); boosted trees 0.254 (shuffled 0.175, P = 0.11, Holm 1.00); random forest 0.263 (shuffled 0.188, P = 0.10, Holm 1.00).
  - Best: E02 with ridge, 0.362
    [0.16, 0.51], P = 0.020, Holm 0.24.
    1 of 12 tests are below 0.05 before the correction and 0 after. 0 exceed 0.45
    (expectation held).
  - *Deviation.* The boosted trees are 60 trees of depth 2 with the classes weighted equally, not the histogram
    variant the script first used: that one needed 2 s per fit, and its run was stopped after the first line (S
    with ridge, the same value as above) and before any tree result was seen.
  - *Reading.* A different readout does not change (n): on these files the wave-method features (S, SPK) stay at
    chance with every model, and the older feature sets (E02, L) stay where they were, modestly above shuffled labels
    at best and following the object's look. The limit is the frames (blown-out cores from a camera whose exposure
    cannot be set, grains smaller than a pixel), not the classifier. A sequence model was not run: 31 objects cannot
    train one. Next is the pilot capture of (t).

- **2026-11-30, 03:04 CST. (v) Plan for E05: a synthetic pilot. Does the readout name the material regardless of looks, and which
  camera settings does it need?** Simulation only (`experiments/e05_synthetic_pilot`). Written before the full set was
  generated or any readout was fitted.
  - *Why.* The real capture waits for a camera with manual exposure. Dr. Zhang proposed synthetic data as part of the
    training pipeline (22 November). E05 uses E04's simulator for that, and at the same time tests the analysis code
    meant for the real pilot (`analyze_pilot.py`) against a known truth.
  - *Objects.* 240, in six made-up classes: bare metal (surface light only, 40 objects), and volume scatterers "strong"
    (transport length 0.05 or 0.08 mm), "medium" (0.2 or 0.3 mm) and "weak" (0.8 or 1.2 mm), each at two absorptions,
    with 0 to 15% surface light; "strong glossy" and "medium glossy" are the same with 30 to 50% surface light (40
    objects per class). A scene is one combination of transport length and absorption (12 scenes; the metal objects are
    split into 4). Every object gets looks drawn independently of its class: brightness 0.3 to 1, stray light, and for
    half of them a surface print (contrast 0.05 to 0.3, grain 0.1 to 1 mm) that multiplies laser and room light alike.
  - *Camera settings.* Standard = the pilot's: beam radius 20 pixels, speckle grain 3 pixels, three exposures 8 times
    apart, two frames per setting, lasers-off and lit frames, lossless 8-bit with a tone curve (gamma 2.2), shot and
    read noise, multimode laser. Then one change at a time: single-frequency laser; beam radius 10, 5 and 2.5 pixels
    (same f-number, so the grain stays 3 pixels); one exposure that does not clip; one exposure 40 times over; one
    frame; JPEG at quality 90 with 4:2:0 colour; and a Kinect-like setting (2.5-pixel radius, grain of one pixel, one
    frame 40 times over, JPEG).
  - *Analysis.* `analyze_pilot.py`, on every setting: tone curve from the exposure bracket, exposures merged (longest
    unclipped per pixel), lasers-off subtracted, print divided out with the lit frame, spot centre, smooth trend, and
    per ring (0.25 to 3.5 beam radii in 13 rings) the speckle contrast K^2 from the product of the two frames'
    residuals and the mean brightness. Rings with fewer than 30 usable pixels or below 0.001 of the brightest ring are
    missing values. The beam radius in pixels is given (a rig constant).
  - *Features and readout.* P: log of each ring's brightness over the first ring's (shape only). M: K^2 per ring.
    Controls: total laser brightness and the measured print contrast. Readout: ridge classifier (also boosted trees),
    missing values imputed by the median inside each fold. Test: leave one scene out, so a test object's transport
    length and absorption combination was never in training; balanced accuracy over the 240 objects (chance 0.167),
    bootstrap over objects.
  - *Seen during development* (6 trial objects of one scene and the metal reference): the centre finder first locked
    onto single speckle grains and the trend window did not scale with the spot; both were fixed on that trial. After
    the fix the trial's K^2 over the metal reference matched F1 ring by ring within about 25% per object, the
    brightness profile within 5% (12% on metal), the tone curve came out at 2.20 and the print contrast was recovered
    to 0.01. Per-setting K^2 values of those six objects were seen; no readout was fitted.
  - *Predictions.*
    1. Analysis against the truth, standard setting, the 48 objects that carry the truth: the median over objects and
       scored rings of |K^2 / metal reference / F1 - 1| is at most 0.15; the profile relative to the first ring is
       within 10% in the median.
    2. Standard setting, P and M together: balanced accuracy at least 0.80. The controls alone: at most 0.30.
    3. Looks: trained only on bright objects without print and tested on dim or printed ones (still leaving the scene
       out), the accuracy is within 0.10 of prediction 2's.
    4. M alone reaches at least 0.50; adding M to P does not lower the accuracy (whether it raises it is open). With a
       single-frequency laser M alone is at least 0.15 lower than with the multimode laser.
    5. Camera settings, P and M together: Kinect-like at most 0.40; one exposure 40 times over at least 0.15 below
       standard; beam radius 2.5 pixels at least 0.20 below standard; one frame within 0.05 of standard; with JPEG, M
       alone at least 0.15 below its standard value.
  - *Not covered.* One laser per object, one pose, a circular beam, the same rig for all objects, made-up materials,
    Rayleigh scatterers. The result is what the camera and the analysis must do, and an upper bound for real data.

- **2026-11-30, 03:23 CST. (w) E05 results: the pilot analysis recovers the truth, the readout names the class of unseen scenes
  regardless of looks, and 4 of 12 sub-predictions missed.** As planned in (v); 240 objects, 16 scenes, chance
  0.167; `results/e05/summary.json`, figures in `results/e05/figs`.
  1. **Analysis against the truth (held).** Standard setting, 48 objects with the truth: K^2 over the metal
     reference (0.664) against F1, median absolute deviation 0.057, median bias
     -0.004 (largest class: 0.083); brightness profile
     0.033. The same code run on the 24 captures saved as files gives the same K^2 up to the beam
     radius it measures itself (median difference 0.015).
  2. **Standard setting.** Profile and speckle together, ridge: 0.796 [0.75, 0.84]; predicted at least 0.80, missed by
     0.004. Controls (total brightness, measured print contrast): 0.271 (at most 0.30: held). The other
     planned readout, boosted trees: 0.933 [0.90, 0.96]. Right per class with ridge: metal 40/40, strong 25/40, strong glossy 29/40, medium 22/40, medium glossy 35/40, weak 40/40; the errors are
     between neighbouring scattering strengths and between glossy and not.
  3. **Looks (held).** Trained only on the 56 bright objects without print, tested on the 184 dim or printed ones:
     0.719 [0.66, 0.78]; the same objects with all others in training: 0.809. The gap mixes
     the change of looks with a training set a quarter the size. Within a class the looks explain a median 0.089 of a
     feature's variance (90th percentile 0.189); four random regressors would explain 0.103.
  4. **Speckle and profile.** Speckle alone 0.542 (at least 0.50: held), profile alone 0.733, together
     0.796 (adding speckle does not lower it: held; it adds 0.062). Single-frequency laser: speckle alone
     0.704, together 0.742. Predicted: speckle alone at least 0.15 lower than with
     the multimode laser. Missed, and reversed: it is 0.163 higher.
  5. **Camera settings** (together / profile / speckle):
       standard: 0.796 / 0.733 / 0.542
       single-frequency laser: 0.742 / 0.700 / 0.704
       spot radius 10 px: 0.838 / 0.692 / 0.525
       spot radius 5 px: 0.775 / 0.575 / 0.567
       spot radius 2.5 px: 0.467 / 0.267 / 0.367
       one exposure, not clipped: 0.762 / 0.633 / 0.600
       one exposure, 40x over: 0.742 / 0.600 / 0.579
       one frame: 0.767 / 0.738 / 0.642
       JPEG quality 90: 0.750 / 0.733 / 0.625
       Kinect-like: 0.267 / 0.250 / 0.233
     Kinect-like at most 0.40: held. One exposure 40 times over at least 0.15 below standard: missed (it is 0.054
     below). Beam radius 2.5 pixels at least 0.20 below: held (0.329 below). One frame within 0.05: held. With JPEG,
     speckle alone at least 0.15 below its standard value: missed, reversed (+0.083).
  - *Reading.*
    - The analysis meant for the real pilot works on frames with a known answer, files included.
    - Under the pilot's settings the six classes are named well above the controls, and looks the readout never saw
      cost little. The trees are far ahead of the linear readout (0.93 against 0.80), so the classes are not linearly
      separable in these features; a strictly linear readout, as the reservoir framing asks, leaves accuracy unused.
    - Spot size in pixels decides: the result holds down to a beam radius of 5 pixels and collapses at 2.5.
    - A blown-out core costs little when the spot is large enough (0.05). I had named the clipped cores as the
      reason the scanner's frames fail; in this simulation that alone is not enough of a reason.
    - With a single-frequency laser the speckle alone names the classes better than with the multimode diode (0.70
      against 0.54), and with the profile the multimode diode is ahead (0.80 against 0.74). My statement of
      22 November that a multimode diode is the better choice for the speckle method is not supported as a general
      rule; the two are within about 0.05 once the profile is used.
    - Speckle alone scores higher with one frame or with JPEG than under the standard setting. A possible reason, not
      tested: K^2 computed without the two-frame product, or after JPEG, also follows the ring's brightness, so it
      acts as a second profile. The "speckle alone" column is therefore not a clean measure of speckle information
      under the degraded settings.
  - *A flaw of the plan, and the next step.* The Kinect-like setting used a beam radius of 2.5 pixels. The scanner's
    real spots are larger: beam sigma 1.7 to 5.7 pixels in the previews ((m)), so a 1/e^2 radius of 3.4 to 11 pixels,
    and about 1.27 times that in the camera's own pixels. The planned setting therefore says nothing about why the
    scanner's frames fail. Post hoc, the Kinect-like setting is run at 5 and 10 pixels, and a one-pixel grain alone at
    5 and 10 pixels (entry (x)).

- **2026-11-30, 04:09 CST. (x) Post hoc to E05: an error in my centre finder on clipped spots, corrected; the Kinect-like setting at
  the scanner's real spot sizes.** Not in (v).
  - *Why.* From (w): the planned Kinect-like setting had a beam radius of 2.5 pixels, while the scanner's spots have a
    1/e^2 radius of 3.4 to 11 pixels in the previews, and the scanner's cores are clipped out to 1.3 to 2.1 beam radii
    ((m)). Here "N times over" is the exposure relative to the standard one, in which the mean brightness at the peak
    of the brightest object is a tenth of the camera's range. In twelve objects looked at (three each of metal, strong,
    medium, weak; `check_centre.py`, `results/e05/centre_check.json`), 40 times over clips the core out to 0.4 to 1.0
    beam radii and 400 times over out to 1.1 to 2.5 (metal and strong 1.1 to 1.4, medium 1.3 to 1.8, weak 2.2 to 2.5).
    So 400 times over is the setting that looks like the scanner's frames; the plan's 40 times was too mild.
  - *First run* (03:38; six settings, the same 240 objects, readouts and test as in (w)). Ridge on profile and speckle
    together / profile / speckle / boosted trees:
    - Kinect-like, radius 5 px: 0.617 [0.56, 0.67] / 0.592 / 0.458 / 0.579; rings with a speckle value 79%
    - Kinect-like, radius 10 px: 0.604 [0.56, 0.65] / 0.529 / 0.579 / 0.646; rings with a speckle value 76%
    - Kinect-like 400x over, radius 5 px: 0.542 [0.49, 0.59] / 0.483 / 0.537 / 0.529; rings with a speckle value 72%
    - Kinect-like 400x over, radius 10 px: 0.629 [0.58, 0.68] / 0.583 / 0.588 / 0.533; rings with a speckle value 98%
    - radius 5 px, grain 1 px: 0.775 [0.73, 0.82] / 0.713 / 0.513 / 0.838; rings with a speckle value 83%
    - radius 10 px, grain 1 px: 0.779 [0.73, 0.83] / 0.733 / 0.529 / 0.867; rings with a speckle value 79%
  - *The error.* In that table the most overexposed setting has the fewest missing rings (98% of the rings carry a
    speckle value at 400 times over and 10 pixels, 76% at 40 times). That cannot be: a clipped ring has no usable
    pixels. Cause: `centre()` in `analyze_pilot.py` counted clipped pixels as dark. With a core clipped beyond about
    half a beam radius the brightest point of the smoothed image is then on the rim of the clipped area, and the
    centroid stays there. Measured on the twelve objects, whose centre is known: off by 1.0 to 3.1 beam radii in the
    settings 400 times over; in the settings 40 times over by at most 0.14 on metal and strong, 0.1 to 0.9 on medium
    and 0.5 to 1.2 on weak objects; at most 0.04 without clipping. The rings were drawn around the wrong point, by an
    amount that depends on the class.
    - Affected: every setting with a clipped core. From (w): "one exposure, 40x over" (0.742) and "Kinect-like"
      (0.267), with the two verdicts and the one reading that rest on them; and the first run above.
    - Not affected: the settings with the exposure bracket or one unclipped exposure. They have no clipped pixels,
      and for them the corrected code does what the old code did (the two unclipped settings of this entry come out
      identical, value for value, in the rerun). So prediction 1, the standard result, the looks test, the laser
      comparison, spot size, one frame, JPEG and the 24 captures analysed from files stand. E03's analysis of the real
      frames has its own centre finder (the centroid of the clipped area) and is not affected.
  - *Correction.* Clipped pixels count as a plateau at the brightest unclipped level, and the centroid's window widens
    until the plateau fills at most 35% of it. Pixels that are clipped with the lasers off (a lamp) still count as
    dark; the simulation has none. On the same twelve objects the centre is then within 0.15 beam radii in every
    setting (the largest errors are printed objects in settings whose lit frame is clipped, so the print is not
    divided out).
  - *Rerun with the corrected centre.* The first six settings have the same frames as in the first run. Three are
    added: the two affected planned settings (new noise), and the pilot's setting with a single exposure 400 times
    over. Last column: the same test on random subsets of 30 objects (5 per class, 200 draws; median, 5th to 95th
    percentile), about the size of the existing 3DAI set (31 objects).
    - Kinect-like, radius 5 px: 0.688 [0.64, 0.74] / 0.617 / 0.475 / 0.692; rings with a speckle value 80%; 30 objects 0.50 (0.36 to 0.63)
    - Kinect-like, radius 10 px: 0.571 [0.52, 0.62] / 0.604 / 0.471 / 0.679; rings with a speckle value 73%; 30 objects 0.43 (0.30 to 0.60)
    - Kinect-like 400x over, radius 5 px: 0.613 [0.56, 0.67] / 0.525 / 0.550 / 0.692; rings with a speckle value 64%; 30 objects 0.50 (0.33 to 0.67)
    - Kinect-like 400x over, radius 10 px: 0.662 [0.61, 0.71] / 0.571 / 0.575 / 0.617; rings with a speckle value 66%; 30 objects 0.55 (0.37 to 0.73)
    - radius 5 px, grain 1 px: 0.775 [0.73, 0.82] / 0.713 / 0.513 / 0.838; rings with a speckle value 83%; 30 objects 0.67 (0.50 to 0.80)
    - radius 10 px, grain 1 px: 0.779 [0.73, 0.83] / 0.733 / 0.529 / 0.867; rings with a speckle value 79%; 30 objects 0.57 (0.43 to 0.70)
    - one exposure, 40x over (corrected centre): 0.787 [0.74, 0.84] / 0.679 / 0.529 / 0.875; rings with a speckle value 85%; 30 objects 0.60 (0.43 to 0.77)
    - Kinect-like (corrected centre): 0.329 [0.28, 0.38] / 0.200 / 0.250 / 0.517; rings with a speckle value 17%; 30 objects 0.33 (0.20 to 0.47)
    - one exposure, 400x over: 0.742 [0.69, 0.79] / 0.646 / 0.588 / 0.742; rings with a speckle value 69%; 30 objects 0.60 (0.43 to 0.77)
    From (w), unclipped: standard 0.796 (on 30 objects 0.57 (0.40 to 0.73)), spot radius 10 px 0.838, 5 px 0.775,
    one exposure not clipped 0.762. Chance 0.167.
  - *Reading.*
    - The wrong centre neither made nor hid the main result: the four Kinect-like settings gave 0.54 to 0.63 with it
      and give 0.57 to 0.69 without it.
    - The two affected results of (w), redone. "One exposure, 40x over": 0.787 with the right centre (0.742 before),
      level with the standard's 0.796; the verdict "at least 0.15 below the standard" stays missed. "Kinect-like"
      (2.5 pixels): 0.329 (0.267 before); the verdict "at most 0.40" stays held for the ridge readout it was made
      for (the trees reach 0.517 there). The count of (w), 4 of 12 missed, does not change. Its reading that a
      blown-out core costs little stands, now on a correct analysis: 0.01 at 40 times over.
    - Clipped as far as the scanner's frames and otherwise the pilot's setting ("one exposure, 400x over"), ridge
      loses 0.05 (0.742) and the trees 0.19 (0.933 to 0.742): what the trees had over ridge sat in the inner rings.
    - **The scanner-like settings at the scanner's spot sizes do not fail.** One frame, JPEG, a grain of one pixel, the
      core clipped 400 times over, beam radius 5 and 10 pixels: 0.613 and 0.662 with 240 objects, 0.50 and 0.55 in the
      median with 30 objects (5th percentile 0.33 and 0.37); chance 0.167. On the existing files the wave features
      score 0.09 to 0.24 at a chance of 0.20 (31 objects, (u)). So this simulation does not reproduce the failure of
      the existing files. The camera limits it contains (clipping, one frame, JPEG, a small spot, a one-pixel grain,
      30 objects) are not enough to explain it.
    - That corrects me. In (t), the README, the capture README, the weekly note of 29 November ("the reason is the
      camera, not the method") and the message to Dr. Zhang I gave the Kinect's uncontrolled exposure as the reason
      the existing files fail. This simulation does not support that as the whole reason. What stays true: the
      clipped cores take away the rings the methods were built around (at 400 times over 64 to 69% of the rings carry
      a speckle value, against 79 and 83% without clipping at 10 and 5 pixels, and the lost ones are the inner ones)
      and the surface share, so the methods as designed cannot be run on those frames.
    - What the simulation leaves out, any of which could be the missing reason. None is tested here. (i) Real objects
      under one material label differ far more among themselves than these classes do (paint, tape, coatings,
      roughness; in (b) the beam followed the surface, not the bulk). (ii) One flat pose at one distance, against
      tilted and curved surfaces at varying distance. (iii) The camera's own processing (exposure and gain chosen per
      object, demosaicing of a red spot, sharpening, downscaled previews) and stray light inside the lens around a
      core far over the range, which adds a halo that does not depend on the material. (iv) The features: E03 used a
      model fit and M(r), not these ring features.
    - (iv) can be settled with the files we have, by running this analysis and these readouts on the existing 3DAI
      frames. Not done here.
    - Sample size. At the standard setting 30 objects give 0.57 in the median (0.40 to 0.73), against 0.796 with 240.
      A pilot of 10 to 12 objects cannot train a readout. It can check the physics: M(r) against the metal reference,
      the two red lasers agreeing, the two poses agreeing, the order of the materials.
    - Not interpreted: the 5 and 10 pixel settings change order between 40 and 400 times over (0.69 and 0.57, then
      0.61 and 0.66), and trees against ridge changes sign between settings. Differences of about 0.05 between
      neighbouring settings are inside the intervals.
  - *Code.* `analyze_pilot.py` (`centre`), `make_synthetic.py --conditions extra`, `run_e05.py --extra`
    (`results/e05/summary_posthoc.json`; the first run is kept as `summary_posthoc_before_centre_fix.json`),
    `check_centre.py`. The capture for the real pilot brackets its exposures so that the shortest one does not clip;
    with the old centre finder a capture whose shortest exposure still clipped would have been analysed around the
    wrong point without any warning.

- **2026-11-30, 04:26 CST. (y) Addendum to (x): the planned table of (w) recomputed with the corrected centre, on the same frames.**
  Post hoc. (x) redid the two affected settings with new noise. Here all ten planned settings are generated again from
  the same seeds, so the frames are those of (w), and analysed with the corrected `analyze_pilot.py`
  (`results/e05_corrected_centre/summary.json`; scoring as in (v)).
  - Features identical, value for value, in 8 of the 10 settings: standard, single-frequency laser, spot radius 10 px, spot radius 5 px, spot radius 2.5 px, one exposure, not clipped, one frame, JPEG quality 90.
  - Ridge on profile and speckle together / profile / speckle, as in (w) -> with the corrected centre:
    - standard: 0.796 / 0.733 / 0.542 -> 0.796 / 0.733 / 0.542; identical
    - single-frequency laser: 0.742 / 0.700 / 0.704 -> 0.742 / 0.700 / 0.704; identical
    - spot radius 10 px: 0.838 / 0.692 / 0.525 -> 0.838 / 0.692 / 0.525; identical
    - spot radius 5 px: 0.775 / 0.575 / 0.567 -> 0.775 / 0.575 / 0.567; identical
    - spot radius 2.5 px: 0.467 / 0.267 / 0.367 -> 0.467 / 0.267 / 0.367; identical
    - one exposure, not clipped: 0.762 / 0.633 / 0.600 -> 0.762 / 0.633 / 0.600; identical
    - one exposure, 40x over: 0.742 / 0.600 / 0.579 -> 0.783 / 0.679 / 0.508; features changed in 240 of 240 objects
    - one frame: 0.767 / 0.738 / 0.642 -> 0.767 / 0.738 / 0.642; identical
    - JPEG quality 90: 0.750 / 0.733 / 0.625 -> 0.750 / 0.733 / 0.625; identical
    - Kinect-like: 0.267 / 0.250 / 0.233 -> 0.358 / 0.217 / 0.267; features changed in 181 of 240 objects
  - Verdicts of (v) under the corrected analysis: none changes.
  - Two more checks of the correction. The 24 captures analysed from files give the same ring table, value for value,
    with both versions of the code (same reference object). Under the standard setting none of the 240 objects has a
    pixel that is clipped in the shortest exposure.
  - *Reading.* Eight of the ten rows of (w) stand exactly. The two rows with a clipped core change: one exposure 40
    times over is 0.783, 0.013 below the standard (0.742 with the wrong centre), and Kinect-like at 2.5 pixels is
    0.358 (0.267). No verdict changes, so (w)'s count of 4 of 12 missed stands. These same-frame numbers replace the
    new-noise ones of (x) for the two settings (0.787 and 0.329); each pair agrees within 0.03.
  - *For the write-up.* The planned table is taken from `results/e05_corrected_centre/summary.json`, the added
    settings from `results/e05/summary_posthoc.json`; `results/e05/summary.json` stays as the record of the run as
    planned. The figure of the camera settings is redrawn from the two (`results/e05_corrected_centre/figs`).

- **2026-11-30, 15:06 CST. (z) Plan for E06: the pilot analysis and E05's readout on the existing 3DAI frames.** Written before any
  readout was fitted to the real frames with their labels (`experiments/e06_pilot_analysis_3dai`).
  - *Why.* (x) ended with four candidate reasons why the existing files stay at chance while simulated frames with the
    scanner's limits do not. One of them can be settled with the files we have: (iv), the features. E03 used a model
    fit and one speckle number per spot; the simulation used the brightness and the speckle contrast in rings. Here
    the real frames go through the simulation's analysis and the simulation's readout.
  - *Data.* E03's scan table (80 scans). Test set as in E01, E03 and (u): the 31 objects of the five materials with at
    least two objects (plastic 16, metal 8, paper 3, cardboard 2, foam 2), 72 scans, chance 0.20. Frames: the
    800-pixel JPEG previews, the laser frame and the lasers-off frame of the same scan, in the laser's own colour
    plane (red for the two 635 nm lasers, "red 1" = channel 1 and "red 2" = channel 2; green for the 530 nm laser,
    channel 4).
  - *Analysis.* `analyze_pilot.analyze` as E05's scanner-like settings ran it: one exposure, one frame, the lasers-off
    frame subtracted, no lit frame (in E05's settings 400 times over the lit frame is clipped, so the print is not
    divided out there either), 13 rings from 0.25 to 3.5 beam radii, a ring with fewer than 30 usable pixels or below
    0.001 of the brightest ring is a missing value. What the real frames need in addition, fixed here:
    1. Tone curve. The previews are sRGB. Their values are re-encoded to the power law the analysis assumes (2.2), so
       the linear values are exact; a pixel then counts as clipped from sRGB level 241.
    2. Beam radius, a rig constant per laser: twice E03's label-free beam width, 6.2 pixels (red 1), 11.4 (red 2) and
       3.4 (green). E05's simulated radii next to them are 5, 10 and 2.5 pixels.
    3. Where the spot is. E05's frames are centred on the beam. Here the window (4 beam radii each way, as in E05)
       starts at E03's spot position and is moved onto the centre the analysis finds, until that centre stays within
       a quarter of a beam radius; if it has not settled after 6 moves, the rings go around E03's position.
       (`analyze` gained an optional argument that puts the rings around a given point; without it its output on the
       24 simulated captures of (w) is unchanged, value for value.)
    4. Usable spots: found by E03, signal-to-noise at least 5, not flagged invalid in the lab's table: 80, 79 and 70
       of the 80 scans for red 1, red 2 and green. An unusable spot gives missing values.
  - *Features, readout, test.* Features as in E05 (`run_e05.features`): P, the log of each ring's brightness over a
    reference ring, and M, K^2 per ring; a column with values in fewer than 20% of the scans is dropped. Readout: the
    ridge classifier of E05 and (u) (also the boosted trees), missing values imputed by the median inside each fold.
    Test as in (u): leave one object out, an object gets the class with the highest mean score over its scans,
    balanced accuracy over the 31 objects, labels shuffled among objects, bootstrap over objects.
  - *Primary tests* (three; 1,000 shuffles each; Holm's correction over the three): ridge on P and M of red 1; of
    red 2; of the three lasers together.
  - *The twin: what the simulation predicts for a set built like this one* (`run_e06.py twin`; simulation only; run
    before this entry). From E05's 240 simulated objects, 500 draws of 31 objects in five classes of 16, 8, 3, 2 and 2
    (five of the six simulated classes, dealt to the sizes at random; a class's objects spread evenly over its
    scenes), ridge on P and M, leave one scene out, balanced accuracy, chance 0.20. Median, then 5th to 95th
    percentile:
    - Kinect-like 400x over, radius 5 px: 0.506, 0.275 to 0.750
    - Kinect-like 400x over, radius 10 px: 0.550, 0.321 to 0.796
    - Kinect-like (40x over), radius 5 px: 0.502, 0.279 to 0.750
    - Kinect-like (40x over), radius 10 px: 0.481, 0.287 to 0.700
    - Kinect-like, radius 2.5 px: 0.362, 0.163 to 0.583
    - standard (the pilot's setting): 0.617, 0.366 to 0.838
    So even where the method works, a set of this size and shape gives anything from about 0.3 to 0.8. Red 1 is
    compared with the 5-pixel twin and red 2 with the 10-pixel twin (400 times over; the 40 times twins are within
    0.07 in the median and 0.04 in the 5th percentile). The twin has one capture and one laser per object; the real
    set has two poses and three lasers, so the twin is the lower bar.
  - *Reading rule, per red laser, fixed here.* "At the simulation's level": at or above the twin's 5th percentile
    (0.275 for red 1, 0.321 for red 2). "Above shuffled labels": P below 0.05 after Holm.
    - Both: the ring features work on the real frames about as the simulation predicts, and E03's features were the
      reason for its failure.
    - Neither: the features were not the reason; the gap is something the simulation lacks.
    - At the simulation's level but not above shuffled labels: the set is too small to tell.
    - Above shuffled labels but below the simulation's level: some signal, less than the simulation predicts.
    The three lasers together have no twin; their bar is the higher of the two (0.321).
  - *Secondary, with uncorrected P, not used for the reading.* The three primary tests with the rings around E03's
    centre instead of the analysis' own (1,000 shuffles each). P alone and M alone for each red laser; the green
    laser; the two red lasers together (200 shuffles each). Boosted trees on the three primary sets (100 shuffles
    each).
  - *Also planned.*
    - The simulation's own readout on the real spots. Ridge trained on all 240 simulated objects of the matching
      scanner-like setting as metal against the rest (features with the simulation's reference ring and columns),
      applied without retraining to red 1 and red 2. An object's score is the mean over its scans. Area under the ROC
      curve for the 8 metal objects against the 23 others; labels shuffled 10,000 times.
    - E03's validity checks on the ring features, in a form that means the same for every laser (the log step of the
      brightness from one ring to the next, and K^2 per ring): the share of a feature's variance between materials
      (eta squared, on object means) and how much of it the object's look at the spot explains within a material.
      The same eta squared by class in the simulated scanner-like settings is 0.65 and 0.72 for the profile steps and
      0.58 and 0.52 for the speckle (5 and 10 pixels, median over rings); with no material signal at all, 31 objects
      in five classes give 0.13.
  - *Seen while preparing. None of it used the labels.*
    - Centre. The analysis' centre against E03's: median distance 0.10, 0.16 and 0.10 beam radii (red 1, red 2,
      green). In 4, 12 and 1 spots the two are more than one beam radius apart. By eye these are of two kinds: cores
      clipped so far out that E03's centre, taken inside a 51-pixel box, is off the middle of the clipped disc; and
      spots where the laser makes two features, a small bright glint and a broad glow 15 to 60 pixels away, of which
      E03 took the glint and the analysis takes the glow. One green spot did not settle and takes E03's position. The
      simulation has one feature per frame.
    - Clipping, by the measure (x) used for the simulation (radius of a disc with the clipped area): median 0.68,
      1.11 and 1.29 beam radii; quartiles 0.43 to 1.19, 0.39 to 1.88 and 0.91 to 3.41. Simulation: 0.4 to 1.0 at 40
      times over, 1.1 to 2.5 at 400 times over. (x) set the simulation against E03's figure of 1.3 to 2.1, which is
      the distance of the farthest clipped pixel, a different measure. Like for like, the real frames lie across both
      simulated settings and not at the 400 times one. Both settings scored alike in (x), so its reading stands.
    - Rings with a speckle value: 80%, 78% and 40% of the rings of usable spots (simulated scanner-like settings 64 to
      80%). 18 of the 70 green spots have no ring at all.
    - Room light. With the lasers off, the level at the spot is half of the level at which a pixel clips (median
      0.47, 0.50 and 0.50; lower quartile 0.10 to 0.23, upper quartile 0.69 to 0.73). The scanner records the lasers
      with the room light on and the Kinect exposes for the room. In the simulation the lasers-off level is 0.0005 to
      0.05 of the clip level. So at the median real spot the laser has a factor of two between the room light and the
      ceiling, and each ring value is the difference of two frames that both carry the room-lit object. A fifth
      candidate for what the simulation lacks, next to (i) to (iv) of (x). Not tested here.
    - The features themselves, real against simulated (400 times over, 5 and 10 pixels). Of the real values that are
      present, 63% (red 1) and 88% (red 2) lie inside the range the simulated setting produced for the same feature.
      The real halo is much flatter: from the ring at 1.25 to 1.5 beam radii to the outermost ring the median real
      brightness falls by a factor of 6 on both red lasers, the median simulated one by factors of 93 and 135, and at
      1.25 to 1.5 beam radii the median real spot of red 1 is flatter than every simulated object. The real K^2 is
      several times the simulated one and grows outward: medians of 0.09 to 0.94 over the rings on red 1 and 0.05 to
      0.23 on red 2, against 0.01 to 0.07 and 0.01 to 0.05. A K^2 near 1 in a single frame is not speckle of a
      multimode laser; it is noise and scene structure on a weak signal. So before any label is used, the real frames
      do not look like the simulated scanner-like frames in the features the readout gets.
    - Dry run. The scoring code was run once with the materials dealt at random among the objects: the three primary
      tests gave 0.14, 0.21 and 0.08 (P 0.32 to 0.98). The parts of that run that do not depend on labels were seen
      with it: the agreement of the ring features between the two red lasers (median 0.10 for the profile steps, 0.47
      for the speckle) and between the two poses of an object (0.23 and 0.52). No result with the real labels has
      been seen.
  - *Predictions.*
    1. None of the three primary tests reaches its bar (0.275, 0.321, 0.321) and none is above shuffled labels after
       Holm: the features were not the reason. Held with moderate confidence only. E02's spot-shape features reached
       0.36 to 0.40 on these objects ((n), (u)), mostly from the two cardboard objects, and a ring profile is a
       relative of them, so 0.3 to 0.4 on one laser would not surprise.
    2. The simulation-trained metal readout: area under the curve below 0.70 on both red lasers.
    3. Eta squared by material of the real ring features: median below 0.25 for the profile steps and for the
       speckle (simulation 0.52 to 0.72).
    4. With the rings around E03's centre the three primary tests fall into the same cells of the reading rule.
  - *Not covered.* The same 31 objects and the same frames as before: a pass would be a reason to look further, a
    fail removes one explanation, and neither shows what a method does in general. The beam radius is a label-free
    estimate, not a measurement. With one frame per laser, K^2 contains camera noise, JPEG artefacts and whatever of
    the room-lit object the subtraction leaves.

- **2026-11-30, 15:21 CST. (aa) During E06: the beam is about half as wide as E03 took it to be, which corrects (m), (x) and (z); plan
  for two post hoc steps.** Written while E06's scoring is still running. Seen so far of E06: its three primary tests
  (0.138, 0.212 and 0.100 against a chance of 0.20; P = 0.61, 0.31 and 0.81; all below their bars) and the first two
  of the three with E03's centre (0.175 and 0.300; P = 0.46 and 0.13). The results of E06 come in the next entry.
  - *What I found, without labels.*
    - Beam radius. E03 took as a laser's beam width the 10th percentile of the widths of a Gaussian fitted to each
      spot ((m)), and (x) and (z) built on it (6.2, 11.4 and 3.4 pixels as 1/e^2 radii). But the fitted width of a
      clipped spot follows how far the spot is overexposed: its correlation with the log of the clipped area is 0.83,
      0.93 and 0.89 for red 1, red 2 and green. The only two red-1 spots with at most 5 clipped pixels have fitted
      widths of 1.55 and 1.85 pixels, a 1/e^2 radius of 3.1 and 3.7; the narrowest red-2 spot (all 79 are clipped)
      has 2.5, a radius of 5.0. A spot can only be wider than the beam (camera blur, light spreading in the object),
      so the beam radius is at most about 3.3 pixels for red 1 and 5 for red 2, half of what E03's rule gave. For
      green the rule's 3.4 pixels stays: its narrowest spot is 1.3 wide and its one unclipped spot 1.8 (radius 2.6 to
      3.5).
    - Room light and noise (`diagnose_halo.py`). Far from the spot (8 to 12 of the planned beam radii) the difference
      of the laser frame and the lasers-off frame has a median of 0.000, 0.003 and 0.007 of the clip level: the
      subtraction leaves no offset. Its pixel-to-pixel spread there is 0.018, 0.013 and 0.020 of the clip level
      (medians). The outermost ring carries 0.025, 0.058 and 0.037 of the clip level, 1.5, 3.2 and 2.7 times that
      spread, and in 78%, 48% and 41% of the spots less than 3 times. So the K^2 near 1 of (z) is the noise of two
      room-lit JPEG frames on a weak laser signal. The brighter the object in room light, the brighter its outermost
      ring (correlation 0.59, 0.64, 0.54).
  - *Corrections.*
    - (m), (n): the label-free beam width is a width of overexposed spots, about twice the beam for the red lasers.
      E03's features "in beam widths" were in units twice too large; this does not change that they were at chance.
    - (x): "the scanner's spots have a 1/e^2 radius of 3.4 to 11 pixels" should read about 3 to 5. The simulated
      settings (x) called scanner-like were at 5 and 10 pixels. At 2.5 pixels the simulation itself gave 0.36 (ridge,
      (y)) and 0.47 without the other limits ((w)). So (x)'s sentence "the scanner-like settings at the scanner's
      spot sizes do not fail" was made at spot sizes twice too large, and its conclusion (the simulated camera limits
      do not explain the failure of the existing files) is open again. Its clipping comparison changes too: in units
      of the corrected radii the real cores are clipped out to 1.3 (red 1) and 2.5 (red 2) beam radii in the median,
      upper quartile 2.2 and 4.3, so at or beyond the 400 times setting.
    - (z): E06's rings on the red lasers were drawn at about twice the intended radii, and its twins (5 and 10
      pixels) were too favourable. E06 stays as planned and is reported as planned; step A below repeats it at the
      corrected radii.
  - *Plan, step A: E06 on the real frames at the corrected radii.* Beam radius 3.3 pixels for red 1 and 5.0 for red 2
    (green stays at 3.4); everything else as in (z); the same three primary tests with 1,000 shuffles each. Post hoc,
    uncorrected P.
  - *Plan, step B: the simulation as measured* (`make_synthetic.py --conditions measured`, the same 240 objects).
    One frame, JPEG, a grain of one pixel, 400 times over, no lit frame, at beam radii of 3.3, 5 and 2.5 pixels,
    each in a dark room (as in E05) and with room light. Room light: a level drawn per object, uniform between 0.05
    and 0.85 of the clip level (the real spots: quartiles 0.15, 0.47, 0.71), added to the laser frame and to the
    lasers-off frame, printed like the laser light. Scoring as in E05 (ridge on profile and speckle, each alone,
    boosted trees, leave one scene out) and the twin of (z) (31 objects, classes of 16, 8, 3, 2, 2).
  - *Seen in a trial of 12 objects (3 each of metal, strong, medium, weak; no readout fitted).* With room light and
    400 times over the cores clip out to 1.1 to 1.5 beam radii on metal and strong objects, 1.8 to 3.1 on medium and
    2.5 to 3.0 on weak ones. That brackets the median real spot (quartiles 0.8, 1.3, 2.2 for red 1 and 0.9, 2.5, 4.3
    for red 2) but not the upper quarter of red 2; 40 times is too little and 4,000 times clips whole frames. The
    spread of the difference of the two frames is 0.005 to 0.02 of the clip level on metal and strong objects (real
    medians 0.013 to 0.020). On those objects the outermost rings then hold no laser light above that noise, and
    their K^2 is meaningless (the features clip it at 5, as for the real frames).
  - *Reading rule.* Red 1 is set against the twin of "radius 3.3 px, room light", red 2 against "radius 5 px, room
    light", each with its step A value. If the real value is at or above the twin's 5th percentile, the simulation
    of the frames as measured contains the real result, and the camera and the way the frames were taken are enough
    to explain the failure. If it is below, they are not enough. The dark-room settings show what the spot size
    alone costs and what the room light adds.
  - *Predictions.*
    1. Step A: the three tests stay below 0.275 and none is below P = 0.05.
    2. Step B, ridge on 240 objects: with room light between 0.30 and 0.50 at 3.3 pixels and between 0.40 and 0.55
       at 5 pixels; the dark-room values at least 0.05 higher at both sizes.
    3. The twin with room light: median at most 0.40 at 3.3 pixels, 5th percentile at most 0.20; so red 1 falls
       inside the simulation's range. For red 2 the twin's 5th percentile is above the real value.
  - *Not covered.* The halo of the real spots is much flatter than any simulated one ((z)); nothing in step B makes
    simulated halos flat (no stray light inside the lens, no wings of the beam itself). If step B's frames still do
    not look like the real ones in that respect, that is the next candidate.

- **2026-11-30, 15:41 CST. (ab) E06 results: with the simulation's own analysis and readout the existing frames stay at chance. The
  features were not the reason.** As planned in (z): 31 objects in 5 materials, 72 scans, chance 0.20, leave one
  object out, object-level balanced accuracy, labels shuffled among objects (`results/e06/summary.json`). The beam
  radii are the planned ones (6.2, 11.4 and 3.4 pixels), which (aa) found to be about twice the beam for the red
  lasers; the rerun at the corrected radii is post hoc and comes in the next entry.
  - *Primary tests* (ridge on profile and speckle; 1,000 shuffles; bar = the twin's 5th percentile):
    - red 1: 0.138 [0.01, 0.29], shuffled 0.182 (95th percentile 0.388), P = 0.614, Holm 1.00; twin median 0.506, 5th
      percentile 0.275, 0.4% of its draws at or below the real value; bar 0.275
    - red 2: 0.212 [0.06, 0.39], shuffled 0.177 (95th percentile 0.371), P = 0.314, Holm 0.94; twin median 0.550, 5th
      percentile 0.321, 0.6% of its draws at or below the real value; bar 0.321
    - three lasers together: 0.100 [0.03, 0.21], shuffled 0.169 (95th percentile 0.321), P = 0.806, Holm 1.00; bar
      0.321
  - *The same with the rings around E03's centre:*
    - red 1: 0.175 [0.03, 0.34], shuffled 0.182 (95th percentile 0.392), P = 0.458
    - red 2: 0.300 [0.08, 0.43], shuffled 0.177 (95th percentile 0.375), P = 0.130
    - three lasers together: 0.237 [0.08, 0.42], shuffled 0.170 (95th percentile 0.325), P = 0.198
  - *Secondary, ridge* (200 shuffles, uncorrected):
    - red 1, profile alone: 0.092 [0.00, 0.25], shuffled 0.193 (95th percentile 0.388), P = 0.826
    - red 1, speckle alone: 0.388 [0.12, 0.55], shuffled 0.221 (95th percentile 0.409), P = 0.065
    - red 2, profile alone: 0.350 [0.16, 0.48], shuffled 0.181 (95th percentile 0.354), P = 0.065
    - red 2, speckle alone: 0.263 [0.05, 0.37], shuffled 0.228 (95th percentile 0.388), P = 0.378
    - green: 0.263 [0.05, 0.38], shuffled 0.197 (95th percentile 0.430), P = 0.269
    - two red lasers together: 0.362 [0.16, 0.51], shuffled 0.178 (95th percentile 0.355), P = 0.055
  - *Secondary, boosted trees* (100 shuffles, uncorrected):
    - red 1: 0.237 [0.09, 0.41], shuffled 0.178 (95th percentile 0.288), P = 0.198
    - red 2: 0.188 [0.12, 0.32], shuffled 0.185 (95th percentile 0.318), P = 0.416
    - three lasers together: 0.237 [0.11, 0.40], shuffled 0.190 (95th percentile 0.329), P = 0.208
  - *The simulation's own readout* (metal against the rest, trained on simulated frames, applied to the real spots):
    - red 1: area under the curve 0.565 (P = 0.298; 8 metal objects of 31); balanced accuracy at the simulation's own
      threshold 0.549; on the simulated objects it was trained on 0.988; 61% of the real values inside the simulated
      range
    - red 2: area under the curve 0.598 (P = 0.216; 8 metal objects of 31); balanced accuracy at the simulation's own
      threshold 0.557; on the simulated objects it was trained on 0.992; 87% of the real values inside the simulated
      range
  - *Validity of the ring features* (medians over rings and lasers):
    - profile steps: share of variance between materials 0.08 (simulation, between classes: 0.65 and 0.72; no signal:
      0.13); explained by the object's look within a material 0.34; agreement between the two red lasers 0.10, between
      the two poses 0.23
    - speckle K^2: share of variance between materials 0.06 (simulation, between classes: 0.58 and 0.52; no signal:
      0.13); explained by the object's look within a material 0.24; agreement between the two red lasers 0.47, between
      the two poses 0.52
  - *Recall per material in the primary tests:* red 1: cardboard 0.50, foam 0.00, metal 0.00, paper 0.00, plastic
    0.19; red 2: cardboard 0.50, foam 0.00, metal 0.25, paper 0.00, plastic 0.31; three lasers together: cardboard
    0.00, foam 0.00, metal 0.25, paper 0.00, plastic 0.25.
  - *Predictions of (z).* All four held. 1: no primary test reaches its bar (0.138 against 0.275, 0.212 against 0.321,
    0.100 against 0.321) and none is above shuffled labels (Holm 0.94 to 1.00). 2: 0.565 and 0.598, both below 0.70.
    3: 0.08 and 0.06, both below 0.25. 4: with E03's centre the three tests are again below their bars and not above
    shuffled labels (red 2 comes close to its bar, 0.300 against 0.321).
  - *Positive control (post hoc, `positive_control.py`).* Can this test find a signal on a set so small and lopsided?
    Fifty draws of the simulated twin, scored by the code of the real test with every simulated object left out in
    turn: median 0.508 (range 0.263 to 0.883) at 5 pixels and 0.540 (0.225 to 0.883) at 10. One planted column per
    material (1 for the material, 0 otherwise, an offset of 0.3 per object, noise per scan) next to the real features
    of red 1: 0.725 with a scan noise of 0.3, 0.425 with 1.0, 0.075 with 3.0. With the dry run of (z) at 0.08 to
    0.21, the test tells a signal of the simulated size from none. (A first control planted the order of the classes
    on a single column and gave 0.18 to 0.29. It was the wrong control: a linear readout cannot pick the middle
    classes out of an order on one column. It is not in the script.)
  - *Reading.*
    - By the rule of (z) all three primary tests are in the cell "neither": the ring features that carry the
      simulation's result carry nothing on the real frames. E03's choice of features was not the reason for its
      failure. Under one percent of the twin's draws lie at or below the real values.
    - The secondary tests do not change that: twelve tests, none below P = 0.05 uncorrected, the smallest 0.055 (the
      two red lasers together, 0.362). That near-identical feature sets give anything from 0.09 to 0.39 shows how
      unstable a readout on 31 objects is.
    - The features themselves show why. The share of their variance that lies between materials is 0.08 and 0.06,
      under the 0.13 that five classes of these sizes give with no signal at all, against 0.5 to 0.7 in the
      simulation. Within a material, a third of the variance of the profile steps and a quarter of the speckle's
      follow the object's look at the spot. The speckle values repeat between the two red lasers (0.47) and between
      poses (0.52), the profile steps hardly (0.10 and 0.23). By (aa) the "speckle" of these frames is the noise of
      two room-lit frames over a weak laser signal, so it repeats because the object's brightness repeats.
    - The simulation's readout does not carry over: trained on simulated frames, it ranks the real metal objects
      barely above the others (0.565 and 0.598, where 0.5 is no ranking), and 39% and 13% of the real feature values
      lie outside anything the simulation produced.
    - What E06 settles is the question it asked: the features were not the reason. The frames differ from the
      simulated ones before any label enters ((z), (aa)): a beam half as wide as assumed, room light at half the
      camera's range, a flat halo, a speckle number that is noise. Whether those differences are the reason is the
      subject of the two post hoc steps of (aa), in the next entry.
  - *Deviations.* None in the planned tests. Added after the plan: the positive control, `diagnose_halo.py` and the
    beam-radius check of (aa).
  - *Code and files.* `experiments/e06_pilot_analysis_3dai` (`run_e06.py`, `diagnose_halo.py`, `positive_control.py`,
    `figures_e06.py`); `results/e06/summary.json`, `twin.json`, `validity.csv`, `predictions_objects.csv`,
    `halo_diagnosis.json`, `positive_control.json`, `figs/`.

- **2026-11-30, 15:49 CST. (ac) Post hoc to E06, as planned in (aa): at the corrected beam radii the real frames stay at chance. With
  the real beam size and the room light in, the simulation predicts 0.35 to 0.38 for a set like ours instead of 0.51
  to 0.55; the real frames are at its lower edge (red 2) or below it (red 1).**
  - *Step A: the real frames at the corrected radii* (3.3 pixels for red 1, 5.0 for red 2, green unchanged at 3.4;
    ridge on profile and speckle; 1,000 shuffles; uncorrected P; `results/e06/summary_corrected_radii.json`).
    - red 1: 0.075 [0.02, 0.16], shuffled 0.191, P = 0.867
    - red 2: 0.233 [0.00, 0.40], shuffled 0.203, P = 0.400
    - three lasers together: 0.138 [0.00, 0.29], shuffled 0.185, P = 0.666
    - with the rings around E03's centre: 0.125 (P = 0.659), 0.367 (P = 0.103) and 0.354 (P = 0.066)
    - share of the ring features' variance between materials: 0.14 (profile steps) and 0.09 (speckle), where 0.13 is
      no signal; explained by the object's look within a material: 0.40 and 0.21
  - *Step B: the simulation as measured* (240 objects, leave one scene out, chance 0.167: ridge on profile and
    speckle [95% interval] / profile / speckle / boosted trees; `results/e06/summary_simulation_as_measured.json`)
    and its twin of 31 objects in the real set's shape (median, 5th to 95th percentile, chance 0.20; `twin.json`):
    - radius 3.3 px, dark room: 0.604 [0.56, 0.65] / 0.492 / 0.513 / 0.638; twin 0.521 (0.308 to 0.746)
    - radius 5 px, dark room: 0.596 [0.54, 0.65] / 0.542 / 0.542 / 0.675; twin 0.498 (0.263 to 0.775)
    - radius 2.5 px, dark room: 0.458 [0.42, 0.49] / 0.288 / 0.358 / 0.425; twin 0.440 (0.263 to 0.626)
    - radius 3.3 px, room light: 0.400 [0.34, 0.46] / 0.287 / 0.358 / 0.533; twin 0.354 (0.188 to 0.596)
    - radius 5 px, room light: 0.488 [0.43, 0.54] / 0.483 / 0.417 / 0.596; twin 0.379 (0.175 to 0.629)
    - radius 2.5 px, room light: 0.317 [0.28, 0.36] / 0.204 / 0.279 / 0.396; twin 0.325 (0.163 to 0.537)
    For comparison, (x)'s settings at 5 and 10 pixels: 0.613 and 0.662, twins 0.506 and 0.550.
  - *Real against the twin with room light.* Red 1: 0.075 against a 5th percentile of 0.188; 0.2% of the twin's draws
    lie at or below it. Red 2: 0.233 against 0.175; 13% of the draws lie at or below it.
  - *The simulation's readout* (metal against the rest) trained on the as-measured frames and applied to the real
    spots: area under the curve 0.414 for red 1 (27 objects with a value) and 0.589 for red 2 (21 objects); P = 0.76
    and 0.29. On its own simulated objects it reaches 0.81 and 0.86 (0.99 in the settings of (z)).
  - *Predictions of (aa).* 1 held: 0.075, 0.233 and 0.138 are below 0.275 and none is below P = 0.05. 2 held: 0.400
    and 0.488 with room light, the dark-room values 0.20 and 0.11 higher. 3 held in its numbers (twin median 0.354,
    5th percentile 0.188) and missed in both of its conclusions: red 1 falls below the simulation's range, not inside
    it, and red 2 falls inside it, not below.
  - *Reading.*
    - Correcting the beam radius does not rescue the real frames. They are at chance again, with the features'
      variance between materials at the no-signal level.
    - What the simulation says once it has the real beam size and the room light. The beam size alone costs little:
      0.60 at 3.3 and at 5 pixels in a dark room, against 0.61 and 0.66 in (x)'s settings (only at 2.5 pixels does it
      fall to 0.46). The room light is what costs: from 0.60 to 0.40 at 3.3 pixels and from 0.60 to 0.49 at 5. For a
      set of our size and shape the prediction goes from 0.51 and 0.55 to 0.35 and 0.38, with one draw in twenty
      below 0.19.
    - By the rule of (aa): for red 2 the simulation of the frames as measured contains the real result (0.233); for
      red 1 it does not (0.075). So the camera and the way the frames were taken (a beam of 3 to 5 pixels, room light
      on, one clipped JPEG frame) explain a good part of the failure and not all of it.
    - That moves (x) again. (x) said the simulated camera limits do not explain the failure; with the right beam size
      and the room light in, they explain much of it. Both of my one-line answers were too simple ("the reason is the
      camera", 29 November; "the camera limits do not explain it", (x)): the largest single factor found so far is
      the room light, which neither named.
    - What is still not reproduced, seen without labels (`figs/fig4`): the glow around the real spots. In the
      as-measured simulation the brightness falls 23-fold between 1.9 and 3.4 beam radii (red 1) and 87-fold between
      1.4 and 3.4 (red 2); in the real spots it falls 3.8-fold and 3.9-fold. The simulated speckle number climbs
      outward to 2.2 and 0.7, the real one stays at 0.07 to 0.16 and 0.03 to 0.06. Real spots are surrounded by more
      light, falling off more slowly, than any simulated object. The simulation has no stray light inside the lens,
      no wings of the beam itself, and no material whose light spreads much farther than a beam radius. Fitting the
      simulated camera to the real frames is the next step (E07). Dr. Zhang asked for exactly that on 30 November:
      use the real images to guide the simulation, until it generates scattering close to the real photos.
  - *For the capture.* Room lights off is not a detail: in this simulation it is worth 0.11 to 0.20 of accuracy at
    the scanner's beam sizes. The capture README already asks for it.
  - *Files.* `results/e06/summary_corrected_radii.json`, `summary_simulation_as_measured.json`, `twin.json` (now
    twelve settings; the first six unchanged, value for value), `figs/fig3_corrected_radii_against_twin`,
    `figs/fig4_corrected_radii_against_as_measured`. Code: `make_synthetic.py --conditions measured`, `run_e05.py
    --measured`, `run_e06.py extract --beam "ch1=3.3,ch2=5.0" --name _corrected_radii` and `score --measured
    --primary-only`.

- **2026-11-30, 15:51 CST. (ad) Plan for E07: a camera for the simulation, fitted to the real frames.** Written before any fit
  (`experiments/e07_sim_to_real`).
  - *Why.* Dr. Zhang, 30 November: "Lets use the real images to guide the simulation", "the simulation results are
    far from our results", and to generate "the scattering almost identical to the real photos is one of our
    interest". (z) to (ac) measured where the simulated frames differ from the real ones: the beam is 3.3 and 5
    pixels in radius, the room light is on, and around every real spot there is a glow that falls off about 4-fold
    where the simulated one falls 23-fold and 87-fold. E07 gives the simulated camera what the frames call for and
    fits it to them.
  - *The simulated objects.* E05's 240 objects, with the same looks and speckle fields, kept as noise-free images at
    beam radii of 3.3, 5 and 10 pixels (`cache_objects.py`), so that only the camera changes.
  - *The camera, per object.* (1) An exposure, drawn log-uniformly between two bounds (one pair of bounds per red
    laser). (2) Room light, as in (aa): 0.05 to 0.85 of the clip level, in the laser frame and the lasers-off frame.
    (3) A glow: a share g of the laser light is spread by a kernel h(r) ~ (1 + r^2 / r0^2)^(-p/2), r in pixels,
    normalized inside the frame. This stands for stray light inside the lens, for the wings of the beam, or for light
    travelling far inside the object; these frames cannot tell the three apart. (4) Shot noise for a full well that
    is fitted, read noise, 8 bits with the tone curve, JPEG at quality 90. Eight parameters: g, r0, p, full well, and
    two exposure bounds for each red laser; g, r0, p and the full well are shared by the two lasers (one camera).
  - *What it is fitted to* (`sim2real.py targets`; no labels). Real spots of red 1 and red 2 at the corrected radii
    ((aa), step A's extraction). Per ring: the share of spots with a value, and the quartiles of the log brightness in
    units of the clip level and of the log K^2; and the quartiles of the clipped radius. The loss is the mean squared
    difference of these numbers between simulated and real spots (log brightness 1, log K^2 0.25, share with a value
    4, clipped radius 0.25), over the rings where at least 30% of the real spots have a value, summed over the two
    lasers. The targets were computed and seen: red 1 has values from 1.75 beam radii on, at 0.18 of the clip level
    there and 0.07 in the outermost ring (medians); red 2 from 1.0 on, at 0.48 and 0.21.
  - *Fit.* On the simulated scenes with an even number (120 objects); the scenes with an odd number (120 objects) are
    kept out. 300 random draws from a box (g 0.001 to 0.5, r0 0.5 to 8 pixels, p 1.2 to 4, full well 1,500 to
    30,000, lower exposure bound 10 to 2,000 times over, upper bound 1 to 300 times the lower), then steps along one
    parameter at a time, halved when none helps. The same search with the glow switched off, for comparison.
  - *Checks.*
    1. Can simulated and real spots still be told apart? A classifier (boosted trees, five folds) is given the ring
       brightness, the ring K^2, the clipped radius and the room light of real spots and of simulated spots from the
       kept-out scenes; its area under the curve is 1.0 if every spot gives itself away and 0.5 if none does. Run for
       the as-measured camera of (aa), the best camera without a glow, and the fitted one; and for two halves of the
       real spots against each other as the floor.
    2. A picture: real spots next to simulated ones, same scale, chosen by rank of clipped radius, not by eye.
    3. E05's readout on the fitted frames (240 objects, leave one scene out) and its twin of 31 objects, against
       the real values of step A (0.075 and 0.233).
    4. In the fitted simulation, one thing changed at a time: room light off; exposures bracketed so that nothing
       clips; both; both with two frames and no JPEG; and the same without the glow.
  - *Seen before this entry.* The targets above. A run of the camera code on a made-up Gaussian spot (not a simulated
    object), to see that it runs: with a glow of 5% the outermost ring rises by a factor of 13 to 60. No fit and no
    readout on the cached objects; the cache is not complete yet.
  - *Predictions.*
    1. A glow is needed: the best camera without one has at least twice the loss of the fitted camera on the
       kept-out scenes.
    2. Telling apart: at least 0.95 for the as-measured camera on both lasers; for the fitted camera at most 0.90
       and at least 0.10 lower than as measured. It will not reach the floor: real spots are lopsided, sit on edges
       and show two features, and the simulated ones are round.
    3. Readout on the fitted frames: ridge at most 0.40 on both lasers (0.40 and 0.49 as measured), and the twin's
       median at most 0.33 (0.354 and 0.379). Red 2's real value lies inside the twin's range, red 1's below it.
    4. One thing changed: with the room light off and bracketed exposures the ridge readout is at least 0.55 on
       both lasers, glow or no glow, because the core, which the glow does not hide, becomes measurable.
  - *What this cannot show.* The fit is to statistics of the frames, with no labels: it makes simulated spots that
    measure like real ones, not materials that are right. A glow fitted this way says nothing about where the glow
    comes from. A bare-metal reference in the pilot capture measures the part that belongs to the camera and the
    beam.

- **2026-11-30, 16:11 CST. (ae) E07 results: a camera fitted to the real frames brings the simulated spots much closer to the real
  ones ring by ring, not yet to where the two cannot be told apart. In that simulation the scanner's way of taking
  frames gives 0.25 to 0.31, and room light off with bracketed exposures 0.56 to 0.66.** As planned in (ad)
  (`results/e07`).
  - *Cache check.* The cached objects under the as-measured camera of (aa) give 0.413 and 0.512 with room light and
    0.613 and 0.637 in a dark room (ridge, 3.3 and 5 pixels); (ac) had 0.400, 0.488, 0.604 and 0.596 with other noise.
  - *The fit* (120 objects of the even scenes; the loss of (ad), lower is closer to the real frames).
    - as measured (no glow, every object 400 times over, full well 10,000): 2.064
    - best camera without a glow: 0.762 (full well 9,700; exposure 280 to 1,400 times over for red 1 and 110 to
      31,000 for red 2)
    - fitted camera: 0.298. Glow: g = 0.166 of the laser light, r0 = 6.2 pixels, p = 1.26. Full well 1,500. Exposure
      30 to 3,200 times over for red 1 and 92 to 7,300 for red 2.
    - Two parameters ended at or near the edge of the box of (ad): the full well at its lower bound of 1,500, and p
      at 1.26 with the bound at 1.2. With p that low the kernel is almost flat across the window (13 pixels from the
      centre it is still at 0.35 of its central value): the fit asks for a haze over the whole window more than for
      a halo around the spot. A full well of 1,500 makes the difference of two room-lit frames noisier (about 0.027
      of the clip level at the median room light, before JPEG) than it is in the real frames (0.013 to 0.020, (aa)).
      The fit uses noise to stand in for structure that the simulated frames do not have (below).
  - *On the 120 kept-out objects* (`check.json`): the loss, and how well a classifier tells simulated spots from real
    ones (area under the curve; 1.0 = every spot gives itself away, 0.5 = it cannot tell).
    - as measured: loss 0.489 (red 1) + 1.939 (red 2); told apart at 0.975 and 0.979
    - best without a glow: 0.208 + 0.561; told apart at 0.967 and 0.945
    - fitted: 0.112 + 0.208; told apart at 0.925 and 0.893
    - floor, one half of the real spots against the other: 0.50 (0.35 to 0.70 over ten splits) and 0.41 (0.31 to 0.52)
  - *What still gives a simulated spot away* (`what_gives_it_away.py`; single numbers, no labels).
    - The variance inside a ring (K^2 times brightness squared) is 3 times (red 1) and 6 times (red 2) larger in the
      real spots; alone it separates real from simulated at 0.73 and 0.84.
    - Room light and glow go together in the real spots (correlation of the mean ring brightness with the room light
      +0.55 and +0.34) and against each other in the simulated ones (-0.25 and -0.29). A real object that is bright
      in room light is bright under the laser too; the simulation draws the two independently.
    - By eye (`figs/fig1`): real spots sit on real scenes (edges, print, holes, shadows); their cores are smaller,
      sharper and often not round, and some carry a star-shaped flare. Simulated spots are round blobs on an even
      ground. A star-shaped flare is made in the lens, not in the object.
  - *E05's readout on the fitted frames* (240 objects, leave one scene out, chance 0.167: ridge on profile and
    speckle [95% interval], boosted trees; then the twin of 31 objects, median and 5th to 95th percentile, chance
    0.20). Values for red 1 and red 2 (3.3 and 5 pixels). In the bracketed cases the exposures are the pilot's (the
    brightest peak at a tenth of the range, then 8 and 64 times longer), and a shorter exposure collects less room
    light in proportion.
    - fitted camera: 0.312 [0.27, 0.36], trees 0.383, twin 0.275 (0.075 to 0.492); and 0.250 [0.20, 0.30], trees
      0.317, twin 0.271 (0.100 to 0.521)
    - fitted camera without the glow: 0.296 and 0.350; twins 0.275 and 0.298
    - room light off: 0.458 and 0.388; twins 0.402 and 0.338
    - exposures bracketed: 0.417 and 0.550; twins 0.487 and 0.529
    - room light off, bracketed: 0.562 and 0.658; twins 0.500 and 0.537
    - room light off, bracketed, two frames, no JPEG: 0.592 and 0.758; twins 0.475 and 0.562
    - the same without the glow: 0.571 and 0.742; twins 0.502 and 0.531
    - added after the fit, because the full well had run into its bound: the last two cases with a quiet sensor (full
      well 10,000): 0.662 and 0.783 with the glow, 0.571 and 0.758 without it; twins 0.515, 0.556, 0.537 and 0.575
    - The real values of (ac) against the twin of the fitted camera: red 1 (0.075) has 5% of the twin's draws at or
      below it, red 2 (0.233) has 41%.
  - *Predictions of (ad).*
    1. Held. On the kept-out scenes the best camera without a glow has 2.4 times the loss of the fitted one (0.769
       against 0.320).
    2. Missed in its second half. As measured: 0.975 and 0.979 (at least 0.95: held). Fitted: 0.925 and 0.893, where
       I had predicted at most 0.90 and a drop of at least 0.10; the drops are 0.05 and 0.09. It did not reach the
       floor (held).
    3. Held in its numbers: ridge 0.312 and 0.250 (at most 0.40), twin medians 0.275 and 0.271 (at most 0.33). Red
       2's real value lies inside the twin's range (held). Red 1's lies at its 5th percentile, not below it (missed).
    4. Held: with the room light off and bracketed exposures 0.562 and 0.658 with the glow, and 0.571 and 0.742
       without it in the two-frame case.
  - *Reading.*
    - The real images did guide the simulation. Fitted to them, the simulated spots follow the real ones ring by ring
      (`figs/fig2`), with about a seventh of the mismatch. They are not "almost identical" yet: a classifier still
      separates them at 0.93 and 0.89, and the pictures show why.
    - What the fit says about the real frames. They need a glow that the simulated materials do not make; without it
      the best camera is 2.4 times farther off. Its shape is nearly flat, a haze over the window. Whether it comes
      from the lens, from the beam or from the objects these frames cannot say; the star-shaped flares say that at
      least part of it is the lens.
    - The simulation fitted to the real frames reproduces their failure. For a set of our size and shape it predicts
      0.27 on both red lasers (chance 0.20), and the real values, 0.075 and 0.233, lie inside its range, red 1 at
      the lower edge. In (ab) and (ac) the real values lay below the simulation's range or at its edge. Once the
      simulation is made to look like the frames, it no longer promises more than the frames deliver.
    - In that simulation the glow is not what costs. Taking it out of the fitted camera changes little (0.31 and
      0.25 with it, 0.30 and 0.35 without), and with good frames it does not hurt. What costs is how the frames were
      taken: one long exposure with the room light on. Room light off: 0.46 and 0.39. Bracketed exposures: 0.42 and
      0.55. Both: 0.56 and 0.66, at the scanner's own zoom and with its own noisy sensor. With two frames and no
      JPEG 0.59 and 0.76; with a quiet sensor as well 0.66 and 0.78.
    - Even then a set of 31 objects in our lopsided classes gives about 0.5 in the median with a wide spread. More
      objects per material stay necessary whatever the camera.
  - *What this does not show.* The six classes are made up, and the fit used no labels. It says what frames like
    ours can carry, not that real plastics or metals behave like the simulated classes. The fitted simulation can
    still be told from the real frames, so its predictions are a guide and not a measurement.
  - *The step that follows* (not done): let the real images supply what the simulation cannot make. Put the simulated
    laser light onto the real lasers-off frames, so that the scene with its edges and print, and the link between an
    object's brightness in room light and under the laser, come from the photographs themselves.
  - *Deviations.* The two readout cases with a quiet sensor were added after the fit. The classifier check stopped on
    its first run with a programming error (rings that no spot fills were passed as empty columns) before it printed
    any number; fixed and rerun.
  - *Code and files.* `experiments/e07_sim_to_real` (`cache_objects.py`, `sim2real.py`, `what_gives_it_away.py`,
    `figures_e07.py`); `results/e07/targets.json`, `fit.json`, `check.json`, `readout.json`,
    `what_gives_it_away.json`, `figs/fig1_real_and_simulated_spots`, `figs/fig2_rings_real_and_fitted`,
    `figs/fig3_tell_apart_and_readout`.

- **2026-12-01, 21:34 CST. (af) Plan for E08: simulated laser light on the real lasers-off photographs.** Written before any hybrid
  frame was rendered (`experiments/e08_hybrid_frames`).
  - *Why.* Dr. Zhang, 30 November: generate "the scattering almost identical to the real photos". E07's fitted
    simulation could still be told from the real spots at 0.93 and 0.89 ((ae)). What gave it away: real spots sit on
    real scenes; the variance inside a ring is 3 and 6 times larger in real spots; an object bright in room light is
    bright under the laser; real cores are small and sharp and some carry a flare. E08 lets the photographs supply
    the scene, the camera noise and the object's own brightness, and measures the camera's stray light from the real
    spots instead of fitting a formula to it.
  - *Seen before this entry* (looks at the frames without labels, made today to design this).
    1. The three visible lasers land within about 10 pixels of each other (median distance 10 and 9 pixels), so the
       frame of another visible laser is no clean background for a spot.
    2. `laser_ch3.jpg`, the frame of the 940 nm laser that the colour camera should not see, exists for 79 of 80
       scans. Minus the lasers-off frame, in a window of 40 pixels each way around the red spot: median 0.000 of the
       clip level (90th percentile over scans +0.011, largest +0.067), pixel spread 0.020. In some scans a faint
       streak lies 20 to 40 pixels up and left of the red spots (typically under 0.03 of the clip level, about 0.1 in
       the worst scan), in all three colour planes: infrared light leaking through the camera's filter. Elsewhere
       the frame is a second lasers-off photograph with its own noise and its own JPEG compression.
    3. The real red spots in colour: a white core (where red is clipped the green plane is at 228 and 209 of 255 in
       the median, the blue at 239 and 227) inside a red to pink glow. In the unclipped glow the blue plane rises by
       0.15 to 0.20 of the red plane and the green plane by about 0. Green clips over about 0.2 of the area in which
       red clips. Cores are small; some spots are stretched sideways; the most overexposed show a star. On patterned
       surfaces (a checked fabric, a breadboard) the pattern stays visible inside the glow.
    4. The 319 frame files checked (three visible lasers and lasers off) are JPEG 4:2:0 with one quantization table,
       the standard tables at quality 85 (E05 to E07 assumed 90).
    No hybrid frame, no stack of spots, no real-against-simulated test and no readout was run.
  - *The hybrid frame.* For a real spot (scan, red laser) and a simulated object of E07's cache (beam radius 3.3
    pixels for red 1, 5 for red 2):
    - background: the scan's 940 nm frame, all three colour planes, decoded to linear light;
    - laser light L added at the real spot's centre ((aa), step A): L = e [(1 - g) I + g (I * h)], with I the
      simulated speckle image of the object, h a stray-light kernel, g its share, e the exposure;
    - exposure e: set for each hybrid so that as many red pixels reach the clip level as in the real spot at that
      place (for a real spot with fewer than 4 clipped pixels: so that the peaks agree). Each of the 240 simulated
      objects is dealt to one real spot per laser (a fixed random order, real spots taken in turn);
    - the laser light's own photon noise, Gaussian with variance L / N (N measured, below); all other noise is the
      photograph's;
    - clipped at full scale, encoded to 8 bits sRGB, the whole frame compressed with the files' own JPEG tables and
      4:2:0, decoded again;
    - analysed like a real spot: `run_e06.spot` on (hybrid frame, the scan's real lasers-off frame), starting from
      the real spot's position.
  - *Measured from the real photographs first, without labels.*
    1. Zero laser power: the 940 nm frame against the lasers-off frame through the same analysis, rings fixed on the
       real centre; again after one more JPEG compression. A spot is flagged when a ring shows more than 0.02 of the
       clip level without any laser (the infrared streak, or the exposure drifting between the two frames); results
       are given with and without flagged spots.
    2. N: from the variance of (940 nm frame minus lasers-off frame) against brightness, over 8 by 8 blocks farther
       than 60 pixels from the spots.
    3. Colour: the slopes of the green and blue planes against the red plane in the unclipped glow; above the red
       clip level green and blue rise by a second slope, set so that the green and blue clipped areas of the
       hybrids match the real medians.
    4. Does the light around a spot follow the surface's pattern? In unclipped pixels between 1.5 and 3.5 beam radii:
       the slope of (laser light over its ring mean, minus 1) against (room-light brightness over its ring mean,
       minus 1). The room-light brightness is taken from the 940 nm frame, so that it shares no noise with the laser
       difference, and the slope is corrected for the noise of that frame. Light on the object gives a slope near 1,
       stray light inside the lens near 0. Spots whose surface has no pattern above the noise are left out.
    5. The common spot shape K(x, y): every real spot is a multiple a_s of one shape, D_s = a_s K, fitted by
       alternating between the amplitudes and the shape on unclipped pixels out to 32 pixels (a pixel counts for a
       spot where the model expects more than 5 times that spot's noise; the shape is the median over those spots).
       Weakly exposed spots give the core, strongly exposed ones the far wings, so K covers several decades. Its
       agreement between two halves of the real objects is the check that one shape is a fair description.
  - *Four generators, each one step closer to the photographs.*
    - A0: E07's fitted simulation (simulated scene and noise), scored again with the folds used here.
    - A1: hybrid frames with E07's laser light as fitted (g = 0.166, r0 = 6.2 pixels, p = 1.26), red plane only.
    - A2: A1 with the direct light multiplied by the surface pattern, rho = room-light brightness over its median
      within 3.5 beam radii (limited to 0.25 to 4; 1 where the median is under 0.05 of the clip level), and with
      the measured colour response.
    - A3: A2 with E07's formula for h replaced by the measured wings of K: K beyond 2 beam radii in two dimensions,
      continued inwards at its mean level at 2 beam radii. Its share g is the one number fitted, to the ring
      summaries of (ad) on the fitting half. Whether the wings are multiplied by the surface pattern too is decided
      by which variant comes closer to the real slope of measurement 4 on the fitting half.
    Real objects are split in two halves by name. What is measured or fitted for the hybrids on one half (K, g,
    colour) comes from the real spots of the other half.
  - *Tests.*
    1. Real against generated, as in (ad): boosted trees on ring brightness, ring K^2, clipped radius and room light
       (28 numbers per spot), area under the curve; five folds that keep a real object's spots and the hybrids
       sitting on that object together; three seeds. Floor: one half of the real spots against the other.
    2. A harder table with ten more numbers that E07's rings do not see: ellipticity of the clipped core, 2-fold
       and 4-fold azimuthal amplitudes between 1.5 and 3.5 beam radii, the slope of measurement 4, the glow between
       3.5 and 6 beam radii, the green and blue clipped areas over the red one, the green and blue slopes in the
       glow, the number of pixels of the core's outline. Hybrids only (A1 to A3).
    3. The single numbers of (ae): variance inside a ring, real over generated; correlation of ring brightness with
       room light.
    4. A picture in colour: real spot and hybrid on the same place of the same photograph, chosen by rank.
    5. Readout on the hybrids of A3 and A1: the 240 simulated objects, ridge on ring profile and ring speckle,
       leave one simulated scene out, boosted trees, and the twin of 31 objects, against the real 0.075 and 0.233.
  - *Reading rule.* "Almost identical" in what the rings measure: test 1 at most 0.65 on both lasers for A3 (the
    floor's ten splits in (ae) reached 0.70 and 0.52). "Closer": at least 0.10 below E07's 0.925 and 0.893. Test 2
    is the stricter one and is reported next to it.
  - *Predictions.*
    1. Zero power: at least 80% of the spots show no ring above 0.02 of the clip level; one more JPEG compression
       changes no ring by more than 0.005.
    2. A1 is no closer than E07: at least 0.88 on both lasers. E07's fit had made the sensor noisier than the real
       one to stand in for structure; with the real noise the simulated rings are too smooth.
    3. A2 is below A1 by at least 0.03 on both lasers.
    4. A3: at most 0.80 on both lasers and above 0.65 on at least one. Closer, not almost identical: a single real
       spot differs from the average spot in shape.
    5. The stack: the two halves agree within 0.15 in log10 (rms of the ring means from 1 to 6 beam radii); K falls
       3-fold to 6-fold between 1.5 and 3.4 beam radii ((aa): about 4-fold); beyond 2 beam radii K is not round, a
       2-fold or 4-fold amplitude of at least 0.10 on one laser or both.
    6. The light around the spot follows the surface pattern: slope at least 0.3 on both lasers.
    7. In A3 the variance inside a ring, real over generated, lies between 0.67 and 1.5 (E07: 3 and 6).
    8. Readout on A3: ridge at most 0.25 on both lasers (E07: 0.31 and 0.25; chance 0.167), the twin's median at
       most 0.25 (chance 0.20), and both real values inside the twin's 5th to 95th percentile.
  - *If the stack fails.* If the two halves differ by more than 0.3 in log10, A3 uses E07's formula for h with g, r0
    and p fitted again on the hybrids.
  - *What this cannot show.* The exposure of every hybrid is copied from a real spot, so the clipped radius cannot
    tell the two apart by construction. The materials are still the six made-up classes, and the stray-light
    kernel is an average over real objects: light that a real material spreads is counted as the camera's. The
    hybrid has one exposure with the room light on, like the scanner's frames; what a dark room or bracketed
    exposures would give stays with E07's simulation and with the pilot capture.

- **2026-12-01, 22:17 CST. (ag) E08 results: simulated laser light on the real photographs is closer to the real spots than E07's
  simulation (0.78 and 0.75 where E07 had 0.89 and 0.86), not almost identical. The glow around the real spots does
  not follow the surface's pattern: it behaves like stray light made in the camera. With real scenes under the
  simulated materials a set like ours is predicted at chance.** As planned in (af) (`results/e08`), with the
  deviations listed below.
  - *Data.* 158 real spots (79 scans with a 940 nm frame, 35 objects, two red lasers), cut out of the laser's own
    frame, the 940 nm frame and the lasers-off frame on the files' JPEG block grid (`hybrid.py pack`). Objects split
    by name: 41 and 38 spots per laser.
  - *Measured from the real photographs, without labels* (`measurements.json`).
    1. Zero laser power (940 nm frame against lasers-off frame through the analysis). A ring above 0.02 of the clip
       level in 9 of 79 spots (red 1) and 17 of 79 (red 2). Median ring brightness with no laser 0.000 to 0.005,
       where the real spots show 0.07 to 0.19 (red 1) and 0.21 to 0.48 (red 2). One more JPEG compression changes a
       ring by 0.0000 in the median and by at most 0.006 and 0.009.
    2. Photon number: not measurable. Over 416,548 flat blocks the spread of the difference of the two lasers-off
       photographs does not rise with brightness (0.0146 of the clip level at 0.52 of full scale, 0.0139 at 0.69).
       No noise was added for the laser light itself.
    3. Colour of the red spots. In the unclipped glow the green plane follows the red one with slope +0.02 (red 1)
       and -0.03 (red 2), the blue plane with +0.21 and +0.16. Green clips over 0.22 and 0.16 of the area in which
       red clips, blue over 0.46 and 0.27. Second slopes (above the red clip level) that reproduce these areas after
       JPEG: green 0.35 and 0.13 (red 1, the two halves), 0.10 and 0.14 (red 2); blue 1.11 and 0.54, 0.25 and 0.30.
    4. Does the light 1.5 to 3.5 beam radii from the centre follow the surface's pattern? Pooled slope over the 45
       spots per laser whose surface has a pattern above the noise: +0.10 (red 1) and -0.06 (red 2). What the same
       estimator returns for hybrids is in the fit of A3 below: it is far from 1 even when the glow is put on the
       object, so the real values have to be read against those.
    5. The common spot shape K (stack of 79 spots per laser). The two halves of the objects agree within 0.071 and
       0.055 in log10 from 1 to 6 beam radii. K falls 4.8-fold (red 1) and 3.1-fold (red 2) between 1.5 and 3.4
       beam radii; the simulated materials before any camera fall 8-fold to 150-fold there. Red 1's average spot is
       stretched sideways (2-fold amplitude 0.23, 4-fold 0.19, 6-fold 0.11 beyond 2 beam radii); red 2's is round
       (0.01, 0.05, 0.02). One shape with one amplitude per spot leaves 0.32 and 0.27 rms in log10 over the pixels
       the model calls brighter than 5 noise levels (R^2 of the log brightness 0.73 and 0.77): a single spot
       differs from the average by about a factor of 2. The centre of K rests on 2 unclipped spots per laser.
  - *The generators* (`make.json`). Exposures copied from the real spots: 6 to 2,600 times over for red 1 (quartiles
    41, 82, 396) and 9 to 2,900 for red 2 (44, 408, 1,333) in A1; clipped radius of hybrid minus real 0.00 in the
    median (quartiles -0.02 and +0.02 beam radii).
    - A3's stray-light share g, fitted on the other half: 0.42 and 0.24 (red 1), 0.46 and 0.58 (red 2); E07's
      formula had 0.17.
    - Glow in the lens or on the object? Slope of measurement 4 on the fitting halves, hybrids with the stray light
      made in the lens against hybrids with it on the object: 0.19 against 0.68 and 0.12 against 0.31 (red 1), 0.07
      against 0.23 and 0.07 against 0.20 (red 2). The real spots of those halves: 0.07 and 0.15, -0.13 and 0.05.
      In all four cases the lens variant is the closer one, and A3 uses it.
    - Distance to the real ring summaries (the loss of (ad), all real spots; lower is closer): A1 0.100 and 0.297,
      A2 0.100 and 0.257, A3 0.035 and 0.085. In A3 the ring brightness accounts for 0.016 and 0.025 of it.
  - *Test 1: real against generated, ring measurements* (`tell_apart.json`; area under the curve, 1.0 = every spot
    gives itself away, 0.5 = cannot tell; red 1 and red 2).
    - E07's fitted simulation with the folds used here: 0.891 and 0.859 ((ae), other folds: 0.925 and 0.893)
    - A1, E07's light on the real photograph: 0.835 and 0.756
    - A2, with the surface pattern and the colour response: 0.758 and 0.729
    - A3, with the measured stray light: 0.779 and 0.749
    - floor, two halves of the real objects: 0.52 (0.39 to 0.62 over ten splits) and 0.44 (0.18 to 0.68)
    - without the spots flagged at zero power: A1 0.824 and 0.763, A2 0.734 and 0.732, A3 0.781 and 0.748
    - A3, parts of the table alone: ring brightness 0.56 and 0.65, ring K^2 0.67 and 0.75
  - *Test 2: with the ten more numbers.* A1 0.997 and 0.992 (a red disc without a white core), A2 0.957 and 0.915,
    A3 0.949 and 0.917; floor 0.50 and 0.47. Alone, in A3: the green and blue slopes of the glow 0.78 and 0.77 (red
    1), the green clipped area 0.78 (red 2), the 2-fold and 4-fold amplitudes 0.67 to 0.74, the core's outline and
    ellipticity 0.55 to 0.66, the far glow 0.54 and 0.71, the pattern slope 0.48 and 0.59.
  - *Test 3: single numbers.* Variance inside a ring, real over generated: A1 2.3 and 4.5 (median over rings), A2 2.1
    and 3.6, A3 2.4 and 3.9; by ring 1.8 to 3.4 (red 1) and 2.0 to 8.7 (red 2), largest in the inner rings.
    Correlation of ring brightness with room light: real +0.54 and +0.34, A3 +0.51 and +0.41 (E07: -0.25 and
    -0.29).
  - *Test 4* (`figs/fig1`): real spot and hybrid at the same place of the same photograph, by rank of clipped radius.
    On bright surfaces the two are hard to tell by eye. On dark objects the real core is white inside a deep red
    glow and the hybrid's is pink; weakly exposed hybrids show the simulated speckle grain, real ones do not; real
    cores are crisper and not round.
  - *Test 5: readout on the hybrids* (`readout.json`; the 240 simulated objects on real photographs, leave one
    simulated scene out, chance 0.167; then the twin of 31 objects, median and 5th to 95th percentile, chance 0.20).
    - A3: ridge 0.242 [0.19, 0.29] and 0.304 [0.25, 0.36], boosted trees 0.192 and 0.238; twin 0.215 (0.062 to
      0.413) and 0.190 (0.075 to 0.412). The real 0.075 has 9% of the twin's draws at or below it, the real 0.233
      has 60%.
    - A1: ridge 0.304 and 0.296, trees 0.304 and 0.267; twin 0.273 and 0.237. A2: ridge 0.312 and 0.258; twin 0.248
      and 0.237. E07's fitted simulation: ridge 0.312 and 0.250; twin 0.275 and 0.271.
  - *Added after the planned results, not in (af)* (`pattern_by_distance.py`, `pattern_by_distance.json`).
    - The slope of measurement 4 farther out, with an interval from resampling the real objects, and both kinds of
      hybrid at their fitted shares (all 240 per laser). Real | glow made in the lens | glow on the object.
      Red 1: 1.5 to 3.5 beam radii +0.11 [0.03, 0.30] | 0.22 | 0.57; 3.5 to 6: +0.08 [-0.09, 0.42] | 0.29 | 0.69; 6
      to 9: +0.33 [0.18, 0.56] | 0.38 | 0.69. Red 2: -0.06 [-0.18, 0.12] | 0.11 | 0.33; +0.10 [-0.07, 0.22] | 0.10 |
      0.39; +0.21 [-0.07, 0.38] | 0.17 | 0.56. In all six cases the real interval excludes the value of a glow on
      the object and holds the value of a glow made in the lens (in one of them at its edge).
    - The glow (brightness at 2.5 to 3.5 beam radii over that at 1.5 to 2) rises with the room-light brightness of
      the place: rank correlation +0.71 (60 red-1 spots) and +0.81 (53 red-2 spots); medians 0.31 on the darker
      half of the scenes and 0.50 on the brighter (red 1), 0.36 and 0.73 (red 2). It also rises with the clipped
      radius (+0.88 and +0.80), and exposure and scene brightness go together, so this does not separate the two.
      The hybrids of A3 show +0.40 and +0.51: part of the real dependence is not in them.
  - *Predictions of (af).*
    1. Missed. Unflagged at zero power: 89% (red 1) and 78% (red 2), where I had predicted at least 80%. One more
       JPEG compression changes a ring by up to 0.006 and 0.009 (predicted at most 0.005); the median change is 0.
    2. Missed. A1 is closer than E07's simulation, 0.835 and 0.756, where I had predicted at least 0.88: the real
       photograph, its noise and the copied exposure help by themselves.
    3. Held for red 1 (0.077 below A1), missed for red 2 by 0.003 (0.027 below, predicted at least 0.03).
    4. Held: A3 at most 0.80 on both lasers and above 0.65.
    5. Held with the stacking rule changed (below): halves within 0.07 and 0.06; K falls 4.8-fold and 3.1-fold; red
       1 is not round. With the rule as planned the stack of red 1 did not work.
    6. Missed, in the opposite direction: the slopes are +0.10 and -0.06, where I had predicted at least 0.3.
    7. Missed: the variance inside a ring is still 2.4 and 3.9 times larger in the real spots (predicted 0.67 to
       1.5).
    8. Held in two of three parts: the twin's medians are 0.215 and 0.190 (at most 0.25), both real values lie inside
       the twin's range; the ridge readout of red 2 is 0.304 (predicted at most 0.25; red 1: 0.242).
  - *Reading.*
    - By the rule of (af): closer, not almost identical. A3 is 0.11 below E07's simulation with the same folds on
      both lasers (0.146 and 0.144 below the values of (ae)); it is above 0.65 on both.
    - What each step bought. The real photograph with its own noise and the copied exposure: 0.89 to 0.84 and 0.86
      to 0.76. The surface pattern and the colour response: to 0.76 and 0.73. The measured stray light: nothing on
      the test (0.78 and 0.75), although it brought the ring brightness to where it can hardly be told from the
      real one (0.56 and 0.65 alone) and cut the distance to the real ring summaries to a third.
    - What still gives a hybrid away. The rings: the variance inside a ring, 2 to 9 times larger in the real spots.
      Beyond the rings: the colour of the glow, which the model gives one slope and the real spots a spread, and the
      shape. A real spot differs from the average spot by a factor of 2; its core is not round; on dark objects it
      is white where the hybrid's is pink. The simulated objects are flat and lit head-on; real ones are tilted,
      curved and glossy.
    - The glow is made in the camera, as far as this test can see. Between 1.5 and 9 beam radii the laser light
      does not follow the surface's pattern; hybrids with the stray light made in the lens return what the real
      spots return, hybrids with the glow on the object return two to four times more. (E07 could not tell the
      lens from the object.) A limit: light that travels inside a material under its surface, or a relief lit from
      another side by the room light, would not follow the room-light pattern either.
    - If that is right, it explains E06. From 1.5 beam radii on the rings hold mostly stray light of the saturated
      core. Stray light is the same kernel for every material, scaled by the spot's power, so the ring profile
      carries the exposure and not the material. A piece of bare metal measures that kernel (the pilot's
      reference), and with exposures that do not saturate the core it can be subtracted.
    - With real scenes under the simulated materials, a set like ours is predicted at chance: twin medians 0.215
      and 0.190 against a chance of 0.20, and the real 0.075 and 0.233 inside the range. With all 240 simulated
      objects the readout is 0.24 and 0.30 against a chance of 0.167.
  - *What this does not show.* As in (af): the exposure is copied, the materials are made up, one exposure with the
    room light on. In addition: the colour model is crude (on a yellow surface, where red is near its ceiling
    already, it turns too much of the spot white); the centre of K rests on two spots per laser; and A3 treats all
    of the average glow as the camera's, which the pattern test supports and a bare-metal reference would settle.
  - *Deviations.*
    - The stacking rule. As planned (a pixel counts where the model expects more than 5 noise levels) red 1 kept a
      handful of pixels per spot and its amplitudes collapsed (median 0.004 of the clip level at 2 beam radii; one
      shape left 1.35 rms in log10). Changed to 1 noise level; the pixel is still chosen by the model's value, not
      by its own. Seen before the change: the stack's summary numbers and its diagnostics; no hybrid existed yet.
    - No photon noise for the laser light (measurement 2).
    - The exposure is matched after JPEG (within 3% or one clipped pixel). A first rendering of 20 hybrids, looked
      at as pictures and clipped counts with guessed colour slopes, had matched before JPEG and lost up to 12
      clipped pixels in small spots. The same rendering showed the square edge of the simulated field in strongly
      exposed hybrids; the field is now continued beyond its 4 beam radii with the power law of its outer profile.
      Both changes were made before any test or readout.
    - The surface pattern is taken from the lasers-off frame smoothed over 0.7 pixels. For hybrids the pattern slope
      uses the 940 nm frame and the lasers-off frame as regressors and averages the two, because each shares noise
      with the hybrid's difference image, with opposite signs. The tenth number of test 2 is the core's outline
      over the circumference of a disc of the same area. The second colour slopes were set for green, then blue.
      E07's simulated spots have no real object; each was dealt to one at random for the folds.
    - Two runs of the rendering step were stopped for speed (the workers were sent the data with every batch); the
      only output seen from them was the colour slopes of red 1, identical to the final ones.
  - *Code and files.* `experiments/e08_hybrid_frames` (`hybrid.py`, `pattern_by_distance.py`, `figures_e08.py`);
    `results/e08/measurements.json`, `make.json`, `tell_apart.json`, `readout.json`, `pattern_by_distance.json`,
    `figs/fig1_real_and_hybrid_spots`, `fig2_measured_spot_shape`, `fig3_real_against_generated`,
    `fig4_readout_on_hybrids`.

- **2026-12-15, 15:25 CST. (ah) Plan for E09: a first look at the fruit photos of the lab's data hub.** Written before the
  measurement was run on the set (`experiments/e09_fruit_photos`).
  - *Why.* Dr. Zhang, 9 to 12 December: he prefers a crop direction connected to AGAI (simulate laser scattering on
    plant tissue, train a laser model), and points to data already collected, "related to fruits", in the data hub
    (4DAI, Y. Torres). On 2 December he also asked for the simulated spots to match the real ones as a distribution.
    Fruit is the first material in this project on which the laser light visibly spreads under the surface.
  - *The data* (read from the lab's private 4DAI repository at commit 6058ef2a8c62; the photos stay outside this
    repository). Category Fruits: 119 phone photos of 28 sample folders, 408 by 544 pixels, JPEG; a hand-held red
    laser pointer on the fruit, room light on, no lasers-off photo, no scale, the phone's automatic exposure. The
    table has 27 samples: fruit type (apple, orange, pear, banana, pineapple, lemon, lime, peach, pumpkin, honeydew,
    watermelon, green pepper), ripeness (13 ripe, 13 overripe, 1 unripe), primary colour; one to three samples per
    type. Category Vegetable (99 photos, 41 samples with a health score) was downloaded and is not analysed here.
  - *Seen before this entry.* The table, and a contact sheet of 28 photos (all photos of three samples, the first
    photo of thirteen more). In them the spot has a white centre and a red glow; the glow covers most of a pear and
    of a honeydew and is small on bananas. No measurement was run.
  - *Measurement, per photo, without labels* (`fruit_halos.py measure`).
    1. The spot: the white patch with the reddest surroundings.
    2. The fruit under it: grown from a ring just outside the saturated centre by the blue-to-green ratio and the
       green brightness, which the red laser hardly changes.
    3. The laser light: red minus rho times green, with rho the fruit's own red-to-green ratio taken from the part
       of the fruit farthest from the spot. Its median in rings of one pixel, on the fruit only.
    4. Numbers: radius of the red-saturated centre; a decay length from a straight line through the log of the
       laser light against distance, from 2 pixels outside the saturated centre down to 5% of its value there; the
       same fit for the far-field form of diffusion theory, ln(I r^2) against r, and for a power law.
  - *Questions.* (a) In how many photos does this run through? (b) Is the decay length repeatable over the photos
    of one fruit (intraclass correlation of its log over samples)? (c) Does it differ between fruits, in pixels and
    relative to the size of the marked fruit? (d) Which shape describes the glow?
  - *Expectations.* The spot is found in at least 90% of the photos and a decay length comes out for at least 70%.
    The decay length is repeatable within a fruit: intraclass correlation at least 0.5. Pear and honeydew have the
    longest decay lengths and banana among the shortest (seen in the contact sheet, so this is a check of the
    measurement, not a prediction). I have no expectation for the shape.
  - *What this cannot show.* The phone sets its own exposure and tone curve (very likely with local tone mapping),
    there is no lasers-off photo and no scale, and the laser is held by hand. A decay length in pixels depends on
    the distance of the phone. With one to three fruits per type nothing can be learned about types or ripeness; a
    classifier would read the fruit from the photo, not from the laser. The look is to decide what a capture of
    fruit must add, and to give the tissue simulation real profiles to compare with.

- **2026-12-15, 15:29 CST. (ai) E09 results: on fruit the laser's glow is real and a phone photo keeps a repeatable trace of it, but
  not a measurement. The planned decay length came out for half of the photos only, because without a lasers-off
  photo the fruit cannot be told from the glow.** As planned in (ah) (`results/e09`); one measure added afterwards.
  - *Run.* 119 photos in 28 sample folders (27 of them in the table). The spot was found in all 119 (118 by its
    white centre, 1 by the red peak); in the 79 photos I looked at with the detection drawn in, it is the right
    spot every time.
  - *The planned decay length* came out for 58 photos (49%) of 17 samples; I had expected at least 70%. In 60 photos
    fewer than 8 rings were left: the region grown from the ring around the spot (step 2 of (ah)) stops at the edge
    of the glow or runs onto the tablecloth, because the glow tints the very pixels the fruit was to be recognised
    by. The pears, whose glow covers the whole fruit, got no value at all.
    - Where it came out: 5.6, 14.3 and 29.4 pixels (quartiles; 3.7 to 50.7 from the 10th to the 90th percentile).
    - Repeatability over the photos of one fruit (intraclass correlation of the log; 15 samples, 56 photos): 0.56;
      relative to the radius of the marked region 0.54. The expectation of at least 0.5 is met, on the half of the
      photos that could be measured.
    - Shape: the exponential fits best in 37 photos, the far-field form of diffusion theory in 14, the power law
      in 7; the median misfits are 0.25, 0.22 and 0.23 in ln units. These photos cannot tell the shapes apart.
  - *Added after seeing that* (not in (ah)): two radii the camera marks by itself, the white centre (all three
    channels at their ceiling) and the red-saturated region around it. Both exist in 109 photos of 27 samples.
    - Repeatability: their ratio 0.45, their difference in pixels 0.65, the white radius alone 0.55, the red one
      0.60. The ratio does not follow the size of the white centre (correlation -0.03).
    - By type (median over samples): peach 2.8, pear 2.4, honeydew 2.4 at the top; pumpkin 1.4, watermelon 1.5,
      orange 1.5 at the bottom; banana 1.5 to 2.1; apple 1.3 (green) to 2.2 (red).
    - A red fruit brings the red channel to its ceiling sooner, so this ratio mixes the glow with the fruit's own
      colour (red apples and peaches rank high for that reason too). Pear and honeydew are not red and rank high.
  - *Reading.*
    - This is the first material in the project on which the laser light spreads under the surface far enough to
      be seen: on a pear or a honeydew the glow is several times wider than the saturated centre. Laser
      backscattering on fruit is an established method for firmness and sugar (reviews: Mollazade et al. 2012;
      apples and pears measured by time-resolved reflectance have a reduced scattering coefficient of about 1.5
      to 1.8 per mm and an absorption of a few hundredths per mm near 670 nm, Cubeddu et al. 2001 and later work).
    - The set cannot train or test anything: one to three fruits per type, the phone's own exposure and tone curve,
      no scale, no lasers-off photo. And the photo shows the fruit: a classifier would name the type or the
      ripeness from the fruit's look, not from the laser.
    - What a capture of fruit must add: a lasers-off photo from the same position (phone or camera on a stand), a
      fixed exposure, a fixed distance or a scale in the frame, several fruits per type, and a target the plain
      photo cannot give (firmness, sugar, days since harvest, a bruise or rot under the skin).
  - *Deviation.* The two-radius measure was added after the planned one had failed on half the photos.
  - *Code and files.* `experiments/e09_fruit_photos/fruit_halos.py`; `results/e09/per_photo_fruits.csv`,
    `per_sample_fruits.csv`, `summary_fruits.json`. The photos and the pictures with the detection drawn in are not
    in the repository (the source repository is private).

- **2026-12-15, 15:29 CST. (aj) Plan for E10: the white centre. The camera's colour response to the laser, measured from the real
  spots, replaces the two-slope rule of E08.** Written before the response was measured or any hybrid rendered
  (`experiments/e10_white_centre`).
  - *Why.* Dr. Zhang, 2 December, on the pictures of (ag): "The simulated does not have bright center spot ...
    Please check your simulation code", and the simulation should match the real photos "in terms of stochastic
    distribution". He is right. In (ag) the hybrids' green and blue planes rose by one slope in the glow and by a
    second slope from the light that clips red at that pixel, set so that the median clipped areas agreed. On a
    dark object red clips late, so a weakly exposed hybrid never turned white (pink centre); on a surface near the
    red ceiling it turned white too early. The row "E07's light on the photo" in that figure had no white centre
    at all by construction.
  - *Measurement, without labels.* The stack of (ag) gives the laser light under every pixel of every real spot,
    L = a_s K, also inside the saturated centre. For the pixels within 6 beam radii of the real spots: the
    increase of the green and of the blue plane over the lasers-off frame, against L. One rising curve per plane
    and laser (isotonic regression on log L). A saturated pixel only says "at least its headroom", so the fit is
    repeated with saturated pixels set to the larger of their headroom and the current curve, until it settles.
    The red plane is fitted the same way as a check of the stack (it should follow L itself).
  - *Generator A4.* A3 of (ag) with these curves in place of the two slopes: green and blue rise by the curve's
    value at the hybrid's laser light, wherever the surface. Curves for the hybrids on one half of the real
    objects come from the pixels of the other half. Everything else is A3 (measured stray light, exposure copied
    from the real spot, 240 simulated objects).
  - *Tests.* The tests of (af) for A4 against A3: real against generated on the ring table and on the table with
    ten more numbers, each of the colour numbers alone, and the picture (real spot, hybrid A4, lasers off).
    In addition, for the white centre itself: the radius of the white patch (all three planes clipped) over the
    radius of the red-clipped patch, real against hybrid, as a distribution (two-sample Kolmogorov-Smirnov
    distance) and by the surface's brightness (darker and brighter half of the real spots).
  - *Predictions.*
    1. The red plane's fitted curve follows L within 20% between 0.05 and 0.6 of the clip level.
    2. In A4 the white-over-red radius ratio has a smaller distance to the real distribution than in A3 on both
       lasers, and on the darker half of the surfaces its median is within 0.1 of the real median (A3: far lower).
    3. The green and the blue clipped-area numbers alone separate real from A4 at no more than 0.62 (A3: 0.65 and
       0.41 for red 1, 0.78 and 0.67 for red 2).
    4. The ring table does not move by more than 0.03 on either laser; the table with ten more numbers falls by at
       least 0.02 on both.
  - *What this cannot show.* The laser light inside the saturated centre rests on two unsaturated spots per laser
    and on the assumption of one shape, so the curves are least certain where they matter most. One curve per
    plane cannot give the spread from spot to spot that the real colour numbers have.

- **2026-12-15, 15:52 CST. (ak) E10 results: the simulated spots have their white centre back, on dark and on bright surfaces, and
  its size has the real spots' distribution. The rule that does it is not the one planned in (aj): it was reshaped
  three times with the picture and the numbers in view.** (`results/e10`.)
  - *The planned measurement* (`response.json`; 95,910 pixels of 79 spots for red 1, 216,422 for red 2). Against the
    laser light L that the stack of (ag) assigns to a pixel, in units of the clip level:
    - the red plane rises by 1.93, 1.63, 1.44, 1.20 and 1.03 times L at L = 0.05, 0.1, 0.2, 0.4 and 0.6 (red 1) and by
      1.49, 1.21, 1.28, 1.20 and 1.05 times L (red 2). The stack underrates faint light: K is a median shape and a
      single spot differs from it by a factor of 2.
    - green stays near 0 up to L = 0.3 and rises to 0.28 at L = 1 and 0.65 at L = 3 (red 1; 0.09 and 0.24 for red 2);
      blue rises by 0.08 at 0.3, 0.39 at 1 and 0.80 at 3 (red 1; 0.06, 0.24, 0.37 for red 2). Both curves flatten
      under the camera's ceiling (0.74 and 0.85 for red 1). That is an artefact: inside the saturated centre the
      stack's light is too uncertain, and averaging over the error makes the curve shallow. Used as they are, the
      curves would never turn a centre on a dark surface white. They are kept as a measurement and not used.
  - *A4, the response by light* (`fit.json`): green and blue follow the laser light itself, with the slopes of (ag)
    up to a level L0 and a rise, straight in log L, to the full range at L1; L0 and L1 per plane set on a grid so
    that the hybrids' green and blue clipped areas over the red one have the real distribution on the fitting
    half. Green: from 1.2 to 3.0 and 4.8 (red 1), 3.0 and 1.9 (red 2). Blue: from 0.8 to 2.0 (red 1), from 1.2 to
    3.0 and 1.9 (red 2). Distances to the real distributions 0.13 to 0.17 (Kolmogorov-Smirnov). Green's L0 sits at
    the upper edge of its grid in all four fits.
  - *A5, the response by place* (added). Where the laser alone would saturate red, green and blue jump to a plateau
    just under their ceiling (the level of a real spot) and are at the ceiling in the inner part, whose depth is
    changed until, after JPEG, the green and the blue clipped areas are the shares of the red-clipped area that a
    real spot has; shares and plateau levels come from a real spot of similar size and surface brightness in the
    other half of the real objects (one of the five nearest).
  - *The white centre* (`test.json`; radius of the patch clipped in green and blue over the radius of the
    red-clipped patch; median, on the darker and the brighter half of the surfaces, share of spots with none;
    Kolmogorov-Smirnov distance to the real distribution).
    - red 1, real: 0.45 (0.47 and 0.42; none in 19%)
    - A3 of (ag): 0.46 (0.00 and 0.55; none in 41%), distance 0.21
    - A4: 0.42 (0.00 and 0.49; none in 35%), distance 0.15
    - A5: 0.38 (0.35 and 0.39; none in 25%), distance 0.12 (0.16 on the darker half, 0.08 on the brighter)
    - red 2, real: 0.40 (0.47 and 0.35; none in 3%)
    - A3: 0.26 (0.00 and 0.30; none in 32%), distance 0.57
    - A4: 0.39 (0.48 and 0.38; none in 13%), distance 0.14
    - A5: 0.39 (0.46 and 0.34; none in 6%), distance 0.09
  - *Real against generated* (as in (ag); red 1 and red 2).
    - ring table: A3 0.779 and 0.749; A4 0.738 and 0.715; A5 0.760 and 0.715
    - with ten more numbers: A3 0.949 and 0.917; A4 0.938 and 0.852; A5 0.906 and 0.851
    - green and blue clipped areas alone: A3 0.65, 0.41 and 0.78, 0.67; A4 0.56, 0.47 and 0.60, 0.57; A5 0.50, 0.55
      and 0.49, 0.48
    - green and blue slopes of the glow alone, A5: 0.75, 0.67 and 0.73, 0.63 (A3: 0.78, 0.77 and 0.70, 0.71)
  - *Picture* (`figs/fig1`): real spot, simulated light on the same photograph (A5), lasers off, by rank of clipped
    radius. Every hybrid of red 2 and most of red 1 now show a compact white centre in a red glow. On dark objects
    the real glow is still wider and more saturated, and the hybrid's centre is ragged where the real one is smooth.
  - *Predictions of (aj).*
    1. Missed: the red curve is up to 1.9 times L at faint light (predicted within 20%).
    2. For A4, held in its first half (distances 0.15 and 0.14 against A3's 0.21 and 0.57) and missed in its second
       for red 1 (darker surfaces: 0.00 against the real 0.47; red 2: 0.48 against 0.47).
    3. Held for A4 and A5 (at most 0.60).
    4. Missed as written: the ring table moved by more than 0.03 with A4 (0.041 and 0.034 lower). The table with
       ten more numbers fell by 0.011 and 0.065 with A4 (predicted at least 0.02 on both) and by 0.043 and 0.066
       with A5.
  - *Why a rule by light alone fails.* A real spot whose red-clipped patch is a few pixels wide has a centre that is
    two to three times brighter than its edge; the simulated centre (a Gaussian beam under a share of flat stray
    light) is flatter, so on a dark surface it never reaches the light at which green saturates. The real core's
    shape cannot be measured from frames in which it is saturated. The rule by place copies the outcome instead.
  - *Deviations.* A5 was not planned. It went through three forms, each after looking at the picture and at the
    numbers above for all real spots: the white patch first grew from the edge of the red-clipped patch in a ramp
    (too small after JPEG, then soft on bright surfaces); then with a plateau (ragged blotches on bright surfaces,
    where red clips far beyond the laser's core); then inside the patch where the laser alone would clip. The
    donors are taken from the other half of the objects, but the choice between these forms was made on the test
    numbers, so A5's scores are not a clean test. The renderer of E08 was changed for this; E08's hybrids still come
    out value for value (checked on twelve).
  - *Code and files.* `experiments/e10_white_centre/white_centre.py`, the colour rules in
    `experiments/e08_hybrid_frames/hybrid.py`; `results/e10/response.json`, `fit.json`, `test.json`,
    `figs/fig1_real_and_simulated_spots`, `figs/fig2_camera_response`.

- **2026-12-15, 15:52 CST. (al) Plan for E11: a laser spot on plant tissue, from diffusion theory, through the measured camera.**
  Written before the table or any tissue spot was computed (`experiments/e11_tissue_sim`).
  - *Why.* Dr. Zhang, 9 to 12 December: he prefers the crop direction (a picture of a four-stage framework: lesion
    map from a field photograph, optical parameters per pixel, a diffusion solver, simulated spots for healthy,
    fungal, bacterial and dead tissue) and asks to "make this work". The picture is machine-made. Its solver is the
    right standard model. Three things in it do not hold as drawn: the optical numbers per disease are typed in
    (the same flaw as the first RLSS-RS simulation, (t)); a photograph gives the ratio of absorption to scattering
    at best, not the two separately; and a leaf is not a thick block.
  - *The forward model.* Farrell, Patterson and Wilson 1992 (a source inside the tissue and its mirror image), for a
    medium that is thick compared with the glow; mirror images at the far side for a thin sheet (Contini et al.
    1997). Beam of 1 mm radius (the scanner's, 3.3 pixels at 0.3 mm per pixel) and of 0.15 mm (the picture's). A
    share of the beam's power is sent back by the surface itself, in the beam's shape.
  - *Seen before this entry.* The code check: the reflectance added up over the surface equals Farrell's closed form
    within 0.00% for six pairs of coefficients, and a sheet 200 transport lengths thick equals the thick medium.
    Nothing else was computed.
  - *Tissues* (coefficients at about 635 nm; the list with its sources is in `tissue.py`). Fruit flesh, firm: the
    measured range for apples and pears. Soft fruit flesh (scattering halved) and browned flesh (absorption
    ten-fold): my assumptions. Green leaf, 0.2 mm thick: absorption chosen so that the model gives the 6% red
    reflectance of a green leaf, scattering assumed. Yellowed, water-soaked and dead leaf: my assumptions.
  - *Steps.* (1) Decay length, diffuse reflectance and reach of the spot for each tissue, for both beams. (2) The
    tissue spots rendered like the simulated objects of (ag) and (ak): on the real lasers-off photographs, with the
    measured stray light, the exposure of a real spot and the white-centre rule A5. (3) Can the ring table tell two
    tissues apart in those frames? Boosted trees with the folds of (af), pairs: firm against soft fruit, firm
    against browned fruit, green against yellowed leaf, green against water-soaked leaf.
  - *Predictions.*
    1. Leaves: decay length under 0.1 mm for the green leaf and under 0.3 mm for the yellowed one. At the scanner's
       scale no leaf pair can be told apart: at most 0.60.
    2. Fruit: decay length of several millimetres for firm flesh. Firm against soft and firm against browned are
       told apart at 0.80 or more, in the scanner's frames as they are.
  - *What this cannot show.* Whether diseased tissue has the coefficients assumed here. That needs laser spots on
    real healthy and diseased leaves or fruit. The model has no cell structure, no veins, no skin layer, no
    fluorescence, and diffusion theory is rough for a leaf, whose absorption is as large as its scattering.

- **2026-12-15, 16:05 CST. (am) E11, first part: on fruit the glow of a 1 mm beam reaches millimetres, on a leaf it stays inside
  the beam. Steps 2 and 3 of (al), the tissue spots through the camera, were stopped before they finished and are
  not done.** (`results/e11/tissues.json`.)
  - *Step 1, the table* (`tissue.py table`; coefficients at about 635 nm as listed in (al); decay length = 1 over
    the decay rate of the glow; share of the beam's light that comes back out as diffuse light).
    - fruit flesh, firm (measured range for apple and pear): decay length 3.2 mm, 0.60 comes back
    - fruit flesh, soft (scattering halved, assumed): 4.5 mm, 0.50
    - fruit flesh, browned (absorption ten-fold, assumed): 0.96 mm, 0.28
    - leaf, green (0.2 mm thick): 0.023 mm, 0.06
    - leaf, yellowed (assumed): 0.13 mm, 0.32
    - leaf, water-soaked (assumed): 0.027 mm, 0.02
    - leaf, dead and brown (assumed): 0.042 mm, 0.19
    - Reach of the spot (distance at which it has fallen to 1% of its value at one beam radius). With the scanner's
      1 mm beam: 1.88 mm for every leaf, which is the beam itself; 3.4 mm for browned fruit; beyond the 4 mm the
      table follows for firm and soft fruit. With a 0.15 mm beam: 0.28 mm for the green and the water-soaked leaf
      (the beam itself), 0.31 mm for the dead one, 0.46 mm for the yellowed one; beyond 0.6 mm for all fruit.
  - *Steps 2 and 3* (the tissue spots laid on the real photographs with the camera of (ak), and the test whether
    the ring table tells two tissues apart) were started and stopped after about ten minutes: this PC is needed for
    other work and must not carry long computations. No frame file was written and no number of these steps was
    seen. The scripts are in place (`tissue_camera.py render`, `test`, `figure`); the run costs about a quarter of
    an hour of one core, most of it in adding up the sheet's mirror images for every leaf spot, which can be done
    once per tissue instead of once per spot.
  - *Predictions of (al).* The first half of each holds: the decay length is 0.023 mm for the green leaf (predicted
    under 0.1), 0.13 mm for the yellowed one (under 0.3) and 3.2 mm for firm fruit (several millimetres). The halves
    about telling tissues apart in the scanner's frames are untested.
  - *Reading, as far as step 1 goes.*
    - On a green leaf red light is absorbed within a few hundredths of a millimetre. At the scanner's 0.3 mm pixel
      and 1 mm beam the spot on any leaf is the beam and nothing else; the four leaf tissues differ only in how
      bright the spot is (6%, 32%, 2% and 19% of the light comes back), and a photograph shows that already.
      A leaf's glow needs a beam and pixels of a few hundredths of a millimetre, or a wavelength the leaf does
      not absorb (the scanner's 940 nm laser, which its colour camera does not see).
    - On fruit the glow is millimetres wide, ten pixels and more at the scanner's scale, and the assumed changes
      move it by a factor of 1.4 (softer) to 3 (browned). That is where a laser adds something a photograph does
      not have. It fits what the fruit photos of (ai) show.
    - For the crop direction this says: start on fruit. Strawberries tie it to AGAI.
  - *What this does not show.* Everything of (al)'s last paragraph. The leaf coefficients are my assumptions tied
    to one reflectance; a measured set for strawberry leaves and fruit at 635 nm would replace them.
  - *Deviation.* The table's reach is followed to 4 beam radii only, so it gives no number for firm and soft fruit.
  - *Code and files.* `experiments/e11_tissue_sim/tissue.py`, `tissue_camera.py` (not yet run to the end);
    `results/e11/tissues.json`.

- **2026-12-15, 16:44 CST. (an) E11, steps 2 and 3: through the scanner's camera no leaf pair can be told apart, as
  predicted. The fruit pairs come out at 0.53 to 0.77, under the 0.80 predicted: that prediction missed.**
  (`results/e11/camera_test.json`, `camera_paired.json`, `figs/`.)
  - *What was run.* Steps 2 and 3 of (al) as planned, with the scripts of (am) unchanged (commit c1cd88e): each of
    the seven tissues laid on the 79 real places of each red laser (1,106 frames), then the ring table of two
    tissues given to the boosted trees with the folds of (af). 0.5 means the two tissues cannot be told apart.
    The exposure of every frame is that of the real spot at its place, so two tissues at one place have the same
    clipped area: the test is about the shape of the spot, not about how much light a tissue returns.
  - *The test* (mean of three seeds; a seed lies at most 0.04 from its mean).
    - red 1: firm against soft fruit 0.555, firm against browned fruit 0.770, green against yellowed leaf 0.487,
      green against water-soaked leaf 0.500
    - red 2: 0.527, 0.642, 0.467, 0.469 in the same order
    - With the brightness of the rings alone the numbers are the same within 0.03 (0.559, 0.766, 0.505, 0.510 and
      0.544, 0.627, 0.478, 0.500): the speckle columns add nothing.
    - Values a little under 0.5 are chance as well (the floor of (ag) was 0.52 and 0.44).
    - What the frames hold: the five innermost rings of red 1 lie inside the clipped centre at every place; rings 6
      to 13 have a value at 23% to 90% of the places. Red 2 is clipped further out (median clipped radius 2.4 beam
      radii, against 1.2 for red 1); its rings 3 to 13 have a value at 22% to 72% of the places.
  - *Predictions of (al), second halves.*
    1. No leaf pair above 0.60: holds (0.47 to 0.50).
    2. Firm against soft and firm against browned fruit at 0.80 or more: missed for both pairs and both lasers.
       Browned fruit is told from firm fruit in part (0.77 and 0.64), soft fruit hardly at all (0.55 and 0.53).
  - *Why the fruit pairs are low: a comparison place by place.* Not in the plan; made after the numbers above were
    seen (`tissue_camera.py paired`). Every tissue sits on the same places, so two tissues can be compared at the
    same place. Gap = difference of the log10 ring brightness, averaged over the rings of that place.
    - red 1, firm minus browned fruit: median gap +0.16 (the firm fruit's rings are 1.5 times brighter), and the
      firm fruit is the brighter one at 96% of 71 places. Per ring +0.14 to +0.20.
    - red 1, firm minus soft fruit: -0.03 (the soft fruit's rings are 8% brighter); the soft fruit is the brighter
      one at 83% of 71 places. Per ring -0.05 to -0.03.
    - red 1, leaf pairs: 0.00, the first is brighter at 56% and at 41% of 70 places. Nothing.
    - red 2: firm minus browned +0.04 (per ring +0.05 to +0.13), firm brighter at 70% of 57 places; firm minus soft
      -0.01, soft brighter at 60%; leaf pairs 0.00.
    - For scale: the rings of one and the same tissue differ from place to place by 0.15 to 0.27 (standard
      deviation of the log10 brightness, firm fruit, red 1; 0.15 to 0.33 for red 2).
    - Firm fruit against green leaf (not a planned pair): +0.35 for red 1, per ring +0.19 to +0.48.
  - *Reading.*
    - Leaves: with the scanner's beam and pixels a green, a yellowed and a water-soaked leaf give the same spot.
      The step 1 table said so; the frames agree.
    - Fruit: the glow comes through the camera. At the same place and exposure the browned fruit's rings are a
      third dimmer than the firm fruit's at nearly every place. But in the scanner's frames every spot has its own
      exposure and its own background, and that moves the rings of one tissue by as much as browning does. The
      difference between the tissues is not larger than the scatter of the capture.
    - The two assumed changes are of very different size in the rings the camera keeps: ten times the absorption
      changes them by about 45%, half the scattering by about 8%. To see the second, a capture must be good to a
      few percent.
    - Red 2 does worse than red 1 because more of its window is lost in the clipped centre.
    - For a fruit capture this gives the list of (ai) again, now from the model: one fixed exposure for all shots,
      no clipped centre (or several exposures), a lasers-off frame from the same position, the same distance and
      angle. Then the spread from frame to frame is no longer the 0.15 to 0.27 of the scanner's data.
  - *What this does not show.*
    - Whether diseased tissue has the coefficients assumed here ((al), last paragraph). Soft, browned, yellowed
      and water-soaked are my assumptions.
    - That a controlled capture would reach the 96%. In the comparison place by place the two frames share the
      place, the room light, the exposure rule and the clipped area, which no real pair of shots does. It shows
      that the difference survives the camera, not that a capture finds it.
    - Fruit as it is photographed: the tissue spots lie on photographs of the lab's objects, not on fruit. A
      fruit's own colour, skin and curved surface are not in the frames. The 1 mm beam radius is assumed.
    - The brightness of the spot was left out by the exposure rule. Firm fruit returns 0.60 of the light and
      browned fruit 0.28 (step 1); with a fixed exposure that is a second measurement.
    - At two of the five places of figure 2 (third and fifth column, bright surfaces) the simulated spot is much
      weaker than the real one. The exposure rule of (ag) counts red-clipped pixels, and on a surface whose red is
      near the ceiling that count says little. How much this lowers the pairs was not measured.
  - *Deviations.*
    - Machine. The run was made on the department's cluster (one node without other jobs; jobs 94264 and 94266),
      not on the PC, with Python 3.11.17, numpy 2.4.6, scipy 1.17.1, pandas 3.1.2, Pillow 12.2.0, scikit-learn
      1.9.1, matplotlib 3.11.2. (ag) and (ak) were run on the PC with Python 3.12.1, scipy 1.18.0, pandas 3.0.3,
      scikit-learn 1.9.0, matplotlib 3.10.9. Nothing was run on both machines, so the numbers were not checked to
      be the same on both. The four input files of `data/e08` were copied to the cluster and checked by sha256.
    - A first job (94261) stopped in its first second, before any frame: the compute node had no Python 3.11.
    - Figures. The first drawing showed the profiles to 2 mm only (a wrong field size in the figure code), had a
      cut title and a label on the curves. Corrected and drawn again (commits 66c5403 and b80a056). The frames and
      the test are those of commit c1cd88e and were not run again.
    - Cost. (am) expected a quarter of an hour of one core; the job took 5 min 37 s on four cores.
  - *Figures.* `fig1_tissue_spots_before_the_camera.png`: the spot of each tissue before any camera, for the 1 mm
    beam and for the 0.15 mm beam. `fig2_tissue_spots_through_the_camera.png`: six tissues at five real places as
    the scanner's camera would record them, under the real spot of each place.
  - *Code and files.* `experiments/e11_tissue_sim/tissue_camera.py` (steps `render`, `test`, `paired`, `figure`);
    `results/e11/camera_test.json`, `camera_paired.json`, `figs/`; the frame table `data/e11/tissue_frames.npz`
    is not in the repository.

- **2026-12-15, 18:34 CST. (ao) A look at the data hub's vegetable photos and at the arm's new capture code. Not an experiment: no
  plan, by eye and with one crude size. On every leaf the laser spot is a small sharp dot, on every whole vegetable a
  wide glow, as (am) computed; the health scores vary where the laser shows nothing.** (`results/e09`.)
  - *Why.* The question of what data exists for the crop direction of (al), asked after (an). (ah) had set the
    Vegetable category aside.
  - *The category* (the download of (ah), commit 6058ef2a8c62; the photos stay outside this repository). 99 phone
    photos of 41 samples, 19 June to 13 September 2026: a hand-held red laser pointer, room light, no lasers-off
    photo, no scale. Every sample has a health score from 1 to 5 (one says "Healthy"). By name and by what the
    photos show:
    - 22 samples are single leaves (zucchini 10, squash 4, Boston lettuce 4, eggplant 4; 361 by 482 pixels). Notes
      of 12 of them and paper labels in the photos name a light treatment (none, white, blue, combo; after four or
      eight days).
    - 9 are whole vegetables (broccoli 2, cauliflower, sugar snap peas, red potatoes 2, sweet potato 2, white
      onion; 408 by 544 pixels).
    - 10 are radish plants (roots, stems and leaves; 704 by 528 pixels).
  - *Looked at.* Contact sheets of all 99 photos. For the first photo of every sample, a crop of 96 pixels around
    the spot at full resolution (`vegetable_look.py`). The laser spot is inside all 41 crops: in the centre on the
    leaves and the radishes, and on the whole vegetables the crop's centre lies in the glow beside the white core.
  - *What the photos show.*
    - Leaves, all 22: a compact red dot with a sharp edge. It is not washed out to white and has no glow around it.
    - Whole vegetables, all 9: a white centre inside a red glow that fills the crop.
    - Radish: small spots with a white centre on roots and stems, and a narrow halo.
  - *One crude size* (radius of the area near the spot where red exceeds the larger of green and blue by more than
    60 of 255 counts; chosen after the photos had been seen).
    - leaves: 2.9 to 8.8 pixels, median 5.3
    - whole vegetables: 50 to 100 pixels, median 80. The area is counted inside a disc of 102 pixels, and four of
      the nine nearly fill it, so their size is a lower bound.
    - radish: 0 to 9 pixels, not meaningful: the measure reads zero on a spot that is washed out to white.
  - *Reading.*
    - This is what (am) computed before these photos were looked at: on a leaf the spot is the beam, and pale bulky
      tissue glows over many beam widths. It is a look, not a test. The sizes depend on the photo's size, the
      distance and the phone's exposure, the leaves and the whole vegetables come from different sessions, and
      nothing was written down in advance for this set.
    - The health scores vary on the leaves (3, 10, 1, 7 and 1 samples with scores 1 to 5) and on the radish plants.
      Of the 9 whole vegetables 7 have score 5 and 2 have score 3. So the hub has health labels where a red laser
      has nothing to read at this scale, and a glow where there is almost a single health score.
    - No set in the hub is a capture in the sense of (ai) and (an): one fixed exposure, an unclipped centre, a
      lasers-off frame from the same position, a scale.
  - *The arm.* The robotic arm's repository (commit e0bbf12, 12 December) now has "laser passes": a photo tour
    visits every saved arm position once per pass; a pass is the set of lasers that are on plus a manual exposure
    per camera; a pass without lasers is the lasers-off photo; a test button reports the share of clipped pixels.
    Read in its README and code, not tried. The README says the exposure setting is best effort and that many
    webcams ignore it. This is the capture that (ai) and (an) ask for, on a rig that exists.
  - *Correction.* (am) and (an) give 0.28 for the share of the light that browned fruit flesh sends back. The file
    has 0.2746, so 0.27.
  - *Code and files.* `experiments/e09_fruit_photos/vegetable_look.py`; `results/e09/vegetable_look.csv`,
    `vegetable_look.json`. The photos and the sheet of crops are not in the repository. The weekly note for 20
    December (`docs/weekly_notes/2026-12-20`) covers (ah) to (ao).

- **2026-12-22, 18:29 CST. (ap) E12: the first real pilot capture. Checks and a first look, not a test. With a dark
  room, a fixed exposure and a steel reference the glow around the spot depends on the material: the foams and a
  hollow white block put 7 to 42 times the steel's share of light beyond 1.3 mm, and 2.5 to 7 times the most the
  lens could put there; a green leaf shows no glow in red and a clear one in green; the speckle pattern holds still
  on surfaces and changes within 0.3 s in a glow.** (`results/e12`.)
  - *Why.* The capture that (ai), (an) and `capture/README.md` ask for exists since this afternoon. This entry checks
    it and takes the first numbers. Nothing was planned beyond the four questions of `capture/README.md` (two red
    lasers agree, two poses agree, metal reads as surface light, the materials come out in a sensible order).
  - *The capture* (22 December 2026, 16:26 to 17:29, at the 3D scanner; William at the rig, a Claude session on the
    scanner PC ran the capture script; the photos are private lab data and stay outside this repository).
    - Camera: the scanner's side camera, a black-and-white global-shutter USB camera, 1280 by 800 pixels, lowest
      gain, everything automatic off; a 5 to 50 mm zoom lens about 45 cm from the table, looking down at a slant;
      about 31 pixels per mm (from a printed page of dots whose true size was not checked).
    - Lasers 1 and 2 (red, 635 nm) and 4 (green, 530 nm) of the scanner, one at a time. The room was dark.
    - Per capture 40 photos: lasers off, laser 1, 2 and 4 at four exposures, two photos each 0.3 s apart, then the
      surface under room light. The camera's exposure numbers are not a doubling scale; the light of each was measured
      at the rig: 0.12, 1, 5.9 and 40. The shortest is taken in the camera's compressed format.
    - 20 captures of 11 pieces. Group 1 (10 captures, aperture about f/15): bare stainless steel (2 poses),
      cardboard (2), a dead leaf, a green leaf, a hollow white 3D-printed block (2), a solid one (2). Group 2 (10
      captures, about f/27, after the camera was bumped at 16:57): a wood plank, a dark plastic plate (2), a pink
      and a white packing foam (2 each), a stack of paper (2), the steel again. No fruit, no glossy plastic.
    - The capture came with a guide, a session log, tables and a loader written at the rig. The numbers below are
      computed here from the photos, the records and the camera's measured light scale; the rig's tables were not
      read by the script, and their glow shares agree with these.
  - *Checks.*
    - Files: 20 captures, 40 photos each, 1280 by 800. In the normal format the three colour planes are equal. In
      the compressed format red and blue sit 1 to 2 levels above green, so that format is read from the blue plane,
      on which its light scale was measured (the rig's loader reads a mix and is one level low there, under 1% of
      the light where that format is used).
    - Dark: every pixel of all 160 lasers-off photos is at black.
    - Clipping at the shortest exposure: none under the red lasers; under laser 4, 4, 50, 170 and 214 pixels in four
      captures (steel pose 2, cardboard pose 1, the solid white block twice).
    - Stale photos (the fault found and fixed at the rig: the first photo of a laser showed the laser before it):
      in the 53 of 60 spots that have an unclipped pair, the spot's place differs by at most 10 pixels between the
      two photos; two lasers' spots are 48 pixels or more apart.
    - Exposure scale: the same area measured at two neighbouring exposures, as light at the longer over light at
      the shorter, each divided by its measured exposure. Where the test is clean (at most 15% of the area's pixels
      at black in the shorter exposure, at most 1% clipped in the longer): 0.98 in the median (0.92 to 1.13, 15
      spots) from the second to the third exposure and 1.06 (0.95 to 1.11, 16 spots) from the third to the fourth.
      The step from the compressed to the normal format has no clean area. Pixels picked in the longer exposure
      give 1.26 there and pixels picked in the shorter 0.87: opposite signs, the mark of a pattern that changes
      between the two exposures and not of a wrong scale.
    - The camera returns exactly zero below a threshold (about 1% of its range). A dim spot can therefore hide
      light: the most a photo could hide is the threshold times the number of its pixels at black.
  - *What the photos show.* "Beyond 40 px": share of the spot's light further than 40 pixels (about 1.3 mm) from
    its centre, out of the light inside 250 pixels; "hidden": the most the photo could hide, as a share of that
    light. K: speckle contrast in single photos, in the part of each normal-format photo whose neighbourhood mean
    lies between grey levels 57 and 120, against that mean. "Same pattern": the product of the two photos of a
    setting over the single-photo value (1 = both photos show the same pattern). Ranges over poses and lasers.

    | Group | Piece | Beyond 40 px, red (%) | green (%) | Hidden, red (%) | green (%) |
    |---|---|---|---|---|---|
    | 1 | bare steel | 3 to 5 | 3 to 4 | 16 to 24 | 6 to 8 |
    | 1 | cardboard | 4 to 6 | 5 to 7 | 8 to 9 | 1 to 2 |
    | 1 | dead leaf | 5 to 6 | 10 | 22 to 23 | 5 |
    | 1 | green leaf | 1 to 2 | 16 | 51 to 129 | 4 |
    | 1 | white block, hollow | 50 to 53 | 41 to 46 | 0 to 1 | 0 |
    | 1 | white block, solid | 18 to 21 | 13 to 14 | 0 | 0 |
    | 2 | wood plank | 8 to 9 | 8 | 22 to 23 | 6 |
    | 2 | dark plastic | 2 to 3 | 4 to 5 | 82 to 125 | 24 to 26 |
    | 2 | pink foam | 73 to 79 | 28 to 35 | 0 to 2 | 6 to 9 |
    | 2 | white foam | 54 to 71 | 58 to 66 | 0 to 1 | 0 |
    | 2 | paper stack | 6 to 12 | 7 to 10 | 11 to 17 | 1 to 2 |
    | 2 | bare steel | 2 to 4 | 4 | 154 to 181 | 19 |

    | Group | Piece | K red | K green | Same pattern, red | green |
    |---|---|---|---|---|---|
    | 1 | bare steel | 0.78 to 0.82 | 0.71 to 0.75 | 0.99 to 1.00 | 0.99 |
    | 1 | cardboard | 0.74 to 0.76 | 0.58 | 0.93 to 0.98 | 0.76 to 0.77 |
    | 1 | dead leaf | 0.66 to 0.70 | 0.60 | 0.85 to 0.87 | 0.56 |
    | 1 | green leaf | 0.72 to 0.76 | 0.41 | 0.97 to 0.99 | 0.68 |
    | 1 | white block, hollow | 0.48 to 0.74 | 0.57 to 0.58 | 0.23 to 0.43 | 0.58 to 0.60 |
    | 1 | white block, solid | 0.54 to 0.61 | 0.60 | 0.30 to 0.50 | 0.19 to 0.21 |
    | 2 | wood plank | 0.68 to 0.75 | 0.70 | 0.96 to 0.97 | 0.81 |
    | 2 | dark plastic | 0.72 to 0.80 | 0.71 to 0.77 | 0.98 to 1.00 | 0.80 to 0.89 |
    | 2 | pink foam | 0.44 to 0.66 | 0.51 to 0.55 | 0.29 to 0.65 | 0.31 to 0.51 |
    | 2 | white foam | 0.45 to 0.64 | 0.54 to 0.55 | 0.47 to 0.76 | 0.53 to 0.60 |
    | 2 | paper stack | 0.61 to 0.69 | 0.52 to 0.78 | 0.85 to 0.93 | 0.72 to 0.80 |
    | 2 | bare steel | 0.94 | 0.77 | 1.00 | 1.00 |

  - *Reading.*
    - The glow belongs to the material. As the camera saw it, the share beyond 40 px is 11 to 20 times the steel's
      on the hollow white block, 7 to 42 times on the foams and 4 to 8 times on the solid white block; cardboard,
      the dark plastic and the dead leaf in red lie between 0.5 and 2.6 times the steel. Ring by ring the comparison
      holds only near the centre. At 42 to 48 pixels, where 72% or more of the steel's pixels in group 1 are above
      the camera's threshold, the brightness per total light is 7 to 11 times the steel's on the hollow block, 2 to
      3 times on the solid one and 1.0 to 1.7 times on cardboard. Further out the steel's rings drop below the
      threshold (under the red lasers 57% or more of their pixels from 60 pixels on) while the white blocks' stay
      above it, so the gap that `fig1_glow_profiles.png` shows there (ten times and more from 4 mm on) is an upper
      limit. In the scanner's old frames the glow was stray light of the camera, the same for every material
      ((ag)). A dark room, a fixed exposure, an unclipped centre and a lasers-off photo were what was missing.
    - How much the lens does by itself is not pinned down. The steel's 3 to 5% is what the camera saw; the steel
      spot is dim, and up to 24% more could lie below the threshold. The lens's own spread is in every photo, so
      every spot bounds it by its own share plus its own hidden light. The strictest bound in group 1 is 13% in red
      and 6.5% in green (both from cardboard), in group 2 21% and 8.7% (paper). Against these bounds the hollow
      block and the foams are 2.5 to 7 times higher, the solid white block 1.4 times in red and 2.0 times in green,
      the green leaf in green 2.6 times. Cardboard, wood, paper, the dark plastic and the dead leaf in red are not
      separated from the lens by this capture.
    - The hollow block is not a material reading: the light went through its wall and filled the inside.
    - The leaves. Green leaf under red: 0.6 and 2.3% beyond 40 px, less than the steel, with up to 129 and 51%
      hidden; the spot is so dim that nothing but its centre is above the threshold. So "no glow in red" means not
      seen, which is what (am) computed for a leaf (red is absorbed within hundredths of a millimetre) and what the
      hub's leaf photos showed ((ao)). Under green the same leaf has 16.5% beyond 40 px at a spot as bright as the
      steel's. The dead leaf has 5 to 6% in red and 10% in green. One leaf of each, one place each.
    - Speckle. On steel K is about 0.8 in every exposure and both poses, and the two photos of a setting show the
      same pattern. In the glowing pieces K in a single photo is 0.44 to 0.74, and the two photos, 0.3 s apart,
      share only 0.19 to 0.76 of it. On the solid white block the shared part falls with the distance from the
      centre: under the red lasers 0.82 to 0.93 at 26 pixels and 0.15 to 0.35 at 67 to 76 pixels, under the green
      laser 0.96 at 41 pixels and 0.15 at 154 pixels. The block is rigid, and on steel the same lasers and camera
      give a still pattern, so the likely cause is the laser's wavelength drifting after switch-on (the lasers come
      on 0.4 s before the first photo): light that travelled far inside a material is sensitive to it, light from a
      surface is not. This was not tested. Two consequences. (1) E05's analysis multiplies the two photos to remove
      camera noise; in a glow that product reads too low, and at these grey levels a single photo is the better
      measure. (2) How fast the pattern changes may itself separate surface light from volume light, but soft or
      loose pieces (foam, paper) also move, and nothing here tells the two apart.
    - The four questions. Two red lasers: the shares beyond 40 px differ by a factor 1.25 in the median (worst 3.9,
      the green leaf, where the light is hidden) and K by 0.04 (worst 0.22, the hollow block). Two poses: a factor
      1.10 in the median (worst 1.8, the dark plastic, between shares of 2 and 4%) and K by 0.02 (worst 0.26, the
      paper under laser 4). Steel reads as surface light: a compact spot, the highest K, a still pattern. The
      order is the expected one: steel and dark plastic, then cardboard, wood and paper, then solid white plastic,
      then the foams.
  - *Limits.*
    - A look. 11 pieces, one session, one or two places each; only the four questions were written down before. The
      40 pixels, the grey-level window of K and the bounds were chosen with the photos in view.
    - The two groups differ in aperture (speckle about 1.7 times coarser in group 2 by the rig's measure, not
      rechecked here) and are compared only within themselves. Group 2's steel is too dim to be a reference for
      its glow (hidden light above 100% in red).
    - Height and focus: the hollow block, the plank and the pink foam stand 19 to 38 mm above the table and are out
      of focus. The millimetre scale rests on the unchecked dot page.
    - The camera smooths its pictures (it cannot be switched off), so K is low everywhere by an unknown amount; the
      values compare pieces and are not absolute. Laser power and wavelength over the hour were not measured.
    - The exposure scale is good to about 13% per step where it could be tested; the shortest exposure could not be
      tested.
  - *For the next capture.*
    - Fruit, at a healthy and at a changed place on each piece: the session that did not happen.
    - The steel with longer exposures than the pieces (or a brighter reference), so that the lens's spread is
      measured down to a hundredth of what the glowing pieces show, not bounded.
    - A grey filter or a shorter exposure for laser 4. The aperture ring taped. Pieces at table height.
    - The lasers on for some seconds before the first photo, and three or more photos per setting, to see whether
      the changing pattern is the laser warming up.
  - *The capture script.* The copy edited at the rig replaces `capture/wave_pilot_capture.py`, with the rig's helper
    scripts beside it. The changes: two real reads before each photo (the stale-photo fault), the camera's
    compressed format as a shorter exposure, file names that carry the measured light, a separate gain for the
    room-light photos, the laser board checked before a laser comes on and confirmed off at the end, a stop when
    the camera does not take a setting, only lasers 1 to 4. Read here and run in its simulation mode (30 photos and
    a record, lasers confirmed off); not run by me on the rig.
  - *Code and files.* `experiments/e12_real_pilot/first_look.py` (about 2.5 minutes on one core), `summarise.py`;
    `results/e12/first_look.json`, `summary.json`, `figs/fig1_glow_profiles.png`. The photos, the rig's tables and
    its preview pictures are not in the repository.

- **2026-12-22, 18:49 CST. (aq) Plan for E13: is the changing speckle pattern the laser or the piece, and what
  does it measure?** Written before any of the comparisons below was run on a real photo
  (`experiments/e13_changing_pattern`).
  - *Why.* (ap) found that the two photos of a setting, 0.3 s apart, show the same speckle pattern on steel but not in
    a glow, and named the laser's wavelength moving after switch-on as the likely cause, untested. Nobody will be at
    the scanner for about a month, so the question has to be put to the photos that exist. It matters for two
    reasons. The pair product of E05 fails where the pattern changes. And if the cause is the wavelength, the change
    is a measurement: how fast a speckle pattern changes with wavelength tells how far the light has travelled inside
    the piece. That is an established method with a tunable laser (Webster, Webb and Weiner, J. Opt. Soc. Am. A 20,
    2003; Rojas et al., Eur. Phys. J. Special Topics 199, 167, 2011, on Teflon slabs). Here it would come free with a
    cheap laser that warms up.
  - *The test the capture contains by accident.* Each laser was switched on anew for every exposure: on, 0.4 s, photo
    1, about 0.3 s, photo 2, off; the same laser came on again 5 to 6 s later for the next exposure. So photos of one
    spot can be compared "within" one switch-on (0.3 s apart), at the "same delay" after two switch-ons (1 with 1,
    2 with 2), and "crossed" (1 with 2, 2 with 1). Same delay and crossed use the same four photos, the same pixels
    and the same two exposures; only the delay differs.
    - The laser warms up the same way every time: same delay is the most alike, above within, and crossed is not.
    - The piece moves or settles, or the laser comes on at a random wavelength: same delay and crossed are equally
      alike, and both less alike than within.
  - *Measure.* Correlation of (light / neighbourhood mean - 1) over the pixels where the neighbourhood mean at the
    longer exposure lies between light 2 and 5 of 16, 12 to 250 px from the centre; exposures 2 and 3, and 3 and 4
    (normal format). Divided by the square root of the product of the two within values, which takes out camera noise
    and the dark floor. Errors by leaving out one twelfth of the turn at a time.
  - *Seen before this entry.* (ap)'s tables: how alike the two photos of a setting are, per piece, and on the solid
    white block at three distances per laser. Of the photos below: light levels only. The estimator was run on
    synthetic photos (four worlds, the measured tone curve, 8 bits, noise): it returns the true ratios within 0.05
    and gives a difference of 0.00 (spread 0.02) when the delay does not matter (`results/e13/selftest.json`).
  - *Test 1, the main one: same delay against crossed.* On the solid white block (rigid; 2 poses, 3 lasers, 6 spots).
    - "Laser" if same delay is more alike than crossed on all 6 spots (1 chance in 64 if the delay does not matter)
      and the median of same delay / within is above 1.
    - "Piece, or a random laser" if the median of same delay / within is below 0.9, the median difference between
      same delay and crossed is under 0.05, and its signs are mixed.
    - Anything else: not settled. The other pieces are reported beside it. Steel is the control: all ratios near 1.
  - *Test 2: a laser that stays on.* Before the session the rig photographed the white table with each laser on for
    about 6 s without a break (the format test: 7 settings of 3 photos in the compressed format, one setting about
    every 0.5 s), and table and steel in a second series (one photo at each of five exposures, about 1 s apart). If
    the laser warms up, the change from one setting to the next gets smaller with time. Rule, format test: the mean
    change over the last three steps is less than half of that over the first three, on at least 2 of the 3 lasers,
    provided the first three steps change the pattern by more than 0.1. Whether the table glows at all is not known,
    so this test may say nothing.
  - *Test 3: does it measure the path of the light?* (a) Lasers 1 and 2 have the same colour. If the change belongs to
    the laser, the same one of the two changes more on every piece: at least 7 of the 8 captures of the four glowing
    pieces (hollow and solid block, two foams), at the same distances. (b) On the solid block: diffusion theory gives
    the brightness by distance and, with the absorption replaced by absorption + i times (2 pi n / wavelength^2) x
    (change of wavelength), the match by distance. Scattering, absorption and the share of glow are fitted to the
    brightness (12 to 130 px, the steel's spot as beam and lens), then ONE number per laser and pose, the change of
    wavelength in 0.3 s, to the match. Expected: the match is met within 0.1 rms, and the two poses agree within a
    factor of 1.5. Not blind: three points per laser of that curve are in (ap).
  - *Guess before the run.* Laser, 2 to 1. A diffusion estimate says that a shift of about 3 picometres is enough for
    light that travelled 15 mm in plastic; a red diode moves 100 to 200 picometres per degree, so a few hundredths of
    a degree in 0.3 s would do it. Heating of the plastic by the beam is some hundred times too weak at a few
    milliwatts (my estimate; the lasers' power was not measured).

- **2026-12-22, 19:11 CST. (ar) E13, tests 1 to 3 of (aq): the main test comes out "not settled" by its rule. The
  delay after switch-on clearly matters on the rigid blocks and never on steel, but the sign depends on the laser.
  And a correction to (ap): several of its "same pattern" numbers were too high.** (`results/e13`.)
  - *Correction to (ap).* Its speckle measure divided the light by a blurred copy of itself. Where a spot falls off
    steeply, what is left over is the slope of the spot, the same in both photos, and it counted as pattern. On
    synthetic photos with nothing in common that measure gives a match of 0.97 on a narrow spot (and 0.00 on a wide
    one); with the spot's radial profile divided out first it gives 0.00 on both (`recheck_e12.py`). Measured again
    in the same pixels, "same pattern" (old, new):
    - unchanged in what it says: steel 0.99 to 1.00, now 0.95 to 0.99; dark plastic red 0.98 to 1.00, now 0.95 to
      0.98; green leaf red 0.97 to 0.99, now 0.89 to 0.92; the white blocks and the white foam within 0.2
    - too high in (ap): under green, cardboard 0.76 to 0.77, now 0.58; dead leaf 0.56, now 0.22; green leaf 0.68,
      now 0.16; wood 0.81, now 0.58; dark plastic 0.80 to 0.89, now 0.31 to 0.37; paper 0.72 to 0.80, now 0.44 to
      0.53; pink foam 0.31 to 0.51, now 0.14 to 0.22; under red, dead leaf 0.85 to 0.87, now 0.60 to 0.66; paper
      0.85 to 0.93, now 0.37 to 0.83
    - the contrast K moves too: steel red 0.78 to 0.82, now 1.04 to 1.14, green 0.71 to 0.75, now 0.88 to 0.97.
      Both versions are biased on such narrow spots (synthetic: 0.83 and 0.81 for a true 0.71), so K on compact
      spots should not be used. K in the wide glows is good to 0.05.
    The sentence of (ap) that the pattern holds still on steel and changes in a glow stands. That it also holds still
    on dark plastic and wood is true for red light only.
  - *The zero of the new measure.* Photos of two different glowing pieces, laid on top of each other: match +0.01 in
    the median (5 to 95%: -0.09 to +0.13, 97 pairs). For steel and dark plastic +0.18: they share the shape of the
    beam and the lens's star. Numbers on compact spots are too high by up to that much.
  - *Test 1, same delay against crossed.* On the solid white block the difference is above zero on 3 of 6 spots,
    median -0.05; median of same delay / within 1.05. Neither rule is met: NOT SETTLED. What is behind it: the
    differences are not small. On the two rigid white blocks 19 of 24 comparisons differ from zero by more than 3
    errors, up to +0.57 (same delay 0.85, crossed 0.28) and down to -0.27; on steel 0 of 13, none above 0.01. The
    sign goes with the laser: laser 2 is negative on all 8 comparisons, laser 4 positive on 6 of 8, laser 1 on 5
    of 8. My rule assumed that a laser starts from the same point at every switch-on. If it starts a little further
    each time, because it is still warm, the crossed pair can be the closer one.
    - What it does exclude: a piece that settles or creeps one way. Such a change makes the difference negative, or
      at most +0.10 (a smooth drift of just the right size; computed for match = exp(-d^e), e up to 2). It is above
      +0.10 by more than 3 errors in 5 of the 24, on both blocks: the pattern went back.
    - On the foams the difference is small (5 of 20 above 3 errors) and photos 5 s apart are less alike than photos
      0.3 s apart (ratio 0.7): the foams also move.
  - *Test 2, the laser that stays on.* Rule not met: the change in the last three steps is 1.3, 0.51 and 1.9 times
    that of the first three (lasers 1, 2, 4; needed: under 0.5 on two). The tables of all pairs show why. Laser 2
    changes steadily and ever more slowly (0.80, 0.88, 0.87, 0.89, 0.93, 0.95 from one setting to the next). Laser 1
    stands nearly still, makes one jump between settings 4 and 5 (0.67), and stands nearly still again (0.95, 0.93).
    Laser 4 goes back and forth: setting 6 is closer to setting 3 (0.74) than 4 or 5 are (0.59, 0.43). Jumps and
    returns are what a laser does that hops between its modes; a table does not do that.
  - *Test 3a.* Laser 2 changes more than laser 1 at the same distances on 7 of the 8 captures of the glowing pieces:
    the rule (7 of 8) is met, barely. On the other pieces it is mixed.
  - *Test 3b, the diffusion law on the solid block: FAILS.* The theory code agrees with an independent random walk of
    150,000 photons (match 0.21 against 0.18 at 4 to 6 mm for 5 pm, 0.58 against 0.53 at 2 to 3 mm). But a uniform
    half-space does not describe the brightness of the solid block (off by 25 to 31%: a steep part, then a long flat
    tail), so scattering and absorption are not determined and the change of wavelength comes out anywhere between
    0.3 and 118 pm. "Solid" may mean walls with a sparse filling, as 3D prints often are; not checked. The hollow
    block and the foams, not planned: the law describes the hollow block's brightness within 5 to 12%, and there the
    two poses agree on the change of wavelength in 0.3 s (laser 1: 18 and 23 pm, laser 2: 18 and 19, laser 4: 3.2
    and 4.3); on the white foam too (3.8 and 3.9, 9.3 and 10.1, 0.8 and 0.6), but not with the hollow block. The size
    is that of a diode warming by a few hundredths to tenths of a degree. The numbers themselves are not to be used.
  - *What I think now.* The laser, with a start that moves, and jumps. That is a reading after the fact, so it gets
    its own test.
  - *Plan for test 4: is one hidden number per photo enough?* Written before any single crossed pair was looked at
    (only their averages, above). If the laser's wavelength is the cause, each photo has one number x, and the match
    of two photos at a given distance depends only on how far apart their numbers are. For each spot on the two
    white blocks (2 poses, 3 lasers, 12 spots): the 6 photos of the normal format, every pair at the same or
    neighbouring exposures (11 pairs), every ring in which both photos have a mean light between 0.35 and 5.
    -ln(match / a) = c(ring) x D(pair)^p, with a = the loss between two exposures (one number per step, 0.8 to 1),
    p between 0.5 and 2. Three versions of D: "free", one number for each of the 11 pairs; "line", D = |x_k - x_l|, 5
    numbers; "one way", the same with x never going back, 5 numbers, which is what a settling piece gives.
    - P1: the line is enough: its misfit is within 1.25 times that of "free" on at least 9 of the 12 spots.
    - P2: going back is needed: "one way" misses by at least 1.5 times as much as "line" on at least 6 of the 12.
    - P3: for laser 2, whose crossed pairs are the more alike ones, it is photo 2 of the earlier switch-on that goes
      with photo 1 of the later (the laser goes on where it stopped), not the other way round: at least 7 of 8.
    - If P1 fails, a single moving wavelength is not the explanation.
    - Test of the fit itself on synthetic patterns with known numbers first.

- **2026-12-22, 19:25 CST. (as) E13, test 4: the pattern goes on where it stopped. One hidden number per photo
  describes almost every match on the white blocks; the planned limit for that was too strict and is not met. And the
  plan for test 5, laser or piece.** (`one_number.py`, `results/e13/one_number*.json`.)
  - *The fit on photos with a known answer, before any real pair was fitted* (commit 44d35e1). It finds the true
    numbers. It also shows that P1's limit is badly chosen: of 72 synthetic sets that do have one number per photo,
    only 35 stay within 1.25 times the misfit of "free" (which has six numbers more and only about 34 values to
    fit). Of 24 sets with two numbers per photo, none does. P2's limit is good: 46 of 48 sets that go back pass it, 0
    of 24 that only drift.
  - *P1, the line is enough (needed: 9 of 12): NOT MET, 4 of 11* (one spot has too few usable pairs). Read against the
    self-test, one number per photo would give about 5 of 11 and two numbers 0 of 11. In absolute terms the line
    describes the matches, which run from 0 to 0.95, within 0.011 to 0.043 (rms) on ten of the eleven spots. The
    eleventh is laser 1 on the solid block, pose 2: 0.083.
  - *P2, going back is needed (needed: 6 of 12): MET, 7 of 11.*
  - *P3, laser 2 goes on where it stopped (needed: 7 of 8): MET, 8 of 8.* Photo 2 of one switch-on and photo 1 of the
    next, 5 to 6 s later, match by 0.74 to 0.88. Photos 1 and 1: 0.26 to 0.41, photos 2 and 2: 0.24 to 0.39, photo 1
    and the later photo 2: 0.02 to 0.30. So the pattern moves while the laser is on and stands still, or creeps
    back a little, while it is off. That is why two photos 0.3 s apart can be less alike than two photos 5 s apart.
  - *The course of laser 2 is the same everywhere.* Its six numbers as a share of the last one (photos 1 and 2 of
    exposures 2, 3, 4):

        hollow block, pose 1     0    0.32    0.37  0.76    0.68  1
        hollow block, pose 2     0    0.40    0.40  0.75    0.68  1
        solid block, pose 1      0    0.24    0.40  0.74    0.69  1
        solid block, pose 2      0    0.35    0.45  0.73    0.69  1

    Laser 1 has the same colour and hits the blocks only 65 to 80 pixels (2 to 3 mm) away. On the hollow block it does
    the same in pose 2 (0, 0.42, 0.40, 0.74, 0.68, 1), but in pose 1 it starts again at every switch-on (0, 0.82,
    0.42, 1.08, 0.34, 1). The laser changed there, not the block.
  - *What is left open.* A laser that warms up while it is on, and cools slowly while it is off, does all this. So
    could a piece that the light itself warms, or changes in some other way, where it falls. Against the piece: the
    two red lasers on one block (above), and laser 4's returns while it stays on (test 2). Neither was a planned test.
  - *Plan for test 5, laser or piece.* Seen before: how the change grows with distance on every spot. Not computed
    yet: what the two explanations predict.
    - A change of wavelength acts along the whole path of the light, so its effect grows with the length of the path,
      and with distance. A change of the piece by the light sits where the light is strong, within a millimetre or two
      of the beam. All light that comes out further away has crossed that zone in much the same way, so the effect
      should level off with distance.
    - Computed with a random walk of photons that scores both on the same paths. The change of the piece is taken in
      proportion to the absorbed light, spread by heat conduction (0.55 s, 0.08 mm2/s) or not spread. Media:
      scattering 0.6, 1, 1.6 and 3 per mm, absorption 0.003, 0.03 and 0.1 per mm, beam radius 0.5 mm.
    - Growth Q = the mean of -ln(match) over 150 to 250 px, divided by its mean over 70 to 110 px, with the size of
      the change set so that the match in the near zone is the measured one. Green laser, the only one that is
      bright enough out to 250 px (8 mm); the fitted c(ring) of the three green spots of test 4.
    - Rule: if the largest Q that a change of the piece reaches in any of these media is below the smallest measured
      Q, the piece is out. If it reaches the measured values, the piece stays in. The same number is given for the
      wavelength; if that does not reach the measured values either, neither picture is good enough.
    - And the power: how many milliwatts would have to enter the plastic to warm it enough, with the most favourable
      constants (2.5e-4 per degree for the optical path, 2.2e-3 J per mm3 and degree). Above 50 mW, warming is out.

- **2026-12-22, 19:30 CST. (at) E13, test 5 of (as): it is the laser. A change made by the light where it falls
  levels off with distance; the measured change keeps growing. The solid block fits a change of the wavelength, the
  hollow block grows faster than any thick block could.** (`laser_or_piece.py`, `results/e13/laser_or_piece.json`.)
  - 120,000 photons for each of the four scattering values; light out plus light absorbed = light in to 0.1% where the
    absorption is 0.03 or 0.1 per mm. The match for a change of 5 pm against the diffusion formula: 0.21 and 0.21,
    0.17 and 0.11, 0.12 and 0.09, 0.05 and 0.05 at 4 to 6 mm.
  - *Growth Q of -ln(match) from 70 to 110 px out to 150 to 250 px, green laser:*

        measured            hollow block, pose 1   6.88 +- 0.47
                            solid block, pose 1    2.23 +- 0.18
                            solid block, pose 2    2.38 +- 0.15
        change of the piece where the light is absorbed, all media     0.89 to 1.07
        the same with the heat of 20 s behind it                       0.89 to 1.28
        change of the wavelength, all media                            1.95 to 3.21

    The 20 s line was added after the first run, because earlier switch-ons can leave heat that has spread further.
  - *By the rule the piece is out*: its largest growth, 1.28, is below the smallest measured one, 2.23. The solid block
    lies inside the range of the wavelength in both poses. The hollow block lies outside both, so for that block a
    thick medium is not a good enough picture.
  - *The power does not decide it, and I had it wrong.* In (aq) I guessed that warming by the beam is some hundred
    times too weak. With the most favourable constants the plastic needs 8 mW if it absorbs 0.1 per mm, 14 to 60 mW at
    0.03 per mm and 100 mW or more at 0.003. The limit of the plan (50 mW) is not met for the darker media. What rules
    the piece out is the distance, not the power.
  - *What the whole of E13 says.* On rigid pieces the pattern changes while the laser is on and stands still while it
    is off (test 4); the course is the laser's, not the block's (laser 2 the same on four placements, laser 1
    different on the same block); laser 4 jumps and returns while it stays on (test 2); the change grows with
    distance as a change of the wavelength does and a change of the piece cannot (this test); and steel, where no
    light travels inside, shows none of it. The lasers' wavelength moves by a few picometres in the 0.3 s between two
    photos, and the glow is what makes that visible. The foams move as well; that part is theirs.
  - *Next, a check with nothing left to adjust: the hollow block as it is.* It is 19 mm high (session log), "the light
    went through the wall and filled the inside". Model: wall, air, wall; 19 mm in all. The thickness of the wall (0.8
    to 3.2 mm), its scattering and absorption are chosen by the BRIGHTNESS of the green spot alone (40 to 250 px).
    Then the growth Q is computed with the size of the change set in the near zone as before. Rule: the picture holds
    if the wavelength gives Q between 5.2 and 8.6 (measured 6.88, plus or minus a quarter) and a change of the piece
    does not. Seen so far: the brightness of the block and its Q. Not computed: anything for this geometry.

- **2026-12-22, 19:35 CST. (au) E13 closed: the hollow does not explain the hollow block's growth in full; what the
  answer means for the next capture.** (`hollow.py`, `results/e13/hollow.json`, figure `results/e13/figs`.)
  - *The hollow block as wall, air, wall (plan in (at)): RULE NOT MET.* Checks: with no hollow the walk gives the same
    light out and the same paths as the thick one (0.667 and 0.657, 19.1 and 17.6 mm at 0.01 per mm); without
    absorption all light leaves at the top or the bottom. 120 walls (5 thicknesses, 4 scattering, 6 absorption
    values), 60,000 photons each. The brightness is met best by a wall of 0.8 mm, scattering 1.5 and absorption 0.1
    per mm (off by 7%). It gives a growth of 3.4; the next two (off by 9 and 11%) 3.5 and 4.5; the largest of all
    walls 5.6. Measured: 6.9. A change of the piece gives 0.7 to 0.9 for the same three walls, 1.6 at most.
    So light that crosses the hollow does raise the growth, but this picture is not enough. Not in it: the side
    walls, light that comes back from the table, whatever is printed inside. Not followed up.
  - *For the ring brightness the moving pattern is no harm.* It is even useful: speckle averages out over photos only
    if it changes. More photos per setting are cheap and make the curve smoother.
  - *For the two-photo product of E05's analysis* it is a harm: not to be used inside a glow.
  - *As a signal of its own.* The change of the pattern with distance carries the length of the light's path, which
    the brightness does not. It needs a ruler for the change of the wavelength: a block of uniform white plastic of
    known thickness, photographed with the same lasers in the same rhythm. That laser 2 ran the same course on four
    placements (within 0.08 of the whole way after the first pair) says that such a ruler could work for it. Lasers
    1 and 4 jump, and would need to be watched with a second photo at the same time.
  - *A test for the rig that takes a minute and would settle what is left:* leave a laser on for five minutes with a
    card in the beam, take the card away and photograph every 0.3 s for 10 s. If the piece were changing, the pattern
    would move after the card is gone. I expect it to stand still for laser 2.

- **2026-12-22, 19:43 CST. (av) Plan for E14: what a fruit session can show with the camera as it was measured, and
  what can fool us.** Nobody will be at the scanner for about a month; this is the preparation for whoever goes next.
  - *Why oranges and apples.* The method exists in print. Lorente and co-workers (Postharvest Biology and Technology 86,
    424, 2013; Journal of Food Engineering 154, 76, 2015; abstracts read) put laser spots on oranges and read the
    brightness ring by ring: decaying and sound fruit are told apart at 80.4% with a 532 nm laser alone and at 96.1%
    with five lasers. Our laser 4 is 530 nm. Adamiak and co-workers (Sensors 12, 3215, 2012; read) film the
    speckle on apples for 4 s, with a 1 mW gas laser or an 8 mW diode of 635 nm, and take 1 minus the correlation of the
    first frame and the frame at 4 s as "activity"; it rises when the spots of bull's eye rot are hardly visible yet.
    Neither the warm-up of the laser nor a check on a dead object is mentioned there.
  - *Question 1, the leaf.* Seen already, so not a test: under green the green leaf has 11.6% of its light beyond 60 px
    (2 mm). E11's model of a sheet of 0.2 to 0.3 mm says that at most 7e-5 of the light can get that far inside the
    leaf (eight combinations of absorption 0.3 to 3 and scattering 8 to 15 per mm). So that glow is not the leaf's.
    Left are the lens and the white table under the leaf. To do: how much of it the lens can be, from the steel.
  - *Question 2, false activity.* E13 says that the lasers move the pattern on dead pieces. In the terms of the apple
    papers: how much "activity" do steel, plastic, wood, paper and foam show on this rig, 0.3 s apart, by laser and
    by distance? From the photos, with our measure and with the plain correlation those papers use.
  - *Question 3, fruit through this camera.* Simulated fruit flesh (E11's model), seen with the measured beam and lens
    (the steel's spot), the measured scale (29.5 px per mm), the camera's threshold, and the measured scatter from
    place to place (the pieces photographed in two poses). Red laser only: for green I have no values.
    - Against firm flesh (absorption 0.02, scattering 1.6 per mm): soft (scattering halved), bruised (scattering times
      0.68; the ratio of a published pair at 800 nm, 1.3 and 0.88, known to me from a search summary only), browned
      (absorption times 10), slightly browned (absorption times 2).
    - Fruits differ among themselves: absorption and scattering spread by 10, 20 or 30%; the share of light sent back
      by the skin's surface anywhere between 0.05 and 0.3.
    - A linear discriminant on the logarithm of the ring brightness (12 to 250 px), trained on 40 fruits, tested on
      2,000. A difference counts as visible at 90% or more with a spread of 20%, as not visible below 70%.
    - The same with the ring brightness of E12 cut at the threshold, to see whether the four exposures are enough.
  - *What it is for.* A plan for the session (which pieces, which settings, how many), and a number to hold the result
    against. Predictions from a model with textbook values are not results about fruit.

- **2026-12-22, 20:02 CST. (aw) E14: what a fruit session can show, and what can fool us. Results, and the rule for
  the session.** Code: `experiments/e14_fruit_session` (`false_activity.py` 6 s, `fruit_camera.py` 17 s). Numbers:
  `results/e14`.
  - *Question 1, the leaf.* The lens explains 1 to 2 of the 11.6% of green light beyond 2 mm (bare steel: 1.3 and
    1.7%). The leaf itself, by E11's sheet, less than 0.01%. What is left most likely went through the leaf, spread in
    the white table and came back: the table shows a wide glow of its own. Not tested; a leaf on black card would test
    it. E12's 16.5% for the green leaf is therefore no property of the leaf. Its README says so now.
  - *Question 2, false activity.* 1 minus the match of two photos 0.3 s apart. Steel 0.02 to 0.03. Solid white block,
    both red lasers: 0.31 to 0.34 at 0.5 to 1 mm, 0.64 to 0.66 at 1 to 2 mm, 0.92 to 0.93 at 3 to 5 mm. Hollow block
    0.38 to 0.40, 0.46 to 0.56, 0.75 to 0.81. Cardboard in red 0.03 to 0.11 at the same brightness, so it is not
    camera noise. Wood in red 0.05 to 0.15. With the plain correlation of a 3 x 2 mm window: 0.01 to 0.11 on the white
    blocks with the window on the spot, 0.06 to 0.49 beside it. So a dead block on this rig looks about as alive as
    anything can at 3 mm. Films need a laser that stays on, and a dead block that glows as the zero.
  - *Question 3, fruit through this camera (simulated, red).* Accuracy against firm flesh after 40 fruits, fruits
    differing by 10, 20, 30%: soft 100, 94, 86; bruised 94, 78, 72; slightly browned 99, 91, 83; browned 100, 100,
    100. By the rule of (av) (90% at 20%): soft, slightly browned and browned are visible, the bruise is in between.
    With the shape of the curve alone slightly browned drops to 85. The threshold of the camera costs about 1 point at
    most, so the four exposures are enough: firm flesh is seen in full out to 6.6 mm. Check: the light sent back is
    0.657 of the beam by the formula and 0.657 by adding up the picture.
  - *Added after the rule was judged, to plan the session (no rule stood for these):*
    - A sound place on the same fruit as the comparison: bruise 78 -> 86 (places on one fruit differ by 10%) or 96
      (5%); soft 97 to 100, slightly browned 96 to 99.
    - More fruits help little: bruise 74, 77, 80, 82, 82 with 10, 20, 40, 80, 160 fruits.
    - Before and after on the same places, one bruised and one left alone, with one number per place, Q = log(mean
      light 95 to 150 px from the beam / mean light 20 to 36 px): in 400 simulated sessions of 10 fruits the bruise (Q
      +0.29) is found in 96 to 100%, slightly browned (-0.33) in 96 to 100%, soft (+0.55) in all, nothing in 5 to 6%
      (two-sided t test at 5%; places put back within 10 or 5%). With 5 fruits the bruise in 63 to 84%.
    - Q on the real blocks of the pilot, two places each: solid block 0.04, 0.01, 0.09 apart (lasers 1, 2, 4), hollow
      block 0.01, 0.01, 0.12, foams 0.00 to 0.17.
  - ***The rule for the fruit session, fixed now, before any photo of a fruit*** (`docs/FRUIT_SESSION.md`): ten
    apples, two places each, photographed, one place bruised by a fall from 30 cm (a coin decides which), both
    photographed again an hour later. Score of an apple = change of Q at the bruised place minus change of Q at the
    other, mean of the two red lasers. Found = the ten scores differ from zero, two-sided t test, 5%. The session
    counts only if the white block repeats between its start and its end: total light within 5%, Q within 0.1. Green
    is reported and does not decide. Films count only between two films of the block that stand still (below 0.10 at 2
    to 3 mm to the end of the film).
  - *New tool, not yet used at the rig:* `capture/pattern_film.py`. One laser stays on, 41 photos in 10 s per piece,
    the white block in between; it says at once whether the laser is steady. `--card` runs the test that (au) asks
    for. Tested with a simulated camera: patterns that fade with known time constants come back within 0.08. On the
    real photo pairs its measure agrees with E13's within 0.02 on steel and the white blocks; in the dimmest rings
    (leaf and cardboard in green) the two take different pixels and are up to 0.2 apart. The board's firmware has no
    time limit for the small lasers, so one can stay on, and a program that is killed leaves it on (noted in the
    script).
  - *Limits.* The fruit is a model with textbook values under a skin that only reflects. One leaf of each kind.

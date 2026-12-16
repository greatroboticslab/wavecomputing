# Laser data in the lab

Inventory as of 2026-11-18. Counts come from the files at the commits named; where a source's own summary differs, both
numbers are given.

## 3DAI scanner

`greatroboticslab/3DAI`, commit 6556bec (2026-11-10). A scanner built to recognise materials. Lasers switched by an
ESP32 (channels 1 and 2 red 635 nm, 3 near-infrared 940 nm, 4 green 530 nm), an RGB camera, a Kinect (infrared and
depth) and a projector for fringe-projection height maps.

Each scan (one object, one pose) stores a lasers-off frame, one frame per laser, the Kinect infrared frame for each,
the laser transient array, a plain photo, Kinect depth, the fringe stack with the reconstructed height map, and
features per laser channel: scatter halo radii, speckle contrast, reflectance, and their infrared equivalents,
normalised by camera gain.

- On GitHub (`dataset/`): JPEG previews (longest side 800 px), `metadata.xlsx` (one row per image) and
  `laser_features.csv` (one row per scan and laser channel).
- Full-resolution frames and arrays stay on the scanner PC (`scanner_data/scans/`, MongoDB in Docker). A training
  bundle is exported with `python -m scanner_system.export_bundle out.zip --include-arrays`.
- `laser_features.csv`: 318 rows, 80 scans, 35 object labels (38 sample ids), 2 poses per object. Objects per material:
  plastic 16, metal 8, paper 3, cardboard 2, foam 2, fabric 1, fiberglass cloth press 1, stone 1, wood 1. The export's
  own README (2026-09-19) counts 38 objects, 87 scans and 1,155 images.

Known problems:
- The first three objects (cardboard piece 01, polished metal 01, white breadboard 01) have channel 4 flagged invalid
  (a loose wire, since fixed).
- The red lasers saturate the spot core on light objects (`saturated_core = 1`). Halo and speckle are measured outside
  the core and stay valid.
- Two labels may be wrong: "taped black metal" (labelled paper) and "taped breadboard" (labelled foam).
- The second camera's features (`cam_*`) are empty. `tail_slope` and `tail_efold_px` are missing for 58% of rows,
  `annulus_speckle` for 42%.
- The 3D height calibration still uses the July curve, because no flat reference object has passed the check yet.

## Robotic arm

`greatroboticslab/roboticsarmAI`, commit 96b76af (2026-11-11). A Dobot arm with the same 4-laser controller. YOLO
and RF-DETR models detect the object the laser points at.

- `dataset/`: 1,705 images (train 1,365, validation 340), 1280x720 (1,581) and 752x480 (124). They were taken on 11
  days between 2026-09-11 and 2026-10-21, and each file name starts with its date and time. Roboflow export:
  `mtsu-2h73y/laser-assisted-computer-vision`, version 4 (1,786 images, CC BY 4.0, generated 2026-10-22, exported to
  the repository 2026-10-24).
- 47 classes. Each class is one material part of one physical object, 33 objects in all, for example "ballpoint pen,
  plastic, red". Materials: metal, plastic, rubber, paper, cardboard, composite, foam, fabric, leather, silicone,
  stone, wood.
- The project's own audit (`stats_after_split/dataset_stats_report.txt`) found that 188 of the 340 validation images
  (55%) have a near-duplicate in training, and 56 of them look identical. The split was made at random by image, so
  the reported result (RF-DETR, mAP50 0.944 on the validation split) is likely higher than it would be on new photos.
- Objects per material (counted from the class names): plastic 15, metal 10, rubber 7, paper 2, foam 2, and one
  object each for leather, composite, plastic tape, silicone, fabric, stone, cardboard, composite plastic and wood.
  Several objects have parts of two materials (a wrench handle and head, for example). Material names are not always
  spelled the same way ("Metal" and "metal", "Foam" and "foam").
- `dataset/dataset_build_report.txt` lists objects whose classes do not match their label PDF.
- Total collected: about 3,700, according to the arm's author (20 November): the roughly 1,700 labelled images, whose
  labels he plans to update, and about 2,000 unlabelled ones. This agrees with Dr. Zhang's "more than 3,000" (17
  November). The counts checked are 1,705 in the repository and 1,786 in the public Roboflow export, whose version 4
  (22 October) is its latest (versions 1 to 3: 1,210, 1,443 and 1,609 images). `laser_labeler/` in that repo is an
  assisted labelling tool; `dataset/dataset_build_report.txt` proposes 21 renames from the AI answers in
  `pdf_for_labels/` (mostly spacing and colour text, a few materials), none applied.
- Update, commit e0bbf12 (2026-12-12): no new images in the repository, but the arm's software now has **laser
  passes**. A photo tour visits every saved arm position once per pass; a pass is the set of lasers that are on plus
  a manual exposure per camera; a pass with no laser is the lasers-off photo; a test button reports the share of
  saturated pixels; every photo records its pass, its lasers and the exposure asked for and reported. Read in the
  README and code, not tried. The README says the exposure setting is best effort and that many webcams ignore it.
  This is the capture the wave methods need (one fixed exposure, an unsaturated centre, a lasers-off frame from the
  same position), on a rig that exists.

## Other laser data (not used yet)

- SpectrometerLearner2 (2023-24): one CSV per measurement (wavelength sent, wavelength and intensity returned), 16
  subjects including strawberry leaf, labelled healthy or not.
- laserai, lasergui, laserLLM: laser displacement interferometry time series (nanometres) from a Moku:Go; the data is
  on the lab Google Drive.
- Irrigation-Laser-Yolo2, lasermoisturerecognition: camera images of a soil-moisture probe and soil, labelled by
  moisture level.
- The 4DAI data hub: see the next section.

## Data hub (4DAI)

`greatroboticslab/4DAI`, private, commit 6058ef2 (2026-12-14, an automated backup). 3DAI scans can be pushed to it
(integration added 2026-11-06). Its photos are never copied into this repository; numbers and code only.
`Server/images/<category>/<sample>/<photo>.jpg`, with one table per category (`Backup/bin_outside/<category>.parquet`:
sample id, date, the fields of the upload form).

- **Fruits:** 119 phone photos (408 by 544 pixels) of 28 samples, 27 of them in the table, 6 to 13 September 2026.
  A hand-held red laser pointer on the fruit, room light. Fields: fruit type, ripeness (13 ripe, 13 overripe, 1
  unripe), primary colour. One to three samples per type. Looked at in E09 (notebook (ah), (ai)).
- **Vegetable:** 99 phone photos of 41 samples, 19 June to 13 September 2026, each with a health score from 1 to 5.
  22 samples are single leaves (zucchini, squash, Boston lettuce, eggplant), 9 are whole vegetables (broccoli,
  cauliflower, sugar snap peas, potatoes, onion), 10 are radish plants. Same kind of laser pointer. Looked at in
  notebook (ao): on the leaves the spot is a small sharp dot, on the whole vegetables a wide glow; the health scores
  vary on the leaves and radishes, and 7 of the 9 whole vegetables have score 5.
- **Soil** (2,371 images) and **Weed** (80), and a few test uploads (plastic 20, cloth 1, testing 1). Not looked at.
- What both laser categories lack for a measurement: a fixed exposure (the phone sets its own, and the spot's centre
  is saturated on fruit), a photo of the same scene with the laser off, a scale, and more than a few samples per
  kind. No category shows healthy and diseased tissue of one kind under a laser.

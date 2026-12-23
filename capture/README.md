# Pilot capture for the wave methods (about 20 minutes at the scanner)

Why a new capture is needed. The scanner's laser frames are the Kinect's colour frames, and the Kinect cannot set its
exposure, so the laser spot's core is blown out in nearly every existing frame (3DAI's `SIDE_CAMERA.md`; lab notebook
(m), (n), (t)). Exporting the full-resolution files does not change that. The wave methods need a camera with manual
exposure, zoomed in on the spot. The scanner's lasers and relay board stay as they are.

What the capture has to answer. The existing files are at chance with every feature set, including the simulation's
own ring features (E06, lab notebook (z) to (ac)). In simulation the blown-out core alone costs little. What costs is
the room light, which fills half the camera's range in the existing frames (0.11 to 0.20 of accuracy), together with
a spot only 3 to 5 pixels in radius; and even with both in, the simulation does not fully reproduce the failure,
because real spots carry a glow the simulation does not have. So a good exposure may not be enough. The pilot is the
cheap test of that: about 20 minutes, 10 to 12 objects. That is too few to train anything; it shows whether the ring
measurements behave as the physics says (the two red lasers agree, the two poses agree, metal reads as surface
light) and whether the materials come out in a sensible order. Two things in the list below matter more than they
look: the room lights off, and the bare-metal reference, which measures the glow that belongs to the camera and the
beam so that it can be taken out.

What E08 added (lab notebook (ag)). In the existing frames the glow around the spots does not follow the surface's
pattern: it behaves like stray light made in the camera, the same for every material. From 1.5 beam radii outwards it
is most of what the rings hold. So the bare-metal reference is not optional: take it in every session, at the same
zoom and focus as the objects, and keep the lens clean and shaded from the room. With the three exposures the core of
the metal spot is not saturated, and its glow can be subtracted from every other spot.

[`wave_pilot_capture.py`](wave_pilot_capture.py) takes the frames. Since 22 December 2026 it is the copy that was
corrected at the rig during the first session; what changed and what that session taught is in the next section.

## The first session (22 December 2026)

The capture was taken at the scanner with its side camera: 20 captures of 11 pieces, 40 photos each (lab notebook
(ap), [`experiments/e12_real_pilot`](../experiments/e12_real_pilot)). The photos are private lab data and are not in
this repository. Read this section before the next session; the older text below is the plan as it was written
before the rig was seen.

What changed in `wave_pilot_capture.py` (it now needs [`laser_board.py`](laser_board.py) beside it):

1. Two real reads throw away old frames before each photo. Before, the first photo of a laser could still show the
   laser before it.
2. An exposure number below -100 means the camera's compressed format (-113 is the compressed format at -13), whose
   exposures are about 8 times shorter on the side camera.
3. With a measured light scale (`--scale`, written by `exposure_scale.py` and `laser_scale.py`) the number in the file
   names is log2 of the true light, and the measurement is copied into `capture.json`. The analysis takes 2 to the
   power of the difference of two numbers as the light ratio, so it reads these names unchanged.
4. `--lit-gain` sets a separate gain for the room-light photos.
5. The laser board is checked before a laser comes on and has to confirm at the end that all lasers are off
   (`lasers_off_confirmed` in `capture.json`).
6. The run stops if the camera does not take an exposure, gain or format, or if a laser does not confirm that it is
   off.
7. Only lasers 1 to 4 can be named.
8. `check` takes a list of exposures (`--steps`).

Helper scripts written at the rig, as they were used there (their folders are those of the scanner PC):

| Script | What it does |
|---|---|
| [`laser_board.py`](laser_board.py) | opens the relay board with the scanner's driver, checks it, switches everything off and reads the state back |
| [`exposure_scale.py`](exposure_scale.py), [`laser_scale.py`](laser_scale.py) | measure the true light of each exposure number and the camera's tone curve (room light, then the laser photos) |
| [`iris_gauge.py`](iris_gauge.py) | measures the f-number of an aperture ring that has no numbers |
| [`aim_preview.py`](aim_preview.py) | live picture with the spot measured, for aiming, zooming and focusing |
| [`check_window.py`](check_window.py), [`format_window.py`](format_window.py) | find the exposures; test the compressed format as the short exposure |
| [`session_window.py`](session_window.py) | the session in one window: asks for each object, takes both poses, checks every photo |
| [`watch_board.py`](watch_board.py) | waits for the board's USB cable to be plugged in again and asks its state |

New since then, and **not yet used at the rig**: [`pattern_film.py`](pattern_film.py) films the speckle pattern with one laser
that stays on, with a dead white block as the check (E13, E14). Tested with a simulated camera; its measure was compared
with E13's on the real photo pairs. The plan for the next session is [docs/FRUIT_SESSION.md](../docs/FRUIT_SESSION.md).

What the session taught:

- **The side camera's exposure numbers are not a doubling scale** (-6 is darker than -7). Measure the scale first.
  The bracket used was `--exposures=-113,-13,-7,0` at gain 16 (the lowest): light 0.12, 1, 5.9 and 40. Four
  exposures instead of three, because the steps are uneven.
- **The camera returns exactly zero below a threshold** (about 1% of its range). A dim spot hides light there: on the
  steel up to a quarter of the spot's light, on a green leaf under red as much as the photo shows. So the steel
  reference did not measure the lens's own glow, it only bounded it. Next time give the steel (and any dark piece)
  more light in the picture than the bright pieces need, until its rings out to 5 mm are above the threshold. Exposure 0
  is the longest on the measured scale, so take one more capture with `--gain 128 --exposures=0`.
- **Laser 4 (green) gives the brightest spot** and clipped at the shortest exposure in four captures. A grey filter,
  or one more short exposure for that laser.
- **The camera was bumped after the tenth capture and the aperture ring moved** (about f/15 to about f/27), which
  split the session into two groups that cannot be compared. Tape the ring and the zoom.
- **Pieces higher than about 10 mm were out of focus.** Bring every surface to the same height.
- **In a glow the speckle pattern changes between the two photos of a setting** (0.3 s apart), on steel it does not.
  The cause is the laser, not the piece: its wavelength moves by a few picometres while it is on
  ([E13](../experiments/e13_changing_pattern)). For the brightness this is welcome, because a pattern that changes
  averages out: take more photos per setting (`--frames 6` or more). To read the pattern itself, put a block of
  uniform white plastic of known thickness into every series. A test that is still missing: laser on for five minutes
  behind a card, take the card away, film for 10 s (`pattern_film.py film --card`).
- **A leaf on the white table glows with the table's light.** Under green, 11.6% of the leaf's light lies more than 2 mm out,
  and a leaf cannot carry it that far ([E14](../experiments/e14_fruit_session)). Tape leaves flat on black card.
- Lasers 2 and 4 were re-aimed by hand to meet laser 1. The scanner's next ordinary scan sees their dots in new
  places.
- No fruit was taken. A healthy and a changed place on each fruit is the capture the crop direction needs.

## What you need

- A camera Windows sees as a video device with **manual exposure** (the side camera of `SIDE_CAMERA.md`, or any USB
  camera whose exposure can be fixed). A zoom or macro lens helps a lot.
- The scanner PC (it has the laser relay board on COM3 and the Kinect interpreter `C:\KinectEnv\Scripts\python.exe`).
- Room lights off, projector off or showing black.

## Setting the camera (once)

1. **Zoom in** until the laser spot is at least 40 pixels across in the frame. Focus on the surface.
2. **Close the aperture** (larger f-number) if the lens has one: a speckle grain should cover 2 pixels or more. On the
   sensor a grain is about 2.4 x wavelength x f-number, so f/8 gives about 12 micrometres at 635 nm.
3. Lowest gain; automatic exposure, white balance, focus, sharpening and noise reduction off if the camera allows.
4. Fix the camera in place. Write down the zoom setting, the f-number and the distance to the object (goes in `--lens`).

## Commands (on the scanner PC)

Copy `wave_pilot_capture.py` and `laser_board.py` to the scanner PC (download them from this repository; any folder
will do, both in the same one). It finds the scanner's laser driver in `C:\Users\Robotics_Lab\3DAI\3DAI`; pass
`--repo` if the 3DAI folder is elsewhere, and `--port` if the relay board is not on COM3.

```bat
C:\KinectEnv\Scripts\python.exe wave_pilot_capture.py list
C:\KinectEnv\Scripts\python.exe wave_pilot_capture.py check --cam 1 --channel 1 --out D:\wave_pilot\check
C:\KinectEnv\Scripts\python.exe wave_pilot_capture.py capture --cam 1 --exposures=-11,-8,-5 --lit --out D:\wave_pilot ^
    --object "white delrin 01" --material plastic --pose 1 --lens "zoom max, f/8, 30 cm"
```

- `list` shows the camera indexes. `check` switches one laser on, steps through exposures and prints how many pixels
  clip at each; it ends with the bracket to use, for example `--exposures=-12,-9,-6`. Use that bracket for every object.
- `capture` takes, for each exposure, two frames with the lasers off and two frames under each laser (24 PNG files
  with three exposures, 32 with the four used at the rig, and a `capture.json`), then switches all lasers off. It
  warns if the shortest exposure still clips.
- With `--lit` it then asks you to switch the room light on and takes two more frames per exposure of the surface
  without lasers.
  The analysis divides the surface's print, grain or labels out with them. Use it for every object; switch the light
  off again afterwards.
- If the camera ignores exposure commands, set the exposure on the camera itself and run `capture` three times with
  `--exposures=none`, once per setting, shortest first.

## Objects for the pilot (10 to 12, two poses each)

- One piece of **bare metal** with a matte finish (the reference: surface light only).
- One **white plastic that glows** around the spot (white Delrin/acetal, nylon or a milk-jug plastic).
- Wood, cardboard, paper, foam, a painted or taped metal, a glossy plastic, a matte dark plastic, a leaf if at hand.
- Name them as in the scanner (`cardboard box 01`), same material words.

## Afterwards

Copy `D:\wave_pilot` off the scanner PC (any way: USB stick, the lab share). The analysis reads the folders as they
are ([`experiments/e05_synthetic_pilot/analyze_pilot.py`](../experiments/e05_synthetic_pilot/analyze_pilot.py)): it
finds the camera's tone curve from the exposure bracket, merges the three exposures, divides the print out, and gives
the speckle contrast and the brightness ring by ring, as M against the bare-metal reference:

```bash
python -P experiments/e05_synthetic_pilot/analyze_pilot.py D:/wave_pilot --out results/pilot --reference "bare metal 01"
```

It was written for simulated captures in this file layout (E05). At the rig it ran on the real folders unchanged,
once per aperture group. The first look at the real photos is E12's own script
([`experiments/e12_real_pilot`](../experiments/e12_real_pilot)), for two reasons found there: the analysis multiplies
the two photos of a setting to remove camera noise, which reads too low where the pattern changes between them, and
it does not count the light a dim spot hides below the camera's threshold. The checks (two red lasers agree, two
poses agree, does not follow the look) and the surface-plus-subsurface fit come on top of its ring table.
Optional while there: the export of the old scans for their fringe stacks,
`python -m scanner_system.export_bundle out.zip --include-arrays`.

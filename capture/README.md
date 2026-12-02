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

[`wave_pilot_capture.py`](wave_pilot_capture.py) takes the frames. It has been tested with a simulated camera and relay
board only, not yet on the rig.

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

Copy `wave_pilot_capture.py` to the scanner PC (download it from this repository; any folder will do). It finds the
scanner's laser driver in `C:\Users\Robotics_Lab\3DAI\3DAI`; pass `--repo` if the 3DAI folder is elsewhere, and
`--port` if the relay board is not on COM3.

```bat
C:\KinectEnv\Scripts\python.exe wave_pilot_capture.py list
C:\KinectEnv\Scripts\python.exe wave_pilot_capture.py check --cam 1 --channel 1 --out D:\wave_pilot\check
C:\KinectEnv\Scripts\python.exe wave_pilot_capture.py capture --cam 1 --exposures=-11,-8,-5 --lit --out D:\wave_pilot ^
    --object "white delrin 01" --material plastic --pose 1 --lens "zoom max, f/8, 30 cm"
```

- `list` shows the camera indexes. `check` switches one laser on, steps through exposures and prints how many pixels
  clip at each; it ends with the bracket to use, for example `--exposures=-12,-9,-6`. Use that bracket for every object.
- `capture` takes, for each of the three exposures, two frames with the lasers off and two frames under each laser
  (24 PNG files and a `capture.json`), then switches all lasers off. It warns if the shortest exposure still clips.
- With `--lit` it then asks you to switch the room light on and takes six more frames of the surface without lasers.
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

It has been run on simulated captures in this file layout (E05), not yet on real frames. The checks (two red lasers
agree, two poses agree, does not follow the look) and the surface-plus-subsurface fit come on top of its ring table.
Optional while there: the export of the old scans for their fringe stacks,
`python -m scanner_system.export_bundle out.zip --include-arrays`.

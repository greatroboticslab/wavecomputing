# The fruit session: what to do at the scanner

Plan of 22 December 2026, for whoever goes next. It takes a little under three hours and ten apples. Why it looks like
this: [E14](../experiments/e14_fruit_session). How the rig behaves: [capture/README.md](../capture/README.md).

**The question.** Does the laser spot on an apple change when the flesh under the skin is bruised, by more than it
changes for no reason?

**The idea.** Every apple is its own control. Two places are marked on each apple. Both are photographed, one is bruised, both
are photographed again an hour later. What the untouched place does is the noise.

## Bring

- 10 apples of one sort with light skin (Golden Delicious or Granny Smith), at room temperature, no wax if there is a choice
- the solid white 3D-printed block and the bare steel from the first session
- black card, tape, a waterproof pen, a ruler, a knife, a plate
- boards or books to stack, so that every surface comes to the same height

## Set up once (30 minutes)

1. Choose one height for all surfaces (the top of an apple in a ring or bowl) and bring the block and the steel to it with the
   stack. Focus there. In the first session pieces 1 cm too high were out of focus.
2. **Tape the zoom ring, the focus ring and the aperture ring.** Last time a bump changed the aperture and split the session.
3. Aim the three lasers at one point of the block at that height. Photograph the ruler there.
4. Room dark. Copy `wave_pilot_capture.py`, `laser_board.py` and `pattern_film.py` from [capture](../capture) into the folder
   on the scanner PC.

## The photos

One command per place, about a minute and a half each:

```bat
C:\KinectEnv\Scripts\python.exe wave_pilot_capture.py capture --cam 1 --cam-size 1280x800 --gain 16 ^
    --exposures=-113,-13,-7,0 --frames 6 --lit --out C:\wave_pilot --material fruit ^
    --object "apple 01 A" --pose 1 --lens "taped, f/.., .. cm"
```

`--pose 1` means before, `--pose 2` after. Put `--lit` only on the first capture of a place.

| Step | What | Captures |
|---|---|---|
| 1 | Steel, then the block. Steel once more with `--gain 128 --exposures=0 --pose 2`, so that its dim rings are seen | 3 |
| 2 | Each apple: mark two places on opposite sides at the widest part, with a pen dot 1 cm **beside** each. Photograph both | 20 |
| 3 | Right after its two captures, bruise one of the two: hold the apple with that place down, 30 cm above a hard table, let go, catch it after the first bounce. Write down which place and the time. Then the next apple | |
| 4 | Films (below) until the first bruise is an hour old | |
| 5 | Photograph both places of every apple again, in the same order, so that every bruise is about an hour old | 20 |
| 6 | The block and the steel again | 2 |
| 7 | Cut every apple through both places. Photograph the cut with the ruler, room light on. Note the depth and width of the bruise | |

A coin decides which of the two places is bruised, after both were photographed, so that nobody picks the better-looking one.
Call the places A and B on the apple and in the file names, and keep a list of which one was bruised.

## The films

```bat
C:\KinectEnv\Scripts\python.exe pattern_film.py film --channel 2 --exposure=0 --out C:\wave_pilot\films --lens "taped, f/.., .. cm"
```

One red laser stays on and the program asks for one piece after the other: block, apple 01 A, apple 01 B, apple 02 A, and so on, the
block again after every second apple. **Card in the beam before you reach in.** The program says after each film of the block
whether the laser is steady. If it is not, the films in between do not count. This script has only been tested with a simulated
camera. If it fails, skip the films; the photos matter more.

Optional, and it would close a question that is still open: start the series with `--card`. Lay a card over the block once the laser
is on, and take it away when the program says so. If the block's pattern stands still from the first photo, the light does not
change the block.

## What decides

Written down before there is any photo of a fruit.

- **The number.** Q = log(mean light 3.2 to 5.1 mm from the beam / mean light 0.7 to 1.2 mm), the mean of the two red lasers.
  Up means that the light spreads further (softer, less scattering). Down means that it is swallowed on the way (browner).
- **The score of an apple.** (Q after - Q before) at the bruised place minus the same at the other place.
- **Found** if the ten scores differ from zero in a two-sided t test at 5%. In the simulation ten apples find even the bruise,
  the hardest case, in 96 to 100% of the sessions, and find something that is not there in 5%. So "not found" means that the
  bruise changes the spot less than the model says.
- **The session counts** only if the block repeats: total light within 5% and Q within 0.1 between step 1 and step 6. In the first
  session two places on the same block differed by 0.01 to 0.12.
- The green laser gets the same score. It is reported and does not decide, because there is no prediction for it.
- The films count between two films of the block that stand still. An apple's pattern should then change by itself, and the
  question is whether the bruised place differs from the other.

## If there is less time

Five apples, no films: an hour and a half of work with a break of 40 minutes in the middle. The simulation then finds a bruise
in 63 to 84% of the sessions. Do not save on the second photos of the untouched place: without them there is no control.

## If a leaf is photographed

Tape it flat on **black card**. On the white table most of the green light around the spot came back from the table and not from
the leaf.

## Afterwards

Copy `C:\wave_pilot` off the scanner PC. The photos are lab data and do not go into this public repository.

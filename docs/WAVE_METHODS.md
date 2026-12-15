# Wave methods: what the laser reflection says about the material

Dr. Zhang's aim (Discord, 20 November 2026) is a method that generalizes regardless of how the data look, by looking
inside the laser reflection and extracting the nature of the wave information. He asked for very innovative methods
for **1** (speckle), **2** (a scattering model fit) and **4** (wave computing); **3** (polarization) needs a device,
which his team will build. This page proposes them, says which parts are new against the literature (search of 20
November 2026), and what the files we have already allow ([E03](../experiments/e03_wave_methods), lab notebook
entries (m) and (n)).

## What a photo of a laser spot mixes

1. **The material's physics**, which is what we want: how deep and how far light travels inside before it comes back,
   whether it comes back with its polarization and coherence, and how both change with wavelength.
2. **How the object looks:** colour, print, brightness, shape and pose.
3. **The rig:** the laser beam, the lens, exposure, clipping, JPEG.

Each method below measures 1 in a way meant to cancel 2 and 3, and each is checked the same way:

- the scanner's two red lasers (same wavelength, different beams, different points) must give the same value: the rig
  cancels;
- an object's two poses must give the same value: the shape cancels;
- within a material, the value must not follow the object's visible brightness and colour: the looks cancel;
- and it must name the material of objects never seen in training.

## 1. Speckle

### 1A. Speckle degrees of freedom, ring by ring (new as far as we found)

Laser light coming back from a rough surface is speckle. If the light keeps one polarization and its path lengths
differ by less than the laser's coherence length, the speckle intensity follows an exponential law, with contrast
K = 1. Light that wanders inside a material loses both. Its two polarizations make two independent speckle patterns,
and paths longer than the coherence length add more. The sum of M independent patterns has K² = 1/M, so M works as a
polarization and path-length meter that needs no polarizer. M is about 1 for light returned at the surface (bare
metal) and 2 or more for light returned from inside (plastic, paper, foam).

What is new is how M is read:

- **As a profile M(r)** outward from where the beam enters. Near the entry point the light is mostly scattered once;
  farther out it has travelled longer, so M rises. How fast it rises says how far light goes before it loses its
  polarization and coherence.
- **Camera noise removed** by multiplying two frames of the same laser: their noise is independent, their speckle is the
  same.
- **Surface texture removed** with the lasers-off frame. Print and grain are in both frames, speckle only in the laser
  frame: K_s² = (1 + K_laser²) / (1 + K_texture²) − 1.
- **The camera cancels** in the ratio M(r)/M(r₀), or against a bare-metal reference, because blurring of speckle by the
  camera multiplies every M by the same factor.

Statistics of speckle images (contrast, skewness, moments of the power spectrum) have been used to tell materials
apart, mostly two at a time and with the same pieces in training and test [1]; two patents use speckle statistics of
a reflected spot as material features [2, 3]; and the depolarization of speckle in turbid media is known physics [4]. We found no use of the radial
profile.

M gives part of what the polarizer of method 3 would give, without the device. Once the polarizer exists, M measured
co-polarized and cross-polarized separates depolarization from path-length spread.

E04 (simulation, lab notebook (r) and (s)) put a formula and numbers on this. The contrast of a frame is the overlap of
the returned light's path lengths and polarization, weighted by the laser's coherence (formula F1 in the
[weekly note of 22 November](weekly_notes/2026-11-22/weekly_note.tex)). With a single-frequency laser M only moves
between 1 and 2, the polarization part. With a multimode diode it reaches about 18 for the spectrum assumed there and
depends on the material's transport length and on the share of surface light, already at the spot's centre: the
diode's short coherence length is what makes M read path length. The diode's spectrum then has to be measured once per
laser, on bare metal and one known diffuser, and kept stable.

### 1B. Speckle size in a defocused frame, a ruler for the glow under the surface (known physics)

Defocus the camera, or record with a bare sensor. The speckle grain size is then about λz/D, where D is the diameter
of the patch the light leaves from: the beam alone on metal, the beam plus the glow under the surface on foam or
plastic. By the van Cittert-Zernike theorem the speckle's autocorrelation is the squared Fourier transform of the
glowing patch. So the glow is measured from the grain size, below the camera's resolution and without regard to
colour. The physics is known [5]. A patent uses grain-size criteria to tell skin from latex and silicone [6], and a 2025
study found that the simple exit-spot model underpredicts the change [7], so this needs calibration on known samples.

### 1C. Wavelength steps: the speckle computes a Fourier transform of path length (known physics)

Tune a diode laser's wavelength in small steps (a DFB laser moves about 0.1 nm per kelvin) and correlate the speckle
frames. The correlation against the wavelength step is the Fourier transform of the distribution of path lengths
inside the material. For path spreads of 1 µm, 1 mm and 1 cm (metal, plastic, white foam) the speckle decorrelates
after steps of about 60 nm, 0.06 nm and 0.006 nm. A small patch of pixels gives the transport length in absolute units,
with no imaging of the halo. This has been shown as a way to image the transport mean free path [8] and is listed in a
patent as a material feature [9]. It needs one temperature-controlled laser.

## 2. Scattering model fit

### 2A. Surface light and subsurface light, measured in beam widths (the calibration and censoring are new as far as we found)

Each spot is fitted as light returned at the surface plus light that travelled under it:

    D(r) = A · beam(r) + B · (beam ∗ R_d)(r) + c

R_d is the normalized diffusion profile of Christensen and Burley [10], a one-parameter fit to Monte Carlo light
transport. A is the surface light, B the subsurface light, d how far it travels; c takes up a flat offset. Three
choices make the fit independent of the rig and of the looks:

- **Label-free beam calibration.** Each laser's beam is measured from the rig's own data, as its narrowest spots (no
  spot can be narrower than the beam). No labels and no reference target are needed.
- **Lengths in beam widths.** A length measured against the beam is free of the camera's pixel scale. The beam widens
  with distance, so a length in beam widths still depends on the working distance; but the robotic arm uses the same
  laser board as the scanner, so one measurement of the beam's width against distance turns these lengths into
  millimetres on either rig. A length in pixels has no such anchor.
- **Clipped pixels censored.** A clipped pixel only says "at least this bright", and the fit treats it that way instead
  of reading the clip level as a value.

The spot's brightness and colour are never features. Given enough resolution near the beam, the fit also separates
absorption (colour, i.e. the looks) from reduced scattering (the material's microstructure), and a classifier on the
scattering part alone would be colour-blind by construction.

Fitting the halo around a spot to name materials is the closest published work: 58.8% on 25 classes of white
materials, tested on objects scanned on another day, with a lamp behind a pinhole rather than a laser [11]; and laser
dots from a depth camera [12]. A patent determines a material property, such as skin, from the beam profile of the
reflected spot [3]. The label-free calibration, the censoring and the beam-width units are not in them.

### 2B. Halo elongation beyond the beam's footprint (known for wood only)

Fibres carry light along themselves. A laser spot on wood stretches along the grain (the tracheid effect, used in
sawmills to find knots and fibre direction [13]), and paper does the same along its fibres [14]. Tilt stretches a spot
too, but it stretches the beam's footprint and the halo alike, while fibres stretch only the halo. So the halo's
elongation in excess of the core's is a fibre detector for wood, paper, cardboard, fabric and fibre composites that does
not depend on the pose. We found no use of it to recognise materials.

### 2C. The scanner's projector as a scattering meter (known physics)

The 3DAI scanner already projects fringes for its height map. Light that enters at a bright fringe and leaves in a
dark one washes the fringes out, and finer fringes wash out more. Fringe contrast against fringe frequency is the
material's spatial frequency response (spatial frequency domain imaging), and two frequencies separate absorption
from scattering at every pixel of the object: thousands of measurements per object instead of one spot. In 3D scanning
this washout is a known nuisance [15, 16]; a 2026 preprint learns subsurface scattering from a 3D scanner's phase-shift
images and tests on five objects [17]. We found no use of it to recognise materials. It needs the fringe stacks the
scanner already saves, at two or more fringe frequencies.

## 4. Wave computing

### 4A. The object is the reservoir (nothing close found)

In optical reservoir computing a fixed scattering medium transforms the input light and only a linear readout is
trained [18, 19]. Here the medium is the object being recognised. The inputs are ours to control: the four lasers,
small steps of the beam, small steps of wavelength. The outputs are camera frames. What matters is what the readout is
trained on. The object's transmission matrix is different at every point of every object, but its statistics are set
by the material (random matrix theory). The correlation between the outputs for two inputs (two beam positions, two
wavelengths, two lasers) depends on those statistics and not on the particular point. So the readout is trained on
input-to-input correlations, the medium's kernel, which the optics computes. A digital readout on raw speckle exists
[1], and so does sending light from a sample into a separate photonic reservoir (patent [20]); we found none where the
sample itself is the reservoir.

### 4B. Speckle that stays, speckle that moves (new as far as we found; corrected 22 November 2026)

Move or tilt the beam a little and compare speckle frames. The correlation between the two frames at an image point is
set by where the light that ends at that point entered the material. For light reflected at the surface that region is
only the lens's own blur; for light from inside it is the blur plus the distance the light travelled sideways. If the
beam's wavefront is curved (the beam diverges from, or converges to, a point at distance R_c), a step d puts a phase
ramp across those entry points, the same as tilting the beam by d/R_c, and the correlation against the step is the
squared Fourier transform of the sideways travel (formula F4 of the weekly note). Surface speckle stays; speckle from
inside changes, the sooner the farther light travels sideways. In E04's simulation (R_c = 300 mm, beam radius 1 mm) a
step of 0.1 mm leaves bare metal at a correlation of 0.89 and takes materials with transport lengths of 0.2 and 0.8 mm
to 0.46 and 0.39.

**Correction.** This section used to say that moving any beam by a fraction of a millimetre would do. With a collimated
beam (flat wavefront) it does not: the correlation stays above 0.9 for steps up to 0.3 beam radii whatever the
material, and surface and volume light differ by at most 0.04 (lab notebook (s)). Either the beam diverges, or the step
is about as large as the beam. The camera must not move with the beam.

Speckle correlations under small tilts have been used to measure the scattering phase function [21], and a patent lists
correlations across illumination angles as a material feature [9]. We found no use of the stay-or-move test.

### 4C. A diffuser in front of the camera (a cheap physical reservoir)

A piece of tape or ground glass in front of the lens turns the camera into an optical random projector of the light
coming back from the spot [18]. A plain camera records intensity only; the diffuser mixes the light field before the
camera squares it, so its frames carry coherence and phase information a plain photo loses. The readout stays linear.

## What the files we have allow (E03)

The 3DAI files on GitHub are 800 px JPEG previews of one frame per laser, and the spot core is clipped in nearly all of
them. E03 tried what they allow: 2A and 2B in full, 1A with one frame (exploratory), and 4A as a digital stand-in (a
random projection of the spot, read out linearly, which computes nothing the camera image does not already hold). The
plan is entry (m) of the lab notebook, the results entry (n) and [results/e03/report.md](../results/e03/report.md).

Outcome: on these files the methods could not be tested.
- **Method 2's subsurface length** disagrees between the scanner's two red lasers (ICC −0.05). It orders the
  materials against the physics, with foam shortest and metal longest, and it names materials at chance (0.14, against
  0.18 for shuffled labels).
- **The digital reservoir** adds nothing over the pixels themselves.
- **The speckle M read on the previews** agrees between the two lasers (0.53) and between poses, and does not follow
  the object's look, but carries no material signal there.
- **In simulation,** the same speckle estimator separates M = 1, 2 and 4 perfectly on raw frames and loses most of it
  once frames are downscaled and stored as JPEG.

The checks of agreement and look are what carries over: on new captures a feature has to pass them before its accuracy
counts.

## What the simulation shows (E04)

E04 has no real data. It derives what the speckle contrast of a frame and the speckle correlation between frames equal
in terms of the light's paths inside the material, and checks the formulas at three levels: the wave equation solved
exactly for 3,198 scatterers, a Monte Carlo that follows paths with their length and polarization, and camera frames
generated from it ([experiments/e04_wave_sim](../experiments/e04_wave_sim), lab notebook (r) and (s), write-up in
[weekly_notes/2026-11-22](weekly_notes/2026-11-22)).

- A camera records only brightness, but the variance of speckle and the correlation between two speckle frames are
  squared correlations of the light field. The exact wave solution agrees with the path formulas within 0.06 in
  correlation, with nothing fitted.
- Stepping the wavelength gives the squared Fourier transform of the path lengths (1C); moving a diverging beam gives
  the squared Fourier transform of the sideways travel (4B); one frame under a laser of short coherence length gives M
  (1A). These three are the kernel that the object, taken as the reservoir of 4A, computes.
- The simulated frames follow the formulas (contrast within 16% in every scored ring, correlations within 0.016 rms).
  Four of seven predictions were missed in part, each narrowly; entry (s) lists them.
- The materials there are made-up parameter sets. Nothing in E04 says how well real materials are told apart.

## What the synthetic pilot shows (E05)

E05 is simulation only as well. E04's simulator makes 240 objects of six made-up material classes, each with its own
looks (brightness, stray light, a surface print), records them the way the pilot capture would and under worse camera
settings, and runs every setting through the analysis written for the real pilot
([experiments/e05_synthetic_pilot](../experiments/e05_synthetic_pilot), lab notebook (v), (w), (x), (y)). A test
object's transport length and absorption were never in training.

- The analysis recovers the known answer: the speckle contrast per ring within 6% in the median, the brightness
  profile within 3%.
- From the ring profile and the ring speckle a linear readout names the class of 80% of the objects (chance 17%) and
  boosted trees 93%. Trained only on bright objects without print, the linear readout still names 72% of the dim or
  printed ones. With 30 objects instead of 240 it drops to 57%, so a pilot of 10 to 12 objects can check the physics
  but cannot train a readout.
- What the camera needs: a beam radius of 5 pixels or more (47% at 2.5 pixels). One frame instead of two, JPEG, or a
  single exposure cost 0.05 or less. A core clipped out to one beam radius costs about 0.01, and one clipped as far as
  the scanner's (up to 2.5 beam radii) 0.05 for the linear readout and 0.19 for the trees.
- Frames made like the scanner's (one frame, JPEG, a speckle grain of one pixel, the core clipped that far) at beam
  radii of 5 and 10 pixels still give 61 to 66%, and about 50% with 30 objects, while the existing files are at chance
  ((n), (u)). Entry (x) concluded from this that the camera limits do not explain why the existing files fail. That
  conclusion was drawn at beam sizes twice too large and without room light; see the next section.
- A single-frequency laser and a multimode diode end within about 0.05 of each other once the profile is used. That a
  multimode diode is the better choice for the speckle method is not supported as a general rule.
- An error was found and corrected on the way: the analysis put the centre of a heavily clipped spot on its rim
  ((x)). Captures with an exposure bracket were not affected.

## What the existing frames show under the same analysis (E06)

E06 put the scanner's frames through the analysis and the readout of the simulation
([experiments/e06_pilot_analysis_3dai](../experiments/e06_pilot_analysis_3dai), lab notebook (z) to (ac)).

- With the simulation's own ring features the 31 real objects stay at chance (0.14, 0.21 and 0.10 against 0.20; a
  simulated set of the same size and shape gives about 0.5). E03's choice of features was not the reason it failed.
- Without any label, the real frames do not look like the simulated ones:
  - the beam is about 3.3 pixels in radius for the first red laser and at most 5 for the second, half of what E03's
    label-free rule gave (that rule measured how far the spots are overexposed);
  - the room light is on: with the lasers off, the level at the spot is half the level at which a pixel clips;
  - in the outermost ring the laser light is only 1.5 to 3 times the pixel noise of the frame difference, so the
    speckle number measured there is noise;
  - the glow around a real spot falls about 4-fold between 1.5 and 3.4 beam radii, where simulated spots fall 20-fold
    to 90-fold.
- With the real beam size and the room light in, the simulation gives 40% and 49% instead of 60% (six classes, 240
  objects) and, for a set like ours, 0.35 to 0.38 instead of 0.5. The room light is the largest single factor found so
  far. The real frames are at the lower edge of that range (second red laser) or below it (first red laser).
- So the camera and the way the frames were taken explain a good part of the failure and not all of it. What the
  simulation still lacks is the glow: stray light inside the lens, the wings of the beam, or light that travels far
  inside the object. These frames cannot tell the three apart; a bare-metal reference in the pilot capture can.

## A simulation fitted to the real frames (E07)

E07 lets the real frames guide the simulation ([experiments/e07_sim_to_real](../experiments/e07_sim_to_real), lab
notebook (ad), (ae)). The simulated camera gets a per-object exposure, room light, a glow and a noise level, and these
are fitted to label-free statistics of the real spots.

- The fit asks for a glow of 17% of the laser light, spread almost flat over the window, a noisy sensor, and exposures
  30 to 7,000 times over. The best camera without a glow stays 2.4 times farther from the real frames.
- Ring by ring the fitted simulated spots follow the real ones. They can still be told apart (0.93 and 0.89, where 0.5
  is "cannot tell"): real spots sit on real scenes, their cores are smaller and not round, and an object's brightness
  in room light and under the laser go together.
- The fitted simulation reproduces the failure of the real frames: 0.27 for a set like ours, with the real results
  inside its range.
- In it, the cure is how the frames are taken, at the scanner's own zoom: room light off and bracketed exposures raise
  the readout from 0.25 to 0.31 to 0.56 to 0.66 (six made-up classes, chance 0.17), and two frames without JPEG on a
  quiet sensor to 0.66 to 0.78. The glow itself costs little.

## Simulated laser light on the real photographs (E08)

E08 lets the photographs supply the scene ([experiments/e08_hybrid_frames](../experiments/e08_hybrid_frames), lab
notebook (af), (ag)). Each scan's frame of the 940 nm laser, which the colour camera barely sees, is a second
lasers-off photograph with its own noise. The simulated laser light of one of E07's objects is added to it at the place
and with the exposure of a real spot, and the result is analysed like a real spot.

- A classifier tells these hybrids from real spots at 0.78 and 0.75 by the ring measurements (E07's simulation: 0.89
  and 0.86 with the same folds; two halves of the real spots: about 0.5). With numbers about shape, colour and surface
  pattern added it is 0.95 and 0.92. Closer, not almost identical: the variance inside a ring is still 2 to 9 times
  larger in the real spots, and a real spot differs from the average spot in shape and colour.
- The average real spot, stacked from 79 spots per laser over their different exposures, falls 4.8-fold and 3.1-fold
  between 1.5 and 3.4 beam radii. The simulated materials, before any camera, fall 8-fold to 150-fold there.
- The glow does not follow the surface's pattern. Hybrids whose stray light is made in the lens return what the real
  spots return; hybrids whose glow lies on the object return two to four times more, outside the real intervals at
  every distance out to 9 beam radii. So, as far as this test can see, the glow is stray light made in the camera: one
  kernel for every material, scaled by the spot's power. That fits the absence of any material signal in the rings
  (E06). The test cannot rule out light that travels inside a material under its surface.
- With real scenes under the simulated materials, a set like ours is predicted at chance (0.21 and 0.19 against 0.20),
  with the real results inside the range.

## Plant tissue: the fruit photographs and a diffusion model (E09 to E11)

Dr. Zhang's crop direction (December 2026) asks for laser scattering on healthy and diseased plant tissue. Three steps
so far (lab notebook (ah) to (an)).

- **The lab's fruit photographs (E09).** Phone photographs of fruit under a hand-held red laser, kept in a private
  repository (no photograph is in this one). The light visibly spreads inside the fruit, which no plastic or metal
  object showed. The set cannot measure it: automatic exposure, no scale, no lasers-off photograph, one to three
  fruits per kind. The planned decay length could be fitted in 58 of 119 photographs.
- **The white centre (E10).** Real spots have a white centre about 0.45 and 0.40 of the red-clipped radius wide; E08's
  simulated spots were pink on dark surfaces. A rule that puts the white patch where the laser alone would saturate
  the red channel gives the real size (0.38 and 0.39); E08's classifier then scores 0.76 and 0.72. The rule was
  reshaped with the results in view.
- **A forward model for tissue (E11).** Diffusion theory for a narrow beam on a cloudy medium, with mirror images for a
  thin sheet ([experiments/e11_tissue_sim](../experiments/e11_tissue_sim); the references are in `tissue.py`). In firm
  fruit flesh red light decays over about 3 mm, so a 1 mm beam has a glow many pixels wide at the scanner's scale. In
  a green leaf it decays over 0.02 mm: the spot is the beam, at the scanner's scale and nearly so in a close-up. The
  coefficients of diseased tissue are assumptions until laser spots on real tissue replace them.
- **Through the scanner's camera (E11).** No leaf pair can be told apart (0.47 to 0.50). Browned fruit against firm
  fruit: 0.77 and 0.64; soft against firm: 0.55 and 0.53. At the same place and exposure the browned fruit's rings are
  a third dimmer at 96% of places, so the glow comes through the camera. But in the scanner's frames every spot has
  its own exposure and background, and that changes one tissue's rings by as much.

## What to capture next

- **For fruit (the crop direction):** one fixed exposure for every shot and no clipped centre, a lasers-off frame from
  the same position, the same distance and angle, something for scale, several fruits per kind, healthy and diseased
  tissue of the same fruit. In E11 a browning-like change moves the rings by about 45% and a softening-like one by
  about 8%, while the scanner's spot-to-spot spread is a factor of 1.4 to 1.9. On leaves a red laser needs a beam and
  pixels of a few hundredths of a millimetre, or a wavelength the leaf does not absorb.

- **A bare-metal reference with every session.** A piece of bare metal reflects at its surface only, so its spot is the
  beam and the camera's stray light and nothing else. Around the real spots that stray light is most of what the
  rings beyond 1.5 beam radii hold (E08). Measured on bare metal at exposures that do not saturate the core, it can
  be subtracted from the other objects' spots.

- **No clipped spot.** Bracket three exposures per laser (for example 1, 1/8 and 1/64) and merge them. In the GitHub
  previews the beam and the light just under the surface are hidden by clipping.
- **Raw, full-resolution frames** (PNG or raw), not previews. For the existing scans, the scanner PC can export them
  (`python -m scanner_system.export_bundle out.zip --include-arrays`, see [DATA.md](DATA.md)).
- **Two frames per laser** and the lasers-off frame (noise and texture removal, 1A).
- **Room lights off** for the laser frames. In the existing frames the room light fills half the camera's range, and
  in simulation that alone costs 0.11 to 0.20 of accuracy at the scanner's beam sizes (E06).
- **Zoom in:** the beam at least 40 pixels across, so that every ring around the spot holds a few hundred speckle
  grains (E04). In the 800 px previews the spot is a few pixels wide. In E05's simulation the readout holds down to a
  beam 10 pixels across and fails at 5.
- **Aperture for speckle:** close the lens until a speckle grain covers 2 or more pixels. On the sensor a grain is about
  2.4 × wavelength × f-number, so at 635 nm f/4 gives about 6 µm. Zoom sets how many grains the spot covers, the
  f-number how many pixels a grain covers.
- **Each laser's coherence:** frames of bare metal and of one known diffuser per laser, since M depends on the laser's
  spectrum (E04).
- **A defocused frame per laser** (1B).
- **Beam steps on the arm (4B):** with the laser focused so that the beam diverges from a point about 300 mm in front
  of the object, steps of 0.05 to 0.2 mm; with a collimated beam, steps of about the beam's radius. The camera stays
  fixed (E04).
- **The fringe stacks** at two or more fringe frequencies (2C).
- **Optional:** one temperature-controlled DFB laser (1C), a tape diffuser (4C), and the polarizers of method 3.
- **Objects:** at least 10 per material, mixed colours and finishes, including painted, taped and anodized metal; test
  on objects and capture days held out of training.

## Sources

Search of 20 November 2026. Marked [abstract] where only the abstract or metadata was checked.

1. Valent and Silberberg, *Scatterer recognition via analysis of speckle patterns*, Optica 2018,
   [doi:10.1364/OPTICA.5.000204](https://doi.org/10.1364/OPTICA.5.000204). (Which speckle statistics they used was not
   checked.)
2. US patent 8913251 (Canon): speckle contrast at several angles for roughness and a subsurface term,
   [link](https://patents.google.com/patent/US8913251).
3. US patent 11947013 (trinamiX): a material property, such as skin, from the beam profile of the reflected laser
   spot, speckle included, [link](https://patents.google.com/patent/US11947013).
4. Li, Yao and Wang, *Degree of polarization in laser speckles from turbid media*, J. Biomed. Opt. 2002,
   [doi:10.1117/1.1483313](https://doi.org/10.1117/1.1483313). Also Thompson, Webb and Weiner, *Diffusive media
   characterization with laser speckle*, Appl. Opt. 1997, [doi:10.1364/AO.36.003726](https://doi.org/10.1364/AO.36.003726)
   [abstract].
5. Piederrière et al., *Scattering through fluids: speckle size measurement and Monte Carlo simulations*, Opt. Express
   2004, [doi:10.1364/OPEX.12.000176](https://doi.org/10.1364/OPEX.12.000176) [abstract].
6. US patent 9830520 (Safran): speckle autocorrelation and grain size to tell skin from latex, silicone and gelatin,
   [link](https://patents.google.com/patent/US9830520).
7. Kulcsar, Louie and Vitkin, *Laser speckle size and contrast investigation of volumetric scattering*, iScience 2025,
   [doi:10.1016/j.isci.2025.112433](https://doi.org/10.1016/j.isci.2025.112433).
8. Mikhailovskaya, Fade and Crassous, *Speckle decorrelation with wavelength shift as a simple way to image transport
   mean free path*, Eur. Phys. J. Appl. Phys. 2019, [doi:10.1051/epjap/2019180297](https://doi.org/10.1051/epjap/2019180297).
9. US patent 8760638 (Canon): two-wavelength speckle correlation with spectral reflectance, matched to a material
   database, [link](https://patents.google.com/patent/US8760638).
10. Christensen and Burley, *Approximate reflectance profiles for efficient subsurface scattering*, Pixar technical
    memo, 2015.
11. Lee and Sankaranarayanan, *Spectral subsurface scattering for material classification*, ECCV 2024,
    [paper](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/00725.pdf).
12. Mao et al., *Surface material perception through multimodal learning*, IEEE JSTSP 2022,
    [doi:10.1109/JSTSP.2022.3171682](https://doi.org/10.1109/JSTSP.2022.3171682) [abstract].
13. Nyström, *Automatic measurement of fiber orientation in softwoods by using the tracheid effect*, Comput. Electron.
    Agric. 2003, [doi:10.1016/S0168-1699(03)00045-0](https://doi.org/10.1016/S0168-1699(03)00045-0) [abstract].
14. Linder et al., *Light scattering in fibrous media with different degrees of in-plane fiber alignment*, Opt. Express
    2014, [doi:10.1364/OE.22.016829](https://doi.org/10.1364/OE.22.016829) [abstract].
15. Holroyd and Lawrence, *An analysis of using high-frequency sinusoidal illumination to measure the 3D shape of
    translucent objects*, CVPR 2011, [doi:10.1109/CVPR.2011.5995536](https://doi.org/10.1109/CVPR.2011.5995536) [abstract].
16. Tariq et al., *Efficient estimation of spatially varying subsurface scattering parameters*, VMV 2006,
    [pdf](https://vgl.ict.usc.edu/Research/SVSSS/SVSSS_VMV06_bw.pdf).
17. Majumdar et al., *From phase to phenomenon: self-supervised learning of subsurface scattering with minimal
    phase-shift inputs*, arXiv 2026, [arXiv:2606.29461](https://arxiv.org/abs/2606.29461).
18. Saade et al., *Random projections through multiple optical scattering*, ICASSP 2016,
    [arXiv:1510.06664](https://arxiv.org/abs/1510.06664).
19. Rafayelyan et al., *Large-scale optical reservoir computing for spatiotemporal chaotic systems prediction*, Phys.
    Rev. X 2020.
20. US patent 10228280 (IBM): light from a sample sent into a photonic reservoir,
    [link](https://patents.google.com/patent/US10228280).
21. Alterman, Saiko and Levin, *Direct acquisition of volumetric scattering phase function using speckle correlations*,
    SIGGRAPH Asia 2022, [doi:10.1145/3550469.3555379](https://doi.org/10.1145/3550469.3555379).

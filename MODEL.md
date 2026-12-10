# HEPmation: the physics model

This is the project's living reference. It describes the model exactly as the code
runs it now, and it is updated in the same change as any change to the physics, the
units, the presets or the app's controls. It does not keep history: when a rule is
replaced, its description is replaced too.

Numbers in `code font` are slider defaults (in the app) or constants (in
`color_charge/kernels.py`, `sim.py`, `atoms.py`, `weak.py`, `nuclear.py` and `collider.py`). "Fitted" marks a constant tuned to a
measured value; "guess" marks a modeling choice with no measurement behind it.

Contents: 1 Units and the world · 2 Particles and hadrons · 3 Motion and temperature ·
4 Inside a hadron · 5 Between hadrons · 6 String flips, formation, annihilation ·
7 Loose color and screening · 8 String breaking · 9 The nuclear force · 10 Pion
processes · 11 Photons · 12 Leptons · 13 Atoms · 14 The weak force and decays · 15 Antimatter ·
16 The collider · 17 Conservation · 18 Checks against data · 19 Known departures · 20 What to
add next · 21 Browser rules · 22 How it runs

---

## 1. Units and the world

| Quantity | Sim unit | Physical value |
|---|---|---|
| Length | 1 | 0.1 fm |
| Box | 800 × ~520 × 260 (gas scenes), 3× that (others) | 80 × ~52 × 26 fm, or 240 × ~156 × 78 fm |
| Speed of light c | 4 per time unit | c |
| Time | 1 | 0.4 fm/c = 1.33 × 10⁻²⁴ s |
| Quark (constituent) mass | 1 | 330 MeV |
| Energy E0 | m_q c² / 16 | 20.6 MeV |
| Temperature | T = 0.1 | 2.1 MeV |
| Momentum | mass 1 × speed 1 | 82.5 MeV/c |
| ħc, ħ | 95.7, 23.9 | 197.3 MeV fm |

- **Box size per scene.** Scenes built around one object (deuteron, nuclear droplet,
  nucleus collision, collider, blank) use a box 3 times larger in every direction
  (`BOX_SCALE`), so jets and collision debris have room. Their camera starts zoomed in to
  the 800-unit base view, centered; zoom out to see the whole box. Scenes that fill the
  box with a gas or a plasma (soup, mix, nucleons, plasma, atoms, positronium) keep the
  base box, because their density is the point.
- **A 3D box seen from the front.** Space is three-dimensional and periodic in all three
  directions. The screen shows the box projected along its depth (z). The depth is the
  `World depth` slider (`D = 260`, 26 fm), deep enough that a nucleus cannot reach round
  the box and bind to its own image. `D = 0` gives a flat 2D world.
- **Depth cue.** The box is cut into 8 depth slices; quarks, leptons and photons in
  far slices are drawn smaller and dimmer (down to 0.8x size, 0.42x brightness), near
  ones larger and brighter (1.2x). Quarks, the drawn pion pairs and leptons are drawn in
  one pass sorted by depth, so near ones always cover far ones. Two quarks of one
  hadron whose discs overlap (a meson's quark and antiquark swinging through each
  other) share their mean depth, the quark in front, so they don't flicker as their
  depths cross (`App.draw_depth`). Strings, gluons, rings
  and photons are drawn underneath, on an additive layer.
- **One look.** Everything is drawn in the baryons' language: a bright core, a soft
  halo and a thin rim (charged leptons carry the rim too). On top, a gentle glow
  (bloom; Display: Glow, on by default) adds a blurred copy of everything brighter
  than 70/255, at a quarter and a sixteenth of the size, to the finished stage. It is
  drawing only, and the same in the window, the Qt app and rendered videos.
- **Placing things.** Clicks, spawn buttons and the presets' nuclei go in the middle
  depth plane, each quark with a random offset of up to ±0.075 fm so that nothing stays
  exactly planar. Gas presets (soup, mix, plasma, nucleons) fill the whole depth. A
  droplet nucleus starts as a ball with nucleons about 2.2 fm apart.
- **Launching.** With a spawn button picked, a plain click places the particle at rest;
  pressing and dragging away places it where the press was and launches it along the
  drag with the kinetic energy of the `Launch energy` slider (`launchE = 100` MeV, log
  scale from 1 MeV to 1 TeV). The momentum is the relativistic p = √(T² + 2TM) with the
  particle's mass (PDG mass for a hadron, which moves as a whole, section 3; for a charged
  lepton its mass in the sim, the toy `mE` for the electron, so it gets exactly T); a
  photon gets energy T, a neutrino just flies off. The W⁺ (W⁻ with Antimatter on), Z and
  H buttons place a free boson (section 16), which flies with its momentum and decays
  after its time-dilated lifetime: at rest a Z travels nothing visible, at 1 TeV
  (γ ≈ 12) about 1 fm. `Sim.launch(name, x, y, dx, dy, T_MeV)` does the
  same in code. Shift-click (or shift-drag) does the same with the last particle picked,
  without picking a button again. Right-drag still kicks an existing particle.
- **Camera.** The mouse wheel over the stage zooms (up to 12× the start view) about the
  cursor and middle-drag pans. Z goes back to the start view, and pressed again shows the
  whole box. The zoom readout counts from the start view. Resetting a scenario (R, Reset)
keeps the camera and every setting (sliders, rule switches, the collider's mode, √s, beams
and processes); only the particles start over, and a scene that cools from a hot start
(plasma) starts hot again. A new scenario opens at its start view. The view wraps with the periodic box; zooming only
  changes the drawing, never the simulation.
- **Changing the depth while running** stretches every depth coordinate with the box.
  Going from 0 to a positive depth spreads particles over a thin slab so forces can
  push them out of the plane.
- The app shows physical values beside sliders that have a unit, elapsed time in fm/c
  and yoctoseconds, and a 1 fm scale bar.
- **Display (drawing only).** The Display section toggles tubes, gluons, halos, trails,
  a grid, sea quarks and gluons, the ledger, the decay list, W/Z/H bosons, Letters
  (label mode, key N: every quark a solid disc with its flavor letter, barred for an
  antiquark) and Loops (key V, on by default: every loop effect, meaning every
  off-shell particle drawn as a ghost, now the sea bubbles and the virtual photons;
  director `loops(on)`), and hides or shows each
  kind of particle: quarks, photons, charged leptons, neutrinos, virtual photons,
  exchanged pions, electron clouds and pair/annihilation flashes (a small ring at
  each pair made or annihilated, growing to under 1 fm and fading over 12 time
  units). Hiding something
  never changes the physics.
- **Grid.** A faint square grid in the xy plane, fixed to the world, at 0.5, 1, 2, 5,
  10 ... fm spacing (the smallest that keeps lines about 45 px apart), every fifth line
  brighter; its spacing shows beside the scale bar. Key X.
- **Sharp at any zoom.** Particle sprites are drawn 2 to 4 times larger and smoothly
  scaled down (antialiased edges), cached per zoom level and depth slice. Line widths
  follow the zoom up to 2 px per unit and then grow at 0.4x, so strings and rings stay
  slender next to the quarks; strings and flux tubes are antialiased.
- **Quark icons.** Quarks are filled discs in their color, antiquarks filled discs in
  their anticolor (`ANTI_RING=1`: the old rings); the dark center mark is the flavor
  (none u, dot d, bar s, small ring c, square b), or with Letters the flavor's letter.
  Past 12 px per unit the icons grow only as zoom^0.4 (`ICON_Z`, `ICON_P`), so deep
  zooms open the space inside a hadron and its gluons show.
- **Gluons.** Every gluon is a Feynman curly line of loops about a string's width,
  sized in screen pixels. The loops alternate evenly between the gluon's two color
  lines, and a brightness wave runs along each line in its own direction (color
  flow). Lines are painted solid (not added), so their colors stay pure over glows.
  Exchange gluons (color swaps, `App.draw_swap_curls`) run from quark to quark above
  the quarks' glow and below their solid discs, fading over the gluon's life. They
  carry two colors along their whole length: between two quarks, each quark's old
  color running toward the other; between a quark and an antiquark, the quark's
  color before and after the exchange, flowing opposite ways, and the line bows out
  beside the string to a random side and height (kept over its life); between two
  antiquarks, the anticolors. A quark's color after an exchange is read from its next
  exchange (or its color now), so fast repeated swaps show their own colors. An
  exchange line starts and ends inside the two quarks' discs at every zoom, so its
  ends stay hidden under the cores. Gluon
  kinks (`App.draw_kinks`) replace the kink-side half of each string they join and
  are drawn with the strings, behind the quarks; each half wears the colors of what it
  attaches to: colors toward a quark, the same lines as anticolors running the other
  way toward an antiquark, the pulses converging on the kink. Switches: `SWAP_CURL=0`
  (old wiggles), `SWAP_STYLE` (bow, solid, add, band), `KINK_FLOW`, `SWAP_SIZE`.
- **Ghosts (virtual particles).** Off-shell particles share one look, kept in
  `color_charge/ghost.py`: gray-white (209, 214, 224), see-through, no bright core.
  A ghost fermion is the baryon icon without its core: a faint fill (alpha 0.07), a
  hollow rim (0.75, 15% of the radius) and its flavor letter (0.8, barred for an
  antiquark), with an optional gray halo for ghosts in bound states. Ghost gluons
  are gray two-tone Feynman curls (0.55), fermion loops thin gray lines (0.45),
  strings 0.22, ghost photons the photon's plane wave in gray (0.55) with no glow
  under it. Species show by letter and line shape, not color. Ghosts are drawn
  additively on the add layer, so they sit under the bloom like everything else.
- **Sea quarks and gluons.** Zoomed in past 4 px per unit (about 2.7x), each hadron shows
  ghost vacuum bubbles: a q q̄ pair opens out of a point on a round gray fermion loop,
  the quark and antiquark (ghost rims with their letters) on opposite sides, and
  closes again; every third one is a lone ghost gluon curl. Pairs are u ū or d d̄
  (40% each) or s s̄ (20%); an s pair is 0.72x the size and lives 0.6x as long (a
  virtual pair lives about ħ/2m). A sea quark's disc is `SEA_K` (0.34) of a valence
  quark's, so it follows the icon scaling past `ICON_Z`. Their number follows the
  zoom like a parton picture at rising resolution: 2 per hadron at the threshold, 3
  more per doubling of zoom (up to 12), each a little smaller (∝ zoom^−0.15 on top of
  the icon scale) and quicker (cycle 9.6 fm/c ÷ √zoom). They are deterministic from
  the hadron id and the time (still when paused), and are display only.
- **Plots.** Three live plots sit under the stage. Clicking a
  plot cycles what it shows: Hadrons (p, n, π, nuclei, strange, colored clumps),
  Particles (quarks, antiquarks, γ, e±, μ/τ, ν), Energy (total = rest + kinetic +
  photons + charged leptons, in MeV/GeV; rest mass from each hadron's PDG mass, loose
  quarks at 330 MeV; string and nuclear potential energy and neutrino energy are not
  included, so the total is not exactly flat), Temperature (kinetic T = (2/d)·KE/N
  beside the thermostat setting) and Events per fm/c (gluon swaps, pairs made, π
  exchanged, γ absorbed, decays). They sample every 8 frames, keep the last 400 samples
  and show a crosshair readout on hover.

![Zoomed in on a deuteron](docs/images/deuteron_sea.png)
*A deuteron zoomed in past the sea-quark threshold: two nucleons (white and blue-gray rings) of three valence quarks each, the white spin pips, the vacuum bubbles of sea quarks and gluons, and the gold nucleus halo.*

## 2. Particles and hadrons

- **Quarks and antiquarks** are the only strongly interacting particles. Each has a
  position, proper velocity, color (r, g, b or an anticolor), flavor (u, d, s, c or b),
  a spin label (up or down along one axis), an age and a permanent id. Charges are +2/3
  (u, c) and −1/3 (d, s, b). There is no top quark (it decays before it can form
  hadrons).
- **Every quark belongs to a definite hadron** or is loose. A hadron is a meson
  (q q̄ of matching color and anticolor) or a baryon or antibaryon (three colors). Its
  species follows from its flavors and spins, looked up in tables of 75 baryons and 48
  mesons (`BARYONS`, `MESONS` in `kernels.py`), bottom hadrons included (B, Bs, Bc,
  B*, ηb, Υ, Λb, Σb, Ξb, Ωb and the doubly and triply heavy ones):
  - **Baryons.** All three spins aligned gives the spin-3/2 state (Δ, Σ*, Ξ*, Ω, Σc*,
    ...); uuu, ddd and sss are always spin 3/2. Otherwise two equal flavors give the
    spin-1/2 state (p, n, Σ, Ξ, Σc, Ξcc, ...). Three different flavors (uds, udc, usc,
    dsc) give the Λ-like state when the two lighter quarks' spins are opposite and the
    Σ-like state when they are aligned (Λ or Σ⁰, Λc or Σc⁺, Ξc or Ξc′).
  - **Mesons.** Aligned spins give the vector (ρ, K*, φ, D*, Ds*, J/ψ), opposite spins
    the pseudoscalar (π, K, η, D, Ds, ηc, B). u ū and d d̄ are both π⁰ / ρ⁰, s s̄ is
    η / φ, c c̄ is ηc / J/ψ and b b̄ is ηb / Υ.
- **Rest energy of a hadron** = its PDG mass (π 135–140, K 494–498, ρ 775, p 938.3,
  n 939.6, Λ 1116, Δ 1232, D 1865–1870, J/ψ 3097 MeV, ...) plus its internal energy above
  the model's ground state (a stretched or squeezed string). Doubly and triply heavy
  baryons not yet measured (Ωcc, Ωccc, Ξbb, Ωbbb, ...) use lattice QCD or quark-model
  estimates (guess). Hover over a quark to see both.
- **Inside a hadron every quark has the constituent mass 330 MeV,** s, c and b included:
  the string, Coulomb and zero-point terms of section 4 do not know the flavor. The
  hadron as a whole moves with its real mass (section 3).
- Photons, leptons and bound leptons are kept in separate lists (sections 11–13).
- **Antiparticles** obey the same rules with every charge reversed (section 15).

## 3. Motion and temperature

- **Relativistic motion.** Velocities are proper velocities u = γv (momentum per unit
  mass). Forces change u; positions move at v = u/√(1 + u²/c²), so nothing reaches c.
  u is capped at 20000 (`VMAX_REL`; a loose 330 MeV quark at 6.6 TeV, a pion at 700 GeV,
  a proton at 4.7 TeV), high enough for the collider's beams and the fastest hadrons
  of a 1 TeV collision. Kinetic energy is m c²(γ − 1).
- **Integrator.** Semi-implicit Euler, dt = 0.15 × `Speed` (0.15 at the default 1,
  0.06 fm/c; Speed runs from 0.01 to 3.3). The app runs one step per frame by default
  (Settings, Advanced, Steps per frame). Every rate scales with dt, so slow motion shows the same physics. Forces
  change velocities before velocities move positions, which is the same trajectory as
  leapfrog (Verlet), second order. An isolated droplet with the bath off drifts about
  7 MeV in 200 time units at dt 0.15, 0.075 and 0.0375 alike: the drift is the
  model's (gluon swaps, hadron inertia), not the time step's.
- **Substeps for fast hadrons.** With the heat bath off (the collider), when some hadron
  has a quark with γ > 2, the quark kernels (string forces, flips, breaking, hadron
  inertia) take up to 8 shorter steps (`NSUB_MAX`). There are enough of them that such
  quarks move at most 0.02 fm (`SUB_LEN`, guess, tuned on 10 GeV jet strings) relative
  to each other per substep, counting at least c. Leptons, photons, pions and decays
  still take one step. Without the substeps, a jet's excited mesons gained or lost up to
  7% of their energy. With them, 10 GeV strings keep energy to about 2% and 45 to 500 GeV
  strings to about 0.5%. With a bath on, the bath sets the energy and there are no
  substeps, so the gas scenes (whose hottest quarks reach γ 3 to 10) are not slowed.
  A single 30 GeV jet piece keeps its energy to 0.05% and its momentum exactly while it
  breaks into 5 hadrons.
- **Hadron inertia (relativistic, Bakamjian–Thomas style).** Forces act on quarks
  (mass 1 each), but a hadron moves as one body of its full rest-frame mass. A hadron of
  k quarks is its quarks (total proper velocity P_q, invariant mass m_q from their
  4-momenta) minus a fixed binding deficit dm = k − M (M = PDG mass in quark masses;
  negative for heavy hadrons) that moves with the quarks' center of mass, W = P_q/m_q.
  So its momentum is P_q (1 − dm/m_q), its inertia m_q − dm = M + its internal kinetic
  energy, and its kinetic energy Σ_quarks m c²(γ_i − 1) − dm m c²(Γ − 1), Γ the center
  of mass's Lorentz factor. A ground-state hadron (m_q = k) moving with proper velocity
  U has momentum M U and kinetic energy M c²(γ_U − 1): a pion (135 MeV) moves like a
  pion, a nucleon like a 939 MeV particle. A stretched, excited jet piece
  moves like the free relativistic quarks it is and keeps its internal energy.
  - **Inside forces** (string, Coulomb, zero point, hyperfine) keep P_q but change m_q,
    so after them each hadron's quarks are Lorentz-boosted to the velocity that gives
    it back its momentum.
  - **Outside forces.** Each step, for every hadron whose members did not change since
    the string-flip kernel (its events and inside forces), the impulse J of outside
    forces is the change of P_q; the hadron's new velocity is (P + J)/(m_q − dm) and
    its quarks are boosted to it, their motion in its own frame untouched.
  - **Events.** Every event that books energy (flips, string breaking, decays, photon
    absorption, the collider) uses the same momentum and energy (`motion_state`) and
    restores them exactly (`set_motion`): each hadron (or loose quark) is a body of mass
    m_q − dm; with two or more bodies their momenta in the group's center-of-mass frame
    are scaled by one factor to the right energy and the group boosted to the right
    momentum, each keeping its internal motion (scaled down first only if the bodies
    would be too heavy even at rest relative to each other); a single hadron has its
    internal motion scaled to the invariant mass its energy and momentum give it. Both
    are exact and unique.
  Loose quarks keep mass 1. The thermostat is not a force on the hadron's mass: its
  friction is left unscaled (scaled by k/M it overshoots and makes a pion's motion
  oscillate) and its noise is scaled by √(k/(m_q − dm)), which keeps a hadron's thermal
  speed at kT/M.
- **Thermostat** (the heat bath), one of:
  - **Pairwise (DPD), the default.** Friction and matching random kicks act only on the
    relative velocity of particle pairs closer than `rDPD` (16, or 60 in the quark
    scenarios, where the heat of condensing quarks must be removed as it is released).
    It holds the temperature and conserves momentum, so fragments coast. The friction
    is integrated explicitly, so a particle with many partners (a dense plasma with the
    long range) would overshoot and run away; each pair's friction is scaled down by
    min(1, 1/(2 max(load_i, load_j))), load being a particle's summed γ w² dt over its
    partners, and its kicks by the square root, which keeps T (numerical safeguard).
    The friction acts on the difference of proper velocities u, except for a pair with
    a quark above γ = 5 (`G_DPD`, guess), where it acts on the difference of velocities
    dx/dt instead. A jet's quarks all move at nearly c with u differing by thousands;
    braking that difference overshot every step and heated a 1 TeV Z's or W's decay
    products without bound (they clumped and jittered while the energy rose). Thermal
    scenes rarely reach γ 5, and soup, mix and plasma are unchanged within seed noise.
  - **Langevin.** Friction `gamma = 0.4` against the box plus random kicks, on every
    particle. Holds T firmly but brakes moving hadrons.
  - **Off.** No bath: a system cools only by radiating. Excited hadrons and nuclei
    emit photons (sections 10 and 14), π⁰ and η decay to photons, and photons and
    neutrinos leave the box (sections 11 and 12); the energy ledger is closed for
    everything else, so what is lost is what flew out.
  With the bath on, a free hadron's mean kinetic energy is 3T/2 (measured: π 0.166,
  N 0.153 E0 at T = 0.1).
- `T` is in E0 (T = 0.1 is 2.1 MeV). Cool down lowers it gradually. The Sandbox panel's
  Temperature section holds T, the thermostat, its friction and range, and Cool down;
  moving T by hand stops a cool-down (as in the plasma scene).

## 4. Inside a hadron

One internal energy gives all forces between quarks of the same hadron:

- **String.** σ_s times the string length. A meson has one straight string; a baryon a
  Y, approximated by the three legs to the centroid (the true Y meets at the Steiner
  point; the centroid version overestimates the length by at most about 15%).
  `sigmaS = 4.37` (900 MeV/fm, the lattice QCD value).
- **One-gluon Coulomb** with the SU(3) color-singlet factors: 4/3 for the meson pair,
  2/3 for each baryon pair, times αs·ħc (`alphaS = 0.4`), softened at 0.15 fm.
- **Zero-point energy** KZP·ħ²/(d² + 0.5 fm²) per pair, a stand-in for the quantum
  kinetic energy of a confined quark. KZP = 4.3 (fitted to the meson size without the
  hyperfine term).
- **Color-magnetic (hyperfine) energy.** One gluon exchanged between two quarks with
  spins also couples their color magnetic moments, as in the De Rújula–Georgi–Glashow
  quark model: per pair F_c · `C_HF` · ⟨s_i·s_j⟩ · (m_u²/m_i m_j) · g(ρ), with the color
  factor F_c (4/3 for a meson, 2/3 per baryon pair), the spin product ⟨s_i·s_j⟩ of the
  hadron's spin state (−3/4 for π, +1/4 for ρ, +1/4 per pair for the decuplet; for the
  octet +1/4 for the pair with equal flavors and −1/2 for the others; for Λ-like states
  −3/4 for the light pair and 0 for the rest), and constituent masses 330 (u, d), 500
  (s), 1550 (c) and 4880 (b) MeV, so heavy quarks barely feel it. The spatial factor
  g = exp(−√(ρ⁴ + r_c⁴)/R²) is a smeared contact term evaluated at the hadron's rms
  quark separation ρ (per pair it shears a baryon into a line); r_c = ħ/(m_u c) = 0.6 fm,
  the quark's Compton wavelength, keeps the attractive pion term from collapsing the
  pion. `C_HF = 39.3` E0 is fitted to ρ − π and the range R = 1.1 fm to Δ − N; every
  other splitting is a prediction (section 18). The force follows from the same energy,
  so the spin states differ in size: π 0.62 fm, ρ 0.88 fm, proton side 0.99 fm, Δ 1.14
  fm.
- **Ground states.** For every species the lowest internal energy (hyperfine term
  included) and the size at which it sits are found numerically for the current σ and
  αs and recomputed when they change; the ground energy defines zero excitation, so a
  hadron's rest energy is its PDG mass plus its internal energy above its own species'
  ground. Hadrons made by decays and by spawning are placed at their species' ground
  size.
- **Gluon exchange** (`swapRate`, within 1.6 fm) only passes between quarks of one
  hadron (or loose quarks). In a hadron it is display only: which quark shows which
  color costs no energy. A quark–antiquark swap needs matching color and anticolor, so
  color is never created. Quark–antiquark exchanges run at `MES_SWAP` = 0.2 of
  `swapRate`: each one recolors the whole meson, so at the full rate a slow pion
  flashes colors several times a second.

## 5. Between hadrons

- Two quarks of **different color-singlet hadrons** feel no color force (confinement
  keeps the field inside) and no quark Pauli term; only a short core (`core = 6` within
  0.8 fm) keeps two quarks of the same flavor, or two antiquarks of the same flavor,
  from overlapping (a stand-in for Pauli exclusion, guess). There is no core between a
  quark and an antiquark of different hadrons: the nucleon–antinucleon force has no
  repulsive core (the ω exchange that makes it changes sign under charge conjugation),
  so a baryon and an antibaryon, or a meson and its antimeson, can overlap and
  annihilate. Quarks of different flavors (the d of a neutron and the u of a proton)
  have no core either; nucleons are kept apart by the nuclear core of section 9. The flip energy (section 6) counts the core by the same rule.
  What binds hadrons is the nuclear force (section 9) and electromagnetism.
- A quark of a hadron and a **loose** quark feel the abelian one-gluon term (αs·ħc/3 ×
  the color-arrow product), the core, and a Pauli repulsion between identical quarks
  (same color, flavor, spin and quark/antiquark type) within 2 fm (`pauli = 1`, guess).

## 6. String flips, formation and annihilation

- **String flips.** Hadrons whose centers are within 1.6 fm may regroup their quarks
  (`flipRate = 2` attempts per pair per time unit), choosing among all regroupings by a
  heat-bath rule on the total energy at temperature T. Moves: two mesons swap partners;
  a meson and a baryon trade a quark; two baryons re-split their six quarks; a baryon
  and an antibaryon become three mesons. Color labels are reassigned so each new hadron
  is a singlet (total color is unchanged). The attempt rate is divided by the pair's
  Lorentz factor (from its mean proper velocity): regrouping is a process in the pair's
  own frame, so fast hadrons flying out of a collision regroup more slowly (time
  dilation). Two hadrons whose centers are moving apart faster than 0.5c in the pair's
  own frame (`BETA_FLIP`, guess; each hadron at its quarks' mean proper velocity) do not
  flip at all: a flip reconnects strings that overlap, not finished hadrons leaving
  each other (between those it would mostly trade charges, π⁺π⁻ → π⁰π⁰, and lose a
  collider event about a quarter of its tracks). Slow or approaching pairs (nuclei,
  p p̄, a cool soup) flip as before, and so do string pieces still joined by a gluon
  kink. In the hot plasma scene this halves the flips.
- **Spin recoupling.** When two mesons regroup, or a baryon and an antibaryon become
  three mesons, the quark spins are recoupled too: every assignment of up/down labels
  that keeps the total spin projection is a separate option (up to 128), so π⁺π⁻ can
  become π⁰π⁰ or η π⁰ as well as ρρ.
  (Spins otherwise stay with their quarks.)
- **Overlap relaxation.** If two mesons' centers are closer than a ground-state meson's
  size (`ground_sep`, about 0.8 fm), a regrouping that changes the species places each
  new meson's quark and antiquark at that separation about their midpoint, so the new
  mesons are judged, and made, in their ground state rather than as stretched pairs.
- **Energy is booked at every flip.** The exact energy change (rest energies and every
  cross-hadron term with neighbors) is paid from, or given to, the participating quarks'
  relative motion. Because the regrouping changes which quarks share a hadron's mass,
  the kinetic energy and momentum are measured with hadron inertia (section 3) before
  the flip and restored exactly after it: the new hadrons' motion relative to each
  other is scaled by one factor in their center-of-mass frame. A move they cannot pay
  for is not made.
- **Baryon–antibaryon annihilation** comes out of the flips: B + B̄ → 3 mesons,
  releasing the rest-energy difference (about 1.5 GeV for p p̄), and the mesons' q q̄
  then annihilate to photons. p p̄ → 3π⁰ → 6γ is the usual path. A p̄ sent at a proton
  (bare or inside an atom) annihilates once they touch; two at rest are pulled
  together by the N N̄ attraction (section 9) and Coulomb, so n n̄ annihilates too.
- **Meson–antimeson annihilation** comes out of the same flips: K⁺K⁻, K⁰K̄⁰, D D̄, B B̄,
  π⁺π⁻ regroup into flavor-neutral mesons (π⁰, η, ...) that decay to photons. Limit:
  two neutral mesons have no force between them, and the thermostat's pair friction
  can stop a very slow neutral pair (well under 1 MeV) before they touch.
- **Formation.** Loose quarks within 1.2 fm that make a color singlet become a new
  hadron, closest first.
- **q q̄ annihilation** happens only inside one meson, into two photons (section 11).

## 7. Loose color and Debye screening

![Hot plasma](docs/images/plasma.png)
*The plasma preset at T = 0.6: loose color, strings stretching between clusters, pair creation and annihilation photons everywhere.*

Loose quarks group into clusters; a cluster with net color is pulled by a string toward
the nearest cluster that cancels it.

- **Screened string.** Its energy is U(d) = σ_s λ (1 − e^(−d/λ)): linear (σ_s d) at short
  range, flattening to σ_s λ beyond the screening length λ. The pull fades with it.
- **Screening length** 1/λ² = (m_D/ħc)² + 1/(A·s)²:
  - m_D = g T √(N_c/3 + N_f/6), with g² = 4π αs (`alphaS`), N_c = 3, N_f = 2: thermal
    (Debye) screening, so hot matter screens color.
  - s = the mean spacing of other loose color near the string (ρ^(−1/3) in 3D, ρ^(−1/2)
    in a flat world), counted within 8 fm and excluding the partner, with A = 1
    (guess): a crowd of loose color screens it.
  - With nothing to screen (T ≈ 0, no other loose color), λ is effectively infinite and
    the string is linear at any distance (Gauss's law in a closed box).
- **Deconfinement.** The loose fraction rises with temperature (mix scene in 3D after
  300 fm/c: 0% at 2 MeV, 7% at 21 MeV, 35% at 62 MeV, 86% at 124 MeV, 93% at 206 MeV).
  Real QCD deconfines at about 155 MeV; this classical model is only qualitative there.
- The energy in loose strings (Σ U) is counted, shown, and paid when strings break.

## 8. String breaking (vacuum pairs)

All breaking runs at `vacRate = 1`.

- **Inside a meson: Lund's rules on the sim's own string.** A meson string longer than
  `rBreak` (1.4 fm, the lattice value) snaps at a rate vacRate·(L − rBreak)/rBreak per
  time unit (the area law, below). Each break follows the Lund string model step by
  step, in the meson's own frame (`lund_split_meson`):
  - **The pair.** The vacuum pair is u ū, d d̄ or s s̄ in the ratio 1 : 1 : 0.3 (`GAM_S`,
    the strangeness suppression of string fragmentation), or with probability 0.081
    (`P_QQ_S`, Pythia's) a diquark and its antidiquark (each quark of it u, d or s the
    same way), so strings make kaons, baryons and antibaryons. A new meson is a vector
    (ρ, K*) with probability 0.5 (`P_VEC`, Pythia's value for light quarks), otherwise a
    pseudoscalar (π, K); a new baryon is a nucleon-like spin state where the spins allow.
  - **The hadron cut off.** One end, picked at random, takes its partner from the pair
    and leaves as a hadron in its ground state, on its mass shell, moving as a whole.
    It gets a share z of the string's light-cone momentum along the string's axis (the
    rest-frame direction from the other end to this one), drawn from Lund's symmetric
    function f(z) ∝ z⁻¹ (1 − z)^a exp(−b m_T²/z), a = 0.68, b = 0.98 GeV⁻² (Pythia's),
    and a transverse momentum from a Gaussian of 0.335 GeV per direction, which the
    rest of the string takes with the opposite sign.
  - **The rest of the string** stays a hadron of the sim: its old end and the other
    member of the pair, placed back at their ground-state distance with the string's
    remaining invariant mass in their motion along the axis. It stretches again and
    breaks again later, in real time.
  - **Last step.** A remainder lighter than its own hadron plus the cut-off one plus
    0.8 GeV (`W_FIN_S`, a guess) makes both hadrons at once, back to back (a two-body
    split), as Lund's last step does. A meson that can no longer stretch past `rBreak`
    (L + E_int/σ below it) but is still more than 150 MeV (`EXC_FIN`, a guess) above its
    ground state splits the same way into two hadrons, at the rate vacRate/γ, so a jet's
    leading pieces do not stay excited forever.
  - Energy (rest, motion and the forces with neighbors) and momentum are kept exactly;
    a break the string cannot pay for (z draws that leave too little, or a pair too
    heavy) does not happen and the string tries again later.
- **Inside a baryon: the same Lund rules on its longest leg** (`kernels.lund_split_leg`).
  A baryon whose longest leg (center to quark) is longer than `rBreak` breaks at the
  same area-law rate. The vacuum pair (u ū, d d̄ or s s̄, 1 : 1 : 0.217, with Gaussian
  p⊥) cuts off a meson at the leg's end: the leg's quark and the new antiparticle, in
  the ground state (a vector with probability `P_VEC`), on its mass shell, with Lund's
  fraction z of the baryon's light-cone momentum along the leg (in the baryon's own
  frame). The new particle of the leg's kind takes its place in the baryon, at the
  corner of a ground-size triangle with the other two (a nucleon rather than a Δ where
  the spins allow), and the baryon stays a string of the sim with its remaining
  invariant mass in its motion along the leg. A baryon lighter than its two hadrons plus
  0.8 GeV makes both at once (two-body), and one that can no longer stretch past
  `rBreak` but is more than 150 MeV above its ground state splits into a baryon and a
  meson at vacRate/γ, as mesons do. The diquark-pair option is for meson strings only.
  Energy and momentum are kept exactly.
- **Area law, counted in the hadron's rest frame.** Breaking at a fixed rate per unit
  length per unit time is the Lund area law: a fixed chance per unit area of the string's
  world sheet (here about 0.8 per fm², close to Lund's). Area is the same in every frame,
  but the stretch L that the rate and the `rBreak` threshold use is a rest-frame length.
  For a hadron with a quark moving faster than 0.45 c, L is replaced by its rest-frame
  length, about γL (a fast hadron is Lorentz contracted in the lab), but no more than
  L + E_int/σ, the furthest its internal energy can stretch it. The rate is divided by γ
  (its clock runs slow). Here γ = E/M, from the hadron's energy (rest energy plus
  kinetic, with hadron inertia) and momentum. Slow hadrons are unchanged.
- **Jets.** This lets a jet's string hadronize on its own. Without the rule, a jet's
  leading meson (one quark at almost c, the other dragged along behind it) looks only
  about 1.4 fm long in the lab and never breaks. With it and relativistic hadron inertia
  (section 3), the leading piece keeps its internal energy and keeps breaking: a u ū
  string at rest makes about 9 hadrons at 10 GeV and 9 at 30 GeV within 24 fm/c, about
  one of them a baryon at 30 GeV. Every string at every beam energy breaks this way; the
  Lund rule at birth (section 16) is only a fallback, with a warning on screen.
- **On a loose-color string.** The vacuum supplies a pair: one member makes a hadron
  with the cluster at this end, the other becomes the new string end 1.6 fm further
  along. It happens only if the energy freed, U(d) − U(d − 1.6 fm), pays the new
  hadron's rest energy (a pion, or a nucleon for a diquark end); the surplus goes into
  motion. A quark and an antiquark pulled 30 fm apart break into a line of about 20
  pions.
- **A lone color with no partner anywhere** (you can click one in) trails its string to
  infinity. While it moves it breaks at a rate vacRate·v/c, paying a pion's rest energy
  from its motion each time: a kicked lone quark catches an antiquark and flies on as a
  meson, leaving its color behind at rest.

## 9. The nuclear force

![Nuclear droplet](docs/images/nucleus.png)
*The nuclear droplet: nucleons held together by π, σ and ω exchange (the drawn q q̄ pairs flying between them are exchanged pions), inside one gold halo.*

Acts between nucleon centers (with the string-flip model, hadrons are known exactly),
and in the same way between antinucleon centers, so an antinucleus binds exactly like
its mirror nucleus. Fitted constants are in `kernels.py`.

- **Nucleon–antinucleon.** Under G-parity the pion exchange keeps its sign between a
  nucleon and an antinucleon, while the repulsive ω exchange turns attractive, so the
  N N̄ force is attractive with no core. Here a baryon and an antibaryon feel the
  folded one-pion Yukawa below at full strength (no channel factor, no σ or ω, no Pauli
  term), out to `rPi`. It pulls them into contact, where string flips annihilate them
  (section 6). σ and ω are left out here because both would pull at contact and
  release hundreds of MeV that the flips do not book. The strength is a guess (the NN
  value). The force also has an absorptive (imaginary) part at short range,
  W(r) = 1 GeV · exp(−r²/(0.6 fm)²) (guess, the scale of optical-model fits): an
  overlapping pair annihilates at rate 2W/ħ (compressed like a strong width, section
  14) by rearrangement, each quark taking the antiquark of its own color, into three
  mesons, with energy and momentum kept on the six quarks' motion (`nuclear.py`).
  Flips usually get there first; this catches pairs the flips leave orbiting.
- **Hyperons.** σ and ω couple to light quarks, so a baryon's σ and ω couplings are
  scaled by its number of u and d quarks over 3 (quark counting: Λ, Σ 2/3, Ξ 1/3). The
  pion couples to isospin: N and Δ 1, Σ-like 0.8, one light quark 0.2, and the Λ (I = 0)
  not at all, so one-pion exchange cannot bind it. The Λ N force at long range is
  two-pion exchange: −`G_2PI`·Y(r; λ₂π), λ₂π = ħ/(2 m_π c) = 0.71 fm, folded like the
  others, `G_2PI = 110` (fitted to B_Λ of ⁵ΛHe). Hyperons do not count in the
  three-nucleon saturation term. So a Λ binds in a nucleus, and decays there by the weak
  engine (section 14) with the nucleus' binding in its energy.

- **Finite-size Yukawas.** Every meson exchange below uses the Yukawa e^(−r/λ)/r folded
  over the two nucleons' meson-source clouds, Gaussians with the proton's rms radius
  (0.84 fm), in closed form with erfc. It is finite at r = 0, so no hand-made core or
  cutoff is needed.
- **One-pion exchange.** −`gPi`·Y(r; λ_π), λ_π = ħ/(m_π c) = 1.41 fm, shifted to zero at
  `rPi` (6 fm), `gPi = 83` (fitted to the deuteron).
- **Spin and isospin channels.** Full pion strength only for p n with parallel spins (the
  deuteron channel); `CH_S = 0.7` of it for every other pair (fitted to ⁴He). So the
  spin-singlet pn, the dineutron and the diproton are unbound, as in nature.
- **σ and ω exchange** (one-boson exchange, as in the Bonn potential and the Walecka
  model): V = ħc[−g_σ Y(r; m_σ) + g_ω Y(r; m_ω)], m_σ = 550 MeV (λ 0.36 fm), m_ω = 782.7
  MeV (λ 0.25 fm). The scalar σ pulls and the vector ω pushes at shorter range.
  g_σ²/4π = 8 (the Bonn value). g_ω²/4π = 40 is fitted, so that ²⁰Ne holds its size;
  Bonn uses about 20 with a harder form factor. With these clouds the sum is repulsive
  at every distance: about 750 MeV at contact, 240 MeV at 1 fm, 14 MeV at 2 fm. It is the
  core, and the pion supplies the attraction. Inside 0.73 fm (`R_SOC`, where the folded
  sum is steepest) it is continued as a straight line, so the core keeps pushing at
  contact instead of flattening out (guess). The fitted core `kCoreN`, `rCoreN` acts
  only in the browser rules (section 21, no string-flip model).
- **Zero-point energy.** Each nucleon pays `ZP_N`·ħ²/(2M(r² + 0.5 fm²)), r = distance to
  its nearest nucleon, for the kinetic energy a localized nucleon must have. `ZP_N =
  1.45` (fitted to the deuteron; guess at the form).
- **Phase-space Pauli.** Two nucleons with the same isospin and spin have
  V = `PAULI_N`·exp(−r²/2q₀² − Δp²/2p₀²), q₀ = 1.6 fm, p₀ = 120 MeV/c, Δp = M_N Δu
  (the quantum molecular dynamics form of Dorso et al.). Both Hamilton equations act:
  a force −∂V/∂r and a drift dr/dt = ∂V/∂p that moves identical nucleons apart when
  their momenta are close. So identical nucleons settle into different momenta, a
  Fermi motion. `PAULI_N = 1.0` E0 (fitted with saturation).
- **Pauli blocking of charge exchange.** A charged pion exchange (p n → n p) that would
  put a nucleon next to an identical one in phase space is suppressed by e^(−ΔV/T).
- **Saturation: a three-nucleon repulsion.** Each nucleon with a smooth neighbor count ρ
  (nucleons within about 3.6 fm) above 3.3 pays `C3_N`·g(ρ − 3.3), g(x) = x²/(1 + x):
  quadratic at the onset, linear for crowded nucleons, so each extra neighbor binds
  less but still binds (a purely quadratic penalty makes large nuclei split). ⁴He
  (ρ = 3) is untouched. This plays the role of the Urbana IX three-body force or the
  Skyrme t₃ term. `C3_N = 0.32` (fitted to B/A of ²⁰Ne; the form is a guess). In the
  Walecka model, saturation comes from the scalar density growing more slowly than the
  vector density, a relativistic quantum effect. Point nucleons in this classical
  model do not reproduce it, so the three-body term stays.
- **Fit.** Deuteron 2.20 MeV, ⁴He 28.2 MeV, ²⁰Ne B/A 8.8–9.5 MeV (8.03 measured).
- **Coulomb** between all charged hadrons with the real α, smeared over 0.8 fm.
- **Capture friction.** With the pairwise thermostat, nucleons within `rPi` also feel a
  pairwise friction on their relative motion (`gamN = 1`) with matching kicks, so two
  nucleons that fall together can shed the energy and stick.
- **Binding energy** shown on hover: B = −(pair potentials + zero point + Pauli +
  saturation + Coulomb + kinetic energy relative to the nucleus' center of mass).

## 10. Pion processes

Run every second step on the nucleon-level clusters; antinucleons take part in every
process below exactly as their mirror images (an anti-Δ decays to N̄ π, an
antinucleus exchanges pions).

- **Virtual pion exchange** (`piRate = 0.05`). A nucleon exchanges a pion with its
  nearest neighbor within `rPi`, with probability falling off as e^(−(d − 2 fm)/λ).
  Charged exchanges swap a u and a d between p and n (p n → n p), 2/3 of the time when
  allowed (never if it would make a Δ, and Pauli-blocked as above). Colors never change.
  The drawn q q̄ pion is display only: it follows the two nucleons and feels nothing.
  The binding is the Yukawa force of section 9.
- **Real pion absorption.** A real pion that sits in a nucleon cluster for `tAbs` has its
  antiquark annihilate a matching quark (p + π⁻ → n), unless that leaves a Δ.
- **Δ → N π** at `piRate`: a two-body decay in the Δ's rest frame (227 MeV/c for a Δ at
  its pole mass, more if it is excited), in a random 3D direction, boosted to the lab, so
  the nucleon and pion share the Δ's energy and momentum exactly even when the Δ is a
  TeV-scale collider remnant. The nucleon keeps the Δ's positional excitation; the rest,
  the Δ's internal quark motion included, goes into the decay, and the nucleon leaves
  moving as a whole. The pion is made as one hadron, its q q̄ at the pion's ground-state
  separation (0.62 fm). Δ⁺ → p π⁰ (2/3) or n π⁺ (1/3), and likewise for Δ⁰. The pion
  needs two new particles, so with the box at `maxN` a Δ waits.
- **π⁰ → γγ** at `gamRate = 0.03`, back to back in the pion frame, then boosted. The
  photons carry the pion's whole energy and momentum with its real mass (M U, section
  3). A u ū or d d̄ pair still stretched more than 30 MeV above the π⁰ mass is not yet a
  pion: it waits to break or settle.
- **M1 decays** Δ⁺/Δ⁰ → N γ and ρ → π γ at `m1Rate = 0.01` (the Δ's rate; the ρ's is
  scaled by the ratio of their quark-model widths, below): one spin flips and one
  photon leaves. The decay is exact: the hadron's invariant mass M* (rest energy plus
  internal and overall motion, measured with hadron inertia) decays to the flipped
  hadron's mass m and a photon of k* = (M*² − m²)/2M* in its rest frame, boosted with the
  hadron, which keeps the rest of the energy and momentum. If it cannot (too little
  energy, or no photon slot), the spin flip is undone.
- **M1 widths from quark magnetic moments.** μ_q = Q_q eħ/(2 m_q c) with the
  constituent masses of section 4. Γ = (4α/3) k³ |μ_T|² with the transition moment μ₁ + μ₂
  for a vector meson (the ρ⁰ as isovector), (2√2/3)(μ_a − μ_b) for decuplet → octet,
  and Γ = 4α k³ ((μ_a − μ_b)/√3)² for Σ⁰ → Λ γ. Model: Δ → N γ 344 keV (660), ρ → π γ
  131 keV (68), Σ⁰ → Λ γ 9.2 keV (8.6); Σ*⁻ → Σ⁻ γ is nearly forbidden (U-spin), as in
  nature. Rates are compressed against Δ → N γ as (Γ/Γ_Δ)^0.5 (`EM_EXP`, guess).
- **E1 de-excitation.** A hadron whose invariant mass is 1–140 MeV above its species'
  ground state (vibrating or stretched quarks, as collisions leave) radiates the
  excitation as one photon, with the electric-dipole width Γ = (4α/3) k³ |d|², d =
  Σ Q_i (r_i − R) its quarks' charge dipole at that moment, compressed like the M1
  rates and run at `m1Rate`. The decay is exact as for M1. If the quarks' motion
  cannot pay the whole excitation (most of it is stretch), a half or a quarter is
  radiated and the rest later. Above the pion mass a real hadron emits a pion instead
  (100 times faster), so there it waits for string breaking or a strong decay. One
  photon takes the whole excitation (no cascade through levels; guess).
- The decays of every other hadron, ρ → π π included, and all weak decays are run by
  the decay engine of section 14.

## 11. Photons

![Photons](docs/images/photons_close.png)
*Three nuclear photons zoomed in, each drawn as a finite plane wave along its flight.*

- Point particles flying straight at c in 3D, carrying their real momentum.
- **Sources:** q q̄ annihilation and π⁰ → γγ (back to back in the rest frame,
  Lorentz-boosted, so energy and momentum are exact), M1 and E1 decays of hadrons, γ
  decays of excited nuclei, initial-state radiation in the collider, positronium
  decay.
- **Absorption.** A quark within 0.6 fm absorbs a passing photon with probability
  1 − exp(−`gAbs`·q²·dt) (q² = 4/9 for u, 1/9 for d), and flips its spin half the time.
  Its hadron takes the photon's momentum and energy, and the energy beyond the recoil
  goes into the hadron's inner motion, so energy is kept exactly. A spin flip that
  changes the species (π ↔ ρ) pays the change of rest energy from the same budget; if
  the photon cannot pay it, the spin stays. Photons move and are absorbed after the
  step's hadron-inertia pass (section 3), which would otherwise rescale the absorbed
  momentum as if it were a force on the quarks. A loose quark cannot
  take both, so the photon passes it. Photons above 0.5 GeV are not absorbed this way:
  a real hadron would break up rather than stay one excited hadron (next item).
- **Vector-meson dominance (VMD).** A photon of more than 0.5 GeV in a hadron's frame
  is, part of the time, a ρ⁰, ω or φ (couplings f_V²/4π = 2.2, 23.6, 18.4), which
  collides like a hadron: σ(γ h) = 1.4 Σ_V α/(f_V²/4π) σ(V h), with σ(V h) from the
  additive quark model of the custom beams (ρ⁰ and ω as light pairs, φ as s s̄). The
  factor 1.4 stands for the heavier states (generalized VMD) and is fitted to the
  measured σ(γ p) = 0.115 mb at 10–50 GeV; it gives γ π 77 μb, γ Λ 100, γ D⁰ 48, γ J/ψ
  19. Each step, after the photons move, a photon whose path (relative to a hadron's
  center) passed it closer than √(σ/π) (0.06 fm for a proton) hits it, and becomes
  that V (drawn by its share of σ, u ū or d d̄ for ρ⁰ and ω) with the photon's
  momentum, made of sim quarks where the photon is. 90% of the time V and the hadron
  then swap a quark (color exchange, two strings that break in the sim); 10% they fly
  apart whole (diffractive V production; the V decays in the sim). The photon's energy
  plus the hadron's (with cross terms) is kept on the quarks' motion; when that cannot
  be (√s below m_V + m_h), the photon passes. Hadrons holding a gluon kink are skipped.
  Counted as `vmd`. Real rates are tiny, so outside the custom beams' luminosity
  setting it is rare. Hadrons absorb at any speed (hadron inertia,
  section 3).
- **Compton scattering.** A free charged lepton cannot absorb a photon and keep both
  energy and momentum, so it scatters it instead, at the quarks' absorption rate with
  charge 1 (`gAbs`, within 0.6 fm). In the lepton's rest frame the angle is drawn from
  the Klein–Nishina cross section and the photon keeps ω′ = ω / (1 + ε(1 − cos θ)),
  ε = ω / mc², the lepton recoiling with the rest; both are boosted back, so energy
  and momentum are exact (the electron's mass is the toy `mE`). A photon scatters at
  most once per step and flies on; in a flat world it stays in the plane. Counted as
  Compton scatters.
- **Escape.** A photon that flies 1.5 box lengths unabsorbed leaves the box (counted).
- **Drawing.** Each photon is drawn as its propagator line: a finite plane wave, a
  sine in a fixed plane through its 3D direction of flight, 3.2 fm long and tapered
  to nothing over the outer 30% of each end, its phase travelling as it flies. The
  drawn wavelength is the real 2πħc/E shrunk 20 times and clamped (0.35 to 1 fm), so
  a harder photon is wigglier. The plane is fixed by the direction and tilted toward
  the viewer, so a photon flying at the viewer shows as a short, foreshortened
  wiggle. The near side of the wave is brighter, and each photon is sized and dimmed
  by its depth slice. A soft glow, four and a half times as wide, runs under the
  line. The W and Z are drawn the same way (section 16). Every photon has this look:
  atomic photons in the color of their real wavelength (section 13), virtual photons
  as ghosts. Virtual photons are drawn between charges closer
  than 12 fm at `phxRate`·|q₁q₂| per pair, 1.2 fm long. They are off shell, so they
  use the ghost look (gray, see-through, no glow; `ghost.waves`) rather than photon
  yellow, and the Loops toggle hides them with the other ghosts:
  the picture of the Coulomb force, which itself is applied as a smooth law. They carry
  no energy; in a nucleus they fly between its protons all the time.

## 12. Leptons

- **Kinds, in three families:** e⁻, e⁺, νe, ν̄e (electron number Le = +1, −1, +1, −1),
  μ⁻, μ⁺, νμ, ν̄μ (muon number Lμ likewise) and τ⁻, τ⁺, ντ, ν̄τ (tau number Lτ). Electron
  mass `mE = 0.1` (33 MeV, a toy value for the motion; decay energies use the real
  0.511 MeV), muon 105.7 MeV and tau 1776.9 MeV (real). The τ is not captured into atoms.
  Neutrinos are massless, fly at 0.99c, feel nothing and leave at the box edge; the
  sim remembers how many of each kind left, so lepton numbers stay accountable
  (section 17). Neutrinos are drawn as ghostly pale-lavender streaks: a soft small core
  with a fading three-part tail, foreshortened like photons; an antineutrino's core has
  a thin ring around it.
- **Coulomb force** `kEM`·q₁q₂/r² (`kEM = 12`, softened at 0.3 fm, cut off from 19 to
  25 fm) between leptons and quarks and between leptons, with the reaction on the
  quarks.
- **Zero-point repulsion** A/r² from each quark (A = 72/3 · m_e/m) stands in for quantum
  uncertainty and sets the orbit size, so a muon orbits m_e/m_μ as close. Between an
  opposite-charge lepton pair the reduced mass is used: positronium is twice the size
  of hydrogen with half its binding, as in nature.
- **Radiation drag** `gammaE` with matching thermal kicks (relativistic, like quarks) lets
  free electrons settle.
- **Positronium** annihilates at a rate set by the e⁺e⁻ overlap: 1/4 to 2 photons (para),
  3/4 to 3 photons (ortho, sharing the energy in a random plane). The rate (`PS_RATE`,
  about 100 fm/c) is a display choice; real lifetimes are 10¹³ times longer. Only
  same-flavor pairs annihilate (muonium does not).
- **Muon decay** μ⁻ → νμ e⁻ ν̄e (and its conjugate) is a weak decay (section 14),
  per unit of the muon's own time, so fast muons live longer.
- **Tau decay** is weak too (section 14): τ⁻ → ντ plus e⁻ ν̄e, μ⁻ ν̄μ, π⁻, ρ⁻, K⁻, K*⁻
  or three pions (ρπ), the τ⁺ the mirror.

## 13. Atoms (electron shells)

![Atoms](docs/images/atoms_wide.png)
*The atoms preset: nuclei with their electron clouds, free electrons, and atomic photons in the color of their wavelength.*

A free charged lepton that comes within 4 fm (`R_CAP`) of a nucleus of the opposite
charge, with fewer bound leptons than its charge, is captured (`CAP_RATE`) into a
quantum level and stops being a point particle: e⁻ and μ⁻ by nuclei, e⁺ and μ⁺ by
antinuclei (antiprotons and antineutrons), so antihydrogen and antihelium form like
hydrogen and helium.

- **Levels** E(n) = −13.6 eV·(m/m_e)·Z_eff²/n², with Z_eff = |Z| minus the leptons in
  lower shells minus 0.35 per other one in the same shell (simple Slater screening;
  the nucleus is taken as infinitely heavy). Subshells (n, l) hold 2(2l + 1) identical
  leptons (Pauli; an electron and a muon do not exclude each other). Shells go to n = 5.
- **Muonic atoms.** A muon (m = 207 m_e) has levels 207 times deeper (muonic hydrogen
  1s: 2.8 keV, so its cascade emits X-rays) and orbits 207 times smaller, inside the
  electrons, which it screens like an inner shell. A bound muon decays at the free rate
  (in nature a μ⁻ in a heavier nucleus is often captured by a proton first, μ⁻ p → n
  νμ; not modeled).
- **Capture** into an excited level (n = 2–4), with a recombination photon carrying the
  binding energy; the lepton's momentum goes to the nucleus.
- **Cascades.** Excited electrons drop with dipole selection rules (Δl = ±1) at a rate
  growing as ΔE³, emitting a photon of exactly the energy difference: Lyman, Balmer
  and other lines. 2s → 1s is dipole-forbidden and goes slowly by two-photon decay, the
  energy shared randomly.
- **Absorption.** An atomic photon passing within 4.5 fm of another atom is absorbed if
  its energy matches an allowed upward transition (within 0.2%), and ionizes the atom
  if it carries more than an electron's binding energy (the electron leaves faster the
  more energy is left over). Atoms do not reabsorb their own photons. Nuclear (MeV)
  photons ionize atoms they cross.
- **Screening of free charges.** The bound leptons' charge, spread over the cloud,
  acts on free charged leptons through Coulomb's law, with the reaction on the nucleus.
- **Annihilation.** A bound lepton annihilates with its free antilepton (a positron
  meeting a hydrogen atom's electron) at `BANN_RATE = 1` per time unit inside the
  bound lepton's cloud, falling off as a Gaussian of width 1.2 fm outside it (the bare
  nucleus repels the antilepton, so it rarely gets inside). When an atom and an
  antiatom overlap, their bound electron and positron annihilate the same way. The
  photons are those of positronium decay (2 or 3, section 12).
- **Drawing.** Each bound lepton is a cloud around its nucleus, in the lepton's color
  (electron blue, positron orange, μ⁻ green, μ⁺ peach): s round (a ring for n > 1),
  p two lobes, d four, f and up six. Each lobe is a faint glassy bubble: a soft fill
  with a thin bright rim at its edge (and the radial node's ring for n > 1), like a
  hadron's halo, so a filled atom never hides its nucleus. Atomic photons are drawn as
  photons (section 11), 3.2 fm long, in the color of their real wavelength
  (ultraviolet and X-rays drawn violet). Hover shows the element
  (antihydrogen, antihelium ... for antinuclei), configuration, level energies and
  ionization energy.
- **Scale.** Real atoms are 10⁵ times larger than nuclei, so cloud radii are drawn sizes
  (nucleus radius + 1.1 fm·n^1.5 for electrons, + 0.2 fm·n^1.5 for muons), atomic
  photons (eV, keV) push on nothing, and rates are sped up to be visible. Levels and
  photon energies are real.

## 14. The weak force and decays

The weak force is a mechanism of its own (`weak.py`), like the strong and
electromagnetic forces: it changes one quark's flavor through a W boson, and every
hadron decay that energy allows follows from it. There is no hand-set decay table.

- **Vertices.** A quark changes flavor between the up type (u, c) and the down type
  (d, s, b), emitting or absorbing a W, with weight |V|² from the CKM matrix (Vud 0.974,
  Vus 0.224, Vub 0.0038, Vcd 0.221, Vcs 0.975, Vcb 0.041). The W becomes e ν̄e, μ ν̄μ,
  τ ν̄τ (or their conjugates), or a quark–antiquark pair. A charged meson's quark and antiquark can also annihilate into a
  W (π⁺ → μ⁺ νμ). A muon turns into its neutrino and emits a W (μ⁻ → νμ e⁻ ν̄e).
- **Channels** are enumerated for every species: the flavor change is applied to each
  quark in turn, the remaining quarks (plus the W's pair for nonleptonic decays) are
  grouped into the lightest hadrons, and the channel is open if the products weigh less
  than the parent. Lepton numbers come out right because the W always makes a charged
  lepton with its own family's antineutrino.
- **Rates (Fermi theory, G_F = 1.166 × 10⁻⁵ GeV⁻²):**
  - semileptonic: G_F²|V|²κ E₀⁵/(60π³) · f(m_l/E₀) / (1 + 2.2 E₀/M), where E₀ is the energy
    released, f = 1 − 8x² + 8x⁶ − x⁸ − 24x⁴ ln x is the lepton-mass suppression and the last
    factor corrects for recoil; κ = 1 + 3g_A² (g_A = 1.275) for nucleons, 2.5 for other
    baryons (rough), 1 for mesons.
  - two-body nonleptonic (the W becomes a meson): G_F²|V₁|²|V₂|² f² M³/(16π) · (2p*/M),
    with the meson decay constant f (π 130, K 156, D 212, Ds 250, B 190, Bs 230, Bc
    427 MeV); a final state that
    needs the colors rearranged (color suppressed) has weight 0.5; baryons get 2.5 (rough).
  - **The ΔI = 1/2 rule.** Nonleptonic decays of strange hadrons change isospin as an
    I = 1/2 object (measured: the I = 1/2 amplitude is 22 times the I = 3/2 one; gluon
    exchange and penguin diagrams enhance it). The naive widths above know nothing of
    this. Each channel's width is multiplied by its isospin weight, the squared
    Clebsch–Gordan coupling of the parent and an I = 1/2 spurion (I₃ −1/2 for s, +1/2
    for s̄) to the two products, summed over final isospin with one reduced amplitude
    per final isospin (guess), and normalized so that the average over the whole
    multiplet (every parent and product charge state) is unchanged. Two pions in an s
    wave have even isospin, so K⁺ → π⁺π⁰ (I = 2) gets no I = 1/2 route and keeps 1/30 of
    its naive width (the I = 3/2 part, fitted to the K⁺ lifetime). Results: K⁺ lifetime
    1.16 × 10⁻⁸ s (1.24), Λ → p π⁻ : n π⁰ = 66 : 34 (64 : 36), Γ(Ξ⁻)/Γ(Ξ⁰) = 2.1 (1.8).
  - annihilation (π → μν): G_F²|V|² f² m_l² M (1 − m_l²/M²)²/(8π), helicity suppression
    included, so π⁺ → e⁺ν is 10⁻⁴ of π⁺ → μ⁺ν.
  - muon: G_F² m_μ⁵/(192π³).
  - tau: the muon formula for τ → e ν ν and μ ν ν; one meson G_F² f² |V|² m_τ³/(16π)
    × (1 − m²/m_τ²)² (× (1 + 2m²/m_τ²) for ρ, K*, f_ρ 210, f_K* 204 MeV); the rest of the
    quark-level width 3|Vud|²(1 + αs/π) Γ_e (αs(m_τ) = 0.33) goes to ρπ.
- **Compressed time scale.** Real weak lifetimes run from 10⁻¹⁴ s (doubly charmed
  baryons) to 880 s (the neutron), far too wide to watch. The sim's rate is
  `weakN` · (Γ/Γ_n)^`weakExp`, with Γ_n the model's own neutron width: the free neutron
  decays at `weakN = 0.0005` per time unit (about 800 fm/c), and with `weakExp = 0.12`
  a pion at 0.009 and a D at 0.03. The order of lifetimes and every branching ratio are
  kept.
- **Strong decays** (K* → K π, φ → K K, Σ* → Λ π, D* → D π, ρ → π π, ...): a vacuum
  pair (u ū, d d̄ or s s̄) splits the hadron into every pair of lightest hadrons energy
  allows, weighted by (p*/227 MeV)³; the total rate is `piRate` × max(Σ weights, 1). A
  vector meson cannot decay into two identical spin-0 mesons.
- **Electromagnetic decays** at `emRate = 0.1`: M1 transitions to the lower state of the
  same quarks (Σ⁰ → Λ γ, D*⁰ → D⁰ γ, J/ψ → ηc γ, ...), each at emRate times its
  quark-model width (section 10) over Σ⁰ → Λ γ's to the power 0.5, and η, η′ → γγ at
  emRate.
- **J/ψ and Υ** (the c c̄ and b b̄ vectors) annihilate instead, with PDG branching
  fractions and their lifetimes compressed to 8 fm/c (`ONIUM_LIFE`, guess: really 2100
  and 3600 fm/c): J/ψ → e⁺e⁻, μ⁺μ⁻ (6% each), ηc γ (1.7%), γ\* → q q̄ (13.5%),
  γ g g (8.8%), otherwise g g g; Υ → e⁺e⁻, μ⁺μ⁻, τ⁺τ⁻ (2.4–2.6% each), γ\* → q q̄
  (8.8%, R times the muon pair), γ g g (2.2%), otherwise g g g. A γ\* → q q̄ is made in
  place of the heavy pair: the c and c̄ (or b and b̄) become u ū, d d̄, s s̄ (or c c̄
  from the Υ) with weight e_q², are pushed apart, and keep the parent's whole energy
  and momentum (`set_motion`), so the excited light string stretches and breaks by the
  sim's own rules (section 8). Gluons are never made as a stand-in string: the parent
  is taken out and its gluons, with its whole energy (its forces with its
  surroundings included) and momentum, go into the box at its place as a closed
  string loop (`Decays.annihilate_gluons` → `Collider.gluon_decay`; see Gluon loops in
  section 16), which the sim then breaks. The three gluons (or γ g g) of a ³S₁ state
  share its mass by the lowest-order matrix element (Ore–Powell, as ortho-positronium
  → 3γ): Σᵢ ((1 − xᵢ)/(xⱼxₖ))² on flat phase space.
- **ηc and ηb** (the c c̄ and b b̄ pseudoscalars) annihilate at their real widths (30.5
  and 10 MeV, so 6.5 and 20 fm/c): two gluons as a closed string loop (back to back in
  the parent's frame), or γγ (1.6 × 10⁻⁴, 5 × 10⁻⁵).
- **Order.** A hadron with a strong or electromagnetic channel decays only that way;
  the weak force acts on what is left (the lightest hadron of each flavor content).
- **Heavy quarkonium above open flavor.** A c c̄ or b b̄ whose invariant mass (string
  energy and internal motion) is above its lightest D D̄ (B B̄) pair does not annihilate
  like a J/ψ or Υ: it decays strongly by the channels its invariant mass opens, by phase
  space, at min(Σ rates, `piRate`).
- **Meson levels** (`weak/levels.rs`). The species above know only flavors and spins;
  an excited q q̄ is a stretched string. A level gives that string a quantum-mechanical
  identity: n, L, S, J^PC, the PDG mass and width, and decay mechanisms chosen by its
  quantum numbers. The levels: ω(782), η′(958), f₂(1270), f₂′(1525), f₀(1710);
  χc0, χc1, hc, χc2 (1P), ηc(2S), ψ(2S), ψ(3770); χb0, χb1, hb, χb2 (1P), ηb(2S),
  Υ(2S), Υ₂(1D), χb0, χb1, hb, χb2 (2P), Υ(3S), Υ(4S). Adding one is a table row.
  - **Made as a real meson of the sim**: a quark and antiquark of the level's flavor
    (u ū or d d̄ at random for isoscalars) with aligned spins for S = 1, bound, then
    stretched about their center until the rest energy is the level's mass
    (`stretch_to_mass`, bisection on the size). Collider e⁺e⁻ at ψ(2S), Υ(2S), Υ(3S) and
    ω make one at the vertex; any level can be made at rest (picker, `make_level`).
  - **Identity.** A level made as one carries a tag on its quarks (the smaller uid).
    The tag is needed because the sim's invariant mass of a stretched c c̄ swings by
    about ±150 MeV during each oscillation (string energy against relative motion with
    hadron inertia), wider than the χcJ splittings. A tagged meson is skipped by string
    breaking (section 8): it decays only by its own channels. A c c̄ or b b̄ formed some
    other way (collisions, plasma) below open flavor is given the level of its flavor and
    spin state nearest its invariant mass, if that mass is within 60 MeV of the first
    excited level or above; otherwise it is the ground state (J/ψ, ηc, Υ, ηb), whose
    decays are unchanged.
  - **Mechanisms** (PDG branching fractions; the remainder goes to the annihilation
    mode the quantum numbers allow):
    - lepton pairs for 1⁻⁻ (one virtual photon);
    - **radiative transitions** E1 (ψ(2S) → γ χcJ, χcJ → γ J/ψ, hc → γ ηc, Υ(3S) →
      γ χbJ(2P), χbJ(2P) → γ Υ(2S), γ Υ, Υ₂(1D) → γ χbJ ...) and M1 (ψ(2S) → γ ηc):
      a photon and the same quark pair with the lower level's spins, restretched to the
      lower level's mass and tagged as it, so cascades such as
      ψ(2S) → γ χc1 → γ γ J/ψ → g g g run step by step in the box;
    - **hadronic transitions** (two soft gluons or one η emitted by the heavy pair):
      ψ(2S) → J/ψ π⁺π⁻, J/ψ π⁰π⁰, J/ψ η; Υ(2S), Υ(3S) → Υ π π; Υ(3S) → Υ(2S) π π:
      the lower level plus the light hadrons as sim hadrons, by flat phase space (no
      m_ππ shape);
    - **annihilation**: C = + states (χc0, χc2, ηc(2S), χb0, χb2, ηb(2S)) into g g, C = −
      states (hc, hb, ψ(2S), Υ(nS), Υ₂(1D)) into g g g and γ g g, all as closed gluon
      loops (section 16); J = 1⁺⁺ (χc1, χb1), which Landau–Yang forbids from g g, into
      q q̄ g, made as a light q q̄ string (u, d, s equally) carrying the whole energy;
      γ\* → q q̄ for 1⁻⁻ (weight e_q²);
    - light levels: ω → π⁺π⁻π⁰ (89%), π⁰γ (8%), otherwise π⁺π⁻; η′ → η π⁺π⁻ (43%),
      η π⁰π⁰ (22%), ρ⁰γ (30%), otherwise γγ; f₂(1270), f₂′(1525), f₀(1710) and the
      heavy levels above open flavor (ψ(3770), Υ(4S)) by **strong decay through the
      sim's vacuum-pair splitting**: every two-hadron split its flavors allow, weighted by
      (p*/227 MeV)^(2ℓ+1) with the decay orbital ℓ (2 for f₂, 0 for f₀(1710)); states of
      even J may go to two identical spinless mesons (π⁰π⁰, ηη).
  - **Kinematics and rates.** The products are thrown with the level's mass in its rest
    frame (not the fluctuating invariant mass), then the hadrons' relative motion is
    scaled so the sim's energy is exact, as for every decay. Rates are the PDG width,
    with lifetimes longer than `ONIUM_LIFE` (8 fm/c) compressed to it, like J/ψ's.
  - Results, 40 decays each from rest (first decay): ψ(2S) J/ψ ππ 50%, γ χcJ 20%
    (PDG 53%, 29%); χc1 → γ J/ψ 35% (34%); χc2 → γ J/ψ 20% (19.5%); hc → γ ηc 40–55%
    (60%); Υ(2S) → Υ ππ 30%, γ χbJ 28% (26%, 18%); Υ(3S) → γ χbJ(2P) 52% (32%, small
    sample); f₂(1270) → ππ 100%; f₂′(1525) → K K̄ 78%, ηη 22% (88%, 10%); ψ(3770) →
    D⁰D̄⁰ : D⁺D⁻ 50 : 50 (PDG 52 : 41). `cargo run --release -p hepmation-engine
    --example levels` repeats this.
- **Excited hadrons.** A hadron whose rest energy is more than 30 MeV (`EXC_MIN`) above
  its PDG mass is a stretched string, as collisions leave. While the string is still
  long enough to break (excitation above σ_s·`rBreak`, 1.26 GeV) it waits and breaks
  (section 8). Below that, if its whole rest energy opens strong channels its ground
  state lacks (an excited c c̄ above the D D̄ threshold), it decays by them at
  min(Σ rates, `piRate`). The decay log names it as the excited state it is, with its
  mass, e.g. "π⁰* (640 MeV) → π⁰ π⁰": an excited u ū string piece, not a pion.
- **Execution.** Every 4 steps (`DEC_EVERY`) each hadron decays with probability
  rate·dt/γ (time dilation). The decaying quark changes flavor in place; new hadrons
  and leptons are created with 2- or 3-body phase-space momenta in the parent's rest
  frame (the available energy is the parent's invariant mass from its energy and
  momentum with hadron inertia, section 3: PDG mass, excitation and internal motion),
  boosted by its velocity P/E; the products, the parent's own quarks included, move
  as a whole. The hadrons' relative motion is then scaled (`set_motion`) so that their
  energy as the sim counts it (rest energy, which is higher for a product still
  stretched, plus motion with hadron inertia, plus the change in the forces with
  neighbors) is what the decay gave them; a decay that cannot be paid that way waits.
  Energy and momentum are exact. The decay flashes on the stage and is listed in the
  stage's decay log.
- **Nuclear β decay.** Nucleons linked closer than 4.5 fm (`R_NUC`) form a nucleus of
  A nucleons and charge Z (antinucleons an antinucleus, treated the same way). The
  energy a β decay releases includes the change of the nucleus' binding. For A = 3
  and 6–20 it is the measured mass difference of the two isobars (`Q_ISOBAR` in
  `weak.py`, from the AME mass excesses), so tritium β⁻ decays (Q = 18.6 keV), ³He and
  ¹⁴N are stable, ¹⁴C β⁻ decays, and ¹¹C, ¹³N, ¹⁵O and ¹⁸F β⁺ decay with their real
  Q-values. A nucleus makes at most one weak decay (or capture) per decay pass, since
  each Q-value is computed for the nucleus as it was. Elsewhere it is the semi-empirical mass formula, B(A, Z′) − B(A, Z), with
  its Coulomb (0.711 Z(Z − 1)/A^⅓), symmetry (23.7 (N − Z)²/A) and pairing (±11.18/√A)
  terms (the volume and surface terms do not change). So a free neutron β⁻ decays, and
  a deuteron and ⁴He are stable. The sim's own nuclear forces are not accurate
  at the MeV scale of these Q-values (they lack the Fermi-sea symmetry energy, and a
  single nucleon's energy jiggles by about 10 MeV), so they cannot decide it. The
  difference between the binding change the sim's forces give and the formula's is
  paid to or taken from the other nucleons' motion, so energy stays exact; a decay that
  cannot be paid for does not happen.
- **Electron capture**, p e⁻ → n νe, by a proton of a nucleus whose atom holds 1s
  electrons (positrons for an antinucleus: p̄ e⁺ → n̄ ν̄e). It is open when the nuclear
  mass difference plus the electron's mass is positive, so also below the β⁺ threshold
  (⁷Be decays only this way). Width per proton: allowed transition with the
  free-nucleon matrix element (Fermi + Gamow–Teller, a guess for nuclei), G_F² |V_ud|²
  κ/2π · n_1s |ψ_1s(0)|² q², with |ψ_1s(0)|² = (Zαm_e)³/π and q the neutrino energy
  (⁷Be comes out about 2 times fast). It adds to the proton's β⁺ width; the total is
  compressed like every weak rate and split between the two by their true widths. The
  bound electron is removed and its 0.511 MeV joins the energy.
- **Muon capture**, μ⁻ p → n νμ, for a bound muon in an s level (n_1s scaled by 1/n³). The
  width is Primakoff's formula Z_eff⁴ · 170 s⁻¹ · (1 − 3.125 (A − Z)/2A), which includes
  the Pauli blocking of the new neutron; Z_eff from a fit to tabulated values (C, O and
  Ca come out within 20% of the measured 3.8 × 10⁴, 1.0 × 10⁵ and 2.6 × 10⁶ s⁻¹). Capture
  and decay share the muon's compressed total rate in their true ratio, so in hydrogen
  0.04% of muons are captured and in oxygen 20%, as in nature. A random proton of the
  nucleus turns into a neutron and the neutrino carries off about 100 MeV; the
  difference between the sim's own binding change and the measured one comes out of
  the neutrino. The new nucleus is often unbound and sheds a neutron (muon capture on
  ⁴He gives ⁴H). `tests/test_capture.py` checks both captures and their mirrors.
- **Neutral kaons: mixing and CP violation.** The weak force turns a K⁰ (d s̄) into a
  K̄⁰ (s d̄) and back through box diagrams, so the states with definite mass and
  lifetime are K_S = (p K⁰ + q K̄⁰)/N and K_L = (p K⁰ − q K̄⁰)/N, with p = 1 + ε,
  q = 1 − ε and ε = 2.228 × 10⁻³ e^(i 43.5°) (PDG). Each neutral kaon carries the two
  amplitudes (c_S, c_L), starting as pure K⁰ or K̄⁰ when it forms. Between decays each
  amplitude evolves as exp(−(i m + Γ/2) t) in the kaon's proper time, so the K_S part
  dies away and a K⁰ beam becomes K_L. The quarks show the flavor (d s̄ or s d̄) with the
  larger probability, so a kaon visibly flips between K⁰ and K̄⁰ (counted as
  strangeness flips) and settles where the K_L leaves it. Rates: Γ_S is compressed like
  every weak rate; the K_L/K_S lifetime ratio, 570 in nature, is shown as its square
  root, 24 (with `weakExp` it would be 2, and the K_L would hardly outlive the K_S;
  display choice); Δm = 0.474 Γ_S, so the oscillation keeps its real pace against K_S
  decay. A kaon decays at Γ_S|c_S|² + Γ_L|c_L|², through the K_S with probability
  Γ_S|c_S|² over that sum: K_S → π⁺π⁻ 69.2%, π⁰π⁰ 30.7%; K_L → π e ν 40.6%, π μ ν 27.0%,
  3π⁰ 19.5%, π⁺π⁻π⁰ 12.5%, and with CP violation π⁺π⁻ 0.20% and π⁰π⁰ 0.09% (PDG
  branching ratios, not the Fermi-theory widths above). A semileptonic decay measures
  strangeness: it decays as K⁰ (π⁻ e⁺ ν) or K̄⁰ (π⁺ e⁻ ν̄) with the flavor
  probabilities at that moment, so the K_L gives slightly more positrons than
  electrons, 2 Re ε/(1 + |ε|²) = 3.2 × 10⁻³ (measured 3.3 × 10⁻³). The slider
  `cpViol` (`Photons, electrons, weak decays` section) turns ε off for an exact
  matter–antimatter mirror. `tests/test_kaons.py` checks the oscillation against the
  formula, the asymmetry and kaons in the running sim.
- **Neutral B mesons: mixing.** B⁰ (d b̄) ↔ B̄⁰ and Bs⁰ (s b̄) ↔ B̄s⁰ oscillate the same
  way, but their two mass states have nearly equal widths, so a B made as B⁰ is found
  as B⁰ with probability cos²(Δm t/2) and as B̄⁰ with sin²(Δm t/2), t its proper time.
  x = Δm/Γ is kept at its real value against the compressed lifetime (0.770 for B⁰,
  26.8 for Bs⁰, which flips 27 times per lifetime), so the time-integrated mixing
  χ = x²/2(1 + x²) is 0.19 and 0.50 as measured. Each carries the species it was made
  as and its clock; its quarks show the more likely flavor (counted as B
  oscillations), and it decays as B⁰ or B̄⁰ by those probabilities at that moment.
  No CP violation in B decays.
- **Nuclear decays beyond β** (`nuclear.py`), for the nuclei above (nucleons within
  4.5 fm that the sim's forces hold together), and antinuclei alike. The gold ring
  drawn around a nucleus uses the same grouping (any baryons within 4.5 fm), one ring
  per nucleus at the edge of a ball with its nucleons' rms radius:
  - **α, proton and neutron emission.** Open when the Q-value from measured binding
    energies is positive (A ≤ 20, AME values; the mass formula above): ⁸Be → α α
    (Q = 0.09 MeV), ⁵He → α n, ⁵Li → α p, ⁹B → ⁸Be p. A light nucleus that does not
    exist (²He, ⁴H, ⁷He, ...) sheds its excess nucleon (Q = 1 MeV, guess). Width:
    ħv/2R (one try per crossing, v the outgoing speed, R = 1.2(A_d^⅓ + A_x^⅓) fm) times
    the Gamow factor exp(−2G), G the WKB integral under the Coulomb barrier out to the
    turning point Z_x Z_d e²/Q; neutrons have no barrier. Checks: ²³⁸U 1.3 × 10⁻³⁸ MeV
    (3.2 × 10⁻³⁹ measured), ⁸Be 0.7 eV (5.6 eV). The cluster (the outermost nucleons
    of each kind along a random direction) is moved out just past the nuclear force's
    range and given the relative energy Q less the Coulomb energy still between it and
    the daughter (it emerges from under the barrier), momentum kept. The sim's own
    energy change is settled with the daughter's motion. Beyond ⁴He the sim binds
    nuclei about 3 MeV per nucleon too tightly (⁸Be 78 MeV against 56.5; no shells), more
    than the motion can pay: then the heat bath settles the difference, and with the
    bath off there is no decay, so energy stays exact.
  - **γ emission.** A nucleus' excitation is taken as twice the kinetic energy of its
    nucleons' motion about their common center (virial theorem for small oscillations;
    the zero-point energy is in the potential), but at most the Fermi-gas value
    E* = (A/8 MeV) T², T read off that motion as K_rel = (3/2)(A − 1) T (guess):
    classical nucleons keep kT per degree of freedom, far more than a real nucleus at
    that temperature holds. A ²⁰Ne droplet in the 1.2 MeV bath so has E* ≈ 4 MeV, not
    70. It emits a photon carrying 40–100% of
    it (guess for a cascade through levels) with the Weisskopf E1 width
    0.068 A^⅔ E³ eV; the energy and recoil come out of the nucleons' motion, so a hot
    nucleus cools step by step.
  - **Rates.** Particle emission is compressed against the strong scale,
    `piRate`·(Γ/117 MeV)^`weakExp` (117 MeV the Δ width piRate stands for), γ against
    the M1 scale, `m1Rate`·(Γ/Γ(Δ → N γ))^`weakExp`, both capped at `piRate`: ⁵He goes
    at piRate, ⁸Be about 10 times slower.
- The panel's `Photons, electrons, weak decays` section holds `weakN`, `weakExp`,
  `emRate` and `cpViol`.

## 15. Antimatter (C symmetry)

Every rule treats an antiparticle as its particle with all charges reversed (charge
conjugation, C): quark ↔ antiquark with the anticolor, e⁻ ↔ e⁺, μ⁻ ↔ μ⁺, ν ↔ ν̄.

- **What that covers.** Color and string forces (antiquark color arrows point the other
  way, so every product of two charges is unchanged), string flips and breaking, the
  nuclear force and pion processes between antinucleons (sections 9 and 10), Δ̄ → N̄ π and
  M1 decays, hadron Coulomb forces, lepton forces and positronium, atoms (positrons
  and μ⁺ bound to antinuclei, section 13), weak decays (every channel table has its
  mirror; n̄ → p̄ e⁺ νe), nuclear β decay of antinuclei, and electron and muon
  capture (p̄ e⁺ → n̄ ν̄e, p̄ μ⁺ → n̄ ν̄μ).
- **Spawning.** The spawn table lists matter only (plus the self-conjugate π⁰, ρ⁰, J/ψ,
  Υ, γ). The **Antimatter** switch above it makes every button place the antiparticle
  (p̄, n̄, Δ̄, π⁻ for π⁺, K⁻ for K⁺, e⁺ for e⁻, ν̄ for ν, ...); the buttons relabel.
  `Sim.spawn(name, x, y, anti=True)` does the same in code.
- **Decays mirror exactly.** An antihadron's decay channels are its hadron's channels
  conjugated, listed in the same order, so the same random number picks the mirror
  channel. Which quark of a hadron a decay acts on, which daughter keeps which spin
  (the heavier flavor first) and where the daughters are placed all follow the
  flavors, not whether a quark is matter or antimatter. A flavor-neutral meson (π⁰, ρ⁰,
  J/ψ, Υ, ...) is its own antiparticle; its two members are ordered by their permanent
  ids, and when that order puts the antiquark first, the products are conjugated.
- **Mirror test** (`tests/test_antimatter.py`). Seventeen scenarios (Δ decays, ⁴He
  binding, pion–nucleon, hydrogen, muonic hydrogen with the muon decaying, a positron
  on hydrogen, muonium, hadron weak decays, nuclear β decay, B mesons, the Λb decay
  chain, the Υ, the τ, n n̄ annihilating from rest, K⁺K⁻ annihilating, neutral kaons
  oscillating and decaying, with `cpViol` off) are each run
  from the same
  random seed as built and with every particle replaced by its antiparticle, on one
  thread so that random numbers come in a fixed order. The two runs must move the
  same (positions and velocities agree to rounding error, at most 0.01 units seen),
  count the same events and decays at the same times, and have exactly opposite
  ledgers (Q, B, Le, Lμ, Lτ, S, C, B′).
- **CP violation** is in the neutral kaons only (section 14): with `cpViol` on, K⁰ and
  K̄⁰ mix with ε ≠ 0, so a K_L sometimes decays to two pions and favors positrons. Every
  other decay rate and branching ratio is exactly the same for the mirror particle
  (CP violation in B decays is not modeled).

## 16. The collider

![Z decay hadronizing](docs/images/z_b.png)
*e⁺e⁻ → Z → q q̄ at 91.2 GeV in slow motion: the shower's strings break into hadrons inside the sim while the two jets fly apart.*

![J/ψ event](docs/images/jpsi_a.png)
*e⁺e⁻ at the J/ψ peak (3.097 GeV), just after the beams meet: the J/ψ has decayed at the vertex and its light hadrons are flying out.*

The **Collider** scene (`collider.py`) shows two beams meeting at the center of the
box, at a chosen center-of-mass energy √s, with the box walls as the detector. It has
three modes: e⁺e⁻ beams, pp beams and custom beams.

- **Energy range.** e⁺e⁻ at √s = 0.6–500 GeV (the ρ, ω, φ, the ψ and Υ families, open
  charm and bottom, the Z, W pairs, Z pairs and the Higgs), pp at √s = 2.2–1000 GeV
  (soft collisions, and W, Z, H and top pairs from hard parton collisions), custom
  beams at 0.6–1000 GeV (raised to the two beams' masses when below).
- **e⁺e⁻ → γ\*/Z → f f̄.** The beams (drawn as two dots arriving over 5 fm/c) annihilate
  into a virtual photon or a Z. Which final state appears is drawn from the
  cross sections at √s (all Born level, PDG constants: G_F, M_Z = 91.1876, M_W = 80.377,
  M_H = 125.25 GeV, sin²θ_W = 0.23153):
  - **fermion pairs** e⁺e⁻, μ⁺μ⁻, τ⁺τ⁻, νν̄ (three flavors, invisible) and u ū, d d̄,
    s s̄, c c̄, b b̄: σ = N_c 4πα²/3s [Q² − 2Q g_Ve g_Vf Re χ + (g_Ve² + g_Ae²)(g_Vf² +
    g_Af²)|χ|²], χ = √2 G_F M_Z²/(4πα) · s/(s − M_Z² + i M_Z Γ_Z): the photon, the Z
    and their interference. g_V = T₃ − 2Q sin²θ_W, g_A = T₃. Quarks get 3 colors and the
    QCD factor 1 + αs/π (αs = 0.118) above 20 GeV; c and b open at 2M_D and 2M_B with
    the threshold factor β(3 − β²)/2; u, d, s open above 1.1 GeV (below, the resonances
    dominate). α runs from 1/137 to 1/128.9 at the Z (a log interpolation, approximation).
    Γ_Z is the sum of the partial widths, 2.48 GeV (measured 2.4955). e⁺e⁻ → e⁺e⁻ has only
    its s-channel part (no Bhabha scattering). Below the Z, R = σ(hadrons)/σ_μμ is 2
    for u d s, 10/3 with charm, 11/3 with bottom.
  - **resonances**, Breit–Wigner 12π/s · M²Γ_eeΓ/((s − M²)² + M²Γ²) with PDG masses and
    widths (ρ, ω, φ, J/ψ, ψ(2S), ψ(3770), Υ, Υ(2S), Υ(3S), Υ(4S)). The narrow ones
    (J/ψ, ψ(2S), Υ(1S–3S)) are narrower than the beam energy spread (3 × 10⁻⁴ √s), so
    their area 6π²Γ_ee/M² is spread over that Gaussian, as real machines see it.
    ψ(3770) and Υ(4S) lie just above the D D̄ and B B̄ thresholds and are wide.
  - **W⁺W⁻ and ZZ** from the cross sections measured at LEP 2 (161–207 GeV) and the
    standard-model predictions above (WW 17 pb at 200 GeV, 7.5 pb at 500; ZZ about 1
    pb), interpolated (input data, not computed).
  - **Higgsstrahlung e⁺e⁻ → Z H**, Born formula G_F² M_Z⁴/(96πs) (v_e² + a_e²) √λ (λ +
    12M_Z²/s)/(1 − M_Z²/s)²: 237 fb at 250 GeV (the standard model, about 240 fb).
  - **Top pairs e⁺e⁻ → t t̄** above 2 m_t = 345 GeV (m_t = 172.57 GeV), by the same γ\*/Z
    formula as the other quarks: 0.84 pb at 400 GeV, 0.69 pb at 500. The QCD Coulomb
    enhancement just above threshold is not modeled. The Z is too light to decay to
    t t̄, so the top does not enter its width.
- **Initial-state radiation (e⁺e⁻).** A beam electron radiates photons before it
  annihilates, so the collision happens at s′ = s(1 − x). x is drawn from the
  exponentiated first-order Kuraev–Fadin spectrum G(x) = βx^(β−1)(1 + 3β/4) − β(1 − x/2),
  β = (2α/π)(2 ln(E/m_e) − 1) (0.108 at the Z), times σ(s′). The Z peak comes out
  lower than the Born one and grows a radiative tail above it (radiative return to the
  Z). The photon (energy xE/2) flies off along the beam and the event text names it;
  the collision system's small recoil along the beam (x²E/8) is left out. R shown and
  scanned is the Born R, as experiments publish it after unfolding the radiation.
- **The top quark decays at the vertex.** It lives 5 × 10⁻²⁵ s (0.15 fm/c), too short to
  form a hadron, so each top decays where it is made, t → W⁺ b (|V_tb| ≈ 1), in its rest
  frame, boosted; the W decays as below. Color flows from each top to its b, so the b
  and b̄ form one string, fragmented like any other. The b gets the sim's quark mass
  (330 MeV) rather than 4.8 GeV, so the string carries exactly the energy given to it.
- **W, Z and H are particles.** Each W, Z and H (and the Z or γ\*/Z of a single
  fermion pair above 20 GeV) is a particle with a 4-momentum, drawn as its propagator line
  with its name: a finite plane wave along its 3D flight, 5.2 fm long and tapered at
  both ends like a photon's (section 11), the Z a cyan sine (wavelength 0.9 fm), the W
  an orange sawtooth (0.7 fm) whose ramps lean along its flight for a W⁺ and against
  it for a W⁻. The H and flying quarkonia are glowing labeled discs. Each moves with velocity p/E and decays where it is after a lifetime drawn from
  its proper lifetime ħ/Γ (Z 0.079 fm/c, W 0.095 fm/c, H 48 fm/c), dilated by γ = E/M;
  its products start there with the boosted momenta. A W or Z from a collision at rest
  decays within a fraction of 0.1 fm, so it is seen only as a flash; a fading ring
  marks every decay point for 1.6 fm/c (display only). A fast one flies visibly: a Z
  of 1 TeV kinetic energy goes γβcτ ≈ 0.9 fm on average (`tests/test_bosons.py`). The
  Higgs, with its 4 MeV width, flies several fm. In the collider a boson that reaches
  the walls decays there (the box is about 10¹³ times smaller than a real detector);
  elsewhere the box wraps around. Bosons from a boson (H → W W\*) fly on from its
  decay point. The top decays at once (its b and b̄ share a string), and its W flies.
  In pairs the two bosons fly apart (one off its mass shell just below threshold).
  Bosons feel no forces (the W's charge is carried in the ledger but not coupled to
  the electric field, approximation), and they are made on their pole mass.
  - **Free bosons.** The spawn table's W⁺, Z and H place a boson anywhere (Antimatter
    on: W⁻); a drag launches it with the launch energy. Its decay mode is drawn when it
    decays, and the decay is logged with the others (top left).
  - W → e ν, μ ν, τ ν (1 each) or quark pairs u d̄, u s̄, u b̄, c d̄, c s̄, c b̄ (3(1 + αs/π)
    |V|² each): branching ratios 10.8% per lepton, 67.5% hadrons.
  - Z → the fermion pairs above, by their partial widths.
  - H → b b̄ 58%, W W\* 21%, g g 8%, τ τ 6%, c c̄ 3%, Z Z\* 3%, γ γ 0.2%, Z γ 0.15%,
    μ μ 0.02% (LHC Higgs working group). In H → V V\* the off-shell boson's mass is
    drawn from its propagator times phase space. H → g g is two gluons back to back,
    handed to the sim as a closed string loop (Gluon loops below).
- **Hadronic final states.** A quark pair from a γ\*, Z, W or H is a real string of
  the sim. Up to 3 GeV of string mass, it starts as a quark and antiquark 0.3 fm apart,
  flying apart with the exact energy, and stretches and breaks by the sim's own rules
  (section 8). ρ → u ū or d d̄ and φ → s s̄ strings have aligned spins. A J/ψ or Υ made in e⁺e⁻ is a real meson of the sim: a bound
  c c̄ or b b̄ at rest at the vertex, which the decay engine then decays (section 14:
  gluons as a closed string loop, a lepton pair, γ\* → q q̄, or ηc γ). The event counts it as
  hadronic whatever it later does. ψ(2S), Υ(2S), Υ(3S) and ω are made the same way, as
  meson levels of the sim stretched to their mass (section 14, Meson levels), and decay
  there by their transitions (ψ(2S) → J/ψ π π, γ χcJ, ...) and annihilation. The states
  above open flavor:
  - ψ(3770): a c c̄ meson of the sim at rest at its ground size with the resonance's
    mass in its motion, decayed at once by the sim's strong-decay engine, which picks
    D⁰D̄⁰ or D⁺D⁻ by phase space (about 60 : 40; PDG 52 : 41, plus 7% light hadrons);
  - Υ(4S): the same with b b̄, giving B⁺B⁻ or B⁰B̄⁰ by phase space (PDG 51 : 49).
    String flips are held off for 32 fm/c (`HOLD_RES`) while the slow pair separates,
    or it would regroup into η_c (η_b) and a light meson.
- **Parton shower (gluons).** Before a quark pair from a boson (or a b b̄ from top
  decay) hadronizes, it radiates gluons: the color-dipole cascade of the Ariadne
  program, slider `shower` (on). The chain q g g … q̄ is a set of color dipoles, one
  between each pair of color neighbors. Each dipole of mass √s radiates a gluon of
  transverse momentum p⊥ and rapidity y (in its rest frame) with density
  (N_c α_s(p⊥²)/2π) dp⊥²/p⊥² dy, |y| < ln(√s/p⊥), times the matrix-element weight
  (x₁^n₁ + x₃^n₃)/2 (n = 2 at a quark end, 3 at a gluon end, x the ends' energy
  fractions); α_s runs at one loop with Λ₅ = 88 MeV (α_s(M_Z) = 0.118). All dipoles
  compete, the hardest emission wins (Sudakov veto algorithm), and the cascade goes
  down in p⊥ from √s/2 to 0.5 GeV (`PT0`), where the Lund strings take over. An emission
  splits its dipole in two with exact massless 3-body kinematics, the end with the
  larger energy fraction keeping its direction. A Z → q q̄ makes about 6 gluons; 4-momentum
  is exact (`tests/test_collider.py`). A gluon is a kink on one string, as in the Lund
  picture (on unless a scene sets the parameter `kinks` to 0): each gluon is a color–anticolor pair (the large-N_c
  picture), an antiquark ending one string piece and a quark starting the next, sharing
  its momentum, so the string is a chain of pieces, one per dipole. All ends get the
  sim's quark mass by scaling momenta in the string's rest frame, and a piece lighter
  than its lightest meson plus 50 MeV joins its lighter neighbor. Three- and four-jet
  events follow. Strings lighter than 1.25 GeV do not shower.
- **Gluon kinks.** The chain goes into the box as one string (`Collider.add_chain`):
  each piece is a meson of the sim, back to back along its own axis at its ground-state
  size, and each piece starts where the last one ended, so a gluon's two halves sit on
  the same spot; the chain is centered on the vertex. The two halves are held together
  by the adjoint string, of tension 9/4 σ (`SIG_ADJ`, Casimir scaling; smoothed below
  0.1 fm), a force between the two hadrons (so hadron inertia applies) whose energy is
  booked with the other forces between hadrons. The gluon then moves as one kink
  pulled back by the strings on both sides, which it stretches as it flies out, so the
  string pieces grow with the gluon's energy and not with their own small masses. A
  piece ending on a kink makes its Lund hadrons at its free quark end (section 8); a
  piece between two kinks breaks at either end. A kink ends when neither hadron at it
  can still break (its string plus what its internal energy can stretch it, past
  `rBreak`), or when both halves end up in one hadron: the adjoint string's energy goes
  into the two hadrons' relative motion, exactly; the same happens just before a hadron
  holding a half leaves through the detector walls. A gluon never vanishes: its halves
  cannot annihilate (q q̄ annihilation, π⁰ → γγ, π weak decay and antiquark absorption in
  nuclei all skip them), and a hadron holding one does not decay until the kink has
  ended. Up to 256 kinks (`MAXBOND`). Kinks are drawn as gluon curls (see Gluons under the app section).
  A piece of the chain that cannot be placed sends the whole chain back to being placed
  piece by piece (`add_fast`).
- **Gluon loops.** Anything that decays into gluons alone (J/ψ, ψ(2S), Υ(1S–3S) →
  g g g or γ g g, ηc, ηb → g g, H → g g) hands them to the sim the same way, with no
  per-state rules: the gluons, in color order, are one closed color loop, a color
  singlet with no quark ends ('g' items, `Collider.gluon_items`; any new process only
  has to list its gluons' 4-momenta). The loop showers as a ring of gluon–gluon dipoles
  (the same cascade, `shower_loop`, n = 3 at every end, the dipole from the last gluon
  back to the first included), then is cut at every gluon into string pieces
  (`loop_pieces`): gluon k's quark half starts piece k, gluon k+1's antiquark half ends
  it, and the last piece ends on gluon 1. Ends get the sim's quark mass as in the
  shower, and a piece lighter than its lightest meson plus 50 MeV joins its lighter
  neighbor (absorbing the gluon between them); a loop left with one piece is a plain
  q q̄ string. A cascade whose ends do not fit the loop's mass is redrawn (4 tries),
  then the bare gluons are used. `add_chain` places the loop like a chain, bending the
  layout so the last end comes back onto the first, and bonds that last pair too, so
  g g g is a triangle of three pieces and three kinks and g g a doubled string between
  two kinks. From there the kinks, string breaking and decays are the sim's own.
- **Who fragments a string.** Every q q̄ string up to 2 TeV (`W_FRAG`, above every
  beam energy) is left to the sim, which breaks it by its own rules (section 8), at any
  speed. That includes every
  piece of the shower, each put in the box at the vertex with exactly its energy and
  momentum (`Collider.add_fast`): its quark and antiquark sit back to back along its
  axis at the meson's ground-state size, and their motion is solved for with hadron
  inertia, the piece's invariant mass going into their motion. Its overlap energy with
  what is already at the vertex (core, Coulomb, Pauli) is paid from that motion; if it
  cannot be, the piece starts up to 1.6 fm further along its line of flight. Only a piece lighter
  than a meson cannot be placed (it makes two mesons at once, below). Lund is left only
  as a fallback: a piece the sim cannot place, a string with a diquark end, a soft pp
  collision whose sim exchange fails. With the shower on, every e⁺e⁻ string above 3 GeV
  (`W_SHOWER`) goes through the shower first. Z events at 91 GeV, e⁺e⁻ at 250 GeV and pp
  up to 1 TeV (soft and hard) make no pre-hadrons in tests; e⁺e⁻ at 500 GeV made 2 in 6
  events (a piece that could not be placed).
- **Lund warning.** Whenever Lund makes a hadron (a pre-hadron, below), the event
  tracker shows an amber line "⚠ Lund fallback: N hadrons made by Lund, not the sim
  (reason)", and outside collider mode a banner at the top of the stage, for about 5 s
  (300 frames) after the last one. The Collider panel's setting `lundWarn` (on by
  default) silences it. The count is `Sim.counts['lund']`.
- **Lund fragmentation.** A string handed to Lund (above) is fragmented at birth by the
  Lund string model, with the
  standard parameters of the Pythia 8 event generator (borrowed, not fitted here):
  - In the string's rest frame, hadrons are split off alternately from the quark and
    the antiquark end. Each takes a fraction z of the remaining light-cone momentum from
    f(z) ∝ z⁻¹(1 − z)^a exp(−b m_T²/z), a = 0.68, b = 0.98 GeV⁻², with the Bowler factor
    z^(−r_Q b m_Q²) for a c or b end (r_c = 1.32, m_c 1.5 GeV; r_b = 0.855, m_b 4.8 GeV),
    so heavy quarks keep most of their momentum.
  - Each new q q̄ pair from the vacuum is u ū, d d̄ or s s̄ in the ratio 1 : 1 : 0.217
    (tunneling), with a Gaussian transverse momentum of σ = 0.335 GeV per direction,
    equal and opposite for the pair.
  - The meson is a vector or a pseudoscalar in the ratio 0.5 (u, d), 0.55 (s), 0.88
    (c), 2.2 (b), with its PDG mass.
  - **Flavor-neutral mesons.** A u ū or d d̄ pseudoscalar is π⁰ (1/2), η (0.263) or η′
    (0.237), and s s̄ is η (0.475) or η′ (0.525): the quark content of the physical
    states at the mixing angle −11.3°. Pythia's extra suppression keeps an η with
    probability 0.6 and an η′ with 0.12 (otherwise a new vacuum flavor is drawn). A u ū
    or d d̄ vector is ρ⁰ or ω, half each (ideal mixing); s s̄ is φ. The sim's η is its
    s s̄ pseudoscalar species. ω and η′ are not species of the sim, so they are made as
    their decay products where they form, with their PDG branching fractions (ω →
    π⁺π⁻π⁰ 89%, π⁰γ 8%, π⁺π⁻; η′ → π⁺π⁻η, ρ⁰γ, π⁰π⁰η, ωγ, γγ). Both decay within 1000
    fm/c, long before a real detector.
  - **Baryons.** With probability 0.081 (`P_QQ`, Pythia's diquark : quark ratio) the
    vacuum gives a diquark–antidiquark pair instead. The hadron split off is then a
    baryon (or antibaryon) and the string end becomes a diquark, whose next hadron, at
    once, is the antibaryon (or baryon). A baryon is spin 3/2 with probability 0.15
    (`DEC_FRAC`, guess near the LEP Δ : p ratio), or always for three equal flavors. If
    the second baryon does not fit, the first is taken back and that break is redone as
    a q q̄ pair. A Z → q q̄ string gives about 1.2 baryons and antibaryons, 0.4 η, 0.6 ω
    and 0.07 η′ (LEP: about 1.0 p and p̄, 1.0 η, 1.0 ω, 0.15 η′ per event).
  - It stops when what is left is below 0.9 GeV (`W_STOP`, guess, chosen so that little
    is left to the sim's slower breaking) or the next hadron would not fit; that middle piece stays a string of the sim, with exactly the leftover energy
    and momentum (placed like a shower piece), and breaks by the sim's rules. A leftover
    piece with a diquark end, or one too light to place, moving faster than 0.3 c
    instead makes its last two mesons at once, flying apart along its axis with
    Gaussian p⊥. 4-momentum is conserved exactly.
  - **Inside-out formation.** Each hadron split off (and each hadron of a ψ, Υ or
    resonance decay) leaves the vertex as a pre-hadron, drawn as a faint dot, moving
    with its velocity p/E. After its formation time it becomes a hadron of the sim
    where it then is, moving as a whole with p/M (a baryon as an r g b triangle 1 fm
    across). The formation time is the proper time τ₀ = 1 fm/c dilated by γ, but no
    later than when it is 0.4 fm + 0.8 fm · asinh(p/M) from the vertex (guess), so slow
    hadrons form first, near the vertex, and fast ones within 6 fm. The ledger counts
    pre-hadrons' quantum numbers as in the box. Nothing appears out of nowhere: every
    hadron can be followed back to the vertex.
- **pp.** Two protons fly head-on from 16 fm apart, aimed within 1.2 fm of each other.
  If they pass within 1 fm (`R_X`, a cross section of about 31 mb, near the real
  inelastic 30–40 mb), at closest approach one quark of each changes hadrons (a color
  exchange, the dual-parton picture of a soft inelastic collision). That leaves two
  strings, each a quark of one proton against the diquark of the other.
  - **At every energy** (`SIM_PP` = 2 `W_FRAG`, above every beam energy) the exchange
    happens in the sim itself: the struck quark changes hadrons, so each proton becomes a
    stretched baryon of the sim, its two remaining quarks (the diquark) on one side and
    the other proton's quark flying away on the other. The energy the exchange changes is
    paid from the six quarks' motion (or the exchange is undone), and the strings break
    by the sim's own rules (section 8; baryon legs break by Lund's rules too), so there
    are no pre-hadrons. Charged tracks per interacting collision (a third of them pass
    through with 2 tracks): 9.8 at 60 GeV (20 events; about 14 in the ones that break up;
    ISR about 12 to 13), 19.5 ± 1.2 at 500 GeV (80 events; 22% pass through with 2
    tracks, 24.6 in the rest) and 18.5 at 1 TeV (8 events, before the flip and detector
    changes of section 6 and above; UA5 about 29 and 35, non-single-diffractive). There are no multiple parton interactions, so the shortfall grows with
    energy.
  - **Fallback** (the sim exchange cannot be paid for, both strings heavier than
    `W_SOFT`, 3 GeV): Lund, with the warning. Each struck quark takes a momentum fraction
    x drawn from the valence shape x^−0.4(1 − x)^3.8 of the parton densities below; the
    four pieces move along the beam and sum exactly to the two protons' 4-momenta at the
    real √s, and the diquark end makes the leading baryon.
  - **Lighter strings** (below `W_SOFT`, or when Lund cannot close them) also stay in the sim, stretched between the receding
    remnants, and break by the sim's own rules. The energy the exchange changes is paid
    from the protons' motion (or the exchange is undone).
  - String flips are held off for 3.2 fm/c (`HOLD`) so the strings do not simply flip
    back. Protons that miss pass through (elastic, recorded as a miss).
- **pp hard collisions** (`hard.py`). A colliding pair is, with probability
  `ppHard` (default 0.25), drawn from the hard parton collisions instead, a trigger:
  real ones are rare (a W in 1 of 10⁷ collisions at 1 TeV, the Higgs in 1 of 10¹¹), and
  the event text gives σ and that ratio. A parton of each proton (momentum fractions x₁,
  x₂) meets with mass² x₁x₂s:
  - **Parton densities.** x f(x) = N x^a (1 − x)^b at a fixed scale Q ≈ 100 GeV (guess;
    no evolution): u_v a = 0.6, b = 3.8 and d_v 0.65, 4.8 normalized to 2 and 1 quarks;
    the sea (ū : d̄ : s : c = 1 : 1.15 : 0.65 : 0.3, each quark equal to its antiquark)
    a = −0.38, b = 11, carrying 20% of the momentum; the gluon a = −0.5, b = 5.5 with the
    rest (47%). The shapes were set so the W and Z cross sections match the data below.
  - **Cross sections** σ = Σ ∫dx₁dx₂ f_i(x₁) f_j(x₂) σ̂_ij at leading order times a K
    factor: q q̄′ → W, σ̂ = (π√2/3) G_F M_W² |V_ij|² δ(ŝ − M_W²); q q̄ → Z, the same with
    M_Z and g_V² + g_A²; g g → H, σ̂ = π²Γ(H → g g)/(8M_H) δ(ŝ − M_H²); g g and q q̄ → t t̄
    by the Combridge formulas with α_s(m_t) = 0.108. K = 1.25 (W, Z), 2.8 (H), 1.45 (t t̄),
    the last two set to the 13 TeV values. Narrow width: the bosons are made at their
    masses. At 1 TeV: W⁺ 5.2 nb, W⁻ 2.3 nb, Z 1.8 nb, H 0.31 pb, t t̄ 0.034 pb; inelastic
    σ 51 mb (Donnachie–Landshoff total × an elastic share rising from 0.17 to 0.27,
    guess).
  - **The event.** The process is chosen by σ (or only W, Z, H or t t̄: the buttons
    "pp: all by σ", W, Z, H, t t̄), then the parton channel and x₁ from the luminosity.
    The boson (or the t t̄ pair, isotropic in its frame) is made at the vertex with the
    parton pair's longitudinal motion and decays as in e⁺e⁻ (showered and
    fragmented).
  - **Initial-state radiation (pp).** The colliding partons radiate gluons before they
    meet, which gives a W, Z or H transverse momentum. pT is drawn from the Sudakov
    factor (no emission harder than pT up to the boson mass Q), exp(−∫ dk²/k² (C α_s(k²)/π)
    (ln(Q²/k²) − B)), with C = 4/3, B = 3/2 for quarks and C = 3, B = 1.92 for gluons and
    running α_s, plus a Gaussian intrinsic motion of the partons in the proton (1 GeV,
    guess). Medians: Z 5 GeV, H 10.6 GeV (measured Z about 6). The remnants take the
    recoil. t t̄ pairs get none. The remnants fly on with the rest of their protons' momentum: a
    valence quark taken leaves its two partners, which take the quark left over by the
    other proton's sea antiquark as their third (a baryon string stretched between the
    remnants); two sea partons leave a quark and an antiquark, one with each remnant (a
    meson string); two gluons leave color octets, made as one quark of each proton
    changing partners. Charge and baryon number are exact; the energy is balanced on
    the remnants' motion. `tests/test_hard.py` checks σ against data and one event of
    each kind.
- **Custom beams.** Any two of e⁻, e⁺, μ⁻, μ⁺, τ⁻, τ⁺, p, p̄, n, n̄, π⁺, π⁻, K⁺, K⁻, Λ,
  D⁰, B⁺, J/ψ, Υ, γ, Z, W⁺, W⁻ and H (beam A flies right, B left) are made as real
  particles of the sim, 16 fm apart, aimed within 1.2 fm, with the momenta of the
  chosen √s in their center of mass. At closest approach:
  - a charged lepton and its own antilepton annihilate (point-like, every crossing)
    with the e⁺e⁻ generator above at that √s, initial-state radiation with the beam
    lepton's mass, and lepton universality for the resonances. μ⁺μ⁻ and τ⁺τ⁻ also make
    the Higgs in the s-channel: σ = 4π Γ_ℓℓ Γ_H/((s − M_H²)² + M_H²Γ_H²), 4π/M_H² ·
    BR(H → ℓℓ) = 68 pb at the peak for muons (BR 2.18 × 10⁻⁴; literature about 70 pb),
    averaged over the beam spread; a muon collider's design resolution of 0.003% per
    beam gives a √s spread of 2.7 MeV, lowering the peak to 39 pb (literature: a factor
    1.7). The e⁺e⁻ Higgs coupling is scaled by (m_e/m_μ)² and is negligible;
  - two nucleons (p, n) use the pp generators: soft Lund or the sim's exchange, and
    hard collisions only for p p (the parton densities are the proton's);
  - any other two hadrons collide if the impact parameter is inside the disc of their
    inelastic cross section, from the additive quark model: σ = 32/9 mb × w_A × w_B,
    where w sums the hadron's quark weights (u, d 1; s 0.6; c 0.25; b 0.1), fitted to
    pp (32 mb). This gives π p 21, K p 17, π π 14, p Λ 28, Λ Λ 24, J/ψ p 5 mb. A baryon
    and an antibaryon annihilate: each quark takes a random antiquark of the other,
    giving it its color, and the three q q̄ strings stretch and break in the sim. Any
    other pair swaps one quark of the same kind (soft color exchange), leaving two
    strings. In both, each quark keeps its momentum under its new inertial weight
    and the energy change is paid from the quarks' motion. If a beam has already
    regrouped on the way in (the sim's own string flips, common for p p̄), that counts
    as the collision and nothing is added. Outside the disc the pair passes;
  - a photon on a hadron collides by vector-meson dominance (section on photons): the
    photon hits if its path passes within the radius of σ(γ h), and otherwise the log
    gives the distance, σ and reach (and says so when √s is below m_ρ + m_h, where no
    vector meson can be made);
  - anything else (a Z on a proton, a lepton on a hadron, ...) is left to the sim's own
    forces and rules, and the log says so.
  - Luminosity (`lumi`, default 0): 10^lumi particles per crossing instead of one; the
    sim shows the one that interacts. This multiplies each cross section's area by
    10^lumi (the reach by 10^(lumi/2)) for the custom beams only: hadron pairs, nucleon
    pairs (the 1 fm exchange reach) and the beam photon. Real γ p (0.115 mb) against the
    beams' 1.2 fm aim (a 45 mb disc) hits once in about 400 shots at 0; at 2 (×100) about
    one in four, at 3 or more nearly always.
  `tests/test_bosons.py` checks the Higgs peak, the custom pairs and the free bosons.
- **Detector.** A hadron center, charged lepton or photon that reaches the walls (a
  1.5 fm margin, 0.6 fm in depth) is recorded and taken out of the box. The ledger
  counts what was carried out (Q, B, S, C, B′), so it still balances. Each event lists
  what reached the walls and two charged multiplicities: the charged particles at the
  walls, and the tracks a real detector would count. A real detector sits meters
  away, so short-lived hadrons have decayed before reaching it; each hadron at the
  walls counts its mean number of charged decay products from PDG branching fractions
  (`TRACKS` in `collider.py`; K⁰_S and Λ products counted, as at LEP; a b hadron 5.0, a
  c hadron 2.6 when not listed). For the same reason a hadron that reaches the walls
  while its string can still break (it can stretch past `rBreak`, or it is more than
  `EXC_FIN` above its ground state) first finishes breaking there
  (`Collider.finish_breaks`): the same Lund splits the kernel uses (`lund_split_meson`,
  `lund_split_leg`, energy and momentum exact) are repeated until no piece can break,
  and every piece is counted. Fast string pieces otherwise reach the walls (40 fm from
  the vertex) with their breaks unfinished, since their clocks run slow by γ.
- **Controls** (the panel's Collider tab opens this scene; its Collider section): e⁺e⁻,
  pp or Custom beams, the √s slider (log scale), − step / + step (e⁺e⁻: 5 MeV below 12
  GeV, 1 GeV above; pp and custom: 10%), Fire, Auto-fire (the next event once the box
  is empty and every boson and pre-hadron is done) and Clear. For e⁺e⁻: the R scans. In every mode,
  the **resonance picker**: every resonance and hadron the engine knows (the meson
  levels of section 14, every species of the tables, Z, H, WW, ZH, t t̄), grouped by family
  (Electroweak, Light unflavored, Strange, Charm, Charmonium, Bottom, Bottomonium, light,
  charm, bottom and doubly/triply heavy baryons) and searchable by name in Greek or Latin
  spelling ("psi(2s)", "chi_c1", "lambda_c"), by quark content or by J^PC. A pick shows
  its mass, quantum numbers, width and decay mechanisms, and offers: e⁺e⁻ at √s = M for
  the 1⁻⁻ states and the Z (the old jumps), μ⁺μ⁻ beams at m_H for the s-channel Higgs,
  and "Make at rest" (with Repeat): the state at the vertex at rest, a level stretched to
  its mass or a species in its ground state (antibaryons too), which the sim then decays. For pp: jumps to the √s of real machines (19.4 SPS,
  62 ISR, 200 RHIC, 630 SppS, 900 LHC injection), the hard-collision trigger `ppHard`
  and the process buttons; W or Z raise √s to at least 500 GeV and H or t t̄ to 1000
  GeV, where they are common enough to trigger on. For custom: ◂ / ▸ pick beams A and B
  (`colA`, `colB`), jumps to √s = m_Z and m_H, Swap, `ppHard` and the luminosity `lumi`
  (log10 of the factor, 0 to 4). And the parton shower
  switch `shower`. The info box at the top right shows
  √s and, from the second event on, the event counts (hadrons, μμ, ττ, νν, WW, ZZ, ZH,
  t t̄) with the hadron/μ⁺μ⁻ ratio, its statistical error and the expected one (t t̄
  counts as hadronic, as in a measured R), and the mean charged multiplicity at the
  walls and after decays. Under it, in every mode, the **event tracker** follows the
  latest event step by step: "beams closing in" until they meet, then the time since
  the collision (fm/c), the event (e.g. e⁺e⁻ → Z → b b̄ jets), a resonance or boson
  made and not yet decayed, how many q q̄ pairs string breaking has made since the
  collision, the hadrons there are now (count and the commonest species), the colored
  pieces still on strings, and what reached the walls. The decays themselves are
  listed top left (section 17), each with its time after the collision. In pp it shows the soft and hard event counts, the
  inelastic and hard cross sections at √s and the mean multiplicity. For custom beams
  it shows the pair, the crossings and event counts, and for a lepton pair the
  annihilation cross section and its s-channel Higgs part.
- **Scans.** Scan 0.6–6 GeV, Scan φ, Scan J/ψ, Scan ψ(2S) (3.6–3.85), Scan Υ
  (9.43–9.49), Scan Υ(1–4S) (9.4–10.65), Scan Z (86–96) and Scan 10–200 plot R = σ(hadrons)/σ_μμ(photon only) against √s (bottom right, log scale)
  with the model's line. Scan points are drawn at the vertex level, without
  fragmentation: at each energy the hadronic event count is Poisson with a luminosity
  worth 400 QED muon pairs, and R = N_had/400, as a real scan normalizes by its
  measured luminosity. The Z peak stands at R ≈ 4000.

## 17. What is conserved

| Quantity | Kept? |
|---|---|
| Color | Exactly |
| Electric charge, baryon number | Exactly |
| Lepton numbers Le, Lμ, Lτ | Exactly, each family separately (counting neutrinos that left the box) |
| Strangeness S, charm C, bottom B′ | By the strong and electromagnetic forces; the weak force changes them by ±1 |
| Momentum | Yes with the pairwise thermostat or none, except what photons and neutrinos carry out of the box (measured: unchanged to 3 decimals over 1000 steps with the bath off). Langevin does not keep it |
| Energy | At every event: flips, string breaking (inside hadrons and on loose strings), annihilation, decays (Δ → N π as a boosted two-body decay), photon emission, Lund fragmentation, all with hadron inertia. Between events the integrator keeps it within a few percent. A 91 GeV Z → q q̄ event, showered and hadronized entirely by the sim, keeps its energy to 0.06% on average over its first 12 time units (at most 0.2% in 30 events), counting rest, kinetic and inter-hadron (core, Coulomb, Pauli) energy; with the shower off, to 0.2%. The thermostat exchanges energy with the bath by design. Nuclear decays the sim's overbound nuclei cannot pay for take the difference from the bath, so with the bath off they do not happen (section 14) |
| Angular momentum | Not tracked (spin is a label) |

With flavor on, the top left of the stage shows the ledger Q, B, Le, Lμ, Lτ, S, C, B′: each
total, and when neutrinos have left, the part still in the box and the part carried
out. Lone quarks carry thirds. `Sim.ledger()` returns the same numbers. Under it are
the last six decays, newest first, colored by force: strong orange, weak violet,
electromagnetic yellow (in the collider with their time after the latest collision).
The Display buttons Ledger and Decay list show or hide each part.

## 18. Checks against data

| Quantity | Model | Real |
|---|---|---|
| Pion q–q̄ distance | 0.62 fm | about 0.8 fm (quark model) |
| Hyperfine splittings ρ−π, Δ−N, Σ⁰−Λ, Σ*−Σ, B*−B (MeV) | 636, 304, 75, 198, 41 | 636, 294, 77, 193, 45 |
| M1 widths Δ → N γ, ρ → π γ, Σ⁰ → Λ γ (keV) | 344, 131, 9.2 | 660, 68, 8.6 |
| Λ separation energy B_Λ of ⁵ΛHe, ⁴ΛH, ³ΛH (MeV) | 3.0, 2.3, 1.5 | 3.12, 2.16, 0.13–0.41 |
| Proton quark-core rms radius | 0.62 fm | 0.5–0.6 fm (quark core) |
| Deuteron binding | 2.20 MeV | 2.22 MeV |
| ⁴He binding | 28.2 MeV | 28.3 MeV |
| Singlet pn, nn, pp | unbound | unbound |
| A = 20, Z = 10 | B/A 8.8–9.5 | ²⁰Ne 8.03 |
| Positronium | twice hydrogen's size, half its binding | same |
| Hydrogen levels, lines | −13.6 eV/n², Lyman α 10.2 eV | same |
| Muonic hydrogen 1s | 2.81 keV | 2.53 keV (reduced mass) |
| e⁺e⁻ R below / above charm | 2, 10/3 (input) | about 2.2, 3.6 (with αs corrections) |
| e⁺e⁻ hadron/μμ ratio at 4.5 GeV | about 3 measured in the sim | R ≈ 3.6 |
| Z width Γ_Z | 2.48 GeV | 2.4955 GeV |
| Z: hadronic / μμ width, invisible width | 20.8, 498 MeV | 20.77, 499 MeV |
| σ(e⁺e⁻ → hadrons) at the Z peak | 41.5 nb (Born, no radiation) | 41.48 nb (unfolded) |
| σ(e⁺e⁻ → hadrons) at the Z peak, with ISR | 30.3 nb | 30.4 nb (as measured) |
| σ(e⁺e⁻ → Z H) at 250 GeV | 237 fb | about 240 fb (standard model) |
| W → hadrons | 67.5% | 67.4% |
| e⁺e⁻ tracks (charged, after decays) at 5.5 GeV | 3.7 | about 5 |
| e⁺e⁻ tracks at 10 GeV (u, d strings, shower on) | 6.6 | about 8 |
| e⁺e⁻ tracks at 30 GeV (u, d strings, shower on) | 10.5 | about 13 |
| e⁺e⁻ tracks at 91 GeV (the Z), shower on (u, d strings) / off | 16.5 / 10.7 | 21.0 |
| e⁺e⁻ tracks at 250 GeV | about 16 | about 28 |
| Z: η, ω, η′, baryons + antibaryons per u ū string | 0.4, 0.6, 0.07, 1.2 | per event: 1.0, 1.0, 0.15, about 2 |
| pp charged multiplicity at √s = 18.8 GeV | 7.8 (12 events, the sim's own exchange) | about 7.7 at 20 GeV |
| pp charged multiplicity at 200, 500 GeV, 1 TeV | 14, 19.5, 18.5 (all in the sim; 200 GeV and 1 TeV measured before the flip and detector changes; 22% of collisions at 500 GeV pass through with 2 tracks, 24.6 without them) | 21, 29, 35 (UA5, non-single-diffractive; 29.4 at 546 GeV) |
| J/ψ → g g g, Υ → g g g charged multiplicity (closed gluon loop, before weak decays) | 3.5 (12 decays), 3 to 5 (before the flip and detector changes) | 3.9 (BESIII, J/ψ → hadrons), about 10 |
| K_L semileptonic charge asymmetry | 3.23 × 10⁻³ | 3.32 × 10⁻³ |
| B⁰, B_s mixed decay fraction χ_d, χ_s | 0.20, 0.40 in a 20-decay test (0.19, 0.50 by formula) | 0.19, 0.50 |
| Λ → p π⁻ : n π⁰; Γ(Ξ⁻)/Γ(Ξ⁰) | 66 : 34; 2.1 | 64 : 36; 1.8 |
| ²³⁸U α width, ⁸Be → α α width (MeV) | 1.3 × 10⁻³⁸, 7 × 10⁻⁷ | 3.2 × 10⁻³⁹, 5.6 × 10⁻⁶ |
| pp → Z: median boson pT | 5 GeV | about 6 GeV |
| σ(pp → W⁺) · B(ℓν), σ(W⁻) · B at 13 TeV | 12.4, 8.1 nb | 11.83, 8.79 nb (ATLAS) |
| σ(pp → Z) · B(ℓℓ) at 13 TeV | 1.87 nb | 1.98 nb |
| σ(pp → W⁺ → e⁺ν), σ(W⁻ → e⁻ν̄) at 510 GeV | 111, 42 pb | 117, 43 pb (STAR, 500 GeV) |

`tests/test_collider.py` checks the electroweak numbers, that Lund fragmentation and
the parton shower keep 4-momentum (u, s, c, b strings at 5, 91 and 500 GeV, and quark–
diquark strings), the rates of baryons, η, ω and η′, that a Z event starts with √s in
the box and keeps it while it hadronizes, and that a Lund pp event keeps baryon number
and charge. `tests/test_hard.py`
checks the pp cross sections and events, `tests/test_kaons.py` the neutral kaons and
B mixing, `tests/test_spin.py` the hyperfine splittings and M1 widths,
`tests/test_bosons.py` the ψ and Υ resonances, the μ⁺μ⁻ → H peak, custom beams and free
W, Z and H.

Fit runs: 3000–5000 steps at T = 0.005 and 0.02 (0.1 and 0.4 MeV), two seeds.

**Weak lifetimes** (from the model's widths Γ, before the time compression of section
14; the only fitted number is the I = 3/2 weight, set by the K⁺):

| Hadron | Model | Real | Main channels (model) |
|---|---|---|---|
| π± | 2.66 × 10⁻⁸ s | 2.60 × 10⁻⁸ s | μν 99.99%, eν 10⁻⁴ |
| K± | 1.16 × 10⁻⁸ s | 1.24 × 10⁻⁸ s | μν 58%, ππ 19%, π e ν 15% |
| n | 692 s | 879 s | p e ν̄ |
| Λ | 2.36 × 10⁻¹⁰ s | 2.63 × 10⁻¹⁰ s | p π⁻, n π⁰ |
| Σ⁺ | 2.02 × 10⁻¹⁰ s | 0.80 × 10⁻¹⁰ s | p π⁰ |
| Σ⁻ | 1.30 × 10⁻¹⁰ s | 1.48 × 10⁻¹⁰ s | n π⁻ |
| Ξ⁻ | 0.93 × 10⁻¹⁰ s | 1.64 × 10⁻¹⁰ s | Λ π⁻ |
| Ξ⁰ | 1.93 × 10⁻¹⁰ s | 2.90 × 10⁻¹⁰ s | Λ π⁰ |
| Ω⁻ | 1.0 × 10⁻¹¹ s | 8.2 × 10⁻¹¹ s | Ξ π, Λ K |
| D⁰ | 7.8 × 10⁻¹³ s | 4.1 × 10⁻¹³ s | K⁻π⁺, K̄⁰π⁰, K e ν, K μ ν |
| D⁺ | 9.1 × 10⁻¹³ s | 10.4 × 10⁻¹³ s | K̄⁰π⁺, K̄⁰ e ν, K̄⁰ μ ν |
| Ds⁺ | 6.9 × 10⁻¹³ s | 5.0 × 10⁻¹³ s | |
| Λc⁺ | 2.7 × 10⁻¹³ s | 2.0 × 10⁻¹³ s | |

## 19. Known departures

- **Classical.** Quarks and nucleons are point particles with definite position and
  momentum; zero-point and Pauli terms are potentials standing in for wavefunctions.
  Spin is a label along one axis.
- **Constituent quarks.** Every quark has 330 MeV inside a hadron, s, c and b included;
  hadron masses are taken from data rather than coming out of the dynamics, and
  hadrons move with those masses.
- **Fitted nuclear layer.** The nuclear force is meson exchange (π, σ, ω) with
  physical masses, but g_ω is fitted at twice the Bonn value and the zero point, Pauli
  and three-nucleon terms are fitted stand-ins for quantum effects; none of it is
  derived from quarks. ²⁰Ne is overbound by about 1 MeV per nucleon.
- **Baryon strings** use the centroid instead of the Steiner point (up to 15% longer).
- **Rates** of positronium, muon and atomic processes are sped up to be visible.
- **Toy electron mass** (33 MeV) and display-scale atoms (section 13).
- **Spin:** the color-magnetic term is a fixed contact strength per species, with no
  mass dependence of the hadron's size, so splittings of heavy-light and heavy-heavy
  systems come out low: φ−η 270 MeV (472), D_s*−D_s 85 (144), J/ψ−η_c 27 (113),
  Υ−η_b 3 (62). The M1 widths use quark magnetic moments and the sim's own sizes, so
  Δ → N γ is half and ρ → π γ twice the data.
- **Hypernuclei:** ³ΛH is bound by 1.5 MeV against 0.13–0.41: the Λ binds a deuteron
  too strongly compared with ⁴He.
- **Weak sector:** lifetimes are compressed (section 14). The ΔI = 1/2 rule is a
  normalized isospin weight, not dynamics; the Ω⁻ is 8 times too fast and the Σ⁺ 2.5
  times too slow (it has no n π⁺ channel); Ξ⁻/Ξ⁰ is 2.1 against 1.8. Neutral kaon
  decays use measured branching ratios, the K_L/K_S lifetime ratio is shown as 24
  instead of 570, and a kaon's mixing state (or a B's) is lost when a string flip
  regroups its quarks; there is no K_S regeneration in matter and no neutrino
  interactions
  (their cross sections, about 10⁻⁴⁴ cm², would never act in a box tens of fm across).
  Nuclear β Q-values outside A = 3 and 6–20 come from the semi-empirical mass formula,
  rough for light nuclei. Electron and muon capture use the free-nucleon matrix element
  and Primakoff's fit, not nuclear structure.
- **Not in the model at all:** neutrino masses and oscillation (they act over
  kilometers), CP violation outside the neutral kaons, and the real electron mass
  (atoms would be 10⁵ times the box). Gluons exist only as kinks on strings (shower
  emissions and gluon loops), never as free particles in the box.
- **Collider:**
  - **Multiplicity.** A Z gives 16.5 ± 0.4 charged tracks against 21 in data (64 u or
    d events; shower and kinks on, no ISR, weak decays off, the 800-unit box), every
    string hadronized by the sim with Lund's rules at each break (section 8). For
    comparison, the same strings fragmented by this code's Lund alone (Pythia's
    parameters, each shower piece on its own, no sim) give 18.1, and a single unshowered
    91 GeV string gives 10.7 in the sim against 10.6 by Lund: the sim's breaking matches
    Lund's, and most of what is left is in the shower (it stops at 0.5 GeV and merges
    pieces lighter than a meson) and in the remaining flips among slow hadrons. η, η′ and baryons come out at about half the LEP rates. Initial-state radiation in
    pp is one effective emission that sets the boson's pT; its gluons are not made.
  - Lund is only a fallback (with the warning). Its parameters are Pythia's, not tuned
    to this model; hadrons it makes fly out as pre-hadrons and form after a guessed
    formation time, and feel no forces before they form.
  - pp at every energy uses the sim's own exchange and string breaking. There is no
    diffraction and no multiparton interactions, so high-energy pp gives too few
    hadrons. Hard pp
    collisions use fixed-scale toy parton densities and leading-order cross sections
    with K factors (W, Z within 10% of data at 13 TeV and RHIC); the bosons have no
    width, there are no QCD
    dijets, and t t̄ is made as one color-singlet b b̄ string. The remnant strings take
    their energy balance from the remnants' motion.
  - e⁺e⁻: Born-level electroweak cross sections with exponentiated initial-state
    radiation (the collision system's recoil along the beam is left out), no Bhabha
    scattering, WW and ZZ from tables;
    bosons decay isotropically in their frame (no spin correlations); hadronic
    transitions between quarkonium levels use flat phase space (no m_ππ shape) and
    χc1, χb1 → q q̄ g is a straight light string (no gluon kink); f₂(1270) gives
    π⁺π⁻ : π⁰π⁰ about 1 : 1 instead of the isospin 2 : 1 (the vacuum-pair splitting
    knows no isospin); gluon loops from J/ψ and Υ give fewer hadrons than data (J/ψ → g g g: 3.5 charged
    against 3.9; Υ → g g g: 3 to 5 against about 10), like low-mass q q̄ strings in the
    sim, and can gain about 1% energy in their first steps (outside forces pulling single
    quarks of fast-moving pieces under hadron inertia; also seen without kinks); the J/ψ and Υ live 8 fm/c instead of 2100 and 3600, and their lepton-pair
    decays still count as hadronic events in the tallies.
  - W, Z and H are made on their pole masses (no Breit–Wigner line shape in the
    bosons themselves) and feel no forces. Custom beams have generators for a lepton
    with its antilepton and for hadron pairs (one soft exchange or a baryon-antibaryon
    annihilation, no hard scattering except p p) and photons on hadrons (VMD); bosons
    and leptons on hadrons rely on the sim's own forces. Leptons annihilate at every crossing (they are
    point-like here; the event rate is not set by a cross section).
  - Events that start with Lund-fragmented strings lose 2–3% of √s as the hadrons
    settle after they form (seen for a single string, W pairs and t t̄ alike), then
    keep their energy.
  - B and D lifetimes and branching ratios come from the crude spectator rates of
    section 14.
  - With the detector turned off (a test setting), events whose products reach the box
    edge do not keep energy well; with the detector on they are recorded there.
- **Antimatter:** the N N̄ force is only the folded one-pion Yukawa at full strength
  (section 9); the real one has a strong short-range annihilation part and spin–isospin
  structure. Slow neutral meson pairs can be stopped by the thermostat before they
  meet (section 6). CP violation only in neutral kaons (section 15).
- **Nuclei beyond ⁴He are overbound** (⁸Be 78 MeV against 56.5, ⁵He 49 against 27.6),
  so their α, p and n decays cost the sim energy it does not have: with a thermostat on,
  the bath pays the difference; with it off, they do not decay. Nuclear γ emission
  takes its excitation from the nucleons' relative motion, capped at the Fermi-gas
  E* = (A/8)T² (guess).
- **Radiation cooling:** one photon carries a hadron's whole excitation (no cascade);
  with the bath off this is slow, as it is in reality for a dilute system.
- **Debye screening** uses the perturbative m_D and a guessed density term; real QCD
  near T_c is strongly coupled.

## 20. What to add next, ranked by importance

| # | Change | Importance | Effort |
|---|---|---|---|
| 1 | Multiplicity (Z, high-energy pp) | Medium | Medium |
| 2 | Nuclei beyond ⁴He at the right binding | Medium | Medium–large |
| 3 | Size that shrinks with quark mass | Medium | Small–medium |
| 4 | Multiparton interactions in pp | Low-medium | Medium |
| 5 | Weak sector leftovers | Low | Small |

1. **Multiplicity.** Find where the Z's last 7 tracks go (the shower cutoff, merged
   pieces, regrouping at the vertex), and why pp at 500 GeV–1 TeV gives half the UA5
   multiplicity in the sim (multiparton interactions, item 4, are part of it).
2. **Nuclear binding beyond ⁴He.** ⁸Be and ⁵He are overbound by 20 MeV, so α decay
   needs the bath to pay. A shell-like Pauli term (the fourth and fifth nucleon do not
   fit in the s shell) would unbind ⁵He and ⁸Be, make α decay energy-exact with the
   bath off, and bring ²⁰Ne down.
3. **Size and quark mass.** Heavy quarks sit closer (the reduced mass sets the size),
   so their contact density, and the hyperfine splittings of φ, D_s*, J/ψ and Υ,
   should grow; one mass-dependent zero-point term would fix all four.
4. **Multiparton interactions.** Several parton pairs scattering in one pp collision
   would bring the 200 GeV–1 TeV multiplicities up to data.
5. **Weak sector.** Σ⁺ → n π⁺, the Ω⁻ rate, K_S regeneration in matter, and η–η′
   flavor mixing for the radiative and weak widths.

## 21. Browser rules (parity mode)

The original web version's rules are kept so the parity test can check this port
against the browser's JavaScript core (`tests/js_core.js`, verbatim) step for step:
a flat world (`D = 0`), Langevin thermostat, no flavor, no pions, no string-flip
hadrons, the speed cap `vmax = 6`, and the color "arrow" pair force
k·[α/(d² + ε²) + σ·taper(d)] with a core and a color-only Pauli term between every pair
of quarks within `rc = 60`. In that mode hadrons are found each frame by clustering
(bonds shorter than 2 fm with zero net color), gluon swaps pass a Metropolis test on the
pair energy, and string breaking and annihilation use `pairRate` and `annRate`.
`tests/test_parity.py` runs the check.

## 22. How it runs

![The app window](docs/images/app_window.png)
*The classic pygame window (`run.py --classic`): the stage, the control panel on the right and the three live plots under the stage.*

Computation only: nothing here changes the physics.

- **Engine API.** Everything outside the physics drives and watches it through one
  class, `color_charge/engine.py` (`Engine`): scenes, stepping, parameters by name,
  particles by permanent uid, copied snapshots, conserved totals and the collider
  controls. The Rust engine implements the same API (ENGINE_API.md).
  `tests/test_engine.py` and `tests/golden.py` (multiplicities, energy drift and
  hadron census with error bars, in `tests/golden.json`) use only it.
- **Rust-allocated state (opt-in).** With the environment variable `QCD_STATE=rust`
  and the Rust engine's Python module `hepmation` installed, the quark, photon and
  lepton arrays live in memory the Rust engine allocates (`Sim.adopt_rust_state`);
  every kernel runs on them unchanged and a seeded run is the same to the last bit.
  `tests/test_rust_core.py` checks the Rust core (state arrays, species tables,
  Philox random numbers, neighbor grid) against this engine.
- **Rust physics (opt-in).** With `QCD_PHYS=rust` (string-flip model), the whole
  string-flip step of hadrons (`hadron_kernel`: validation, flips, formation, the
  forces inside hadrons, loose-color strings and their vacuum pairs, string
  breaking by `lund_split_meson`/`lund_split_leg`), hadron inertia and the gluon
  kinks (`Sim.bond_step`, `Sim.release_bonds`) run in the Rust engine
  (`hepmation.Physics`, `Sim.use_rust_physics`). With the pair thermostat or none,
  so do the quark forces between hadrons and loose color, the gluon-kink bonds,
  the pairwise thermostat, the integrator and the step's random events (the
  force pass hands back the gluon-exchange and annihilation candidates in this
  engine's pair order and they are drawn as in `kernels.step_events`). The Rust
  side draws from Numba's own random state, so the engines share one random
  stream. The Langevin thermostat and the model without string-flip hadrons keep
  `step_kernel`, and so does the default path. Results agree with the Numba
  kernels to rounding where forces are summed (another order) and photon momenta
  (a fastmath kernel), and to the last bit for the strong events and hadron
  inertia; the golden statistics hold (`tests/test_rust_physics.py`).
- **Physics.** Every force and particle process runs in Numba kernels (`kernels.py`),
  parallel over CPU cores with a cell-list neighbor search. The bookkeeping between
  kernels is in Numba too where it was costly (`fast.py`): grouping nucleons into
  nuclei for the atoms (`nuclei_kernel`), each hadron's species and excitation for
  the decay engine (`hadron_excitations`), and linking nucleons into nuclei
  (`components`). These give the same numbers as plain numpy, bit for bit (sums in
  numpy's pairwise order), so a seeded run is unchanged by them. The decay engine
  keeps each hadron type's strong two-body splittings, and the lightest of them, once
  worked out, and skips a hadron whose excitation is below every threshold.
  Leftover-color strings (hadron kernel, section E) find their color clusters, the
  Debye count around each and the nearest anticolor cluster with a neighbor grid of
  cells of the screening length instead of comparing every pair. The Coulomb force
  between hadrons is summed over every pair, exactly, on all cores, from packed
  copies of the charged hadrons' centers in a branch-free loop the compiler
  vectorizes; each pair's force comes out exactly opposite on its two hadrons, so
  momentum is kept, and only the order of each hadron's sum (the last bits) differs
  from a plain loop. (Grouping far hadrons into multipoles was tried and dropped: in
  a nearly neutral soup the net force is a small remainder of large cancelling
  pulls, and the multipole error was several percent of it.)
  Kernels release Python's lock while they run (`nogil`).
- **Overlap (optional).** With `--overlap` the window copies the state each frame
  (about 1 ms), steps the physics on a second thread and draws the copy meanwhile.
  Events are handled only between steps, on the live state. It helps only when
  drawing and physics take similar time and there are spare cores; on a 4-core
  machine the physics thread loses a core and waits on Python's lock, and the
  two roughly cancel, so it is off by default.
- **Compiling ahead.** Numba compiles each kernel on first use and caches it, and any
  edit to `kernels.py` makes the whole cache stale. So that a kernel first needed in
  the middle of a run (a rare decay, the first collider event) is not compiled then,
  pausing the window for seconds, the app records at exit which kernels a run called
  from Python and with which argument types (`__pycache__/kernel_signatures.pkl`), and
  at the next start two background processes (`warm.py`, lower priority) compile them
  into the cache while the window opens; the running app then only loads them. Only
  those entry kernels are compiled ahead, never a helper on its own, so the results
  are the same to the last bit. `python -m color_charge.warm` does it by hand.
- **Collider exits.** The detector check finds every hadron's center at once (members'
  wrapped offsets summed per hadron) and handles only the hadrons that left.
- **Drawing.** The window draws the stage on the GPU (`gpu.py`, moderngl, OpenGL 3.3):
  every string, ring, wave packet and quark icon is one instance of a quad, drawn in a
  few instanced calls per frame. Rings and strings are antialiased in the shader;
  quark and lepton icons are the supersampled sprites of the pygame path, packed into a
  texture atlas; zoomed in past 6 px per unit they are made at that size and drawn
  enlarged (smoothly filtered), and electron clouds past 48 px radius likewise, so
  zooming never builds ever larger images. When the atlas fills partway through a
  batch of sprites it starts over and the whole batch is packed again, so no sprite
  points at a slot another has taken (that showed as hard-edged colored boxes).
  Cluster halos are drawn by the shader. The stage keeps its two layers: the stage itself (alpha blending)
  and the glow layer of strings, rings and photons, combined with a max blend (where
  pygame overwrote) and added onto the stage. The panel, plots and header stay pygame,
  drawn offscreen and laid over the stage. Without OpenGL 3.3, or with `--cpu`, the
  stage is drawn by pygame; the scene director always draws with pygame. The glow is
  a shader pass on the GPU (threshold, 4×4 downsample, separable Gaussian blur, two
  levels, added when the stage is shown) and pygame smoothscale passes on the CPU
  (about 6 ms a 720p frame).
- **Drawing cost.** On the GPU path, flashes, nucleon rings and string legs are drawn
  as arrays in one call each (ring colors from per-species tables), and strings,
  rings, flashes, photons and leptons off the stage are skipped. Nuclei for the
  rings are linked with a grid of cells (`fast.components_within`) instead of every
  pair of baryons.
- **The Qt app.** The window (`color_charge/qt/`) runs the same App with no window of
  its own: pygame draws into surfaces only (SDL's dummy video driver), the stage fills
  a QOpenGLWidget whose OpenGL context the moderngl renderer draws into, and Qt mouse
  and key events are handed to the App's own handlers as pygame events, so every click
  and key does what it does in the classic window. The plots are drawn by pygame into
  an image. The simulation steps from a Qt timer (one frame's steps per tick, at the
  frame rate cap) and pauses while the Studio is open. Without OpenGL 3.3, or with the
  CPU renderer chosen, the stage is drawn by pygame and shown as an image.
- **Studio renders.** Each Studio run or export is a separate process
  (`studio_worker.py`) started ahead of time, so the kernels are already loaded when
  you press Run. It runs the scene exactly as `render.py` does and streams back JPEG
  frames (or writes the video), progress, errors with their line, and one event per
  director call (its start, duration, line and track) for the timeline. A stopped or
  rerun render is killed, and the live simulation is never touched.

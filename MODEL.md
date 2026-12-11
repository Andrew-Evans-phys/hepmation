# HEPmation: the physics model

This document explains what the HEPmation engine computes and why. It is written for a
physicist trained in particle physics who is not a QCD specialist. It describes the code
as it runs now and is updated together with any change to the physics. Every picture and
animation in it was made by the engine itself (`python -m hepmation.render`), and every
plot was computed from the engine's own constants (`crates/hepmation-engine/data/consts.json`).
The scripts that make them are in `docs/model/src/`.

**Contents**

1. [The model](#1-the-model-in-one-page)
2. [Units, the box and the time step](#2-units-the-box-and-the-time-step)
3. [Degrees of freedom](#3-degrees-of-freedom)
4. [Relativistic motion and hadron inertia](#4-relativistic-motion-and-hadron-inertia)
5. [Inside a hadron: the constituent-quark Hamiltonian](#5-inside-a-hadron-the-constituent-quark-hamiltonian)
6. [Between hadrons: confinement as a string-flip model](#6-between-hadrons-confinement-as-a-string-flip-model)
7. [Loose color, Debye screening and deconfinement](#7-loose-color-debye-screening-and-deconfinement)
8. [String breaking: hadronization in real time](#8-string-breaking-hadronization-in-real-time)
9. [Gluons: the parton shower, kinks and closed loops](#9-gluons-the-parton-shower-kinks-and-closed-loops)
10. [The nuclear force](#10-the-nuclear-force)
11. [Pions, photons and radiative transitions of hadrons](#11-pions-photons-and-radiative-transitions-of-hadrons)
12. [Leptons and atoms](#12-leptons-and-atoms)
13. [Decays: weak, strong and electromagnetic](#13-decays-weak-strong-and-electromagnetic)
14. [Nuclear decays](#14-nuclear-decays)
15. [The collider](#15-the-collider)
16. [Heat baths](#16-heat-baths)
17. [Conservation laws and antimatter](#17-conservation-laws-and-antimatter)
18. [Checks against data](#18-checks-against-data)
19. [Known approximations and departures](#19-known-approximations-and-departures)
- [Appendix A: parameters](#appendix-a-parameters)
- [Appendix B: one time step](#appendix-b-one-time-step)
- [Appendix C: where each mechanism lives in the code](#appendix-c-where-each-mechanism-lives-in-the-code)
- [Appendix D: reading the pictures](#appendix-d-reading-the-pictures)

---

## 1. The model

HEPmation is a **classical, relativistic molecular-dynamics simulation of constituent
quarks**, with stochastic processes layered on top for everything that is intrinsically
quantum (pair creation, decays, radiation, hard scattering).

The central idea is the **string-flip model** of confinement. Every quark belongs to a
definite color-singlet hadron (a q q̄ meson or a qqq baryon) or is "loose". The forces
between the quarks of one hadron come from an explicit internal Hamiltonian: a linear
string, one-gluon exchange, a zero-point term and a color-magnetic spin-spin term. Quarks
of *different* singlets feel no color force at all, which is what confinement means at
the level of the Hamiltonian. Color moves between hadrons only through discrete
**regroupings** ("flips") of quarks among neighbouring hadrons, decided by a heat-bath rule
on the energy. Strings that are stretched past about 1.4 fm **break** by creating a vacuum
q q̄ pair, following the Lund string model's rules step by step but in real time inside
the simulation.

On top of the quark layer sit effective layers that act on whole hadrons:

| Layer | What it is | Status |
|---|---|---|
| Quark dynamics inside hadrons | Classical equations of motion from an internal Hamiltonian | Lattice σ, fitted αs-like and hyperfine constants |
| Regrouping and string breaking | Monte Carlo moves with exact energy bookkeeping | Lund (Pythia) fragmentation parameters |
| Hadron masses | PDG masses, plus the internal excitation above the model's ground state | Input |
| Nuclear force | One-boson exchange (π, σ, ω) between baryon centers, plus Pauli, zero-point and 3-body terms | Physical meson masses, fitted couplings |
| Electromagnetism | Coulomb forces, photons as particles, radiative widths from quark magnetic moments | Mostly derived |
| Weak decays | Channels enumerated at the W vertex, Fermi-theory widths, compressed time scale | Derived (CKM, G_F, decay constants) |
| Collider | Born-level electroweak cross sections, a dipole parton shower, PDFs; final states handed to the sim | Standard formulas and borrowed tunes |

Three principles hold throughout:

1. **The sim does the hadronization.** Every string from a collision, at every energy,
   breaks inside the simulation by its own dynamics. A Lund-at-birth fragmenter exists
   only as a fallback and shows a warning when it is used.
2. **Every discrete event conserves energy and momentum exactly.** Flips, breaks, decays,
   photon absorption and collider placements all measure the participants' energy and
   momentum with the same function and restore them exactly afterwards (section 4.3).
3. **Hadrons move with their real masses.** Quarks carry 330 MeV each for the internal
   forces, but a hadron responds to outside forces like a body of its PDG mass plus its
   internal excitation (section 4.2). A pion is light, a J/ψ is heavy.

What the model is not: it has no quantum wavefunctions (zero-point and Pauli terms are
classical potentials that stand in for them), no dynamical gluon field (gluons are kinks
on strings), spin is a ±1/2 label along one axis, and weak and electromagnetic
processes are rates, not amplitudes. Section 19 lists the consequences.

---

## 2. Units, the box and the time step

The engine works in units chosen so that a constituent quark has mass 1 and the numbers
in the force loops stay near unity.

| Quantity | Sim unit | Physical value |
|---|---|---|
| Length | 1 | 0.1 fm |
| Speed of light c | 4 | c |
| Time | 1 | 0.4 fm/c = 1.33 × 10⁻²⁴ s |
| Mass | 1 (a constituent quark) | 330 MeV |
| Energy E0 = m_q c²/16 | 1 | 20.625 MeV |
| Momentum (mass 1 × speed 1) | 1 | 82.5 MeV/c |
| ħc, ħ | 95.67, 23.92 | 197.33 MeV fm |
| Temperature T = 0.1 | 0.1 E0 | 2.06 MeV |

Throughout this document physical units are used; Appendix A gives each parameter in
both.

**The box.** Space is three-dimensional and periodic in all directions. The base box is
80 × 52 × 26 fm (the depth is the `World depth` slider, 26 fm; depth 0 gives a flat 2D
world). Scenes built around one object (deuteron, nuclear droplet, nucleus collision,
collider, blank) use a box three times larger in every direction (240 × 156 × 78 fm), so
debris has room. Gas scenes (soup, mix, nucleons, plasma, atoms, positronium) keep the
base box, because their density is the point. By default the screen shows the box
head-on, projected along its depth; the camera (Appendix D) can turn it to any angle,
which changes only the picture.

**The time step.** The integrator step is dt = 0.15 × `Speed` in sim time units; at
the default speed 1 that is dt = 0.15 = 0.06 fm/c (Speed runs from 0.01 to 3.3; the app
takes one step per frame unless Settings › Advanced says more). Every stochastic rate in this
document is per sim time unit and is applied as a probability rate × dt, so changing the
speed changes only how fast the picture moves, not the physics. Some slower processes
run on a coarser schedule (Appendix B).

**Fast hadrons get substeps.** With no heat bath (the collider), a step in which some
hadron has a quark with γ > 2 is split into up to 8 substeps (`NSUB_MAX`), enough that
no two such quarks move more than 0.02 fm relative to each other per substep
(`SUB_LEN`, guess, tuned on 10 GeV jet strings). Only the quark-level parts (internal
forces, flips, breaking, hadron inertia) are substepped. Without substeps a jet's
excited mesons gained or lost up to 7% of their energy; with them, 10 GeV strings keep
their energy to about 2% and 45–500 GeV strings to about 0.5%.

---

## 3. Degrees of freedom

![Four hadrons of the sim in Letters mode](docs/model/hadrons.png)
*From left: π⁺ (u d̄), ρ⁺ (u d̄ with aligned spins), proton (uud) and Δ⁺⁺ (uuu), spawned at
rest at their ground-state sizes. Each disc is a constituent quark, colored by its
color charge (antiquarks wear the anticolor); letters give the flavor, a bar marks an
antiquark. The white pips are the spin labels. The ring around each hadron shows its
species; the gold circle marks a nucleus (the p and Δ⁺⁺ are close enough to count as
one). The ρ is visibly larger than the π, and the Δ larger than the proton: that is the
hyperfine term of section 5.*

The simulation holds five lists of particles.

**Quarks and antiquarks.** The only strongly interacting particles. Each carries
- position and proper velocity **u** = γ**v** (3D),
- color: r, g or b (antiquarks: an anticolor),
- flavor u, d, s, c or b (charges +2/3, −1/3; there is no top quark in the box: it
  decays before it could hadronize, section 15),
- a spin label ±1/2 along one fixed axis,
- the id of the hadron it belongs to, or −1 if loose,
- a permanent id and an age.

Color is represented by three unit vectors at 120° in a plane (the SU(3) weight
diagram), with an antiquark carrying the negative vector. For loose color the
interaction strength between two charges is proportional to −(**c**ᵢ·**c**ⱼ): +1 for a
quark and an antiquark of matching color, +1/2 for two quarks of different colors
(attractive, the antitriplet channel), −1 for two quarks of the same color (repulsive).
Inside a hadron the color factors are the exact singlet ones instead (section 5).

**Hadrons** are not separate objects: a hadron is the set of quarks sharing a hadron id.
A valid hadron is a q q̄ pair of matching color and anticolor, or three quarks (or three
antiquarks) of three different colors. Its **species** follows from its flavors and spin
labels, looked up in tables of 75 baryons and 48 mesons (`data/species.toml`), bottom
hadrons and doubly and triply heavy baryons included:
- *Mesons:* aligned spins give the vector (ρ, K*, φ, D*, J/ψ, Υ), opposite spins the
  pseudoscalar (π, K, η, D, ηc, ηb). u ū and d d̄ are both π⁰ / ρ⁰, s s̄ is η / φ.
- *Baryons:* three aligned spins give the spin-3/2 state (Δ, Σ*, Ω, ...); uuu, ddd, sss
  are always spin 3/2. Otherwise two equal flavors give the octet state (p, n, Σ, Ξ, Σc,
  Ξcc, ...), and three different flavors give the Λ-like state when the two lighter
  quarks have opposite spins and the Σ-like state when they are aligned.
Unmeasured doubly and triply heavy baryons (Ωcc, Ωccc, Ξbb, Ωbbb, ...) use lattice or
quark-model mass estimates.

**Leptons**: e±, μ±, τ± and the three neutrinos and antineutrinos (section 12).

**Photons**: point particles moving at c with a 4-momentum (section 11).

**Bosons**: W±, Z and H as short-lived particles with a 4-momentum (section 15).

Leptons bound in atoms are a sixth, separate record (shell occupations, section 12).

---

## 4. Relativistic motion and hadron inertia

### 4.1 Equations of motion

Each quark's state is its position **x** and proper velocity **u** = γ**v**; the
velocity is **v** = **u**/√(1 + u²/c²), so nothing reaches c. Forces change **u**,
then **v** moves **x** (semi-implicit Euler, which has the same trajectory as
leapfrog). Kinetic energy is m c² (γ − 1). The proper velocity is capped at 20 000 sim
units (a loose quark at 6.6 TeV, a pion at 700 GeV), above anything a 1 TeV collision
makes.

The time step's own error is small: an isolated nuclear droplet with no heat bath drifts
about 7 MeV in 200 time units whether dt is 0.15, 0.075 or 0.0375. What drift remains
comes from the model's discrete events, not from integration.

### 4.2 Hadron inertia (Bakamjian–Thomas style)

Inside a hadron the forces act on quarks of mass m_q = 330 MeV. But a pion should move
like a 140 MeV particle and a J/ψ like a 3.1 GeV one. The engine resolves this by
treating each hadron of k quarks as its quarks **plus a fixed binding deficit**

  δm = k m_q − M,

where M is the species' PDG mass (δm is positive for light hadrons and negative for
heavy ones). The deficit moves with the quarks' center of mass. With P_q the quarks'
total momentum and m_q* their invariant mass (from their 4-momenta),

- the hadron's momentum is P = P_q (1 − δm/m_q*),
- its inertia is m_q* − δm = M + (internal kinetic energy),
- a ground-state hadron (m_q* = k m_q) moving with proper velocity U has momentum M U and
  kinetic energy M c² (γ_U − 1).

So a ground-state hadron moves exactly like a particle of its PDG mass, while a
stretched, excited string piece moves like the relativistic quarks it is made of and
keeps its internal energy. Each step applies this in three places:

- **Internal forces** (section 5) keep P_q but change m_q*. Afterwards each hadron's
  quarks are Lorentz-boosted together to the velocity that restores its momentum.
- **Outside forces.** For every hadron whose members did not change during the step, the
  impulse **J** of outside forces is the change of P_q. The hadron's new velocity is
  (**P** + **J**)/(m_q* − δm) and its quarks are boosted to it with their motion in the
  hadron frame untouched.
- **Thermostat.** The heat bath is not a force on the hadron's mass: its friction is
  left unscaled and its noise scaled by √(k m_q/(m_q* − δm)), which keeps a hadron's
  thermal speed at √(kT/M).

### 4.3 Exact energy bookkeeping for discrete events

Every discrete event (flip, string break, decay, photon absorption, collider placement)
uses one pair of functions, `motion_state` and `set_motion`
(`strong/kinematics.rs`):

1. Before the event, measure the total energy E and momentum **P** of the participating
   bodies (each hadron is one body of mass m_q* − δm; a loose quark has mass m_q), plus
   their potential energy with every neighbor.
2. Apply the event (regroup quarks, create a pair, replace a parent with daughters).
3. Compute the new rest and potential energies. The difference must come out of (or go
   into) the bodies' relative motion.
4. With two or more bodies: scale all momenta in the group's center-of-mass frame by one
   factor λ so the energy is right, then boost the group back to momentum **P**. With
   one body: scale its internal motion to the invariant mass √(E² − P²c²). If no λ ≥ 0
   gives the right energy, the event does not happen.

This solution is exact and unique, so energy and momentum are conserved to rounding in
every event. The integrator itself conserves energy only to its order (section 17).

---

## 5. Inside a hadron: the constituent-quark Hamiltonian

![Meson potential](docs/model/meson_potential.png)
*The four terms of a meson's internal energy (left) and their sum for the π and the ρ
(right), computed from the engine's constants. The hyperfine term pulls the π in and
pushes the ρ out: their equilibrium separations are 0.63 and 0.88 fm. Past rBreak the
string may break (section 8).*

All forces between quarks of one hadron derive from one internal energy,

  H_int = Σ_strings σ L + Σ_pairs [ −F_c αs ħc / √(r² + ε²) + K_ZP ħ² / (m_q (r² + r₀²)) ] + V_hf.

**String.** σ = 900 MeV/fm (`sigmaS` = 4.37 E0 per 0.1 fm), the lattice value. A meson has
one straight string, L = r. A baryon has a Y-shaped string; the model uses the three legs
from the centroid to each quark (the true Y meets at the Steiner point; the centroid
overestimates the length by at most about 15%). The force on quark k is
−σ(**û**_k − ⟨**û**⟩), with **û**_k the unit vector from the centroid.

**One-gluon exchange.** The Coulomb term with the singlet color factors F_c = 4/3 for the
q q̄ of a meson and 2/3 for each quark pair of a baryon, αs = 0.4 (`alphaS`), softened at
ε = 0.15 fm.

**Zero-point energy.** K_ZP ħ²/(m_q(r² + r₀²)) per pair with r₀ = 0.5 fm, standing in for
the kinetic energy of a localized quark (uncertainty principle). K_ZP = 4.3 is fitted to
the meson size. Without it, Coulomb attraction would collapse the classical pair.

**Color-magnetic (hyperfine) energy.** One-gluon exchange between two spinning quarks
also couples their color-magnetic moments, as in the De Rújula–Georgi–Glashow quark
model:

  V_hf = Σ_pairs F_c C_HF ⟨**s**ᵢ·**s**ⱼ⟩ (m_u²/(mᵢ mⱼ)) · g(ρ),  g(ρ) = exp(−√(ρ⁴ + r_c⁴)/R²).

- ⟨**s**ᵢ·**s**ⱼ⟩ is the spin product of the hadron's spin state: −3/4 for the π, +1/4 for
  the ρ, +1/4 per pair for the decuplet; for the octet +1/4 for the equal-flavor pair and
  −1/2 for the others; for Λ-like states −3/4 for the light pair and 0 for the rest.
- mᵢ are the constituent masses 330 (u, d), 500 (s), 1550 (c) and 4880 (b) MeV, so heavy
  quarks barely feel the term. (Everywhere else every quark has 330 MeV; see below.)
- g is a smeared contact term evaluated at the hadron's rms quark separation ρ, with range
  R = 1.1 fm and floor r_c = ħ/(m_u c) = 0.6 fm (the quark's Compton wavelength), which
  stops the attractive pion term from collapsing the pion. Each species' coefficient is
  precomputed (`MES_HF`, `BAR_HF`).
- C_HF = 39.3 E0 (810 MeV) is fitted to the ρ − π splitting and R to Δ − N. Every other
  splitting is a prediction (figure below).

The force is −∇H_int, so different spin states have different sizes: π 0.62 fm, ρ 0.88
fm, the proton's quark separation 0.99 fm, the Δ 1.14 fm.

![Spin splittings](docs/model/hyperfine.png)
*Spin splittings from the hyperfine term. The light-quark ones work; heavy-quark ones are
too small because the model's hadron size does not shrink with quark mass (section 19).*

**Mass and excitation.** The rest energy of a hadron is

  E_rest = M_PDG + (H_int − H_int^ground),

where H_int^ground is the minimum of H_int for that species, found numerically for the
current σ and αs (and recomputed when they change). The model does not *predict* hadron
masses: it uses the measured ones and tracks only the excitation above the ground state.
Hadrons created by decays or spawning are placed at their species' ground-state size.

**Why every quark has 330 MeV.** Strings, Coulomb and zero-point terms do not know the
flavor, so the internal dynamics of a D meson are those of a light meson. The heavy
flavor enters through the PDG mass (and so the hadron's inertia), the hyperfine masses
and the decay tables. This is the largest simplification of the hadron layer.

**Gluon exchange inside a hadron** (`swapRate` 0.05 per time unit, within 1.6 fm) only
moves color labels between quarks of one hadron, with a q q̄ swap needing matching color
and anticolor. It costs no energy and is a visual representation of the color
fluctuating; q q̄ swaps run at 0.2 of the rate so a pion does not strobe.

---

## 6. Between hadrons: confinement as a string-flip model

### 6.1 No color force between singlets

Two quarks in **different color-singlet hadrons feel no color force**: the field is
confined inside each hadron. They feel only:
- a short **core** between two quarks (or two antiquarks) of the same flavor, F = 6 E0
  per 0.1 fm × (1 − r/0.8 fm)², a stand-in for Pauli exclusion (guess). There is no core
  between a quark and an antiquark (so p p̄ and K⁺K⁻ can overlap and annihilate) or between
  different flavors (nucleons are kept apart by the nuclear core of section 10);
- electromagnetism (section 11) and, for baryons, the nuclear force (section 10).

A quark of a hadron and a **loose** quark feel the diagonal one-gluon term
(αs ħc/3) × (−**c**ᵢ·**c**ⱼ)/r², the core, and a Pauli repulsion between identical quarks
(same color, flavor, spin and quark/antiquark) within 2 fm (`pauli` = 1, guess).

### 6.2 String flips (regrouping)

Color moves between hadrons through **flips**: two hadrons whose centers are within
1.6 fm try (`flipRate` = 2 attempts per pair per time unit) to regroup their quarks into
different color singlets. The possible moves are:
- meson + meson → two other mesons (the quarks swap partners),
- meson + baryon → a meson and a baryon with one quark traded,
- baryon + baryon → two baryons from the six quarks,
- baryon + antibaryon → three mesons (annihilation).

When mesons regroup, the spin labels are recoupled as well: every assignment of
up/down labels that keeps the total spin projection is a separate option (up to 128),
so π⁺π⁻ can become π⁰π⁰, η π⁰ or ρρ.

The choice among the options o (including "no change") is a **heat-bath rule**:

  P(o) ∝ exp(−(E_o − E_min)/T),  over options with E_o − E_current ≤ K_avail,

where E_o is the sum of rest energies (PDG + excitation, section 5) of the new hadrons,
K_avail is the kinetic energy available in the group's relative motion, and T is the
bath temperature (floored at 0.02 MeV, so with the bath off the lowest-energy option
wins). The chosen move's energy difference, including every cross term with neighbors,
is booked exactly with `set_motion` (section 4.3); a move the motion cannot pay for is
not made. Color labels are reassigned so every new hadron is a singlet; total color is
unchanged. If two mesons overlap closer than a ground-state meson's size, a species-
changing regroup places each new meson at its ground-state separation, so the products
are judged, and made, as ground-state hadrons rather than stretched pairs.

Two kinematic rules keep flips physical for fast hadrons:
- **Time dilation.** The attempt rate is divided by the pair's Lorentz factor: regrouping
  happens in the pair's own frame.
- **No flips between receding hadrons.** Two hadrons separating faster than 0.5c in their
  pair frame (`BETA_FLIP`, guess) do not flip. A flip reconnects overlapping strings, not
  finished hadrons leaving each other; without this rule π⁺π⁻ → π⁰π⁰ charge exchange
  among jet hadrons cost a collider event about a quarter of its tracks. Pieces still
  joined by a gluon kink (section 9) are exempt.

### 6.3 Formation and annihilation

- **Formation.** Loose quarks within 1.2 fm that make a color singlet become a new
  hadron, closest first.
- **Baryon–antibaryon annihilation** is the flip B B̄ → 3 mesons, releasing the rest
  energy difference (about 1.5 GeV for p p̄). The mesons' q q̄ then annihilate into photons
  or decay. A slow p̄ and p are pulled together by the N N̄ attraction (section 10) and
  Coulomb.
- **Meson–antimeson annihilation** is a meson flip into flavor-neutral mesons (K⁺K⁻ →
  π⁰π⁰, D D̄ → light mesons, ...).
- **q q̄ → γγ** happens only inside one meson (a flavor-neutral meson's q and q̄ at
  matching color), section 11.

![p p̄ annihilation](docs/model/ppbar_annihilation.gif)
*A 30 MeV antiproton (left) hitting a proton at rest. The quarks regroup into three
mesons (B B̄ → 3 mesons), which decay: ρ → ππ, then π⁰ → γγ (yellow wave packets) and
π± → μν (weak, listed top left).*

---

## 7. Loose color, Debye screening and deconfinement

At high temperature hadrons break up into loose quarks. Loose quarks group into
clusters; a cluster with net color is pulled by a **screened string** toward the nearest
cluster that cancels it, with energy

  U(r) = σ λ (1 − e^(−r/λ)),

linear (σr) at short range and saturating at σλ beyond the screening length λ:

  1/λ² = (m_D/ħc)² + 1/(A s)².

- m_D = g T √(N_c/3 + N_f/6), g² = 4π αs, N_c = 3, N_f = 2: perturbative Debye screening,
  so hot matter screens color.
- s is the mean spacing of other loose color near the string, within 8 fm, excluding the
  partner (ρ^(−1/3) in 3D), A = 1 (guess): a crowd of color charges screens too.
- With nothing to screen (T ≈ 0, no other loose color) λ → ∞ and the string is linear at
  any distance.

![Debye-screened string](docs/model/debye_string.png)
*The screened string for a few temperatures (no other loose color nearby).*

**String breaking on loose strings.** The vacuum supplies a pair when the energy freed by
shortening the string by 1.6 fm pays for a new hadron (a pion, or a nucleon for a diquark
end); one member forms a hadron with the cluster at this end and the other becomes the
new string end. A quark and antiquark pulled 30 fm apart break into a line of about 20
pions. A single color with no partner anywhere (one you click in) trails an infinite
string; while it moves it breaks at a rate vacRate·v/c, paying a pion's rest energy each
time.

**Deconfinement.** The loose fraction rises with temperature (mix scene in 3D after 300
fm/c: 0% at 2 MeV, 7% at 21 MeV, 35% at 62 MeV, 86% at 124 MeV, 93% at 206 MeV). Real QCD
crosses over at about 155 MeV; this classical model is only qualitative there.

| Plasma at T = 12 MeV (sim units 0.6) | After cooling to 0.8 MeV |
|---|---|
| ![Hot plasma](docs/model/plasma_hot.jpg) | ![Cooled plasma](docs/model/plasma_cooled.jpg) |

*Left: the plasma preset; strings stretch between loose clusters, mesons and baryons form
and break up. Right: the same box after the Cool ramp: hadrons, small nuclei (gold
circles), photons from π⁰ decays and leptons from weak decays.*

---

## 8. String breaking: hadronization in real time

![String breaking](docs/model/string_breaking.gif)
*e⁺e⁻ → γ*/Z → d d̄ at √s = 30 GeV with the parton shower off: one string. The quark and
antiquark fly apart, the string between them stretches and breaks repeatedly, each break
cutting off a hadron at one end; the remainder stays a stretched string of the sim and
keeps breaking. Time runs at about 1.5 fm/c per second.*

This is the heart of the collider physics. A stretched hadron breaks by **creating a
vacuum pair and cutting off a hadron at one end, following the Lund string model's rules
one break at a time**, inside the simulation.

### 8.1 Breaking a meson

A meson string longer than `rBreak` = 1.4 fm (the lattice string-breaking distance)
snaps at rate

  Γ_break = vacRate × (L − rBreak)/rBreak per time unit (vacRate = 1).

A fixed rate per unit length per unit time is the **Lund area law** (a fixed probability
per unit area of the string's world sheet, here about 0.8 per fm², close to Lund's).
Each break (`lund_split_meson`), in the meson's own frame:

1. **The pair.** u ū, d d̄ or s s̄ in the ratio 1 : 1 : 0.3 (`GAM_S`, strangeness
   suppression), or with probability 0.081 (`P_QQ_S`, Pythia's) a diquark–antidiquark pair,
   so strings make kaons, baryons and antibaryons. A new meson is a vector with
   probability 0.5 (`P_VEC`, Pythia's light-quark value); a new baryon takes the
   nucleon-like spin state where the spins allow.
2. **The cut-off hadron.** One end, picked at random, takes its partner from the pair and
   leaves as a hadron in its ground state, on its mass shell. It gets a fraction z of the
   string's light-cone momentum along the string axis (below) from Lund's symmetric function

     f(z) ∝ z⁻¹ (1 − z)^a exp(−b m_T²/z),  a = 0.68, b = 0.98 GeV⁻² (Pythia's),

   and a transverse momentum from a Gaussian of σ = 0.335 GeV per direction, taken with
   the opposite sign by the remainder.
3. **The remainder** stays a hadron of the sim: its old end and the other member of the
   pair, placed at their ground-state distance with the remaining invariant mass in
   their motion along the axis. It stretches again and breaks again later, in real time.
4. **Last step.** A remainder lighter than its own hadron plus the cut-off one plus
   0.8 GeV (`W_FIN_S`, guess) makes both hadrons at once, back to back (Lund's final
   two-body split). A meson that can no longer stretch past rBreak (L + E_int/σ <
   rBreak) but is still more than 150 MeV above its ground state (`EXC_FIN`, guess)
   splits the same way at rate vacRate/γ.

Energy (rest, motion and the forces with neighbors) and momentum are conserved exactly; a
break the string cannot pay for does not happen and is tried again later.

**The string axis** (`string_axis`) points, in the hadron's rest frame, from the rest of
the hadron to the breaking end. A string is not always stretched to its energy: a
collider string just made is a few fm long while its ends carry hundreds of GeV (a yo-yo
early in its swing), and its spatial direction is set by where the quarks happened to sit
(the impact parameter, the proton's size), not by where the energy flows. So the axis is
the sum of two unit vectors weighted by where the energy is:

  n ∝ σL · ŝ + (M − E₀ − σL) · p̂_rel,

ŝ the spatial direction (boosted to the rest frame), M the invariant mass, E₀ the ground
state, and p̂_rel the direction of the breaking end's rest-frame momentum relative to the
other quarks (each counted with the constituent mass). A slow, stretched string breaks
along its length, a fast, short one along its momentum flow.

### 8.2 Breaking a baryon

A baryon whose longest leg (centroid to quark) is longer than rBreak breaks at the same
area-law rate (`lund_split_leg`). The pair (u ū, d d̄, s s̄ in 1 : 1 : 0.217, with Gaussian
p⊥) cuts off a meson at that leg's end with Lund's z along the leg's string axis (as in
8.1, the leg's direction mixed with its quark's relative momentum); the new quark takes
the leg's place in the baryon at the corner of a ground-size triangle. The two-body last
step and the excitation rule are as for mesons. There is no diquark option on baryon
legs.

### 8.3 Fast strings: the area law in the rest frame

The world-sheet area is invariant, but the string length that the rate and the rBreak
threshold use must be a rest-frame length. For a hadron with a quark faster than 0.45c,
L is replaced by its rest-frame length, about γL (the lab length is Lorentz contracted),
capped at L + E_int/σ (the farthest its internal energy can stretch it), and the rate is
divided by γ = E/M (its clock runs slow). Without this a jet's leading meson (one quark
at almost c, its partner dragged behind) looks only 1.4 fm long in the lab and never
breaks. With it and hadron inertia, a u ū string at rest makes about 9 hadrons at 10 GeV
within 24 fm/c.

Breaking at the sim's own pace matters for the picture: a fast piece's clock runs slow,
so high-energy jets keep breaking far from the vertex (inside-out cascade), as in the
real yo-yo picture. When a hadron reaches the collider walls while it could still
break, it finishes its breaks there (section 15.6).

---

## 9. Gluons: the parton shower, kinks and closed loops

There is no gluon field in the box. Gluons enter in two ways, both from the collider and
heavy-quarkonium decays: as **kinks** on strings (radiated by the parton shower), and as
**closed color loops** (decays into gluons only).

### 9.1 The parton shower

A q q̄ pair from a γ*, Z, W or H (or a b b̄ from top decay) heavier than 3 GeV first
radiates gluons by a **color-dipole cascade** (Ariadne's algorithm), slider `shower`
(on). The chain q g g … q̄ is a set of color dipoles, one between each pair of color
neighbors. Each dipole of mass √s emits a gluon of transverse momentum p⊥ and rapidity y
(in its rest frame) with density

  dP = (N_c αs(p⊥²)/2π) (dp⊥²/p⊥²) dy × (x₁^n₁ + x₃^n₃)/2,  |y| < ln(√s/p⊥),

where the last factor is the matrix-element correction (n = 2 at a quark end, 3 at a gluon
end; x the ends' energy fractions). αs runs at one loop with Λ₅ = 88 MeV (αs(M_Z) =
0.118). All dipoles compete and the hardest emission wins (Sudakov veto algorithm); the
cascade runs down in p⊥ from √s/2 to 0.5 GeV (`PT0`), where the strings take over. Each
emission splits its dipole in two with exact massless 3-body kinematics, the end with the
larger energy fraction keeping its direction. A Z → q q̄ makes about 6 gluons; 4-momentum
is exact.

### 9.2 Gluons as kinks

In the large-N_c picture a gluon carries a color and an anticolor. The engine makes each
gluon a **pair**: an antiquark ending one string piece and a quark starting the next,
sharing the gluon's momentum, so the showered string becomes a **chain of mesons**, one
per dipole (`Collider.add_chain`). All ends get the sim's quark mass by rescaling
momenta in the string's rest frame, and a piece lighter than its lightest meson plus
50 MeV merges with its lighter neighbor.

The two halves of a gluon are bound by an **adjoint string** of tension (9/4)σ (Casimir
scaling, `SIG_ADJ`), a force between the two hadrons whose energy is booked with the
other inter-hadron energies. The gluon then moves as one kink pulled back by the strings
on both sides, which it stretches as it flies out, so each string piece grows with the
gluon's energy. A piece ending on a kink breaks (section 8) at its free quark end; a
piece between two kinks breaks at either end. A kink **ends** when neither hadron at it
can still break, or when both halves end up in one hadron; its string energy goes into
the two hadrons' relative motion, exactly. Halves of a gluon never annihilate with each
other, and a hadron holding one does not decay until its kink has ended.

![Z event](docs/model/z_event.gif)
*e⁺e⁻ → Z → d d̄ at 91.2 GeV, shower on. The showered chain is placed at the vertex as a
string of mesons joined by gluon kinks; it expands, breaks and hadronizes in the sim.
Strong and weak decays appear in the log (top left); the event tracker (top right)
counts the q q̄ pairs made by string breaking.*

### 9.3 Closed gluon loops

Anything that decays into gluons only (J/ψ, ψ(2S), Υ(1S–3S) → ggg or γgg; ηc, ηb → gg;
H → gg) hands its gluons to the sim the same way, without per-state rules. The gluons, in
color order, form **one closed color loop** (a singlet with no quark ends). The loop
showers as a ring of gluon–gluon dipoles (n = 3 at every end), is cut at every gluon into
string pieces, and is placed so that the last end returns to the first and is bonded too.
So ggg is a triangle of three string pieces and three kinks, gg a doubled string between
two kinks. For ³S₁ states the three gluons share the mass by the lowest-order matrix
element (Ore–Powell, as ortho-positronium → 3γ): Σᵢ ((1 − xᵢ)/(xⱼxₖ))² on flat phase
space.

![J/psi to ggg](docs/model/jpsi_ggg.gif)
*e⁺e⁻ → J/ψ at 3.097 GeV. The J/ψ sits at the vertex as a bound c c̄ meson of the sim
until it decays (its lifetime is compressed to 8 fm/c); here J/ψ → ggg: a closed
three-gluon string loop that breaks into pions.*

---

## 10. The nuclear force

![Deuteron](docs/model/deuteron.gif)
*The deuteron preset: a proton and a neutron held by the nuclear force inside one gold
halo. The quark pair that occasionally hops between them is a drawn virtual pion; a
charged exchange turns p n into n p (a u and a d swap nucleons).*

Two color singlets feel no color force (section 6), so the nuclear force is added as an
**effective one-boson-exchange potential between baryon centers**, the way nuclear
physics models it. It acts between nucleon centers and identically between antinucleon
centers, so an antinucleus binds exactly like its mirror nucleus. All forces derive
from potentials except the momentum-dependent Pauli term.

**Finite-size Yukawas.** Each exchange uses the Yukawa e^(−r/λ)/r folded over the two
nucleons' meson-source clouds, Gaussians with the proton's rms radius 0.84 fm, in closed
form with erfc. The result is finite at r = 0, so no hand-made core or cutoff is needed.

- **One-pion exchange**: −g_π Y(r; λ_π), λ_π = ħ/(m_π c) = 1.41 fm, out to `rPi` = 6 fm,
  g_π = 171 MeV fm (`gPi` = 83 sim units, fitted to the deuteron). Full strength only for
  p n with parallel spins (the deuteron channel); 0.7 of it (`CH_S`, fitted to ⁴He) for
  every other pair, so singlet pn, nn and pp are unbound as in nature.
- **σ and ω exchange** (Bonn / Walecka): V = ħc [−g_σ² Y(r; m_σ) + g_ω² Y(r; m_ω)]/4π, with
  m_σ = 550 MeV, m_ω = 782.7 MeV, g_σ²/4π = 8 (Bonn) and g_ω²/4π = 40 (fitted so ²⁰Ne
  holds its size; Bonn uses about 20 with a harder form factor). With these clouds the
  sum is repulsive at every distance (about 750 MeV at contact, 240 MeV at 1 fm, 14 MeV
  at 2 fm): σ + ω is the core and the pion supplies the attraction. Inside 0.73 fm
  (`R_SOC`) it continues as a straight line so the core keeps pushing at contact.

![NN potential](docs/model/nn_potential.png)
*Left: the folded meson-exchange pieces. Right: the resulting pair potential. The
attraction is shallow and sits at 2–2.5 fm; nuclei form only once the many-body terms
below are added.*

- **Zero-point energy.** Each nucleon pays Z_N ħ²/(2M(r² + (0.5 fm)²)), r the distance
  to its nearest nucleon, for the kinetic energy a localized nucleon must have
  (Z_N = 1.45, fitted to the deuteron; guess at the form).
- **Phase-space Pauli** (the quantum molecular dynamics form of Dorso et al.). Two
  nucleons of the same isospin and spin have
  V = P_N exp(−r²/2q₀² − Δp²/2p₀²), q₀ = 1.6 fm, p₀ = 120 MeV/c, P_N = 20.6 MeV.
  Both Hamilton equations act: a force −∂V/∂r and a drift d**r**/dt = ∂V/∂**p** that
  pushes identical nucleons apart in momentum, so they settle into a classical Fermi
  motion. Charge exchange (p n → n p) that would place a nucleon next to an identical one
  in phase space is suppressed by e^(−ΔV/T).
- **Saturation: a three-nucleon repulsion.** Each nucleon with a smooth neighbor count ρ
  (nucleons within about 3.6 fm) above 3.3 pays C₃ g(ρ − 3.3), g(x) = x²/(1 + x):
  quadratic at onset, linear for crowded nucleons. ⁴He (ρ = 3) is untouched. This plays
  the role of the Urbana IX force or Skyrme's t₃ term; in Walecka's model saturation is a
  relativistic quantum effect (scalar density growing slower than vector density) that
  point nucleons cannot reproduce. C₃ = 6.6 MeV, fitted to B/A of ²⁰Ne.
- **Coulomb** between all charged hadrons with the real α, smeared over 0.8 fm.
- **Capture friction.** With the pairwise thermostat, nucleons within rPi also feel a
  pairwise friction (`gamN` = 1) with matching kicks, so two nucleons that fall together
  can shed the energy and stick.

**Hyperons.** σ and ω couple to light quarks, so a baryon's σ and ω couplings scale with
its number of u and d quarks over 3 (Λ, Σ: 2/3; Ξ: 1/3). The pion couples to isospin: N
and Δ 1, Σ-like 0.8, one light quark 0.2, the Λ (I = 0) not at all. The Λ N force at long
range is two-pion exchange, −G₂π Y(r; ħ/2m_π c = 0.71 fm), G₂π fitted to B_Λ of ⁵ΛHe.
Hyperons do not count in the saturation term.

**Nucleon–antinucleon.** Under G-parity the pion exchange keeps its sign while ω exchange
turns attractive, so N N̄ has no core. Here a baryon and an antibaryon feel the folded
pion Yukawa at full strength (no σ, ω or Pauli term), which pulls them into contact where
flips annihilate them. An absorptive part W(r) = 1 GeV exp(−r²/(0.6 fm)²) (guess, the
scale of optical-model fits) annihilates an overlapping pair by rearrangement into three
mesons at rate 2W/ħ (compressed like a strong width), catching pairs the flips leave
orbiting.

**Fit.** Deuteron 2.20 MeV (2.22), ⁴He 28.2 MeV (28.3), ²⁰Ne B/A 8.8–9.5 MeV (8.03).
Nuclei beyond ⁴He are overbound (section 19).

![Nuclear droplet](docs/model/nucleus.jpg)
*The nuclear droplet preset: nucleons in one nucleus (gold ring), kept apart by the σ+ω
core and held by pion exchange and Coulomb-corrected saturation.*

---

## 11. Pions, photons and radiative transitions of hadrons

### 11.1 Pion processes between nucleons

These run every second step on the nucleons, and identically on antinucleons.
- **Drawn virtual pion exchange** (`piRate` = 0.05): a nucleon exchanges a pion with its
  nearest neighbor within rPi, with probability falling as e^(−(d − 2 fm)/λ_π). A charged
  exchange swaps a u and a d between p and n (2/3 of the time when allowed, never if it
  would make a Δ, and Pauli-blocked as above). Colors never change. The drawn q q̄ is
  display only; the binding is the Yukawa force of section 10.
- **Real pion absorption.** A real pion that stays in a nucleon cluster for `tAbs` has
  its antiquark annihilate a matching quark (p + π⁻ → n), unless that leaves a Δ.
- **Δ → N π** at `piRate`: a two-body decay in the Δ's rest frame with its invariant
  mass, boosted to the lab, so energy and momentum are exact even for a fast collider
  hadron. Δ⁺ → p π⁰ (2/3) or n π⁺ (1/3), likewise for Δ⁰. A Δ-like state heavier than
  2 GeV (`DELTA_MAX_MEV`, guess, near the end of the measured Δ* and N* resonances) does
  not decay this way: it is a stretched string, such as a pp remnant, and breaks by the
  rules of section 8.

### 11.2 Photons

Photons are point particles flying straight at c in 3D with their real 4-momentum. They
leave the box after 1.5 box lengths.

**Sources**: q q̄ annihilation and π⁰ → γγ (back to back in the rest frame, boosted), M1
and E1 transitions of hadrons, γ decays of nuclei, initial-state radiation, positronium.

- **π⁰ → γγ** at `gamRate` = 0.03 per time unit, with the pion's real mass. A u ū or d d̄
  more than 30 MeV above the π⁰ mass is not yet a pion and waits to break or settle.
- **Absorption by quarks.** A quark within 0.6 fm absorbs a photon of less than 0.5 GeV
  with probability 1 − exp(−g_abs q² dt) (q² = 4/9 for u, 1/9 for d) and flips its spin
  half the time. Its hadron takes the photon's 4-momentum; the energy beyond the recoil
  goes into internal motion (and pays any change of rest energy from a species-changing
  spin flip, π ↔ ρ). A loose quark cannot absorb.
- **Vector-meson dominance.** Above 0.5 GeV in a hadron's frame a photon is, part of the
  time, a ρ⁰, ω or φ (f_V²/4π = 2.2, 23.6, 18.4), which collides like a hadron:
  σ(γh) = 1.4 Σ_V (α/(f_V²/4π)) σ(Vh), σ(Vh) from the additive quark model (section 15.5).
  The 1.4 stands for heavier states (generalized VMD), fitted to σ(γp) = 0.115 mb at
  10–50 GeV; it gives γπ 77 μb, γΛ 100 μb, γJ/ψ 19 μb. A photon whose path passes a
  hadron closer than √(σ/π) becomes that V with the photon's momentum, made of sim quarks;
  90% of the time V and the hadron swap a quark (two strings that break in the sim), 10%
  they fly apart whole (diffractive V production).
- **Compton scattering** off free charged leptons, at the absorption rate with charge 1:
  the angle from Klein–Nishina in the lepton's rest frame, ω′ = ω/(1 + ε(1 − cos θ)),
  boosted back, energy and momentum exact.

**Virtual photons** between charges closer than 12 fm are drawn as gray ghosts (display
only, `phxRate`); the Coulomb force itself is a smooth 1/r² law.

### 11.3 Magnetic dipole (M1) transitions

Δ⁺/Δ⁰ → N γ and ρ → π γ run at `m1Rate` = 0.01 (the Δ's rate; the ρ's scaled by the
ratio of quark-model widths): one spin flips and one photon leaves, with
k* = (M*² − m²)/2M* from the invariant mass M* (rest energy, excitation and internal
motion, with hadron inertia). The widths come from quark magnetic moments
μ_q = Q_q eħ/(2 m_q c) with the constituent masses of section 5:

  Γ = (4α/3) k³ |μ_T|²,

μ_T = μ₁ + μ₂ for a vector meson, (2√2/3)(μ_a − μ_b) for decuplet → octet, and
Γ = 4α k³ ((μ_a − μ_b)/√3)² for Σ⁰ → Λγ. Model (data): Δ → Nγ 344 keV (660), ρ → πγ 131
keV (68), Σ⁰ → Λγ 9.2 keV (8.6); Σ*⁻ → Σ⁻γ nearly forbidden (U-spin), as in nature.
Rates are compressed against Δ → Nγ as (Γ/Γ_Δ)^0.5 (`EM_EXP`).

### 11.4 Electric dipole (E1) de-excitation

A hadron whose invariant mass is 1–140 MeV above its species' ground state (a vibrating
or stretched hadron, as collisions leave) radiates the excitation as one photon with
Γ = (4α/3) k³ |d|², d = Σ Qᵢ(**r**ᵢ − **R**) its quarks' charge dipole at that moment,
compressed like M1. If the motion cannot pay the whole excitation, a half or a quarter
goes now and the rest later. Above the pion mass a real hadron emits a pion instead, so
there it waits for string breaking or a strong decay.

---

## 12. Leptons and atoms

### 12.1 Leptons

e, μ, τ and their neutrinos, with lepton numbers per family. Muon (105.7 MeV) and tau
(1776.9 MeV) masses are real; the electron's mass in the motion is a toy 33 MeV (`mE` =
0.1), because a real electron would be invisibly fast and atoms 10⁵ times the box.
Decay energies use the real 0.511 MeV. Neutrinos are massless, move at 0.99c, feel
nothing and leave at the box edge; the engine remembers what left so lepton numbers stay
accountable.

- **Coulomb** k_EM q₁q₂/r² between leptons and quarks and between leptons (`kEM` = 12
  sim units, softened at 0.3 fm and tapered off between 19 and 25 fm), with the reaction
  on the quarks.
- **Zero-point repulsion** A/r² from each quark (A ∝ 1/m) sets the orbit size, so a muon
  orbits m_e/m_μ as close; opposite-charge lepton pairs use the reduced mass, so
  positronium is twice hydrogen's size with half its binding.
- **Radiation drag** `gammaE` with matching thermal kicks lets free electrons settle.
- **Positronium** annihilates at a rate set by the e⁺e⁻ overlap: 1/4 para → 2γ, 3/4 ortho
  → 3γ. The rate is a display choice (10¹³ times faster than nature).

### 12.2 Atoms (discrete shells)

Atomic structure is not simulated classically. A free charged lepton within 4 fm of a
nucleus of opposite charge with an open shell is **captured** into a quantum level and
stops being a point particle (e⁻, μ⁻ by nuclei; e⁺, μ⁺ by antinuclei, so antihydrogen
forms like hydrogen).

- **Levels** E(n) = −13.6 eV (m/m_e) Z_eff²/n², with simple Slater screening (Z_eff = Z
  minus the leptons in lower shells minus 0.35 per other one in the same shell), an
  infinitely heavy nucleus, subshells (n, l) holding 2(2l + 1) identical leptons, n ≤ 5.
- **Muonic atoms**: levels 207 times deeper (muonic hydrogen 1s: 2.8 keV, X-ray cascade),
  orbits 207 times smaller, screening the electrons like an inner shell.
- **Capture** goes into n = 2–4 with a recombination photon; **cascades** follow dipole
  selection rules (Δl = ±1) at a rate ∝ ΔE³, emitting photons of exactly the level
  difference (Lyman, Balmer, ...). 2s → 1s goes slowly by two-photon decay.
- **Absorption and ionization**: an atomic photon within 4.5 fm of another atom is
  absorbed if it matches an allowed upward transition (within 0.2%), and ionizes if it
  exceeds a binding energy. Nuclear (MeV) photons ionize atoms they cross.
- **Screening**: the bound charge, spread over the cloud, acts on free charged leptons.
- **Annihilation** of a bound lepton with a free antilepton (or between overlapping atom
  and antiatom), giving positronium's 2 or 3 photons.

Cloud sizes are drawing sizes (nucleus radius + 1.1 fm n^1.5 for electrons), atomic
photons push on nothing and atomic rates are sped up to be visible. Level and photon
energies are real.

![Atoms](docs/model/atoms.jpg)
*The atoms preset: nuclei with their electron clouds (blue), free electrons and atomic
photons in the color of their real wavelength.*

---

## 13. Decays: weak, strong and electromagnetic

There is **no hand-set decay table** for ordinary hadrons. Every channel is enumerated
from the quark content and the interaction vertex, and every width is computed.

### 13.1 Weak channels from the W vertex

A quark changes between up type (u, c) and down type (d, s, b) by emitting or absorbing a
W, weighted by |V_CKM|² (V_ud 0.974, V_us 0.224, V_ub 0.0038, V_cd 0.221, V_cs 0.975,
V_cb 0.041). The W becomes e ν̄, μ ν̄, τ ν̄ or a q q̄′ pair. A charged meson's q and q̄ can
also annihilate into a W (π⁺ → μ⁺ν), and a muon emits a W (μ⁻ → ν_μ e⁻ ν̄_e). For each
species the flavor change is applied to each quark in turn, the remaining quarks (plus
the W's pair for nonleptonic decays) are grouped into the lightest hadrons, and the
channel is open if the products weigh less than the parent.

### 13.2 Weak widths (Fermi theory, G_F = 1.166 × 10⁻⁵ GeV⁻²)

- **Semileptonic**: Γ = G_F²|V|² κ E₀⁵/(60π³) · f(m_ℓ/E₀) / (1 + 2.2 E₀/M), E₀ the
  energy release, f(x) = 1 − 8x² + 8x⁶ − x⁸ − 24x⁴ ln x the lepton-mass suppression, the
  last factor a recoil correction; κ = 1 + 3g_A² (g_A = 1.275) for nucleons, 2.5 for
  other baryons (rough), 1 for mesons.
- **Two-body nonleptonic** (factorization, the W becomes a meson of decay constant f):
  Γ = G_F² |V₁|²|V₂|² f² M³/(16π) · (2p*/M), f = 130 (π), 156 (K), 212 (D), 250 (Ds),
  190 (B), 230 (Bs), 427 (Bc) MeV; color-suppressed final states weigh 0.5, baryons 2.5.
- **ΔI = 1/2 rule.** Nonleptonic strange decays change isospin as an I = 1/2 object (the
  measured I = 1/2 amplitude is 22 times the I = 3/2 one). Each channel's width is
  multiplied by its isospin weight, the squared Clebsch–Gordan coupling of the parent
  and an I = 1/2 spurion to the products, normalized so the multiplet average is
  unchanged. K⁺ → π⁺π⁰ (I = 2) gets only the I = 3/2 part, 1/30 of its naive width, the
  one number fitted here (to the K⁺ lifetime). Results: Λ → pπ⁻ : nπ⁰ = 66 : 34 (64 : 36),
  Γ(Ξ⁻)/Γ(Ξ⁰) = 2.1 (1.8).
- **Leptonic annihilation**: Γ = G_F²|V|² f² m_ℓ² M (1 − m_ℓ²/M²)²/(8π), helicity
  suppression included (π → eν is 10⁻⁴ of π → μν).
- **Muon**: G_F² m_μ⁵/(192π³). **Tau**: the muon formula for ℓνν, one-meson channels
  G_F² f²|V|² m_τ³/(16π) (1 − m²/m_τ²)² (× (1 + 2m²/m_τ²) for ρ, K*), and the rest of the
  quark-level width 3|V_ud|²(1 + αs/π) Γ_e going to ρπ.

![Weak lifetimes](docs/model/weak_lifetimes.png)
*Lifetimes from the widths above (before compression) against data.*

### 13.3 Compressed time scale

Real weak lifetimes run from 10⁻¹⁴ s to 880 s. The sim's rate is

  rate = weakN × (Γ/Γ_n)^weakExp,  weakN = 0.0005 per time unit, weakExp = 0.12,

with Γ_n the model's neutron width: the free neutron lives about 800 fm/c, a pion 44
fm/c, a D 13 fm/c. The **order of lifetimes and every branching ratio are kept**;
weakExp = 1 restores the true ratios.

![Weak compression](docs/model/weak_compression.png)

### 13.4 Strong and electromagnetic decays

- **Strong decays** (ρ → ππ, K* → Kπ, φ → KK, Σ* → Λπ, D* → Dπ, ...): a vacuum pair (u ū,
  d d̄, s s̄) splits the hadron into every pair of lightest hadrons energy allows, each
  weighted by (p*/227 MeV)³ (a p-wave threshold factor normalized to Δ → Nπ); total rate
  `piRate` × max(Σ weights, 1). A vector cannot decay into two identical spin-0 mesons.
- **Electromagnetic decays** at `emRate` = 0.1: M1 transitions to the lower state of the
  same quarks (Σ⁰ → Λγ, D*⁰ → D⁰γ, J/ψ → ηcγ, ...) at their quark-model widths
  (compressed with exponent 0.5), η, η′ → γγ.
- **Order.** A hadron with a strong or electromagnetic channel decays only that way; the
  weak force acts on what is left.
- **Heavy quarkonium.** J/ψ and Υ annihilate with PDG branching fractions, lifetimes
  compressed to 8 fm/c (`ONIUM_LIFE`, really 2100 and 3600 fm/c): J/ψ → e⁺e⁻, μ⁺μ⁻ (6%
  each), ηcγ (1.7%), γ* → q q̄ (13.5%), γgg (8.8%), else ggg; Υ → ℓ⁺ℓ⁻ (2.4–2.6% each),
  γ* → q q̄ (8.8%), γgg (2.2%), else ggg. A γ* → q q̄ turns the c c̄ into a light pair
  (weight e_q²) with the parent's whole 4-momentum; gluon channels become a closed loop
  (section 9.3). ηc and ηb go to gg at their real widths (6.5 and 20 fm/c) or γγ.
  A c c̄ or b b̄ above its D D̄ (B B̄) threshold decays strongly by phase space instead.
  Excited quarkonia and other named excited mesons are meson levels (section 13.5).
- **Excited hadrons.** A hadron more than 30 MeV above its PDG mass is a stretched string.
  While it can still break (excitation above σ·rBreak = 1.26 GeV) it waits to break.
  Below that, if its whole rest energy opens strong channels its ground state lacks, it
  decays by them, logged as the excited state it is (e.g. "π⁰* (640 MeV) → π⁰ π⁰").

### 13.5 Meson levels

Species are keyed by flavor and spin only, so an excited meson (ψ(2S), χ_cJ, h_c, Υ(2S),
χ_bJ, ω, η′, f₂, ...) is a **level**: a real q q̄ of the sim stretched to the level's PDG
mass (the separation is solved by bisection until the meson's rest energy equals it) and
carried as a tag on the pair. The tag, not the mass, identifies the level, because the
sim's invariant mass of a stretched c c̄ swings by about ±150 MeV over each oscillation.
String breaking skips tagged mesons. An untagged c c̄ or b b̄ below the open-flavor
threshold is given the nearest level once its mass is within 60 MeV of the first excited
one. The table (`weak/levels.rs`, one row per level) holds n, L, S, J^PC, the PDG mass,
width and branching fractions; adding a level is one row.

A level decays at its PDG width (lifetimes capped at `ONIUM_LIFE` = 8 fm/c) through
mechanisms, not scripted final states:
- **Leptons**: ℓ⁺ℓ⁻ for the 1⁻⁻ states.
- **Radiative (E1/M1) and hadronic transitions** (ψ(2S) → γχ_cJ, χ_cJ → γJ/ψ, h_c → γη_c,
  ψ(2S) → J/ψ ππ, J/ψ η, Υ(nS) → Υ ππ, χ_b → γΥ, ...): the heavy pair stays, is
  restretched to the daughter level's mass and passes the tag on, so cascades such as
  ψ(2S) → γχ_c1 → γγJ/ψ happen step by step in the sim. The photons and light hadrons
  share the energy by flat phase space.
- **Annihilation**: C = + states (χ_c0, χ_c2, η_c(2S), χ_b0, χ_b2, ...) → gg; C = − (h_c,
  ψ(2S), Υ(nS)) → ggg or γgg; 1⁺⁺ (χ_c1, χ_b1) → q q̄ g; γ* → q q̄. Gluons become closed
  loops (section 9.3), q q̄ g a string.
- **Light levels**: ω(782) → π⁺π⁻π⁰ 89%, π⁰γ 8%, ππ; η′(958) → ηπ⁺π⁻ 43%, ηπ⁰π⁰ 22%,
  ρ⁰γ 30%, γγ.
- **Strong decays** (f₂(1270), f₂′(1525), f₀(1710), ψ(3770), Υ(4S)): a vacuum pair splits
  the level into every allowed pair of lightest hadrons, weighted by (p*/227 MeV)^(2ℓ+1)
  with ℓ the level's decay wave; an even-J level may decay into two identical spin-0
  mesons (f₂ → π⁰π⁰).

Decay kinematics use the level's nominal mass, and `set_motion` keeps energy exact. The
check `cargo run --release -p hepmation-engine --example levels -- ALL 40` makes each level
at rest and tallies first decays: ω 3π 90%, η′ ηππ 78%, f₂ ππ 100%, f₂′ K K̄ 78% and ηη 22%,
ψ(2S) J/ψ ππ about 50% and γχ_cJ about 20%, Υ(2S) Υ ππ 30%.

### 13.6 Executing a decay

Every 4 steps each hadron decays with probability rate × dt/γ (time dilation). The
decaying quark changes flavor in place; products get 2- or 3-body phase-space momenta in
the parent's rest frame, using its invariant mass with hadron inertia (PDG mass,
excitation, internal motion), and are boosted by its velocity. The products' relative
motion is then rescaled (section 4.3) so that their energy as the sim counts it (rest
energy, motion, forces with neighbors) matches; a decay that cannot be paid waits.

### 13.7 Neutral meson mixing

- **Kaons with CP violation.** Each K⁰/K̄⁰ carries amplitudes (c_S, c_L) in the mass basis
  K_S,L = (p K⁰ ± q K̄⁰)/N, p = 1 + ε, q = 1 − ε, ε = 2.228 × 10⁻³ e^(i 43.5°), each
  evolving as exp(−(im + Γ/2)t) in the kaon's proper time. The quarks show the more
  probable flavor, so a kaon visibly flips between K⁰ and K̄⁰. Γ_S is compressed like any
  weak rate; Γ_L/Γ_S is shown as 1/24 (√ of the real 1/570) and Δm = 0.474 Γ_S. Decays use
  PDG branching ratios: K_S → π⁺π⁻ 69.2%, π⁰π⁰ 30.7%; K_L → πeν 40.6%, πμν 27.0%, 3π⁰
  19.5%, π⁺π⁻π⁰ 12.5%, with CP violation π⁺π⁻ 0.20%, π⁰π⁰ 0.09%. Semileptonic decays tag
  strangeness, so the K_L gives a positron excess 2 Re ε/(1 + |ε|²) = 3.2 × 10⁻³
  (measured 3.3 × 10⁻³). `cpViol` turns ε off.
- **B⁰ and B_s.** P(B⁰ → B̄⁰) = sin²(Δm t/2) with x = Δm/Γ at its real value (0.770 and
  26.8) against the compressed lifetime, so χ = x²/2(1 + x²) = 0.19 and 0.50. No CP
  violation in B decays.

### 13.8 Nuclear β decay and captures

Nucleons linked closer than 4.5 fm form a nucleus (A, Z). A β decay's energy includes
the change of nuclear binding:
- for A = 3 and 6–20, the measured isobar mass difference (AME), so tritium decays with
  Q = 18.6 keV, ³He and ¹⁴N are stable, ¹⁴C β⁻ decays and ¹¹C, ¹³N, ¹⁵O, ¹⁸F β⁺ decay;
- elsewhere the semi-empirical mass formula's Coulomb, symmetry and pairing terms.

The sim's own nuclear forces are not accurate at the MeV scale of Q-values, so they do
not decide which nuclei decay; the difference between the sim's binding change and the
measured one is paid to or taken from the other nucleons' motion, keeping energy exact.

**Electron capture** p e⁻ → n ν (allowed transition, free-nucleon matrix element,
G_F²|V_ud|² κ/2π n_1s |ψ_1s(0)|² q²) competes with β⁺, so ⁷Be decays only by capture.
**Muon capture** μ⁻p → nν from s levels uses Primakoff's formula
Z_eff⁴ · 170 s⁻¹ (1 − 3.125 (A − Z)/2A) and shares the muon's rate with its decay in the
true ratio (0.04% captured in hydrogen, 20% in oxygen).

---

## 14. Nuclear decays

Nuclei (nucleons within 4.5 fm that the sim's forces hold together) also decay by:

- **α, proton and neutron emission**, open when the Q-value from measured binding
  energies is positive (A ≤ 20; the mass formula above): ⁸Be → αα, ⁵He → αn, ⁵Li → αp,
  ⁹B → ⁸Be p. A light nucleus that does not exist (²He, ⁴H, ⁷He, ...) sheds its extra
  nucleon. Width = ħv/2R × exp(−2G), G the WKB integral under the Coulomb barrier
  (²³⁸U 1.3 × 10⁻³⁸ MeV against 3.2 × 10⁻³⁹ measured; ⁸Be 0.7 eV against 5.6 eV). The
  cluster is moved just past the force range with Q less the remaining Coulomb energy.
- **γ emission**, with the excitation taken as twice the kinetic energy of the nucleons'
  motion about their center (virial theorem), capped at the Fermi-gas value E* = (A/8 MeV)
  T² (guess), radiated with the Weisskopf E1 width 0.068 A^(2/3) E³ eV, 40–100% at a time.
- **Rates** are compressed against the strong scale, piRate (Γ/117 MeV)^weakExp, and the
  M1 scale for γ.

Beyond ⁴He the sim binds nuclei too tightly (section 19), so with the bath off some
α decays cannot be paid and do not happen; with a bath the bath pays the difference.

---

## 15. The collider

The Collider scene sends two beams at each other at the center of a 240 fm box; the
box walls are the detector. Modes: e⁺e⁻ (√s 0.6–500 GeV), pp (2.2–1000 GeV, or a beam on
a proton at rest, √s 2.2–90 GeV) and custom beams (0.6–1000 GeV). The event generators
below decide **what** is produced at the vertex; the sim then decides **how it
hadronizes**.

**Collision IDs.** Each fire reseeds both random streams of the engine from a fresh
32-bit seed (`Collider::fire`, setting `eventIds`, on). A collision is named by its mode,
√s, seed and the collider settings that differ from their defaults, e.g.
`pp-900-3141592653~ppHard=1,ppProc=5` (`hepmation-engine/src/event_id.rs`). Fired in an
empty box with those settings, the same ID gives the same collision step for step
(`Engine::replay`, tested for e⁺e⁻ and pp), whatever ran before. The app shows the last
ID (only the last is kept) with Copy, Replay and Open in Studio, which adds a scene calling
`self.replay(id)`.

### 15.1 e⁺e⁻

The beams annihilate into γ* or Z. Final states are drawn from Born-level cross sections
with PDG constants (M_Z = 91.1876, M_W = 80.377, M_H = 125.25 GeV, sin²θ_W = 0.23153):

- **Fermion pairs**:
  σ = N_c (4πα²/3s) [Q_f² − 2Q_f g_Ve g_Vf Re χ + (g_Ve² + g_Ae²)(g_Vf² + g_Af²)|χ|²],
  χ = (√2 G_F M_Z²/4πα) s/(s − M_Z² + i M_Z Γ_Z), g_V = T₃ − 2Q sin²θ_W, g_A = T₃.
  Quarks get N_c = 3 and 1 + αs/π above 20 GeV; c and b open at 2M_D and 2M_B with the
  threshold factor β(3 − β²)/2; u, d, s open above 1.1 GeV. α runs from 1/137 to 1/128.9 at
  the Z (log interpolation). Γ_Z = 2.48 GeV from the partial widths (measured 2.4955).
  e⁺e⁻ → e⁺e⁻ has only its s-channel part (no Bhabha).
- **Resonances** ρ, ω, φ, J/ψ, ψ(2S), ψ(3770), Υ(1S–4S) (the 1⁻⁻ states the beams can
  make; every other level is made at rest, below): Breit–Wigner
  12π/s · M²Γ_eeΓ/((s − M²)² + M²Γ²). The narrow ones are spread over the beam energy
  spread (3 × 10⁻⁴ √s) with their true area 6π²Γ_ee/M².
- **W⁺W⁻ and ZZ** from LEP 2 measurements (161–207 GeV) and standard-model predictions
  above, interpolated (input data).
- **Z H**: G_F² M_Z⁴/(96πs) (v_e² + a_e²) √λ (λ + 12M_Z²/s)/(1 − M_Z²/s)² (237 fb at 250 GeV).
- **t t̄** above 345 GeV by the γ*/Z formula (0.84 pb at 400 GeV).
- **Initial-state radiation**: s′ = s(1 − x), x from the exponentiated Kuraev–Fadin
  spectrum G(x) = βx^(β−1)(1 + 3β/4) − β(1 − x/2), β = (2α/π)(2 ln(E/m_e) − 1), times σ(s′).
  This lowers the Z peak and gives the radiative return to the Z. The photon flies along
  the beam.
- **Light pairs below about 1.1 GeV.** A q q̄ pair is normally made 3 fm apart and flying
  apart; for light quarks that alone holds about 1.1 GeV. Below it (ρ, ω, φ on their
  peaks, the low continuum, beams that lost energy to ISR) the pair is made at rest,
  stretched until its rest energy is the available energy: a meson of that mass, as an
  s-channel vector meson is, which the sim decays or breaks. Below the pair's ground
  energy it falls back to two light hadrons (π⁺π⁻, or K⁺K⁻, K⁰K̄⁰, π⁺π⁻π⁰ for s s̄). A
  channel that still cannot be made is drawn again, so no collision vanishes without a
  trace (before this, 29 of 30 collisions at the φ peak made nothing).
- **R scans** (Scan R buttons) draw R = σ(hadrons)/σ(μμ) at evenly spaced energies plus
  points across every resonance peak in the range (its width folded with the beam spread),
  so narrow states such as J/ψ (about 1 MeV wide) are never stepped over.

**Resonance picker.** The Collider tab lists every resonance in the code: the
electroweak peaks (Z, H via μ⁺μ⁻, WW, ZH, t t̄), every meson level of section 13.5 and
every hadron species. They are grouped by how collisions make them: **beam peaks**
(the 1⁻⁻ levels and electroweak states the beams make directly), **decays of beam
peaks** (levels reached by the transition table, e.g. χ_cJ from ψ(2S)), **hadronization**
(every species string breaking makes; Bc, the spin-3/2 heavy baryons and Ω_c, Ω_b are
marked rare), and **only made at rest**: the light excited levels η′, f₂, f₂′, f₀(1710)
(the sim names a light excited meson only when it is made as one), h_b(1P) and Υ₂(1D)
(no transition leads to them) and the doubly and triply heavy baryons. A survey of about
8,000 events (`examples/produced.rs`: e⁺e⁻ at 19 energies, pp at 5, the triggers)
found every hadronization entry except some of the rare ones, and none of the
at-rest ones. Within a group entries are by family and mass, with J^PC, the
spectroscopic term n^(2S+1)L_J, the width and the main decays. Search accepts Greek or Latin names ("chi_c1", "ups", "η′"). A selection can be
reached as an e⁺e⁻ (or μ⁺μ⁻) peak at its mass, or made at rest in the box (`Make at
rest`, with `Repeat` making a new one whenever the box is empty).

### 15.2 W, Z, H and the top

W, Z and H are particles with 4-momenta, made on their pole masses. Each flies with
p/E and decays after a lifetime drawn from ħ/Γ, dilated by γ (Z 0.079 fm/c, W 0.095,
H 48 fm/c at rest): a Z of 1 TeV kinetic energy flies about 0.9 fm. A boson reaching the
walls decays there. Decays: W → ℓν (1 each) or u d̄′, c s̄′ with 3(1 + αs/π)|V|²
(67.5% hadrons); Z → fermion pairs by partial widths; H → b b̄ 58%, WW* 21%, gg 8%,
ττ 6%, c c̄ 3%, ZZ* 3%, γγ 0.2%, Zγ 0.15%, μμ 0.02%, off-shell masses from the propagator
times phase space. Bosons decay isotropically in their frame and feel no forces.

The **top** lives 0.15 fm/c, so each top decays at the vertex, t → W⁺b; color flows from
each top to its b, so b and b̄ form one string.

### 15.3 Hadronic final states

- A q q̄ pair from a γ*, Z, W or H is a real string of the sim (showered first above
  3 GeV, section 9). Up to 3 GeV it starts as a quark and antiquark 0.3 fm apart flying
  apart with the exact energy.
- Showered chains and gluon loops are placed piece by piece at the vertex
  (`Collider.add_fast`): each piece a meson at ground-state size, its invariant mass in
  the motion of its quarks, solved with hadron inertia; overlap energy with what is
  already there is paid from that motion, or the piece starts up to 1.6 fm along its line
  of flight.
- J/ψ and Υ are bound c c̄ / b b̄ mesons of the sim at the vertex, decayed by section 13.
  ψ(2S), Υ(2S, 3S) and ω are meson levels (section 13.5) at the vertex, decaying in the
  sim. ψ(3770) and Υ(4S) are c c̄ / b b̄ mesons
  with the resonance mass, decayed at once by the strong-decay engine into D D̄ or B B̄ by
  phase space; flips are held off for 32 fm/c while the slow pair separates.
- ρ → u ū/d d̄ and φ → s s̄ strings have aligned spins.

**The sim fragments every string**, at every energy (`W_FRAG` = 2 TeV, above any beam).
In tests, Z events, e⁺e⁻ at 250 GeV and pp up to 1 TeV make no Lund-fragmented hadrons;
e⁺e⁻ at 500 GeV made 2 in 6 events.

### 15.4 pp collisions

![pp event](docs/model/pp_event.gif)
*A soft pp collision at √s = 500 GeV. One quark changes hadrons at closest approach
(color exchange), leaving two strings stretched between the receding beam remnants;
they break in the sim. The hadrons are strongly forward (along the beam axis): there is
no hard scattering, no multiparton interaction and no transverse jet in a soft event.*

**Soft (inelastic) collisions.** The protons fly head-on from 16 fm apart, aimed within
1.2 fm. If they pass within 1 fm (`R_X`, σ ≈ 31 mb, near the real 30–40 mb inelastic), at
closest approach one quark of each changes hadrons: a **color exchange** (the dual-parton
picture). Each proton becomes a stretched baryon, its diquark on one side and the other
proton's quark on the other, two strings that break in the sim. The energy the exchange
changes is paid from the six quarks' motion. Flips are held off 3.2 fm/c so the strings
do not simply flip back. If the exchange cannot be paid and both strings are heavier than
3 GeV, Lund takes over (with the warning).

**Real rates by default.** With `ppHard` = 0 (the default) every process comes at its
real rate: QCD jets above `jetPt` with probability σ(jets)/σ_inel, then W, Z, H and t t̄
with probability Σσ/σ_inel (about 10⁻⁶ at 1 TeV), then the soft collision, each followed
by multiparton interactions. A **trigger** fills a share `ppHard` of the collisions with
chosen hard processes, as a detector trigger keeps rare events (the event text gives the
true σ and ratio): `ppProc` 1–4 pick W, Z, H or t t̄, 0 all four by σ, 5 QCD jets, and 6
any set of them (`ppTrig` bits: 1 jets, 2 W, 4 Z, 8 H, 16 t t̄) drawn by their cross
sections, so jets outnumber the rest by about 10⁴. In a hard collision a parton of each
proton (x₁, x₂) meets with ŝ = x₁x₂s:
- **Parton densities** (`pdf/`, see below) at the factorization scale Q = M_W, M_Z, M_H,
  or m_t for t t̄.
- **Processes** at leading order times a K factor: q q̄′ → W, σ̂ = (π√2/3) G_F M_W² |V|²
  δ(ŝ − M_W²); q q̄ → Z likewise with g_V² + g_A² (u, d, s, c, b); gg → H, σ̂ =
  π²Γ(H → gg)/(8M_H) δ(ŝ − M_H²); gg, q q̄ → t t̄ (Combridge, αs(m_t) = 0.108). K = 1.33
  (W, Z), 2.8 (H), 1.45 (t t̄). With the toy densities: W⁺, W⁻, Z = 1.06, 0.39, 0.29 nb at
  500 GeV (STAR: 1.08, 0.40 nb for W⁺, W⁻), 57, 38, 28 nb at 7 TeV (ATLAS: 56, 38, 28) and
  105, 75, 55 nb at 13 TeV (ATLAS: 109, 81, 59); at 13 TeV H 67 pb, t t̄ 0.68 nb; inelastic
  σ 51 mb at 1 TeV.
- **Boson p_T** from the Sudakov factor exp(−∫ dk²/k² (C αs/π)(ln(Q²/k²) − B)) (quarks
  C = 4/3, B = 3/2; gluons C = 3, B = 1.92) plus 1 GeV intrinsic k_T; median Z p_T 5 GeV
  (data about 6). The remnants take the recoil.
- **Remnants** fly on with the rest of their protons' momentum: a valence quark taken
  leaves a diquark, which takes the quark left by the other proton's sea antiquark;
  two sea partons leave a quark and an antiquark; two gluons leave color octets, made as
  one quark of each proton changing partners. Charge and baryon number are exact.

**Parton densities** (`hepmation-physics/src/pdf/`). Everything that needs x f(x, Q²) (the
processes above, QCD jets, multiparton interactions) reads the active set.
- **The toy densities (default)** are HEPmation's own. At Q₀ = 1.3 GeV, x f = N x^a (1 − x)^b:
  u_v a = 0.75, b = 3 (2 quarks); d_v 0.75, 4 (1 quark); ū −0.2, 7 and d̄ −0.2, 6 with one
  normalization (d̄ > ū at large x); s = s̄ = 0.4 (ū + d̄)/2; all sea quarks and antiquarks
  carry 15% of the momentum and the gluon (−0.1, 5) the rest (40%). No charm or bottom at Q₀.
  The shapes are set so the W and Z cross sections above match data from 500 GeV to 13 TeV
  to about 10%.
- **Evolution**: leading-order DGLAP, dq/dτ = P_qq ⊗ q + P_qg ⊗ g, dg/dτ = P_gq ⊗ Σ(q + q̄)
  + P_gg ⊗ g with τ = ∫ αs/2π d ln Q², in x space: x f on 150 knots in u = ln(1/x) + 20(1 − x)
  from x = 10⁻⁷ to 1, each splitting function a matrix (8-point Gauss–Legendre between knots,
  cubic Lagrange interpolation), stepped by fourth-order Runge–Kutta (Δτ ≤ 0.002). The coupling
  is the collider's: one loop, αs(M_Z) = 0.118, n_f = 3, 4, 5 with αs continuous at
  m_c = 1.3 GeV and m_b = 4.75 GeV, where c and b start from zero (LO matching). It is the
  shower's αs above m_b. The result is tabulated from 1.3 GeV to 100 TeV (Δ ln Q² ≤ 0.25),
  one subgrid per n_f, the layout of an LHAPDF set, and read like one (below). Evolving takes
  about 0.15 s, once. Momentum and valence numbers stay within 3 × 10⁻⁴; on the Les Houches LO
  benchmark the evolution agrees with HOPPET to 10⁻⁵ at Q = 100 GeV (a unit test).
- **A user's LHAPDF set.** HEPmation ships no PDF sets. In the Collider tab ("Parton densities",
  "Load PDF set…"), or `hepmation.load_pdf_set(folder)` in a scene script, the user points
  at a set folder they downloaded; the central member (`NAME_0000.dat`, format lhagrid1) is
  read by HEPmation's own reader (no LHAPDF code): log-bicubic Hermite interpolation in
  ln x and ln Q² with LHAPDF's knot derivatives, the upper subgrid at a shared Q knot, Q
  frozen at the grid's edges, below the lowest x a power law through the two lowest knots.
  On a HOPPET-written grid it reproduces HOPPET's own values to 10⁻⁵. The set's αs is not
  used: the collider keeps its own coupling. While a user set is active, every picture of a pp
  or custom-beam collider scene, in the app and in exported frames and videos (with or
  without the other text), carries a label at the top naming the set and its `Reference`
  from the .info file. The app remembers the folder between sessions.

**QCD jets** (`collider/jets.rs`). Two partons scatter hard, q q′, q q, q q̄, q g, g g →
two partons, at leading order: dσ/(dp⊥² dy₃ dy₄) = Σ x₁f(x₁) x₂f(x₂) dσ̂/dt̂ over all parton
pairs (u, d, s, c, b and gluons, the active densities at Q = p⊥, frozen below 1.3 GeV), with the textbook spin- and
color-averaged |M|² (Ellis, Stirling and Webber, table 7.1; 1/2 for identical final
partons) and the collider's αs at the scale p⊥. The cross
section above a p⊥ cut (`jetPt`, 5 GeV by default) is integrated once per √s and cut by
Monte Carlo (this table, the multiparton-interaction table and the W, Z, H and t t̄ cross
sections are built on a background thread as soon as the protons are fired, so the
collision itself never waits on them; each is a fixed function of √s, the cuts and the
parton densities, so the result does not depend on when it is built); for p⊥ > 5 GeV it is 0.88 mb at 546 GeV and 1.9 mb at 900 GeV, 2 to 4% of the
inelastic cross section (p⊥ > 2 GeV would exceed it at 900 GeV: that is where multiparton
interactions take over). Jets come two ways: with the trigger (`ppHard` and the "QCD jets"
process) every triggered collision is a hard scatter above the cut, and with "jets at
their real rate" (`jets`, on) each colliding pair scatters hard with probability
σ(jets)/σ_inel.

Color follows the leading-color flow of the subprocess, drawn with the weights of its
color-ordered pieces (the choices of Pythia's QCD processes): in q q′ → q q′ by t-channel
gluon exchange each outgoing quark carries the other proton's color, so its string runs
to the other proton's remnant, as in the soft color exchange; in g g → g g the three
planar orderings compete by their t-, u- and s-channel weights; and so on. Each struck
proton leaves a remnant that holds the conjugate color: a valence quark leaves its
diquark, a gluon leaves a quark and a diquark (the quark takes a share z ~ Beta(1, 3) of
the remnant momentum), a sea quark or antiquark leaves the intact proton plus its
partner (share z). Every tag then joins one color end to one anticolor end, so the
event becomes a set of strings: mesons (quark and antiquark) and baryons (quark and
diquark). An outgoing gluon is a kink: a quark and an antiquark at one point, each with
half the gluon's momentum, bonded (section 9.2), the end of one string and the start of
the next. All of these are real sim quarks; each string gets its 4-momentum exactly
(`set_motion`) and the sim's string breaking makes the jets' hadrons. Energy and momentum
are exact (checked per event to 0.01 MeV). Collisions look the same from every angle
about the beam, so by default (`jetPlane`) the event is turned about the beam until the
jets lie in the head-on screen plane, where the box is widest (78 fm deep against 156 fm
high). With the camera turned (looking down the beam, or orbiting) this turn is better
off, since it would line every event up the same way.
There is no final-state shower on the jets yet, so they are Lund-string jets: hadrons
along the string from each jet parton to the remnant it is joined to.

![pp jets](docs/model/pp_jets.png)
*A g g → g g scatter at √s = 900 GeV with p⊥ = 15.5 GeV, 32 fm/c after the collision
(`ppProc` = QCD jets, `jetPt` = 15). The fast hadrons lie on a light shell; the two jets
point up-left and down-right, the remnants go left and right along the beam, and the
strings between them fill the angles in between.*

**Multiparton interactions** (`collider/mpi.rs`, `mpi`, on). After the first
interaction (the soft color exchange, a jet pair or a W, Z, H, t t̄) the same two protons
scatter again. The number of extra scatters is Poisson with mean
σ_int(p⊥0)/σ_inel × O(b)/⟨O⟩, where σ_int is the 2 → 2 cross section above with the
Sjöstrand–van Zijl damping dσ/dp⊥² × (p⊥²/(p⊥² + p⊥0²))², αs at p⊥² + p⊥0², integrated from
p⊥ = 0; p⊥0 = 1.42 GeV (√s/900 GeV)^0.08 (tuned to UA5 multiplicities with the toy
densities); and O(b) = exp(−b²/2r²) with
r = 0.5 fm is the protons' overlap at impact parameter b, normalized over the collisions.
Mean extra scatters: 0.8 at 53 GeV, 1.5 at 200 GeV, 2.1 at 546 GeV, 2.5 at 900 GeV, 4.8 at 7 TeV. Each scatter's
kinematics and x₁, x₂ are drawn from the full 2 → 2 sum, but both outgoing partons are
made gluons (gg → gg dominates at these p⊥). Its momentum is taken from the two strings
that carry the most momentum along each beam (the remnants), with E and p exact, and
each gluon becomes a kink on the string it stretches least: the string T…A whose
m²(T g) m²(g A)/m²(T A) is smallest is cut into T…g and g…A (Pythia's rule for
multiparton-interaction gluons, which amounts to strong color reconnection). The
event's energy, including the potentials between hadrons and along kink bonds, is
restored afterwards (checked per event to about 1 GeV of 900, the rest neutrinos).

There is no initial-state radiation in soft events and no diffraction. Soft events at
500 GeV without multiparton interactions (297 events,
`cargo run --release --example pp_shape -- 1 500 25 <seed>`): charged ⟨p⊥⟩ 0.53 GeV (data
about 0.43), 2% of charged hadrons above 2 GeV and 0.1% above 5 GeV.

**Fixed target** (`colFixed`). Proton A carries the lab momentum that gives √s on proton
B at rest, E = (s − 2m²)/2m (a 400 GeV SPS beam gives 27.4 GeV), and B waits at the
vertex. Every collision is still built in the center of mass, which moves at
β = p_lab/(E + m): hard scatters, jets and multiparton interactions boost their partons'
4-momenta into the box, and the soft color exchange boosts both protons' quarks (their
proper velocities, a Lorentz boost of each hadron's motion that keeps its inside) into
the center of mass, exchanges there and boosts the two new strings back. The sim boosts a
hadron's ground-state rest energy but not its excitation, so the event energy is put
back exactly afterwards. √s stops at 90 GeV, where the beam's proper velocity reaches the
sim's limit (`VMAX_REL`). Everything flies on along the beam: at 27.4 GeV the center of
mass has rapidity 3.4.

### 15.5 Custom beams

Any two of e±, μ±, τ±, p, p̄, n, n̄, π±, K±, Λ, D⁰, B⁺, J/ψ, Υ, γ, Z, W± and H, made as
real sim particles with the momenta of the chosen √s:
- a charged lepton and its own antilepton annihilate with the e⁺e⁻ generator (μ⁺μ⁻ and
  τ⁺τ⁻ also make the Higgs in the s-channel: 4π/M_H² BR(H → μμ) = 68 pb at the peak,
  39 pb with a muon collider's beam spread);
- two nucleons use the pp generators;
- other hadrons collide if the impact parameter is within the disc of the additive
  quark model's σ = 32/9 mb × w_A × w_B (quark weights u, d 1; s 0.6; c 0.25; b 0.1),
  giving π p 21, K p 17, ππ 14, J/ψ p 5 mb. A baryon and an antibaryon annihilate (each
  quark takes an antiquark of the other); other pairs swap one quark (soft color
  exchange);
- a photon on a hadron by VMD (section 11.2);
- anything else is left to the sim's own forces.
`lumi` puts 10^lumi particles in each crossing, multiplying hadronic cross-section areas.

### 15.6 The detector

A hadron, charged lepton or photon that reaches the walls is recorded and removed; the
ledger counts what left, so conservation still balances. A real detector sits meters
away, so each hadron reaching the walls counts its mean number of charged decay products
(PDG branching fractions; K⁰_S and Λ products counted, as at LEP). For the same reason a
hadron reaching the walls while its string can still break finishes its Lund splits there
(`Collider.finish_breaks`), energy and momentum exact: fast pieces' clocks run slow by γ,
and the 40 fm to the wall would otherwise cut their breaking short.

### 15.7 The Lund fallback

A string the sim cannot take (a piece that cannot be placed, a diquark end, a soft pp
exchange that cannot be paid) is fragmented at birth by the Lund model with Pythia 8's
parameters (borrowed, not tuned here): alternating splits from both ends with
f(z) ∝ z⁻¹(1 − z)^a exp(−b m_T²/z) and the Bowler factor for c and b ends, u : d : s =
1 : 1 : 0.217, p⊥ σ = 0.335 GeV, vector fractions 0.5 (u, d), 0.55 (s), 0.88 (c), 2.2 (b),
η/η′ mixing at −11.3° with Pythia's suppressions, diquarks at 0.081 and spin-3/2 baryons
at 0.15. It stops below 0.9 GeV and leaves the middle piece to the sim. Its hadrons fly
out as faint **pre-hadrons** and become sim hadrons after a formation time τ₀ = 1 fm/c
dilated by γ (no later than 0.4 + 0.8 asinh(p/M) fm from the vertex). Whenever this path
is used, an amber warning appears (setting `lundWarn`).

---

## 16. Heat baths

Gas scenes are thermodynamic: they need a temperature. One of three thermostats is used:

- **Pairwise (DPD, the default).** Friction and matching random kicks on the *relative*
  velocity of particle pairs closer than `rDPD` (1.6 fm, or 6 fm in the quark scenes,
  where the heat of condensing quarks must be removed as it is released). It holds T and
  conserves momentum, so fragments coast. Each pair's friction is scaled down by
  min(1, 1/(2 max(load_i, load_j))), load being a particle's summed friction per step, and
  its kicks by the square root, which keeps T without overshooting in dense plasmas
  (numerical safeguard). For a pair with a quark above γ = 5 (`G_DPD`) the friction acts
  on dx/dt instead of u, so jets are not heated by braking huge proper-velocity
  differences.
- **Langevin.** Friction γ = 0.4 against the box plus kicks, on every particle. Holds T
  firmly but brakes moving hadrons and does not conserve momentum.
- **Off** (the collider). The system cools only by radiating: excited hadrons and nuclei
  emit photons, π⁰ and η decay to photons, and photons and neutrinos leave the box.

With the bath on, a free hadron's mean kinetic energy is 3T/2 (measured: π 0.166, N 0.153
E0 at T = 0.1 E0).

---

## 17. Conservation laws and antimatter

| Quantity | Conserved? |
|---|---|
| Color | Exactly |
| Electric charge, baryon number | Exactly |
| Lepton numbers L_e, L_μ, L_τ | Exactly, each family (counting neutrinos that left) |
| Strangeness, charm, bottom | By strong and electromagnetic processes; changed by ±1 by the weak force |
| Momentum | With the pairwise thermostat or none, except what photons and neutrinos carry out. Langevin does not |
| Energy | Exactly at every discrete event (section 4.3). Between events the integrator keeps it within a few percent; a 91 GeV Z event, showered and hadronized in the sim, keeps it to 0.06% on average over its first 12 time units (at most 0.2%). The bath exchanges energy by design |
| Angular momentum | Not tracked (spin is a label) |

The ledger (top left) shows Q, B, L_e, L_μ, L_τ, S, C, B′ in the box and carried out.

**Antimatter.** Every rule treats an antiparticle as its particle with every charge
reversed (C): color forces (antiquark color vectors point the other way), flips,
breaking, the nuclear force and pion processes among antinucleons, decays (each
antihadron's channels are its hadron's conjugated, in the same order, so the same random
number picks the mirror channel), atoms around antinuclei, β decay and captures. A
mirror test runs seventeen scenarios built normally and with every particle conjugated,
from the same seed: the two runs move the same, count the same events at the same times
and have exactly opposite ledgers. The only C- and CP-violating physics is ε in neutral
kaon mixing (section 13.7).

---

## 18. Checks against data

| Quantity | Model | Real |
|---|---|---|
| Pion q–q̄ distance | 0.62 fm | about 0.8 fm (quark model) |
| Hyperfine splittings ρ−π, Δ−N, Σ⁰−Λ, Σ*−Σ, B*−B (MeV) | 636, 304, 75, 198, 41 | 636, 294, 77, 193, 45 |
| M1 widths Δ → Nγ, ρ → πγ, Σ⁰ → Λγ (keV) | 344, 131, 9.2 | 660, 68, 8.6 |
| Proton quark-core rms radius | 0.62 fm | 0.5–0.6 fm |
| Deuteron, ⁴He binding (MeV) | 2.20, 28.2 | 2.22, 28.3 |
| Singlet pn, nn, pp | unbound | unbound |
| ²⁰Ne B/A (MeV) | 8.8–9.5 | 8.03 |
| B_Λ of ⁵ΛHe, ⁴ΛH, ³ΛH (MeV) | 3.0, 2.3, 1.5 | 3.12, 2.16, 0.13–0.41 |
| Positronium | twice hydrogen's size, half its binding | same |
| Hydrogen levels; muonic hydrogen 1s | −13.6 eV/n²; 2.81 keV | same; 2.53 keV (reduced mass) |
| e⁺e⁻ R below / above charm | 2, 10/3 (input, plus αs above 20 GeV) | about 2.2, 3.6 |
| Γ_Z; hadronic/μμ, invisible width | 2.48 GeV; 20.8, 498 MeV | 2.4955 GeV; 20.77, 499 MeV |
| σ(e⁺e⁻ → hadrons) at the Z peak, Born / with ISR | 41.5 / 30.3 nb | 41.48 / 30.4 nb |
| σ(e⁺e⁻ → ZH) at 250 GeV | 237 fb | about 240 fb |
| W → hadrons | 67.5% | 67.4% |
| e⁺e⁻ charged tracks at 10, 30, 91 GeV (shower on) | 6.6, 10.5, 16.5 | about 8, 13, 21 |
| Z: η, ω, η′, baryons + antibaryons per u ū event | 0.4, 0.6, 0.07, 1.2 | 1.0, 1.0, 0.15, about 2 |
| pp charged multiplicity (UA5 NSD trigger) at 53, 200, 546, 900 GeV | 10.8, 21.6, 28.2, 30.5 | 11.6, 21.4, 29.4, 35.6 (UA5) |
| pp charged ⟨p⊥⟩ at 500 GeV | 0.53 GeV | about 0.43 GeV (UA5, CDF) |
| J/ψ → ggg charged multiplicity | 3.5 | 3.9 |
| K_L semileptonic charge asymmetry | 3.23 × 10⁻³ | 3.32 × 10⁻³ |
| χ_d, χ_s (B mixing) | 0.19, 0.50 (formula) | 0.19, 0.50 |
| ²³⁸U α width; ⁸Be → αα (MeV) | 1.3 × 10⁻³⁸; 7 × 10⁻⁷ | 3.2 × 10⁻³⁹; 5.6 × 10⁻⁶ |
| pp → Z median p_T | 5 GeV | about 6 GeV |
| σ(pp → W⁺)·B, σ(W⁻)·B at 13 TeV | 12.4, 8.1 nb | 11.83, 8.79 nb (ATLAS) |
| σ(pp → Z)·B(ℓℓ) at 13 TeV | 1.87 nb | 1.98 nb |

![Multiplicity](docs/model/multiplicity.png)
*Charged multiplicity against √s. The e⁺e⁻ shortfall is about 20% at the Z; the pp
shortfall grows with energy because there are no multiparton interactions.*

**Validation harness.** `tools/validate/validate.py` runs the collider with each
experiment's trigger and particle definition (charged particles with cτ > 10 mm;
for e⁺e⁻ the LEP convention, which counts K⁰S and Λ decay products) and compares with
published data: UA5 charged multiplicity and dN/dη at 53–900 GeV, CDF dN/dη at
630 GeV, ALICE dN/dη at 900 GeV, UA1 p⊥ spectra and ⟨p⊥⟩ against N_ch, and the PDG Z
multiplicity. Reference numbers (`data/validation/reference.json`) come from the
Rivet reference files and the PDG. The report with χ² per observable and plots is
`docs/validation/README.md`. Main findings now: pp multiplicity matches UA5 at 53 and
200 GeV and within 5% at 546 GeV; at 900 GeV the central plateau (|η| < 1.5, UA5 and
ALICE) matches, but 1.5 < η < 3.5 is about 20% low, so ⟨N_ch⟩ is 31 against 35.6; p⊥
spectra match to about 2 GeV; at 900 GeV, ⟨p⊥⟩ rises too steeply with N_ch (each extra
scatter adds p⊥; real events need color reconnection to flatten this). The Z gives 16.9 charged particles against 20.8. Events
are generated one at a time (the next fires when the box is empty) and photons reaching
the walls are recorded, so energy closes per event. CI runs a short version (`--quick --check`) against
`data/validation/baseline.json` to catch unintended physics changes.

![dN/deta](docs/validation/dndeta.png)

**Weak lifetimes** (model widths before compression; the only fitted number is the
I = 3/2 weight, set by the K⁺):

| Hadron | Model | Real | Main channels (model) |
|---|---|---|---|
| π± | 2.66 × 10⁻⁸ s | 2.60 × 10⁻⁸ s | μν 99.99%, eν 10⁻⁴ |
| K± | 1.16 × 10⁻⁸ s | 1.24 × 10⁻⁸ s | μν 58%, ππ 19%, πeν 15% |
| n | 692 s | 879 s | p e ν̄ |
| Λ | 2.36 × 10⁻¹⁰ s | 2.63 × 10⁻¹⁰ s | pπ⁻, nπ⁰ |
| Σ⁺ | 2.02 × 10⁻¹⁰ s | 0.80 × 10⁻¹⁰ s | pπ⁰ |
| Σ⁻ | 1.30 × 10⁻¹⁰ s | 1.48 × 10⁻¹⁰ s | nπ⁻ |
| Ξ⁻ | 0.93 × 10⁻¹⁰ s | 1.64 × 10⁻¹⁰ s | Λπ⁻ |
| Ξ⁰ | 1.93 × 10⁻¹⁰ s | 2.90 × 10⁻¹⁰ s | Λπ⁰ |
| Ω⁻ | 1.0 × 10⁻¹¹ s | 8.2 × 10⁻¹¹ s | Ξπ, ΛK |
| D⁰ | 7.8 × 10⁻¹³ s | 4.1 × 10⁻¹³ s | K⁻π⁺, K̄⁰π⁰, Keν, Kμν |
| D⁺ | 9.1 × 10⁻¹³ s | 10.4 × 10⁻¹³ s | K̄⁰π⁺, K̄⁰eν, K̄⁰μν |
| Ds⁺ | 6.9 × 10⁻¹³ s | 5.0 × 10⁻¹³ s | |
| Λc⁺ | 2.7 × 10⁻¹³ s | 2.0 × 10⁻¹³ s | |

Most numbers above are checked by the test suite of the Python reference engine, which
the Rust engine matches bit for bit (`tools/parity`).

---

## 19. Known approximations and departures

Roughly in order of how much they matter for what the sim shows.

**The hadron layer**
- **Classical quarks.** Point particles with definite position and momentum; zero-point
  and Pauli terms are potentials standing in for wavefunctions. Spin is a label along one
  axis; there is no orbital angular momentum. P-wave and radially excited mesons (χ_cJ,
  h_c, f₂, ψ(2S), ...) are meson levels: stretched q q̄ with a tag carrying J^PC, their
  internal motion not that of a real L = 1 or n = 2 state (section 13.5).
- **Constituent mass 330 MeV for every flavor** in the internal dynamics. Hadron masses
  are input, not output. Heavy hadrons have light-hadron sizes, so the heavy hyperfine
  splittings come out low: φ−η 270 MeV (472), D_s*−D_s 85 (144), J/ψ−ηc 27 (113), Υ−ηb 3
  (62). The M1 widths use the sim's sizes: Δ → Nγ is half and ρ → πγ twice the data.
- **Baryon strings** use the centroid instead of the Steiner point (up to 15% longer).
- **No free gluons.** Gluons exist only as kinks on strings and in closed loops; there
  are no glueballs and no gluon field between hadrons.

**Hadronization and the collider**
- **Multiplicity is low**: Z 16.5 ± 0.4 charged tracks against 21 (64 events). A single
  unshowered 91 GeV string gives 10.7 in the sim and 10.6 by this code's Lund, so the
  sim's breaking matches Lund; the remaining shortfall is mostly in the shower (it stops
  at 0.5 GeV and merges pieces lighter than a meson) and in residual flips among slow
  hadrons. η, η′ and baryons come out at about half the LEP rates.
- **pp lacks diffraction and initial-state radiation in soft events**; extra parton
  scatters are all made gluons. At 900 GeV the intermediate region 1.5 < η < 3.5 is about
  20% low (31 charged against 35.6) and ⟨p⊥⟩ rises too steeply with N_ch. Jets have no
  final-state shower yet. Initial-state radiation in pp only sets the boson's p_T; its gluons are not
  made. Densities and cross sections are leading order (× K); the toy densities are not a fit.
- **Hadronization makes ground-state hadrons only**: η′, f₂, f₂′ and f₀(1710) (made in
  real fragmentation at the percent level) appear only when made at rest; h_b(1P) and
  Υ₂(1D) are not reached by any transition; doubly heavy baryons never form.
- **Fixed target** frames: the sim's hadrons boost their ground rest energy but not their
  excitation (Bakamjian–Thomas inertia), so the soft exchange is made in the center of
  mass and the event energy restored afterwards; √s is limited to 90 GeV.
- **e⁺e⁻**: Born-level electroweak; no Bhabha; WW and ZZ from tables; bosons on their pole
  mass, decaying isotropically (no spin correlations); ISR recoil along the beam left out.
- **Meson-level decays**: transitions share energy by flat phase space (no ππ mass
  spectrum or multipole angular distributions); χ_c1 → q q̄ g is a straight string;
  f₂ → π⁺π⁻ : π⁰π⁰ comes out about 1 : 1 instead of 2 : 1 (no isospin weights).
- **Gluon loops** from J/ψ and Υ give fewer hadrons than data (Υ → ggg 3–5 against about
  10) and can gain about 1% energy in their first steps (outside forces on single quarks
  of fast pieces under hadron inertia; also seen without kinks).
- **The box is 10¹³ times smaller than a detector**: bosons reaching the walls decay there
  and hadrons finish breaking there.

**Nuclear physics**
- The nuclear force is fitted meson exchange (g_ω at twice Bonn), not derived from
  quarks. Zero-point, Pauli and three-body terms are fitted stand-ins.
- **Nuclei beyond ⁴He are overbound** (⁸Be 78 MeV against 56.5, ⁵He 49 against 27.6;
  no shell structure), so their particle decays need the bath to pay the difference.
- ³ΛH is bound by 1.5 MeV against 0.13–0.41.
- The N N̄ force is only the folded pion Yukawa plus a Gaussian absorptive part.
- Slow neutral meson pairs can be stopped by the pair thermostat before they meet.

**Electroweak**
- Weak lifetimes are compressed (section 13.3); the ΔI = 1/2 rule is a normalized isospin
  weight, not dynamics; the Ω⁻ is 8 times too fast, the Σ⁺ 2.5 times too slow (no nπ⁺
  channel). The K_L/K_S ratio is shown as 24 instead of 570. A kaon's or B's mixing state
  is lost when a flip regroups its quarks; no K_S regeneration in matter. B and D decays
  use crude spectator rates.
- Not modeled at all: neutrino interactions and masses, CP violation outside neutral
  kaons, the real electron mass (atoms would be 10⁵ times the box).
- Radiative cooling: one photon carries a hadron's whole E1 excitation (no cascade).
- Positronium, muon and atomic rates are sped up to be visible.

**Thermal QCD**
- Debye screening uses the perturbative m_D plus a guessed density term; real QCD near
  T_c is strongly coupled. The deconfinement curve is qualitative.

---

## Appendix A: parameters

"Status" says where a number comes from: **lattice** or **PDG** (measured), **borrowed**
(a standard value from another model, e.g. Pythia), **fitted** (tuned here to the data
named), **guess** (a modeling choice with no measurement behind it), or **display** (sets
a visual pace only). Slider names are in `code`; other names are engine constants.

| Name | Value (physical) | Sim value | Status | Used in |
|---|---|---|---|---|
| `sigmaS` | σ = 900 MeV/fm | 4.37 | lattice | §5, §7, §8 |
| `alphaS` | αs = 0.4 | 0.4 | fitted (hadron sizes) | §5, §6, §7 |
| `KZP` | quark zero point, r₀ = 0.5 fm | 4.3 | fitted (meson size) | §5 |
| `C_HF` | 810 MeV | 39.3 E0 | fitted (ρ − π) | §5 |
| `R_HFS`, `RC_HF` | 1.1 fm, 0.6 fm | 11, 5.98 | fitted (Δ − N), ħ/m_u c | §5 |
| `rBreak` | 1.4 fm | 14 | lattice | §8 |
| `vacRate` | ≈ 0.8 breaks per fm² of world sheet | 1 | close to Lund | §8 |
| `GAM_S` | s : u = 0.3 (in-sim breaks) | 0.3 | borrowed | §8 |
| `P_QQ_S` | diquark pair 0.081 | 0.081 | borrowed (Pythia) | §8 |
| `P_VEC` | vector fraction 0.5 | 0.5 | borrowed (Pythia) | §8 |
| Lund a, b | 0.68, 0.98 GeV⁻² | | borrowed (Pythia) | §8 |
| p⊥ width | 0.335 GeV | | borrowed (Pythia) | §8 |
| `W_FIN_S` | 0.8 GeV | 0.8 | guess | §8 |
| `EXC_FIN` | 150 MeV | 150 | guess | §8, §15 |
| `SUB_LEN`, `NSUB_MAX` | 0.02 fm, 8 | 0.2, 8 | guess | §2 |
| `flipRate` | 2 per pair per 0.4 fm/c, within 1.6 fm | 2 | guess | §6 |
| `BETA_FLIP` | 0.5c | 0.5 | guess | §6 |
| `swapRate` | 0.05 per 0.4 fm/c, within 1.6 fm | 0.05 | display | §5 |
| `core` | 124 MeV/fm × (1 − r/0.8 fm)² | 6 | guess | §6 |
| `pauli` | loose identical quarks, 2 fm | 1 | guess | §6 |
| Debye A | 1 | 1 | guess | §7 |
| `PT0` | shower cutoff 0.5 GeV | | borrowed | §9 |
| Λ₅ | 88 MeV (αs(M_Z) = 0.118) | | PDG | §9 |
| `SIG_ADJ` | adjoint string 9/4 σ | 2.25 | Casimir scaling | §9 |
| `gPi` | g_π = 171 MeV fm, range 1.41 fm | 83 | fitted (deuteron) | §10 |
| `rPi` | 6 fm | 60 | guess | §10, §11 |
| `CH_S` | 0.7 | 0.7 | fitted (⁴He) | §10 |
| `G_SIG` | g_σ²/4π = 8, m_σ 550 MeV | 8 | borrowed (Bonn) | §10 |
| `G_OME` | g_ω²/4π = 40, m_ω 782.7 MeV | 40 | fitted (²⁰Ne size) | §10 |
| `R_SOC` | 0.73 fm | 7.3 | guess | §10 |
| `ZP_N` | nucleon zero point | 1.45 | fitted (deuteron) | §10 |
| `PAULI_N` | 20.6 MeV, q₀ 1.6 fm, p₀ 120 MeV/c | 1.0 | fitted (saturation) | §10 |
| `C3_N`, `RHO0_N` | 6.6 MeV, onset 3.3 neighbors | 0.32, 3.3 | fitted (²⁰Ne B/A) | §10 |
| `G_2PI` | Λ N two-pion exchange | 110 | fitted (⁵ΛHe) | §10 |
| `gamN` | nucleon capture friction | 1 | guess | §10 |
| `piRate` | 0.05 per 0.4 fm/c (≈ Δ width 117 MeV, compressed) | 0.05 | display | §11, §13, §14 |
| `gamRate` | π⁰ → γγ, 0.03 per 0.4 fm/c | 0.03 | display | §11 |
| `m1Rate`, `EM_EXP` | Δ → Nγ rate, compression 0.5 | 0.01, 0.5 | display | §11 |
| `emRate` | other EM decays | 0.1 | display | §13 |
| `gAbs` | photon absorption by quarks | 0.4 | guess | §11 |
| VMD factor | 1.4 | | fitted (σ(γp)) | §11 |
| `kEM` | lepton–quark Coulomb strength | 12 | display (sets orbit sizes on the fm scale) | §12 |
| `mE` | toy electron mass 33 MeV | 0.1 | display | §12 |
| `gammaE` | electron radiation drag | 0.3 | display | §12 |
| `weakN` | free neutron 800 fm/c | 0.0005 | display | §13 |
| `weakExp` | lifetime compression 0.12 | 0.12 | display | §13 |
| `ONIUM_LIFE` | J/ψ, Υ and meson levels, longest lifetime 8 fm/c | | display | §13 |
| level capture window | untagged c c̄, b b̄ within 60 MeV of the first excited level | 60 MeV | guess | §13 |
| `cpViol` | ε_K on | 1 | PDG | §13 |
| `W_FRAG` | sim fragments strings up to 2 TeV | 2000 GeV | design | §15 |
| `R_X` | pp exchange reach 1 fm (≈ 31 mb) | 10 | fitted (σ_inel) | §15 |
| `ppHard` | pp trigger share (0: every process at its real rate) | 0 | display | §15 |
| `ppTrig` | processes the trigger keeps with `ppProc` 6 (bits: jets, W, Z, H, t t̄) | 31 | display | §15 |
| `colFixed` | pp on a proton at rest | 0 | display | §15 |
| `eventIds` | reseed the random streams at each fire (collision IDs) | 1 | design | §15 |
| Toy PDF shapes at Q₀ = 1.3 GeV | see §15.4 | | set by hand (σ_W, σ_Z) | §15 |
| m_c, m_b (thresholds) | 1.3, 4.75 GeV | | standard | §15 |
| MPI p⊥0 | 1.42 GeV (√s/900)^0.08 | | tuned (UA5 N_ch) | §15 |
| K factors | 1.33 (W, Z), 2.8 (H), 1.45 (t t̄) | | borrowed (NLO/NNLO ratios) | §15 |
| `HOLD`, `HOLD_RES` | flips held 3.2, 32 fm/c | | guess | §15 |
| `T` | temperature, 0.1 = 2.06 MeV | 0.1 | scene | §16 |
| `rDPD` | pair thermostat range 1.6 fm (6 fm quark scenes) | 16 (60) | numerical | §16 |
| `G_DPD` | γ above which DPD acts on dx/dt | 5 | numerical | §16 |
| `gamma` | Langevin friction | 0.4 | numerical | §16 |

The full list with every display and numerical constant is `consts.json`
(generated from the Python reference by `tools/dump_consts.py`).

---

## Appendix B: one time step

The order matters for energy bookkeeping (Engine::step in
`crates/hepmation-engine/src/engine.rs`):

```mermaid
flowchart TD
  A[Ground energies and parameter pack] --> B{Substeps: up to 8 if a hadron has γ > 2 and no bath}
  B --> C[Hadron kernel A–C: validate hadrons, string flips, formation]
  C --> D[Hadron kernel D: internal forces, boost to keep each hadron's momentum]
  D --> E[Hadron kernel E–F: loose-color strings and their pairs, Lund breaks]
  E --> F[Motion: forces between hadrons and loose color, gluon-kink bonds, pair thermostat, integrate]
  F --> G[Random events: gluon swaps, q q̄ → γγ]
  G --> H[Hadron inertia]
  H --> B
  B --> I[Leptons]
  I --> J[Atoms, every 2 steps]
  J --> K[Drawn virtual photons, every 4 steps]
  K --> L[Hadron inertia for the whole step]
  L --> M[Photons: move, absorb, VMD]
  M --> N[Nuclear force and pion processes, every 2 steps]
  N --> O[Decays and nuclear decays, every 4 steps]
  O --> P[Gluon-kink bonds: end the finished ones]
  P --> Q[Collider: generate, place, fly bosons, form pre-hadrons, detector]
```

Photons move and are absorbed after the hadron-inertia pass so the absorbed momentum is
not rescaled as if it were a force. Any velocity change that is already exact (by
`set_motion`) must happen after the last inertia pass.

**Random numbers.** The engine draws from two Mersenne Twister streams with the layouts
of Numba's and numpy's generators, so that a seeded run is identical, bit for bit, to
the Python reference engine; `tools/parity` checks this.

---

## Appendix C: where each mechanism lives in the code

| Mechanism | Rust module (under `crates/`) |
|---|---|
| Units, species tables, state arrays | `hepmation-core/src/{units,species,state}.rs`, `data/species.toml` |
| Step order, schedules, presets | `hepmation-engine/src/{engine,presets,world}.rs` |
| Forces between hadrons, loose color, kink bonds, thermostats, integrator | `hepmation-physics/src/motion.rs` |
| Forces inside hadrons | `hepmation-physics/src/hadron.rs` |
| Hadron inertia | `hepmation-physics/src/inertia.rs` |
| Energies, ground states, exact event kinematics | `hepmation-physics/src/strong/{energy,ground,kinematics}.rs` |
| Flips, formation | `hepmation-physics/src/strong/flips.rs` |
| Loose strings, Debye screening, Lund breaks | `hepmation-physics/src/strong/strings.rs` |
| Gluon swaps, annihilation | `hepmation-physics/src/strong/events.rs` |
| Gluon kinks | `hepmation-physics/src/strong/kinks.rs` |
| Nuclear force, pion processes, M1, E1 | `hepmation-physics/src/em/pions.rs` |
| Photons, leptons, atoms, nuclei finding | `hepmation-physics/src/em/{photons,leptons,atoms,nuclei}.rs` |
| Decay channels and widths | `hepmation-physics/src/weak/tables.rs` |
| Decay scheduling and execution | `hepmation-physics/src/weak/{runtime,exec}.rs` |
| Meson levels (excited quarkonia, ω, η′, f₂, ...) | `hepmation-physics/src/weak/levels.rs` |
| Neutral K and B mixing | `hepmation-physics/src/weak/mixing.rs` |
| Muon, tau decays; bound muons | `hepmation-physics/src/weak/{lepdec,bound}.rs` |
| Nuclear decays | `hepmation-physics/src/weak/nuclear.rs` |
| e⁺e⁻ cross sections, ISR, Sudakov p_T | `hepmation-physics/src/collider/xsec.rs` |
| Parton shower, gluon loops | `hepmation-physics/src/collider/shower.rs` |
| Lund fallback | `hepmation-physics/src/collider/lund.rs` |
| pp hard scattering | `hepmation-physics/src/collider/hard.rs` |
| Parton densities: toy, DGLAP, LHAPDF reader | `hepmation-physics/src/pdf/` |
| pp soft, custom beams, VMD | `hepmation-physics/src/collider/beams.rs` |
| Collider state, placement, bosons, detector | `hepmation-physics/src/collider/col.rs` |
| Making levels and hadrons at rest | `hepmation-physics/src/collider/reso.rs` |
| Resonance picker | `hepmation-app/src/res_picker.rs` |
| Collision IDs and replay | `hepmation-engine/src/event_id.rs` |
| Collider panel (pp trigger, fixed target, scans) | `hepmation-app/src/collider_ui.rs` |

---

## Appendix D: reading the pictures

What is drawn is chosen to show the physics; nothing drawn changes it.

- **Quarks** are filled discs in their color; antiquarks in their anticolor. A dark
  center mark (or, in Letters mode, the letter) gives the flavor: none u, dot d, bar s,
  small ring c, square b. White pips are spin labels.
- **Hadrons** have a ring in a species color; **nuclei** a gold circle at their nucleons'
  rms radius.
- **Strings** are drawn as flux tubes between quarks of one hadron.
- **Gluons** are Feynman curls. Exchange gluons (color swaps) run between two quarks of
  one hadron and carry the two colors involved; gluon kinks replace the half of each
  string they join, each half wearing the colors of what it attaches to.
- **Photons** are finite plane waves along their flight (wavelength the real 2πħc/E
  shrunk 20 times and clamped); atomic photons in the color of their real wavelength.
  **W** is an orange sawtooth, **Z** a thicker cyan sine, **H** a labeled disc.
- **Neutrinos** are faint lavender streaks; leptons are small rimmed discs (e⁻ blue,
  e⁺ orange, μ green/peach).
- **Ghosts** (gray, see-through) are off-shell things: virtual photons between charges,
  and the sea-quark and gluon bubbles drawn inside hadrons when zoomed in. Their number
  rises with zoom like a parton picture at finer resolution; they are display only.
- **Pre-hadrons** from the Lund fallback are faint dots until they form.
- The **depth** of the 3D box is shown by size and brightness; far particles are smaller
  and dimmer.
- **The camera.** Every scene opens head-on (world x right, y down, z toward the viewer),
  and the periodic box wraps at the screen edges. The View menu (and the director's
  `view()` and `orbit()`) turns the camera about the point it is centered on: down the
  beam (along x), from the top, a three-quarter view, or any turn and tilt, flat or with
  perspective. A turned camera shows the scene unwrapped around that point, each bound
  cluster kept whole, and depth shading follows the depth from the camera. Head-on, the
  grid is a flat square grid in fm; when the camera turns it becomes a sky grid of
  latitude and longitude lines (15° apart, poles straight up and down) on a sphere at
  infinity around the eye, which turns with the camera but does not pan or zoom, with the
  ±x, ±z, up and down directions labeled where they meet the sky. The Origin toggle
  (key O) draws a small x, y (up), z axis marker at the box center in any view.
- **Far zoom.** The wheel zooms out past the whole box (down to 0.04x), the box staying
  centered. Below 1 pixel per fm each hadron and charged lepton is drawn as one ball in
  the quark-icon look (faint halo, solid disc in the species color) with its name inside
  in dark ink, as Letters mode labels quarks (a bar over the letter for antiparticles);
  loose quarks and photons are small dots, and quark icons, rings, strings inside
  hadrons and gluon curls are skipped. Products that leave through the walls keep flying
  beyond the box in a straight line through 3D space, so they turn with the camera like
  everything else (drawing only). The Display toggle "Far balls" turns
  this off.

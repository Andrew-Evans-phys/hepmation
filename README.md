<p align="center"><img src="docs/logo.png" width="160" alt="HEPmation logo: a proton drawn by the simulation"></p>

# HEPmation

HEPmation makes animated visual aids of QCD and particle-physics processes, in the
spirit of manim. Underneath is a classical simulation of color-charged quarks:
strings, string breaking, hadrons, nuclei, photons, leptons, decays and a collider.

This repository is the Rust rebuild of the engine. The Python version (Numba
kernels, Qt app, scene director) is the reference implementation until the Rust
engine reproduces its physics; `MODEL.md` there is the physics spec.

## Layout

| Path | What |
| --- | --- |
| `crates/hepmation-core` | units, permanent ids, counter-based random numbers (Philox4x64-10), periodic neighbor grid, species tables, particle state |
| `crates/hepmation-physics` | forces between quarks and inside hadrons, gluon-kink bonds, pairwise thermostat, integrator, hadron inertia |
| `crates/hepmation-engine` | the whole sim state and step (presets, spawning, collider, decays, atoms) |
| `crates/hepmation-render` | wgpu drawing of the stage, HUD panels and bloom, on screen and offscreen |
| `crates/hepmation-app` | the native app (egui): `cargo run --release -p hepmation-app [scene]` |
| `crates/hepmation-py` | Python module `hepmation` (PyO3, built with maturin): engine, renderer, scene director |
| `data/species.toml` | baryons, mesons, leptons (generated from the Python engine by `tools/export_tables.py`) |

## Physics model

[MODEL.md](MODEL.md) explains the physics as the engine runs it, for a particle
physicist who is not a QCD specialist: the string-flip model of confinement, hadron
inertia, string breaking, the parton shower and gluon kinks, the nuclear force,
decays, the collider, and which constants are measured, borrowed, fitted or guessed.
Its figures and animations are made by the engine itself (`docs/model/`). It is the
single living reference and is updated in the same change as the physics.

## Status

Phase 4 of 7 (nuclear and electromagnetic).

- Phase 1, done: the Python engine runs on memory this crate allocates
  (`QCD_STATE=rust`), bit for bit the same as on its own arrays.
- Phase 2, done: with `QCD_PHYS=rust`, the forces inside hadrons, the forces
  between hadrons and loose color, the gluon-kink bonds, the pairwise thermostat,
  the integrator and hadron inertia run here.
- Phase 3: the strong events run here too: hadron validation, string flips and
  formation, loose-color strings (Debye-screened) and their vacuum pairs, string
  breaking by Lund's rules, gluon exchange, annihilation into photons, and the
  gluon kinks. The Rust side draws from Numba's own random state
  (`strong/numba_rng.rs`), so the two engines share one random stream and are
  compared bit for bit: the strong events and hadron inertia are equal to the
  last bit, positions and photon momenta to rounding; all tests and golden
  statistics pass.
- Phase 4, in progress: photons (absorption by hadrons, escape), leptons
  (forces, Compton scattering, positronium, e+e- annihilation, muon decay) and
  the pion processes (nuclear force, drawn pion exchange, hadron Coulomb, pion
  absorption, Delta, pi0, M1 and E1 decays) run here, with the same random
  stream: random state and integer arrays equal, velocities and photon momenta
  to rounding. The atomic layer (capture into shell levels, emission,
  screening, annihilation of bound leptons, atomic photons) runs here too and
  matches the Python layer bit for bit, drawing from numpy's legacy stream as
  it does. Still in Python: bound muon decay (phase 5, with the weak decays)
  and the drawn virtual photons (phase 6, with the renderer).
- Phase 5, in progress: the decay engine (hadron, lepton, K and B mixing,
  nuclear and bound-muon decays) and the collider (cross sections, initial
  state radiation, the parton shower, Lund fragmentation, parton densities and
  hard pp processes, e+e- events, W/Z/H flight and decay, pre-hadron
  formation, the walls as detector, pp collisions, custom beams and
  photon-hadron collisions by vector-meson dominance) run here, drawing the
  same random numbers as the Python engine: every collider call of a run
  matches Python's (random states, counters, events; floats to rounding).
  The Langevin thermostat, nuclei grouping, hadron classification and the
  ground-state tables run here too, so a step on this path calls no Numba
  kernel; Numba only still owns the shared random state. The old model
  without string-flip hadrons is not part of the rebuild.
- Phase 6, in progress: `crates/hepmation-engine` is the native engine, with
  the whole step in Rust and no Python at run time. It holds Sim's state (`World`),
  the step with its schedules (atoms, decays, nuclear decays, collider, drawn
  virtual photons), the presets, and spawn and launch. Its constants come from
  `data/consts.json`, which `tools/dump_consts.py` writes from the Python engine.
  It owns both random streams (Numba's and numpy's Mersenne Twister, plus
  numpy's PCG64 `default_rng` for placing presets). So `hepmation.Engine.load(preset, scale,
  seed)` builds the same scene as the Python engine, and the two step identically:
  `tools/parity/load_eq.py` and `native_eq.py` compare every array, counter,
  log and random state after each step. They agree bit for bit on all presets
  and on the 19 collider cases.

`cargo run --release --example bench_motion -- DIR` times one motion step on a state
dumped from the Python engine.

## Build

```sh
cargo test                      # core tests
pip install maturin
maturin build --release -m crates/hepmation-py/Cargo.toml
pip install target/wheels/hepmation-*.whl
```

CI builds wheels for Windows, macOS and Linux on every push.

## Releases

`dist` (cargo-dist, config in `dist-workspace.toml`) builds the app for
Windows (.msi and .zip), macOS (Apple silicon and Intel) and Linux, with
install scripts, when a version tag is pushed:

```sh
git tag v0.1.0 && git push origin v0.1.0     # .github/workflows/release.yml makes a GitHub Release
dist build --artifacts=local                # the same archive locally, for this machine
```

## The app

`hepmation` opens on an empty Sandbox; pick a scene in **Scenes** or add
particles by hand. Settings (Ctrl+,) chooses another start scene and is
saved to `HEPmation/settings.json` in the user's config folder. The live
plots under the stage are off until you press **Plots** (or P), and they
hold still while the sim is paused.

| Key | Does |
| --- | --- |
| Ctrl+1 / 2 / 3 | Sandbox, Collider, Studio |
| Ctrl+, | Settings |
| Space | pause / play |
| S, R | one step, reset |
| [ and ] | slower, faster |
| P | live plots |
| F G H X Y N V | tubes, gluons, halos, grid, photons, letters, loops |
| Z | reset zoom and pan |

## Rendering scenes

Scene scripts (subclasses of `hepmation.director.Scene`, in the spirit of
manim) render to video on the native engine; frames are piped to ffmpeg
(`$HEPMATION_FFMPEG`, imageio-ffmpeg's bundled one, or the one on PATH):

```sh
python -m hepmation.render scenes/examples.py ZBoson -ql -p    # 480p15, then open it
python -m hepmation.render scenes/examples.py -qh              # every scene, 1080p60
```

Scripts written for the old director (`from color_charge.director import
Scene`) run unchanged.

### Camera

Scenes open head-on. The app's **View** section picks another angle (down
the beam, top, three-quarter, perspective orbit, or any turn and tilt), and
Alt-drag on the stage orbits. In scripts:

```python
self.view('beam', over=3)          # front, beam, top, side, orbit; or yaw=, pitch=, perspective=
self.orbit(120, over=8)            # swing round the camera center
self.view('front', over=2)         # back to head-on
```

The camera turns about its center, so `camera(center=...)` and `follow`
still choose what it looks at. `docs/examples/camera_views.py` has a Z
event seen from several angles.

### Studio

The app's **Studio** tab is a scene editor: write a script, press
Ctrl+Enter to render the scene the cursor is in, scrub the preview on the
timeline (titles, camera moves, parameter ramps and actions, each linked to
its script line), and export MP4 or GIF at 480p15, 720p30 or 1080p60.
Scenes run in Python, so Studio needs a Python with the `hepmation` wheel
installed (`pip install hepmation-*.whl`). It uses `python` on Windows and
`python3` elsewhere; set `$HEPMATION_PYTHON` or `"python"` in settings.json
to pick another one. Videos go to `media/<script>/` next to the script
unless `"media_dir"` is set.

## Parton densities (PDF sets)

pp collisions use HEPmation's own toy parton densities by default:
leading-order shapes evolved with its own DGLAP code (MODEL.md, section
15.4). HEPmation ships no PDF sets and downloads none. To use a real set,
download one yourself in LHAPDF 6 format (the sets are listed at
https://lhapdf.hepforge.org/pdfsets, files at
https://lhapdfsets.web.cern.ch/current/), unpack it, and point the app at
its folder (Collider tab, **Parton densities (PDF)**, **Load PDF set…**) or
call `hepmation.load_pdf_set("path/to/CT18LO")` in a scene script. A
leading-order set matches the collider's leading-order cross sections best.
HEPmation reads the set with its own reader (no LHAPDF code). While a set is
loaded, the picture and every exported frame carry a label naming the set
and its reference: cite the set's authors when you show the result.
`hepmation.use_toy_pdf()` goes back to the toy.

## License

Apache-2.0. See LICENSE.

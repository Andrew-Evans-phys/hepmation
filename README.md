<p align="center"><img src="docs/logo.png" width="160" alt="HEPmation logo: a proton drawn by the simulation"></p>

# HEPmation

HEPmation makes animated visual aids of QCD and particle-physics processes, in the
spirit of manim. Underneath is a classical simulation of color-charged quarks:
strings, string breaking, hadrons, nuclei, photons, leptons, decays and a collider.
Everything on screen comes from that simulation, nothing is scripted.

This repository is the Rust rebuild of the engine. The Python version (Numba
kernels, Qt app, scene director) is the reference implementation until the Rust
engine reproduces its physics; `MODEL.md` there is the physics spec.

## Layout

| Path | What |
| --- | --- |
| `crates/hepmation-core` | units, permanent ids, counter-based random numbers (Philox4x64-10), periodic neighbor grid, species tables, particle state |
| `crates/hepmation-py` | Python module `hepmation` (PyO3, built with maturin) |
| `data/species.toml` | baryons, mesons, leptons (generated from the Python engine by `tools/export_tables.py`) |

## Status

Phase 1 of 7 (core and bindings). The Python engine already runs on memory this
crate allocates (`QCD_STATE=rust`), bit for bit the same as on its own arrays, and
passes all its tests and golden statistics that way.

## Build

```sh
cargo test                      # core tests
pip install maturin
maturin build --release -m crates/hepmation-py/Cargo.toml
pip install target/wheels/hepmation-*.whl
```

CI builds wheels for Windows, macOS and Linux on every push.

## License

Apache-2.0. See LICENSE.

//! Electromagnetic and nuclear processes (phase 4 of the rebuild): photons,
//! leptons, pion processes and atoms. Ported line for line from the Python
//! engine's kernels and drawing from Numba's random state (strong::numba_rng),
//! so the engines can be compared bit for bit while the port runs.

pub mod leptons;
pub mod photons;
pub mod pions;
pub mod atoms;
pub mod nuclei;

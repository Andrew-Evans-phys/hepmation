//! Strong events of the string-flip model (phase 3 of the rebuild): hadron
//! validation, string flips, formation of new hadrons, strings on loose color,
//! string breaking (Lund splits), gluon exchange and annihilation. Ported line
//! for line from the Python engine's kernels (hadron_kernel sections A-C, E-F,
//! step_kernel's events) and drawing the same random numbers in the same order
//! when run on Numba's random state (numba_rng), so the two engines can be
//! compared to the last bit while the port runs.

pub mod energy;
pub mod env;
pub mod events;
pub mod flips;
pub mod ground;
pub mod kinks;
pub mod kinematics;
pub mod numba_rng;
pub mod strings;

//! Core of the HEPmation engine: units, permanent particle ids, the
//! counter-based random numbers, the periodic neighbor grid, species tables
//! and the particle state. Nothing here depends on the OS, a GPU or Python.
//!
//! The physics follows MODEL.md, the single living spec.

pub mod grid;
pub mod ids;
pub mod rng;
pub mod species;
pub mod state;
pub mod units;

/// The user-facing product name: the only place it is spelled.
pub const PRODUCT_NAME: &str = "HEPmation";

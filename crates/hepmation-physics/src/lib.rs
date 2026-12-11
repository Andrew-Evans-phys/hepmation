//! Physics of the HEPmation engine, phase 2 of the rebuild: the forces
//! between quarks, the integrator and its pairwise thermostat, and hadron
//! inertia. Each module names its MODEL.md section and the Python kernel it
//! replaces; while the port runs, both engines must agree.

pub mod cells;
pub mod collider;
pub mod em;
pub mod hadron;
pub mod inertia;
pub mod motion;
pub mod pdf;
pub mod pymath;
pub mod sort;
pub mod strong;
pub mod weak;

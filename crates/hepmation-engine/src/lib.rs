//! The native HEPmation engine (rust rebuild phase 6): the sim's whole state
//! and step in Rust, with no Python at run time. The app, the renderer and
//! the Python scripting module all drive this engine.

pub mod consts;
pub mod engine;
pub mod event_id;
pub mod pcg;
pub mod presets;
pub mod world;

pub use engine::Engine;
pub use world::{Params, World};

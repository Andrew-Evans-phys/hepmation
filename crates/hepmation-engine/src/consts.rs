//! The engine's constants: kernels.py's numbers and arrays, Sim's defaults and
//! schedules, dumped once by tools/dump_consts.py into data/consts.json and
//! embedded here, so the native engine needs no Python and both engines share
//! one source of numbers while both exist.

use hepmation_physics::strong::env::{Consts, Fixed};
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::OnceLock;

#[derive(Deserialize)]
pub struct SimConsts {
    #[serde(rename = "DT")]
    pub dt: f64,
    #[serde(rename = "PION_EVERY")]
    pub pion_every: u64,
    #[serde(rename = "ATOM_EVERY")]
    pub atom_every: u64,
    #[serde(rename = "DEC_EVERY")]
    pub dec_every: u64,
    #[serde(rename = "PHX_EVERY")]
    pub phx_every: u64,
    #[serde(rename = "SUB_LEN")]
    pub sub_len: f64,
    #[serde(rename = "NSUB_MAX")]
    pub nsub_max: usize,
    #[serde(rename = "R_PHX")]
    pub r_phx: f64,
    #[serde(rename = "DEPTH")]
    pub depth: f64,
}

#[derive(Deserialize)]
pub struct WeakConsts {
    #[serde(rename = "SM_K0")]
    pub sm_k0: i64,
    #[serde(rename = "SM_K0B")]
    pub sm_k0b: i64,
    /// (made, partner, x)
    #[serde(rename = "B_PARTNER")]
    pub b_partner: Vec<(i64, i64, f64)>,
}

#[derive(Deserialize)]
pub struct Data {
    pub consts: HashMap<String, f64>,
    pub tables: HashMap<String, Vec<f64>>,
    pub param_order: Vec<String>,
    pub stat_keys: Vec<String>,
    pub default_p: HashMap<String, f64>,
    pub sim: SimConsts,
    pub weak: WeakConsts,
    /// (name, description)
    pub presets: Vec<(String, String)>,
    pub preset_base: HashMap<String, f64>,
    pub preset_p: HashMap<String, HashMap<String, f64>>,
    pub box_scale: HashMap<String, f64>,
    /// (key, label, min, max, step, tooltip, is_guess)
    pub sliders: Vec<(String, String, f64, f64, f64, String, bool)>,
    pub log_sliders: Vec<String>,
    /// key -> (unit, factor)
    pub unit_of: HashMap<String, (String, f64)>,
    /// name -> (anti, flavors, spins)
    pub baryon_spawn: HashMap<String, (i64, Vec<i64>, Vec<i64>)>,
    /// name -> (quark flavor, antiquark flavor (-1: u u-bar or d d-bar at random), spins aligned)
    pub meson_spawn: HashMap<String, (i64, i64, bool)>,
    pub lepton_spawn: HashMap<String, i64>,
    pub boson_spawn: HashMap<String, String>,
}

static RAW: &str = include_str!("../data/consts.json");

/// The embedded constants file (JSON), as dumped by tools/dump_consts.py.
pub fn raw() -> &'static str {
    RAW
}

/// The embedded constants (parsed once).
pub fn data() -> &'static Data {
    static D: OnceLock<Data> = OnceLock::new();
    D.get_or_init(|| serde_json::from_str(RAW).expect("embedded consts.json"))
}

/// kernels.py's constants as the physics code reads them (Sim.use_rust_physics).
pub fn fixed() -> Fixed {
    let d = data();
    let t = |k: &str| d.tables[k].clone();
    let v3 = |k: &str| {
        let v = &d.tables[k];
        [v[0], v[1], v[2]]
    };
    let mut f = Fixed::new(Consts(d.consts.clone()), v3("CVX"), v3("CVY"), t("MES_HF"), t("BAR_HF"));
    f.tables = d.tables.clone();
    f
}

/// A kernels constant by name.
pub fn k(name: &str) -> f64 {
    *data().consts.get(name).unwrap_or_else(|| panic!("kernels constant {name} missing"))
}

/// A kernels table by name.
pub fn table(name: &str) -> &'static [f64] {
    data().tables.get(name).unwrap_or_else(|| panic!("kernels table {name} missing"))
}

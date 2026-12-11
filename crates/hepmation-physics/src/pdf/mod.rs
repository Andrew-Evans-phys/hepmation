//! Parton densities of the proton (MODEL.md section 15.4).
//!
//! By default the collider uses HEPmation's own toy densities: simple shapes
//! at Q0 = 1.3 GeV that satisfy the sum rules, evolved to higher Q with
//! leading-order DGLAP (`dglap.rs`) and the sim's αs. A user may instead load
//! an LHAPDF set they downloaded themselves (`grid.rs` reads it; no LHAPDF code
//! is used and no set ships with HEPmation). While a user set is active the
//! picture carries a label naming it (`label`).
//!
//! Everything that needs densities (hard processes, QCD jets, multiparton
//! interactions, and later initial-state radiation) reads them through
//! `active()`. Cached cross sections key on `generation()`, which changes
//! whenever the active set changes.

pub mod dglap;
pub mod grid;

use dglap::{Coupling, Evolution};
use grid::{Grid, Info, NFL};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

/// αs(M_Z) of the whole collider (one loop), the same as the parton shower's
pub const AS_MZ: f64 = 0.118;
pub const M_Z: f64 = 91.1876;
/// heavy-quark thresholds (GeV): n_f changes here in αs and in the evolution
pub const M_C: f64 = 1.3;
pub const M_B: f64 = 4.75;
/// the toy densities' starting scale (GeV) and grid range
pub const Q0: f64 = 1.3;
pub const Q_MAX: f64 = 1.0e5;
pub const X_MIN: f64 = 1.0e-7;

/// The sim's running coupling: one loop, αs(M_Z) = 0.118, n_f = 3, 4, 5 with
/// αs continuous at the thresholds.
pub fn coupling() -> Coupling {
    Coupling { a_ref: AS_MZ, q_ref: M_Z, mc: M_C, mb: M_B, nf_max: 5 }
}

pub fn alpha_s(q2: f64) -> f64 {
    static C: OnceLock<Coupling> = OnceLock::new();
    C.get_or_init(coupling).alpha_s(q2)
}

/// Starting shapes of the toy densities at Q0: x f = N x^a (1 − x)^b.
pub mod toy {
    /// u valence (2 quarks), d valence (1 quark)
    pub const UV: (f64, f64) = (0.75, 3.0);
    pub const DV: (f64, f64) = (0.75, 4.0);
    /// ū and d̄; s = s̄ = STRANGE (ū + d̄)/2
    pub const UB: (f64, f64) = (-0.20, 7.0);
    pub const DB: (f64, f64) = (-0.20, 6.0);
    pub const STRANGE: f64 = 0.4;
    /// momentum fraction of all sea quarks and antiquarks at Q0
    pub const SEA: f64 = 0.15;
    /// the gluon carries the rest
    pub const G: (f64, f64) = (-0.10, 5.0);
}

/// ln Γ(x), x > 0 (Lanczos, g = 7)
fn ln_gamma(x: f64) -> f64 {
    const C: [f64; 9] = [
        0.999_999_999_999_809_9, 676.5203681218851, -1259.1392167224028, 771.323_428_777_653_1,
        -176.615_029_162_140_6, 12.507343278686905, -0.13857109526572012, 9.984_369_578_019_572e-6,
        1.5056327351493116e-7,
    ];
    if x < 0.5 {
        return (std::f64::consts::PI / (std::f64::consts::PI * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = C[0];
    let t = x + 7.5;
    for (i, c) in C.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// ∫₀¹ x^(p−1) (1 − x)^q dx
fn beta(p: f64, q: f64) -> f64 {
    (ln_gamma(p) + ln_gamma(q + 1.0) - ln_gamma(p + q + 1.0)).exp()
}

/// The toy densities at Q0 by slot (−6..6 + 6, gluon 6).
pub fn toy_start() -> impl Fn(usize, f64) -> f64 {
    use toy::*;
    let sh = |x: f64, (a, b): (f64, f64)| x.powf(a) * (1.0 - x).powf(b);
    // ∫ f dx of x^a(1 − x)^b / x and ∫ x f dx
    let num = |(a, b): (f64, f64)| beta(a, b);
    let mom = |(a, b): (f64, f64)| beta(a + 1.0, b);
    let nu = 2.0 / num(UV);
    let nd = 1.0 / num(DV);
    let mv = nu * mom(UV) + nd * mom(DV);
    // sea momentum: u, ū, d, d̄ sea plus s + s̄ = STRANGE (ū + d̄)
    let ns = SEA / ((2.0 + STRANGE) * (mom(UB) + mom(DB)));
    let ng = (1.0 - mv - SEA) / mom(G);
    move |slot: usize, x: f64| {
        let ub = ns * sh(x, UB);
        let db = ns * sh(x, DB);
        let s = STRANGE * 0.5 * (ub + db);
        match slot as i64 - 6 {
            0 => ng * sh(x, G),
            2 => nu * sh(x, UV) + ub,
            -2 => ub,
            1 => nd * sh(x, DV) + db,
            -1 => db,
            3 | -3 => s,
            _ => 0.0,
        }
    }
}

/// A set of densities and what to say about it.
pub struct Pdf {
    pub grid: Grid,
    pub info: Info,
    /// None for the built-in toy densities
    pub path: Option<PathBuf>,
}

impl Pdf {
    pub fn xfx_all(&self, x: f64, q2: f64) -> [f64; NFL] {
        self.grid.xfx_all(x, q2)
    }
    /// x f(x, Q²) of PDG id pid (21 or 0 the gluon)
    pub fn xfx(&self, pid: i32, x: f64, q2: f64) -> f64 {
        self.grid.xfx(pid, x, q2)
    }
    pub fn is_user(&self) -> bool {
        self.path.is_some()
    }
}

/// The built-in toy evolution (cached after the first call).
pub fn toy_evolution() -> Evolution {
    Evolution { coupling: coupling(), q0: Q0, q_max: Q_MAX, x_min: X_MIN, nx: 150, dlq2: 0.25, dtau: 0.002 }
}

pub fn toy_pdf() -> Arc<Pdf> {
    static T: OnceLock<Arc<Pdf>> = OnceLock::new();
    T.get_or_init(|| {
        let grid = toy_evolution().run(toy_start());
        let info = Info {
            name: "HEPmation toy".into(),
            desc: "HEPmation toy densities, LO DGLAP from 1.3 GeV".into(),
            reference: "HEPmation MODEL.md section 15.4".into(),
            alpha_s_mz: Some(AS_MZ),
            order_qcd: Some(0),
            format: "lhagrid1".into(),
            ..Info::default()
        };
        Arc::new(Pdf { grid, info, path: None })
    })
    .clone()
}

static USER: RwLock<Option<Arc<Pdf>>> = RwLock::new(None);
static GEN: AtomicU64 = AtomicU64::new(0);

/// The densities in use: the user's set if one is loaded, else the toy.
pub fn active() -> Arc<Pdf> {
    if let Some(p) = USER.read().unwrap().as_ref() {
        return p.clone();
    }
    toy_pdf()
}

/// Changes whenever the active set changes (for caches).
pub fn generation() -> u64 {
    GEN.load(Ordering::Relaxed)
}

/// The user's set, if one is loaded.
pub fn user_set() -> Option<Arc<Pdf>> {
    USER.read().unwrap().clone()
}

/// Load an LHAPDF set (its folder, .info or member file) and use it.
pub fn load_set(path: &Path) -> Result<Arc<Pdf>, String> {
    let (info, grid) = grid::read_set(path)?;
    let (_, info_path, _) = grid::locate(path)?;
    let p = Arc::new(Pdf { grid, info, path: info_path.parent().map(Path::to_path_buf) });
    *USER.write().unwrap() = Some(p.clone());
    GEN.fetch_add(1, Ordering::Relaxed);
    Ok(p)
}

/// Go back to the built-in toy densities.
pub fn use_toy() {
    let had = USER.write().unwrap().take().is_some();
    if had {
        GEN.fetch_add(1, Ordering::Relaxed);
    }
}

/// The label a picture made with a user set must carry; None with the toy.
pub fn label() -> Option<String> {
    let p = user_set()?;
    let mut t = format!("PDF set: {}", p.info.name);
    if !p.info.reference.is_empty() {
        t += &format!(" ({})", p.info.reference);
    }
    t += " · user-supplied, not part of HEPmation";
    Some(t)
}

#[cfg(test)]
mod tests;

//! Hard parton scattering in pp collisions: W, Z, H and t t-bar from the
//! active parton densities (pdf.rs; factorization scale the boson mass, or
//! m_t for t t̄) and leading-order cross sections with K factors.

use super::{cumsum, draw, linspace, searchsorted};
use crate::pymath::{cpow, np_sum};
use crate::strong::numba_rng::NumbaRng;
use crate::weak::tables::{FL_B, FL_C, FL_D, FL_S, FL_U};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

pub const G_F: f64 = 1.1663787e-5;
pub const M_W: f64 = 80.377;
pub const M_Z: f64 = 91.1876;
pub const M_H: f64 = 125.25;
pub const M_T: f64 = 172.57;
pub const SW2: f64 = 0.23153;
pub const GEV2_NB: f64 = 389379.0;
pub const GAM_H_GG: f64 = 4.07e-3 * 0.0818;
pub const K_DY: f64 = 1.33;
pub const K_H: f64 = 2.8;
pub const K_TT: f64 = 1.45;
pub const X_MAX: f64 = 0.95;
pub const E_LEFT: f64 = 2.0;

/// A parton: quark, antiquark (flavor) or gluon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Parton {
    Q(i64),
    A(i64),
    G,
}

impl Parton {
    pub fn flavor(&self) -> i64 {
        match *self {
            Parton::Q(f) | Parton::A(f) => f,
            Parton::G => -1,
        }
    }
}

fn v2(u: i64, d: i64) -> f64 {
    match (u, d) {
        (FL_U, FL_D) => cpow(0.9737, 2.0),
        (FL_U, FL_S) => cpow(0.2245, 2.0),
        (FL_C, FL_D) => cpow(0.221, 2.0),
        _ => cpow(0.975, 2.0),
    }
}
const V2_KEYS: [(i64, i64); 4] = [(FL_U, FL_D), (FL_U, FL_S), (FL_C, FL_D), (FL_C, FL_S)];

fn charge(f: i64) -> f64 {
    if f == FL_U || f == FL_C {
        2.0 / 3.0
    } else {
        -1.0 / 3.0
    }
}

/// PDG id of a parton (21 the gluon)
pub fn pid(p: Parton) -> i32 {
    let q = |f: i64| match f {
        FL_D => 1,
        FL_U => 2,
        FL_S => 3,
        FL_C => 4,
        _ => 5,
    };
    match p {
        Parton::Q(f) => q(f),
        Parton::A(f) => -q(f),
        Parton::G => 21,
    }
}

/// x f(x, Q²) of a parton in the proton, from the active densities (pdf.rs)
pub fn parton_xf(p: Parton, x: f64, q2: f64) -> f64 {
    crate::pdf::active().xfx(pid(p), x, q2)
}

/// xf by kind as the Python bindings ask: b'v' valence (u, d), b's' one sea
/// quark (= its antiquark), b'g' the gluon; at Q (GeV).
pub fn xf(kind: u8, f: i64, x: f64, q: f64) -> f64 {
    let (pq, pa) = (pid(Parton::Q(f)), pid(Parton::A(f)));
    let p = crate::pdf::active();
    let q2 = q * q;
    match kind {
        b'g' => p.xfx(21, x, q2),
        b'v' if f == FL_U || f == FL_D => (p.xfx(pq, x, q2) - p.xfx(pa, x, q2)).max(0.0),
        b'v' => 0.0,
        _ => p.xfx(pa, x, q2),
    }
}

/// ln x grid of the luminosity integrals
const LX_N: usize = 3000;
const LX_MIN: f64 = -13.815510557964274; // ln 1e-6

/// x f of every parton slot on the ln x grid at one Q² (linear in ln x
/// between knots), so a luminosity integral reads the densities only once.
struct XTab {
    v: Vec<[f64; crate::pdf::grid::NFL]>,
}

impl XTab {
    fn new(q2: f64) -> XTab {
        let p = crate::pdf::active();
        XTab { v: (0..=LX_N).map(|k| p.xfx_all(lx(k).exp(), q2)).collect() }
    }
    fn at(&self, p: Parton, x: f64) -> f64 {
        let Some(sl) = crate::pdf::grid::slot(pid(p)) else { return 0.0 };
        let t = (x.ln() - LX_MIN) / (-LX_MIN) * LX_N as f64;
        if !(t >= 0.0) || t >= LX_N as f64 {
            return 0.0;
        }
        let k = t as usize;
        let w = t - k as f64;
        self.v[k][sl] * (1.0 - w) + self.v[k + 1][sl] * w
    }
}

fn lx(k: usize) -> f64 {
    LX_MIN * (1.0 - k as f64 / LX_N as f64)
}

/// lumi: (luminosity ∫ dx/x x1f1 x2f2 / τ, x grid, weights) at τ = x1 x2
fn lumi(tab: &XTab, p1: Parton, p2: Parton, tau: f64) -> (f64, Arc<Vec<f64>>, Vec<f64>) {
    let lo = tau.ln();
    let (mut x, mut w) = (Vec::new(), Vec::new());
    for k in 0..LX_N {
        let l = lx(k);
        if l > lo && l < 0.0 {
            let xv = l.exp();
            x.push(xv);
            w.push(tab.at(p1, xv) * tab.at(p2, tau / xv) / tau);
        }
    }
    (np_sum(&w) * (-LX_MIN / LX_N as f64), Arc::new(x), w)
}

fn qq_channels(boson: &str) -> Vec<(Parton, Parton, f64)> {
    let mut out = Vec::new();
    if boson == "Z" {
        for f in [FL_U, FL_D, FL_S, FL_C, FL_B] {
            let t3 = if f == FL_U || f == FL_C { 0.5 } else { -0.5 };
            let c = cpow(t3 - 2.0 * charge(f) * SW2, 2.0) + t3 * t3;
            out.push((Parton::Q(f), Parton::A(f), c));
            out.push((Parton::A(f), Parton::Q(f), c));
        }
        return out;
    }
    for (u, d) in V2_KEYS {
        let v = v2(u, d);
        if boson == "W⁺" {
            out.push((Parton::Q(u), Parton::A(d), v));
            out.push((Parton::A(d), Parton::Q(u), v));
        } else {
            out.push((Parton::Q(d), Parton::A(u), v));
            out.push((Parton::A(u), Parton::Q(d), v));
        }
    }
    out
}

fn tt_hat(shat: f64) -> (f64, f64) {
    let rho = 4.0 * M_T * M_T / shat;
    if rho >= 1.0 {
        return (0.0, 0.0);
    }
    let b = (1.0 - rho).sqrt();
    let a2 = cpow(crate::pdf::alpha_s(M_T * M_T), 2.0);
    let gg = PI * a2 / (3.0 * shat) * ((1.0 + rho + rho * rho / 16.0) * ((1.0 + b) / (1.0 - b)).ln() - b * (7.0 / 4.0 + 31.0 * rho / 16.0));
    let qq = 8.0 * PI * a2 / (27.0 * shat) * b * (1.0 + rho / 2.0);
    (gg, qq)
}

pub struct Chan {
    pub sg: f64,
    pub p1: Parton,
    pub p2: Parton,
    pub tau: f64,
    pub x: Arc<Vec<f64>>,
    pub w: Vec<f64>,
}

pub type Procs = Vec<(&'static str, f64, Vec<Chan>)>;

/// processes(E): [(name, sigma nb, channels)] for W+, W-, Z, H, tt (cached).
pub fn processes(e: f64) -> Arc<Procs> {
    // each entry is built once; a second caller waits for it (see jets::table_reg)
    static CACHE: OnceLock<Mutex<HashMap<(i64, u64), Arc<OnceLock<Arc<Procs>>>>>> = OnceLock::new();
    let key = ((e * 1e6).round() as i64, crate::pdf::generation());
    let c = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let cell = c.lock().unwrap().entry(key).or_default().clone();
    cell.get_or_init(|| build_processes(e)).clone()
}

fn build_processes(e: f64) -> Arc<Procs> {
    let s = e * e;
    let mut out: Procs = Vec::new();
    for (name, m) in [("W⁺", M_W), ("W⁻", M_W), ("Z", M_Z)] {
        let tau = m * m / s;
        let (mut chans, mut tot) = (Vec::new(), 0.0);
        if tau < 1.0 {
            let a = PI * 2f64.sqrt() / 3.0 * G_F * m * m;
            let tab = XTab::new(m * m);
            for (p1, p2, cc) in qq_channels(name) {
                let (l, x, w) = lumi(&tab, p1, p2, tau);
                let sg = K_DY * a * cc * l / s * GEV2_NB;
                if sg > 0.0 {
                    chans.push(Chan { sg, p1, p2, tau, x, w });
                    tot += sg;
                }
            }
        }
        out.push((name, tot, chans));
    }
    let tau = M_H * M_H / s;
    let (mut chans, mut tot) = (Vec::new(), 0.0);
    if tau < 1.0 {
        let (l, x, w) = lumi(&XTab::new(M_H * M_H), Parton::G, Parton::G, tau);
        tot = K_H * cpow(PI, 2.0) / (8.0 * M_H) * GAM_H_GG * l / s * GEV2_NB;
        chans.push(Chan { sg: tot, p1: Parton::G, p2: Parton::G, tau, x, w });
    }
    out.push(("H", tot, chans));
    let t0 = 4.0 * M_T * M_T / s;
    let (mut chans, mut tot) = (Vec::new(), 0.0);
    if t0 < 1.0 {
        let grid = linspace(t0.ln(), 0.0, 60);
        let taus: Vec<f64> = grid[1..59].iter().map(|v| v.exp()).collect();
        let dlt = (1.0 / t0).ln() / 59.0;
        let mut pairs = vec![(Parton::G, Parton::G, 0)];
        let tab = XTab::new(M_T * M_T);
        for f in [FL_U, FL_D, FL_S, FL_C, FL_B] {
            pairs.push((Parton::Q(f), Parton::A(f), 1));
            pairs.push((Parton::A(f), Parton::Q(f), 1));
        }
        for (p1, p2, k) in pairs {
            for &tau in &taus {
                let h = tt_hat(tau * s);
                let sh = if k == 0 { h.0 } else { h.1 };
                let (l, x, w) = lumi(&tab, p1, p2, tau);
                let sg = K_TT * sh * l * tau * dlt * GEV2_NB;
                if sg > 0.0 {
                    chans.push(Chan { sg, p1, p2, tau, x, w });
                    tot += sg;
                }
            }
        }
    }
    out.push(("tt", tot, chans));
    Arc::new(out)
}

pub fn sigma_inel(e: f64) -> f64 {
    let s = e * e;
    let tot = 21.70 * cpow(s, 0.0808) + 56.08 * cpow(s, -0.4525);
    let el = 0.17 + 0.1 * (1.0f64).min((0.0f64).max((e.max(10.0) / 10.0).log10() / 3.1));
    tot * (1.0 - el) * 1e6
}

/// sample: (name, parton 1, parton 2, x1, x2, sigma nb) or None.
pub fn sample(np: &mut NumbaRng, e: f64, only: Option<&[&str]>) -> Option<(&'static str, Parton, Parton, f64, f64, f64)> {
    let pr = processes(e);
    let names: Vec<usize> =
        (0..pr.len()).filter(|&k| pr[k].1 > 0.0 && only.map_or(true, |o| o.contains(&pr[k].0))).collect();
    if names.is_empty() {
        return None;
    }
    let tot: Vec<f64> = names.iter().map(|&k| pr[k].1).collect();
    let k = names[draw(np, &tot)];
    let chans = &pr[k].2;
    let cw: Vec<f64> = chans.iter().map(|c| c.sg).collect();
    for _ in 0..20 {
        let ch = &chans[draw(np, &cw)];
        let c = cumsum(&ch.w);
        let r = np.random() * np_sum(&ch.w);
        let x1 = ch.x[searchsorted(&c, r).min(ch.x.len() - 1)];
        let x2 = ch.tau / x1;
        if x1.max(x2) <= X_MAX && e / 2.0 * (1.0 - x1.max(x2)) >= E_LEFT {
            return Some((pr[k].0, ch.p1, ch.p2, x1, x2, pr[k].1));
        }
    }
    None
}

/// Whether a struck quark of momentum fraction x at scale Q² is a valence
/// quark: with probability (q − q̄)/q (u and d only).
pub fn is_valence(np: &mut NumbaRng, p: Parton, x: f64, q2: f64) -> bool {
    let Parton::Q(f) = p else { return false };
    if f != FL_U && f != FL_D {
        return false;
    }
    let (q, a) = (parton_xf(p, x, q2), parton_xf(Parton::A(f), x, q2));
    np.random() * q < q - a
}

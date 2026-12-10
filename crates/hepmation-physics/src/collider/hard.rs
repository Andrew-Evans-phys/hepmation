//! Hard parton scattering in pp collisions: W, Z, H and t t-bar from simple
//! fixed-scale parton densities and leading-order cross sections with K
//! factors (hard.py).

use super::{cumsum, draw, linspace, searchsorted};
use crate::pymath::{cpow, np_sum};
use crate::strong::numba_rng::NumbaRng;
use crate::weak::tables::{FL_C, FL_D, FL_S, FL_U};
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
pub const ALPHA_S_MT: f64 = 0.108;
pub const K_DY: f64 = 1.25;
pub const K_H: f64 = 2.8;
pub const K_TT: f64 = 1.45;
pub const X_MAX: f64 = 0.95;
pub const E_LEFT: f64 = 2.0;
pub const SEA_MOM: f64 = 0.20;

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

fn shape(x: f64, a: f64, b: f64) -> f64 {
    cpow(x, a) * cpow(1.0 - x, b)
}

/// np.trapezoid(y, x)
fn trapezoid(y: &[f64], x: &[f64]) -> f64 {
    let v: Vec<f64> = (0..x.len() - 1).map(|i| (x[i + 1] - x[i]) * (y[i + 1] + y[i]) / 2.0).collect();
    np_sum(&v)
}

struct Pdf {
    uv: (f64, f64, f64),
    dv: (f64, f64, f64),
    sea: (f64, f64, f64),
    g: (f64, f64, f64),
    lx: Vec<f64>,
    x: Vec<f64>,
}

fn sea_w(f: i64) -> f64 {
    match f {
        FL_U => 1.0,
        FL_D => 1.15,
        FL_S => 0.65,
        FL_C => 0.3,
        _ => 0.0,
    }
}

fn pdf() -> &'static Pdf {
    static P: OnceLock<Pdf> = OnceLock::new();
    P.get_or_init(|| {
        let xs = linspace(1e-7, 1.0 - 1e-7, 200001);
        let norm_n = |a: f64, b: f64, number: f64| {
            let y: Vec<f64> = xs.iter().map(|&x| shape(x, a, b) / x).collect();
            number / trapezoid(&y, &xs)
        };
        let norm_m = |a: f64, b: f64, mom: f64| {
            let y: Vec<f64> = xs.iter().map(|&x| shape(x, a, b)).collect();
            mom / trapezoid(&y, &xs)
        };
        let uv = (0.6, 3.8, norm_n(0.6, 3.8, 2.0));
        let dv = (0.65, 4.8, norm_n(0.65, 4.8, 1.0));
        let x01 = linspace(0.0, 1.0, 200001);
        let tz = |a: f64, b: f64| {
            let y: Vec<f64> = x01.iter().map(|&x| shape(x, a, b)).collect();
            trapezoid(&y, &x01)
        };
        let mom_val = uv.2 * tz(uv.0, uv.1) + dv.2 * tz(dv.0, dv.1);
        let wsum = crate::pymath::py_sum([1.0, 1.15, 0.65, 0.3]);
        let sea = (-0.38, 11.0, norm_m(-0.38, 11.0, SEA_MOM / (2.0 * wsum)));
        let g = (-0.5, 5.5, norm_m(-0.5, 5.5, 1.0 - mom_val - SEA_MOM));
        let mut lx = linspace(1e-6f64.ln(), 0.0, 3001);
        lx.pop();
        let x = lx.iter().map(|v| v.exp()).collect();
        Pdf { uv, dv, sea, g, lx, x }
    })
}

/// xf: x times the density; kind b'v' valence, b's' one sea quark, b'g' gluon.
pub fn xf(kind: u8, f: i64, x: f64) -> f64 {
    let p = pdf();
    match kind {
        b'g' => p.g.2 * shape(x, p.g.0, p.g.1),
        b'v' => {
            let (a, b, n) = if f == FL_U {
                p.uv
            } else if f == FL_D {
                p.dv
            } else {
                (0.0, 0.0, 0.0)
            };
            n * shape(x, a, b)
        }
        _ => p.sea.2 * sea_w(f) * shape(x, p.sea.0, p.sea.1),
    }
}

pub fn parton_xf(p: Parton, x: f64) -> f64 {
    match p {
        Parton::G => xf(b'g', 0, x),
        Parton::Q(f) => xf(b's', f, x) + xf(b'v', f, x),
        Parton::A(f) => xf(b's', f, x),
    }
}

/// lumi: (luminosity, x grid, weights)
pub fn lumi(p1: Parton, p2: Parton, tau: f64) -> (f64, Arc<Vec<f64>>, Vec<f64>) {
    let pd = pdf();
    let lo = tau.ln();
    let (mut x, mut w) = (Vec::new(), Vec::new());
    for (k, &l) in pd.lx.iter().enumerate() {
        if l > lo && l < 0.0 {
            let xv = pd.x[k];
            x.push(xv);
            w.push(parton_xf(p1, xv) * parton_xf(p2, tau / xv) / tau);
        }
    }
    let d = pd.lx[1] - pd.lx[0];
    (np_sum(&w) * d, Arc::new(x), w)
}

fn qq_channels(boson: &str) -> Vec<(Parton, Parton, f64)> {
    let mut out = Vec::new();
    if boson == "Z" {
        for f in [FL_U, FL_D, FL_S, FL_C] {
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
    let a2 = cpow(ALPHA_S_MT, 2.0);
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
    static CACHE: OnceLock<Mutex<HashMap<i64, Arc<Procs>>>> = OnceLock::new();
    let key = (e * 1e6).round() as i64;
    let c = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(p) = c.lock().unwrap().get(&key) {
        return p.clone();
    }
    let s = e * e;
    let mut out: Procs = Vec::new();
    for (name, m) in [("W⁺", M_W), ("W⁻", M_W), ("Z", M_Z)] {
        let tau = m * m / s;
        let (mut chans, mut tot) = (Vec::new(), 0.0);
        if tau < 1.0 {
            let a = PI * 2f64.sqrt() / 3.0 * G_F * m * m;
            for (p1, p2, cc) in qq_channels(name) {
                let (l, x, w) = lumi(p1, p2, tau);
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
        let (l, x, w) = lumi(Parton::G, Parton::G, tau);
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
        for f in [FL_U, FL_D, FL_S, FL_C] {
            pairs.push((Parton::Q(f), Parton::A(f), 1));
            pairs.push((Parton::A(f), Parton::Q(f), 1));
        }
        for (p1, p2, k) in pairs {
            for &tau in &taus {
                let h = tt_hat(tau * s);
                let sh = if k == 0 { h.0 } else { h.1 };
                let (l, x, w) = lumi(p1, p2, tau);
                let sg = K_TT * sh * l * tau * dlt * GEV2_NB;
                if sg > 0.0 {
                    chans.push(Chan { sg, p1, p2, tau, x, w });
                    tot += sg;
                }
            }
        }
    }
    out.push(("tt", tot, chans));
    let out = Arc::new(out);
    c.lock().unwrap().insert(key, out.clone());
    out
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

pub fn is_valence(np: &mut NumbaRng, p: Parton, x: f64) -> bool {
    let Parton::Q(f) = p else { return false };
    let v = xf(b'v', f, x);
    np.random() * (v + xf(b's', f, x)) < v
}

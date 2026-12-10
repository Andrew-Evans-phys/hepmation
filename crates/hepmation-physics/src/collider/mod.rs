//! The collider (collider.py, hard.py): e+e-, pp and custom beams meeting at
//! the center of the box, the event generators (cross sections, initial-state
//! radiation, the parton shower, the Lund fallback, hard pp scattering) and
//! the Collider state that puts their products in the sim, lets W, Z and H fly
//! and decay, forms pre-hadrons and counts what reaches the walls.
//!
//! Random numbers come from numpy's legacy stream (`np`, as collider.py draws
//! them with np.random); kernels called from here that draw (give_energy, Lund
//! splits) use Numba's (`nb`).

pub mod beams;
pub mod col;
pub mod ctx;
pub mod hard;
pub mod jets;
pub mod mpi;
pub mod lund;
pub mod shower;
pub mod xsec;
pub mod reso;

use crate::strong::numba_rng::NumbaRng;
use std::sync::atomic::{AtomicU64, Ordering};

pub type V4 = [f64; 4];

/// A string end: a quark flavor, or a diquark (two flavors; a proton remnant,
/// or the antidiquark left by a diquark break).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum End {
    Q(i64),
    Dq(i64, i64),
}

impl End {
    pub fn is_dq(&self) -> bool {
        matches!(self, End::Dq(..))
    }
    pub fn q(&self) -> i64 {
        match *self {
            End::Q(f) => f,
            End::Dq(..) => panic!("diquark end"),
        }
    }
}

/// A hadron made by the Lund fallback (new_meson / new_baryon descriptors).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hadron {
    Had { fq: i64, fa: i64, vec: i64 },
    Bar { fs: [i64; 3], anti: bool, t: u8 },
    /// omega or eta' (not species of the sim: made as their decay products)
    Res(&'static str),
}

/// What an event product is (collider.py's item tuples).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Lep(i64),
    Gam,
    /// a string end; `fast`: left to the sim (place_fast)
    Q { fl: End, anti: i64, sid: i64, fast: bool },
    /// a gluon of a closed color loop
    G { sid: i64 },
    Had { fq: i64, fa: i64, vec: i64 },
    Bar { fs: [i64; 3], anti: bool, t: u8 },
    Res(&'static str),
}

/// An event product with its lab 4-momentum (MeV). `id` stands for Python's
/// id(item): which boson's products an item is.
#[derive(Clone, Copy, Debug)]
pub struct Item {
    pub id: u64,
    pub kind: Kind,
    pub p4: V4,
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

impl Item {
    pub fn new(kind: Kind, p4: V4) -> Self {
        Item { id: NEXT_ID.fetch_add(1, Ordering::Relaxed), kind, p4 }
    }
    pub fn q(fl: End, anti: i64, p4: V4, sid: i64) -> Self {
        Self::new(Kind::Q { fl, anti, sid, fast: false }, p4)
    }
    /// item_of
    pub fn of(h: Hadron, p4: V4) -> Self {
        Self::new(
            match h {
                Hadron::Had { fq, fa, vec } => Kind::Had { fq, fa, vec },
                Hadron::Bar { fs, anti, t } => Kind::Bar { fs, anti, t },
                Hadron::Res(n) => Kind::Res(n),
            },
            p4,
        )
    }
}

// ---- small vector helpers (numpy semantics) ----

pub fn dot3(a: &[f64], b: &[f64]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn norm3(a: &[f64]) -> f64 {
    dot3(a, a).sqrt()
}

pub fn cross(a: &[f64], b: &[f64]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

pub fn add4(a: &V4, b: &V4) -> V4 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

pub fn sub4(a: &V4, b: &V4) -> V4 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]]
}

pub fn mul4(a: &V4, k: f64) -> V4 {
    [a[0] * k, a[1] * k, a[2] * k, a[3] * k]
}

pub fn div4(a: &V4, k: f64) -> V4 {
    [a[0] / k, a[1] / k, a[2] / k, a[3] / k]
}

/// P[1:] / P[0]
pub fn beta_of(p: &V4) -> [f64; 3] {
    [p[1] / p[0], p[2] / p[0], p[3] / p[0]]
}

pub fn neg3(b: &[f64; 3]) -> [f64; 3] {
    [-b[0], -b[1], -b[2]]
}

/// sqrt(max(P0^2 - |P|^2, floor))
pub fn mass(p: &V4, floor: f64) -> f64 {
    (p[0] * p[0] - dot3(&p[1..], &p[1..])).max(floor).sqrt()
}

/// np.linspace(a, b, n)
pub fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    let step = (b - a) / (n - 1) as f64;
    let mut v: Vec<f64> = (0..n).map(|i| i as f64 * step + a).collect();
    v[n - 1] = b;
    v
}

/// np.cumsum
pub fn cumsum(w: &[f64]) -> Vec<f64> {
    let mut s = 0.0;
    w.iter()
        .map(|&x| {
            s += x;
            s
        })
        .collect()
}

/// np.searchsorted(c, v) (side left)
pub fn searchsorted(c: &[f64], v: f64) -> usize {
    c.partition_point(|&x| x < v)
}

/// searchsorted(cumsum(w), random() * w.sum()): the draw of pick() and co.
pub fn draw(np: &mut NumbaRng, w: &[f64]) -> usize {
    let c = cumsum(w);
    let r = np.random() * crate::pymath::np_sum(w);
    searchsorted(&c, r)
}

/// collider.pick: modes by weight.
pub fn pick<T: Copy>(np: &mut NumbaRng, modes: &[(T, f64)]) -> T {
    let w: Vec<f64> = modes.iter().map(|m| m.1).collect();
    modes[draw(np, &w)].0
}

/// pick_rest: a weight None (here negative) is 1 minus the others.
pub fn pick_rest<T: Copy>(np: &mut NumbaRng, modes: &[(T, f64)]) -> T {
    let rest = 1.0 - crate::pymath::py_sum(modes.iter().filter(|m| m.1 >= 0.0).map(|m| m.1));
    let m: Vec<(T, f64)> = modes.iter().map(|&(t, w)| (t, if w < 0.0 { rest } else { w })).collect();
    pick(np, &m)
}

/// 1 or -1 with equal odds (`1 if random() < 0.5 else -1`)
pub fn sign(np: &mut NumbaRng) -> i64 {
    if np.random() < 0.5 {
        1
    } else {
        -1
    }
}

/// int(random() * 3) % 3
pub fn color(np: &mut NumbaRng) -> i64 {
    ((np.random() * 3.0) as i64) % 3
}

/// Python's '%.Ng' formatting of a float (repr rules for 'g').
pub fn fmt_g(x: f64, prec: usize) -> String {
    if x == 0.0 {
        return "0".into();
    }
    if !x.is_finite() {
        return format!("{x}");
    }
    let p = prec.max(1);
    let e = format!("{:.*e}", p - 1, x);
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    if exp < -4 || exp >= p as i32 {
        let mut m = mant.to_string();
        if m.contains('.') {
            m = m.trim_end_matches('0').trim_end_matches('.').to_string();
        }
        let sign = if exp < 0 { '-' } else { '+' };
        return format!("{m}e{sign}{:02}", exp.abs());
    }
    let dec = (p as i32 - 1 - exp).max(0) as usize;
    let mut s = format!("{:.*}", dec, x);
    if s.contains('.') {
        s = s.trim_end_matches('0').trim_end_matches('.').to_string();
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g_format() {
        assert_eq!(fmt_g(91.1876, 4), "91.19");
        assert_eq!(fmt_g(10.0, 4), "10");
        assert_eq!(fmt_g(0.000123, 3), "0.000123");
        assert_eq!(fmt_g(0.0000123, 3), "1.23e-05");
        assert_eq!(fmt_g(1234.0, 3), "1.23e+03");
        assert_eq!(fmt_g(500.0, 3), "500");
        assert_eq!(fmt_g(1.5, 2), "1.5");
    }
}

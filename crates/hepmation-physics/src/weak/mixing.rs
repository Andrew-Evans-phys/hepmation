//! weak.Decays.kaon_step and b_step: neutral K and B mixing. A neutral kaon
//! carries its quantum state in the K_S, K_L basis (CP violation through
//! eps_K) and shows the flavor with the larger amplitude; a neutral B keeps
//! the species it was made as and its proper time and oscillates as
//! cos^2(x Gamma t / 2). Their decays become jobs for runtime::run_job.
//! Complex arithmetic follows CPython's, so the draws match weak.py.

use super::runtime::{hadron_list, Job, JobKind};
use super::tables::DecayTables;
use crate::pymath::cpow;
use crate::strong::env::{Env, St};
use crate::strong::numba_rng::NumbaRng;
use std::collections::HashMap;
use std::f64::consts::PI;

const HBAR_GEVS: f64 = 6.582119569e-25;
const TAU_KS: f64 = 8.954e-11;
const TAU_KL: f64 = 5.116e-8;
const X_K: f64 = 0.474;
const KL_EXP: f64 = 0.5;

/// A complex number with CPython's arithmetic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cx {
    pub re: f64,
    pub im: f64,
}

impl Cx {
    pub const fn new(re: f64, im: f64) -> Self {
        Cx { re, im }
    }
    pub fn add(self, b: Cx) -> Cx {
        Cx::new(self.re + b.re, self.im + b.im)
    }
    pub fn sub(self, b: Cx) -> Cx {
        Cx::new(self.re - b.re, self.im - b.im)
    }
    pub fn mul(self, b: Cx) -> Cx {
        Cx::new(self.re * b.re - self.im * b.im, self.re * b.im + self.im * b.re)
    }
    /// complex * float (the float made complex, as Python 3.13 does)
    pub fn mulf(self, x: f64) -> Cx {
        self.mul(Cx::new(x, 0.0))
    }
    /// _Py_c_quot
    pub fn div(self, b: Cx) -> Cx {
        let (abr, abi) = (b.re.abs(), b.im.abs());
        if abr >= abi {
            let ratio = b.im / b.re;
            let denom = b.re + b.im * ratio;
            Cx::new((self.re + self.im * ratio) / denom, (self.im - self.re * ratio) / denom)
        } else {
            let ratio = b.re / b.im;
            let denom = b.re * ratio + b.im;
            Cx::new((self.re * ratio + self.im) / denom, (self.im * ratio - self.re) / denom)
        }
    }
    pub fn divf(self, x: f64) -> Cx {
        self.div(Cx::new(x, 0.0))
    }
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
    pub fn neg(self) -> Cx {
        Cx::new(-self.re, -self.im)
    }
}

fn sq(x: f64) -> f64 {
    x * x
}

/// The mixing settings: neutral kaon ids, B pairs (made, partner, x), CP violation.
#[derive(Clone)]
pub struct MixCfg {
    pub k0: i64,
    pub k0b: i64,
    pub b_partner: HashMap<i64, i64>,
    pub x_b: HashMap<i64, f64>,
    pub cpv: bool,
}

fn eps_k(cpv: bool) -> Cx {
    if !cpv {
        return Cx::new(0.0, 0.0);
    }
    let r = 43.52 * (PI / 180.0);
    Cx::new(2.228e-3, 0.0).mul(Cx::new(r.cos(), r.sin()))
}

/// Decays.k_pq: (p, q, N)
pub fn k_pq(cpv: bool) -> (Cx, Cx, f64) {
    let e = eps_k(cpv);
    let one = Cx::new(1.0, 0.0);
    let (p, q) = (one.add(e), one.sub(e));
    (p, q, (sq(p.abs()) + sq(q.abs())).sqrt())
}

/// Decays.k_init
pub fn k_init(own: i64, cpv: bool) -> [Cx; 2] {
    let (p, q, n) = k_pq(cpv);
    let two = Cx::new(2.0, 0.0);
    let c = if own > 0 { Cx::new(n, 0.0).div(two.mul(p)) } else { Cx::new(n, 0.0).div(two.mul(q)) };
    let (cs, cl) = (c, if own > 0 { c } else { c.neg() });
    let nrm = (sq(cs.abs()) + sq(cl.abs())).sqrt();
    [cs.divf(nrm), cl.divf(nrm)]
}

/// Decays.k_flavor: (|K0|^2, |K0bar|^2), normalized
pub fn k_flavor(st: &[Cx; 2], cpv: bool) -> (f64, f64) {
    let (p, q, n) = k_pq(cpv);
    let a = sq(p.mul(st[0].add(st[1])).divf(n).abs());
    let b = sq(q.mul(st[0].sub(st[1])).divf(n).abs());
    (a / (a + b), b / (a + b))
}

/// weak.k_evolve
pub fn k_evolve(st: &[Cx; 2], tau: f64, gs: f64, gl: f64, dm: f64) -> [Cx; 2] {
    let s = st[0].mulf((-0.5 * gs * tau).exp());
    let l = st[1].mulf((-0.5 * gl * tau).exp()).mul(Cx::new((dm * tau).cos(), -(dm * tau).sin()));
    let nrm = (sq(s.abs()) + sq(l.abs())).sqrt();
    [s.divf(nrm), l.divf(nrm)]
}

/// Decays.k_widths: compressed K_S, K_L rates and Delta m
pub fn k_widths(rt: &DecayTables) -> (f64, f64, f64) {
    let gs = rt.rates.weak_n * cpow(HBAR_GEVS / TAU_KS / rt.gamma_n, rt.rates.weak_exp);
    let gl = gs * cpow(TAU_KS / TAU_KL, KL_EXP);
    (gs, gl, X_K * gs)
}

/// k_flip: d s-bar <-> s d-bar
pub fn k_flip(s: &mut St, qi: usize, ai: usize) {
    use super::tables::{FL_D, FL_S};
    for i in [qi, ai] {
        s.fl[i] = if s.fl[i] == FL_D { FL_S } else { FL_D };
    }
}

/// b_flip: d b-bar <-> b d-bar
pub fn b_flip(s: &mut St, qi: usize, ai: usize) {
    s.fl.swap(qi, ai);
}

fn proper_dt(e: &Env, s: &St, qi: usize, ai: usize, dt: f64) -> f64 {
    let u2 = sq(s.vx[qi] + s.vx[ai]) + sq(s.vy[qi] + s.vy[ai]) + sq(s.vz[qi] + s.vz[ai]);
    let c = e.k.c_light;
    dt / (1.0 + u2 / 4.0 / (c * c)).sqrt()
}

/// Decays.kaon_step up to its jobs. Returns (jobs, k_osc flips).
pub fn kaon_plan(e: &Env, s: &mut St, rt: &DecayTables, kst: &mut HashMap<(i64, i64), [Cx; 2]>, cfg: &MixCfg,
                 np: &mut NumbaRng, dt: f64) -> (Vec<Job>, i64) {
    if s.n == 0 {
        kst.clear();
        return (Vec::new(), 0);
    }
    let (hm, hk) = hadron_list(e, s);
    let sel: Vec<usize> = (0..hm.len()).filter(|&h| hk[h] == cfg.k0 || hk[h] == cfg.k0b).collect();
    if sel.is_empty() {
        kst.clear();
        return (Vec::new(), 0);
    }
    let (gs, gl, dm) = k_widths(rt);
    let mut new = HashMap::new();
    let mut jobs = Vec::new();
    let mut osc = 0;
    for h in sel {
        let (i0, i1) = (hm[h][0] as usize, hm[h][1] as usize);
        let (qi, ai) = if s.a[i0] == 0 { (i0, i1) } else { (i1, i0) };
        let key = (s.uid[qi], s.uid[ai]);
        let own = if hk[h] == cfg.k0 { 1 } else { -1 };
        let st = kst.get(&key).copied().unwrap_or_else(|| k_init(own, cfg.cpv));
        let tau = proper_dt(e, s, qi, ai, dt);
        let (ws, wl) = (gs * sq(st[0].abs()), gl * sq(st[1].abs()));
        if np.random() < (ws + wl) * tau {
            jobs.push(Job::mixing(vec![key.0, key.1], hk[h], JobKind::Kaon { own, st, ps: ws / (ws + wl) }));
            continue;
        }
        let st = k_evolve(&st, tau, gs, gl, dm);
        let (fa, fb) = k_flavor(&st, cfg.cpv);
        if (if own > 0 { fb } else { fa }) > 0.5 {
            k_flip(s, qi, ai);
            osc += 1;
        }
        new.insert(key, st);
    }
    *kst = new;
    (jobs, osc)
}

/// Decays.b_step up to its jobs. Returns (jobs, b_osc flips).
pub fn b_plan(e: &Env, s: &mut St, rt: &DecayTables, bst: &mut HashMap<(i64, i64), (i64, f64)>, cfg: &MixCfg,
              np: &mut NumbaRng, dt: f64) -> (Vec<Job>, i64) {
    if s.n == 0 {
        bst.clear();
        return (Vec::new(), 0);
    }
    let (hm, hk) = hadron_list(e, s);
    let sel: Vec<usize> = (0..hm.len()).filter(|&h| cfg.b_partner.contains_key(&hk[h])).collect();
    if sel.is_empty() {
        bst.clear();
        return (Vec::new(), 0);
    }
    let mut new = HashMap::new();
    let mut jobs = Vec::new();
    let mut osc = 0;
    for h in sel {
        let (i0, i1) = (hm[h][0] as usize, hm[h][1] as usize);
        let (qi, ai) = if s.a[i0] == 0 { (i0, i1) } else { (i1, i0) };
        let key = (s.uid[qi], s.uid[ai]);
        let sid = hk[h];
        let (made, mut t) = bst.get(&key).copied().unwrap_or((sid, 0.0));
        let g = rt.rate.get(&made).copied().unwrap_or(0.0);
        let tau = proper_dt(e, s, qi, ai, dt);
        t += tau;
        let p_same = sq((0.5 * cfg.x_b[&made] * g * t).cos());
        if g > 0.0 && np.random() < g * tau {
            let want = if np.random() < p_same { made } else { cfg.b_partner[&made] };
            jobs.push(Job::mixing(vec![key.0, key.1], sid, JobKind::B { want }));
            continue;
        }
        let want = if p_same >= 0.5 { made } else { cfg.b_partner[&made] };
        if want != sid {
            b_flip(s, qi, ai);
            osc += 1;
        }
        new.insert(key, (made, t));
    }
    *bst = new;
    (jobs, osc)
}

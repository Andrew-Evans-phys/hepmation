//! weak.Decays.execute: carrying out one decay of a sim hadron. The parent
//! decays in its own rest frame with its invariant mass (PDG mass, excitation
//! and internal motion) and the products are boosted with its velocity; the
//! hadrons' relative motion is then scaled (set_motion) so the sim's energy,
//! cross terms with the neighbors included, is conserved. A heavy pair that
//! annihilates into a light one (a "string" channel) keeps the parent's whole
//! energy and momentum and breaks by the sim's own rules.
//!
//! Random numbers come from numpy's legacy stream (`np`) as weak.py draws
//! them; give_energy draws from Numba's (`nb`).

use super::tables::{lep_m, lowest, species, Channel, Q, LEPTON_CONJ};
use crate::em::leptons::Lep;
use crate::pymath::{np_sum, py_sum, pymod};
use crate::strong::energy::{hadron_energy, local_energy};
use crate::strong::env::{Env, St};
use crate::strong::events::{Gl, Ph};
use crate::strong::kinematics::{motion_state, set_motion, Kind};
use crate::strong::numba_rng::NumbaRng;
use crate::strong::strings::give_energy;
use hepmation_core::units::{E0_MEV, MQ_MEV, P0_MEV};
use std::f64::consts::PI;

type V4 = [f64; 4];

fn dot3(a: &[f64], b: &[f64]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// weak.rand_unit
pub fn rand_unit(rng: &mut NumbaRng, three_d: bool) -> [f64; 3] {
    if three_d {
        let ct = 2.0 * rng.random() - 1.0;
        let st = (1.0 - ct * ct).sqrt();
        let ph = 2.0 * PI * rng.random();
        return [st * ph.cos(), st * ph.sin(), ct];
    }
    let ph = 2.0 * PI * rng.random();
    [ph.cos(), ph.sin(), 0.0]
}

/// weak.boost4: Lorentz boost of p by velocity beta (units of c).
pub fn boost4(p: &V4, beta: &[f64; 3]) -> V4 {
    let b2 = dot3(beta, beta);
    if b2 < 1e-16 {
        return *p;
    }
    let g = 1.0 / (1.0 - b2).sqrt();
    let bp = dot3(beta, &p[1..]);
    let e = g * (p[0] + bp);
    let f = (g - 1.0) * bp / b2 + g * p[0];
    [e, p[1] + f * beta[0], p[2] + f * beta[1], p[3] + f * beta[2]]
}

/// weak.two_body
pub fn two_body(rng: &mut NumbaRng, m: f64, m1: f64, m2: f64, three_d: bool) -> [V4; 2] {
    let p = super::tables::p2(m, m1, m2);
    let n = rand_unit(rng, three_d);
    [
        [(p * p + m1 * m1).sqrt(), p * n[0], p * n[1], p * n[2]],
        [(p * p + m2 * m2).sqrt(), -p * n[0], -p * n[1], -p * n[2]],
    ]
}

/// weak.decay_momenta: 4-momenta in the parent frame for 2 or 3 bodies.
pub fn decay_momenta(rng: &mut NumbaRng, m: f64, masses: &[f64], three_d: bool) -> Vec<V4> {
    if masses.len() == 2 {
        return two_body(rng, m, masses[0], masses[1], three_d).to_vec();
    }
    let (m1, m2, m3) = (masses[0], masses[1], masses[2]);
    let (lo, hi) = (m2 + m3, m - m1);
    let p2 = super::tables::p2;
    let wmax = p2(m, m1, lo) * p2(hi, m2, m3) + 1e-12;
    let mut m23 = lo;
    for _ in 0..200 {
        m23 = lo + rng.random() * (hi - lo);
        let w = p2(m, m1, m23) * p2(m23, m2, m3);
        if rng.random() * wmax <= w {
            break;
        }
    }
    let [a, b] = two_body(rng, m, m1, m23, three_d);
    let [c, d] = two_body(rng, m23, m2, m3, three_d);
    let beta = [b[1] / b[0], b[2] / b[0], b[3] / b[0]];
    vec![a, boost4(&c, &beta), boost4(&d, &beta)]
}

/// weak.mirror_spins
pub fn mirror_spins(hq: &[Q], spn: Vec<i64>) -> Vec<i64> {
    if hq.len() == 2 && hq[0].0 != hq[1].0 {
        let hi = hq[0].0.max(hq[1].0);
        return hq.iter().map(|q| if q.0 == hi { 1 } else { -1 }).collect();
    }
    spn
}

/// The Sim's lists a decay writes to, besides the quarks.
pub struct World<'a, 'b> {
    pub e: &'a Env<'a>,
    pub s: &'a mut St<'b>,
    pub gl: &'a mut Gl<'b>,
    pub lep: &'a mut Lep<'b>,
    pub ph: &'a mut Ph<'b>,
    pub uidc: &'a mut i64,
    pub hc: &'a mut i64,
    /// K and B flavor flips (k_osc, b_osc) made here
    pub osc: [i64; 2],
}

impl World<'_, '_> {
    fn d(&self) -> f64 {
        self.e.d()
    }

    pub fn wrapz(&self, z: f64) -> f64 {
        let d = self.d();
        if d > 0.0 {
            pymod(z, d)
        } else {
            0.0
        }
    }

    fn dz(&self, d: f64) -> f64 {
        let dd = self.d();
        if dd <= 0.0 {
            return d * 0.0;
        }
        pymod(d + dd / 2.0, dd) - dd / 2.0
    }

    /// Sim.add (spin given, nonzero).
    #[allow(clippy::too_many_arguments)]
    pub fn add(&mut self, np: &mut NumbaRng, x: f64, y: f64, c: i64, a: i64, fl: i64, sp: i64, z: f64) -> bool {
        let i = self.s.n;
        if i >= self.s.x.len() {
            return false;
        }
        let (w, h, d) = (self.e.w(), self.e.h(), self.d());
        self.s.x[i] = pymod(x, w);
        self.s.y[i] = pymod(y, h);
        let jit = if d > 0.0 { 1.5 * (np.random() - 0.5) } else { 0.0 };
        self.s.z[i] = self.wrapz(z + jit);
        self.s.vx[i] = 0.0;
        self.s.vy[i] = 0.0;
        self.s.vz[i] = 0.0;
        self.s.c[i] = c;
        self.s.a[i] = a;
        self.s.fl[i] = fl;
        self.s.sp[i] = sp;
        self.s.uid[i] = *self.uidc;
        *self.uidc += 1;
        self.s.age[i] = 0.0;
        self.s.hg[i] = -1;
        self.s.n += 1;
        true
    }

    /// Sim.remove: shift the arrays down and drop i's gluon lines.
    pub fn remove(&mut self, i: usize) {
        let n = self.s.n;
        macro_rules! shift {
            ($($f:ident),*) => { $( self.s.$f.copy_within(i + 1..n, i); )* };
        }
        shift!(x, y, z, vx, vy, vz, c, a, fl, sp, uid, age, hg);
        self.s.n -= 1;
        let g = self.gl.n as usize;
        let ii = i as i64;
        let mut k = 0;
        for t in 0..g {
            if self.gl.a[t] != ii && self.gl.b[t] != ii {
                self.gl.a[k] = self.gl.a[t];
                self.gl.b[k] = self.gl.b[t];
                self.gl.t[k] = self.gl.t[t];
                self.gl.ca[k] = self.gl.ca[t];
                self.gl.cb[k] = self.gl.cb[t];
                k += 1;
            }
        }
        self.gl.n = k as i64;
        for t in 0..k {
            if self.gl.a[t] > ii {
                self.gl.a[t] -= 1;
            }
            if self.gl.b[t] > ii {
                self.gl.b[t] -= 1;
            }
        }
    }

    pub fn bind(&mut self, idx: &[usize]) {
        for &i in idx {
            self.s.hg[i] = *self.hc;
        }
        *self.hc += 1;
    }

    fn members(idx: &[usize]) -> [i64; 3] {
        [idx[0] as i64, idx[1] as i64, if idx.len() == 3 { idx[2] as i64 } else { -1 }]
    }

    /// Sim.ground_size
    fn ground_size(&self, ii: &[usize]) -> f64 {
        let k = self.e.lk.species_id(Self::members(ii), self.s.a, self.s.fl, self.s.sp) as usize;
        if ii.len() == 2 {
            self.e.p(self.e.k.pgs_m + k)
        } else {
            self.e.p(self.e.k.all.idx("PGS_B") + k)
        }
    }

    /// Sim.to_ground_size: scale the hadron about its center to its ground size.
    pub fn to_ground_size(&mut self, ii: &[usize]) {
        let (w, h, d) = (self.e.w(), self.e.h(), self.d());
        let (x0, y0, z0) = (self.s.x[ii[0]], self.s.y[ii[0]], self.s.z[ii[0]]);
        let dx: Vec<f64> = ii.iter().map(|&i| pymod(self.s.x[i] - x0 + w / 2.0, w) - w / 2.0).collect();
        let dy: Vec<f64> = ii.iter().map(|&i| pymod(self.s.y[i] - y0 + h / 2.0, h) - h / 2.0).collect();
        let dz: Vec<f64> = ii.iter().map(|&i| self.dz(self.s.z[i] - z0)).collect();
        let k = ii.len() as f64;
        let mean = |v: &[f64]| np_sum(v) / k;
        let (cx, cy, cz) = (mean(&dx), mean(&dy), mean(&dz));
        let sq = |i: usize, j: usize| {
            (dx[i] - dx[j]) * (dx[i] - dx[j]) + (dy[i] - dy[j]) * (dy[i] - dy[j]) + (dz[i] - dz[j]) * (dz[i] - dz[j])
        };
        let cur = if ii.len() == 2 { sq(1, 0).sqrt() } else { ((sq(0, 1) + sq(0, 2) + sq(1, 2)) / 3.0).sqrt() };
        if cur <= 1e-9 {
            return;
        }
        let f = self.ground_size(ii) / cur;
        for (t, &i) in ii.iter().enumerate() {
            self.s.x[i] = pymod(x0 + cx + f * (dx[t] - cx), w);
            self.s.y[i] = pymod(y0 + cy + f * (dy[t] - cy), h);
            if d > 0.0 {
                self.s.z[i] = self.wrapz(z0 + cz + f * (dz[t] - cz));
            }
        }
    }

    /// Put hadron ii at its ground size, then stretch it about its center
    /// until its rest energy is m (MeV): an excited level of the sim is a
    /// stretched string (levels.rs).
    pub fn stretch_to_mass(&mut self, ii: &[usize], m: f64) {
        self.to_ground_size(ii);
        if self.rest(ii) >= m {
            return;
        }
        let (w, h, d) = (self.e.w(), self.e.h(), self.d());
        let (x0, y0, z0) = (self.s.x[ii[0]], self.s.y[ii[0]], self.s.z[ii[0]]);
        let dx: Vec<f64> = ii.iter().map(|&i| pymod(self.s.x[i] - x0 + w / 2.0, w) - w / 2.0).collect();
        let dy: Vec<f64> = ii.iter().map(|&i| pymod(self.s.y[i] - y0 + h / 2.0, h) - h / 2.0).collect();
        let dz: Vec<f64> = ii.iter().map(|&i| self.dz(self.s.z[i] - z0)).collect();
        let k = ii.len() as f64;
        let (cx, cy, cz) = (dx.iter().sum::<f64>() / k, dy.iter().sum::<f64>() / k, dz.iter().sum::<f64>() / k);
        let put = |me: &mut Self, f: f64| {
            for (t, &i) in ii.iter().enumerate() {
                me.s.x[i] = pymod(x0 + cx + f * (dx[t] - cx), w);
                me.s.y[i] = pymod(y0 + cy + f * (dy[t] - cy), h);
                if d > 0.0 {
                    me.s.z[i] = me.wrapz(z0 + cz + f * (dz[t] - cz));
                }
            }
            me.rest(ii)
        };
        let (mut lo, mut hi) = (1.0, 2.0);
        while put(self, hi) < m && hi < 256.0 {
            lo = hi;
            hi *= 2.0;
        }
        for _ in 0..50 {
            let mid = 0.5 * (lo + hi);
            if put(self, mid) < m {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        put(self, 0.5 * (lo + hi));
    }

    /// rest energy (MeV) of hadron ii
    fn rest(&self, ii: &[usize]) -> f64 {
        hadron_energy(self.e, self.s, Self::members(ii)) * E0_MEV
    }

    fn local(&self, ii: &[usize]) -> f64 {
        local_energy(self.e, self.s, ii, self.s.n) * E0_MEV
    }

    fn motion(&self, ii: &[usize]) -> (f64, f64, f64, f64) {
        let kd = Kind { hg: &*self.s.hg, a: &*self.s.a, fl: &*self.s.fl, sp: &*self.s.sp };
        motion_state(self.e.lk, ii, self.s.vx, self.s.vy, self.s.vz, &kd)
    }

    fn set_motion(&mut self, ii: &[usize], ek: f64, px: f64, py: f64, pz: f64) -> bool {
        let s = &mut *self.s;
        let kd = Kind { hg: &*s.hg, a: &*s.a, fl: &*s.fl, sp: &*s.sp };
        set_motion(self.e.lk, ii, ek, px, py, pz, s.vx, s.vy, s.vz, &kd)
    }

    /// weak.Decays.match_momentum
    fn match_momentum(&mut self, ii: &[usize], pm: f64) {
        for _ in 0..30 {
            let (_, px, py, pz) = self.motion(ii);
            let pg = (px * px + py * py + pz * pz).sqrt();
            if pg <= 0.0 || (pg - pm).abs() <= 1e-12 * pm.max(1.0) {
                return;
            }
            let f = pm / pg;
            for &i in ii {
                self.s.vx[i] *= f;
                self.s.vy[i] *= f;
                self.s.vz[i] *= f;
            }
        }
    }

    fn lepton_mass(&self, kd: i64) -> f64 {
        use super::tables::{LE_MUM, LE_MUP, LE_TAUM, LE_TAUP};
        let c = &self.e.k.all;
        if kd == LE_MUM || kd == LE_MUP {
            return c.get("M_MU");
        }
        if kd == LE_TAUM || kd == LE_TAUP {
            return c.get("M_TAU");
        }
        if self.e.k.table("LEPTON_Q")[kd as usize] == 0.0 {
            0.0
        } else {
            self.e.p(c.idx("MEL"))
        }
    }

    pub fn add_lepton(&mut self, x: f64, y: f64, vx: f64, vy: f64, kd: i64, z: f64, vz: f64) -> bool {
        let m = self.lep.n as usize;
        if m >= self.lep.x.len() {
            return false;
        }
        self.lep.x[m] = pymod(x, self.e.w());
        self.lep.y[m] = pymod(y, self.e.h());
        self.lep.z[m] = self.wrapz(z);
        self.lep.vx[m] = vx;
        self.lep.vy[m] = vy;
        self.lep.vz[m] = if self.d() > 0.0 { vz } else { 0.0 };
        self.lep.k[m] = kd;
        self.lep.n += 1;
        true
    }

    pub fn add_photon(&mut self, x: f64, y: f64, px: f64, py: f64, z: f64, pz: f64) -> bool {
        let m = self.ph.n as usize;
        if m >= self.ph.x.len() {
            return false;
        }
        self.ph.x[m] = pymod(x, self.e.w());
        self.ph.y[m] = pymod(y, self.e.h());
        self.ph.z[m] = self.wrapz(z);
        self.ph.px[m] = px;
        self.ph.py[m] = py;
        self.ph.pz[m] = if self.d() > 0.0 { pz } else { 0.0 };
        self.ph.t[m] = 0.0;
        self.ph.n += 1;
        true
    }

    fn restore_pos(&mut self, idx: &[usize], pos0: &[[f64; 3]]) {
        for (k, &i) in idx.iter().enumerate() {
            self.s.x[i] = pos0[k][0];
            self.s.y[i] = pos0[k][1];
            self.s.z[i] = pos0[k][2];
        }
    }

    fn undo(&mut self, idx: &[usize], old_fl: &[i64], old_sp: &[i64], n_before: usize) {
        for (k, &i) in idx.iter().enumerate() {
            self.s.fl[i] = old_fl[k];
            self.s.sp[i] = old_sp[k];
        }
        while self.s.n > n_before {
            let last = self.s.n - 1;
            self.remove(last);
        }
    }

    /// weak.Decays.annihilate_string
    fn annihilate_string(&mut self, np: &mut NumbaRng, idx: &[usize], ch: &Channel, e_par: f64, p_par: [f64; 3],
                         old_fl: &[i64]) -> bool {
        let d = self.d();
        let u0: Vec<[f64; 3]> = idx.iter().map(|&i| [self.s.vx[i], self.s.vy[i], self.s.vz[i]]).collect();
        let heir = ch.heir.as_ref().expect("a string channel has an heir");
        for (k, &i) in idx.iter().enumerate() {
            self.s.fl[i] = heir[k];
        }
        let mut n = [np.normal(), np.normal(), np.normal()];
        if d <= 0.0 {
            n[2] = 0.0;
        }
        let nn = dot3(&n, &n).sqrt();
        for v in n.iter_mut() {
            *v /= nn;
        }
        for (&i, sg) in idx.iter().zip([1.0, -1.0]) {
            self.s.vx[i] += sg * 0.5 * n[0];
            self.s.vy[i] += sg * 0.5 * n[1];
            self.s.vz[i] += sg * 0.5 * n[2];
        }
        let eh = self.rest(idx) / E0_MEV;
        let mut pm = [p_par[0] / P0_MEV, p_par[1] / P0_MEV, p_par[2] / P0_MEV];
        if d <= 0.0 {
            pm[2] = 0.0;
        }
        let vmax = self.e.k.all.get("VMAX_REL");
        if self.set_motion(idx, e_par / E0_MEV - eh, pm[0], pm[1], pm[2]) {
            let vm = idx.iter().map(|&i| self.s.vx[i].abs().max(self.s.vy[i].abs()).max(self.s.vz[i].abs()))
                .fold(0.0, f64::max);
            if vm < vmax {
                return true;
            }
        }
        for (k, &i) in idx.iter().enumerate() {
            self.s.fl[i] = old_fl[k];
            self.s.vx[i] = u0[k][0];
            self.s.vy[i] = u0[k][1];
            self.s.vz[i] = u0[k][2];
        }
        false
    }
}

enum Prod {
    Heir(Vec<usize>),
    Had(Vec<usize>),
    Lep(i64),
    Gam,
}

/// What execute did: whether the decay happened, and where (for the log).
pub struct ExecOut {
    pub ok: bool,
    pub cx: f64,
    pub cy: f64,
}

/// weak.Decays.execute after the channel is picked (a gluon channel is the
/// collider's). idx are the parent's quarks in canon order, qs their
/// (flavor, anti) pairs; `others` the other nucleons' quarks of its nucleus.
#[allow(clippy::too_many_arguments)]
pub fn execute(wd: &mut World, np: &mut NumbaRng, nb: &mut NumbaRng, idx: &[usize], qs: &[Q], ch: &Channel,
               shift: f64, extra: f64, others: &[usize]) -> ExecOut {
    let (w, h, d) = (wd.e.w(), wd.e.h(), wd.d());
    let three_d = d > 0.0;
    let (ek, ppx, ppy, ppz) = wd.motion(idx);
    let e_par = wd.rest(idx) + ek * E0_MEV;
    let v_par: Vec<[f64; 3]> = idx.iter().map(|&i| [wd.s.vx[i], wd.s.vy[i], wd.s.vz[i]]).collect();
    let x_par = wd.local(idx) - wd.rest(idx);
    let p_par = [ppx * P0_MEV, ppy * P0_MEV, ppz * P0_MEV];
    let e_avail = ch.m_nom.unwrap_or_else(|| (e_par * e_par - dot3(&p_par, &p_par)).max(0.0).sqrt()) + shift;
    let (x0, y0, z0) = (wd.s.x[idx[0]], wd.s.y[idx[0]], wd.s.z[idx[0]]);
    let k = idx.len() as f64;
    let gx: Vec<f64> = idx.iter().map(|&i| pymod(wd.s.x[i] - x0 + w / 2.0, w) - w / 2.0).collect();
    let gy: Vec<f64> = idx.iter().map(|&i| pymod(wd.s.y[i] - y0 + h / 2.0, h) - h / 2.0).collect();
    let gz: Vec<f64> = idx.iter().map(|&i| wd.dz(wd.s.z[i] - z0)).collect();
    let (cx, cy, cz) = (x0 + np_sum(&gx) / k, y0 + np_sum(&gy) / k, z0 + np_sum(&gz) / k);
    let fail = ExecOut { ok: false, cx, cy };
    let old_fl: Vec<i64> = idx.iter().map(|&i| wd.s.fl[i]).collect();
    let old_sp: Vec<i64> = idx.iter().map(|&i| wd.s.sp[i]).collect();
    let pos0: Vec<[f64; 3]> = idx.iter().map(|&i| [wd.s.x[i], wd.s.y[i], wd.s.z[i]]).collect();
    if ch.string {
        let ok = wd.annihilate_string(np, idx, ch, e_par, p_par, &old_fl);
        return ExecOut { ok, cx, cy };
    }
    let n_before = wd.s.n;
    let mut masses: Vec<f64> = Vec::new();
    let mut prods: Vec<Prod> = Vec::new();
    if let Some(heir) = &ch.heir {
        let hq: Vec<Q> = heir.iter().zip(qs).map(|(&f, q)| (f, q.1)).collect();
        let mut spn = mirror_spins(&hq, lowest(wd.e.lk, &hq).3);
        if let Some(hs) = &ch.heir_sp {
            spn = hs.clone();
        }
        if hq.len() == 2 && hq[0].0 == hq[1].0 && spn[0] != spn[1] {
            spn = if wd.s.uid[idx[0]] < wd.s.uid[idx[1]] { vec![1, -1] } else { vec![-1, 1] };
        }
        for (t, &i) in idx.iter().enumerate() {
            wd.s.fl[i] = heir[t];
            wd.s.sp[i] = spn[t];
        }
        if let Some(mt) = ch.heir_m {
            wd.stretch_to_mass(idx, mt);
        }
        masses.push(wd.rest(idx));
        prods.push(Prod::Heir(idx.to_vec()));
    }
    let flipped = idx.len() == 2 && qs[0].1 == 1;
    for hq0 in &ch.hadrons {
        let mut hq: Vec<Q> = if flipped { hq0.iter().map(|&(f, a)| (f, 1 - a)).collect() } else { hq0.clone() };
        if hq.len() == 2 && hq[0].0 != hq[1].0 {
            hq.sort_by_key(|q| -q.0);
        } else if hq.len() == 2 && idx.len() == 3 {
            let anti_b = qs[0].1 != 0;
            hq.sort_by_key(|q| if anti_b { -q.1 } else { q.1 });
        }
        let (_, _, _, spn) = lowest(wd.e.lk, &hq);
        let spn = mirror_spins(&hq, spn);
        let ang = np.random() * 2.0 * PI;
        let col = ((np.random() * 3.0) as i64) % 3;
        let start = wd.s.n;
        let nq = hq.len();
        for (t, &(f, a)) in hq.iter().enumerate() {
            let r = if nq == 3 { 5.0 } else { 4.0 };
            let th = ang + t as f64 * 2.0 * PI / nq as f64;
            let c = if nq == 3 { t as i64 } else { col };
            wd.add(np, cx + r * th.cos(), cy + r * th.sin(), c, a, f, spn[t], cz);
        }
        let new: Vec<usize> = (start..wd.s.n).collect();
        wd.bind(&new);
        wd.to_ground_size(&new);
        masses.push(wd.rest(&new));
        prods.push(Prod::Had(new));
    }
    for &l0 in &ch.leptons {
        let l = if flipped { LEPTON_CONJ[l0 as usize] } else { l0 };
        masses.push(lep_m(l));
        prods.push(Prod::Lep(l));
    }
    for _ in 0..ch.photons {
        masses.push(0.0);
        prods.push(Prod::Gam);
    }
    let msum = py_sum(masses.iter().copied());
    if msum >= e_avail || prods.len() < 2 {
        wd.undo(idx, &old_fl, &old_sp, n_before);
            wd.restore_pos(idx, &pos0);
        return fail;
    }
    if extra != 0.0 && others.len() >= 2 {
        let s = &mut *wd.s;
        if !give_energy(nb, others, s.vx, s.vy, s.vz, extra / E0_MEV, d) {
            wd.undo(idx, &old_fl, &old_sp, n_before);
            wd.restore_pos(idx, &pos0);
            return fail;
        }
    }
    let moms = decay_momenta(np, e_avail, &masses, three_d);
    let beta = [p_par[0] / e_par, p_par[1] / e_par, p_par[2] / e_par];
    let moms: Vec<V4> = moms.iter().map(|p| boost4(p, &beta)).collect();
    let dir_of = |p: &V4| {
        let pn = dot3(&p[1..], &p[1..]).sqrt();
        let dv = if pn > 0.0 { [p[1] / pn, p[2] / pn, p[3] / pn] } else { [1.0, 0.0, 0.0] };
        (pn, dv)
    };
    for (pr, p) in prods.iter().zip(&moms) {
        let (data, had) = match pr {
            Prod::Heir(v) => (v, false),
            Prod::Had(v) => (v, true),
            _ => continue,
        };
        let (pn, dirv) = dir_of(p);
        let qs_d: Vec<Q> = data.iter().map(|&i| (wd.s.fl[i], wd.s.a[i])).collect();
        let sp_d: Vec<i64> = data.iter().map(|&i| wd.s.sp[i]).collect();
        let sid = species(wd.e.lk, &qs_d, &sp_d) as usize;
        let mq = (if data.len() == 3 { wd.e.lk.bar_m[sid] } else { wd.e.lk.mes_m[sid] }) / MQ_MEV;
        let un = [p[1] / P0_MEV / mq, p[2] / P0_MEV / mq, p[3] / P0_MEV / mq];
        for &i in data {
            wd.s.vx[i] = un[0];
            wd.s.vy[i] = un[1];
            wd.s.vz[i] = if three_d { un[2] } else { 0.0 };
        }
        wd.match_momentum(data, pn / P0_MEV);
        if had {
            let off = 9.0 + 4.0 * np.random();
            for &i in data {
                wd.s.x[i] = pymod(wd.s.x[i] + dirv[0] * off, w);
                wd.s.y[i] = pymod(wd.s.y[i] + dirv[1] * off, h);
                if three_d {
                    wd.s.z[i] = pymod(wd.s.z[i] + dirv[2] * off, d);
                }
            }
        }
    }
    let hq_: Vec<(&Vec<usize>, &V4, f64)> = prods
        .iter()
        .zip(&moms)
        .zip(&masses)
        .filter_map(|((pr, p), &m)| match pr {
            Prod::Heir(v) | Prod::Had(v) => Some((v, p, m)),
            _ => None,
        })
        .collect();
    if hq_.len() >= 2 {
        let ii: Vec<usize> = hq_.iter().flat_map(|(v, _, _)| v.iter().copied()).collect();
        let mut x_new = wd.local(&ii) - py_sum(hq_.iter().map(|(v, _, _)| wd.rest(v)));
        if ch.heir.is_none() {
            let both: Vec<usize> = ii.iter().chain(idx).copied().collect();
            x_new -= wd.local(&ii) + wd.local(idx) - wd.local(&both);
        }
        let ekt = (py_sum(hq_.iter().map(|(_, p, m)| p[0] - m)) - (x_new - x_par)) / E0_MEV;
        let mut pt = [0.0f64; 3];
        for (_, p, _) in &hq_ {
            for c in 0..3 {
                pt[c] += p[c + 1];
            }
        }
        let mut pt = [pt[0] / P0_MEV, pt[1] / P0_MEV, pt[2] / P0_MEV];
        if d <= 0.0 {
            pt[2] = 0.0;
        }
        if !wd.set_motion(&ii, ekt, pt[0], pt[1], pt[2]) {
            for (t, &i) in idx.iter().enumerate() {
                wd.s.vx[i] = v_par[t][0];
                wd.s.vy[i] = v_par[t][1];
                wd.s.vz[i] = v_par[t][2];
            }
            wd.undo(idx, &old_fl, &old_sp, n_before);
            wd.restore_pos(idx, &pos0);
            return fail;
        }
    }
    let lq = wd.e.k.table("LEPTON_Q").to_vec();
    let (c_nu, vmax) = (wd.e.k.all.get("C_NU"), wd.e.k.all.get("VMAX_REL"));
    for (pr, p) in prods.iter().zip(&moms) {
        let (_, dirv) = dir_of(p);
        match pr {
            Prod::Lep(l) => {
                let off = 8.0;
                let xx = [cx + dirv[0] * off, cy + dirv[1] * off, cz + dirv[2] * off];
                let mut v;
                if lq[*l as usize] == 0.0 {
                    v = [c_nu * dirv[0], c_nu * dirv[1], c_nu * dirv[2]];
                } else {
                    let msim = wd.lepton_mass(*l);
                    v = [p[1] / P0_MEV / msim, p[2] / P0_MEV / msim, p[3] / P0_MEV / msim];
                    let vm = dot3(&v, &v).sqrt();
                    if vm > vmax {
                        for c in v.iter_mut() {
                            *c *= vmax / vm;
                        }
                    }
                }
                wd.add_lepton(xx[0], xx[1], v[0], v[1], *l, xx[2], v[2]);
            }
            Prod::Gam => {
                let xx = [cx + dirv[0] * 6.0, cy + dirv[1] * 6.0, cz + dirv[2] * 6.0];
                wd.add_photon(xx[0], xx[1], p[1] / P0_MEV, p[2] / P0_MEV, xx[2], p[3] / P0_MEV);
            }
            _ => {}
        }
    }
    if ch.heir.is_none() {
        let mut gone = idx.to_vec();
        gone.sort_unstable_by(|a, b| b.cmp(a));
        for i in gone {
            wd.remove(i);
        }
    }
    ExecOut { ok: true, cx, cy }
}

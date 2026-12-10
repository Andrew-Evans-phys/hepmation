//! atoms.py (Atoms.step): leptons bound to nuclei as discrete shell-model
//! states. Capture of free charged leptons, dipole emission with the 2s
//! two-photon decay, the bound leptons' screening force on free ones,
//! annihilation of bound leptons with antileptons, atomic photons (move,
//! resonant absorption, photoionization, escape) and ionization by nuclear
//! photons. Bound muon decay and capture stay with the weak decays (Python
//! until phase 5): the step runs in two parts, `step_a` before them and
//! `step_b` after.
//!
//! Random numbers: the layer draws from numpy's legacy global stream (the
//! same Mersenne Twister as Numba's, see `numba_rng`) and the photon emitters
//! from Numba's, as the Python layer does, so both can be compared bit for bit.

use crate::em::leptons::{emit_photons3_rel, Lep};
use crate::pymath::{cpow, np_sum, pymod};
use crate::sort::argsort_numba;
use crate::strong::env::{Env, St};
use crate::strong::events::{emit_photon_pair_rel, Ph};
use crate::strong::kinematics::gamq;
use crate::strong::numba_rng::NumbaRng;
use hepmation_core::units::MQ_E0;
use std::collections::HashMap;
use std::f64::consts::PI;

const RY_EV: f64 = 13.6057;
const R_CAP: f64 = 40.0;
const CAP_RATE: f64 = 1.0;
const EMIT_RATE: f64 = 0.25;
const R_ABS: f64 = 45.0;
const ABS_P: f64 = 0.6;
const ION_P: f64 = 0.15;
const LINE_TOL: f64 = 2e-3;
const N_MAX: i64 = 5;
const TWO_PHOTON_RATE: f64 = 0.01;
const ESC_V: f64 = 4.0;
const MU_ME: f64 = 206.768;
const BANN_RATE: f64 = 1.0;

const LE_MUM: i64 = 4;
const LE_MUP: i64 = 5;
const LE_TAUM: i64 = 8;
const LE_TAUP: i64 = 9;

fn heavy(kd: i64) -> bool {
    kd == LE_MUM || kd == LE_MUP
}

fn cap_of(l: i64) -> i64 {
    2 * (2 * l + 1)
}

/// A bound lepton (atoms.py `be` entry): anchor quark uid, level (n, l),
/// cloud angle, position (its nucleus') and kind. `id` stands for the
/// Python list's identity.
#[derive(Clone, Debug)]
pub struct Bound {
    pub id: u64,
    pub uid: i64,
    pub n: i64,
    pub l: i64,
    pub ang: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub kd: i64,
}

/// An atomic photon (atoms.py `ap` entry).
#[derive(Clone, Debug)]
pub struct APh {
    pub x: f64,
    pub y: f64,
    pub ux: f64,
    pub uy: f64,
    pub ev: f64,
    pub age: f64,
    pub src: i64,
    pub z: f64,
    pub uz: f64,
}

/// One nucleus from Atoms.find_nuclei.
#[derive(Clone, Debug)]
pub struct Nuc {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub zc: i64,
    pub r: f64,
}

/// The nuclei and their member quarks (fast.nuclei_kernel's mem_uid,
/// mem_k, mem_idx).
pub struct Nuclei<'a> {
    pub nuc: Vec<Nuc>,
    pub mu: &'a [i64],
    pub mk: &'a [i64],
    pub mi: &'a [i64],
}

/// The layer's state between steps plus this step's counters.
#[derive(Clone, Default)]
pub struct Atoms {
    pub be: Vec<Bound>,
    pub ap: Vec<APh>,
    pub next_id: u64,
    pub lines: i64,
    pub absorbed: i64,
    pub ionized: i64,
    pub escaped: i64,
    pub ee_ann: i64,
}

type ByNuc = Vec<(i64, Vec<u64>)>;

struct Ctx<'a, 'b> {
    e: &'a Env<'a>,
    nu: &'a Nuclei<'a>,
    uid_nuc: HashMap<i64, i64>,
    anchor: Vec<(i64, i64)>,
    lq: &'a [f64],
    conj: &'a [f64],
    w: f64,
    h: f64,
    d: f64,
    c_light: f64,
    m_mu: f64,
    m_tau: f64,
    me: f64,
    r_ps: f64,
    r_em: f64,
    ortho: f64,
    qm: Option<Vec<f64>>,
    _p: std::marker::PhantomData<&'b ()>,
}

/// kernels.quark_masses: momentum weight of each quark.
fn quark_masses(e: &Env, s: &St) -> Vec<f64> {
    let n = s.n;
    let mut out = vec![1.0; n];
    let mut o = Vec::new();
    argsort_numba(&s.hg[..n], &mut o);
    let mut i = 0;
    while i < n {
        let h = s.hg[o[i]];
        let mut end = i + 1;
        while end < n && s.hg[o[end]] == h {
            end += 1;
        }
        let k = end - i;
        if h >= 0 && (k == 2 || k == 3) {
            let m = [o[i] as i64, o[i + 1] as i64, if k == 3 { o[i + 2] as i64 } else { -1 }];
            let dm = k as f64 - e.lk.species_mass(m, s.a, s.fl, s.sp) / MQ_E0;
            let (mut sg, mut px, mut py, mut pz) = (0.0, 0.0, 0.0, 0.0);
            for &q in &o[i..end] {
                sg += gamq(s.vx[q], s.vy[q], s.vz[q]);
                px += s.vx[q];
                py += s.vy[q];
                pz += s.vz[q];
            }
            let mq = (sg * sg - (px * px + py * py + pz * pz) / MQ_E0).max(1e-30).sqrt();
            for &q in &o[i..end] {
                out[q] = 1.0 - dm / mq;
            }
        }
        i = end;
    }
    out
}

impl<'a, 'b> Ctx<'a, 'b> {
    fn new(e: &'a Env<'a>, nu: &'a Nuclei<'a>) -> Self {
        let cs = &e.k.all;
        let mut uid_nuc = HashMap::new();
        let mut order = Vec::new();
        for (&u, &k) in nu.mu.iter().zip(nu.mk) {
            if uid_nuc.insert(u, k).is_none() {
                order.push(u);
            }
        }
        let anchor = order.iter().map(|u| (*u, uid_nuc[u])).collect();
        Ctx {
            e,
            nu,
            uid_nuc,
            anchor,
            lq: e.k.table("LEPTON_Q"),
            conj: e.k.table("LEPTON_CONJ"),
            w: e.w(),
            h: e.h(),
            d: e.d(),
            c_light: cs.get("C_LIGHT"),
            m_mu: cs.get("M_MU"),
            m_tau: cs.get("M_TAU"),
            me: e.p(cs.idx("MEL")),
            r_ps: cs.get("R_PS"),
            r_em: cs.get("R_EM"),
            ortho: cs.get("ORTHO"),
            qm: None,
            _p: std::marker::PhantomData,
        }
    }

    fn lqk(&self, kd: i64) -> f64 {
        self.lq[kd as usize]
    }

    /// Python's nuclei[k] (k = -1 is the last one).
    fn nk(&self, k: i64) -> &Nuc {
        let m = self.nu.nuc.len() as i64;
        &self.nu.nuc[(if k < 0 { k + m } else { k }) as usize]
    }

    fn nucleus_of(&self, uid: i64) -> i64 {
        *self.uid_nuc.get(&uid).unwrap_or(&-1)
    }

    fn anchor_uid(&self, k: i64) -> Option<i64> {
        self.anchor.iter().find(|(_, kk)| *kk == k).map(|(u, _)| *u)
    }

    /// `(d + L / 2) % L - L / 2`, the layer's minimum image.
    fn mimg(d: f64, l: f64) -> f64 {
        pymod(d + l / 2.0, l) - l / 2.0
    }

    /// Sim.dz
    fn dz(&self, d: f64) -> f64 {
        if self.d <= 0.0 {
            return d * 0.0;
        }
        pymod(d + self.d / 2.0, self.d) - self.d / 2.0
    }

    /// Sim.wrapz
    fn wrapz(&self, z: f64) -> f64 {
        if self.d > 0.0 {
            pymod(z, self.d)
        } else {
            0.0
        }
    }

    fn lepton_mass(&self, kd: i64) -> f64 {
        if heavy(kd) {
            return self.m_mu;
        }
        if kd == LE_TAUM || kd == LE_TAUP {
            return self.m_tau;
        }
        if self.lqk(kd) == 0.0 {
            0.0
        } else {
            self.me
        }
    }

    fn cloud_radius(&self, k: i64, n: i64, kd: i64) -> f64 {
        let f = if heavy(kd) { 2.0 } else { 11.0 };
        self.nk(k).r + f * cpow(n as f64, 1.5)
    }

    /// Sim.add_lepton (vz 0).
    fn add_lepton(&self, l: &mut Lep, x: f64, y: f64, vx: f64, vy: f64, kind: i64, z: f64) -> bool {
        let m = l.n as usize;
        if m >= l.x.len() {
            return false;
        }
        l.x[m] = pymod(x, self.w);
        l.y[m] = pymod(y, self.h);
        l.z[m] = self.wrapz(z);
        l.vx[m] = vx;
        l.vy[m] = vy;
        l.vz[m] = 0.0;
        l.k[m] = kind;
        l.n += 1;
        true
    }

    /// Atoms.release: back as a free lepton just outside the atom.
    #[allow(clippy::too_many_arguments)]
    fn release(&self, l: &mut Lep, b: &Bound, x: f64, y: f64, vx: f64, vy: f64, mut kick: f64, z: f64) {
        let (c, s) = (b.ang.cos(), b.ang.sin());
        let r = if kick > 0.0 { R_CAP + 2.0 } else { 3.0 };
        if heavy(b.kd) {
            kick /= MU_ME.sqrt();
        }
        self.add_lepton(l, x + r * c, y + r * s, vx + kick * c, vy + kick * s, b.kd, z);
    }

    /// Atoms.give_momentum: spread (px, py, pz) over nucleus k's quarks.
    fn give_momentum(&mut self, s: &mut St, k: i64, px: f64, py: f64, pz: f64) {
        let mut sel: Vec<usize> =
            self.nu.mk.iter().zip(self.nu.mi).filter(|(kk, _)| **kk == k).map(|(_, i)| *i as usize).collect();
        if sel.is_empty() {
            return;
        }
        sel.sort_unstable();
        if self.qm.is_none() {
            self.qm = Some(quark_masses(self.e, s));
        }
        let qm = self.qm.as_ref().unwrap();
        let w: Vec<f64> = sel.iter().map(|&i| qm[i]).collect();
        let mt = np_sum(&w);
        if mt > 0.0 {
            for &i in &sel {
                s.vx[i] += px / mt;
                s.vy[i] += py / mt;
                if self.d > 0.0 {
                    s.vz[i] += pz / mt;
                }
            }
        }
    }
}

impl Atoms {
    fn pos(&self, id: u64) -> usize {
        self.be.iter().position(|b| b.id == id).expect("bound lepton")
    }

    fn get(&self, id: u64) -> &Bound {
        &self.be[self.pos(id)]
    }

    fn remove(&mut self, id: u64) {
        let p = self.pos(id);
        self.be.remove(p);
    }

    fn level_energy(&self, zc: i64, els: &[u64], eid: u64, n: i64, kd: i64) -> f64 {
        let hv = heavy(kd);
        let (mut inner, mut same) = (0i64, 0i64);
        for &o in els {
            if o == eid {
                continue;
            }
            let b = self.get(o);
            let ho = heavy(b.kd);
            if (ho == hv && b.n < n) || (!hv && ho) {
                inner += 1;
            }
            if ho == hv && b.n == n {
                same += 1;
            }
        }
        let zeff = ((zc.abs() - inner) as f64 - 0.35 * same as f64).max(0.3);
        -RY_EV * (if hv { MU_ME } else { 1.0 }) * zeff * zeff / ((n * n) as f64)
    }

    fn vacancy(&self, els: &[u64], n: i64, l: i64, kd: i64, skip: Option<u64>) -> bool {
        let c = els
            .iter()
            .filter(|&&o| {
                let b = self.get(o);
                b.n == n && b.l == l && b.kd == kd && Some(o) != skip
            })
            .count() as i64;
        c < cap_of(l)
    }

    fn transition_energy(&self, zc: i64, els: &[u64], eid: u64, n2: i64) -> f64 {
        let b = self.get(eid);
        let e1 = self.level_energy(zc, els, eid, b.n, b.kd);
        let e2 = self.level_energy(zc, els, eid, n2, b.kd);
        e1 - e2
    }

    fn by_nuc(&self, c: &Ctx) -> ByNuc {
        let mut out: ByNuc = Vec::new();
        for b in &self.be {
            let k = c.nucleus_of(b.uid);
            match out.iter_mut().find(|(kk, _)| *kk == k) {
                Some((_, v)) => v.push(b.id),
                None => out.push((k, vec![b.id])),
            }
        }
        out
    }

    /// Atoms.emit: atom k sends a photon of energy ev in a random direction.
    fn emit(&mut self, c: &Ctx, np: &mut NumbaRng, k: i64, ev: f64) {
        if ev <= 0.0 {
            return;
        }
        let a = np.random() * 2.0 * PI;
        let ct = if c.d > 0.0 { 2.0 * np.random() - 1.0 } else { 0.0 };
        let st = (1.0 - ct * ct).sqrt();
        let nu = c.nk(k);
        let src = c.anchor_uid(k).unwrap_or(-1);
        self.ap.push(APh { x: nu.x, y: nu.y, ux: st * a.cos(), uy: st * a.sin(), ev, age: 0.0, src, z: nu.z, uz: ct });
        self.lines += 1;
    }

    /// Atoms.flash_pair: photons of an annihilating lepton pair.
    #[allow(clippy::too_many_arguments)]
    fn flash_pair(&mut self, c: &Ctx, np: &mut NumbaRng, rng: &mut NumbaRng, ph: &mut Ph, x: f64, y: f64, z: f64, ml: f64,
                  px: f64, py: f64, pz: f64, u2: f64) {
        let c2 = cpow(c.c_light, 2.0);
        let en = ml * c2 * (1.0 + (1.0 + u2 / c2).sqrt());
        if np.random() < c.ortho {
            emit_photons3_rel(ph, rng, c.c_light, x, y, z, px, py, pz, en, c.w, c.h, c.d);
        } else {
            emit_photon_pair_rel(ph, rng, c.c_light, x, y, z, px, py, pz, en, c.w, c.h, c.d);
        }
        self.ee_ann += 1;
    }

    fn new_id(&mut self) -> u64 {
        self.next_id += 1;
        self.next_id
    }
}

fn remove_leptons(l: &mut Lep, idx: &[usize]) {
    let m = l.n as usize;
    let mut keep = vec![true; m];
    for &i in idx {
        keep[i] = false;
    }
    let mut w = 0;
    for i in 0..m {
        if keep[i] {
            l.x[w] = l.x[i];
            l.y[w] = l.y[i];
            l.z[w] = l.z[i];
            l.vx[w] = l.vx[i];
            l.vy[w] = l.vy[i];
            l.vz[w] = l.vz[i];
            l.k[w] = l.k[i];
            w += 1;
        }
    }
    l.n = w as i64;
}

/// Atoms.step up to the bound muons' decays: release, capture, emission,
/// screening and annihilation. `np` is numpy's legacy stream, `rng` Numba's.
#[allow(clippy::too_many_arguments)]
pub fn step_a(e: &Env, s: &mut St, np: &mut NumbaRng, rng: &mut NumbaRng, at: &mut Atoms, nu: &Nuclei, l: &mut Lep,
              ph: &mut Ph, dt: f64) {
    let mut c = Ctx::new(e, nu);
    // 1. release leptons whose nucleus is gone, beyond its charge, or of the wrong sign
    let mut order: Vec<usize> = (0..at.be.len()).collect();
    order.sort_by_key(|&i| (!heavy(at.be[i].kd), at.be[i].n));
    let mut keep = Vec::new();
    let mut count: HashMap<i64, i64> = HashMap::new();
    for i in order {
        let mut b = at.be[i].clone();
        let k = c.nucleus_of(b.uid);
        if k < 0 {
            c.release(l, &b, b.x, b.y, 0.0, 0.0, 0.0, b.z);
            continue;
        }
        let cnt = count.entry(k).or_insert(0);
        *cnt += 1;
        let cnt = *cnt;
        let nk = c.nk(k).clone();
        if cnt > nk.zc.abs() || nk.zc as f64 * c.lqk(b.kd) >= 0.0 {
            c.release(l, &b, nk.x, nk.y, 0.0, 0.0, 0.0, nk.z);
            continue;
        }
        b.x = nk.x;
        b.y = nk.y;
        b.z = nk.z;
        keep.push(b);
    }
    at.be = keep;
    // 2. capture of free charged leptons
    let m = l.n as usize;
    let ng = c.nu.nuc.len();
    if m > 0 && ng > 0 {
        let zs: Vec<i64> = c.nu.nuc.iter().map(|n| n.zc).collect();
        let mut room: Vec<i64> = (0..ng).map(|k| zs[k].abs() - count.get(&(k as i64)).copied().unwrap_or(0)).collect();
        let r2c = R_CAP * R_CAP;
        let mut cands = Vec::new();
        for p in 0..m {
            let kd = l.k[p];
            if c.lqk(kd) == 0.0 || kd >= LE_TAUM {
                continue;
            }
            let ql = c.lqk(kd);
            let (mut best, mut bk) = (f64::INFINITY, 0usize);
            for k in 0..ng {
                let n = &c.nu.nuc[k];
                let dx = Ctx::mimg(n.x - l.x[p], c.w);
                let dy = Ctx::mimg(n.y - l.y[p], c.h);
                let dz = c.dz(n.z - l.z[p]);
                let mut d2 = dx * dx + dy * dy + dz * dz;
                if zs[k] as f64 * ql >= 0.0 {
                    d2 = f64::INFINITY;
                }
                if k == 0 || d2 < best {
                    best = d2;
                    bk = k;
                }
            }
            if best <= r2c {
                cands.push((p, bk));
            }
        }
        let mut gone = Vec::new();
        for (p, k0) in cands {
            let kd = l.k[p];
            let mut k = k0;
            if room[k] <= 0 {
                let ql = c.lqk(kd);
                let (mut best, mut bk) = (f64::INFINITY, 0usize);
                for kk in 0..ng {
                    let n = &c.nu.nuc[kk];
                    let dx = Ctx::mimg(n.x - l.x[p], c.w);
                    let dy = Ctx::mimg(n.y - l.y[p], c.h);
                    let dz = c.dz(n.z - l.z[p]);
                    let d2 = if room[kk] > 0 && (zs[kk] as f64 * ql) < 0.0 { dx * dx + dy * dy + dz * dz } else { f64::INFINITY };
                    if kk == 0 || d2 < best {
                        best = d2;
                        bk = kk;
                    }
                }
                k = bk;
                if best > r2c {
                    continue;
                }
            }
            if np.random() >= CAP_RATE * dt {
                continue;
            }
            let ki = k as i64;
            let els: Vec<u64> = at.be.iter().filter(|b| c.nucleus_of(b.uid) == ki).map(|b| b.id).collect();
            let n0 = 2 + np.randint(3);
            let mut lv = Vec::new();
            for n in n0..=N_MAX {
                for li in 0..n {
                    if at.vacancy(&els, n, li, kd, None) {
                        lv.push((n, li));
                    }
                }
            }
            if lv.is_empty() {
                continue;
            }
            let (n2, l2) = lv[(np.random() * lv.len().min(3) as f64) as usize];
            let uid = match c.anchor_uid(ki) {
                Some(u) => u,
                None => continue,
            };
            let nk = c.nu.nuc[k].clone();
            let id = at.new_id();
            at.be.push(Bound { id, uid, n: n2, l: l2, ang: np.random() * PI, x: nk.x, y: nk.y, z: nk.z, kd });
            room[k] -= 1;
            gone.push(p);
            let mut els2 = els.clone();
            els2.push(id);
            let ev = -at.level_energy(nk.zc, &els2, id, n2, kd);
            at.emit(&c, np, ki, ev);
            let ml = c.lepton_mass(kd);
            c.give_momentum(s, ki, ml * l.vx[p], ml * l.vy[p], ml * l.vz[p]);
        }
        if !gone.is_empty() {
            remove_leptons(l, &gone);
        }
    }
    // 3. spontaneous emission (dipole: l changes by 1, rate ~ dE^3)
    let mut bn = at.by_nuc(&c);
    for (k, els) in bn.iter() {
        let zc = c.nk(*k).zc;
        for &eid in els.clone().iter() {
            let (n, li, kd) = {
                let b = at.get(eid);
                (b.n, b.l, b.kd)
            };
            if n == 1 {
                continue;
            }
            let mut opts = Vec::new();
            for n2 in 1..=n {
                for l2 in [li - 1, li + 1] {
                    if 0 <= l2 && l2 < n2 && (n2, l2) != (n, li) && at.vacancy(els, n2, l2, kd, Some(eid)) {
                        let de = at.transition_energy(zc, els, eid, n2);
                        if de > 0.0 {
                            opts.push((n2, l2, de));
                        }
                    }
                }
            }
            if opts.is_empty() {
                if li == 0 && n == 2 && at.vacancy(els, 1, 0, kd, Some(eid)) && np.random() < TWO_PHOTON_RATE * dt {
                    let de = at.transition_energy(zc, els, eid, 1);
                    let p = at.pos(eid);
                    at.be[p].n = 1;
                    let f = np.random();
                    at.emit(&c, np, *k, f * de);
                    at.emit(&c, np, *k, (1.0 - f) * de);
                }
                continue;
            }
            let zz = zc.abs().max(1);
            let den = RY_EV * (zz * zz) as f64 * (if heavy(kd) { MU_ME } else { 1.0 });
            let w3: Vec<f64> = opts.iter().map(|o| {
                let w = o.2 / den;
                w * w * w
            }).collect();
            let sw = np_sum(&w3);
            let rate = EMIT_RATE * cpow(sw, 1.0 / 3.0) * 4.0;
            if np.random() >= rate * dt {
                continue;
            }
            let pk = np.random() * sw;
            let mut cum = 0.0;
            let mut j = w3.len();
            for (t, v) in w3.iter().enumerate() {
                cum += v;
                if cum >= pk {
                    j = t;
                    break;
                }
            }
            let (n2, l2, de) = opts[j.min(opts.len() - 1)];
            let p = at.pos(eid);
            at.be[p].n = n2;
            at.be[p].l = l2;
            at.emit(&c, np, *k, de);
        }
    }
    screen_force(&mut c, s, at, &bn, l, dt);
    annihilate(&c, np, rng, at, &mut bn, l, ph, dt);
}

/// Atoms.screen_force: the bound leptons' charge (softened at the cloud
/// radius) on free charged leptons, the reaction on the nucleus.
fn screen_force(c: &mut Ctx, s: &mut St, at: &Atoms, bn: &ByNuc, l: &mut Lep, dt: f64) {
    let m = l.n as usize;
    let ke = c.e.p(c.e.k.all.idx("KEM"));
    if m == 0 || bn.is_empty() || ke <= 0.0 {
        return;
    }
    let ch: Vec<usize> = (0..m).filter(|&p| c.lqk(l.k[p]) != 0.0).collect();
    if ch.is_empty() {
        return;
    }
    let me = c.me.max(1e-3);
    let ml: Vec<f64> = ch.iter().map(|&p| if heavy(l.k[p]) { c.m_mu } else { me }).collect();
    let rem2 = cpow(c.r_em, 2.0);
    for (k, els) in bn {
        if *k < 0 || els.is_empty() {
            continue;
        }
        let nu = c.nk(*k).clone();
        let mut rc = f64::NEG_INFINITY;
        let mut qb = 0.0;
        for (t, &id) in els.iter().enumerate() {
            let b = at.get(id);
            let r = c.cloud_radius(*k, b.n, b.kd);
            if t == 0 || r > rc {
                rc = r;
            }
            qb += c.lqk(b.kd);
        }
        let (mut sx, mut sy, mut sz) = (vec![0.0; ch.len()], vec![0.0; ch.len()], vec![0.0; ch.len()]);
        for (t, &p) in ch.iter().enumerate() {
            let dx = Ctx::mimg(l.x[p] - nu.x, c.w);
            let dy = Ctx::mimg(l.y[p] - nu.y, c.h);
            let dz = c.dz(l.z[p] - nu.z);
            let d2 = dx * dx + dy * dy + dz * dz;
            let r2 = d2 + rc * rc;
            let mut f = ke * c.lqk(l.k[p]) * qb / (r2 * r2.sqrt());
            if !(d2 < rem2) {
                f = 0.0;
            }
            l.vx[p] += f * dx / ml[t] * dt;
            l.vy[p] += f * dy / ml[t] * dt;
            l.vz[p] += f * dz / ml[t] * dt;
            sx[t] = f * dx;
            sy[t] = f * dy;
            sz[t] = f * dz;
        }
        c.give_momentum(s, *k, -np_sum(&sx) * dt, -np_sum(&sy) * dt, -np_sum(&sz) * dt);
    }
}

/// Atoms.annihilate: a bound lepton meets its antilepton, free inside its
/// cloud or bound in an overlapping antiatom.
#[allow(clippy::too_many_arguments)]
fn annihilate(c: &Ctx, np: &mut NumbaRng, rng: &mut NumbaRng, at: &mut Atoms, bn: &mut ByNuc, l: &mut Lep, ph: &mut Ph,
              dt: f64) {
    if at.be.is_empty() {
        return;
    }
    let m = l.n as usize;
    let mut gone: Vec<usize> = Vec::new();
    let r_ps = c.r_ps;
    for a in 0..bn.len() {
        let k = bn[a].0;
        if k < 0 {
            continue;
        }
        let nu = c.nk(k).clone();
        for eid in bn[a].1.clone() {
            let (en, ekd) = {
                let b = at.get(eid);
                (b.n, b.kd)
            };
            let conj = c.conj[ekd as usize] as i64;
            let rc = c.cloud_radius(k, en, ekd);
            let mut hit = false;
            let lim = rc + 3.0 * r_ps;
            for p in 0..m {
                if l.k[p] != conj {
                    continue;
                }
                let dxa = Ctx::mimg(l.x[p] - nu.x, c.w);
                let dya = Ctx::mimg(l.y[p] - nu.y, c.h);
                let dza = c.dz(l.z[p] - nu.z);
                if !((dxa * dxa + dya * dya + dza * dza).sqrt() < lim) {
                    continue;
                }
                if gone.contains(&p) {
                    continue;
                }
                let d = (dxa * dxa + dya * dya + dza * dza).sqrt();
                let x = (d - rc).max(0.0) / r_ps;
                let w = (-0.5 * cpow(x, 2.0)).exp();
                if d < lim && np.random() < BANN_RATE * dt * w {
                    let ml = c.lepton_mass(ekd);
                    let u2 = cpow(l.vx[p], 2.0) + cpow(l.vy[p], 2.0) + cpow(l.vz[p], 2.0);
                    at.flash_pair(c, np, rng, ph, nu.x, nu.y, nu.z, ml, ml * l.vx[p], ml * l.vy[p], ml * l.vz[p], u2);
                    gone.push(p);
                    hit = true;
                    break;
                }
            }
            if hit {
                bn[a].1.retain(|&i| i != eid);
                at.remove(eid);
                continue;
            }
            for a2 in 0..bn.len() {
                let k2 = bn[a2].0;
                if k2 < 0 || k2 == k {
                    continue;
                }
                let o = bn[a2].1.iter().copied().find(|&o| at.get(o).kd == conj);
                let o = match o {
                    Some(o) => o,
                    None => continue,
                };
                let n2 = c.nk(k2).clone();
                let dx = Ctx::mimg(n2.x - nu.x, c.w);
                let dy = Ctx::mimg(n2.y - nu.y, c.h);
                let dz = c.dz(n2.z - nu.z);
                let ob = at.get(o).clone();
                let rr = rc + c.cloud_radius(k2, ob.n, ob.kd);
                if dx * dx + dy * dy + dz * dz < rr * rr && np.random() < BANN_RATE * dt {
                    let ml = c.lepton_mass(ekd);
                    at.flash_pair(c, np, rng, ph, nu.x + 0.5 * dx, nu.y + 0.5 * dy, nu.z + 0.5 * dz, ml, 0.0, 0.0, 0.0, 0.0);
                    bn[a].1.retain(|&i| i != eid);
                    at.remove(eid);
                    bn[a2].1.retain(|&i| i != o);
                    at.remove(o);
                    break;
                }
            }
        }
    }
    if !gone.is_empty() {
        remove_leptons(l, &gone);
    }
}

/// Atoms.step after the bound muons' decays: atomic photons (move, absorb,
/// ionize, escape) and ionization by nuclear photons.
#[allow(clippy::too_many_arguments)]
pub fn step_b(e: &Env, np: &mut NumbaRng, at: &mut Atoms, nu: &Nuclei, l: &mut Lep, ph: &mut Ph, dt: f64) {
    let c = Ctx::new(e, nu);
    let mut bn = at.by_nuc(&c);
    move_photons(&c, np, at, &mut bn, l, dt);
    nuclear_photons(&c, np, at, &mut bn, l, ph);
}

fn near_any(c: &Ctx, bn: &ByNuc, x: f64, y: f64, z: f64, only_full: bool) -> bool {
    let r2 = R_ABS * R_ABS;
    bn.iter().filter(|(_, els)| !only_full || !els.is_empty()).any(|(k, _)| {
        let n = c.nk(*k);
        let dx = Ctx::mimg(n.x - x, c.w);
        let dy = Ctx::mimg(n.y - y, c.h);
        let dz = c.dz(n.z - z);
        dx * dx + dy * dy + dz * dz < r2
    })
}

/// Atoms.atoms_near: the atoms (by_nuc order) within R_ABS of a point.
fn atoms_near(c: &Ctx, bn: &ByNuc, x: f64, y: f64, z: f64) -> Vec<usize> {
    let r2 = R_ABS * R_ABS;
    (0..bn.len())
        .filter(|&a| {
            let n = c.nk(bn[a].0);
            let dx = Ctx::mimg(n.x - x, c.w);
            let dy = Ctx::mimg(n.y - y, c.h);
            let dz = c.dz(n.z - z);
            dx * dx + dy * dy + dz * dz < r2
        })
        .collect()
}

fn move_photons(c: &Ctx, np: &mut NumbaRng, at: &mut Atoms, bn: &mut ByNuc, l: &mut Lep, dt: f64) {
    let mut inside = Vec::new();
    for mut p in std::mem::take(&mut at.ap) {
        p.x += p.ux * c.c_light * dt;
        p.y += p.uy * c.c_light * dt;
        p.z = c.wrapz(p.z + p.uz * c.c_light * dt);
        p.age += dt;
        if !(0.0 <= p.x && p.x < c.w && 0.0 <= p.y && p.y < c.h) {
            at.escaped += 1;
            continue;
        }
        inside.push(p);
    }
    let check = !bn.is_empty() && !c.nu.nuc.is_empty();
    let mut keep = Vec::new();
    for p in inside {
        let near = !check || near_any(c, bn, p.x, p.y, p.z, false);
        if near && try_absorb(c, np, at, bn, l, &p) {
            continue;
        }
        keep.push(p);
    }
    at.ap = keep;
}

fn try_absorb(c: &Ctx, np: &mut NumbaRng, at: &mut Atoms, bn: &mut ByNuc, l: &mut Lep, p: &APh) -> bool {
    let ev = p.ev;
    let src = *c.uid_nuc.get(&p.src).unwrap_or(&-2);
    // atoms_near is a generator in Python: by_nuc's keys do not change here
    for a in atoms_near(c, bn, p.x, p.y, p.z) {
        let k = bn[a].0;
        if k == src {
            continue;
        }
        let nk = c.nk(k).clone();
        let els = bn[a].1.clone();
        for &eid in &els {
            let b = at.get(eid).clone();
            let bind = -at.level_energy(nk.zc, &els, eid, b.n, b.kd);
            if ev > bind && np.random() < ABS_P * 0.5 {
                bn[a].1.retain(|&i| i != eid);
                at.remove(eid);
                at.ionized += 1;
                let kick = ESC_V * (1.0 + ((ev - bind) / bind.max(1e-3)).sqrt());
                c.release(l, &b, nk.x, nk.y, 0.0, 0.0, kick, nk.z);
                return true;
            }
            for n2 in (b.n + 1)..=N_MAX {
                for l2 in [b.l - 1, b.l + 1] {
                    if 0 <= l2 && l2 < n2 && at.vacancy(&els, n2, l2, b.kd, Some(eid)) {
                        let de = -at.transition_energy(nk.zc, &els, eid, n2);
                        if de > 0.0 && (de - ev).abs() < LINE_TOL * ev && np.random() < ABS_P {
                            let q = at.pos(eid);
                            at.be[q].n = n2;
                            at.be[q].l = l2;
                            at.absorbed += 1;
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

fn nuclear_photons(c: &Ctx, np: &mut NumbaRng, at: &mut Atoms, bn: &mut ByNuc, l: &mut Lep, ph: &mut Ph) {
    let m = ph.n as usize;
    if m == 0 || bn.is_empty() || bn.iter().all(|(_, e)| e.is_empty()) {
        return;
    }
    let close: Vec<usize> = (0..m).filter(|&g| near_any(c, bn, ph.x[g], ph.y[g], ph.z[g], true)).collect();
    let mut hit = Vec::new();
    for g in close {
        for a in atoms_near(c, bn, ph.x[g], ph.y[g], ph.z[g]) {
            if !bn[a].1.is_empty() && np.random() < ION_P {
                let eid = bn[a].1.pop().unwrap();
                let b = at.get(eid).clone();
                at.remove(eid);
                at.ionized += 1;
                let nk = c.nk(bn[a].0).clone();
                c.release(l, &b, nk.x, nk.y, 0.0, 0.0, 3.0 * ESC_V, nk.z);
                hit.push(g);
                break;
            }
        }
    }
    if !hit.is_empty() {
        let mut w = 0;
        for i in 0..m {
            if hit.contains(&i) {
                continue;
            }
            ph.x[w] = ph.x[i];
            ph.y[w] = ph.y[i];
            ph.z[w] = ph.z[i];
            ph.px[w] = ph.px[i];
            ph.py[w] = ph.py[i];
            ph.pz[w] = ph.pz[i];
            ph.t[w] = ph.t[i];
            w += 1;
        }
        ph.n = w as i64;
    }
}

//! Gluon kinks (Sim.bond_step, end_kink in the Python engine): a bond
//! between a gluon's two halves ends when neither side's string can still
//! break, or when both halves sit in one hadron; its energy goes into the
//! hadrons' relative motion (set_motion), energy and momentum kept.

use super::energy::{bond_pot, hadron_energy};
use super::env::{Env, St};
use super::kinematics::{motion_state, set_motion, Kind};
use crate::pymath::pymod;

/// Sim.bond_group: members of i's hadron in index order, or i alone.
pub fn bond_group(s: &St, i: usize) -> Vec<usize> {
    let h = s.hg[i];
    if h < 0 {
        return vec![i];
    }
    (0..s.n).filter(|&k| s.hg[k] == h).collect()
}

fn dz(d: f64, dd: f64) -> f64 {
    if dd <= 0.0 {
        return d * 0.0;
    }
    pymod(d + dd / 2.0, dd) - dd / 2.0
}

/// Sim.can_stretch: can the hadron of particles g still break?
pub fn can_stretch(e: &Env, s: &St, g: &[usize]) -> bool {
    if g.len() < 2 {
        return false;
    }
    let (w, h, dd) = (e.w(), e.h(), e.d());
    let j2 = if g.len() == 3 { g[2] as i64 } else { -1 };
    let eh = hadron_energy(e, s, [g[0] as i64, g[1] as i64, j2]);
    let kd = Kind { hg: &*s.hg, a: &*s.a, fl: &*s.fl, sp: &*s.sp };
    let (ek, px, py, pz) = motion_state(e.lk, g, s.vx, s.vy, s.vz, &kd);
    let en = eh + ek;
    let pc = e.k.all.get("MQ_E0") / e.k.c_light;
    let m = (en * en - pc * pc * (px * px + py * py + pz * pz)).max(0.0).sqrt();
    let xs: Vec<f64> = g.iter().map(|&i| s.x[i]).collect();
    let ys: Vec<f64> = g.iter().map(|&i| s.y[i]).collect();
    let zs: Vec<f64> = g.iter().map(|&i| s.z[i]).collect();
    let mw = |d: f64, l: f64| pymod(d + l / 2.0, l) - l / 2.0;
    let l = if g.len() == 2 {
        let dx = mw(xs[1] - xs[0], w);
        let dy = mw(ys[1] - ys[0], h);
        let dzv = dz(zs[1] - zs[0], dd);
        (dx * dx + dy * dy + dzv * dzv).sqrt()
    } else {
        // numpy: a[0] + pairwise(a[1:]) for the sum, then / len
        let mean = |v: Vec<f64>| -> f64 {
            let mut r = 0.0;
            for t in v.iter().skip(1) {
                r += *t;
            }
            (v[0] + r) / v.len() as f64
        };
        let cxm = xs[0] + mean(xs.iter().map(|&v| mw(v - xs[0], w)).collect());
        let cym = ys[0] + mean(ys.iter().map(|&v| mw(v - ys[0], h)).collect());
        let czm = zs[0] + mean(zs.iter().map(|&v| dz(v - zs[0], dd)).collect());
        let mut lm = f64::NEG_INFINITY;
        for t in 0..g.len() {
            let dx = mw(xs[t] - cxm, w);
            let dy = mw(ys[t] - cym, h);
            let dzv = dz(zs[t] - czm, dd);
            let v = (dx * dx + dy * dy + dzv * dzv).sqrt();
            if v > lm || v.is_nan() {
                lm = v;
            }
        }
        lm
    };
    let sig = e.p(e.k.sigmas);
    l + (m - eh).max(0.0) / sig > e.p(e.k.all.idx("RBREAK"))
}

/// Sim.end_kink: the bond's energy into the groups' relative motion.
pub fn end_kink(e: &Env, s: &mut St, i: usize, j: usize, gi: &[usize], gj: &[usize]) -> bool {
    let mut g: Vec<usize> = gi.iter().chain(gj.iter()).copied().collect();
    g.sort_unstable();
    g.dedup();
    let kd = Kind { hg: &*s.hg, a: &*s.a, fl: &*s.fl, sp: &*s.sp };
    let (ek, px, py, pz) = motion_state(e.lk, &g, s.vx, s.vy, s.vz, &kd);
    let v = bond_pot(e, s, i, j);
    set_motion(e.lk, &g, ek + v, px, py, pz, &mut *s.vx, &mut *s.vy, &mut *s.vz, &kd)
}

/// Sim.bond_step: for each packed bond, true if it ended this step.
pub fn bond_step(e: &Env, s: &mut St) -> Vec<bool> {
    let nb = e.nbonds();
    let mut ended = vec![false; nb];
    for (b, end) in ended.iter_mut().enumerate() {
        let (i, j) = e.bond(b);
        let (i, j) = (i as usize, j as usize);
        let (gi, gj) = (bond_group(s, i), bond_group(s, j));
        let same = s.hg[i] >= 0 && s.hg[i] == s.hg[j];
        if !same && (can_stretch(e, s, &gi) || can_stretch(e, s, &gj)) {
            continue;
        }
        *end = end_kink(e, s, i, j, &gi, &gj);
    }
    ended
}

/// Sim.release_bonds: end every bond holding one of idx; true per bond ended.
pub fn release_bonds(e: &Env, s: &mut St, idx: &[usize]) -> Vec<bool> {
    let nb = e.nbonds();
    let mut ended = vec![false; nb];
    for (b, end) in ended.iter_mut().enumerate() {
        let (i, j) = e.bond(b);
        let (i, j) = (i as usize, j as usize);
        if idx.contains(&i) || idx.contains(&j) {
            let (gi, gj) = (bond_group(s, i), bond_group(s, j));
            *end = end_kink(e, s, i, j, &gi, &gj);
        }
    }
    ended
}

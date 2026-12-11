//! Multiparton interactions: after a pp collision's first interaction (the
//! soft color exchange or a hard scatter), further semi-hard parton scatters
//! of the same proton pair, in number drawn from the regularized QCD 2 → 2
//! cross section and the protons' overlap at their impact parameter. Their
//! partons are taken as gluons and enter the event's strings as kinks, each
//! on the string it stretches least (Pythia's rule for MPI gluons).

use super::col::{Collider, HOLD};
use super::ctx::{members, Ctx};
use super::hard::{sigma_inel, E_LEFT};
use super::jets::{event_energy, sample_from, table_reg};
use super::{sign, V4};
use crate::pymath::pymod;
use crate::strong::numba_rng::NumbaRng;
use crate::weak::tables::{FL_D, FL_U};
use hepmation_core::units::{E0_MEV, MQ_MEV, P0_MEV};

/// p⊥0 = MPI_PT0 (√s / 900 GeV)^MPI_POW (GeV): the scale below which the
/// 2 → 2 cross section is damped (color screening)
pub const MPI_PT0: f64 = 1.42;
pub const MPI_POW: f64 = 0.08;
/// width of the protons' overlap in impact parameter (sim units, 0.5 fm)
pub const MPI_R: f64 = 5.0;
/// at most this many extra scatters per collision
pub const MPI_MAX: i64 = 16;

pub fn pt0(rs: f64) -> f64 {
    MPI_PT0 * (rs / 900.0).powf(MPI_POW)
}

/// Mean number of extra scatters at impact parameter b (sim units) when
/// collisions happen within rx: σ_int/σ_inel times the overlap at b over its
/// mean over the disc.
pub fn mean_n(rs: f64, b: f64, rx: f64) -> f64 {
    let p0 = pt0(rs);
    if rs <= 2.0 * p0 + 2.0 * E_LEFT {
        return 0.0;
    }
    let s = table_reg(rs, 0.0, p0).sigma;
    let r2 = 2.0 * MPI_R * MPI_R;
    let avg = r2 / (rx * rx) * (1.0 - (-(rx * rx) / r2).exp());
    s / sigma_inel(rs) * (-(b * b) / r2).exp() / avg
}

fn light(np: &mut NumbaRng) -> i64 {
    if np.random() < 0.5 {
        FL_U
    } else {
        FL_D
    }
}

fn m2(p: &V4) -> f64 {
    p[0] * p[0] - p[1] * p[1] - p[2] * p[2] - p[3] * p[3]
}

fn add(p: &V4, q: &V4) -> V4 {
    [p[0] + q[0], p[1] + q[1], p[2] + q[2], p[3] + q[3]]
}

/// A quark's 4-momentum (MeV) from its proper velocity.
fn p4_of(c: &Ctx, i: usize) -> V4 {
    let p = [c.s.vx[i] * P0_MEV, c.s.vy[i] * P0_MEV, c.s.vz[i] * P0_MEV];
    [(p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + MQ_MEV * MQ_MEV).sqrt(), p[0], p[1], p[2]]
}

/// A string of the event: its color end (one quark) and anticolor end (an
/// antiquark or two quarks). Antibaryons are not strung here.
fn ends(c: &Ctx, g: &[usize]) -> Option<(usize, Vec<usize>)> {
    if g.len() == 2 {
        let (q, a) = if c.s.a[g[0]] == 0 { (g[0], g[1]) } else { (g[1], g[0]) };
        if c.s.a[q] != 0 || c.s.a[a] != 1 {
            return None;
        }
        return Some((q, vec![a]));
    }
    if g.len() != 3 || g.iter().any(|&i| c.s.a[i] != 0) {
        return None;
    }
    // the lone quark is the one moving most differently from the other two
    let u = |i: usize| [c.s.vx[i], c.s.vy[i], c.s.vz[i]];
    let mut best = (0, -1.0);
    for k in 0..3 {
        let (o1, o2) = (u(g[(k + 1) % 3]), u(g[(k + 2) % 3]));
        let m = [(o1[0] + o2[0]) / 2.0, (o1[1] + o2[1]) / 2.0, (o1[2] + o2[2]) / 2.0];
        let ui = u(g[k]);
        let d = (ui[0] - m[0]).powi(2) + (ui[1] - m[1]).powi(2) + (ui[2] - m[2]).powi(2);
        if d > best.1 {
            best = (k, d);
        }
    }
    let k = best.0;
    Some((g[k], vec![g[(k + 1) % 3], g[(k + 2) % 3]]))
}

impl Collider {
    /// The event's hadron groups: the protons' quarks still present and every
    /// quark made since uid0.
    fn event_groups(c: &Ctx, old: &[i64], uid0: i64) -> Vec<Vec<usize>> {
        let mut gs: Vec<(i64, Vec<usize>)> = Vec::new();
        for i in 0..c.s.n {
            let u = c.s.uid[i];
            if (u >= uid0 || old.contains(&u)) && c.s.hg[i] >= 0 {
                match gs.iter_mut().find(|g| g.0 == c.s.hg[i]) {
                    Some(g) => g.1.push(i),
                    None => gs.push((c.s.hg[i], vec![i])),
                }
            }
        }
        gs.into_iter().map(|g| g.1).filter(|g| g.len() == 2 || g.len() == 3).collect()
    }

    pub(crate) fn group_p4(c: &mut Ctx, g: &[usize]) -> V4 {
        c.pack();
        let (ek, px, py, pz) = c.motion_state(g);
        let eh = c.hadron_energy(members(g));
        [(ek + eh) * E0_MEV, px * P0_MEV, py * P0_MEV, pz * P0_MEV]
    }

    /// Give group g the 4-momentum p (MeV) if the sim can.
    pub(crate) fn set_p4(c: &mut Ctx, g: &[usize], p: &V4) -> bool {
        c.pack();
        let eh = c.hadron_energy(members(g));
        let pz = if c.p.d > 0.0 { p[3] / P0_MEV } else { 0.0 };
        c.set_motion(g, p[0] / E0_MEV - eh, p[1] / P0_MEV, p[2] / P0_MEV, pz)
    }

    /// Extra parton scatters of the collision whose protons had uids `old`
    /// (uids from uid0 on were made by its first interaction), at impact
    /// parameter b. Returns how many were made.
    pub fn mpi(&mut self, c: &mut Ctx, old: &[i64], uid0: i64, e: f64, b: f64, rx: f64) -> i64 {
        if c.p.mpi < 0.5 {
            return 0;
        }
        let nbar = mean_n(e, b, rx);
        if nbar <= 0.0 {
            return 0;
        }
        let n = c.np.poisson(nbar).min(MPI_MAX);
        if n == 0 {
            return 0;
        }
        let td = c.p.d > 0.0;
        let tb = table_reg(e, 0.0, pt0(e));
        let eb = e / 2.0 * 1000.0;
        let groups0 = Self::event_groups(c, old, uid0);
        let e0 = event_energy(c, &groups0);
        let ip = self.ip(c);
        let (w, hh) = (c.p.w, c.p.h);
        let vmax = c.fix.all.get("VMAX_REL");
        let mut made = 0;
        for _ in 0..n {
            if c.s.n + 4 > c.p.max_n {
                break;
            }
            let Some(j) = sample_from(&mut c.np, &tb, e, td) else { break };
            let groups = Self::event_groups(c, old, uid0);
            // the momentum comes from the two beam-side strings
            let mut pg: Vec<V4> = groups.iter().map(|g| Self::group_p4(c, g)).collect();
            let ia = (0..groups.len()).max_by(|&x, &y| pg[x][1].partial_cmp(&pg[y][1]).unwrap());
            let ib = (0..groups.len()).min_by(|&x, &y| pg[x][1].partial_cmp(&pg[y][1]).unwrap());
            let (Some(ia), Some(ib)) = (ia, ib) else { break };
            if ia == ib {
                break;
            }
            // fixed target: the bookkeeping is done in the center of mass
            let bc = self.cm_beta(c);
            let to = |p: &V4, s: f64| match bc {
                Some(b) => crate::weak::exec::boost4(p, &[s * b[0], s * b[1], s * b[2]]),
                None => *p,
            };
            if bc.is_some() {
                for p in pg.iter_mut() {
                    *p = to(p, -1.0);
                }
            }
            let (da, db) = (j.x1 * eb, j.x2 * eb);
            let pa: V4 = [pg[ia][0] - da, pg[ia][1] - da, pg[ia][2], pg[ia][3]];
            let pb: V4 = [pg[ib][0] - db, pg[ib][1] + db, pg[ib][2], pg[ib][3]];
            let room = |p: &V4, old: &V4, k: usize| p[0] > 0.0 && m2(p) > 0.0 && m2(p).sqrt() > 0.9 * m2(old).max(0.0).sqrt() && p[0] > groups[k].len() as f64 * 1000.0;
            if !room(&pa, &pg[ia], ia) || !room(&pb, &pg[ib], ib) || pa[1] <= 0.0 || pb[1] >= 0.0 {
                continue;
            }
            let save: Vec<(usize, [f64; 3])> = groups.iter().flatten().map(|&i| (i, [c.s.vx[i], c.s.vy[i], c.s.vz[i]])).collect();
            if !Self::set_p4(c, &groups[ia], &to(&pa, 1.0)) || !Self::set_p4(c, &groups[ib], &to(&pb, 1.0)) {
                for (i, v) in save {
                    c.s.vx[i] = v[0];
                    c.s.vy[i] = v[1];
                    c.s.vz[i] = v[2];
                }
                continue;
            }
            pg[ia] = pa;
            pg[ib] = pb;
            // each gluon joins the string it stretches least: smallest
            // m²(T g) m²(g A) / m²(T A)
            let mut uids: Vec<Vec<i64>> = groups.iter().map(|g| g.iter().map(|&i| c.s.uid[i]).collect()).collect();
            for k in [to(&j.k3, 1.0), to(&j.k4, 1.0)] {
                let idx = |c: &Ctx, u: i64| (0..c.s.n).find(|&i| c.s.uid[i] == u).unwrap();
                let mut best: Option<(usize, f64)> = None;
                for (gi, gu) in uids.iter().enumerate() {
                    let g: Vec<usize> = gu.iter().map(|&u| idx(c, u)).collect();
                    let Some((t, an)) = ends(c, &g) else { continue };
                    let pt = p4_of(c, t);
                    let pa_ = an.iter().fold([0.0; 4], |s, &i| add(&s, &p4_of(c, i)));
                    let l = (m2(&add(&pt, &k)).max(1.0) * m2(&add(&k, &pa_)).max(1.0) / m2(&add(&pt, &pa_)).max(1.0)).ln();
                    if best.map_or(true, |b| l < b.1) {
                        best = Some((gi, l));
                    }
                }
                let Some((gi, _)) = best else { continue };
                let g: Vec<usize> = uids[gi].iter().map(|&u| idx(c, u)).collect();
                let Some((t, an)) = ends(c, &g) else { continue };
                let (pt_, pan) = (p4_of(c, t), an.iter().fold([0.0; 4], |s, &i| add(&s, &p4_of(c, i))));
                // scale the ends so the string's own 4-momentum is kept
                let pgrp = Self::group_p4(c, &g);
                let tot = add(&pt_, &pan);
                let f = pgrp[0] / tot[0].max(1e-9);
                let (pt_, pan) = ([pt_[0] * f, pt_[1] * f, pt_[2] * f, pt_[3] * f], [pan[0] * f, pan[1] * f, pan[2] * f, pan[3] * f]);
                let h: V4 = [k[0] / 2.0, k[1] / 2.0, k[2] / 2.0, k[3] / 2.0];
                let nn = (k[1] * k[1] + k[2] * k[2] + k[3] * k[3]).sqrt().max(1e-9);
                let at = [ip[0] + 1.5 * k[1] / nn, ip[1] + 1.5 * k[2] / nn, ip[2] + if td { 1.5 * k[3] / nn } else { 0.0 }];
                let fl = light(&mut c.np);
                let (ut, uan): (i64, Vec<i64>) = (c.s.uid[t], an.iter().map(|&i| c.s.uid[i]).collect());
                let s0 = sign(&mut c.np);
                if !c.add(pymod(at[0], w), pymod(at[1], hh), 0, 1, fl, s0, if td { at[2] } else { 0.0 }) {
                    break;
                }
                let ua = c.s.uid[c.s.n - 1];
                if !c.add(pymod(at[0], w), pymod(at[1], hh), 0, 0, fl, -s0, if td { at[2] } else { 0.0 }) {
                    let i = idx(c, ua);
                    c.remove(i);
                    break;
                }
                let uq = c.s.uid[c.s.n - 1];
                let (it, ig_a, ig_q) = (idx(c, ut), idx(c, ua), idx(c, uq));
                let ian: Vec<usize> = uan.iter().map(|&u| idx(c, u)).collect();
                for &i in &[ig_a, ig_q] {
                    c.s.vx[i] = (h[1] / P0_MEV).clamp(-vmax, vmax);
                    c.s.vy[i] = (h[2] / P0_MEV).clamp(-vmax, vmax);
                    c.s.vz[i] = if td { (h[3] / P0_MEV).clamp(-vmax, vmax) } else { 0.0 };
                }
                c.s.c[ig_a] = c.s.c[it];
                c.s.sp[ig_a] = -c.s.sp[it];
                if ian.len() == 1 {
                    c.s.c[ig_q] = c.s.c[ian[0]];
                    c.s.sp[ig_q] = -c.s.sp[ian[0]];
                } else {
                    c.s.c[ig_q] = 3 - c.s.c[ian[0]] - c.s.c[ian[1]];
                    if c.s.sp[ian[0]] == c.s.sp[ian[1]] {
                        c.s.sp[ig_q] = -c.s.sp[ian[0]];
                    }
                }
                let g1 = vec![it, ig_a];
                let mut g2 = vec![ig_q];
                g2.extend(ian.iter().cloned());
                c.bind(&g1);
                c.bind(&g2);
                Self::set_p4(c, &g1, &add(&pt_, &h));
                // the rest of the string's 4-momentum goes to the other piece, so momentum is exact
                let rest: V4 = [pgrp[0] - pt_[0], pgrp[1] - pt_[1], pgrp[2] - pt_[2], pgrp[3] - pt_[3]];
                let _ = pan;
                Self::set_p4(c, &g2, &add(&h, &rest));
                if c.p.kinks > 0.5 {
                    c.bonds.push((ua, uq));
                }
                uids[gi] = vec![ut, ua];
                let mut u2 = vec![uq];
                u2.extend(uan.iter().cloned());
                uids.push(u2);
            }
            made += 1;
        }
        if made > 0 {
            let groups = Self::event_groups(c, old, uid0);
            let every: Vec<usize> = groups.iter().flatten().cloned().collect();
            for _ in 0..4 {
                let de = e0 - event_energy(c, &groups);
                if de.abs() < 0.01 {
                    break;
                }
                if !c.give_energy(&every, de / E0_MEV) {
                    break;
                }
            }
            c.flip_hold = c.t + HOLD;
            c.dirty = true;
        }
        made
    }
}

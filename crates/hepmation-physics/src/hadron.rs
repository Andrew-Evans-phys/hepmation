//! Forces inside hadrons, string-flip model (MODEL.md sections 3-4,
//! kernels.hadron_kernel section D): each hadron's quarks get velocity kicks
//! from -grad of its internal energy (string, one-gluon Coulomb in the singlet
//! channel, zero-point term, hyperfine spin-spin term), then are boosted so the
//! hadron keeps its momentum P_q (1 - dm / m_q). Hadrons share no quarks, so
//! they are done in parallel; within a hadron the order of the kicks is the
//! Python engine's, so results agree with it bit for bit.

use crate::inertia::{boost_u, VMAX_REL};
use crate::pymath::{wrap, wrapz};
use hepmation_core::species::Lookup;
use hepmation_core::units::MQ_E0;
use rayon::prelude::*;

/// Parameters of the forces inside hadrons.
#[derive(Clone, Debug, Default)]
pub struct HadronParams {
    pub w: f64,
    pub h: f64,
    pub d: f64,
    /// string tension (E0 per length)
    pub sig: f64,
    /// alpha_s hbar c
    pub ac: f64,
    /// zero-point coefficient KZP hbar^2
    pub zp: f64,
    pub eps_q2: f64,
    pub dmin2: f64,
    /// hyperfine range R_HFS and floor RC_HF^4
    pub r_hfs: f64,
    pub rc_hf4: f64,
    /// hyperfine coefficient of every meson and baryon species (E0)
    pub mes_hf: Vec<f64>,
    pub bar_hf: Vec<f64>,
}

#[inline]
fn gamq(ux: f64, uy: f64, uz: f64) -> f64 {
    (1.0 + (ux * ux + uy * uy + uz * uz) / MQ_E0).sqrt()
}

/// Velocities of one hadron's members (2 or 3), copied out and back.
#[derive(Clone, Copy)]
struct Q {
    v: [[f64; 3]; 3],
}

struct Ctx<'a> {
    p: &'a HadronParams,
    x: &'a [f64],
    y: &'a [f64],
    z: &'a [f64],
    m: [usize; 3],
    k: usize,
    dt: f64,
}

impl Ctx<'_> {
    #[inline]
    fn sep(&self, i: usize, j: usize) -> (f64, f64, f64) {
        let (a, b) = (self.m[i], self.m[j]);
        (wrap(self.x[b] - self.x[a], self.p.w), wrap(self.y[b] - self.y[a], self.p.h), wrapz(self.z[b] - self.z[a], self.p.d))
    }

    fn hf_g(&self, r2: f64) -> f64 {
        let r = self.p.r_hfs;
        (-(r2 * r2 + self.p.rc_hf4).sqrt() / (r * r)).exp()
    }

    fn hf_dg(&self, r2: f64) -> f64 {
        let r = self.p.r_hfs;
        let q = (r2 * r2 + self.p.rc_hf4).sqrt();
        -self.hf_g(r2) * r2 / (q * r * r)
    }

    /// kernels._pair_kick
    fn pair_kick(&self, q: &mut Q, i: usize, j: usize, coul: f64, sig: f64) {
        let (dx, dy, dz) = self.sep(i, j);
        let d2 = dx * dx + dy * dy + dz * dz;
        let d = d2.sqrt() + 1e-9;
        let s = d2 + self.p.eps_q2;
        let t = d2 + self.p.dmin2;
        let dv = coul * d / (s * s.sqrt()) - 2.0 * self.p.zp * d / (t * t);
        let f = (dv + sig) * self.dt / d;
        add(q, i, j, f * dx, f * dy, f * dz);
    }

    /// kernels._hf_kick
    fn hf_kick(&self, q: &mut Q, i: usize, j: usize, c: f64) {
        let (dx, dy, dz) = self.sep(i, j);
        let d2 = dx * dx + dy * dy + dz * dz;
        let f = 2.0 * c * self.hf_dg(d2) * self.dt;
        add(q, i, j, f * dx, f * dy, f * dz);
    }

    /// kernels.group_force
    fn group_force(&self, q: &mut Q, hf: f64) {
        let p = self.p;
        let dt = self.dt;
        if self.k == 2 {
            self.pair_kick(q, 0, 1, 4.0 / 3.0 * p.ac, p.sig);
            if hf != 0.0 {
                self.hf_kick(q, 0, 1, hf);
            }
            return;
        }
        let cb = 2.0 / 3.0 * p.ac;
        self.pair_kick(q, 0, 1, cb, 0.0);
        self.pair_kick(q, 0, 2, cb, 0.0);
        self.pair_kick(q, 1, 2, cb, 0.0);
        let (x1, y1, z1) = self.sep(0, 1);
        let (x2, y2, z2) = self.sep(0, 2);
        if hf != 0.0 {
            let r2 = (x1 * x1 + y1 * y1 + z1 * z1 + x2 * x2 + y2 * y2 + z2 * z2
                + (x2 - x1) * (x2 - x1)
                + (y2 - y1) * (y2 - y1)
                + (z2 - z1) * (z2 - z1))
                / 3.0;
            let f = 2.0 * hf / 3.0 * self.hf_dg(r2) * dt;
            for (i, j, ex, ey, ez) in [(0, 1, x1, y1, z1), (0, 2, x2, y2, z2), (1, 2, x2 - x1, y2 - y1, z2 - z1)] {
                add(q, i, j, f * ex, f * ey, f * ez);
            }
        }
        // string legs: F_k = -sig (u_k - mean u), u_k the unit vector centroid -> k
        let (gx, gy, gz) = ((x1 + x2) / 3.0, (y1 + y2) / 3.0, (z1 + z2) / 3.0);
        let pv = [[-gx, -gy, -gz], [x1 - gx, y1 - gy, z1 - gz], [x2 - gx, y2 - gy, z2 - gz]];
        let mut u = [[0.0; 3]; 3];
        for k in 0..3 {
            let r = (pv[k][0] * pv[k][0] + pv[k][1] * pv[k][1] + pv[k][2] * pv[k][2]).sqrt();
            if r > 1e-9 {
                u[k] = [pv[k][0] / r, pv[k][1] / r, pv[k][2] / r];
            }
        }
        let mean = |c: usize| (u[0][c] + u[1][c] + u[2][c]) / 3.0;
        let mm = [mean(0), mean(1), mean(2)];
        for k in 0..3 {
            for c in 0..3 {
                q.v[k][c] -= p.sig * (u[k][c] - mm[c]) * dt;
            }
        }
    }
}

#[inline]
fn add(q: &mut Q, i: usize, j: usize, fx: f64, fy: f64, fz: f64) {
    q.v[i][0] += fx;
    q.v[i][1] += fy;
    q.v[i][2] += fz;
    q.v[j][0] -= fx;
    q.v[j][1] -= fy;
    q.v[j][2] -= fz;
}

/// kernels.hadron_cm: (sum of gamma, P_q, m_q) of the members.
fn cm(q: &Q, k: usize) -> (f64, f64, f64, f64, f64) {
    let mut sg = gamq(q.v[0][0], q.v[0][1], q.v[0][2]) + gamq(q.v[1][0], q.v[1][1], q.v[1][2]);
    let mut px = q.v[0][0] + q.v[1][0];
    let mut py = q.v[0][1] + q.v[1][1];
    let mut pz = q.v[0][2] + q.v[1][2];
    if k == 3 {
        sg += gamq(q.v[2][0], q.v[2][1], q.v[2][2]);
        px += q.v[2][0];
        py += q.v[2][1];
        pz += q.v[2][2];
    }
    let mq = (sg * sg - (px * px + py * py + pz * pz) / MQ_E0).max(1e-30).sqrt();
    (sg, px, py, pz, mq)
}

/// kernels.hadron_to: boost the members so the hadron's momentum is h.
fn hadron_to(q: &mut Q, k: usize, hx: f64, hy: f64, hz: f64, dm: f64) {
    let (sg, px, py, pz, mq) = cm(q, k);
    let me = mq - dm;
    let (mut wx, mut wy, mut wz) = (hx / me, hy / me, hz / me);
    let um = (wx * wx + wy * wy + wz * wz).sqrt();
    if um > VMAX_REL {
        wx *= VMAX_REL / um;
        wy *= VMAX_REL / um;
        wz *= VMAX_REL / um;
    }
    let gw = gamq(wx, wy, wz);
    let (cx, cy, cz, cg) = (px / mq, py / mq, pz / mq, sg / mq);
    for t in 0..k {
        let (rx, ry, rz) = boost_u(q.v[t][0], q.v[t][1], q.v[t][2], cx, cy, cz, cg, 1.0);
        let (ux, uy, uz) = boost_u(rx, ry, rz, wx, wy, wz, gw, -1.0);
        q.v[t] = [ux, uy, uz];
    }
}

/// Applies the forces inside hadrons. hm: members of each hadron (3 per row,
/// -1 for none). x, y, z, a, fl, sp: the particle arrays; vel: (vx, vy, vz).
#[allow(clippy::too_many_arguments)]
pub fn hadron_forces(
    p: &HadronParams,
    lk: &Lookup,
    hm: &[[i64; 3]],
    x: &[f64],
    y: &[f64],
    z: &[f64],
    vx: &mut [f64],
    vy: &mut [f64],
    vz: &mut [f64],
    a: &[i64],
    fl: &[i64],
    sp: &[i64],
    dt: f64,
) {
    // each hadron's new velocities, computed in parallel, then written back
    let res: Vec<(usize, Q)> = hm
        .par_iter()
        .with_min_len(16)
        .map(|row| {
            let k = if row[2] >= 0 { 3 } else { 2 };
            let m = [row[0] as usize, row[1] as usize, if k == 3 { row[2] as usize } else { 0 }];
            let mut q = Q { v: [[0.0; 3]; 3] };
            for t in 0..k {
                q.v[t] = [vx[m[t]], vy[m[t]], vz[m[t]]];
            }
            let sid = lk.species_id(*row, a, fl, sp) as usize;
            let mass = if k == 3 { lk.bar_m[sid] } else { lk.mes_m[sid] } / hepmation_core::units::E0_MEV;
            let dmh = k as f64 - mass / MQ_E0;
            let (_, phx, phy, phz, mqh) = cm(&q, k);
            let fh = 1.0 - dmh / mqh;
            let hf = if k == 3 { p.bar_hf[sid] } else { p.mes_hf[sid] };
            let ctx = Ctx { p, x, y, z, m, k, dt };
            ctx.group_force(&mut q, hf);
            hadron_to(&mut q, k, fh * phx, fh * phy, fh * phz, dmh);
            (k, q)
        })
        .collect();
    for (row, (k, q)) in hm.iter().zip(res) {
        for t in 0..k {
            let i = row[t] as usize;
            vx[i] = q.v[t][0];
            vy[i] = q.v[t][1];
            vz[i] = q.v[t][2];
        }
    }
}

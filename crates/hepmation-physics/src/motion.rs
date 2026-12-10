//! Forces between quarks and the integrator, string-flip model (MODEL.md
//! sections 3-5 and 9): the force pass, gluon-kink bonds, the pairwise (DPD)
//! thermostat and the relativistic update of the proper velocities. Replaces
//! the force and integration parts of kernels.step_kernel. The random pair
//! events found on the way (gluon exchange and annihilation candidates) are
//! handed back as a list in the Python engine's pair order, so the Python
//! event code draws its random numbers in the same order as before.
//!
//! Forces inside a hadron come from the hadron kernel (still Python); here
//! only pairs in different hadrons, or with a loose quark, interact.

use crate::cells::{Cells, Cells3};
use crate::pymath::{modz, pymod, wrap, wrapz};
use rayon::prelude::*;

/// Thermostat modes (kernels.TH_*).
pub const TH_LANGEVIN: i64 = 0;
pub const TH_PAIR: i64 = 1;
pub const TH_OFF: i64 = 2;

/// Candidate flags: a gluon-exchange draw, an annihilation draw.
pub const CAND_SWAP: u8 = 1;
pub const CAND_ANN: u8 = 2;

/// Parameters of one step, from the Python engine's prm array and constants.
#[derive(Clone, Debug, Default)]
pub struct MotionParams {
    pub w: f64,
    pub h: f64,
    pub d: f64,
    pub rc: f64,
    pub r0: f64,
    pub core: f64,
    pub pauli: f64,
    pub rpauli: f64,
    pub rswap: f64,
    pub rann: f64,
    pub alphas: f64,
    pub gamma: f64,
    pub temp: f64,
    pub rdpd: f64,
    pub vmax: f64,
    pub thermo: i64,
    pub flavor: bool,
    pub stepc: i64,
    pub sigmas: f64,
    // constants of kernels.py
    pub hbarc: f64,
    pub eps_q2: f64,
    pub g_dpd: f64,
    pub c_light: f64,
    pub sig_adj: f64,
    pub eps_bond: f64,
    pub cvx: [f64; 3],
    pub cvy: [f64; 3],
}

/// Mutable views of the particle arrays (length n each; thf, thn 3 n).
pub struct Particles<'a> {
    pub x: &'a mut [f64],
    pub y: &'a mut [f64],
    pub z: &'a mut [f64],
    pub vx: &'a mut [f64],
    pub vy: &'a mut [f64],
    pub vz: &'a mut [f64],
    pub c: &'a [i64],
    pub a: &'a [i64],
    pub fl: &'a [i64],
    pub sp: &'a [i64],
    pub hg: &'a [i64],
    pub age: &'a mut [f64],
    pub thf: &'a mut [f64],
    pub thn: &'a mut [f64],
    pub near: &'a mut [f64],
    pub near_j: &'a mut [i64],
}

const M1: u64 = 0x9E3779B97F4A7C15;
const M2: u64 = 0xBF58476D1CE4E5B9;
const M3: u64 = 0x94D049BB133111EB;
const M4: u64 = 0xC2B2AE3D27D4EB4F;

/// Symmetric per-pair random number, mean 0, variance 1 (kernels.pair_noise).
#[inline]
pub fn pair_noise(lo: u64, hi: u64, step: u64) -> f64 {
    let mut z = lo.wrapping_mul(M1).wrapping_add(hi.wrapping_mul(M4)).wrapping_add(step.wrapping_mul(M3));
    z = (z ^ (z >> 30)).wrapping_mul(M2);
    z = (z ^ (z >> 27)).wrapping_mul(M3);
    z ^= z >> 31;
    let u = (z >> 11) as f64 * (1.0 / 9007199254740992.0);
    1.7320508075688772 * (2.0 * u - 1.0)
}

#[derive(Clone, Copy, Default)]
struct Pc {
    cv: [f64; 2],
    g: f64,
    v: [f64; 3],
}

#[derive(Clone, Copy, Default)]
struct Acc {
    f: [f64; 3],
    r: [f64; 3],
    df: [f64; 3],
}

/// Scratch kept between steps, so a step allocates nothing once warm.
#[derive(Default)]
pub struct Motion {
    pub cells: Cells,
    pub cells3: Cells3,
    pc: Vec<Pc>,
    acc: Vec<Acc>,
    dload: Vec<f64>,
    cand: Vec<Vec<(u64, u8)>>,
    /// Candidates of the last step: (i, j, flags), in pair order.
    pub cand_i: Vec<i64>,
    pub cand_j: Vec<i64>,
    pub cand_f: Vec<u8>,
    /// set by step() with the Langevin thermostat: integration pending
    langevin: Option<(MotionParams, usize, f64)>,
}

impl Motion {
    pub fn new() -> Self {
        Self::default()
    }

    /// One step of forces and motion for the first n particles (string-flip
    /// model, thermostat pair or off). `bonds` holds the gluon-kink bonds as
    /// (i, j) slot pairs.
    pub fn step(&mut self, p: &mut Particles, n: usize, prm: &MotionParams, bonds: &[(i64, i64)], dt: f64) {
        self.forces(p, n, prm, dt);
        self.bonds(p, n, prm, bonds);
        if prm.thermo == TH_LANGEVIN {
            // its noise is drawn after the gluon-exchange draws, as in
            // kernels.step_kernel: integrate_langevin, from the step events
            self.langevin = Some((prm.clone(), n, dt));
            return;
        }
        self.langevin = None;
        self.integrate(p, n, prm, dt);
    }

    /// The Langevin thermostat's integration of the forces of the last
    /// step(): friction -gamma u and noise sqrt(2 gamma T dt) per component,
    /// drawn from Numba's stream in particle order (n1, n2, n3; no n3 in 2-D).
    #[allow(clippy::too_many_arguments)]
    pub fn integrate_langevin(&mut self, x: &mut [f64], y: &mut [f64], z: &mut [f64], vx: &mut [f64], vy: &mut [f64],
                              vz: &mut [f64], age: &mut [f64], thf: &mut [f64], thn: &mut [f64],
                              rng: &mut crate::strong::numba_rng::NumbaRng) {
        let Some((prm, n, dt)) = self.langevin.take() else { return };
        let gam = prm.gamma;
        let noise = (2.0 * gam * prm.temp * dt).sqrt();
        let flat = prm.d <= 0.0;
        for i in 0..n {
            let f = self.acc[i].f;
            let n1 = noise * rng.normal();
            let n2 = noise * rng.normal();
            let n3 = if flat { 0.0 } else { noise * rng.normal() };
            let nvx = vx[i] + (f[0] - gam * vx[i]) * dt + n1;
            let nvy = vy[i] + (f[1] - gam * vy[i]) * dt + n2;
            let nvz = if flat { 0.0 } else { vz[i] + (f[2] - gam * vz[i]) * dt + n3 };
            thf[3 * i] = -gam * vx[i] * dt;
            thf[3 * i + 1] = -gam * vy[i] * dt;
            thf[3 * i + 2] = if flat { 0.0 } else { -gam * vz[i] * dt };
            thn[3 * i] = n1;
            thn[3 * i + 1] = n2;
            thn[3 * i + 2] = n3;
            finish(&prm, i, nvx, nvy, nvz, dt, x, y, z, vx, vy, vz);
            age[i] += dt;
        }
    }

    fn forces(&mut self, p: &mut Particles, n: usize, prm: &MotionParams, dt: f64) {
        let (w, h, dd) = (prm.w, prm.h, prm.d);
        let (hw, hh, hd) = (0.5 * w, 0.5 * h, 0.5 * dd);
        let rc2 = prm.rc * prm.rc;
        let ares = prm.alphas * prm.hbarc / 3.0;
        let rd = prm.rdpd.min(prm.rc);
        let inv_rd = 1.0 / rd;
        let inv_r0 = 1.0 / prm.r0;
        let inv_rp = 1.0 / prm.rpauli;
        let gam = prm.gamma;
        let sig_dpd = (2.0 * gam * prm.temp.max(0.0)).sqrt();
        let pair = prm.thermo == TH_PAIR;
        let c2 = prm.c_light * prm.c_light;
        let (x, y, z) = (&*p.x, &*p.y, &*p.z);
        let (vx, vy, vz) = (&*p.vx, &*p.vy, &*p.vz);
        let (c, a, fl, sp, hg) = (p.c, p.a, p.fl, p.sp, p.hg);
        self.cells3.build(x, y, z, w, h, dd, prm.rc);
        let cells = &self.cells3;

        #[inline(always)]
        fn mi(d: f64, l: f64, hl: f64) -> f64 {
            if d > hl {
                d - l
            } else if d < -hl {
                d + l
            } else {
                d
            }
        }
        let flat = dd <= 0.0;
        let delta = |i: usize, j: usize| {
            let dx = mi(x[j] - x[i], w, hw);
            let dy = mi(y[j] - y[i], h, hh);
            let dz = if flat { 0.0 } else { mi(z[j] - z[i], dd, hd) };
            (dx, dy, dz)
        };

        // per particle: color arrow, and for the bath 1/gamma and v = u/gamma
        self.pc.clear();
        self.pc.extend((0..n).map(|i| {
            let s = if a[i] != 0 { -1.0 } else { 1.0 };
            let ci = c[i] as usize;
            let g = if pair { (1.0 + (vx[i] * vx[i] + vy[i] * vy[i] + vz[i] * vz[i]) / c2).sqrt() } else { 1.0 };
            Pc { cv: [s * prm.cvx[ci], s * prm.cvy[ci]], g, v: [vx[i] / g, vy[i] / g, vz[i] / g] }
        }));
        let pc = &self.pc;
        self.dload.clear();
        self.dload.resize(n, 0.0);
        if pair {
            self.dload.par_iter_mut().enumerate().with_min_len(64).for_each(|(i, li)| {
                let mut s = 0.0;
                cells.for_each_near(i, |j| {
                    if j == i {
                        return;
                    }
                    let (dx, dy, dz) = delta(i, j);
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 < rd * rd {
                        let wgt = 1.0 - d2.sqrt() * inv_rd;
                        s += wgt * wgt;
                    }
                });
                *li = gam * dt * s;
            });
        }
        let dload = &self.dload;
        let g_dpd = prm.g_dpd;
        let stepc = prm.stepc as u64;
        // the Python engine's 2-D cells, only to hand the candidates back in its pair order
        self.cells.build(x, y, w, h, prm.rc);
        let cells2 = &self.cells;

        self.acc.resize(n, Acc::default());
        self.cand.resize_with(n, Vec::new);
        self.acc[..n]
            .par_iter_mut()
            .zip(self.cand[..n].par_iter_mut())
            .enumerate()
            .with_min_len(32)
            .for_each(|(i, (acc, cand))| {
                cand.clear();
                let mut s = Acc::default();
                let pi = &pc[i];
                let (hgi, ai, fli, ci, spi) = (hg[i], a[i], fl[i], c[i], sp[i]);
                cells.for_each_near(i, |j| {
                    if j == i {
                        return;
                    }
                    let (dx, dy, dz) = delta(i, j);
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 > rc2 {
                        return;
                    }
                    let d = d2.sqrt() + 1e-6;
                    let id = 1.0 / d;
                    let (ux, uy, uz) = (dx * id, dy * id, dz * id);
                    let pj = &pc[j];
                    let k = -(pi.cv[0] * pj.cv[0] + pi.cv[1] * pj.cv[1]);
                    let hgj = hg[j];
                    let same = hgi >= 0 && hgi == hgj;
                    let both = hgi >= 0 && hgj >= 0;
                    // between a hadron and loose color only the diagonal
                    // one-gluon term acts; two hadrons feel no color
                    let mut f = if both {
                        0.0
                    } else {
                        let s2 = d2 + prm.eps_q2;
                        k * ares * d / (s2 * s2.sqrt())
                    };
                    // core between same-flavor quarks (or antiquarks) of different hadrons
                    if d < prm.r0 && !same && ai == a[j] && fli == fl[j] {
                        let qq = 1.0 - d * inv_r0;
                        f -= prm.core * qq * qq;
                    }
                    if d < prm.rpauli && !both && ci == c[j] && ai == a[j] && fli == fl[j] && spi == sp[j] {
                        f -= prm.pauli * (1.0 - d * inv_rp);
                    }
                    if pair && d < rd {
                        // pairwise thermostat: friction on the relative velocity only
                        let wgt = 1.0 - d * inv_rd;
                        let ld = 2.0 * dload[i].max(dload[j]);
                        let sc = if ld > 1.0 { 1.0 / ld } else { 1.0 };
                        let vrel = if pi.g > g_dpd || pj.g > g_dpd {
                            (pj.v[0] - pi.v[0]) * ux + (pj.v[1] - pi.v[1]) * uy + (pj.v[2] - pi.v[2]) * uz
                        } else {
                            (vx[j] - vx[i]) * ux + (vy[j] - vy[i]) * uy + (vz[j] - vz[i]) * uz
                        };
                        let fd = gam * sc * wgt * wgt * vrel;
                        f += fd;
                        s.df[0] += fd * ux;
                        s.df[1] += fd * uy;
                        s.df[2] += fd * uz;
                        let (lo, hi) = if i < j { (i, j) } else { (j, i) };
                        let th = sig_dpd * sc.sqrt() * wgt * pair_noise(lo as u64, hi as u64, stepc);
                        s.r[0] -= th * ux;
                        s.r[1] -= th * uy;
                        s.r[2] -= th * uz;
                    }
                    s.f[0] += f * ux;
                    s.f[1] += f * uy;
                    s.f[2] += f * uz;
                    if j > i && hgi == hgj {
                        let mut fl_ = 0u8;
                        if d < prm.rswap {
                            fl_ |= CAND_SWAP;
                        }
                        if k > 0.99 && d < prm.rann && (!prm.flavor || fli == fl[j]) && hgi >= 0 {
                            fl_ |= CAND_ANN;
                        }
                        if fl_ != 0 {
                            cand.push((cells2.stencil_rank(i, j) << 32 | j as u64, fl_));
                        }
                    }
                });
                if cand.len() > 1 {
                    cand.sort_unstable_by_key(|e| e.0);
                }
                *acc = s;
            });
        for i in 0..n {
            p.near[i] = 1e9;
            p.near_j[i] = -1;
        }
        self.cand_i.clear();
        self.cand_j.clear();
        self.cand_f.clear();
        for i in 0..n {
            for &(key, f) in &self.cand[i] {
                self.cand_i.push(i as i64);
                self.cand_j.push((key & 0xffff_ffff) as i64);
                self.cand_f.push(f);
            }
        }
    }

    fn bonds(&mut self, p: &Particles, n: usize, prm: &MotionParams, bonds: &[(i64, i64)]) {
        let sga = prm.sig_adj * prm.sigmas;
        for &(bi, bj) in bonds {
            if bi < 0 || bj < 0 || bi as usize >= n || bj as usize >= n {
                continue;
            }
            let (bi, bj) = (bi as usize, bj as usize);
            let dx = wrap(p.x[bj] - p.x[bi], prm.w);
            let dy = wrap(p.y[bj] - p.y[bi], prm.h);
            let dz = wrapz(p.z[bj] - p.z[bi], prm.d);
            let f = sga / (dx * dx + dy * dy + dz * dz + prm.eps_bond * prm.eps_bond).sqrt();
            let (ai, aj) = (&mut self.acc[bi].f, [f * dx, f * dy, f * dz]);
            ai[0] += aj[0];
            ai[1] += aj[1];
            ai[2] += aj[2];
            let b = &mut self.acc[bj].f;
            b[0] -= aj[0];
            b[1] -= aj[1];
            b[2] -= aj[2];
        }
    }

    fn integrate(&mut self, p: &mut Particles, n: usize, prm: &MotionParams, dt: f64) {
        let sdt = dt.sqrt();
        let pair = prm.thermo == TH_PAIR;
        for i in 0..n {
            let s = &self.acc[i];
            let (nvx, nvy, nvz);
            if pair {
                nvx = p.vx[i] + s.f[0] * dt + s.r[0] * sdt;
                nvy = p.vy[i] + s.f[1] * dt + s.r[1] * sdt;
                nvz = p.vz[i] + s.f[2] * dt + s.r[2] * sdt;
                for t in 0..3 {
                    p.thf[3 * i + t] = s.df[t] * dt;
                    p.thn[3 * i + t] = s.r[t] * sdt;
                }
            } else {
                nvx = p.vx[i] + s.f[0] * dt;
                nvy = p.vy[i] + s.f[1] * dt;
                nvz = p.vz[i] + s.f[2] * dt;
                for t in 0..3 {
                    p.thf[3 * i + t] = 0.0;
                    p.thn[3 * i + t] = 0.0;
                }
            }
            finish(prm, i, nvx, nvy, nvz, dt, p.x, p.y, p.z, p.vx, p.vy, p.vz);
            p.age[i] += dt;
        }
    }
}

/// The end of an integration step: speed cap, proper velocity, positions.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn finish(prm: &MotionParams, i: usize, mut nvx: f64, mut nvy: f64, mut nvz: f64, dt: f64, x: &mut [f64], y: &mut [f64],
          z: &mut [f64], vx: &mut [f64], vy: &mut [f64], vz: &mut [f64]) {
    let vmax = prm.vmax;
    let c2 = prm.c_light * prm.c_light;
    let (w, h, dd) = (prm.w, prm.h, prm.d);
    let v2 = nvx * nvx + nvy * nvy + nvz * nvz;
    if v2 > vmax * vmax {
        let s = vmax / v2.sqrt();
        nvx *= s;
        nvy *= s;
        nvz *= s;
    }
    vx[i] = nvx;
    vy[i] = nvy;
    vz[i] = nvz;
    // proper velocity u = gamma v: the speed u / gamma never reaches c
    let ig = if v2 <= vmax * vmax {
        1.0 / (1.0 + v2 / c2).sqrt()
    } else {
        1.0 / (1.0 + vmax * vmax / c2).sqrt()
    };
    nvx *= ig;
    nvy *= ig;
    nvz *= ig;
    let mut nx = pymod(x[i] + nvx * dt, w);
    let mut ny = pymod(y[i] + nvy * dt, h);
    if nx >= w {
        nx -= w;
    }
    if ny >= h {
        ny -= h;
    }
    x[i] = nx;
    y[i] = ny;
    z[i] = modz(z[i] + nvz * dt, dd);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pair_noise_moments() {
        let (mut s, mut s2) = (0.0, 0.0);
        let n = 200_000;
        for k in 0..n {
            let v = pair_noise(k as u64, (k * 7 + 3) as u64, 11);
            s += v;
            s2 += v * v;
        }
        assert!((s / n as f64).abs() < 0.01);
        assert!((s2 / n as f64 - 1.0).abs() < 0.01);
        assert_eq!(pair_noise(3, 9, 5), pair_noise(3, 9, 5));
    }
}

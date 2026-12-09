//! Motion with hadron inertia for groups of particles (kernels.motion_state,
//! set_motion, avail_energy, kin and their _grp_* helpers): a hadron of k
//! quarks is a body of mass m_q - dm moving with its quarks' center of mass,
//! dm = k - M its binding deficit. Line for line the Python engine's, so the
//! results are the same to the last bit.

use crate::inertia::{boost_u, VMAX_REL};
use hepmation_core::species::Lookup;
use hepmation_core::units::MQ_E0;

#[inline]
pub fn gamq(ux: f64, uy: f64, uz: f64) -> f64 {
    (1.0 + (ux * ux + uy * uy + uz * uz) / MQ_E0).sqrt()
}

/// Relativistic kinetic energy (E0) of a quark (mass 1) with proper velocity u.
#[inline]
pub fn kin(ux: f64, uy: f64, uz: f64) -> f64 {
    MQ_E0 * ((1.0 + (ux * ux + uy * uy + uz * uz) / MQ_E0).sqrt() - 1.0)
}

/// Particle arrays the group functions read.
pub struct Kind<'a> {
    pub hg: &'a [i64],
    pub a: &'a [i64],
    pub fl: &'a [i64],
    pub sp: &'a [i64],
}

/// kernels._grp_setup: rep, wq, dmq of particles idx.
pub fn grp_setup(lk: &Lookup, idx: &[usize], kd: &Kind, rep: &mut [usize], wq: &mut [f64], dmq: &mut [f64]) {
    let k = idx.len();
    for t in 0..k {
        rep[t] = t;
        wq[t] = 1.0;
        dmq[t] = 0.0;
        let h = kd.hg[idx[t]];
        if h < 0 {
            continue;
        }
        for t2 in 0..t {
            if kd.hg[idx[t2]] == h {
                rep[t] = rep[t2];
                break;
            }
        }
    }
    for t in 0..k {
        if rep[t] != t || kd.hg[idx[t]] < 0 {
            continue;
        }
        let mut mm = [-1i64; 3];
        let mut nm = 0usize;
        for t2 in t..k {
            if rep[t2] == t {
                if nm < 3 {
                    mm[nm] = idx[t2] as i64;
                }
                nm += 1;
            }
        }
        if nm == 2 || nm == 3 {
            let m = lk.species_mass(mm, kd.a, kd.fl, kd.sp) / MQ_E0;
            for t2 in t..k {
                if rep[t2] == t {
                    wq[t2] = m / nm as f64;
                    dmq[t2] = nm as f64 - m;
                }
            }
        }
    }
}

/// kernels._grp_cm: (count, sum gamma, P_q, m_q) of group t.
pub fn grp_cm(t: usize, rep: &[usize], u: &[[f64; 3]]) -> (usize, f64, f64, f64, f64, f64) {
    let (mut nm, mut sg, mut sx, mut sy, mut sz) = (0usize, 0.0, 0.0, 0.0, 0.0);
    for t2 in t..rep.len() {
        if rep[t2] == t {
            nm += 1;
            sg += gamq(u[t2][0], u[t2][1], u[t2][2]);
            sx += u[t2][0];
            sy += u[t2][1];
            sz += u[t2][2];
        }
    }
    let mq = (sg * sg - (sx * sx + sy * sy + sz * sz) / MQ_E0).max(1e-30).sqrt();
    (nm, sg, sx, sy, sz, mq)
}

/// kernels._grp_kin
pub fn grp_kin(rep: &[usize], dmq: &[f64], u: &[[f64; 3]]) -> f64 {
    let k = rep.len();
    let mut e = 0.0;
    for t in 0..k {
        e += kin(u[t][0], u[t][1], u[t][2]);
    }
    for t in 0..k {
        if rep[t] != t || dmq[t] == 0.0 {
            continue;
        }
        let (nm, sg, _, _, _, mq) = grp_cm(t, rep, u);
        if nm > 1 {
            e -= dmq[t] * MQ_E0 * (sg / mq - 1.0);
        }
    }
    e
}

/// kernels._grp_mom: (px, py, pz, jac)
pub fn grp_mom(rep: &[usize], dmq: &[f64], u: &[[f64; 3]]) -> (f64, f64, f64, f64) {
    let (mut px, mut py, mut pz, mut jac) = (0.0, 0.0, 0.0, 0.0);
    for t in 0..rep.len() {
        if rep[t] != t {
            continue;
        }
        let (nm, _, sx, sy, sz, mq) = grp_cm(t, rep, u);
        if dmq[t] == 0.0 {
            px += sx;
            py += sy;
            pz += sz;
            jac += nm as f64;
            continue;
        }
        let f = 1.0 - dmq[t] / mq;
        px += f * sx;
        py += f * sy;
        pz += f * sz;
        jac += nm as f64 * f;
    }
    (px, py, pz, jac)
}

fn gather(idx: &[usize], vx: &[f64], vy: &[f64], vz: &[f64]) -> Vec<[f64; 3]> {
    idx.iter().map(|&i| [vx[i], vy[i], vz[i]]).collect()
}

/// kernels.motion_state: (kinetic energy, px, py, pz) of particles idx.
pub fn motion_state(lk: &Lookup, idx: &[usize], vx: &[f64], vy: &[f64], vz: &[f64], kd: &Kind) -> (f64, f64, f64, f64) {
    let k = idx.len();
    let (mut rep, mut wq, mut dmq) = (vec![0usize; k], vec![0.0; k], vec![0.0; k]);
    grp_setup(lk, idx, kd, &mut rep, &mut wq, &mut dmq);
    let u = gather(idx, vx, vy, vz);
    let (px, py, pz, _) = grp_mom(&rep, &dmq, &u);
    (grp_kin(&rep, &dmq, &u), px, py, pz)
}

/// kernels.avail_energy: kinetic energy of idx beyond their common motion.
pub fn avail_energy(idx: &[usize], vx: &[f64], vy: &[f64], vz: &[f64]) -> f64 {
    let k = idx.len() as f64;
    let (mut ucx, mut ucy, mut ucz, mut k0) = (0.0, 0.0, 0.0, 0.0);
    for &i in idx {
        ucx += vx[i] / k;
        ucy += vy[i] / k;
        ucz += vz[i] / k;
        k0 += kin(vx[i], vy[i], vz[i]);
    }
    k0 - k * kin(ucx, ucy, ucz)
}

/// kernels.set_motion: give particles idx the momentum p and kinetic energy
/// ekin, both with hadron inertia. Returns false, changing nothing, when it
/// cannot.
#[allow(clippy::too_many_arguments)]
pub fn set_motion(
    lk: &Lookup,
    idx: &[usize],
    ekin: f64,
    px: f64,
    py: f64,
    pz: f64,
    vx: &mut [f64],
    vy: &mut [f64],
    vz: &mut [f64],
    kd: &Kind,
) -> bool {
    let c2 = MQ_E0;
    let k = idx.len();
    let (mut rep, mut wq, mut dmq) = (vec![0usize; k], vec![0.0; k], vec![0.0; k]);
    grp_setup(lk, idx, kd, &mut rep, &mut wq, &mut dmq);
    let mut grp = Vec::with_capacity(k);
    for t in 0..k {
        if rep[t] == t {
            grp.push(t);
        }
    }
    let ng = grp.len();
    let mut gid = vec![0usize; k];
    for t in 0..k {
        for g in 0..ng {
            if grp[g] == rep[t] {
                gid[t] = g;
                break;
            }
        }
    }
    let mut u = gather(idx, vx, vy, vz);
    let mut iv = vec![[0.0f64; 3]; k];
    let mut gk = vec![0.0f64; ng];
    let mut gdm = vec![0.0f64; ng];
    let mut gw = vec![[0.0f64; 3]; ng];
    for g in 0..ng {
        let t0 = grp[g];
        let (nm, sg, sx, sy, sz, mq) = grp_cm(t0, &rep, &u);
        gk[g] = nm as f64;
        gdm[g] = dmq[t0];
        gw[g] = [sx / mq, sy / mq, sz / mq];
        let cg = sg / mq;
        for t in 0..k {
            if gid[t] == g {
                let (a, b, c) = boost_u(u[t][0], u[t][1], u[t][2], gw[g][0], gw[g][1], gw[g][2], cg, 1.0);
                iv[t] = [a, b, c];
            }
        }
    }
    let mut def_sum = 0.0;
    for g in 0..ng {
        def_sum += gk[g] - gdm[g];
    }
    let ekc = ekin / c2 + def_sum;
    let m2 = ekc * ekc - (px * px + py * py + pz * pz) / c2;
    if m2 <= 0.0 {
        return false;
    }
    let msys = m2.sqrt();
    if msys < def_sum * (1.0 + 1e-12) {
        return false;
    }
    let mut gmu = vec![0.0f64; ng];
    let sum_g = |lam: f64, sel: Option<usize>, iv: &[[f64; 3]]| {
        let mut s = 0.0;
        for t in 0..k {
            if sel.map_or(true, |g| gid[t] == g) {
                s += gamq(lam * iv[t][0], lam * iv[t][1], lam * iv[t][2]);
            }
        }
        s
    };
    if ng == 1 {
        if gk[0] < 2.0 {
            return false;
        }
        let mq_t = msys + gdm[0];
        let mut p2 = 0.0;
        for t in 0..k {
            p2 += iv[t][0] * iv[t][0] + iv[t][1] * iv[t][1] + iv[t][2] * iv[t][2];
        }
        if p2 < 1e-24 {
            return false;
        }
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..200 {
            if sum_g(hi, None, &iv) >= mq_t {
                break;
            }
            lo = hi;
            hi *= 2.0;
        }
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            if sum_g(mid, None, &iv) < mq_t {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let lam = 0.5 * (lo + hi);
        let (wx, wy, wz) = (px / msys, py / msys, pz / msys);
        let gwv = gamq(wx, wy, wz);
        for t in 0..k {
            let (a, b, c) = boost_u(lam * iv[t][0], lam * iv[t][1], lam * iv[t][2], wx, wy, wz, gwv, -1.0);
            u[t] = [a, b, c];
            if a.abs() > VMAX_REL || b.abs() > VMAX_REL || c.abs() > VMAX_REL {
                return false;
            }
        }
        for t in 0..k {
            vx[idx[t]] = u[t][0];
            vy[idx[t]] = u[t][1];
            vz[idx[t]] = u[t][2];
        }
        return true;
    }
    let mut kap = 1.0;
    for rnd in 0..2 {
        let mut tot = 0.0;
        for g in 0..ng {
            let s = sum_g(kap, Some(g), &iv);
            gmu[g] = if gk[g] >= 2.0 { s - gdm[g] } else { 1.0 };
            tot += gmu[g];
        }
        if tot < msys * (1.0 - 1e-9) || rnd == 1 {
            break;
        }
        let target = msys * (1.0 - 1e-6);
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            let mut tot = 0.0;
            for g in 0..ng {
                let s = sum_g(mid, Some(g), &iv);
                tot += if gk[g] >= 2.0 { s - gdm[g] } else { 1.0 };
            }
            if tot < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        kap = lo;
    }
    let (mut ecur, mut pcx, mut pcy, mut pcz) = (0.0, 0.0, 0.0, 0.0);
    for g in 0..ng {
        let gg = gamq(gw[g][0], gw[g][1], gw[g][2]);
        ecur += gmu[g] * gg;
        pcx += gmu[g] * gw[g][0];
        pcy += gmu[g] * gw[g][1];
        pcz += gmu[g] * gw[g][2];
    }
    let mcur = (ecur * ecur - (pcx * pcx + pcy * pcy + pcz * pcz) / c2).max(1e-30).sqrt();
    let (bx, by, bz, bg) = (pcx / mcur, pcy / mcur, pcz / mcur, ecur / mcur);
    let mut sw = vec![[0.0f64; 3]; ng];
    let mut p2 = 0.0;
    for g in 0..ng {
        let (a, b, c) = boost_u(gw[g][0], gw[g][1], gw[g][2], bx, by, bz, bg, 1.0);
        sw[g] = [a, b, c];
        p2 += gmu[g] * gmu[g] * (a * a + b * b + c * c);
    }
    if p2 < 1e-24 {
        return false;
    }
    let esum = |lam: f64| {
        let mut s = 0.0;
        for g in 0..ng {
            s += gmu[g] * gamq(lam * sw[g][0], lam * sw[g][1], lam * sw[g][2]);
        }
        s
    };
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..200 {
        if esum(hi) >= msys {
            break;
        }
        lo = hi;
        hi *= 2.0;
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if esum(mid) < msys {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let lam = 0.5 * (lo + hi);
    let (wx, wy, wz) = (px / msys, py / msys, pz / msys);
    let gwv = gamq(wx, wy, wz);
    for g in 0..ng {
        let (nx, ny, nz) = boost_u(lam * sw[g][0], lam * sw[g][1], lam * sw[g][2], wx, wy, wz, gwv, -1.0);
        let ngg = gamq(nx, ny, nz);
        for t in 0..k {
            if gid[t] == g {
                let (a, b, c) = boost_u(kap * iv[t][0], kap * iv[t][1], kap * iv[t][2], nx, ny, nz, ngg, -1.0);
                u[t] = [a, b, c];
                if a.abs() > VMAX_REL || b.abs() > VMAX_REL || c.abs() > VMAX_REL {
                    return false;
                }
            }
        }
    }
    for t in 0..k {
        vx[idx[t]] = u[t][0];
        vy[idx[t]] = u[t][1];
        vz[idx[t]] = u[t][2];
    }
    true
}

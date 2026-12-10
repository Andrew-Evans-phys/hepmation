//! Energies of the string-flip model (kernels.group_energy, hadron_energy,
//! cross_energy, bond_pot, local_energy, ground_sep, _relax_pair), line for
//! line the Python engine's.

use super::env::{Env, St};
use crate::pymath::{modz, pymod, wrap, wrapz};

#[inline]
fn pair_e(e: &Env, d2: f64, coul: f64, zp: f64) -> f64 {
    -coul / (d2 + e.k.eps_q2).sqrt() + zp / (d2 + e.k.dmin2)
}

#[inline]
fn hf_g(e: &Env, r2: f64) -> f64 {
    let r = e.k.r_hfs;
    (-(r2 * r2 + e.k.rc_hf4).sqrt() / (r * r)).exp()
}

/// kernels.group_energy: internal energy of a meson (m[2] < 0) or a baryon.
pub fn group_energy(e: &Env, s: &St, m: [i64; 3], sig: f64, ac: f64, zp: f64, hf: f64) -> f64 {
    let (w, h, d) = (e.w(), e.h(), e.d());
    let (m0, m1) = (m[0] as usize, m[1] as usize);
    let x1 = wrap(s.x[m1] - s.x[m0], w);
    let y1 = wrap(s.y[m1] - s.y[m0], h);
    let z1 = wrapz(s.z[m1] - s.z[m0], d);
    if m[2] < 0 {
        let d2 = x1 * x1 + y1 * y1 + z1 * z1;
        return sig * d2.sqrt() + pair_e(e, d2, 4.0 / 3.0 * ac, zp) + hf * hf_g(e, d2);
    }
    let m2 = m[2] as usize;
    let x2 = wrap(s.x[m2] - s.x[m0], w);
    let y2 = wrap(s.y[m2] - s.y[m0], h);
    let z2 = wrapz(s.z[m2] - s.z[m0], d);
    let gx = (x1 + x2) / 3.0;
    let gy = (y1 + y2) / 3.0;
    let gz = (z1 + z2) / 3.0;
    let l = (gx * gx + gy * gy + gz * gz).sqrt()
        + ((x1 - gx) * (x1 - gx) + (y1 - gy) * (y1 - gy) + (z1 - gz) * (z1 - gz)).sqrt()
        + ((x2 - gx) * (x2 - gx) + (y2 - gy) * (y2 - gy) + (z2 - gz) * (z2 - gz)).sqrt();
    let cb = 2.0 / 3.0 * ac;
    let d01 = x1 * x1 + y1 * y1 + z1 * z1;
    let d02 = x2 * x2 + y2 * y2 + z2 * z2;
    let d12 = (x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1);
    sig * l + pair_e(e, d01, cb, zp) + pair_e(e, d02, cb, zp) + pair_e(e, d12, cb, zp) + hf * hf_g(e, (d01 + d02 + d12) / 3.0)
}

/// kernels.hadron_energy: rest energy (E0), PDG mass plus excitation.
pub fn hadron_energy(e: &Env, s: &St, m: [i64; 3]) -> f64 {
    let sig = e.p(e.k.sigmas);
    let ac = e.ac();
    let zp = e.zp();
    let k = e.lk.species_id(m, s.a, s.fl, s.sp) as usize;
    let e0 = hepmation_core::units::E0_MEV;
    if m[2] < 0 {
        let g = group_energy(e, s, m, sig, ac, zp, e.k.mes_hf[k]);
        return e.lk.mes_m[k] / e0 + g - e.p(e.k.peg_m + k);
    }
    let g = group_energy(e, s, m, sig, ac, zp, e.k.bar_hf[k]);
    e.lk.bar_m[k] / e0 + g - e.p(e.k.peg_b + k)
}

/// kernels.cross_energy: potential energy of i, j in different hadrons.
pub fn cross_energy(e: &Env, s: &St, i: usize, j: usize) -> f64 {
    if s.hg[i] >= 0 && s.hg[i] == s.hg[j] {
        return 0.0;
    }
    let both = s.hg[i] >= 0 && s.hg[j] >= 0;
    let dx = wrap(s.x[j] - s.x[i], e.w());
    let dy = wrap(s.y[j] - s.y[i], e.h());
    let dz = wrapz(s.z[j] - s.z[i], e.d());
    let d2 = dx * dx + dy * dy + dz * dz;
    let rc = e.p(e.k.rc);
    if d2 > rc * rc {
        return 0.0;
    }
    let d = d2.sqrt();
    let si = if s.a[i] != 0 { -1.0 } else { 1.0 };
    let sj = if s.a[j] != 0 { -1.0 } else { 1.0 };
    let (ci, cj) = (s.c[i] as usize, s.c[j] as usize);
    let k = -(si * sj) * (e.k.cvx[ci] * e.k.cvx[cj] + e.k.cvy[ci] * e.k.cvy[cj]);
    let mut en = if both { 0.0 } else { -k * e.p(e.k.alphas) * e.k.hbarc / 3.0 / (d2 + e.k.eps_q2).sqrt() };
    let r0 = e.p(e.k.r0);
    if d < r0 && s.a[i] == s.a[j] && s.fl[i] == s.fl[j] {
        let q = 1.0 - d / r0;
        en += e.p(e.k.core) * r0 / 3.0 * q * q * q;
    }
    let rp = e.p(e.k.rpauli);
    if s.c[i] == s.c[j] && s.a[i] == s.a[j] && d < rp && !both && s.fl[i] == s.fl[j] && s.sp[i] == s.sp[j] {
        let q = 1.0 - d / rp;
        en += e.p(e.k.pauli) * rp / 2.0 * q * q;
    }
    en
}

/// kernels.bond_pot
pub fn bond_pot(e: &Env, s: &St, i: usize, j: usize) -> f64 {
    let dx = wrap(s.x[j] - s.x[i], e.w());
    let dy = wrap(s.y[j] - s.y[i], e.h());
    let dz = wrapz(s.z[j] - s.z[i], e.d());
    let eb = e.k.eps_bond;
    e.k.sig_adj * e.p(e.k.sigmas) * ((dx * dx + dy * dy + dz * dz + eb * eb).sqrt() - eb)
}

/// kernels.local_energy: hadron rest energies of idx plus every cross term
/// and gluon bond involving one of them (nall particles in the box).
pub fn local_energy(e: &Env, s: &St, idx: &[usize], nall: usize) -> f64 {
    let k = idx.len();
    let mut en = 0.0;
    for t in 0..k {
        let h = s.hg[idx[t]];
        if h < 0 {
            continue;
        }
        if (0..t).any(|t2| s.hg[idx[t2]] == h) {
            continue;
        }
        let mut mm = [-1i64; 3];
        let mut nm = 0;
        for t2 in t..k {
            if s.hg[idx[t2]] == h && nm < 3 {
                mm[nm] = idx[t2] as i64;
                nm += 1;
            }
        }
        if nm >= 2 {
            en += hadron_energy(e, s, mm);
        }
    }
    for t in 0..k {
        let i = idx[t];
        for j in 0..nall {
            if j == i {
                continue;
            }
            let inp = idx.contains(&j);
            if inp && j < i {
                continue;
            }
            en += cross_energy(e, s, i, j);
        }
    }
    for b in 0..e.nbonds() {
        let (bi, bj) = e.bond(b);
        if bi < 0 || bj < 0 || bi as usize >= nall || bj as usize >= nall {
            continue;
        }
        if idx.iter().any(|&t| t as i64 == bi || t as i64 == bj) {
            en += bond_pot(e, s, bi as usize, bj as usize);
        }
    }
    en
}

/// kernels.ground_sep: q-qbar distance of the meson ground state.
pub fn ground_sep(e: &Env, sig: f64, ac: f64, zp: f64) -> f64 {
    let (mut best, mut dbest) = (1e18, 0.0);
    let cb = 4.0 / 3.0 * ac;
    for k in 1..801 {
        let d = 0.05 * k as f64;
        let en = sig * d + pair_e(e, d * d, cb, zp);
        if en < best {
            best = en;
            dbest = d;
        }
    }
    dbest
}

/// kernels._relax_pair: put i0, i1 gsep apart about their midpoint.
pub fn relax_pair(e: &Env, s: &mut St, i0: usize, i1: usize, gsep: f64) {
    let (w, h, dd) = (e.w(), e.h(), e.d());
    let mut dx = wrap(s.x[i1] - s.x[i0], w);
    let mut dy = wrap(s.y[i1] - s.y[i0], h);
    let mut dz = wrapz(s.z[i1] - s.z[i0], dd);
    let mut d = (dx * dx + dy * dy + dz * dz).sqrt();
    if d < 1e-9 {
        dx = 1.0;
        dy = 0.0;
        dz = 0.0;
        d = 1.0;
    }
    let mx = s.x[i0] + 0.5 * dx;
    let my = s.y[i0] + 0.5 * dy;
    let mz = s.z[i0] + 0.5 * dz;
    let hh = 0.5 * gsep / d;
    s.x[i0] = pymod(mx - hh * dx, w);
    s.y[i0] = pymod(my - hh * dy, h);
    s.x[i1] = pymod(mx + hh * dx, w);
    s.y[i1] = pymod(my + hh * dy, h);
    s.z[i0] = modz(mz - hh * dz, dd);
    s.z[i1] = modz(mz + hh * dz, dd);
}

/// kernels.bond_total: every gluon bond among the first n particles.
pub fn bond_total(e: &Env, s: &St, n: usize) -> f64 {
    let mut en = 0.0;
    for b in 0..e.nbonds() {
        let (i, j) = e.bond(b);
        if i < 0 || j < 0 || i as usize >= n || j as usize >= n {
            continue;
        }
        en += bond_pot(e, s, i as usize, j as usize);
    }
    en
}

/// kernels.cross_with: potential energy of particles i0..i1-1 with the ones
/// before them, and the gluon bonds with a member among them.
pub fn cross_with(e: &Env, s: &St, i0: usize, i1: usize) -> f64 {
    let mut en = 0.0;
    for i in i0..i1 {
        for j in 0..i0 {
            en += cross_energy(e, s, i, j);
        }
    }
    for b in 0..e.nbonds() {
        let (bi, bj) = e.bond(b);
        if bi < 0 || bj < 0 || bi as usize >= i1 || bj as usize >= i1 {
            continue;
        }
        if bi as usize >= i0 || bj as usize >= i0 {
            en += bond_pot(e, s, bi as usize, bj as usize);
        }
    }
    en
}

/// kernels.cross_total: potential energy between all particles of different
/// hadrons, plus every gluon bond.
pub fn cross_total(e: &Env, s: &St, n: usize) -> f64 {
    let mut en = 0.0;
    for i in 0..n {
        for j in i + 1..n {
            en += cross_energy(e, s, i, j);
        }
    }
    en + bond_total(e, s, n)
}

/// kernels.quark_masses (Sim.qmass): each particle's inertial weight in quark
/// masses; `out` must be filled with 1 beforehand (capacity-long).
pub fn quark_masses(e: &Env, s: &St, n: usize, out: &mut [f64]) {
    let mut o = Vec::new();
    crate::sort::argsort_numba(&s.hg[..n], &mut o);
    let mq_e0 = hepmation_core::units::MQ_E0;
    let mut i = 0;
    while i < n {
        let h = s.hg[o[i]];
        let mut en = i + 1;
        while en < n && s.hg[o[en]] == h {
            en += 1;
        }
        let k = en - i;
        if h >= 0 && (k == 2 || k == 3) {
            let m = [o[i] as i64, o[i + 1] as i64, if k == 3 { o[i + 2] as i64 } else { -1 }];
            let dm = k as f64 - e.lk.species_mass(m, s.a, s.fl, s.sp) / mq_e0;
            let (mut sg, mut px, mut py, mut pz) = (0.0, 0.0, 0.0, 0.0);
            for &q in &o[i..en] {
                sg += super::kinematics::gamq(s.vx[q], s.vy[q], s.vz[q]);
                px += s.vx[q];
                py += s.vy[q];
                pz += s.vz[q];
            }
            let mq = (sg * sg - (px * px + py * py + pz * pz) / mq_e0).max(1e-30).sqrt();
            for &q in &o[i..en] {
                out[q] = 1.0 - dm / mq;
            }
        } else {
            for &q in &o[i..en] {
                out[q] = 1.0;
            }
        }
        i = en;
    }
}

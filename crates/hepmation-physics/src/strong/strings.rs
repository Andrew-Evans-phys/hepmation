//! hadron_kernel sections E-F (kernels._hadron_ef): strings on loose color
//! (Debye-screened, with vacuum pairs that break them) and string breaking
//! inside hadrons by Lund's rules (lund_split_meson, lund_split_leg).
//! Line for line with the Python engine, the same random numbers in the same
//! order.

use super::energy::{hadron_energy, local_energy};
use super::env::{Env, St};
use super::kinematics::{kin, motion_state, set_motion, Kind};
use super::numba_rng::NumbaRng;
use crate::cells::Cells;
use crate::pymath::{modz, pymod, wrap, wrapz};

/// The flash list (pair, annihilation, ... markers for the renderer).
pub struct Fx<'a> {
    pub x: &'a mut [f64],
    pub y: &'a mut [f64],
    pub t: &'a mut [f64],
    pub c: &'a mut [i64],
    pub k: &'a mut [i64],
    pub n: i64,
}

impl Fx<'_> {
    fn push(&mut self, at: usize, x: f64, y: f64, c: i64, k: i64) -> usize {
        if at < self.x.len() {
            self.x[at] = x;
            self.y[at] = y;
            self.t[at] = 0.0;
            self.c[at] = c;
            self.k[at] = k;
            return at + 1;
        }
        at
    }
}

/// What sections E-F report: kernels' out[0], out[3], out[4] and eo.
pub struct EfOut {
    pub n: usize,
    pub nbrk: usize,
    pub nvac: usize,
    pub eo: [f64; 2],
}

/// Constants of the Python kernels used here (kernels module globals).
struct C {
    mq_e0: f64,
    e0_mev: f64,
    c_light: f64,
    hbarc: f64,
    pgs_m: i64,
    pgs_b: i64,
    gam_s: f64,
    p_vec: f64,
    fl_u: i64,
    fl_d: i64,
    fl_s: i64,
    lund_a: f64,
    lund_b: f64,
    pt_sig: f64,
    w_fin: f64,
    p_qq: f64,
    exc_fin: f64,
    m_deb: f64,
    a_deb: f64,
    r_deb: f64,
    lam_vac: f64,
    d_y: f64,
    fx_pair: i64,
    m_pi0: f64,
    m_proton: f64,
    vacrate: usize,
    maxn: usize,
    rbreak: usize,
    temp: usize,
    flavor: usize,
    r_form: f64,
}

impl C {
    fn new(e: &Env) -> C {
        let g = |k: &str| e.k.all.get(k);
        C {
            mq_e0: g("MQ_E0"),
            e0_mev: g("E0_MEV"),
            c_light: g("C_LIGHT"),
            hbarc: g("HBARC"),
            pgs_m: g("PGS_M") as i64,
            pgs_b: g("PGS_B") as i64,
            gam_s: g("GAM_S"),
            p_vec: g("P_VEC"),
            fl_u: g("FL_U") as i64,
            fl_d: g("FL_D") as i64,
            fl_s: g("FL_S") as i64,
            lund_a: g("LUND_A_S"),
            lund_b: g("LUND_B_S"),
            pt_sig: g("PT_SIG_S"),
            w_fin: g("W_FIN_S"),
            p_qq: g("P_QQ_S"),
            exc_fin: g("EXC_FIN"),
            m_deb: g("M_DEB"),
            a_deb: g("A_DEB"),
            r_deb: g("R_DEB"),
            lam_vac: g("LAM_VAC"),
            d_y: g("D_Y"),
            fx_pair: g("FX_PAIR") as i64,
            m_pi0: g("M_PI0"),
            m_proton: g("M_PROTON"),
            vacrate: g("VACRATE") as usize,
            maxn: g("MAXN") as usize,
            rbreak: g("RBREAK") as usize,
            temp: g("TEMP") as usize,
            flavor: g("FLAVOR") as usize,
            r_form: g("R_FORM"),
        }
    }
}

/// kernels.rand_dir
pub fn rand_dir(rng: &mut NumbaRng, d: f64) -> (f64, f64, f64) {
    if d <= 0.0 {
        let ang = 2.0 * std::f64::consts::PI * rng.random();
        return (ang.cos(), ang.sin(), 0.0);
    }
    let cz = 2.0 * rng.random() - 1.0;
    let sz = (1.0 - cz * cz).max(0.0).sqrt();
    let ang = 2.0 * std::f64::consts::PI * rng.random();
    (sz * ang.cos(), sz * ang.sin(), cz)
}

fn vac_flavor(k: &C, rng: &mut NumbaRng) -> i64 {
    let r = rng.random() * (2.0 + k.gam_s);
    if r < 1.0 {
        return k.fl_u;
    }
    if r < 2.0 {
        return k.fl_d;
    }
    k.fl_s
}

/// kernels.give_energy
pub fn give_energy(rng: &mut NumbaRng, idx: &[usize], vx: &mut [f64], vy: &mut [f64], vz: &mut [f64], de: f64, d: f64) -> bool {
    let k = idx.len();
    let kf = k as f64;
    let (mut ucx, mut ucy, mut ucz) = (0.0, 0.0, 0.0);
    for &i in idx {
        ucx += vx[i] / kf;
        ucy += vy[i] / kf;
        ucz += vz[i] / kf;
    }
    let (mut rx, mut ry, mut rz) = (vec![0.0; k], vec![0.0; k], vec![0.0; k]);
    let (mut k0, mut r2) = (0.0, 0.0);
    for t in 0..k {
        let i = idx[t];
        rx[t] = vx[i] - ucx;
        ry[t] = vy[i] - ucy;
        rz[t] = vz[i] - ucz;
        r2 += rx[t] * rx[t] + ry[t] * ry[t] + rz[t] * rz[t];
        k0 += kin(vx[i], vy[i], vz[i]);
    }
    let target = k0 + de;
    let kmin = kf * kin(ucx, ucy, ucz);
    if target < kmin - 1e-9 {
        return false;
    }
    if de.abs() < 1e-12 {
        return true;
    }
    if r2 < 1e-12 {
        let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
        for t in 0..k {
            let (a, b, c) = rand_dir(rng, d);
            rx[t] = a;
            ry[t] = b;
            rz[t] = c;
            sx += rx[t] / kf;
            sy += ry[t] / kf;
            sz += rz[t] / kf;
        }
        for t in 0..k {
            rx[t] -= sx;
            ry[t] -= sy;
            rz[t] -= sz;
        }
    }
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..200 {
        let mut e = 0.0;
        for t in 0..k {
            e += kin(ucx + hi * rx[t], ucy + hi * ry[t], ucz + hi * rz[t]);
        }
        if e >= target {
            break;
        }
        hi *= 2.0;
    }
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        let mut e = 0.0;
        for t in 0..k {
            e += kin(ucx + mid * rx[t], ucy + mid * ry[t], ucz + mid * rz[t]);
        }
        if e < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let lam = 0.5 * (lo + hi);
    for t in 0..k {
        let i = idx[t];
        vx[i] = ucx + lam * rx[t];
        vy[i] = ucy + lam * ry[t];
        vz[i] = ucz + lam * rz[t];
    }
    true
}

/// kernels.boost_e
fn boost_e(en: f64, px: f64, py: f64, pz: f64, bx: f64, by: f64, bz: f64) -> (f64, f64, f64, f64) {
    let b2 = bx * bx + by * by + bz * bz;
    if b2 < 1e-30 {
        return (en, px, py, pz);
    }
    let g = 1.0 / (1.0 - b2).max(1e-30).sqrt();
    let bp = bx * px + by * py + bz * pz;
    let f = (g - 1.0) * bp / b2 + g * en;
    (g * (en + bp), px + f * bx, py + f * by, pz + f * bz)
}

/// kernels.lund_zdraw
fn lund_zdraw(k: &C, rng: &mut NumbaRng, mt2: f64) -> f64 {
    let f = |zz: f64| (1.0 - zz).powf(k.lund_a) * (-k.lund_b * mt2 / zz).exp() / zz;
    let mut fmax = 0.0;
    for j in 1..200 {
        let v = f(j as f64 / 200.0);
        if v > fmax {
            fmax = v;
        }
    }
    if fmax <= 0.0 {
        return 0.5;
    }
    for _ in 0..1000 {
        let zz = rng.random();
        if zz <= 1e-6 {
            continue;
        }
        let v = f(zz);
        if rng.random() * fmax * 1.05 < v {
            return zz;
        }
    }
    0.5
}

fn sid(e: &Env, s: &St, m: [i64; 3]) -> i64 {
    e.lk.species_id(m, s.a, s.fl, s.sp) as i64
}

fn smass(e: &Env, s: &St, m: [i64; 3]) -> f64 {
    e.lk.species_mass(m, s.a, s.fl, s.sp)
}

fn ms(e: &Env, s: &St, idx: &[usize]) -> (f64, f64, f64, f64) {
    let kd = Kind { hg: &*s.hg, a: &*s.a, fl: &*s.fl, sp: &*s.sp };
    motion_state(e.lk, idx, s.vx, s.vy, s.vz, &kd)
}

#[allow(clippy::too_many_arguments)]
fn setm(e: &Env, s: &mut St, idx: &[usize], ek: f64, px: f64, py: f64, pz: f64) -> bool {
    let kd = Kind { hg: &*s.hg, a: &*s.a, fl: &*s.fl, sp: &*s.sp };
    set_motion(e.lk, idx, ek, px, py, pz, &mut *s.vx, &mut *s.vy, &mut *s.vz, &kd)
}

fn wrap_into(s: &mut St, q: usize, w: f64, h: f64, d: f64) {
    s.x[q] = pymod(s.x[q], w);
    s.y[q] = pymod(s.y[q], h);
    if s.x[q] >= w {
        s.x[q] -= w;
    }
    if s.y[q] >= h {
        s.y[q] -= h;
    }
    s.z[q] = modz(s.z[q], d);
}

/// The shared second half of the Lund splits: the pair's transverse momentum,
/// z (or the two-body split), as kernels does it inline in both. Returns
/// (done, two, pl, pt, eA, tx, ty, tz).
#[allow(clippy::too_many_arguments)]
fn lund_kin(k: &C, rng: &mut NumbaRng, d: f64, n3: [f64; 3], wt: f64, w2: f64, ra: f64, rb: f64, final_: bool)
    -> (bool, bool, f64, f64, f64, f64, f64, f64) {
    let gev = 1000.0 / k.e0_mev;
    let [nx, ny, nz] = n3;
    let (tx, ty, tz, mut pt);
    if d <= 0.0 {
        tx = -ny;
        ty = nx;
        tz = 0.0;
        pt = rng.normal() * k.pt_sig * gev;
    } else {
        let (rx, ry, rz) = rand_dir(rng, d);
        let dd = rx * nx + ry * ny + rz * nz;
        let (mut ax, mut ay, mut az) = (rx - dd * nx, ry - dd * ny, rz - dd * nz);
        let tl = (ax * ax + ay * ay + az * az).sqrt() + 1e-12;
        ax /= tl;
        ay /= tl;
        az /= tl;
        tx = ax;
        ty = ay;
        tz = az;
        let g1 = rng.normal();
        let g2 = rng.normal();
        pt = (g1.powi(2) + g2.powi(2)).sqrt() * k.pt_sig * gev;
    }
    let mut two = final_ || wt < ra + rb + k.w_fin * gev;
    let (mut pl, mut ea) = (0.0, 0.0);
    let mut done = false;
    if !two {
        let mta2 = ra * ra + pt * pt;
        for _ in 0..20 {
            let zz = lund_zdraw(k, rng, mta2 / (gev * gev));
            let ppa = zz * wt;
            let pma = mta2 / ppa;
            let pmb = wt - pma;
            if pmb <= 0.0 {
                continue;
            }
            let wb2 = (wt - ppa) * pmb - pt * pt;
            if wb2 >= rb * rb * 1.0001 {
                ea = 0.5 * (ppa + pma);
                pl = 0.5 * (ppa - pma);
                done = true;
                break;
            }
        }
        if !done {
            two = true;
        }
    }
    if two {
        for _ in 0..2 {
            let mta = (ra * ra + pt * pt).sqrt();
            let mtb = (rb * rb + pt * pt).sqrt();
            if wt > mta + mtb {
                pl = ((w2 - (mta + mtb).powi(2)) * (w2 - (mta - mtb).powi(2))).sqrt() / (2.0 * wt);
                ea = (mta * mta + pl * pl).sqrt();
                done = true;
                break;
            }
            pt = 0.0;
        }
    }
    (done, two, pl, pt, ea, tx, ty, tz)
}

/// The cut-off hadron's axis in the string's own frame (from the far end
/// toward the cut-off end, contraction along beta undone).
fn rest_axis(sx: f64, sy: f64, sz: f64, bx: f64, by: f64, bz: f64, d: f64) -> [f64; 3] {
    let b2 = bx * bx + by * by + bz * bz;
    let (mut nx, mut ny, mut nz) = (-sx, -sy, -sz);
    if b2 > 1e-12 {
        let gb = 1.0 / (1.0 - b2).sqrt();
        let f = (gb - 1.0) * (nx * bx + ny * by + nz * bz) / b2;
        nx += f * bx;
        ny += f * by;
        nz += f * bz;
        let nl = (nx * nx + ny * ny + nz * nz).sqrt();
        nx /= nl;
        ny /= nl;
        nz /= nl;
    }
    if d <= 0.0 {
        nz = 0.0;
    }
    [nx, ny, nz]
}

/// The string axis in the hadron's rest frame, pointing from the rest of the
/// hadron to the breaking end ex. A fast, short string carries most of its
/// energy as end-quark momentum, not as string length, so the axis mixes the
/// spatial direction (weight: string energy sigma*L) with the direction of
/// ex's momentum relative to the others (weight: the rest of the internal energy).
#[allow(clippy::too_many_arguments)]
fn string_axis(e: &Env, k: &C, s: &St, ex: usize, oth: &[usize], sx: f64, sy: f64, sz: f64, sl: f64, bx: f64, by: f64, bz: f64, wt: f64, rest: f64, dd: f64) -> [f64; 3] {
    let n_sp = rest_axis(sx, sy, sz, bx, by, bz, dd);
    let es = e.p(e.k.sigmas) * sl;
    let ep = (wt - rest - es).max(0.0);
    if ep <= 0.0 {
        return n_sp;
    }
    let c = k.c_light;
    let pc = k.mq_e0 / c;
    let p4 = |i: usize| {
        let (ux, uy, uz) = (s.vx[i], s.vy[i], s.vz[i]);
        let en = k.mq_e0 * (1.0 + (ux * ux + uy * uy + uz * uz) / (c * c)).sqrt();
        boost_e(en, pc * ux, pc * uy, pc * uz, -bx, -by, -bz)
    };
    let (_, ax, ay, az) = p4(ex);
    let (mut ox, mut oy, mut oz) = (0.0, 0.0, 0.0);
    for &o in oth {
        let (_, x, y, z) = p4(o);
        ox += x;
        oy += y;
        oz += z;
    }
    let (rx, ry, mut rz) = (ax - ox, ay - oy, az - oz);
    if dd <= 0.0 {
        rz = 0.0;
    }
    let rl = (rx * rx + ry * ry + rz * rz).sqrt();
    if rl < 1e-12 {
        return n_sp;
    }
    let (nx, ny, nz) = (es * n_sp[0] + ep * rx / rl, es * n_sp[1] + ep * ry / rl, es * n_sp[2] + ep * rz / rl);
    let nl = (nx * nx + ny * ny + nz * nz).sqrt();
    if nl < 1e-12 {
        return n_sp;
    }
    [nx / nl, ny / nl, nz / nl]
}

/// kernels.lund_split_meson
#[allow(clippy::too_many_arguments)]
fn lund_split_meson(e: &Env, k: &C, s: &mut St, rng: &mut NumbaRng, m0: usize, m1: usize, w: usize, final_: bool, dq: bool, hc: i64) -> bool {
    let (ww, hh, dd) = (e.w(), e.h(), e.d());
    let pc = k.mq_e0 / k.c_light;
    let (mut ex, mut far) = if rng.random() < 0.5 { (m0, m1) } else { (m1, m0) };
    if e.bond_of(ex as i64) >= 0 && e.bond_of(far as i64) < 0 {
        std::mem::swap(&mut ex, &mut far);
    }
    let nnew = if dq { 4 } else { 2 };
    let na = w;
    let na2: i64 = if dq { w as i64 + 1 } else { -1 };
    let nb = if dq { w + 2 } else { w + 1 };
    let nb2: i64 = if dq { w as i64 + 3 } else { -1 };
    let idx6: [i64; 6] = [m0 as i64, m1 as i64, na as i64, nb as i64, na2, nb2];
    let e_old = local_energy(e, s, &[m0, m1], w);
    let rest_old = hadron_energy(e, s, [m0 as i64, m1 as i64, -1]);
    let (ek0, px0, py0, pz0) = ms(e, s, &[m0, m1]);
    let et = rest_old + ek0;
    let (pex, pey, pez) = (px0 * pc, py0 * pc, pz0 * pc);
    if et * et <= pex * pex + pey * pey + pez * pez {
        return false;
    }
    let (bx, by, bz) = (pex / et, pey / et, pez / et);
    let mut sx = wrap(s.x[far] - s.x[ex], ww);
    let mut sy = wrap(s.y[far] - s.y[ex], hh);
    let mut sz = wrapz(s.z[far] - s.z[ex], dd);
    let sl = (sx * sx + sy * sy + sz * sz).sqrt();
    if sl < 1e-9 {
        return false;
    }
    sx /= sl;
    sy /= sl;
    sz /= sl;
    let wt0 = (et * et - pex * pex - pey * pey - pez * pez).sqrt();
    let n3 = string_axis(e, k, s, ex, &[far], sx, sy, sz, sl, bx, by, bz, wt0, rest_old, dd);
    let [nx, ny, nz] = n3;
    let sv = [s.vx[m0], s.vy[m0], s.vz[m0], s.vx[m1], s.vy[m1], s.vz[m1]];
    let ohg = s.hg[m0];
    let col = s.c[ex];
    let fnew = vac_flavor(k, rng);
    s.fl[na] = fnew;
    s.fl[nb] = fnew;
    let (ha, hb) = (hc, hc + 1);
    s.hg[ex] = ha;
    s.hg[na] = ha;
    s.hg[far] = hb;
    s.hg[nb] = hb;
    let (ga, gb);
    if !dq {
        s.c[na] = col;
        s.c[nb] = col;
        s.a[na] = 1 - s.a[ex];
        s.a[nb] = 1 - s.a[far];
        s.sp[na] = if rng.random() < k.p_vec { s.sp[ex] } else { -s.sp[ex] };
        s.sp[nb] = if rng.random() < k.p_vec { s.sp[far] } else { -s.sp[far] };
        ga = e.p((k.pgs_m + sid(e, s, [ex as i64, na as i64, -1])) as usize);
        gb = e.p((k.pgs_m + sid(e, s, [far as i64, nb as i64, -1])) as usize);
        s.x[na] = s.x[ex] + ga * sx;
        s.y[na] = s.y[ex] + ga * sy;
        s.z[na] = s.z[ex] + ga * sz;
        s.x[nb] = s.x[far] - gb * sx;
        s.y[nb] = s.y[far] - gb * sy;
        s.z[nb] = s.z[far] - gb * sz;
    } else {
        let (na2u, nb2u) = (na2 as usize, nb2 as usize);
        let f2 = vac_flavor(k, rng);
        s.fl[na2u] = f2;
        s.fl[nb2u] = f2;
        s.hg[na2u] = ha;
        s.hg[nb2u] = hb;
        s.c[na] = (col + 1) % 3;
        s.c[nb] = (col + 1) % 3;
        s.c[na2u] = (col + 2) % 3;
        s.c[nb2u] = (col + 2) % 3;
        s.a[na] = s.a[ex];
        s.a[na2u] = s.a[ex];
        s.a[nb] = s.a[far];
        s.a[nb2u] = s.a[far];
        s.sp[na] = if rng.random() < 0.5 { 1 } else { -1 };
        s.sp[na2u] = if s.sp[ex] == s.sp[na] { -s.sp[ex] } else if rng.random() < 0.5 { 1 } else { -1 };
        s.sp[nb] = if rng.random() < 0.5 { 1 } else { -1 };
        s.sp[nb2u] = if s.sp[far] == s.sp[nb] { -s.sp[far] } else if rng.random() < 0.5 { 1 } else { -1 };
        ga = e.p((k.pgs_b + sid(e, s, [ex as i64, na as i64, na2])) as usize);
        gb = e.p((k.pgs_b + sid(e, s, [far as i64, nb as i64, nb2])) as usize);
        let (tx, ty, tz);
        if dd <= 0.0 {
            tx = -sy;
            ty = sx;
            tz = 0.0;
        } else {
            let (rx, ry, rz) = rand_dir(rng, dd);
            let d0 = rx * sx + ry * sy + rz * sz;
            let (ax, ay, az) = (rx - d0 * sx, ry - d0 * sy, rz - d0 * sz);
            let tl = (ax * ax + ay * ay + az * az).sqrt() + 1e-12;
            tx = ax / tl;
            ty = ay / tl;
            tz = az / tl;
        }
        let ca = 0.8660254037844386;
        s.x[na] = s.x[ex] + ga * (ca * sx + 0.5 * tx);
        s.y[na] = s.y[ex] + ga * (ca * sy + 0.5 * ty);
        s.z[na] = s.z[ex] + ga * (ca * sz + 0.5 * tz);
        s.x[na2u] = s.x[ex] + ga * (ca * sx - 0.5 * tx);
        s.y[na2u] = s.y[ex] + ga * (ca * sy - 0.5 * ty);
        s.z[na2u] = s.z[ex] + ga * (ca * sz - 0.5 * tz);
        s.x[nb] = s.x[far] - gb * (ca * sx + 0.5 * tx);
        s.y[nb] = s.y[far] - gb * (ca * sy + 0.5 * ty);
        s.z[nb] = s.z[far] - gb * (ca * sz + 0.5 * tz);
        s.x[nb2u] = s.x[far] - gb * (ca * sx - 0.5 * tx);
        s.y[nb2u] = s.y[far] - gb * (ca * sy - 0.5 * ty);
        s.z[nb2u] = s.z[far] - gb * (ca * sz - 0.5 * tz);
    }
    for &q in &idx6[2..6] {
        if q >= 0 {
            wrap_into(s, q as usize, ww, hh, dd);
        }
    }
    let idx_new: Vec<usize> = idx6[..2 + nnew].iter().map(|&q| q as usize).collect();
    let e_new = local_energy(e, s, &idx_new, w + nnew);
    let ra = hadron_energy(e, s, [ex as i64, na as i64, na2]);
    let rb = hadron_energy(e, s, [far as i64, nb as i64, nb2]);
    let ea_ = et + e_old - e_new + ra + rb - rest_old;
    let w2 = ea_ * ea_ - pex * pex - pey * pey - pez * pez;
    let mut ok = w2 > (ra + rb) * (ra + rb);
    let (mut bx, mut by, mut bz) = (bx, by, bz);
    let (mut two, mut pl, mut pt, mut eae, mut tx, mut ty, mut tz) = (false, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    if ok {
        let wt = w2.sqrt();
        bx = pex / ea_;
        by = pey / ea_;
        bz = pez / ea_;
        let r = lund_kin(k, rng, dd, n3, wt, w2, ra, rb, final_);
        ok = r.0;
        two = r.1;
        pl = r.2;
        pt = r.3;
        eae = r.4;
        tx = r.5;
        ty = r.6;
        tz = r.7;
    }
    if ok {
        let (qax, qay, qaz) = (pl * nx + pt * tx, pl * ny + pt * ty, pl * nz + pt * tz);
        let (_, qax, qay, qaz) = boost_e(eae, qax, qay, qaz, bx, by, bz);
        let ma = smass(e, s, [ex as i64, na as i64, na2]) / k.mq_e0;
        for q in [ex as i64, na as i64, na2] {
            if q < 0 {
                continue;
            }
            let q = q as usize;
            s.vx[q] = qax / pc / ma;
            s.vy[q] = qay / pc / ma;
            s.vz[q] = if dd > 0.0 { qaz / pc / ma } else { 0.0 };
        }
        let kh = if dq { 3 } else { 2 };
        let ida: Vec<usize> = [ex as i64, na as i64, na2][..kh].iter().map(|&q| q as usize).collect();
        let (eka, pax, pay, paz) = ms(e, s, &ida);
        let idb: Vec<usize> = [far as i64, nb as i64, nb2][..kh].iter().map(|&q| q as usize).collect();
        let rem = ea_ - ra - eka - rb;
        if two {
            let mb = smass(e, s, [far as i64, nb as i64, nb2]) / k.mq_e0;
            for q in [far as i64, nb as i64, nb2] {
                if q < 0 {
                    continue;
                }
                let q = q as usize;
                s.vx[q] = (px0 - pax) / mb;
                s.vy[q] = (py0 - pay) / mb;
                s.vz[q] = if dd > 0.0 { (pz0 - paz) / mb } else { 0.0 };
            }
            let (ekb, _, _, _) = ms(e, s, &idb);
            ok = true;
            let idx2: Vec<usize> = [ex as i64, na as i64, far as i64, nb as i64, na2, nb2][..2 + kh].iter().map(|&q| q as usize).collect();
            if (ekb - rem).abs() > 1e-9 {
                ok = setm(e, s, &idx2, eka + rem, px0, py0, pz0);
            }
        } else {
            let u0 = k.c_light;
            s.vx[far] = -nx * u0;
            s.vy[far] = -ny * u0;
            s.vz[far] = -nz * u0;
            for q in [nb as i64, nb2] {
                if q >= 0 {
                    let q = q as usize;
                    s.vx[q] = nx * u0;
                    s.vy[q] = ny * u0;
                    s.vz[q] = nz * u0;
                }
            }
            ok = setm(e, s, &idb, rem, px0 - pax, py0 - pay, pz0 - paz);
        }
    }
    if !ok {
        s.vx[m0] = sv[0];
        s.vy[m0] = sv[1];
        s.vz[m0] = sv[2];
        s.vx[m1] = sv[3];
        s.vy[m1] = sv[4];
        s.vz[m1] = sv[5];
        s.hg[m0] = ohg;
        s.hg[m1] = ohg;
        return false;
    }
    true
}

/// kernels.lund_split_leg
#[allow(clippy::too_many_arguments)]
fn lund_split_leg(e: &Env, k: &C, s: &mut St, rng: &mut NumbaRng, ex: usize, o0: usize, o1: usize, w: usize, final_: bool, flav: bool, hc: i64) -> bool {
    let (ww, hh, dd) = (e.w(), e.h(), e.d());
    let pc = k.mq_e0 / k.c_light;
    let (na, nb) = (w, w + 1);
    let idx = [ex, o0, o1, na, nb];
    let e_old = local_energy(e, s, &idx[..3], w);
    let rest_old = hadron_energy(e, s, [ex as i64, o0 as i64, o1 as i64]);
    let (ek0, px0, py0, pz0) = ms(e, s, &idx[..3]);
    let et = rest_old + ek0;
    let (pex, pey, pez) = (px0 * pc, py0 * pc, pz0 * pc);
    if et * et <= pex * pex + pey * pey + pez * pez {
        return false;
    }
    let (bx, by, bz) = (pex / et, pey / et, pez / et);
    let mx = s.x[ex] + 0.5 * (wrap(s.x[o0] - s.x[ex], ww) + wrap(s.x[o1] - s.x[ex], ww));
    let my = s.y[ex] + 0.5 * (wrap(s.y[o0] - s.y[ex], hh) + wrap(s.y[o1] - s.y[ex], hh));
    let mz = s.z[ex] + 0.5 * (wrapz(s.z[o0] - s.z[ex], dd) + wrapz(s.z[o1] - s.z[ex], dd));
    let mut sx = mx - s.x[ex];
    let mut sy = my - s.y[ex];
    let mut sz = mz - s.z[ex];
    let sl = (sx * sx + sy * sy + sz * sz).sqrt();
    if sl < 1e-9 {
        return false;
    }
    sx /= sl;
    sy /= sl;
    sz /= sl;
    let wt0 = (et * et - pex * pex - pey * pey - pez * pez).sqrt();
    let n3 = string_axis(e, k, s, ex, &[o0, o1], sx, sy, sz, sl, bx, by, bz, wt0, rest_old, dd);
    let [nx, ny, nz] = n3;
    let mut sv = [0.0; 9];
    for t in 0..3 {
        let q = idx[t];
        sv[3 * t] = s.vx[q];
        sv[3 * t + 1] = s.vy[q];
        sv[3 * t + 2] = s.vz[q];
    }
    let ohg = s.hg[ex];
    let col = s.c[ex];
    let fnew = if flav { vac_flavor(k, rng) } else { s.fl[ex] };
    s.fl[na] = fnew;
    s.fl[nb] = fnew;
    let (ha, hb) = (hc, hc + 1);
    s.hg[ex] = ha;
    s.hg[na] = ha;
    s.hg[o0] = hb;
    s.hg[o1] = hb;
    s.hg[nb] = hb;
    s.c[na] = col;
    s.c[nb] = col;
    s.a[na] = 1 - s.a[ex];
    s.a[nb] = s.a[ex];
    s.sp[na] = if rng.random() < k.p_vec { s.sp[ex] } else { -s.sp[ex] };
    s.sp[nb] = if s.sp[o0] == s.sp[o1] { -s.sp[o0] } else if rng.random() < 0.5 { 1 } else { -1 };
    let ga = e.p((k.pgs_m + sid(e, s, [ex as i64, na as i64, -1])) as usize);
    let gb = e.p((k.pgs_b + sid(e, s, [o0 as i64, o1 as i64, nb as i64])) as usize);
    s.x[na] = s.x[ex] + ga * sx;
    s.y[na] = s.y[ex] + ga * sy;
    s.z[na] = s.z[ex] + ga * sz;
    let db = (0.8660254037844386 * gb).min((sl - ga).max(0.5 * sl));
    s.x[nb] = mx - db * sx;
    s.y[nb] = my - db * sy;
    s.z[nb] = mz - db * sz;
    for q in [na, nb] {
        wrap_into(s, q, ww, hh, dd);
    }
    let e_new = local_energy(e, s, &idx, w + 2);
    let ra = hadron_energy(e, s, [ex as i64, na as i64, -1]);
    let rb = hadron_energy(e, s, [o0 as i64, o1 as i64, nb as i64]);
    let ea_ = et + e_old - e_new + ra + rb - rest_old;
    let w2 = ea_ * ea_ - pex * pex - pey * pey - pez * pez;
    let mut ok = w2 > (ra + rb) * (ra + rb);
    let (mut bx, mut by, mut bz) = (bx, by, bz);
    let (mut two, mut pl, mut pt, mut eae, mut tx, mut ty, mut tz) = (final_, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    if ok {
        let wt = w2.sqrt();
        bx = pex / ea_;
        by = pey / ea_;
        bz = pez / ea_;
        let r = lund_kin(k, rng, dd, n3, wt, w2, ra, rb, final_);
        ok = r.0;
        two = r.1;
        pl = r.2;
        pt = r.3;
        eae = r.4;
        tx = r.5;
        ty = r.6;
        tz = r.7;
    }
    if ok {
        let (qax, qay, qaz) = (pl * nx + pt * tx, pl * ny + pt * ty, pl * nz + pt * tz);
        let (_, qax, qay, qaz) = boost_e(eae, qax, qay, qaz, bx, by, bz);
        let ma = smass(e, s, [ex as i64, na as i64, -1]) / k.mq_e0;
        for q in [ex, na] {
            s.vx[q] = qax / pc / ma;
            s.vy[q] = qay / pc / ma;
            s.vz[q] = if dd > 0.0 { qaz / pc / ma } else { 0.0 };
        }
        let (eka, pax, pay, paz) = ms(e, s, &[ex, na]);
        let idb = [o0, o1, nb];
        let rem = ea_ - ra - eka - rb;
        if two {
            let mb = smass(e, s, [o0 as i64, o1 as i64, nb as i64]) / k.mq_e0;
            for q in idb {
                s.vx[q] = (px0 - pax) / mb;
                s.vy[q] = (py0 - pay) / mb;
                s.vz[q] = if dd > 0.0 { (pz0 - paz) / mb } else { 0.0 };
            }
            let (ekb, _, _, _) = ms(e, s, &idb);
            ok = true;
            if (ekb - rem).abs() > 1e-9 {
                ok = setm(e, s, &idx, eka + rem, px0, py0, pz0);
            }
        } else {
            let u0 = k.c_light;
            for q in [o0, o1] {
                s.vx[q] = -0.5 * nx * u0;
                s.vy[q] = -0.5 * ny * u0;
                s.vz[q] = -0.5 * nz * u0;
            }
            s.vx[nb] = nx * u0;
            s.vy[nb] = ny * u0;
            s.vz[nb] = nz * u0;
            ok = setm(e, s, &idb, rem, px0 - pax, py0 - pay, pz0 - paz);
        }
    }
    if !ok {
        for t in 0..3 {
            let q = idx[t];
            s.vx[q] = sv[3 * t];
            s.vy[q] = sv[3 * t + 1];
            s.vz[q] = sv[3 * t + 2];
            s.hg[q] = ohg;
        }
        return false;
    }
    true
}

fn find(par: &mut [usize], mut i: usize) -> usize {
    while par[i] != i {
        par[i] = par[par[i]];
        i = par[i];
    }
    i
}

/// Cells over points (gx, gy) already wrapped into the box, and the 3x3
/// stencil walk of kernels (rx/ry 0 for an axis with one cell).
fn stencil<F: FnMut(usize)>(cl: &Cells, p: usize, mut f: F) {
    cl.for_each_near(p, &mut f);
}

#[allow(clippy::too_many_arguments)]
fn union_within(u: &[usize], s: &St, w: f64, h: f64, d: f64, r: f64, par: &mut [usize]) {
    let m = u.len();
    let ux: Vec<f64> = u.iter().map(|&i| pymod(s.x[i], w)).collect();
    let uy: Vec<f64> = u.iter().map(|&i| pymod(s.y[i], h)).collect();
    let mut cl = Cells::default();
    cl.build(&ux, &uy, w, h, r);
    let r2 = r * r;
    for p in 0..m {
        let mut near = Vec::new();
        stencil(&cl, p, |p2| near.push(p2));
        for p2 in near {
            if p2 <= p {
                continue;
            }
            let dx = wrap(s.x[u[p2]] - s.x[u[p]], w);
            let dy = wrap(s.y[u[p2]] - s.y[u[p]], h);
            let dz = wrapz(s.z[u[p2]] - s.z[u[p]], d);
            if dx * dx + dy * dy + dz * dz < r2 {
                let r1 = find(par, p);
                let rr = find(par, p2);
                if r1 != rr {
                    par[r1] = rr;
                }
            }
        }
    }
}

fn cluster_grid(gcx: &[f64], gcy: &[f64], sel: &[usize], w: f64, h: f64, r: f64) -> Cells {
    let gx: Vec<f64> = sel.iter().map(|&l| pymod(gcx[l], w)).collect();
    let gy: Vec<f64> = sel.iter().map(|&l| pymod(gcy[l], h)).collect();
    let mut cl = Cells::default();
    cl.build(&gx, &gy, w, h, r);
    cl
}

#[allow(clippy::too_many_arguments)]
fn count_near(g: [&[f64]; 3], sel: &[usize], w: f64, h: f64, d: f64, r: f64, ncol: &mut [f64]) {
    if sel.is_empty() {
        return;
    }
    let [gcx, gcy, gcz] = g;
    let cl = cluster_grid(gcx, gcy, sel, w, h, r);
    let r2 = r * r;
    for t in 0..sel.len() {
        let l = sel[t];
        cl.for_each_near(t, |q| {
            let l3 = sel[q];
            if l3 == l {
                return;
            }
            let ddx = wrap(gcx[l3] - gcx[l], w);
            let ddy = wrap(gcy[l3] - gcy[l], h);
            let ddz = wrapz(gcz[l3] - gcz[l], d);
            if ddx * ddx + ddy * ddy + ddz * ddz < r2 {
                ncol[l] += 1.0;
            }
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn nearest_anticolor(g: [&[f64]; 3], nx: &[f64], ny: &[f64], sel: &[usize], w: f64, h: f64, d: f64, r: f64, part: &mut [i64]) {
    let m = sel.len();
    if m == 0 {
        return;
    }
    let [gcx, gcy, gcz] = g;
    let cl = cluster_grid(gcx, gcy, sel, w, h, r);
    let (ncx, ncy) = (cl.ncx as i64, cl.ncy as i64);
    let cmin = (w / ncx as f64).min(h / ncy as f64);
    for t in 0..m {
        let l = sel[t];
        let k0 = cl.cid[t] as i64;
        let cx0 = k0 % ncx;
        let cy0 = k0 / ncx;
        let mut best = 1e18;
        let mut bl: i64 = -1;
        let mut rr: i64 = 0;
        let test = |l2: usize, best: &mut f64, bl: &mut i64| {
            if l2 == l || nx[l] * nx[l2] + ny[l] * ny[l2] > -0.05 {
                return;
            }
            let dx = wrap(gcx[l2] - gcx[l], w);
            let dy = wrap(gcy[l2] - gcy[l], h);
            let dz = wrapz(gcz[l2] - gcz[l], d);
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 < *best || (d2 == *best && (l2 as i64) < *bl) {
                *best = d2;
                *bl = l2 as i64;
            }
        };
        loop {
            if 2 * rr + 1 > ncx || 2 * rr + 1 > ncy {
                for &l2 in sel {
                    test(l2, &mut best, &mut bl);
                }
                break;
            }
            for oyc in -rr..=rr {
                let cyy = (cy0 + oyc).rem_euclid(ncy);
                for oxc in -rr..=rr {
                    if oxc.abs() != rr && oyc.abs() != rr {
                        continue;
                    }
                    let kk = (cyy * ncx + (cx0 + oxc).rem_euclid(ncx)) as usize;
                    for qq in cl.start[kk]..cl.start[kk + 1] {
                        test(sel[cl.lst[qq]], &mut best, &mut bl);
                    }
                }
            }
            let rc = rr as f64 * cmin;
            if bl >= 0 && best < rc * rc {
                break;
            }
            rr += 1;
        }
        part[l] = bl;
    }
}

/// hadron_kernel sections E-F. `hm`, `nh` from sections A-C; hc, uidc are the
/// hadron and particle id counters.
#[allow(clippy::too_many_arguments)]
pub fn hadron_ef(e: &Env, s: &mut St, rng: &mut NumbaRng, fx: &mut Fx, hc: &mut i64, uidc: &mut i64, hm: &[[i64; 3]], nh: usize, dt: f64) -> EfOut {
    hadron_ef_keep(e, s, rng, fx, hc, uidc, hm, nh, dt, &std::collections::HashSet::new())
}

/// hadron_ef with `keep`: quark uids of hadrons the string breaking leaves
/// alone (meson levels made as such, which decay by their own channels).
#[allow(clippy::too_many_arguments)]
pub fn hadron_ef_keep(e: &Env, s: &mut St, rng: &mut NumbaRng, fx: &mut Fx, hc: &mut i64, uidc: &mut i64, hm: &[[i64; 3]],
                      nh: usize, dt: f64, keep: &std::collections::HashSet<i64>) -> EfOut {
    let k = C::new(e);
    let n = s.n;
    let (ww, hh, dd) = (e.w(), e.h(), e.d());
    let sig = e.p(e.k.sigmas);
    let t_bath = e.p(k.temp).max(1e-3);
    let flav = e.p(k.flavor) > 0.5;
    let mut eo = [0.0f64; 2];
    let cap = s.x.len();

    // ---- E. strings on leftover color ----
    let u: Vec<usize> = (0..n).filter(|&i| s.hg[i] < 0).collect();
    let nfree = u.len();
    let mut wv = n;
    let mut nvac = 0usize;
    if nfree >= 1 && sig > 0.0 {
        let mut par: Vec<usize> = (0..nfree).collect();
        union_within(&u, s, ww, hh, dd, k.r_form, &mut par);
        let mut lab = vec![0usize; nfree];
        let mut root = vec![-1i64; nfree];
        let mut fst: Vec<usize> = Vec::new();
        for p in 0..nfree {
            let r = find(&mut par, p);
            if root[r] < 0 {
                root[r] = fst.len() as i64;
                fst.push(u[p]);
            }
            lab[p] = root[r] as usize;
        }
        let ncl = fst.len();
        let (mut nx, mut ny) = (vec![0.0; ncl], vec![0.0; ncl]);
        let (mut sx, mut sy, mut sz, mut msz) = (vec![0.0; ncl], vec![0.0; ncl], vec![0.0; ncl], vec![0.0; ncl]);
        for p in 0..nfree {
            let i = u[p];
            let l = lab[p];
            let sg = if s.a[i] != 0 { -1.0 } else { 1.0 };
            nx[l] += sg * e.k.cvx[s.c[i] as usize];
            ny[l] += sg * e.k.cvy[s.c[i] as usize];
            sx[l] += wrap(s.x[i] - s.x[fst[l]], ww);
            sy[l] += wrap(s.y[i] - s.y[fst[l]], hh);
            sz[l] += wrapz(s.z[i] - s.z[fst[l]], dd);
            msz[l] += 1.0;
        }
        let gcx: Vec<f64> = (0..ncl).map(|l| s.x[fst[l]] + sx[l] / msz[l]).collect();
        let gcy: Vec<f64> = (0..ncl).map(|l| s.y[fst[l]] + sy[l] / msz[l]).collect();
        let gcz: Vec<f64> = (0..ncl).map(|l| s.z[fst[l]] + sz[l] / msz[l]).collect();
        let g3 = [&gcx[..], &gcy[..], &gcz[..]];
        let csel: Vec<usize> = (0..ncl).filter(|&l| nx[l] * nx[l] + ny[l] * ny[l] >= 0.01).collect();
        let inv_t2 = (k.m_deb * t_bath / k.hbarc).powi(2);
        let rdeb = k.r_deb;
        let vol = if dd > 0.0 {
            if dd < 2.0 * rdeb {
                std::f64::consts::PI * rdeb * rdeb * (2.0 * rdeb).min(dd)
            } else {
                4.0 / 3.0 * std::f64::consts::PI * rdeb.powi(3)
            }
        } else {
            std::f64::consts::PI * rdeb * rdeb
        };
        let mut ncol = vec![0.0; ncl];
        count_near(g3, &csel, ww, hh, dd, rdeb, &mut ncol);
        let (mut fxc, mut fyc, mut fzc) = (vec![0.0; ncl], vec![0.0; ncl], vec![0.0; ncl]);
        let mut part = vec![-1i64; ncl];
        nearest_anticolor(g3, &nx, &ny, &csel, ww, hh, dd, rdeb, &mut part);
        let mut lam = vec![k.lam_vac; ncl];
        let mut nstr = 0usize;
        for l in 0..ncl {
            let l2 = part[l];
            if l2 < 0 || (part[l2 as usize] == l as i64 && (l2 as usize) < l) {
                continue;
            }
            let l2 = l2 as usize;
            let dx = wrap(gcx[l2] - gcx[l], ww);
            let dy = wrap(gcy[l2] - gcy[l], hh);
            let dz = wrapz(gcz[l2] - gcz[l], dd);
            let d = (dx * dx + dy * dy + dz * dz).sqrt() + 1e-9;
            let own = if d < rdeb { 1.0 } else { 0.0 };
            let rho = 0.5 * ((ncol[l] - own).max(0.0) + (ncol[l2] - own).max(0.0)) / vol;
            let mut inv_r2 = 0.0;
            if rho > 0.0 {
                let sp_ = if dd > 0.0 { rho.powf(-1.0 / 3.0) } else { rho.powf(-0.5) };
                inv_r2 = 1.0 / (k.a_deb * k.a_deb * sp_ * sp_);
            }
            let inv2 = inv_t2 + inv_r2;
            let lm = if inv2 > 1.0 / (k.lam_vac * k.lam_vac) { 1.0 / inv2.sqrt() } else { k.lam_vac };
            lam[l] = lm;
            if part[l2] == l as i64 {
                lam[l2] = lm;
            }
            let cf = -(nx[l] * nx[l2] + ny[l] * ny[l2]);
            let exd = (-d / lm).exp();
            let f = sig * cf * exd / d;
            eo[0] += if lm < k.lam_vac { sig * cf * lm * (1.0 - exd) } else { sig * cf * d };
            eo[1] += lm.min(1.0e4);
            nstr += 1;
            fxc[l] += f * dx;
            fyc[l] += f * dy;
            fzc[l] += f * dz;
            fxc[l2] -= f * dx;
            fyc[l2] -= f * dy;
            fzc[l2] -= f * dz;
        }
        if nstr > 0 {
            eo[1] /= nstr as f64;
        }
        for p in 0..nfree {
            let (i, l) = (u[p], lab[p]);
            s.vx[i] += fxc[l] / msz[l] * dt;
            s.vy[i] += fyc[l] / msz[l] * dt;
            s.vz[i] += fzc[l] / msz[l] * dt;
        }
        // vacuum pairs on loose-color strings
        let pv_rate = e.p(k.vacrate) * dt;
        let maxn_v = (e.p(k.maxn) as i64).min(cap as i64);
        let lbv = e.p(k.rbreak).max(1.0);
        if pv_rate > 0.0 {
            let c2 = k.c_light * k.c_light;
            let ecost = k.m_pi0 / k.e0_mev;
            for l in 0..ncl {
                if wv as i64 + 2 > maxn_v {
                    break;
                }
                if nx[l] * nx[l] + ny[l] * ny[l] < 0.01 {
                    continue;
                }
                let (mut kx, mut ax) = (-1i64, 0i64);
                for kk in 0..3 {
                    for an in 0..2 {
                        let sg = if an == 1 { -1.0 } else { 1.0 };
                        let ex1 = nx[l] + sg * e.k.cvx[kk];
                        let ey1 = ny[l] + sg * e.k.cvy[kk];
                        if ex1 * ex1 + ey1 * ey1 < 0.01 {
                            kx = kk as i64;
                            ax = an;
                        }
                    }
                }
                if kx < 0 {
                    continue;
                }
                let l2 = part[l];
                let lone = fst[l];
                let mut surplus = 0.0;
                let (pxx, pxy, pxz, pyx, pyy, pyz, vxx, vxy, vxz);
                if l2 >= 0 {
                    let l2 = l2 as usize;
                    let dx = wrap(gcx[l2] - gcx[l], ww);
                    let dy = wrap(gcy[l2] - gcy[l], hh);
                    let dz = wrapz(gcz[l2] - gcz[l], dd);
                    let d = (dx * dx + dy * dy + dz * dz).sqrt();
                    if d <= lbv + k.d_y || msz[l] > 2.5 {
                        continue;
                    }
                    if rng.random() >= pv_rate * (d - lbv) / lbv {
                        continue;
                    }
                    let cf = -(nx[l] * nx[l2] + ny[l] * ny[l2]);
                    let lm = lam[l];
                    let freed = if lm < k.lam_vac {
                        sig * cf * lm * ((-(d - k.d_y) / lm).exp() - (-d / lm).exp())
                    } else {
                        sig * cf * k.d_y
                    };
                    let mh = (if msz[l] < 1.5 { k.m_pi0 } else { k.m_proton }) / k.e0_mev;
                    let cost = mh - (msz[l] - 1.0) * k.mq_e0;
                    if freed < cost {
                        continue;
                    }
                    surplus = freed - cost;
                    let (ux_, uy_, uz_) = (dx / d, dy / d, dz / d);
                    pxx = gcx[l] + 3.0 * ux_;
                    pxy = gcy[l] + 3.0 * uy_;
                    pxz = gcz[l] + 3.0 * uz_;
                    pyx = gcx[l] + k.d_y * ux_;
                    pyy = gcy[l] + k.d_y * uy_;
                    pyz = gcz[l] + k.d_y * uz_;
                    vxx = 0.0;
                    vxy = 0.0;
                    vxz = 0.0;
                } else {
                    if msz[l] > 1.5 {
                        continue;
                    }
                    let uu2 = s.vx[lone] * s.vx[lone] + s.vy[lone] * s.vy[lone] + s.vz[lone] * s.vz[lone];
                    let g0 = (1.0 + uu2 / c2).sqrt();
                    let ke = c2 * (g0 - 1.0);
                    let v = uu2.sqrt() / g0;
                    if ke < ecost || rng.random() >= pv_rate * v / k.c_light {
                        continue;
                    }
                    let g1 = g0 - ecost / c2;
                    let um = uu2.sqrt();
                    let un = k.c_light * (g1 * g1 - 1.0).max(0.0).sqrt();
                    let (ux_, uy_, uz_) = (s.vx[lone] / um, s.vy[lone] / um, s.vz[lone] / um);
                    s.vx[lone] = 0.5 * un * ux_;
                    s.vy[lone] = 0.5 * un * uy_;
                    s.vz[lone] = 0.5 * un * uz_;
                    vxx = s.vx[lone];
                    vxy = s.vy[lone];
                    vxz = s.vz[lone];
                    pxx = s.x[lone] - 3.0 * uy_;
                    pxy = s.y[lone] + 3.0 * ux_;
                    pxz = s.z[lone];
                    pyx = s.x[lone] - 15.0 * ux_;
                    pyy = s.y[lone] - 15.0 * uy_;
                    pyz = s.z[lone] - 15.0 * uz_;
                }
                let fnew = if flav { if rng.random() < 0.5 { 1 } else { 0 } } else { 0 };
                for t in 0..2 {
                    let j = wv + t;
                    let xx = pymod(if t == 0 { pxx } else { pyx }, ww);
                    let yy = pymod(if t == 0 { pxy } else { pyy }, hh);
                    s.x[j] = if xx >= ww { xx - ww } else { xx };
                    s.y[j] = if yy >= hh { yy - hh } else { yy };
                    s.z[j] = modz(if t == 0 { pxz } else { pyz }, dd);
                    s.c[j] = kx;
                    s.a[j] = if t == 0 { ax } else { 1 - ax };
                    s.fl[j] = fnew;
                    s.vx[j] = if t == 0 { vxx } else { 0.0 };
                    s.vy[j] = if t == 0 { vxy } else { 0.0 };
                    s.vz[j] = if t == 0 { vxz } else { 0.0 };
                    s.sp[j] = if t == 0 { -s.sp[lone] } else if rng.random() < 0.5 { 1 } else { -1 };
                    s.age[j] = 0.0;
                    s.hg[j] = -1;
                    s.uid[j] = *uidc;
                    *uidc += 1;
                }
                wv += 2;
                nvac += 1;
                if surplus > 0.0 {
                    let mut gidx: Vec<usize> = Vec::with_capacity(4);
                    for p in 0..nfree {
                        if lab[p] == l && gidx.len() < 2 {
                            gidx.push(u[p]);
                        }
                    }
                    gidx.push(wv - 2);
                    gidx.push(wv - 1);
                    give_energy(rng, &gidx, s.vx, s.vy, s.vz, surplus, dd);
                }
                let fv = fx.n as usize;
                if fv < fx.x.len() {
                    let (px, py) = (s.x[wv - 2], s.y[wv - 2]);
                    fx.n = fx.push(fv, px, py, kx, k.fx_pair) as i64;
                }
            }
        }
        // neutral clusters that are not hadrons yet: pull members together
        let (mut mux, mut muy, mut muz) = (vec![0.0; ncl], vec![0.0; ncl], vec![0.0; ncl]);
        let (mut ex_, mut ey_, mut ez_) = (vec![0.0; nfree], vec![0.0; nfree], vec![0.0; nfree]);
        for p in 0..nfree {
            let l = lab[p];
            if msz[l] < 2.0 || nx[l] * nx[l] + ny[l] * ny[l] >= 0.01 {
                continue;
            }
            let i = u[p];
            let dx = wrap(gcx[l] - s.x[i], ww);
            let dy = wrap(gcy[l] - s.y[i], hh);
            let dz = wrapz(gcz[l] - s.z[i], dd);
            let d = (dx * dx + dy * dy + dz * dz).sqrt();
            if d > 1e-9 {
                ex_[p] = dx / d;
                ey_[p] = dy / d;
                ez_[p] = dz / d;
                mux[l] += ex_[p] / msz[l];
                muy[l] += ey_[p] / msz[l];
                muz[l] += ez_[p] / msz[l];
            }
        }
        for p in 0..nfree {
            let l = lab[p];
            if ex_[p] != 0.0 || ey_[p] != 0.0 || ez_[p] != 0.0 {
                let i = u[p];
                s.vx[i] += sig * (ex_[p] - mux[l]) * dt;
                s.vy[i] += sig * (ey_[p] - muy[l]) * dt;
                s.vz[i] += sig * (ez_[p] - muz[l]) * dt;
            }
        }
    }

    // ---- F. string breaking ----
    let mut nbrk = nvac;
    let p_pair = e.p(k.vacrate) * dt;
    let lb = e.p(k.rbreak);
    let maxn = ((e.p(k.maxn) as i64).min(cap as i64)).max(0) as usize;
    let mut w = wv;
    let mut f_n = fx.n as usize;
    let pc = k.mq_e0 / k.c_light;
    if p_pair > 0.0 && lb > 0.0 {
        for h in 0..nh {
            if w + 2 > maxn {
                break;
            }
            let (m0, m1, m2) = (hm[h][0], hm[h][1], hm[h][2]);
            let (m0u, m1u) = (m0 as usize, m1 as usize);
            if m2 < 0 && keep.contains(&s.uid[m0u]) {
                continue;
            }
            let (l_, ex);
            if m2 < 0 {
                ex = m0u;
                let dx = wrap(s.x[m1u] - s.x[m0u], ww);
                let dy = wrap(s.y[m1u] - s.y[m0u], hh);
                let dz = wrapz(s.z[m1u] - s.z[m0u], dd);
                l_ = (dx * dx + dy * dy + dz * dz).sqrt();
            } else {
                let m2u = m2 as usize;
                let x1 = wrap(s.x[m1u] - s.x[m0u], ww);
                let y1 = wrap(s.y[m1u] - s.y[m0u], hh);
                let z1 = wrapz(s.z[m1u] - s.z[m0u], dd);
                let x2 = wrap(s.x[m2u] - s.x[m0u], ww);
                let y2 = wrap(s.y[m2u] - s.y[m0u], hh);
                let z2 = wrapz(s.z[m2u] - s.z[m0u], dd);
                let gxx = (x1 + x2) / 3.0;
                let gyy = (y1 + y2) / 3.0;
                let gzz = (z1 + z2) / 3.0;
                let mut ll_best = -1.0;
                let mut exb = m0u;
                for t in 0..3 {
                    let lx = (if t == 0 { 0.0 } else if t == 1 { x1 } else { x2 }) - gxx;
                    let ly = (if t == 0 { 0.0 } else if t == 1 { y1 } else { y2 }) - gyy;
                    let lz = (if t == 0 { 0.0 } else if t == 1 { z1 } else { z2 }) - gzz;
                    let ll = (lx * lx + ly * ly + lz * lz).sqrt();
                    if ll > ll_best {
                        ll_best = ll;
                        exb = hm[h][t] as usize;
                    }
                }
                l_ = ll_best;
                ex = exb;
            }
            let mut lr = l_;
            let mut gam_h = 1.0;
            let mut mh_ = 0.0;
            let mut mh2_ok = false;
            let mut umax2: f64 = 0.0;
            for m in [m0, m1, m2] {
                if m >= 0 {
                    let m = m as usize;
                    umax2 = umax2.max(s.vx[m] * s.vx[m] + s.vy[m] * s.vy[m] + s.vz[m] * s.vz[m]);
                }
            }
            if umax2 > 4.0 && sig > 0.0 {
                let eh = hadron_energy(e, s, [m0, m1, m2]);
                let idq: Vec<usize> = if m2 >= 0 { vec![m0u, m1u, m2 as usize] } else { vec![m0u, m1u] };
                let (ekh, pxh, pyh, pzh) = ms(e, s, &idq);
                let eh_t = eh + ekh;
                let mh2 = eh_t * eh_t - pc * pc * (pxh * pxh + pyh * pyh + pzh * pzh);
                if mh2 > eh * eh {
                    let mh = mh2.sqrt();
                    mh_ = mh;
                    mh2_ok = l_ + (mh - eh) / sig <= lb;
                    gam_h = eh_t / mh;
                    lr = l_.max((gam_h * l_).min(l_ + (mh - eh) / sig));
                }
            }
            let mut fin = false;
            if lr > lb {
                if rng.random() >= p_pair * (lr - lb) / lb / gam_h {
                    continue;
                }
            } else if mh2_ok {
                if mh_ - smass(e, s, [m0, m1, m2]) < k.exc_fin / k.e0_mev {
                    continue;
                }
                if rng.random() >= p_pair / gam_h {
                    continue;
                }
                fin = true;
            } else {
                continue;
            }
            let nnew;
            if m2 < 0 {
                let dq = w + 4 <= maxn && rng.random() < k.p_qq;
                nnew = if dq { 4 } else { 2 };
                if !lund_split_meson(e, &k, s, rng, m0u, m1u, w, fin, dq, *hc) {
                    continue;
                }
            } else {
                let o0 = if ex != m0u { m0u } else { m1u };
                let o1 = if ex != m2 as usize { m2 as usize } else { m1u };
                if !lund_split_leg(e, &k, s, rng, ex, o0, o1, w, fin, flav, *hc) {
                    continue;
                }
                nnew = 2;
            }
            for nn_ in w..w + nnew {
                s.uid[nn_] = *uidc;
                *uidc += 1;
                s.age[nn_] = 0.0;
            }
            *hc += 2;
            let (px, py, cw) = (0.5 * (s.x[w] + s.x[w + 1]), 0.5 * (s.y[w] + s.y[w + 1]), s.c[w]);
            f_n = fx.push(f_n, px, py, cw, k.fx_pair);
            w += nnew;
            nbrk += 1;
        }
    }
    fx.n = f_n as i64;
    EfOut { n: w, nbrk, nvac, eo }
}

/// kernels.lund_split_meson (Collider.finish_breaks): an area-law break of
/// meson m0, m1; new particles from slot w.
#[allow(clippy::too_many_arguments)]
pub fn split_meson(e: &Env, s: &mut St, rng: &mut NumbaRng, m0: usize, m1: usize, w: usize, final_: bool, dq: bool, hc: i64) -> bool {
    let k = C::new(e);
    lund_split_meson(e, &k, s, rng, m0, m1, w, final_, dq, hc)
}

/// kernels.lund_split_leg: a break of the baryon leg of quark ex.
#[allow(clippy::too_many_arguments)]
pub fn split_leg(e: &Env, s: &mut St, rng: &mut NumbaRng, ex: usize, o0: usize, o1: usize, w: usize, final_: bool, flav: bool, hc: i64) -> bool {
    let k = C::new(e);
    lund_split_leg(e, &k, s, rng, ex, o0, o1, w, final_, flav, hc)
}

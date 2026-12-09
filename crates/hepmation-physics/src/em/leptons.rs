//! kernels.lepton_kernel: electrons, positrons, muons, taus and neutrinos.
//! Charged leptons feel the softened Coulomb force of every quark and of each
//! other (equal and opposite on the quarks) plus a zero-point repulsion from
//! quarks, a drag gammaE with matching thermal kicks, Compton scattering of
//! photons, e+ e- annihilation (positronium in the string-flip model) and,
//! without string-flip hadrons, muon decay. Neutrinos fly straight and leave
//! at the box edge.

use crate::cells::Cells;
use crate::pymath::{modz, pymod, wrap, wrapz};
use crate::strong::env::{Env, St};
use crate::strong::events::{boost_dir, emit_photon_pair, emit_photon_pair_rel, Ph};
use crate::strong::numba_rng::NumbaRng;
use crate::strong::strings::{rand_dir, Fx};
use std::f64::consts::PI;

/// The lepton arrays (kernels lx .. lk, ln).
pub struct Lep<'a> {
    pub x: &'a mut [f64],
    pub y: &'a mut [f64],
    pub z: &'a mut [f64],
    pub vx: &'a mut [f64],
    pub vy: &'a mut [f64],
    pub vz: &'a mut [f64],
    pub k: &'a mut [i64],
    pub n: i64,
}

const LE_EM: i64 = 0;
const LE_EP: i64 = 1;
const LE_NU: i64 = 2;
const LE_NUB: i64 = 3;
const LE_MUM: i64 = 4;
const LE_MUP: i64 = 5;
const LE_NUM: i64 = 6;
const LE_NUMB: i64 = 7;
const LE_TAUM: i64 = 8;
const LE_TAUP: i64 = 9;

struct C {
    r_em: f64,
    eps_em: f64,
    ecore: f64,
    ps_rate: f64,
    r_ps: f64,
    ortho: f64,
    c_light: f64,
    c_nu: f64,
    r_gam: f64,
    m_mu: f64,
    m_tau: f64,
    fx_gam_abs: i64,
}

fn coulomb(k: &C, r2: f64, qq: f64, ke: f64) -> f64 {
    let r = r2.sqrt();
    let t0 = 0.75 * k.r_em;
    let tp = if r < t0 { 1.0 } else { ((k.r_em - r) / (k.r_em - t0)).max(0.0) };
    let e2 = k.eps_em * k.eps_em;
    ke * qq * tp / ((r2 + e2) * (r2 + e2).sqrt())
}

#[allow(clippy::too_many_arguments)]
fn lq_force(k: &C, qf3: &[f64], dx: f64, dy: f64, dz: f64, qlp: f64, mlp: f64, aj: i64, flj: i64, ke: f64, me: f64) -> f64 {
    let r2 = dx * dx + dy * dy + dz * dz;
    if r2 >= k.r_em * k.r_em {
        return 0.0;
    }
    let mut f = 0.0;
    if ke > 0.0 {
        let mut qq = qf3[flj as usize] / 3.0;
        if aj != 0 {
            qq = -qq;
        }
        f = coulomb(k, r2, qlp * qq, ke);
    }
    let dd = r2 + 4.0;
    f + 2.0 * (k.ecore / 3.0) * (me / mlp) / (dd * dd)
}

#[allow(clippy::too_many_arguments)]
fn ll_force(k: &C, dx: f64, dy: f64, dz: f64, q1: f64, q2: f64, m1: f64, m2: f64, ke: f64, me: f64, sfm: bool) -> f64 {
    let r2 = dx * dx + dy * dy + dz * dz;
    if r2 >= k.r_em * k.r_em {
        return 0.0;
    }
    let mut f = coulomb(k, r2, q1 * q2, ke);
    if sfm && q1 * q2 < 0.0 {
        let dd = r2 + 4.0;
        f += 2.0 * (k.ecore * me * (1.0 / m1 + 1.0 / m2)) / (dd * dd);
    }
    f
}

fn boost_g(px: f64, py: f64, pz: f64, e: f64, bx: f64, by: f64, bz: f64, g: f64) -> (f64, f64, f64, f64) {
    let b2 = bx * bx + by * by + bz * bz;
    if b2 < 1e-30 {
        return (px, py, pz, e);
    }
    let bp = bx * px + by * py + bz * pz;
    let kk = (g - 1.0) * bp / b2 + g * e;
    (px + kk * bx, py + kk * by, pz + kk * bz, g * (e + bp))
}

fn boost(px: f64, py: f64, pz: f64, e: f64, bx: f64, by: f64, bz: f64) -> (f64, f64, f64, f64) {
    let b2 = bx * bx + by * by + bz * bz;
    if b2 < 1e-14 {
        return (px, py, pz, e);
    }
    let g = 1.0 / (1.0 - b2.min(0.999999)).sqrt();
    let bp = bx * px + by * py + bz * pz;
    let kk = (g - 1.0) * bp / b2 + g * e;
    (px + kk * bx, py + kk * by, pz + kk * bz, g * (e + bp))
}

/// kernels.compton: Klein-Nishina scattering off a free charged lepton.
#[allow(clippy::too_many_arguments)]
fn compton(rng: &mut NumbaRng, c: f64, kx: f64, ky: f64, kz: f64, ux: f64, uy: f64, uz: f64, m: f64, d: f64) -> [f64; 6] {
    let mc = m * c;
    let (px, py, pz) = (m * ux, m * uy, m * uz);
    let ee = (mc * mc + px * px + py * py + pz * pz).sqrt();
    let g = ee / mc;
    let (bx, by, bz) = (px / ee, py / ee, pz / ee);
    let kk = (kx * kx + ky * ky + kz * kz).sqrt();
    if kk <= 0.0 {
        return [kx, ky, kz, ux, uy, uz];
    }
    let (qx, qy, qz, w) = boost_g(kx, ky, kz, kk, -bx, -by, -bz, g);
    let (nx, ny, nz) = (qx / w, qy / w, qz / w);
    let eps = w / mc;
    let mut ct = 1.0;
    for _ in 0..200 {
        let t = 2.0 * rng.random() - 1.0;
        let r = 1.0 / (1.0 + eps * (1.0 - t));
        if 2.0 * rng.random() < r * r * (r + 1.0 / r - (1.0 - t * t)) {
            ct = t;
            break;
        }
    }
    let st = (1.0 - ct * ct).max(0.0).sqrt();
    let (dx, dy, dz);
    if d <= 0.0 {
        let s = if rng.random() < 0.5 { st } else { -st };
        dx = ct * nx - s * ny;
        dy = s * nx + ct * ny;
        dz = 0.0;
    } else {
        let (mut ax, mut ay, mut az) = if nx.abs() < 0.9 { (0.0, -nz, ny) } else { (nz, 0.0, -nx) };
        let an = (ax * ax + ay * ay + az * az).sqrt();
        ax /= an;
        ay /= an;
        az /= an;
        let bx2 = ny * az - nz * ay;
        let by2 = nz * ax - nx * az;
        let bz2 = nx * ay - ny * ax;
        let ph = 2.0 * PI * rng.random();
        let (cp, sp) = (ph.cos(), ph.sin());
        dx = ct * nx + st * (cp * ax + sp * bx2);
        dy = ct * ny + st * (cp * ay + sp * by2);
        dz = ct * nz + st * (cp * az + sp * bz2);
    }
    let w2 = w / (1.0 + eps * (1.0 - ct));
    let rx = w * nx - w2 * dx;
    let ry = w * ny - w2 * dy;
    let rz = w * nz - w2 * dz;
    let re = mc + w - w2;
    let (k2x, k2y, mut k2z, _) = boost_g(w2 * dx, w2 * dy, w2 * dz, w2, bx, by, bz, g);
    let (lx2, ly2, mut lz2, _) = boost_g(rx, ry, rz, re, bx, by, bz, g);
    if d <= 0.0 {
        k2z = 0.0;
        lz2 = 0.0;
    }
    [k2x, k2y, k2z, lx2 / m, ly2 / m, lz2 / m]
}

fn near_opposite(rng: &mut NumbaRng, ex: f64, ey: f64, ez: f64, ang: f64, d: f64) -> (f64, f64, f64) {
    if d <= 0.0 {
        let a2 = ang + PI + (rng.random() - 0.5) * 2.0;
        return (a2.cos(), a2.sin(), 0.0);
    }
    let (tx, ty, tz) = rand_dir(rng, d);
    let vx_ = -ex + 0.5 * tx;
    let vy_ = -ey + 0.5 * ty;
    let vz_ = -ez + 0.5 * tz;
    let vn = (vx_ * vx_ + vy_ * vy_ + vz_ * vz_).sqrt() + 1e-12;
    (vx_ / vn, vy_ / vn, vz_ / vn)
}

/// kernels.emit_photons3_rel: ortho-positronium's three photons.
#[allow(clippy::too_many_arguments)]
pub fn emit_photons3_rel(ph: &mut Ph, rng: &mut NumbaRng, c: f64, x0: f64, y0: f64, z0: f64, px: f64, py: f64, pz: f64, mut en: f64, w: f64, h: f64, d: f64) {
    let cap = ph.x.len() as i64;
    let pm = (px * px + py * py + pz * pz).sqrt();
    if en < pm * c * 1.000001 {
        en = pm * c * 1.000001 + 1e-9;
    }
    let m = (en * en - pm * pm * c * c).sqrt();
    let (bx, by, bz) = (px * c / en, py * c / en, pz * c / en);
    let b = (bx * bx + by * by + bz * bz).sqrt();
    let g = en / m;
    let (mut e1, mut e2, mut e3) = (0.0, 0.0, 0.0);
    for _ in 0..50 {
        let r1 = rng.random();
        let r2 = rng.random();
        e1 = 0.5 * m * r1;
        e2 = 0.5 * m * r2;
        e3 = m - e1 - e2;
        if e3 < 0.5 * m && e1 > 0.0 && e2 > 0.0 {
            break;
        }
    }
    let (k1, k2, k3) = (e1 / c, e2 / c, e3 / c);
    let cth = ((k3 * k3 - k1 * k1 - k2 * k2) / (2.0 * k1 * k2 + 1e-12)).max(-1.0).min(1.0);
    let th = cth.acos();
    let a0 = 2.0 * PI * rng.random();
    let (mut e1x, mut e1y, mut e1z, mut e2x, mut e2y, mut e2z) = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0);
    if d > 0.0 {
        let r = rand_dir(rng, d);
        e1x = r.0;
        e1y = r.1;
        e1z = r.2;
        let (mut tx, mut ty, mut tz) = rand_dir(rng, d);
        let dd = tx * e1x + ty * e1y + tz * e1z;
        tx -= dd * e1x;
        ty -= dd * e1y;
        tz -= dd * e1z;
        let tn = (tx * tx + ty * ty + tz * tz).sqrt() + 1e-12;
        e2x = tx / tn;
        e2y = ty / tn;
        e2z = tz / tn;
    }
    let mut qa = [0.0; 3];
    let mut qb = [0.0; 3];
    qa[0] = k1 * a0.cos();
    qb[0] = k1 * a0.sin();
    qa[1] = k2 * (a0 + th).cos();
    qb[1] = k2 * (a0 + th).sin();
    qa[2] = -qa[0] - qa[1];
    qb[2] = -qb[0] - qb[1];
    for j in 0..3 {
        if ph.n >= cap {
            break;
        }
        let ox = qa[j] * e1x + qb[j] * e2x;
        let oy = qa[j] * e1y + qb[j] * e2y;
        let oz = qa[j] * e1z + qb[j] * e2z;
        let kk = (qa[j] * qa[j] + qb[j] * qb[j]).sqrt();
        let ux = ox / (kk + 1e-12);
        let uy = oy / (kk + 1e-12);
        let uz = oz / (kk + 1e-12);
        let (ox, oy, oz) = boost_dir(ox, oy, oz, kk, bx, by, bz, b, g);
        let p = ph.n as usize;
        ph.x[p] = pymod(x0 + 2.0 * ux, w);
        ph.y[p] = pymod(y0 + 2.0 * uy, h);
        ph.z[p] = modz(z0 + 2.0 * uz, d);
        ph.px[p] = ox;
        ph.py[p] = oy;
        ph.pz[p] = oz;
        ph.t[p] = 0.0;
        ph.n += 1;
    }
}

/// kernels.lepton_kernel. out (at least 4, kernels' lout) <- [neutrinos
/// left, e+e- annihilations, photons scattered, muon decays, escaped by kind...].
pub fn lepton_step(e: &Env, s: &mut St, rng: &mut NumbaRng, l: &mut Lep, ph: &mut Ph, fx: &mut Fx, out: &mut [i64], dt: f64) {
    let cs = &e.k.all;
    let (ww, hh, dd) = (e.w(), e.h(), e.d());
    let n = s.n;
    out[0] = 0;
    out[1] = 0;
    out[2] = 0;
    let m = l.n as usize;
    if m == 0 {
        return;
    }
    let k = C {
        r_em: cs.get("R_EM"),
        eps_em: cs.get("EPS_EM"),
        ecore: cs.get("ECORE"),
        ps_rate: cs.get("PS_RATE"),
        r_ps: cs.get("R_PS"),
        ortho: cs.get("ORTHO"),
        c_light: cs.get("C_LIGHT"),
        c_nu: cs.get("C_NU"),
        r_gam: cs.get("R_GAM"),
        m_mu: cs.get("M_MU"),
        m_tau: cs.get("M_TAU"),
        fx_gam_abs: cs.get("FX_GAM_ABS") as i64,
    };
    let qf3 = e.k.table("QF3");
    let lq = e.k.table("LEPTON_Q");
    let ke = e.p(cs.idx("KEM"));
    let me = e.p(cs.idx("MEL")).max(1e-3);
    let ge = e.p(cs.idx("GAMMAE"));
    let tb = e.p(cs.idx("TEMP")).max(0.0);
    let vmax = e.p(cs.idx("VMAX"));
    let sfm = e.p(cs.idx("STRINGS")) > 0.5;
    let (mut fxl, mut fyl, mut fzl) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
    let mut alive = vec![true; m];
    let mut ql = vec![0.0; m];
    let mut ml = vec![me; m];
    for p in 0..m {
        ql[p] = lq[l.k[p] as usize];
        if l.k[p] == LE_MUM || l.k[p] == LE_MUP {
            ml[p] = k.m_mu;
        } else if l.k[p] == LE_TAUM || l.k[p] == LE_TAUP {
            ml[p] = k.m_tau;
        }
    }
    // ---- forces (kernels.lepton_forces) ----
    let (mut dvx, mut dvy, mut dvz) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    if n > 0 {
        let mut qc = Cells::default();
        qc.build(&s.x[..n], &s.y[..n], ww, hh, k.r_em);
        let mut lc = Cells::default();
        lc.build(&l.x[..m], &l.y[..m], ww, hh, k.r_em);
        let (ncx, ncy) = (qc.ncx as i64, qc.ncy as i64);
        let rx: i64 = if ncx >= 3 { 1 } else { 0 };
        let ry: i64 = if ncy >= 3 { 1 } else { 0 };
        let cw = ww / ncx as f64;
        let ch = hh / ncy as f64;
        for p in 0..m {
            if ql[p] == 0.0 {
                continue;
            }
            let gx = ((l.x[p] / cw) as i64).min(ncx - 1);
            let gy = ((l.y[p] / ch) as i64).min(ncy - 1);
            let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
            for oyc in -ry..=ry {
                let cy = (gy + oyc).rem_euclid(ncy);
                for oxc in -rx..=rx {
                    let cx = (gx + oxc).rem_euclid(ncx);
                    let kk = (cy * ncx + cx) as usize;
                    for q in qc.start[kk]..qc.start[kk + 1] {
                        let j = qc.lst[q];
                        let dx = wrap(l.x[p] - s.x[j], ww);
                        let dy = wrap(l.y[p] - s.y[j], hh);
                        let dz = wrapz(l.z[p] - s.z[j], dd);
                        let f = lq_force(&k, qf3, dx, dy, dz, ql[p], ml[p], s.a[j], s.fl[j], ke, me);
                        sx += f * dx;
                        sy += f * dy;
                        sz += f * dz;
                    }
                }
            }
            fxl[p] = sx;
            fyl[p] = sy;
            fzl[p] = sz;
        }
        // the lepton grid has the quark grid's shape (same box, same rmin)
        for j in 0..n {
            let gx = ((s.x[j] / cw) as i64).min(ncx - 1);
            let gy = ((s.y[j] / ch) as i64).min(ncy - 1);
            let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
            for oyc in -ry..=ry {
                let cy = (gy + oyc).rem_euclid(ncy);
                for oxc in -rx..=rx {
                    let cx = (gx + oxc).rem_euclid(ncx);
                    let kk = (cy * ncx + cx) as usize;
                    for q in lc.start[kk]..lc.start[kk + 1] {
                        let p = lc.lst[q];
                        if ql[p] == 0.0 {
                            continue;
                        }
                        let dx = wrap(l.x[p] - s.x[j], ww);
                        let dy = wrap(l.y[p] - s.y[j], hh);
                        let dz = wrapz(l.z[p] - s.z[j], dd);
                        let f = lq_force(&k, qf3, dx, dy, dz, ql[p], ml[p], s.a[j], s.fl[j], ke, me);
                        sx -= f * dx;
                        sy -= f * dy;
                        sz -= f * dz;
                    }
                }
            }
            dvx[j] = sx;
            dvy[j] = sy;
            dvz[j] = sz;
        }
    }
    if ke > 0.0 {
        for p in 0..m {
            if ql[p] == 0.0 {
                continue;
            }
            let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
            for q in 0..m {
                if q == p || ql[q] == 0.0 {
                    continue;
                }
                let dx = wrap(l.x[p] - l.x[q], ww);
                let dy = wrap(l.y[p] - l.y[q], hh);
                let dz = wrapz(l.z[p] - l.z[q], dd);
                let f = ll_force(&k, dx, dy, dz, ql[p], ql[q], ml[p], ml[q], ke, me, sfm);
                sx += f * dx;
                sy += f * dy;
                sz += f * dz;
            }
            fxl[p] += sx;
            fyl[p] += sy;
            fzl[p] += sz;
        }
    }
    for j in 0..n {
        s.vx[j] += dvx[j] * dt;
        s.vy[j] += dvy[j] * dt;
        s.vz[j] += dvz[j] * dt;
    }
    // ---- Compton scattering of photons by free charged leptons ----
    let gabs = e.p(cs.idx("GABS"));
    let mut nabs = 0i64;
    let fcap = fx.x.len();
    let mut f_n = fx.n as usize;
    let mph = ph.n as usize;
    if mph > 0 && gabs > 0.0 {
        let pa = 1.0 - (-gabs * dt).exp();
        let r2g = k.r_gam * k.r_gam;
        let mut gc = Cells::default();
        gc.build(&l.x[..m], &l.y[..m], ww, hh, k.r_gam.max(20.0));
        let (gcx, gcy) = (gc.ncx as i64, gc.ncy as i64);
        let grx: i64 = if gcx >= 3 { 1 } else { 0 };
        let gry: i64 = if gcy >= 3 { 1 } else { 0 };
        let gcw = ww / gcx as f64;
        let gch = hh / gcy as f64;
        let mut pw_ = 0usize;
        for g in 0..mph {
            let mut hit: i64 = -1;
            let hx = ((ph.x[g] / gcw) as i64).max(0).min(gcx - 1);
            let hy = ((ph.y[g] / gch) as i64).max(0).min(gcy - 1);
            'scan: for oyc in -gry..=gry {
                let cyy = (hy + oyc).rem_euclid(gcy);
                for oxc in -grx..=grx {
                    let kk = (cyy * gcx + (hx + oxc).rem_euclid(gcx)) as usize;
                    for q in gc.start[kk]..gc.start[kk + 1] {
                        let p = gc.lst[q];
                        if ql[p] == 0.0 || !alive[p] {
                            continue;
                        }
                        let dx = wrap(l.x[p] - ph.x[g], ww);
                        let dy = wrap(l.y[p] - ph.y[g], hh);
                        let dz = wrapz(l.z[p] - ph.z[g], dd);
                        if dx * dx + dy * dy + dz * dz < r2g && rng.random() < pa {
                            hit = p as i64;
                            break 'scan;
                        }
                    }
                }
            }
            if hit >= 0 {
                let h = hit as usize;
                let r = compton(rng, k.c_light, ph.px[g], ph.py[g], ph.pz[g], l.vx[h], l.vy[h], l.vz[h], ml[h], dd);
                ph.px[g] = r[0];
                ph.py[g] = r[1];
                ph.pz[g] = r[2];
                l.vx[h] = r[3];
                l.vy[h] = r[4];
                l.vz[h] = r[5];
                nabs += 1;
                if f_n < fcap {
                    fx.x[f_n] = ph.x[g];
                    fx.y[f_n] = ph.y[g];
                    fx.t[f_n] = 0.0;
                    fx.c[f_n] = 0;
                    fx.k[f_n] = k.fx_gam_abs;
                    f_n += 1;
                }
            }
            ph.x[pw_] = ph.x[g];
            ph.y[pw_] = ph.y[g];
            ph.z[pw_] = ph.z[g];
            ph.px[pw_] = ph.px[g];
            ph.py[pw_] = ph.py[g];
            ph.pz[pw_] = ph.pz[g];
            ph.t[pw_] = ph.t[g];
            pw_ += 1;
        }
        ph.n = pw_ as i64;
    }
    // ---- move ----
    let cl = k.c_light;
    let mut nleft = 0i64;
    for p in 0..m {
        if ql[p] != 0.0 {
            let noise = (2.0 * ge * tb * dt / ml[p]).sqrt();
            let mut nvx = l.vx[p] + (fxl[p] / ml[p] - ge * l.vx[p]) * dt + noise * rng.normal();
            let mut nvy = l.vy[p] + (fyl[p] / ml[p] - ge * l.vy[p]) * dt + noise * rng.normal();
            let mut nvz = 0.0;
            if dd > 0.0 {
                nvz = l.vz[p] + (fzl[p] / ml[p] - ge * l.vz[p]) * dt + noise * rng.normal();
            }
            let v2 = nvx * nvx + nvy * nvy + nvz * nvz;
            let mut ig = 1.0;
            if sfm {
                ig = 1.0 / (1.0 + v2 / (cl * cl)).sqrt();
            } else if v2 > vmax * vmax {
                let sc = vmax / v2.sqrt();
                nvx *= sc;
                nvy *= sc;
                nvz *= sc;
            }
            l.vx[p] = nvx;
            l.vy[p] = nvy;
            l.vz[p] = nvz;
            let nx = pymod(l.x[p] + nvx * ig * dt, ww);
            let ny = pymod(l.y[p] + nvy * ig * dt, hh);
            l.x[p] = if nx >= ww { nx - ww } else { nx };
            l.y[p] = if ny >= hh { ny - hh } else { ny };
            l.z[p] = modz(l.z[p] + nvz * ig * dt, dd);
        } else {
            let nx = l.x[p] + l.vx[p] * dt;
            let ny = l.y[p] + l.vy[p] * dt;
            if nx < 0.0 || nx >= ww || ny < 0.0 || ny >= hh {
                alive[p] = false;
                nleft += 1;
                let slot = 4 + l.k[p] as usize;
                if out.len() > slot {
                    out[slot] += 1;
                }
            }
            l.x[p] = nx;
            l.y[p] = ny;
            l.z[p] = modz(l.z[p] + l.vz[p] * dt, dd);
        }
    }
    // ---- e+ e- annihilation ----
    let mut nee = 0i64;
    for p in 0..m {
        if !alive[p] || ql[p] == 0.0 {
            continue;
        }
        for q in p + 1..m {
            if !alive[q] || ql[q] != -ql[p] || ml[q] != ml[p] {
                continue;
            }
            let dx = wrap(l.x[q] - l.x[p], ww);
            let dy = wrap(l.y[q] - l.y[p], hh);
            let dz = wrapz(l.z[q] - l.z[p], dd);
            if sfm {
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 > 16.0 * k.r_ps * k.r_ps {
                    continue;
                }
                if rng.random() >= k.ps_rate * dt * (-r2 / (2.0 * k.r_ps * k.r_ps)).exp() {
                    continue;
                }
                alive[p] = false;
                alive[q] = false;
                nee += 1;
                let c2 = cl * cl;
                let sq = |a: f64| a * a;
                let etot = ml[p] * c2 * ((1.0 + (sq(l.vx[p]) + sq(l.vy[p]) + sq(l.vz[p])) / c2).sqrt()
                    + (1.0 + (sq(l.vx[q]) + sq(l.vy[q]) + sq(l.vz[q])) / c2).sqrt());
                let px = ml[p] * (l.vx[p] + l.vx[q]);
                let py = ml[p] * (l.vy[p] + l.vy[q]);
                let pz = ml[p] * (l.vz[p] + l.vz[q]);
                let (x0, y0, z0) = (l.x[p] + 0.5 * dx, l.y[p] + 0.5 * dy, l.z[p] + 0.5 * dz);
                if rng.random() < k.ortho {
                    emit_photons3_rel(ph, rng, cl, x0, y0, z0, px, py, pz, etot, ww, hh, dd);
                } else {
                    emit_photon_pair_rel(ph, rng, cl, x0, y0, z0, px, py, pz, etot, ww, hh, dd);
                }
                break;
            }
            if dx * dx + dy * dy + dz * dz < 16.0 {
                alive[p] = false;
                alive[q] = false;
                nee += 1;
                emit_photon_pair(ph, rng, l.x[p] + 0.5 * dx, l.y[p] + 0.5 * dy, l.z[p] + 0.5 * dz,
                                 me * (l.vx[p] + l.vx[q]), me * (l.vy[p] + l.vy[q]), me * (l.vz[p] + l.vz[q]),
                                 e.p(cs.idx("PGAM")), ww, hh, dd);
                break;
            }
        }
    }
    // ---- muon decay (model without string-flip hadrons) ----
    let mut pmu = e.p(cs.idx("MURATE")) * dt;
    if sfm {
        pmu = 0.0;
    }
    let mut nmu = 0i64;
    if pmu > 0.0 {
        let c2 = cl * cl;
        let pmax = (k.m_mu * k.m_mu - me * me) * cl / (2.0 * k.m_mu);
        let mcap = l.x.len() as i64;
        for p in 0..m {
            if !alive[p] || (l.k[p] != LE_MUM && l.k[p] != LE_MUP) {
                continue;
            }
            let u2 = l.vx[p] * l.vx[p] + l.vy[p] * l.vy[p] + l.vz[p] * l.vz[p];
            let gmu = (1.0 + u2 / c2).sqrt();
            if rng.random() >= pmu / gmu {
                continue;
            }
            if l.n + 3 > mcap {
                break;
            }
            alive[p] = false;
            nmu += 1;
            let mut xx = 0.5;
            for _ in 0..50 {
                xx = rng.random();
                if rng.random() * 1.0 < xx * xx * (3.0 - 2.0 * xx) {
                    break;
                }
            }
            let pe = xx * pmax;
            let mut ang = 0.0;
            let (edx, edy, edz) = if dd > 0.0 {
                rand_dir(rng, dd)
            } else {
                ang = 2.0 * PI * rng.random();
                (ang.cos(), ang.sin(), 0.0)
            };
            let (epx, epy, epz) = (pe * edx, pe * edy, pe * edz);
            let ee = (pe * pe + (me * cl) * (me * cl)).sqrt();
            let (bx, by, bz) = (l.vx[p] / (gmu * cl), l.vy[p] / (gmu * cl), l.vz[p] / (gmu * cl));
            let (epx, epy, epz, _) = boost(epx, epy, epz, ee, bx, by, bz);
            let mm = l.n as usize;
            l.x[mm] = l.x[p];
            l.y[mm] = l.y[p];
            l.z[mm] = l.z[p];
            l.vx[mm] = epx / me;
            l.vy[mm] = epy / me;
            l.vz[mm] = epz / me;
            l.k[mm] = if l.k[p] == LE_MUM { LE_EM } else { LE_EP };
            for t in 0..2 {
                let (nux, nuy, nuz) = near_opposite(rng, edx, edy, edz, ang, dd);
                l.x[mm + 1 + t] = l.x[p];
                l.y[mm + 1 + t] = l.y[p];
                l.z[mm + 1 + t] = l.z[p];
                l.vx[mm + 1 + t] = k.c_nu * nux;
                l.vy[mm + 1 + t] = k.c_nu * nuy;
                l.vz[mm + 1 + t] = k.c_nu * nuz;
            }
            l.k[mm + 1] = if l.k[p] == LE_MUM { LE_NUB } else { LE_NU };
            l.k[mm + 2] = if l.k[p] == LE_MUM { LE_NUM } else { LE_NUMB };
            l.n = mm as i64 + 3;
        }
    }
    // ---- compaction ----
    let mnew = l.n as usize;
    let mut w = 0usize;
    for p in (0..m).chain(m..mnew) {
        if p < m && !alive[p] {
            continue;
        }
        l.x[w] = l.x[p];
        l.y[w] = l.y[p];
        l.z[w] = l.z[p];
        l.vx[w] = l.vx[p];
        l.vy[w] = l.vy[p];
        l.vz[w] = l.vz[p];
        l.k[w] = l.k[p];
        w += 1;
    }
    l.n = w as i64;
    if out.len() > 3 {
        out[3] = nmu;
    }
    fx.n = f_n as i64;
    out[0] = nleft;
    out[1] = nee;
    out[2] = nabs;
}

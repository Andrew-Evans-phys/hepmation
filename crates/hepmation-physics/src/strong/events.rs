//! The random events of one step in the string-flip model (kernels.step_events:
//! _swap_pass + _step_tail): gluon exchange between neighbors, annihilation
//! of matched q q-bar into two photons, q q-bar pairs on stretched strings
//! (pairRate), compaction of the arrays, and aging of gluon lines and
//! flashes. The candidates come from the force pass (motion.rs) in the
//! Python engine's pair order and are drawn in that order.

use super::energy::hadron_energy;
use super::env::{Env, St};
use super::kinematics::kin;
use super::numba_rng::NumbaRng;
use super::strings::{rand_dir, Fx};
use crate::pymath::{modz, pymod, wrap, wrapz};

/// Gluon lines (drawn exchanges).
pub struct Gl<'a> {
    pub a: &'a mut [i64],
    pub b: &'a mut [i64],
    pub t: &'a mut [f64],
    pub ca: &'a mut [i64],
    pub cb: &'a mut [i64],
    pub n: i64,
}

/// Photons in flight.
pub struct Ph<'a> {
    pub x: &'a mut [f64],
    pub y: &'a mut [f64],
    pub z: &'a mut [f64],
    pub px: &'a mut [f64],
    pub py: &'a mut [f64],
    pub pz: &'a mut [f64],
    pub t: &'a mut [f64],
    pub n: i64,
}

/// Per-particle extras that move with compaction.
pub struct Extra<'a> {
    pub near: &'a mut [f64],
    pub near_j: &'a [i64],
    pub thf: &'a mut [f64],
    pub thn: &'a mut [f64],
}

const MAXEV: usize = 12;

#[allow(clippy::too_many_arguments)]
pub fn boost_dir(mut qx: f64, mut qy: f64, mut qz: f64, k: f64, bx: f64, by: f64, bz: f64, b: f64, g: f64) -> (f64, f64, f64) {
    if b > 1e-12 {
        let (nx, ny, nz) = (bx / b, by / b, bz / b);
        let par = qx * nx + qy * ny + qz * nz;
        let ad = (g - 1.0) * par + g * b * k;
        qx += ad * nx;
        qy += ad * ny;
        qz += ad * nz;
    }
    (qx, qy, qz)
}

/// kernels.emit_photon_pair_rel
#[allow(clippy::too_many_arguments)]
pub fn emit_photon_pair_rel(ph: &mut Ph, rng: &mut NumbaRng, c: f64, x0: f64, y0: f64, z0: f64, px: f64, py: f64, pz: f64, mut en: f64, w: f64, h: f64, d: f64) {
    let cap = ph.x.len() as i64;
    let pm = (px * px + py * py + pz * pz).sqrt();
    if en < pm * c * 1.000001 {
        en = pm * c * 1.000001 + 1e-9;
    }
    let m = (en * en - pm * pm * c * c).sqrt();
    let (bx, by, bz) = (px * c / en, py * c / en, pz * c / en);
    let b = (bx * bx + by * by + bz * bz).sqrt();
    let g = en / m;
    let k = 0.5 * m / c;
    let (ux, uy, uz) = rand_dir(rng, d);
    for sgn in [1.0, -1.0] {
        if ph.n >= cap {
            break;
        }
        let (qx, qy, qz) = boost_dir(sgn * k * ux, sgn * k * uy, sgn * k * uz, k, bx, by, bz, b, g);
        let p = ph.n as usize;
        ph.x[p] = pymod(x0 + sgn * 2.0 * ux, w);
        ph.y[p] = pymod(y0 + sgn * 2.0 * uy, h);
        ph.z[p] = modz(z0 + sgn * 2.0 * uz, d);
        ph.px[p] = qx;
        ph.py[p] = qy;
        ph.pz[p] = qz;
        ph.t[p] = 0.0;
        ph.n += 1;
    }
}

/// kernels.emit_photon_pair: q q-bar -> two photons with momenta P/2 +- E u.
#[allow(clippy::too_many_arguments)]
pub fn emit_photon_pair(ph: &mut Ph, rng: &mut NumbaRng, x0: f64, y0: f64, z0: f64, px: f64, py: f64, pz: f64, en: f64, w: f64, h: f64, d: f64) {
    let cap = ph.x.len() as i64;
    let (ux, uy, uz) = rand_dir(rng, d);
    for sgn in [1.0, -1.0] {
        if ph.n >= cap {
            break;
        }
        let p = ph.n as usize;
        ph.x[p] = pymod(x0 + sgn * 2.0 * ux, w);
        ph.y[p] = pymod(y0 + sgn * 2.0 * uy, h);
        ph.z[p] = modz(z0 + sgn * 2.0 * uz, d);
        ph.px[p] = 0.5 * px + sgn * en * ux;
        ph.py[p] = 0.5 * py + sgn * en * uy;
        ph.pz[p] = 0.5 * pz + sgn * en * uz;
        ph.t[p] = 0.0;
        ph.n += 1;
    }
}

/// kernels.step_events with the string-flip model on (exchanges cost no
/// energy). cand_f bit 0: exchange candidate, bit 1: annihilation candidate.
/// Returns step_kernel's out: [new n, exchanges, pairs, annihilations,
/// nothing removed].
#[allow(clippy::too_many_arguments)]
pub fn step_events(e: &Env, s: &mut St, rng: &mut NumbaRng, ex: &mut Extra, gl: &mut Gl, fx: &mut Fx, ph: &mut Ph,
                   uidc: &mut i64, cand_i: &[i64], cand_j: &[i64], cand_f: &[u8], dt: f64,
                   mid: &mut dyn FnMut(&mut St, &mut Extra, &mut NumbaRng)) -> [i64; 5] {
    let c = &e.k.all;
    let n = s.n;
    let (ww, hh, dd) = (e.w(), e.h(), e.d());
    let flav = e.p(c.idx("FLAVOR")) > 0.5;
    let strings = e.p(c.idx("STRINGS")) > 0.5;
    assert!(strings, "Rust step events need the string-flip model");
    let p_swap = e.p(c.idx("SWAPRATE")) * dt;
    let p_swap_m = p_swap * c.get("MES_SWAP");
    let p_ann = e.p(c.idx("ANNRATE")) * dt;
    let mut sw: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut an: Vec<Vec<usize>> = vec![Vec::new(); n];
    for q in 0..cand_i.len() {
        let (i, j, f) = (cand_i[q] as usize, cand_j[q] as usize, cand_f[q] as i64);
        if (f & 1) != 0 && rng.random() < (if s.a[i] == s.a[j] { p_swap } else { p_swap_m }) && sw[i].len() < MAXEV {
            sw[i].push(j);
        }
        if (f & 2) != 0 && rng.random() < p_ann && an[i].len() < MAXEV && e.bond_of(i as i64) < 0 && e.bond_of(j as i64) < 0 {
            an[i].push(j);
        }
    }
    // ---- gluon exchange (always accepted in the string-flip model) ----
    let mut nswap = 0i64;
    let gcap = gl.a.len();
    let mut g = gl.n as usize;
    for i in 0..n {
        for &ib in &sw[i] {
            let ia = i;
            let (oa, ob) = (s.c[ia], s.c[ib]);
            if s.a[ia] == s.a[ib] {
                if oa == ob {
                    continue;
                }
                s.c[ia] = ob;
                s.c[ib] = oa;
            } else {
                if oa != ob {
                    continue;
                }
                let r = 1 + if rng.random() < 0.5 { 1 } else { 0 };
                s.c[ia] = (oa + r) % 3;
                s.c[ib] = (ob + r) % 3;
            }
            nswap += 1;
            if g < gcap {
                gl.a[g] = ia as i64;
                gl.b[g] = ib as i64;
                gl.t[g] = 0.0;
                gl.ca[g] = oa;
                gl.cb[g] = ob;
                g += 1;
            }
        }
    }
    // the Langevin thermostat integrates here (its noise follows these draws)
    mid(s, ex, rng);
    // ---- annihilation of matched q q-bar ----
    let cl = c.get("C_LIGHT");
    let fcap = fx.x.len();
    let mut f_n = fx.n as usize;
    let mut dead = vec![false; n];
    let (mut ndead, mut nann) = (0usize, 0i64);
    for i in 0..n {
        for &j in &an[i] {
            if dead[i] || dead[j] {
                continue;
            }
            dead[i] = true;
            dead[j] = true;
            ndead += 2;
            nann += 1;
            if flav {
                let mx = s.x[i] + 0.5 * wrap(s.x[j] - s.x[i], ww);
                let my = s.y[i] + 0.5 * wrap(s.y[j] - s.y[i], hh);
                let mz = s.z[i] + 0.5 * wrapz(s.z[j] - s.z[i], dd);
                let et = hadron_energy(e, s, [i as i64, j as i64, -1]) + kin(s.vx[i], s.vy[i], s.vz[i]) + kin(s.vx[j], s.vy[j], s.vz[j]);
                emit_photon_pair_rel(ph, rng, cl, mx, my, mz, s.vx[i] + s.vx[j], s.vy[i] + s.vy[j], s.vz[i] + s.vz[j], et, ww, hh, dd);
            }
            if f_n < fcap {
                fx.x[f_n] = s.x[i];
                fx.y[f_n] = s.y[i];
                fx.t[f_n] = 0.0;
                fx.c[f_n] = s.c[i];
                fx.k[f_n] = 1;
                f_n += 1;
            }
        }
    }
    // ---- q q-bar pairs on stretched strings (pairRate) ----
    let maxn = e.p(c.idx("MAXN")) as i64;
    let rbreak = e.p(c.idx("RBREAK"));
    let rc = e.p(e.k.rc);
    let r0 = e.p(e.k.r0);
    let thermo = e.p(c.idx("THERMO")) as i64;
    let th_lang = c.get("TH_LANGEVIN") as i64;
    let p_pair = e.p(c.idx("PAIRRATE")) * dt;
    // born: x y z vx vy vz c a f s
    let mut born: Vec<([f64; 6], [i64; 4])> = Vec::new();
    let mut npair = 0i64;
    if e.p(c.idx("PAIRRATE")) > 0.0 {
        for i in 0..n {
            if dead[i] {
                continue;
            }
            let d = ex.near[i];
            if d > rbreak && d < rc && (n + born.len() + 2) as i64 <= maxn && rng.random() < p_pair * (d - rbreak) / rbreak {
                let j = ex.near_j[i] as usize;
                let dx = wrap(s.x[j] - s.x[i], ww);
                let dy = wrap(s.y[j] - s.y[i], hh);
                let dz = wrapz(s.z[j] - s.z[i], dd);
                let (ux, uy, uz) = (dx / d, dy / d, dz / d);
                let o = r0 * 1.1;
                let fnew = if flav { if rng.random() < 0.5 { 1 } else { 0 } } else { s.fl[i] };
                let (s0, s1) = if flav {
                    let a0 = if rng.random() < 0.5 { 1 } else { -1 };
                    let a1 = if rng.random() < 0.5 { 1 } else { -1 };
                    (a0, a1)
                } else {
                    (1, 1)
                };
                born.push((
                    [s.x[i] + ux * o, s.y[i] + uy * o, s.z[i] + uz * o, s.vx[i], s.vy[i], s.vz[i]],
                    [s.c[i], 1 - s.a[i], fnew, s0],
                ));
                born.push((
                    [s.x[i] + ux * (d - o), s.y[i] + uy * (d - o), s.z[i] + uz * (d - o), s.vx[j], s.vy[j], s.vz[j]],
                    [s.c[i], s.a[i], fnew, s1],
                ));
                npair += 1;
                if thermo != th_lang {
                    let hx = 0.5 * (s.vx[i] + s.vx[j]);
                    let hy = 0.5 * (s.vy[i] + s.vy[j]);
                    let hz = 0.5 * (s.vz[i] + s.vz[j]);
                    s.vx[i] -= hx;
                    s.vy[i] -= hy;
                    s.vz[i] -= hz;
                    s.vx[j] -= hx;
                    s.vy[j] -= hy;
                    s.vz[j] -= hz;
                }
                if f_n < fcap {
                    fx.x[f_n] = s.x[i] + ux * d / 2.0;
                    fx.y[f_n] = s.y[i] + uy * d / 2.0;
                    fx.t[f_n] = 0.0;
                    fx.c[f_n] = s.c[i];
                    fx.k[f_n] = 0;
                    f_n += 1;
                }
                ex.near[i] = 0.0;
            }
        }
    }
    // ---- compact out the dead, append the born ----
    let mut newidx = vec![0i64; n];
    let mut w = 0usize;
    if ndead > 0 {
        for i in 0..n {
            if dead[i] {
                newidx[i] = -1;
                continue;
            }
            newidx[i] = w as i64;
            if w != i {
                s.x[w] = s.x[i];
                s.y[w] = s.y[i];
                s.z[w] = s.z[i];
                s.vx[w] = s.vx[i];
                s.vy[w] = s.vy[i];
                s.vz[w] = s.vz[i];
                s.c[w] = s.c[i];
                s.a[w] = s.a[i];
                s.fl[w] = s.fl[i];
                s.sp[w] = s.sp[i];
                s.uid[w] = s.uid[i];
                s.age[w] = s.age[i];
                s.hg[w] = s.hg[i];
                for t in 0..3 {
                    ex.thf[3 * w + t] = ex.thf[3 * i + t];
                    ex.thn[3 * w + t] = ex.thn[3 * i + t];
                }
            }
            w += 1;
        }
    } else {
        w = n;
    }
    for (fv, iv) in &born {
        let q = w;
        s.hg[q] = -1;
        for t in 0..3 {
            ex.thf[3 * q + t] = 0.0;
            ex.thn[3 * q + t] = 0.0;
        }
        let mut bx = pymod(fv[0] + ww, ww);
        let mut by = pymod(fv[1] + hh, hh);
        if bx >= ww {
            bx -= ww;
        }
        if by >= hh {
            by -= hh;
        }
        s.x[q] = bx;
        s.y[q] = by;
        s.z[q] = modz(fv[2], dd);
        s.vx[q] = fv[3];
        s.vy[q] = fv[4];
        s.vz[q] = fv[5];
        s.c[q] = iv[0];
        s.a[q] = iv[1];
        s.fl[q] = iv[2];
        s.sp[q] = iv[3];
        s.uid[q] = *uidc;
        *uidc += 1;
        s.age[q] = 0.0;
        w += 1;
    }
    // ---- age gluon lines and flashes ----
    let glife = e.p(c.idx("GLLIFE"));
    let mut gw = 0usize;
    for q in 0..g {
        let t = gl.t[q] + dt;
        let (mut ia, mut ib) = (gl.a[q], gl.b[q]);
        if ndead > 0 {
            ia = newidx[ia as usize];
            ib = newidx[ib as usize];
        }
        if t < glife && ia >= 0 && ib >= 0 {
            gl.a[gw] = ia;
            gl.b[gw] = ib;
            gl.t[gw] = t;
            gl.ca[gw] = gl.ca[q];
            gl.cb[gw] = gl.cb[q];
            gw += 1;
        }
    }
    gl.n = gw as i64;
    let fx_life = c.get("FX_LIFE");
    let mut fw = 0usize;
    for q in 0..f_n {
        let t = fx.t[q] + dt;
        if t < fx_life {
            fx.x[fw] = fx.x[q];
            fx.y[fw] = fx.y[q];
            fx.t[fw] = t;
            fx.c[fw] = fx.c[q];
            fx.k[fw] = fx.k[q];
            fw += 1;
        }
    }
    fx.n = fw as i64;
    [w as i64, nswap, npair, nann, if ndead == 0 { 1 } else { 0 }]
}

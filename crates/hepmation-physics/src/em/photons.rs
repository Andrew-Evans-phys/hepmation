//! kernels.photon_kernel: photons fly straight at C_GAM; a quark within R_GAM
//! absorbs one with probability 1 - exp(-gAbs q^2 dt), its hadron taking the
//! photon's energy and momentum exactly (set_motion), with an M1 spin flip
//! half the time when the photon can pay for it. Photons that travel 1.5 box
//! lengths escape.

use crate::cells::Cells;
use crate::pymath::{modz, pymod, wrap, wrapz};
use crate::strong::energy::hadron_energy;
use crate::strong::env::{Env, St};
use crate::strong::events::Ph;
use crate::strong::kinematics::{motion_state, set_motion, Kind};
use crate::strong::numba_rng::NumbaRng;
use crate::strong::strings::Fx;

/// Returns [absorbed, escaped].
pub fn photon_step(e: &Env, s: &mut St, rng: &mut NumbaRng, ph: &mut Ph, fx: &mut Fx, dt: f64) -> [i64; 2] {
    let c = &e.k.all;
    let (ww, hh, dd) = (e.w(), e.h(), e.d());
    let n = s.n;
    let mut out = [0i64; 2];
    let m = ph.n as usize;
    if m == 0 {
        return out;
    }
    let c_gam = c.get("C_GAM");
    let r_gam = c.get("R_GAM");
    let e_gabs = c.get("E_GABS");
    let c_light = c.get("C_LIGHT");
    let fx_gam_abs = c.get("FX_GAM_ABS") as i64;
    let qf3 = e.k.table("QF3");
    let life = 1.5 * ww.max(hh) / c_gam;
    let gabs = e.p(c.idx("GABS"));
    let mut cl = Cells::default();
    cl.build(&s.x[..n], &s.y[..n], ww, hh, r_gam.max(12.0));
    let (ncx, ncy) = (cl.ncx as i64, cl.ncy as i64);
    let cw = ww / ncx as f64;
    let ch = hh / ncy as f64;
    let rx: i64 = if ncx >= 3 { 1 } else { 0 };
    let ry: i64 = if ncy >= 3 { 1 } else { 0 };
    let r2 = r_gam * r_gam;
    let fcap = fx.x.len();
    let mut f_n = fx.n as usize;
    let mut w = 0usize;
    for p in 0..m {
        let (px, py, pz) = (ph.px[p], ph.py[p], ph.pz[p]);
        let pm = (px * px + py * py + pz * pz).sqrt() + 1e-12;
        let mut nx = pymod(ph.x[p] + px / pm * c_gam * dt, ww);
        let mut ny = pymod(ph.y[p] + py / pm * c_gam * dt, hh);
        let nz = modz(ph.z[p] + pz / pm * c_gam * dt, dd);
        if nx >= ww {
            nx -= ww;
        }
        if ny >= hh {
            ny -= hh;
        }
        let t = ph.t[p] + dt;
        let mut hit: i64 = -1;
        if n > 0 && gabs > 0.0 {
            let gx = ((nx / cw) as i64).min(ncx - 1);
            let gy = ((ny / ch) as i64).min(ncy - 1);
            'search: for oyc in -ry..=ry {
                let cy = (gy + oyc).rem_euclid(ncy);
                for oxc in -rx..=rx {
                    let cx = (gx + oxc).rem_euclid(ncx);
                    let kk = (cy * ncx + cx) as usize;
                    for q in cl.start[kk]..cl.start[kk + 1] {
                        let j = cl.lst[q];
                        let dx = wrap(s.x[j] - nx, ww);
                        let dy = wrap(s.y[j] - ny, hh);
                        let dz = wrapz(s.z[j] - nz, dd);
                        if dx * dx + dy * dy + dz * dz < r2 {
                            let qf = qf3[s.fl[j] as usize];
                            let q2 = (qf * qf) / 9.0;
                            if rng.random() < 1.0 - (-gabs * q2 * dt).exp() {
                                hit = j as i64;
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        if hit >= 0 {
            let h = hit as usize;
            let mut ok = false;
            let eg = (px * px + py * py + pz * pz).sqrt() * c_light;
            if s.hg[h] >= 0 && eg < e_gabs {
                let grp: Vec<usize> = (0..n).filter(|&j| s.hg[j] == s.hg[h]).take(3).collect();
                let kq = grp.len();
                if kq >= 2 {
                    let g2 = if kq == 3 { grp[2] as i64 } else { -1 };
                    let mm = [grp[0] as i64, grp[1] as i64, g2];
                    let (ek0, qx0, qy0, qz0) = {
                        let kd = Kind { hg: &*s.hg, a: &*s.a, fl: &*s.fl, sp: &*s.sp };
                        motion_state(e.lk, &grp, s.vx, s.vy, s.vz, &kd)
                    };
                    let r0 = hadron_energy(e, s, mm);
                    let sv0: Vec<[f64; 3]> = grp.iter().map(|&q| [s.vx[q], s.vy[q], s.vz[q]]).collect();
                    if rng.random() < 0.5 {
                        s.sp[h] = -s.sp[h];
                        let r1 = hadron_energy(e, s, mm);
                        ok = {
                            let kd = Kind { hg: &*s.hg, a: &*s.a, fl: &*s.fl, sp: &*s.sp };
                            set_motion(e.lk, &grp, ek0 + eg + r0 - r1, qx0 + px, qy0 + py, qz0 + pz,
                                       &mut *s.vx, &mut *s.vy, &mut *s.vz, &kd)
                        };
                        if !ok {
                            s.sp[h] = -s.sp[h];
                            for (t_, &q) in grp.iter().enumerate() {
                                s.vx[q] = sv0[t_][0];
                                s.vy[q] = sv0[t_][1];
                                s.vz[q] = sv0[t_][2];
                            }
                        }
                    }
                    if !ok {
                        let kd = Kind { hg: &*s.hg, a: &*s.a, fl: &*s.fl, sp: &*s.sp };
                        ok = set_motion(e.lk, &grp, ek0 + eg, qx0 + px, qy0 + py, qz0 + pz,
                                        &mut *s.vx, &mut *s.vy, &mut *s.vz, &kd);
                    }
                }
            }
            if !ok {
                hit = -1;
            }
        }
        if hit >= 0 {
            out[0] += 1;
            if f_n < fcap {
                fx.x[f_n] = nx;
                fx.y[f_n] = ny;
                fx.t[f_n] = 0.0;
                fx.c[f_n] = 0;
                fx.k[f_n] = fx_gam_abs;
                f_n += 1;
            }
            continue;
        }
        if t > life {
            out[1] += 1;
            continue;
        }
        ph.x[w] = nx;
        ph.y[w] = ny;
        ph.z[w] = nz;
        ph.px[w] = px;
        ph.py[w] = py;
        ph.pz[w] = pz;
        ph.t[w] = t;
        w += 1;
    }
    ph.n = w as i64;
    fx.n = f_n as i64;
    out
}

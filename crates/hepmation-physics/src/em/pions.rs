//! kernels.pion_kernel in the string-flip model: the nuclear force between
//! baryons (pion Yukawa, sigma + omega, two-pion exchange for Lambdas,
//! phase-space Pauli, saturation, zero-point), drawn virtual pion exchange
//! with p n -> n p charge exchange, Coulomb between charged hadrons, real pion
//! absorption, Delta -> N pi, pi0 -> gamma gamma, M1 and E1 radiative decays.
//! The model without string-flip hadrons (classify_kernel, fitted core,
//! simple weak decays) stays in the Python engine.

use crate::cells::Cells;
use crate::pymath::{modz, pymod, wrap, wrapz};
use crate::sort::argsort_numba;
use crate::strong::energy::hadron_energy;
use crate::strong::env::{Env, St};
use crate::strong::events::{emit_photon_pair_rel, Gl, Ph};
use crate::strong::kinematics::{motion_state, set_motion, Kind};
use crate::strong::numba_rng::NumbaRng;
use crate::strong::strings::{rand_dir, Fx};
use std::f64::consts::PI;

/// Above this invariant mass (MeV) a Delta-like three-quark state does not
/// decay as a resonance (Delta -> N pi): it is a string and breaks as one.
const DELTA_MAX_MEV: f64 = 2000.0;



extern "C" {
    /// The C library's erfc (Numba's math.erfc calls the same one).
    fn erfc(x: f64) -> f64;
}

fn c_erfc(x: f64) -> f64 {
    // SAFETY: a pure libm function
    unsafe { erfc(x) }
}

/// Drawn virtual pions (kernels pv_*).
pub struct Pv<'a> {
    pub x0: &'a mut [f64],
    pub y0: &'a mut [f64],
    pub x1: &'a mut [f64],
    pub y1: &'a mut [f64],
    pub t: &'a mut [f64],
    pub l: &'a mut [f64],
    pub k: &'a mut [i64],
    pub c: &'a mut [i64],
    pub q: &'a mut [i64],
    pub ua: &'a mut [i64],
    pub ub: &'a mut [i64],
    pub n: i64,
}

/// Cluster outputs (Sim.nlabel, nkinds, nsub, nfirst, nstats_arr).
pub struct Labels<'a> {
    pub label: &'a mut [i64],
    pub kinds: &'a mut [i64],
    pub sub: &'a mut [i64],
    pub first: &'a mut [i64],
    pub stats: &'a mut [i64],
}

const K_FREE: i64 = 0;
const K_COLORED: i64 = 1;
const K_BARYON: i64 = 2;
const K_ANTIBARYON: i64 = 3;
const K_MESON: i64 = 4;
const K_MULTI: i64 = 5;
const SB_P: i64 = 0;
const SB_N: i64 = 1;
const SB_DPP: i64 = 2;
const SB_DP: i64 = 3;
const SB_D0: i64 = 4;
const SB_DM: i64 = 5;
const SM_PIP: i64 = 0;
const SM_PIM: i64 = 1;
const SM_PI0: i64 = 2;
const SM_RHOP: i64 = 3;
const SM_RHO0: i64 = 5;
const NU_ANTI: i64 = 1024;
const FL_U: i64 = 0;
const FL_D: i64 = 1;
const FL_S: i64 = 2;
const FL_C: i64 = 3;

/// Constants of the nuclear force and the pion processes.
pub(crate) struct C {
    w_ms: f64,
    lam_sig: f64,
    lam_ome: f64,
    g_sig: f64,
    g_ome: f64,
    r_soc: f64,
    hbarc: f64,
    hbar: f64,
    ch_s: f64,
    g_2pi: f64,
    lam_2pi: f64,
    lam_pi: f64,
    r_rho: f64,
    a_rho: f64,
    m_nuc: f64,
    pauli_n: f64,
    q_pn: f64,
    p_pn: f64,
    c3_n: f64,
    rho0_n: f64,
    zp_n: f64,
    a_zpn: f64,
    r_ch: f64,
    aem_hbarc: f64,
    pi_half: f64,
    m_delta: f64,
    m_proton: f64,
    m_pic: f64,
    m_pi0: f64,
    p0_mev: f64,
    e0_mev: f64,
    l0_fm: f64,
    mq_e0: f64,
    e1_max: f64,
    e1_min: f64,
    alpha_em: f64,
    hbarc_mevfm: f64,
    m1_ref: f64,
    em_exp: f64,
    m1_rho_rel: f64,
    fx_pi_abs: i64,
    fx_pi_emit: i64,
    fx_gam_emit: i64,
    c_light: f64,
    th_pair: i64,
}

impl C {
    pub(crate) fn new(e: &Env) -> C {
        let g = |k: &str| e.k.all.get(k);
        C {
            w_ms: g("W_MS"),
            lam_sig: g("LAM_SIG"),
            lam_ome: g("LAM_OME"),
            g_sig: g("G_SIG"),
            g_ome: g("G_OME"),
            r_soc: g("R_SOC"),
            hbarc: g("HBARC"),
            hbar: g("HBAR"),
            ch_s: g("CH_S"),
            g_2pi: g("G_2PI"),
            lam_2pi: g("LAM_2PI"),
            lam_pi: g("LAM_PI"),
            r_rho: g("R_RHO"),
            a_rho: g("A_RHO"),
            m_nuc: g("M_NUC"),
            pauli_n: g("PAULI_N"),
            q_pn: g("Q_PN"),
            p_pn: g("P_PN"),
            c3_n: g("C3_N"),
            rho0_n: g("RHO0_N"),
            zp_n: g("ZP_N"),
            a_zpn: g("A_ZPN"),
            r_ch: g("R_CH"),
            aem_hbarc: g("AEM_HBARC"),
            pi_half: g("PI_HALF"),
            m_delta: g("M_DELTA"),
            m_proton: g("M_PROTON"),
            m_pic: g("M_PIC"),
            m_pi0: g("M_PI0"),
            p0_mev: g("P0_MEV"),
            e0_mev: g("E0_MEV"),
            l0_fm: g("L0_FM"),
            mq_e0: g("MQ_E0"),
            e1_max: g("E1_MAX"),
            e1_min: g("E1_MIN"),
            alpha_em: g("ALPHA_EM"),
            hbarc_mevfm: g("HBARC_MEVFM"),
            m1_ref: g("M1_REF"),
            em_exp: g("EM_EXP"),
            m1_rho_rel: g("M1_RHO_REL"),
            fx_pi_abs: g("FX_PI_ABS") as i64,
            fx_pi_emit: g("FX_PI_EMIT") as i64,
            fx_gam_emit: g("FX_GAM_EMIT") as i64,
            c_light: g("C_LIGHT"),
            th_pair: g("TH_PAIR") as i64,
        }
    }
}

/// kernels.yuk_fold: (Y, dY/dr) of the Yukawa folded over two Gaussian sources.
fn yuk_fold(k: &C, r: f64, lam: f64) -> (f64, f64) {
    yuk_fold_w(k.w_ms, r, lam)
}

/// yuk_fold with the source width w (W_MS) given.
pub fn yuk_fold_w(w: f64, r: f64, lam: f64) -> (f64, f64) {
    let r = if r < 0.05 { 0.05 } else { r };
    let a = w / lam;
    let s2 = 2.0f64.sqrt();
    let em = (-r / lam).exp() * c_erfc((a - r / w) / s2);
    let ep = (r / lam).exp() * c_erfc((a + r / w) / s2);
    let ea = (0.5 * a * a).exp();
    let f = em - ep;
    let g0 = (-0.5 * a * a - 0.5 * r * r / (w * w)).exp();
    let df = -(em + ep) / lam + 2.0 * (2.0 / PI).sqrt() / w * g0;
    (ea * f / (2.0 * r), ea * (df / (2.0 * r) - f / (2.0 * r * r)))
}

/// kernels.sig_ome: (V_sigma, dV_sigma/dr, V_omega, dV_omega/dr).
pub(crate) fn sig_ome(k: &C, r: f64) -> (f64, f64, f64, f64) {
    let rr = r.max(k.r_soc);
    let (ys, dys) = yuk_fold(k, rr, k.lam_sig);
    let (yw, dyw) = yuk_fold(k, rr, k.lam_ome);
    let mut vs = -k.hbarc * k.g_sig * ys;
    let dvs = -k.hbarc * k.g_sig * dys;
    let mut vw = k.hbarc * k.g_ome * yw;
    let dvw = k.hbarc * k.g_ome * dyw;
    if r < k.r_soc {
        vs += dvs * (r - k.r_soc);
        vw += dvw * (r - k.r_soc);
    }
    (vs, dvs, vw, dvw)
}

/// kernels.bb_couplings: (pion, sigma = omega, two-pion) factors.
pub(crate) fn bb_couplings(e: &Env, k: &C, sa: i64, sb: i64, spins_parallel: bool) -> (f64, f64, f64) {
    let gp = e.k.table("BAR_GP");
    let nl = e.k.table("BAR_NL");
    let lm = e.k.table("BAR_LAM");
    let (sa, sb) = (sa as usize, sb as usize);
    let pn = (sa as i64 == SB_P && sb as i64 == SB_N) || (sa as i64 == SB_N && sb as i64 == SB_P);
    let cpi = (if pn && spins_parallel { 1.0 } else { k.ch_s }) * gp[sa] * gp[sb];
    let cso = nl[sa] * nl[sb];
    let mut c2 = 0.0;
    if (lm[sa] != 0.0 && nl[sb] == 1.0) || (lm[sb] != 0.0 && nl[sa] == 1.0) {
        c2 = 1.0;
    }
    (cpi, cso, c2)
}

fn sat_dg(x: f64) -> f64 {
    if x > 0.0 {
        x * (x + 2.0) / ((1.0 + x) * (1.0 + x))
    } else {
        0.0
    }
}

/// Python's a[i] for i = -1 (the last element), as kernels can write there.
fn pyidx(i: i64, len: usize) -> usize {
    if i < 0 {
        (len as i64 + i) as usize
    } else {
        i as usize
    }
}

/// kernels.hadron_labels + _classify_groups. Returns the group count.
pub fn hadron_labels(e: &Env, s: &St, lb: &mut Labels) -> usize {
    let n = s.n;
    let mut ids = Vec::new();
    argsort_numba(&s.hg[..n], &mut ids);
    let mut ncl = 0usize;
    let mut prev = -2i64;
    for q in 0..n {
        let i = ids[q];
        let h = s.hg[i];
        if h < 0 || h != prev {
            lb.label[i] = ncl as i64;
            lb.first[ncl] = i as i64;
            ncl += 1;
        } else {
            lb.label[i] = ncl as i64 - 1;
            if (i as i64) < lb.first[ncl - 1] {
                lb.first[ncl - 1] = i as i64;
            }
        }
        prev = h;
    }
    classify_groups(e, s, ncl, lb);
    ncl
}

/// kernels._classify_groups: kind, flavor sub-kind and counts of the groups.
pub fn classify_groups(e: &Env, s: &St, ncl: usize, lb: &mut Labels) {
    let n = s.n;
    let mut size = vec![0usize; ncl];
    let mut nq = vec![0i64; ncl];
    let mut na = vec![0i64; ncl];
    let mut cnt = vec![[0i64; 3]; ncl];
    let mut mem = vec![[-1i64; 3]; ncl];
    let mut heavy = vec![[0i64; 3]; ncl];
    for st in lb.stats.iter_mut() {
        *st = 0;
    }
    for i in 0..n {
        let l = lb.label[i] as usize;
        if size[l] < 3 {
            mem[l][size[l]] = i as i64;
        }
        size[l] += 1;
        let f = s.fl[i];
        if f == FL_S {
            heavy[l][0] += 1;
        } else if f == FL_C {
            heavy[l][1] += 1;
        } else if f == FL_C + 1 {
            heavy[l][2] += 1;
        }
        if s.a[i] != 0 {
            na[l] += 1;
            cnt[l][s.c[i] as usize] -= 1;
        } else {
            nq[l] += 1;
            cnt[l][s.c[i] as usize] += 1;
            let slot = if f == FL_U { 14 } else if f == FL_D { 15 } else if f == FL_S { 21 } else if f == FL_C { 22 } else { 25 };
            lb.stats[slot] += 1;
        }
    }
    for l in 0..ncl {
        let neutral = cnt[l][0] == cnt[l][1] && cnt[l][1] == cnt[l][2];
        let kd;
        if size[l] == 1 {
            kd = K_FREE;
            lb.stats[4] += 1;
        } else if !neutral {
            kd = K_COLORED;
            lb.stats[5] += 1;
        } else if nq[l] == 3 && na[l] == 0 {
            kd = K_BARYON;
            lb.stats[0] += 1;
        } else if na[l] == 3 && nq[l] == 0 {
            kd = K_ANTIBARYON;
            lb.stats[1] += 1;
        } else if nq[l] == 1 && na[l] == 1 {
            kd = K_MESON;
            lb.stats[2] += 1;
        } else {
            kd = K_MULTI;
            lb.stats[3] += 1;
        }
        let mut sb: i64 = -1;
        if kd == K_ANTIBARYON {
            sb = e.lk.species_id(mem[l], s.a, s.fl, s.sp) as i64;
        } else if kd == K_BARYON {
            sb = e.lk.species_id(mem[l], s.a, s.fl, s.sp) as i64;
            if sb == SB_P {
                lb.stats[8] += 1;
            } else if sb == SB_N {
                lb.stats[9] += 1;
            } else if sb <= SB_DM {
                lb.stats[10] += 1;
                lb.stats[(16 + sb - SB_DPP) as usize] += 1;
            }
        } else if kd == K_MESON {
            sb = e.lk.species_id([mem[l][0], mem[l][1], -1], s.a, s.fl, s.sp) as i64;
            if (SM_RHOP..=SM_RHO0).contains(&sb) {
                lb.stats[20] += 1;
            } else if sb <= SM_PI0 {
                lb.stats[(11 + sb) as usize] += 1;
            }
        }
        if kd == K_BARYON || kd == K_ANTIBARYON || kd == K_MESON {
            if heavy[l][2] > 0 {
                lb.stats[26] += 1;
            } else if heavy[l][1] > 0 {
                lb.stats[24] += 1;
            } else if heavy[l][0] > 0 {
                lb.stats[23] += 1;
            }
        }
        lb.kinds[l] = kd;
        lb.sub[l] = sb;
        lb.stats[6] += nq[l];
        lb.stats[7] += na[l];
    }
}

/// Every pair (i, j), i < j, whose cells touch in a periodic grid of cells at
/// least rmin wide (an axis with fewer than 3 cells uses one; depth <= 0 is
/// flat): the same pairs as Cells3, so every pair closer than rmin is in it.
/// Only the occupied cells are stored, so the cost follows the particle count,
/// not the box volume (a big collider box has ~10^5 cells and a few quarks).
fn near_pairs(x: &[f64], y: &[f64], z: &[f64], w: f64, h: f64, d: f64, rmin: f64) -> Vec<(usize, usize)> {
    let n = x.len();
    let count = |l: f64| {
        let k = if l > 0.0 { crate::pymath::pyfloordiv(l, rmin) as i64 } else { 1 };
        if k < 3 { 1usize } else { k as usize }
    };
    let nc = [count(w), count(h), count(d)];
    let cw = [w / nc[0] as f64, h / nc[1] as f64, if d > 0.0 { d / nc[2] as f64 } else { 1.0 }];
    let flat = d <= 0.0;
    let cell = |i: usize| -> [i64; 3] {
        [((x[i] / cw[0]) as i64).clamp(0, nc[0] as i64 - 1), ((y[i] / cw[1]) as i64).clamp(0, nc[1] as i64 - 1),
         if flat { 0 } else { ((z[i] / cw[2]) as i64).clamp(0, nc[2] as i64 - 1) }]
    };
    let key = |c: [i64; 3]| ((c[2] as u64 * nc[1] as u64 + c[1] as u64) * nc[0] as u64) + c[0] as u64;
    let mut occ: std::collections::HashMap<u64, Vec<usize>> = std::collections::HashMap::with_capacity(n);
    let cs: Vec<[i64; 3]> = (0..n).map(cell).collect();
    for (i, &c) in cs.iter().enumerate() {
        occ.entry(key(c)).or_default().push(i);
    }
    let r = |k: usize| if k >= 3 { 1i64 } else { 0 };
    let (rx, ry, rz) = (r(nc[0]), r(nc[1]), r(nc[2]));
    let mut pairs = Vec::new();
    for i in 0..n {
        let c = cs[i];
        for oz in -rz..=rz {
            let zz = (c[2] + oz).rem_euclid(nc[2] as i64);
            for oy in -ry..=ry {
                let yy = (c[1] + oy).rem_euclid(nc[1] as i64);
                for ox in -rx..=rx {
                    let xx = (c[0] + ox).rem_euclid(nc[0] as i64);
                    if let Some(js) = occ.get(&key([xx, yy, zz])) {
                        pairs.extend(js.iter().filter(|&&j| j > i).map(|&j| (i, j)));
                    }
                }
            }
        }
    }
    pairs
}

/// kernels.classify_kernel: particles closer than rbond are linked (union
/// find); groups are numbered by their lowest member. Returns the count.
pub fn classify(e: &Env, s: &St, rbond: f64, lb: &mut Labels) -> usize {
    let n = s.n;
    let (w, h, d) = (e.w(), e.h(), e.d());
    let mut par: Vec<usize> = (0..n).collect();
    fn find(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let pairs = near_pairs(&s.x[..n], &s.y[..n], &s.z[..n], w, h, d, rbond);
    let rb2 = rbond * rbond;
    for (i, j) in pairs {
        let dx = crate::pymath::wrap(s.x[j] - s.x[i], w);
        let dy = crate::pymath::wrap(s.y[j] - s.y[i], h);
        let dz = crate::pymath::wrapz(s.z[j] - s.z[i], d);
        if dx * dx + dy * dy + dz * dz < rb2 {
            let (ri, rj) = (find(&mut par, i), find(&mut par, j));
            if ri != rj {
                par[ri] = rj;
            }
        }
    }
    let mut root_id = vec![-1i64; n];
    let mut ncl = 0usize;
    for i in 0..n {
        let r = find(&mut par, i);
        if root_id[r] < 0 {
            root_id[r] = ncl as i64;
            lb.first[ncl] = i as i64;
            ncl += 1;
        }
        lb.label[i] = root_id[r];
    }
    classify_groups(e, s, ncl, lb);
    ncl
}

/// kernels._pauli_site
#[allow(clippy::too_many_arguments)]
fn pauli_site(k: &C, a: usize, iso: i64, spn: f64, skip: usize, nuc: &[usize], c3: [&[f64]; 3], nucu: &[i64], nspl: &[f64],
              nv: [&[f64]; 3], w: f64, h: f64, d: f64) -> f64 {
    let [cx, cy, cz] = c3;
    let [nvxl, nvyl, nvzl] = nv;
    let mut en = 0.0;
    for &b in nuc {
        if b == a || b == skip || nucu[b] != iso || nspl[b] * spn <= 0.0 {
            continue;
        }
        let dx = wrap(cx[b] - cx[a], w);
        let dy = wrap(cy[b] - cy[a], h);
        let dz = wrapz(cz[b] - cz[a], d);
        let d2 = dx * dx + dy * dy + dz * dz;
        if d2 > 16.0 * k.q_pn * k.q_pn {
            continue;
        }
        let dpx = k.m_nuc * (nvxl[b] - nvxl[a]);
        let dpy = k.m_nuc * (nvyl[b] - nvyl[a]);
        let dpz = k.m_nuc * (nvzl[b] - nvzl[a]);
        en += k.pauli_n * (-d2 / (2.0 * k.q_pn * k.q_pn) - (dpx * dpx + dpy * dpy + dpz * dpz) / (2.0 * k.p_pn * k.p_pn)).exp();
    }
    en
}

/// kernels._hadron_coulomb (all pairs; fastmath in Numba, so parity is to rounding).
#[allow(clippy::too_many_arguments)]
fn hadron_coulomb(k: &C, chl: &[usize], c3: [&[f64]; 3], qh: &[f64], w: f64, h: f64, d: f64, f3: [&mut [f64]; 3]) {
    let nch = chl.len();
    let [cx, cy, cz] = c3;
    let px: Vec<f64> = chl.iter().map(|&l| cx[l]).collect();
    let py: Vec<f64> = chl.iter().map(|&l| cy[l]).collect();
    let pz: Vec<f64> = chl.iter().map(|&l| if d > 0.0 { cz[l] } else { 0.0 }).collect();
    let pq: Vec<f64> = chl.iter().map(|&l| qh[l]).collect();
    let rcut = 0.5 * w.min(h);
    let e2 = k.r_ch * k.r_ch;
    let iw = 1.0 / w;
    let ih = 1.0 / h;
    let dd = if d > 0.0 { d } else { 1.0 };
    let id = 1.0 / dd;
    let k4 = 4.0 / rcut;
    let [fxc, fyc, fzc] = f3;
    for p in 0..nch {
        let (xp, yp, zp) = (px[p], py[p], pz[p]);
        let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
        for q in 0..nch {
            let mut dx = px[q] - xp;
            let mut dy = py[q] - yp;
            let mut dz = pz[q] - zp;
            dx -= w * (dx * iw).round_ties_even();
            dy -= h * (dy * ih).round_ties_even();
            dz -= dd * (dz * id).round_ties_even();
            let d2 = dx * dx + dy * dy + dz * dz;
            let s2 = d2 + e2;
            let tp = ((rcut - d2.sqrt()) * k4).max(0.0).min(1.0);
            let f = pq[q] * tp / (s2 * s2.sqrt());
            sx += f * dx;
            sy += f * dy;
            sz += f * dz;
        }
        let l = chl[p];
        let g = -k.aem_hbarc * pq[p];
        fxc[l] = g * sx;
        fyc[l] = g * sy;
        fzc[l] = g * sz;
    }
}

fn kind<'a>(s: &'a St) -> Kind<'a> {
    Kind { hg: &*s.hg, a: &*s.a, fl: &*s.fl, sp: &*s.sp }
}

fn ms(e: &Env, s: &St, idx: &[usize]) -> (f64, f64, f64, f64) {
    motion_state(e.lk, idx, s.vx, s.vy, s.vz, &kind(s))
}

#[allow(clippy::too_many_arguments)]
fn setm(e: &Env, s: &mut St, idx: &[usize], ek: f64, px: f64, py: f64, pz: f64) -> bool {
    let kd = Kind { hg: &*s.hg, a: &*s.a, fl: &*s.fl, sp: &*s.sp };
    set_motion(e.lk, idx, ek, px, py, pz, &mut *s.vx, &mut *s.vy, &mut *s.vz, &kd)
}

fn hm3(idx: &[usize]) -> [i64; 3] {
    [idx[0] as i64, idx[1] as i64, if idx.len() == 3 { idx[2] as i64 } else { -1 }]
}

/// kernels.pion_kernel with the string-flip model on. out (kernels' pout,
/// 9) <- [new n, exchanges, absorbed, Delta decays, pi0 decays, M1 decays,
/// beta, pi weak, E1 decays]. Returns the cluster count.
#[allow(clippy::too_many_arguments)]
pub fn pion_step(e: &Env, s: &mut St, rng: &mut NumbaRng, lb: &mut Labels, gl: &mut Gl, fx: &mut Fx, pv: &mut Pv,
                 ph: &mut Ph, uidc: &mut i64, out: &mut [i64], dt: f64) -> usize {
    let cs = &e.k.all;
    let k = C::new(e);
    let (ww, hh, dd) = (e.w(), e.h(), e.d());
    let n = s.n;
    out[0] = n as i64;
    out[1] = 0;
    out[2] = 0;
    out[3] = 0;
    let sfm = e.p(cs.idx("STRINGS")) > 0.5;
    assert!(sfm, "the Rust pion processes need the string-flip model");
    let ncl = hadron_labels(e, s, lb);
    if ncl == 0 {
        return 0;
    }
    let qf3 = e.k.table("QF3");
    let bar_gp = e.k.table("BAR_GP");
    // halo_geometry
    let (mut cx, mut cy, mut cz, mut rad) = (vec![0.0; ncl], vec![0.0; ncl], vec![0.0; ncl], vec![0.0; ncl]);
    {
        let (mut sx, mut sy, mut sz) = (vec![0.0; ncl], vec![0.0; ncl], vec![0.0; ncl]);
        let mut cnt = vec![0i64; ncl];
        for i in 0..n {
            let l = lb.label[i] as usize;
            let p0 = lb.first[l] as usize;
            sx[l] += wrap(s.x[i] - s.x[p0], ww);
            sy[l] += wrap(s.y[i] - s.y[p0], hh);
            sz[l] += wrapz(s.z[i] - s.z[p0], dd);
            cnt[l] += 1;
        }
        for l in 0..ncl {
            let p0 = lb.first[l] as usize;
            cx[l] = s.x[p0] + sx[l] / cnt[l] as f64;
            cy[l] = s.y[p0] + sy[l] / cnt[l] as f64;
            cz[l] = s.z[p0] + sz[l] / cnt[l] as f64;
            rad[l] = 0.0;
        }
        for i in 0..n {
            let l = lb.label[i] as usize;
            let dx = wrap(s.x[i] - cx[l], ww);
            let dy = wrap(s.y[i] - cy[l], hh);
            let dz = wrapz(s.z[i] - cz[l], dd);
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            if r > rad[l] {
                rad[l] = r;
            }
        }
    }
    // members of each cluster
    let mut mstart = vec![0usize; ncl + 1];
    for i in 0..n {
        mstart[lb.label[i] as usize + 1] += 1;
    }
    for l in 0..ncl {
        mstart[l + 1] += mstart[l];
    }
    let mut fill: Vec<usize> = mstart[..ncl].to_vec();
    let mut mlist = vec![0usize; n];
    for i in 0..n {
        let l = lb.label[i] as usize;
        mlist[fill[l]] = i;
        fill[l] += 1;
    }
    let kinds: Vec<i64> = lb.kinds[..ncl].to_vec();
    let sub: Vec<i64> = lb.sub[..ncl].to_vec();
    let mut nuc: Vec<usize> = Vec::new();
    let mut anb = vec![false; ncl];
    for l in 0..ncl {
        if kinds[l] == K_BARYON || kinds[l] == K_ANTIBARYON {
            nuc.push(l);
            anb[l] = kinds[l] == K_ANTIBARYON;
        }
    }
    let nn = nuc.len();
    let mut nucu = vec![-1i64; ncl];
    for &l in &nuc {
        nucu[l] = sub[l] + if anb[l] { NU_ANTI } else { 0 };
    }
    let fcap = fx.x.len();
    let mut f_n = fx.n as usize;
    let pcap = pv.x0.len();
    let mut p_n = pv.n as usize;
    let rpi = e.p(cs.idx("RPI"));
    let vpi = {
        let mi = k.m_delta;
        let (m1_, m2_) = (k.m_proton, k.m_pic);
        let ps = ((mi * mi - (m1_ + m2_) * (m1_ + m2_)) * (mi * mi - (m1_ - m2_) * (m1_ - m2_))).sqrt() / (2.0 * mi);
        ps / k.p0_mev / 1.2
    };
    let maxn = e.p(cs.idx("MAXN")) as i64;

    // ---- 1. virtual pion exchange ----
    let p_ex = e.p(cs.idx("PIRATE")) * dt;
    let mut nex = 0i64;
    let mut busy = vec![false; ncl];
    let (mut nspl, mut nvxl, mut nvyl, mut nvzl) = (vec![0.0; ncl], vec![0.0; ncl], vec![0.0; ncl], vec![0.0; ncl]);
    for &l in &nuc {
        let cnt = (mstart[l + 1] - mstart[l]) as f64;
        for m in mstart[l]..mstart[l + 1] {
            let j = mlist[m];
            nspl[l] += s.sp[j] as f64;
            nvxl[l] += s.vx[j] / cnt;
            nvyl[l] += s.vy[j] / cnt;
            nvzl[l] += s.vz[j] / cnt;
        }
    }
    let tb = e.p(e.k.temp).max(1e-4);
    if p_ex > 0.0 {
        for kk in 0..nn {
            let a_ = nuc[kk];
            if busy[a_] || sub[a_] > SB_N {
                continue;
            }
            if rng.random() >= p_ex {
                continue;
            }
            let mut best = rpi;
            let mut bl: i64 = -1;
            for &b in &nuc {
                if b == a_ || busy[b] || sub[b] > SB_N || anb[b] != anb[a_] {
                    continue;
                }
                let dx = wrap(cx[b] - cx[a_], ww);
                let dy = wrap(cy[b] - cy[a_], hh);
                let dz = wrapz(cz[b] - cz[a_], dd);
                let d = (dx * dx + dy * dy + dz * dz).sqrt();
                if d < best {
                    best = d;
                    bl = b as i64;
                }
            }
            if bl < 0 {
                continue;
            }
            if rng.random() >= (-(best - 20.0) / k.lam_pi_ex()).exp().min(1.0) {
                continue;
            }
            let b_ = bl as usize;
            busy[a_] = true;
            busy[b_] = true;
            let mut kd = SM_PI0;
            let mut pcol = rng.randint(3);
            let mut pq = if rng.random() < 0.5 { FL_U } else { FL_D };
            let mut charged = nucu[a_] != nucu[b_] && rng.random() < 2.0 / 3.0;
            if charged {
                let c3 = [&cx[..], &cy[..], &cz[..]];
                let nv = [&nvxl[..], &nvyl[..], &nvzl[..]];
                let dv = pauli_site(&k, a_, nucu[b_], nspl[a_], b_, &nuc, c3, &nucu, &nspl, nv, ww, hh, dd)
                    + pauli_site(&k, b_, nucu[a_], nspl[b_], a_, &nuc, c3, &nucu, &nspl, nv, ww, hh, dd)
                    - pauli_site(&k, a_, nucu[a_], nspl[a_], b_, &nuc, c3, &nucu, &nspl, nv, ww, hh, dd)
                    - pauli_site(&k, b_, nucu[b_], nspl[b_], a_, &nuc, c3, &nucu, &nspl, nv, ww, hh, dd);
                if dv > 0.0 && rng.random() >= (-dv / tb).exp() {
                    charged = false;
                }
            }
            if charged {
                let (fa, fb);
                if nucu[a_] % NU_ANTI == SB_P {
                    kd = SM_PIP;
                    fa = FL_U;
                    fb = FL_D;
                } else {
                    kd = SM_PIM;
                    fa = FL_D;
                    fb = FL_U;
                }
                let mut ja: i64 = -1;
                for m in mstart[a_]..mstart[a_ + 1] {
                    if s.fl[mlist[m]] == fa {
                        ja = mlist[m] as i64;
                        break;
                    }
                }
                let mut jb: i64 = -1;
                for m in mstart[b_]..mstart[b_ + 1] {
                    if s.fl[mlist[m]] == fb {
                        jb = mlist[m] as i64;
                        break;
                    }
                }
                let cap = s.fl.len();
                s.fl[pyidx(ja, cap)] = fb;
                s.fl[pyidx(jb, cap)] = fa;
                if anb[a_] {
                    kd = if kd == SM_PIP { SM_PIM } else { SM_PIP };
                }
                pcol = s.c[pyidx(ja, cap)];
                pq = if kd == SM_PIP { FL_U } else { FL_D };
                nucu.swap(a_, b_);
            }
            let ux = wrap(cx[b_] - cx[a_], ww) / best;
            let uy = wrap(cy[b_] - cy[a_], hh) / best;
            nex += 1;
            if p_n < pcap {
                pv.x0[p_n] = cx[a_];
                pv.y0[p_n] = cy[a_];
                pv.x1[p_n] = cx[a_] + ux * best;
                pv.y1[p_n] = cy[a_] + uy * best;
                pv.t[p_n] = 0.0;
                pv.l[p_n] = (best / vpi.max(0.5)).max(4.0);
                pv.k[p_n] = kd;
                pv.c[p_n] = pcol;
                pv.q[p_n] = pq;
                pv.ua[p_n] = s.uid[mlist[mstart[a_]]];
                pv.ub[p_n] = s.uid[mlist[mstart[b_]]];
                p_n += 1;
            }
        }
    }
    pv.n = p_n as i64;

    // ---- the nuclear force between baryons ----
    let gpi = e.p(cs.idx("GPI"));
    let lam = k.lam_pi;
    let gamn = if e.p(cs.idx("THERMO")) as i64 == k.th_pair { e.p(cs.idx("GAMN")) } else { 0.0 };
    let sign = if dt > 0.0 { (2.0 * gamn * e.p(e.k.temp).max(0.0) / dt).sqrt() } else { 0.0 };
    if nn > 1 {
        let ncxa: Vec<f64> = nuc.iter().map(|&l| pymod(cx[l], ww)).collect();
        let ncya: Vec<f64> = nuc.iter().map(|&l| pymod(cy[l], hh)).collect();
        let (mut nvxa, mut nvya, mut nvza, mut nsp) = (vec![0.0; nn], vec![0.0; nn], vec![0.0; nn], vec![0.0; nn]);
        for kk in 0..nn {
            let a_ = nuc[kk];
            let cnt = (mstart[a_ + 1] - mstart[a_]) as f64;
            for m in mstart[a_]..mstart[a_ + 1] {
                nvxa[kk] += s.vx[mlist[m]] / cnt;
                nvya[kk] += s.vy[mlist[m]] / cnt;
                nvza[kk] += s.vz[mlist[m]] / cnt;
                nsp[kk] += s.sp[mlist[m]] as f64;
            }
        }
        let mut cl = Cells::default();
        cl.build(&ncxa, &ncya, ww, hh, rpi);
        let (mut fxn, mut fyn, mut fzn) = (vec![0.0; nn], vec![0.0; nn], vec![0.0; nn]);
        let (mut drx, mut dry, mut drz) = (vec![0.0; nn], vec![0.0; nn], vec![0.0; nn]);
        let mut nnd = vec![1e18; nn];
        let mut nnk = vec![-1i64; nn];
        let mut rho = vec![0.0; nn];
        let mut pairs: Vec<(usize, usize, f64)> = Vec::new();
        let p2 = k.p_pn * k.p_pn;
        for kk in 0..nn {
            let a_ = nuc[kk];
            let mut near = Vec::new();
            cl.for_each_near(kk, |k2| near.push(k2));
            for k2 in near {
                if k2 == kk {
                    continue;
                }
                let b_ = nuc[k2];
                let dx = wrap(cx[b_] - cx[a_], ww);
                let dy = wrap(cy[b_] - cy[a_], hh);
                let dz = wrapz(cz[b_] - cz[a_], dd);
                let d = (dx * dx + dy * dy + dz * dz).sqrt();
                if anb[a_] != anb[b_] {
                    if k2 <= kk || d >= rpi || d < 1e-9 {
                        continue;
                    }
                    let f = -gpi * yuk_fold(&k, d, lam).1 * bar_gp[(nucu[a_] % NU_ANTI) as usize] * bar_gp[(nucu[b_] % NU_ANTI) as usize];
                    fxn[kk] += f * dx / d;
                    fyn[kk] += f * dy / d;
                    fzn[kk] += f * dz / d;
                    fxn[k2] -= f * dx / d;
                    fyn[k2] -= f * dy / d;
                    fzn[k2] -= f * dz / d;
                    continue;
                }
                if d < nnd[kk] {
                    nnd[kk] = d;
                    nnk[kk] = k2 as i64;
                }
                if k2 <= kk || d >= rpi {
                    continue;
                }
                let (cpi, cso, c2) = bb_couplings(e, &k, nucu[a_] % NU_ANTI, nucu[b_] % NU_ANTI, nsp[kk] * nsp[k2] > 0.0);
                let (_vs, dvs, _vw, dvw) = sig_ome(&k, d);
                let mut f = -cpi * gpi * yuk_fold(&k, d, lam).1 + cso * (dvs + dvw);
                if c2 > 0.0 {
                    f -= c2 * k.g_2pi * yuk_fold(&k, d, k.lam_2pi).1;
                }
                if d < k.r_rho + 8.0 * k.a_rho && cso == 1.0 {
                    let wr = 1.0 / (1.0 + ((d - k.r_rho) / k.a_rho).exp());
                    rho[kk] += wr;
                    rho[k2] += wr;
                    pairs.push((kk, k2, d));
                }
                if nucu[a_] == nucu[b_] && nsp[kk] * nsp[k2] > 0.0 {
                    let dpx = k.m_nuc * (nvxa[k2] - nvxa[kk]);
                    let dpy = k.m_nuc * (nvya[k2] - nvya[kk]);
                    let dpz = k.m_nuc * (nvza[k2] - nvza[kk]);
                    let g = k.pauli_n * (-d * d / (2.0 * k.q_pn * k.q_pn) - (dpx * dpx + dpy * dpy + dpz * dpz) / (2.0 * p2)).exp();
                    f -= g * d / (k.q_pn * k.q_pn);
                    drx[kk] += g * dpx / p2;
                    dry[kk] += g * dpy / p2;
                    drz[kk] += g * dpz / p2;
                    drx[k2] -= g * dpx / p2;
                    dry[k2] -= g * dpy / p2;
                    drz[k2] -= g * dpz / p2;
                }
                if gamn > 0.0 && d > 1e-9 {
                    let wgt = 1.0 - d / rpi;
                    let vrel = ((nvxa[k2] - nvxa[kk]) * dx + (nvya[k2] - nvya[kk]) * dy + (nvza[k2] - nvza[kk]) * dz) / d;
                    f += gamn * wgt * wgt * vrel - sign * wgt * rng.normal();
                }
                if d > 1e-9 {
                    fxn[kk] += f * dx / d;
                    fyn[kk] += f * dy / d;
                    fzn[kk] += f * dz / d;
                    fxn[k2] -= f * dx / d;
                    fyn[k2] -= f * dy / d;
                    fzn[k2] -= f * dz / d;
                }
            }
        }
        // saturation (three-nucleon repulsion)
        for &(kk, k2, d) in &pairs {
            let ex = sat_dg(rho[kk] - k.rho0_n) + sat_dg(rho[k2] - k.rho0_n);
            if ex <= 0.0 || d < 1e-9 {
                continue;
            }
            let (a_, b_) = (nuc[kk], nuc[k2]);
            let dx = wrap(cx[b_] - cx[a_], ww);
            let dy = wrap(cy[b_] - cy[a_], hh);
            let dz = wrapz(cz[b_] - cz[a_], dd);
            let wr = 1.0 / (1.0 + ((d - k.r_rho) / k.a_rho).exp());
            let f = -k.c3_n * ex * wr * (1.0 - wr) / k.a_rho;
            fxn[kk] += f * dx / d;
            fyn[kk] += f * dy / d;
            fzn[kk] += f * dz / d;
            fxn[k2] -= f * dx / d;
            fyn[k2] -= f * dy / d;
            fzn[k2] -= f * dz / d;
        }
        // zero-point (localization) energy
        let czp = k.zp_n * k.hbar * k.hbar / (2.0 * 3.0);
        for kk in 0..nn {
            let k2 = nnk[kk];
            if k2 < 0 || nnd[kk] >= rpi {
                continue;
            }
            let k2 = k2 as usize;
            let (a_, b_) = (nuc[kk], nuc[k2]);
            let dx = wrap(cx[b_] - cx[a_], ww);
            let dy = wrap(cy[b_] - cy[a_], hh);
            let dz = wrapz(cz[b_] - cz[a_], dd);
            let d = nnd[kk];
            let t = d * d + k.a_zpn * k.a_zpn;
            let f = -2.0 * czp * d / (t * t);
            if d > 1e-9 {
                fxn[kk] += f * dx / d;
                fyn[kk] += f * dy / d;
                fzn[kk] += f * dz / d;
                fxn[k2] -= f * dx / d;
                fyn[k2] -= f * dy / d;
                fzn[k2] -= f * dz / d;
            }
        }
        for kk in 0..nn {
            let a_ = nuc[kk];
            for m in mstart[a_]..mstart[a_ + 1] {
                let j = mlist[m];
                s.vx[j] += fxn[kk] / 3.0 * dt;
                s.vy[j] += fyn[kk] / 3.0 * dt;
                s.vz[j] += fzn[kk] / 3.0 * dt;
                if drx[kk] != 0.0 || dry[kk] != 0.0 || drz[kk] != 0.0 {
                    let xx = pymod(s.x[j] + drx[kk] * dt, ww);
                    let yy = pymod(s.y[j] + dry[kk] * dt, hh);
                    s.x[j] = if xx >= ww { xx - ww } else { xx };
                    s.y[j] = if yy >= hh { yy - hh } else { yy };
                    s.z[j] = modz(s.z[j] + drz[kk] * dt, dd);
                }
            }
        }
    }

    // ---- Coulomb between charged hadrons ----
    if e.p(cs.idx("EMHAD")) > 0.5 {
        let mut qh = vec![0.0; ncl];
        for i in 0..n {
            let q3 = qf3[s.fl[i] as usize];
            qh[lb.label[i] as usize] += (if s.a[i] != 0 { -q3 } else { q3 }) / 3.0;
        }
        let chl: Vec<usize> = (0..ncl).filter(|&l| qh[l].abs() > 0.01).collect();
        let (mut fxc, mut fyc, mut fzc) = (vec![0.0; ncl], vec![0.0; ncl], vec![0.0; ncl]);
        hadron_coulomb(&k, &chl, [&cx, &cy, &cz], &qh, ww, hh, dd, [&mut fxc, &mut fyc, &mut fzc]);
        for i in 0..n {
            let l = lb.label[i] as usize;
            if fxc[l] != 0.0 || fyc[l] != 0.0 || fzc[l] != 0.0 {
                let sz = (mstart[l + 1] - mstart[l]) as f64;
                s.vx[i] += fxc[l] / sz * dt;
                s.vy[i] += fyc[l] / sz * dt;
                s.vz[i] += fzc[l] / sz * dt;
            }
        }
    }

    // ---- 2. real pion absorption ----
    let mut dead = vec![false; n];
    let mut ndead = 0usize;
    let mut absorbed = 0i64;
    let tabs = e.p(cs.idx("TABS"));
    for l in 0..ncl {
        if kinds[l] != K_MULTI {
            continue;
        }
        let (mut qb, mut nqq, mut nab, mut nu_q) = (usize::MAX, 0, 0, 0);
        for m in mstart[l]..mstart[l + 1] {
            let j = mlist[m];
            if s.a[j] != 0 {
                nab += 1;
                qb = j;
            } else {
                nqq += 1;
                if s.fl[j] == FL_U {
                    nu_q += 1;
                }
            }
        }
        if nab != 1 || nqq < 4 || s.age[qb] < tabs {
            continue;
        }
        let nu_after = nu_q - if s.fl[qb] == FL_U { 1 } else { 0 };
        if nqq == 4 && !(1..=2).contains(&nu_after) {
            continue;
        }
        let mut tgt: i64 = -1;
        let mut bestd = 1e9;
        for m in mstart[l]..mstart[l + 1] {
            let j = mlist[m];
            if s.a[j] == 0 && s.c[j] == s.c[qb] && s.fl[j] == s.fl[qb] {
                let dx = wrap(s.x[j] - s.x[qb], ww);
                let dy = wrap(s.y[j] - s.y[qb], hh);
                let dz = wrapz(s.z[j] - s.z[qb], dd);
                let d = dx * dx + dy * dy + dz * dz;
                if d < bestd {
                    bestd = d;
                    tgt = j as i64;
                }
            }
        }
        if tgt < 0 || e.bond_of(tgt) >= 0 || e.bond_of(qb as i64) >= 0 {
            continue;
        }
        let tgt = tgt as usize;
        let px = s.vx[tgt] + s.vx[qb];
        let py = s.vy[tgt] + s.vy[qb];
        let pz = s.vz[tgt] + s.vz[qb];
        let rest = (mstart[l + 1] - mstart[l] - 2) as f64;
        for m in mstart[l]..mstart[l + 1] {
            let j = mlist[m];
            if j != tgt && j != qb {
                s.vx[j] += px / rest;
                s.vy[j] += py / rest;
                s.vz[j] += pz / rest;
            }
        }
        dead[tgt] = true;
        dead[qb] = true;
        ndead += 2;
        absorbed += 1;
        if f_n < fcap {
            fx.x[f_n] = s.x[qb];
            fx.y[f_n] = s.y[qb];
            fx.t[f_n] = 0.0;
            fx.c[f_n] = s.fl[qb];
            fx.k[f_n] = k.fx_pi_abs;
            f_n += 1;
        }
    }

    // ---- 3. Delta -> N + real pion ----
    // born: (x, y, z, vx, vy, vz) and (c, a, f, s)
    let mut born: Vec<([f64; 6], [i64; 4])> = Vec::new();
    let mut ndec = 0i64;
    let mut done = vec![false; ncl];
    let pirate = e.p(cs.idx("PIRATE"));
    let vmax = e.p(cs.idx("VMAX"));
    for kk in 0..nn {
        let a_ = nuc[kk];
        let sa = sub[a_];
        if !(SB_DPP..=SB_DM).contains(&sa) {
            continue;
        }
        if rng.random() >= pirate * dt {
            continue;
        }
        if n as i64 - ndead as i64 + born.len() as i64 + 2 > maxn {
            break;
        }
        let (mut ux, mut uy, mut uz) = rand_dir(rng, dd);
        let m0 = mstart[a_];
        let qi;
        let fnew;
        if sa == SB_DPP || sa == SB_DM {
            qi = mlist[m0 + ((rng.random() * 3.0) as i64 % 3) as usize];
            fnew = if sa == SB_DPP { FL_D } else { FL_U };
        } else if rng.random() < 2.0 / 3.0 {
            qi = mlist[m0 + ((rng.random() * 3.0) as i64 % 3) as usize];
            fnew = s.fl[qi];
        } else {
            let want = if sa == SB_DP { FL_U } else { FL_D };
            let mut q_ = mlist[m0];
            for m in m0..mstart[a_ + 1] {
                if s.fl[mlist[m]] == want {
                    q_ = mlist[m];
                    break;
                }
            }
            qi = q_;
            fnew = 1 - want;
        }
        let ida = [mlist[m0], mlist[m0 + 1], mlist[m0 + 2]];
        let r0 = hadron_energy(e, s, hm3(&ida));
        let (ek, px_, py_, pz_) = ms(e, s, &ida);
        let pxm = px_ * k.p0_mev;
        let pym = py_ * k.p0_mev;
        let pzm = pz_ * k.p0_mev;
        let f_old = s.fl[qi];
        let s_old = s.sp[qi];
        s.fl[qi] = fnew;
        let mut same = true;
        for m in m0..mstart[a_ + 1] {
            if s.sp[mlist[m]] != s.sp[qi] {
                same = false;
            }
        }
        if same {
            s.sp[qi] = -s.sp[qi];
        }
        let rn = hadron_energy(e, s, hm3(&ida));
        let mnq = e.lk.species_mass(hm3(&ida), s.a, s.fl, s.sp);
        let mn = mnq * k.e0_mev;
        let et = (r0 + ek - (rn - mnq)) * k.e0_mev;
        let ms2 = et * et - pxm * pxm - pym * pym - pzm * pzm;
        let mpi = if f_old == fnew { k.m_pi0 } else { k.m_pic };
        if ms2 <= (mn + mpi) * (mn + mpi) {
            s.fl[qi] = f_old;
            s.sp[qi] = s_old;
            continue;
        }
        let msv = ms2.sqrt();
        if msv > DELTA_MAX_MEV {
            // a stretched, highly excited remnant (a collider string) is a
            // string, not a Delta resonance: it breaks by the string rules
            s.fl[qi] = f_old;
            s.sp[qi] = s_old;
            continue;
        }
        let ps = ((ms2 - (mn + mpi) * (mn + mpi)) * (ms2 - (mn - mpi) * (mn - mpi))).sqrt() / (2.0 * msv);
        let eps = (ps * ps + mpi * mpi).sqrt();
        let bx = pxm / et;
        let by = pym / et;
        let bz = pzm / et;
        let b2 = bx * bx + by * by + bz * bz;
        let gm = et / msv;
        let un = k.mq_e0.sqrt() / mn;
        let upi = k.mq_e0.sqrt() / mpi;
        let vc = 0.999 * vmax;
        let vcap2 = vc * vc;
        let mut fit = false;
        let (mut qx, mut qy, mut qz) = (0.0, 0.0, 0.0);
        for tr in 0..8 {
            if tr > 0 {
                let r = rand_dir(rng, dd);
                ux = r.0;
                uy = r.1;
                uz = r.2;
            }
            let bp = ps * (bx * ux + by * uy + bz * uz);
            let cf = (if b2 > 1e-14 { (gm - 1.0) * bp / b2 } else { 0.0 }) + gm * eps;
            qx = ps * ux + cf * bx;
            qy = ps * uy + cf * by;
            qz = ps * uz + cf * bz;
            let sq = |v: f64| v * v;
            if (qx * qx + qy * qy + qz * qz) * upi * upi < vcap2
                && (sq(pxm - qx) + sq(pym - qy) + sq(pzm - qz)) * un * un < vcap2
            {
                fit = true;
                break;
            }
        }
        if !fit {
            s.fl[qi] = f_old;
            s.sp[qi] = s_old;
            continue;
        }
        for &q in &ida {
            s.vx[q] = (pxm - qx) * un;
            s.vy[q] = (pym - qy) * un;
            s.vz[q] = (pzm - qz) * un;
        }
        done[a_] = true;
        let off = rad[a_] + 7.0;
        let pcx = cx[a_] + ux * off;
        let pcy = cy[a_] + uy * off;
        let pcz = cz[a_] + uz * off;
        let (wx, wy, wz);
        if uz.abs() < 0.9 {
            let wn = (ux * ux + uy * uy).sqrt();
            wx = -uy / wn;
            wy = ux / wn;
            wz = 0.0;
        } else {
            let wn = (uy * uy + uz * uz).sqrt();
            wx = 0.0;
            wy = -uz / wn;
            wz = uy / wn;
        }
        let v3 = [qx * upi, qy * upi, qz * upi];
        born.push(([pcx - wx * k.pi_half, pcy - wy * k.pi_half, pcz - wz * k.pi_half, v3[0], v3[1], v3[2]],
                   [s.c[qi], s.a[qi], f_old, s_old]));
        born.push(([pcx + wx * k.pi_half, pcy + wy * k.pi_half, pcz + wz * k.pi_half, v3[0], v3[1], v3[2]],
                   [s.c[qi], 1 - s.a[qi], fnew, -s_old]));
        ndec += 1;
        if f_n < fcap {
            fx.x[f_n] = pymod(pcx, ww);
            fx.y[f_n] = pymod(pcy, hh);
            fx.t[f_n] = 0.0;
            fx.c[f_n] = s.fl[qi];
            fx.k[f_n] = k.fx_pi_emit;
            f_n += 1;
        }
    }

    // ---- 4. pi0 -> gamma gamma ----
    let p_gam = e.p(cs.idx("GAMRATE")) * dt;
    let mut ngd = 0i64;
    if p_gam > 0.0 {
        for l in 0..ncl {
            if kinds[l] != K_MESON || sub[l] != SM_PI0 {
                continue;
            }
            let i0 = mlist[mstart[l]];
            let i1 = mlist[mstart[l] + 1];
            if dead[i0] || dead[i1] || e.bond_of(i0 as i64) >= 0 || e.bond_of(i1 as i64) >= 0 {
                continue;
            }
            if rng.random() >= p_gam {
                continue;
            }
            let pair = [i0 as i64, i1 as i64, -1];
            let exc = hadron_energy(e, s, pair) - e.lk.species_mass(pair, s.a, s.fl, s.sp);
            if exc * k.e0_mev > 30.0 {
                continue;
            }
            dead[i0] = true;
            dead[i1] = true;
            ndead += 2;
            ngd += 1;
            let mx = s.x[i0] + 0.5 * wrap(s.x[i1] - s.x[i0], ww);
            let my = s.y[i0] + 0.5 * wrap(s.y[i1] - s.y[i0], hh);
            let mz = s.z[i0] + 0.5 * wrapz(s.z[i1] - s.z[i0], dd);
            let (ek_, qx_, qy_, qz_) = ms(e, s, &[i0, i1]);
            let et = hadron_energy(e, s, pair) + ek_;
            emit_photon_pair_rel(ph, rng, k.c_light, mx, my, mz, qx_, qy_, qz_, et, ww, hh, dd);
            if f_n < fcap {
                fx.x[f_n] = pymod(mx, ww);
                fx.y[f_n] = pymod(my, hh);
                fx.t[f_n] = 0.0;
                fx.c[f_n] = 0;
                fx.k[f_n] = k.fx_gam_emit;
                f_n += 1;
            }
        }
    }

    // ---- 5. M1 radiative decays: Delta+/0 -> N gamma, rho -> pi gamma ----
    let p_m1 = e.p(cs.idx("M1RATE")) * dt;
    let mut nm1 = 0i64;
    let phcap = ph.x.len() as i64;
    if p_m1 > 0.0 {
        for l in 0..ncl {
            let s_ = sub[l];
            if done[l] {
                continue;
            }
            if !(((kinds[l] == K_BARYON || kinds[l] == K_ANTIBARYON) && (s_ == SB_DP || s_ == SB_D0))
                || (kinds[l] == K_MESON && (SM_RHOP..=SM_RHO0).contains(&s_)))
            {
                continue;
            }
            let sz = mstart[l + 1] - mstart[l];
            let alive = (mstart[l]..mstart[l + 1]).all(|m| !dead[mlist[m]]);
            if !alive || rng.random() >= p_m1 * (if kinds[l] == K_MESON { k.m1_rho_rel } else { 1.0 }) {
                continue;
            }
            let j = mlist[mstart[l] + ((rng.random() * sz as f64) as i64 % sz as i64) as usize];
            let idx: Vec<usize> = (0..sz).map(|m| mlist[mstart[l] + m]).collect();
            let m3 = [idx[0] as i64, idx[1] as i64, if sz == 3 { idx[2] as i64 } else { -1 }];
            let (ek, px_, py_, pz_) = ms(e, s, &idx);
            let r0 = hadron_energy(e, s, m3);
            let et = (r0 + ek) * k.e0_mev;
            let pxm = px_ * k.p0_mev;
            let pym = py_ * k.p0_mev;
            let pzm = pz_ * k.p0_mev;
            let ms2 = et * et - pxm * pxm - pym * pym - pzm * pzm;
            s.sp[j] = -s.sp[j];
            let r1 = hadron_energy(e, s, m3);
            let rf = r1 * k.e0_mev;
            if ms2 <= rf * rf {
                s.sp[j] = -s.sp[j];
                continue;
            }
            let msv = ms2.sqrt();
            let ks = (ms2 - rf * rf) / (2.0 * msv);
            let (ux, uy, uz) = rand_dir(rng, dd);
            let bx = pxm / et;
            let by = pym / et;
            let bz = pzm / et;
            let b2 = bx * bx + by * by + bz * bz;
            let gm = et / msv;
            let bp = ks * (bx * ux + by * uy + bz * uz);
            let eg = gm * (ks + bp);
            let cf = (if b2 > 1e-14 { (gm - 1.0) * bp / b2 } else { 0.0 }) + gm * ks;
            let gx = ks * ux + cf * bx;
            let gy = ks * uy + cf * by;
            let gz = ks * uz + cf * bz;
            if ph.n >= phcap {
                s.sp[j] = -s.sp[j];
                continue;
            }
            if !setm(e, s, &idx, (et - eg) / k.e0_mev - r1, (pxm - gx) / k.p0_mev, (pym - gy) / k.p0_mev, (pzm - gz) / k.p0_mev) {
                s.sp[j] = -s.sp[j];
                continue;
            }
            nm1 += 1;
            let q = ph.n as usize;
            if (q as i64) < phcap {
                let gn = (gx * gx + gy * gy + gz * gz).sqrt();
                let (dx_, dy_, dz_) = (gx / gn, gy / gn, gz / gn);
                ph.x[q] = pymod(cx[l] + dx_ * (rad[l] + 3.0), ww);
                ph.y[q] = pymod(cy[l] + dy_ * (rad[l] + 3.0), hh);
                ph.z[q] = modz(cz[l] + dz_ * (rad[l] + 3.0), dd);
                ph.px[q] = gx / k.p0_mev;
                ph.py[q] = gy / k.p0_mev;
                ph.pz[q] = gz / k.p0_mev;
                ph.t[q] = 0.0;
                ph.n = q as i64 + 1;
            }
            if f_n < fcap {
                fx.x[f_n] = pymod(cx[l], ww);
                fx.y[f_n] = pymod(cy[l], hh);
                fx.t[f_n] = 0.0;
                fx.c[f_n] = 0;
                fx.k[f_n] = k.fx_gam_emit;
                f_n += 1;
            }
        }
    }

    // ---- 5b. E1 radiative de-excitation ----
    let mut ne1 = 0i64;
    if p_m1 > 0.0 {
        for l in 0..ncl {
            if done[l] || !(kinds[l] == K_MESON || kinds[l] == K_BARYON || kinds[l] == K_ANTIBARYON) {
                continue;
            }
            let sz = mstart[l + 1] - mstart[l];
            if sz != 2 && sz != 3 {
                continue;
            }
            if (mstart[l]..mstart[l + 1]).any(|m| dead[mlist[m]]) {
                continue;
            }
            let idx: Vec<usize> = (0..sz).map(|m| mlist[mstart[l] + m]).collect();
            let m3 = [idx[0] as i64, idx[1] as i64, if sz == 3 { idx[2] as i64 } else { -1 }];
            let r0 = hadron_energy(e, s, m3);
            let mg = e.lk.species_mass(m3, s.a, s.fl, s.sp);
            if (r0 - mg) * k.e0_mev > k.e1_max {
                continue;
            }
            let (mut dxs, mut dys, mut dzs, mut qs_) = (0.0, 0.0, 0.0, 0.0);
            let (mut rxs, mut rys, mut rzs) = (0.0, 0.0, 0.0);
            let szf = sz as f64;
            for &j in &idx {
                let qj = qf3[s.fl[j] as usize] / 3.0 * (if s.a[j] == 1 { -1.0 } else { 1.0 });
                let ox = wrap(s.x[j] - s.x[idx[0]], ww);
                let oy = wrap(s.y[j] - s.y[idx[0]], hh);
                let oz = wrapz(s.z[j] - s.z[idx[0]], dd);
                dxs += qj * ox;
                dys += qj * oy;
                dzs += qj * oz;
                qs_ += qj;
                rxs += ox / szf;
                rys += oy / szf;
                rzs += oz / szf;
            }
            dxs -= qs_ * rxs;
            dys -= qs_ * rys;
            dzs -= qs_ * rzs;
            let d2 = (dxs * dxs + dys * dys + dzs * dzs) * (k.l0_fm * k.l0_fm);
            let (ek, px_, py_, pz_) = ms(e, s, &idx);
            let et = (r0 + ek) * k.e0_mev;
            let pxm = px_ * k.p0_mev;
            let pym = py_ * k.p0_mev;
            let pzm = pz_ * k.p0_mev;
            let ms2 = et * et - pxm * pxm - pym * pym - pzm * pzm;
            let rf = mg * k.e0_mev;
            if ms2 <= rf * rf {
                continue;
            }
            let msv = ms2.sqrt();
            if msv - rf < k.e1_min || msv - rf > k.e1_max {
                continue;
            }
            let mut ks = (ms2 - rf * rf) / (2.0 * msv);
            let t = ks / k.hbarc_mevfm;
            let g_e1 = 4.0 * k.alpha_em / 3.0 * (t * t * t) * d2 * k.hbarc_mevfm;
            if rng.random() >= p_m1 * (g_e1 / k.m1_ref).powf(k.em_exp) {
                continue;
            }
            if ph.n >= phcap {
                continue;
            }
            let mut ok = false;
            let (mut gx, mut gy, mut gz) = (0.0, 0.0, 0.0);
            for _ in 0..4 {
                let (ux, uy, uz) = rand_dir(rng, dd);
                let bx = pxm / et;
                let by = pym / et;
                let bz = pzm / et;
                let b2 = bx * bx + by * by + bz * bz;
                let gm = et / msv;
                let bp = ks * (bx * ux + by * uy + bz * uz);
                let eg = gm * (ks + bp);
                let cf = (if b2 > 1e-14 { (gm - 1.0) * bp / b2 } else { 0.0 }) + gm * ks;
                gx = ks * ux + cf * bx;
                gy = ks * uy + cf * by;
                gz = ks * uz + cf * bz;
                if setm(e, s, &idx, (et - eg) / k.e0_mev - r0, (pxm - gx) / k.p0_mev, (pym - gy) / k.p0_mev, (pzm - gz) / k.p0_mev) {
                    ok = true;
                    break;
                }
                ks *= 0.5;
            }
            if !ok || ks < 0.5 * k.e1_min {
                continue;
            }
            ne1 += 1;
            let q = ph.n as usize;
            let gn = (gx * gx + gy * gy + gz * gz).sqrt();
            ph.x[q] = pymod(cx[l] + gx / gn * (rad[l] + 3.0), ww);
            ph.y[q] = pymod(cy[l] + gy / gn * (rad[l] + 3.0), hh);
            ph.z[q] = modz(cz[l] + gz / gn * (rad[l] + 3.0), dd);
            ph.px[q] = gx / k.p0_mev;
            ph.py[q] = gy / k.p0_mev;
            ph.pz[q] = gz / k.p0_mev;
            ph.t[q] = 0.0;
            ph.n = q as i64 + 1;
            if f_n < fcap {
                fx.x[f_n] = pymod(cx[l], ww);
                fx.y[f_n] = pymod(cy[l], hh);
                fx.t[f_n] = 0.0;
                fx.c[f_n] = 0;
                fx.k[f_n] = k.fx_gam_emit;
                f_n += 1;
            }
        }
    }
    // (6. weak decays: the W-boson layer does them in the string-flip model)
    fx.n = f_n as i64;

    // ---- compact and append ----
    let mut w = n;
    if ndead > 0 {
        let mut newidx = vec![-1i64; n];
        w = 0;
        for i in 0..n {
            if dead[i] {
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
            }
            w += 1;
        }
        let g = gl.n as usize;
        let mut gw = 0usize;
        for q in 0..g {
            let ia = newidx[gl.a[q] as usize];
            let ib = newidx[gl.b[q] as usize];
            if ia >= 0 && ib >= 0 {
                gl.a[gw] = ia;
                gl.b[gw] = ib;
                gl.t[gw] = gl.t[q];
                gl.ca[gw] = gl.ca[q];
                gl.cb[gw] = gl.cb[q];
                gw += 1;
            }
        }
        gl.n = gw as i64;
    }
    for (fv, iv) in &born {
        let mut ex = pymod(fv[0], ww);
        let mut ey = pymod(fv[1], hh);
        if ex >= ww {
            ex -= ww;
        }
        if ey >= hh {
            ey -= hh;
        }
        s.x[w] = ex;
        s.y[w] = ey;
        s.z[w] = modz(fv[2], dd);
        s.vx[w] = fv[3];
        s.vy[w] = fv[4];
        s.vz[w] = fv[5];
        s.c[w] = iv[0];
        s.a[w] = iv[1];
        s.fl[w] = iv[2];
        s.sp[w] = iv[3];
        s.uid[w] = *uidc;
        *uidc += 1;
        s.age[w] = 0.0;
        s.hg[w] = -1;
        w += 1;
    }
    out[0] = w as i64;
    out[1] = nex;
    out[2] = absorbed;
    out[3] = ndec;
    out[4] = ngd;
    out[5] = nm1;
    out[6] = 0;
    out[7] = 0;
    out[8] = ne1;
    ncl
}

impl C {
    /// The range of the drawn exchange's distance factor (kernels' lam = 10
    /// before the force section resets it).
    fn lam_pi_ex(&self) -> f64 {
        10.0
    }
}

#[cfg(test)]
mod near_pairs_tests {
    use super::near_pairs;
    use crate::pymath::{wrap, wrapz};

    /// near_pairs holds every pair closer than rmin (periodic), in flat and
    /// 3-D boxes, big boxes and boxes with fewer than 3 cells on an axis.
    #[test]
    fn finds_every_close_pair() {
        let mut st: u64 = 12345;
        let mut rnd = move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st >> 11) as f64 / (1u64 << 53) as f64
        };
        for &(w, h, d, n) in &[(2400.0, 1848.0, 780.0, 300), (800.0, 520.0, 0.0, 400), (50.0, 900.0, 30.0, 200), (60.0, 60.0, 60.0, 80)] {
            let r = 20.0;
            let x: Vec<f64> = (0..n).map(|_| rnd() * w).collect();
            let y: Vec<f64> = (0..n).map(|_| rnd() * h).collect();
            let z: Vec<f64> = (0..n).map(|_| if d > 0.0 { rnd() * d } else { 0.0 }).collect();
            let got: std::collections::HashSet<(usize, usize)> = near_pairs(&x, &y, &z, w, h, d, r).into_iter().collect();
            for i in 0..n {
                for j in i + 1..n {
                    let (dx, dy, dz) = (wrap(x[j] - x[i], w), wrap(y[j] - y[i], h), wrapz(z[j] - z[i], d));
                    if dx * dx + dy * dy + dz * dz < r * r {
                        assert!(got.contains(&(i, j)), "missed pair {i} {j} in box {w}x{h}x{d}");
                    }
                }
            }
        }
    }
}

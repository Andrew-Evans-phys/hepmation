//! weak.Decays.decay_hadrons: which hadrons decay this step and by what.
//! `plan` finds every hadron (string-flip groups), its rate (the channel
//! tables; for nucleons the beta-decay rate of the nucleus they are in; for an
//! excited hadron the strong channels its whole rest energy opens), draws the
//! decays with time dilation and lists them as jobs by uid. `run_job` carries
//! one out (exec::execute); a gluon channel goes back to the caller, whose
//! collider makes the gluon loop.

use super::exec::{execute, World};
use super::levels;
use super::mixing::{b_flip, k_flavor, k_flip, Cx, MixCfg};
use super::tables::{
    ckm2, gamma_sl, kappa_n, lowest, total_rate, weights, Channel, DecayTables, Kind, Tables, FL_B, FL_C, FL_D, FL_U,
    KEY_B, LEPTON_CONJ, LE_EM, LE_EP, LE_NU, ME_REAL, Q, SB_DM, SB_DPP, SB_N, SB_P,
};
use crate::em::pions::yuk_fold_w;
use crate::pymath::{cpow, np_sum, pymod};
use crate::sort::argsort_numba;
use crate::strong::energy::hadron_energy;
use crate::strong::env::{Env, St};
use crate::strong::kinematics::{motion_state, Kind as GKind};
use crate::strong::numba_rng::NumbaRng;
use hepmation_core::units::E0_MEV;
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

pub const EXC_MIN: f64 = 30.0;
pub const R_NUC: f64 = 45.0;
const A_C: f64 = 0.711;
const A_SYM: f64 = 23.7;
const A_P: f64 = 11.18;
const ALPHA_EM: f64 = 1.0 / 137.035999;
const G_F: f64 = super::tables::G_F;

/// Measured M(A, Z) - M(A, Z + 1) (MeV) for light isobars (weak.Q_ISOBAR).
const Q_ISOBAR: [((i64, i64), f64); 30] = [
    ((3, 1), 0.0186), ((6, 2), 3.505), ((6, 3), -4.288), ((7, 3), -0.862), ((8, 3), 16.004),
    ((8, 4), -17.979), ((9, 3), 13.606), ((9, 4), -1.068), ((10, 4), 0.556), ((10, 5), -3.648),
    ((11, 4), 11.509), ((11, 5), -1.982), ((12, 5), 13.369), ((12, 6), -17.338), ((13, 5), 13.437),
    ((13, 6), -2.220), ((14, 6), 0.156), ((14, 7), -5.144), ((15, 6), 9.772), ((15, 7), -2.754),
    ((16, 7), 10.421), ((16, 8), -15.417), ((17, 7), 8.68), ((17, 8), -2.761), ((18, 8), -1.656),
    ((18, 9), -4.444), ((19, 8), 4.821), ((19, 9), -3.239), ((20, 9), 7.025), ((20, 10), -13.892),
];

fn q_isobar(a: i64, z: i64) -> Option<f64> {
    Q_ISOBAR.iter().find(|(k, _)| *k == (a, z)).map(|(_, v)| *v)
}

/// weak.semf_b: the Z-dependent part of the binding energy (MeV).
pub fn semf_b(a: i64, z: i64) -> f64 {
    if a <= 1 {
        return 0.0;
    }
    let n = a - z;
    let af = a as f64;
    let mut b = -A_C * z as f64 * (z - 1) as f64 / cpow(af, 1.0 / 3.0) - A_SYM * ((n - z) * (n - z)) as f64 / af;
    if z.rem_euclid(2) == 0 && n.rem_euclid(2) == 0 {
        b += A_P / af.sqrt();
    } else if z.rem_euclid(2) == 1 && n.rem_euclid(2) == 1 {
        b -= A_P / af.sqrt();
    }
    b
}

/// weak.beta_shift
pub fn beta_shift(a: i64, z: i64, to_proton: bool, mp: f64, mn: f64) -> f64 {
    if to_proton {
        if let Some(q) = q_isobar(a, z) {
            return q + ME_REAL - (mn - mp);
        }
        return semf_b(a, z + 1) - semf_b(a, z);
    }
    if let Some(q) = q_isobar(a, z - 1) {
        return -q - ME_REAL - (mp - mn);
    }
    semf_b(a, z - 1) - semf_b(a, z)
}

/// weak.ec_width (GeV)
pub fn ec_width(z: i64, n_k: i64, q: f64, m_l: f64) -> f64 {
    if q <= 0.0 || n_k <= 0 || z <= 0 {
        return 0.0;
    }
    let zam = z as f64 * ALPHA_EM * m_l * 1e-3;
    cpow(G_F, 2.0) * ckm2(FL_U, FL_D) * kappa_n() / (2.0 * PI) * n_k as f64 * cpow(zam, 3.0) / PI
        * cpow(q * 1e-3, 2.0)
}

/// kernels.hadron_list: members (third -1 for a meson) and key of every
/// string-flip hadron, in order of hadron id.
pub fn hadron_list(e: &Env, s: &St) -> (Vec<[i64; 3]>, Vec<i64>) {
    let n = s.n;
    let mut ids = Vec::new();
    argsort_numba(&s.hg[..n], &mut ids);
    let (mut hm, mut hk) = (Vec::new(), Vec::new());
    let cap = n / 2 + 1;
    let mut q = 0;
    while q < n {
        let h = s.hg[ids[q]];
        if h < 0 {
            q += 1;
            continue;
        }
        let mut r = q;
        while r < n && s.hg[ids[r]] == h {
            r += 1;
        }
        let sz = r - q;
        if (sz == 2 || sz == 3) && hm.len() < cap {
            let m = [ids[q] as i64, ids[q + 1] as i64, if sz == 3 { ids[q + 2] as i64 } else { -1 }];
            let mut k = e.lk.species_id(m, s.a, s.fl, s.sp) as i64;
            if sz == 3 {
                k += if s.a[m[0] as usize] == 1 { 200 } else { 100 };
            }
            hm.push(m);
            hk.push(k);
        }
        q = r;
    }
    (hm, hk)
}

/// fast.components: connected components numbered by lowest member.
fn components(adj: &[Vec<bool>], comp: &mut [i64]) -> i64 {
    let n = adj.len();
    let mut stack = vec![0usize; n];
    let mut c = 0;
    for k in 0..n {
        if comp[k] >= 0 {
            continue;
        }
        comp[k] = c;
        let mut sp = 1;
        stack[0] = k;
        while sp > 0 {
            sp -= 1;
            let j = stack[sp];
            for m in 0..n {
                if adj[j][m] && comp[m] < 0 {
                    comp[m] = c;
                    stack[sp] = m;
                    sp += 1;
                }
            }
        }
        c += 1;
    }
    c
}

/// Settings decay_hadrons reads from the Sim's parameters.
pub struct Params {
    pub pi_rate: f64,
    pub sigma_s: f64,
    pub r_break: f64,
    pub max_n: usize,
    pub r_pi: f64,
    pub g_pi: f64,
}

/// Output of nucleon_rates, one entry per nucleon.
pub(crate) struct NucRates {
    pub(crate) rate: Vec<f64>,
    pub(crate) shift: Vec<f64>,
    pub(crate) extra: Vec<f64>,
    pub(crate) comp: Vec<i64>,
    pub(crate) ec: Vec<f64>,
}

/// weak.Decays.nucleon_rates for nucleons hm (keys hk as matter: KEY_B + SB_P/N).
#[allow(clippy::too_many_arguments)]
pub(crate) fn nucleon_rates(e: &Env, s: &St, rt: &DecayTables, p: &Params, hm: &[[i64; 3]], hk: &[i64], n1s: &[i64]) -> NucRates {
    let (w, h, d) = (e.w(), e.h(), e.d());
    let c = &e.k.all;
    let n = hk.len();
    let dzf = |x: f64| if d <= 0.0 { x * 0.0 } else { pymod(x + d / 2.0, d) - d / 2.0 };
    let (mut cx, mut cy, mut cz) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let (mut ux, mut uy, mut uz, mut sp) = (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for col in 0..3 {
        for k in 0..n {
            let j = hm[k][col] as usize;
            let i0 = hm[k][0] as usize;
            let (x0, y0, z0) = (s.x[i0], s.y[i0], s.z[i0]);
            cx[k] += (x0 + pymod(s.x[j] - x0 + w / 2.0, w) - w / 2.0) / 3.0;
            cy[k] += (y0 + pymod(s.y[j] - y0 + h / 2.0, h) - h / 2.0) / 3.0;
            cz[k] += (z0 + dzf(s.z[j] - z0)) / 3.0;
            ux[k] += s.vx[j] / 3.0;
            uy[k] += s.vy[j] / 3.0;
            uz[k] += s.vz[j] / 3.0;
            sp[k] += s.sp[j] as f64;
        }
    }
    let iso: Vec<i64> = hk.iter().map(|&k| k - KEY_B).collect();
    let mut dm = vec![vec![0.0f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                dm[i][j] = f64::INFINITY;
                continue;
            }
            let dx = pymod(cx[j] - cx[i] + w / 2.0, w) - w / 2.0;
            let dy = pymod(cy[j] - cy[i] + h / 2.0, h) - h / 2.0;
            let dz = dzf(cz[j] - cz[i]);
            dm[i][j] = (dx * dx + dy * dy + dz * dz).sqrt();
        }
    }
    let mut comp = vec![-1i64; n];
    let adj: Vec<Vec<bool>> = dm.iter().map(|r| r.iter().map(|&x| x < R_NUC).collect()).collect();
    let nc = components(&adj, &mut comp) as usize;
    let (mut zc, mut ac) = (vec![0.0f64; nc], vec![0i64; nc]);
    for k in 0..n {
        zc[comp[k] as usize] += if iso[k] == SB_P { 1.0 } else { 0.0 };
        ac[comp[k] as usize] += 1;
    }
    let a_: Vec<i64> = comp.iter().map(|&k| ac[k as usize]).collect();
    let z_: Vec<i64> = comp.iter().map(|&k| zc[k as usize] as i64).collect();
    let (mp, mn) = (e.lk.bar_m[SB_P as usize], e.lk.bar_m[SB_N as usize]);
    let shift: Vec<f64> = (0..n)
        .map(|k| if a_[k] > 1 { beta_shift(a_[k], z_[k], iso[k] == SB_N, mp, mn) } else { 0.0 })
        .collect();
    let lam = c.get("LAM_PI");
    let w_ms = c.get("W_MS");
    let yuk = |r: f64| -p.g_pi * yuk_fold_w(w_ms, r, lam).0;
    let y_rpi = yuk(p.r_pi);
    let (m_nuc, pauli_n, q_pn, p_pn) = (c.get("M_NUC"), c.get("PAULI_N"), c.get("Q_PN"), c.get("P_PN"));
    let (aem, r_ch, ch_s) = (c.get("AEM_HBARC"), c.get("R_CH"), c.get("CH_S"));
    let mut vy = vec![vec![0.0f64; n]; n];
    let mut pauli = vec![vec![0.0f64; n]; n];
    let mut coul = vec![vec![0.0f64; n]; n];
    let mut par = vec![vec![false; n]; n];
    for i in 0..n {
        for j in 0..n {
            let dd = dm[i][j];
            vy[i][j] = if dd < p.r_pi { yuk(dd) - y_rpi } else { 0.0 };
            par[i][j] = sp[i] * sp[j] > 0.0;
            let dp2 = m_nuc * m_nuc
                * ((ux[j] - ux[i]) * (ux[j] - ux[i]) + (uy[j] - uy[i]) * (uy[j] - uy[i]) + (uz[j] - uz[i]) * (uz[j] - uz[i]));
            pauli[i][j] = pauli_n * (-dd * dd / (2.0 * q_pn * q_pn) - dp2 / (2.0 * p_pn * p_pn)).exp();
            coul[i][j] = aem / (dd * dd + r_ch * r_ch).sqrt();
        }
    }
    let site = |flip: bool| -> Vec<f64> {
        (0..n)
            .map(|i| {
                let ia = if flip { 1 - iso[i] } else { iso[i] };
                let row: Vec<f64> = (0..n)
                    .map(|j| {
                        let ch = if ia != iso[j] && par[i][j] { 1.0 } else { ch_s };
                        let mut v = ch * vy[i][j];
                        v += if ia == iso[j] && par[i][j] { pauli[i][j] } else { 0.0 };
                        v += if ia == SB_P && iso[j] == SB_P { coul[i][j] } else { 0.0 };
                        v
                    })
                    .collect();
                np_sum(&row)
            })
            .collect()
    };
    let (s1, s0) = (site(true), site(false));
    let mut extra: Vec<f64> = (0..n).map(|k| -(s1[k] - s0[k]) * E0_MEV - shift[k]).collect();
    let mut rate = vec![0.0; n];
    let mut ec = vec![0.0; n];
    let ckm = ckm2(FL_U, FL_D);
    let kap = kappa_n();
    for k in 0..n {
        let (mut g, mut g_ec);
        if iso[k] == SB_N {
            g = gamma_sl(mn - mp + shift[k], mn, ME_REAL, ckm, kap);
            g_ec = 0.0;
        } else {
            g = gamma_sl(mp - mn + shift[k], mp, ME_REAL, ckm, kap);
            g_ec = if a_[k] > 1 && n1s[k] != 0 { ec_width(z_[k], n1s[k], mp - mn + shift[k] + ME_REAL, ME_REAL) } else { 0.0 };
        }
        g *= 2.0;
        g_ec *= 2.0;
        if g + g_ec > 0.0 {
            rate[k] = rt.rates.weak_n * cpow((g + g_ec) / rt.gamma_n, rt.rates.weak_exp);
            ec[k] = g_ec / (g + g_ec);
        }
    }
    for k in 0..n {
        if a_[k] <= 1 {
            extra[k] = 0.0;
            comp[k] = -1;
        }
    }
    NucRates { rate, shift, extra, comp, ec }
}

/// What kind of decay a job is.
#[derive(Clone, Debug)]
pub enum JobKind {
    /// decay_hadrons
    Hadron,
    /// a neutral kaon (kaon_step): its flavor (+1 K0) and state at the draw,
    /// and the K_S-like share of its rate
    Kaon { own: i64, st: [Cx; 2], ps: f64 },
    /// a neutral B (b_step) decaying as species `want`
    B { want: i64 },
}

/// One drawn decay, by uid (indices shift as particles go).
pub struct Job {
    pub uids: Vec<i64>,
    pub key: i64,
    pub shift: f64,
    pub extra: f64,
    pub others: Vec<i64>,
    pub xch: Option<Vec<Channel>>,
    pub ef: f64,
    pub kind: JobKind,
}

impl Job {
    pub fn mixing(uids: Vec<i64>, key: i64, kind: JobKind) -> Self {
        Job { uids, key, shift: 0.0, extra: 0.0, others: Vec::new(), xch: None, ef: 0.0, kind }
    }
}

/// weak.canon_order
pub fn canon_order(s: &St, idx: &[usize]) -> Vec<usize> {
    let mut v = idx.to_vec();
    if v.len() == 2 && s.fl[v[0]] == s.fl[v[1]] {
        v.sort_by_key(|&i| s.uid[i]);
    } else {
        v.sort_by_key(|&i| s.a[i]);
    }
    v
}

pub(crate) fn quarks_of(s: &St, idx: &[usize]) -> Vec<Q> {
    idx.iter().map(|&i| (s.fl[i], s.a[i])).collect()
}

fn has_strong(rt: &DecayTables, key: i64) -> bool {
    rt.chan.get(&key).is_some_and(|v| v.iter().any(|c| c.kind == Kind::Strong))
}

/// weak.Decays.decay_hadrons up to the jobs (numpy's stream in `np`).
/// n1s_m / n1s_a: 1s electrons / positrons at each quark's atom.
#[allow(clippy::too_many_arguments)]
pub fn plan(e: &Env, s: &St, t: &mut Tables, rt: &DecayTables, thr_c: &mut HashMap<(i64, i64), f64>, np: &mut NumbaRng,
            n1s_m: &[i64], n1s_a: &[i64], zero_keys: &[i64], p: &Params, dt: f64) -> Vec<Job> {
    let (hm, hk) = hadron_list(e, s);
    let nh = hm.len();
    if nh == 0 {
        return Vec::new();
    }
    let mut rates: Vec<f64> = (0..3 * KEY_B).map(|k| rt.rate.get(&k).copied().unwrap_or(0.0)).collect();
    for &k in zero_keys {
        rates[k as usize] = 0.0;
    }
    let mut r: Vec<f64> = hk.iter().map(|&k| if k >= 0 { rates[k as usize] } else { 0.0 }).collect();
    let mut shift = vec![0.0; nh];
    let mut extra = vec![0.0; nh];
    let mut comp = vec![-1i64; nh];
    let mut ecf = vec![0.0; nh];
    let mut off = 0;
    for kb in [KEY_B, 2 * KEY_B] {
        let nucl: Vec<usize> = (0..nh).filter(|&h| hk[h] == kb + SB_P || hk[h] == kb + SB_N).collect();
        if nucl.is_empty() {
            continue;
        }
        let anti = kb == 2 * KEY_B;
        let hm_n: Vec<[i64; 3]> = nucl.iter().map(|&h| hm[h]).collect();
        let hk_n: Vec<i64> = nucl.iter().map(|&h| hk[h] - kb + KEY_B).collect();
        let n1s_src = if anti { n1s_a } else { n1s_m };
        let n1s: Vec<i64> = hm_n.iter().map(|m| n1s_src[m[0] as usize]).collect();
        let nr = nucleon_rates(e, s, rt, p, &hm_n, &hk_n, &n1s);
        for (t_, &h) in nucl.iter().enumerate() {
            r[h] = nr.rate[t_];
            shift[h] = nr.shift[t_];
            extra[h] = nr.extra[t_];
            ecf[h] = nr.ec[t_];
            comp[h] = if nr.comp[t_] >= 0 { nr.comp[t_] + off } else { -1 };
        }
        off += nr.comp.iter().copied().max().unwrap() + 1;
    }
    let mut exc_ch: HashMap<usize, Vec<Channel>> = HashMap::new();
    let mut sids = vec![-1i64; nh];
    let mut en = vec![0.0; nh];
    for h in 0..nh {
        if hk[h] < 0 || comp[h] >= 0 {
            continue;
        }
        let sid = e.lk.species_id(hm[h], s.a, s.fl, s.sp) as i64;
        sids[h] = sid;
        if sid >= 0 {
            en[h] = hadron_energy(e, s, hm[h]);
        }
    }
    let mass: Vec<f64> = (0..nh)
        .map(|h| {
            let sid = sids[h].max(0) as usize;
            if hm[h][2] >= 0 { e.lk.bar_m[sid] } else { e.lk.mes_m[sid] }
        })
        .collect();
    let excs: Vec<f64> = (0..nh).map(|h| en[h] * E0_MEV - mass[h]).collect();
    let kd = GKind { hg: &*s.hg, a: &*s.a, fl: &*s.fl, sp: &*s.sp };
    let c_light = e.k.c_light;
    let mq_e0 = c_light * c_light;
    // meson levels (levels.rs): tagged light levels, heavy quarkonia below
    // open flavor by their invariant mass
    let mut lvl_done: HashSet<usize> = HashSet::new();
    if !t.tags.is_empty() {
        let live: HashSet<i64> = s.uid[..s.n].iter().copied().collect();
        t.tags.retain(|u, _| live.contains(u));
    }
    for h in 0..nh {
        if !(hm[h][2] < 0 && hm[h][0] >= 0 && hm[h][1] >= 0) {
            continue;
        }
        let (m0, m1) = (hm[h][0] as usize, hm[h][1] as usize);
        let (iq, ia) = if s.a[m0] == 0 { (m0, m1) } else { (m1, m0) };
        let (fq, fa) = (s.fl[iq], s.fl[ia]);
        let aligned = s.sp[m0] == s.sp[m1];
        let key = s.uid[m0].min(s.uid[m1]);
        let (ek, px, py, pz) = motion_state(e.lk, &[m0, m1], s.vx, s.vy, s.vz, &kd);
        let e_ = en[h] + ek;
        let pc = mq_e0 / c_light;
        let minv = (e_ * e_ - pc * pc * (px * px + py * py + pz * pz)).max(0.0).sqrt() * E0_MEV;
        let mut k = None;
        if let Some(&tk) = t.tags.get(&key) {
            if levels::fits(tk, fq, fa, aligned) {
                k = Some(tk);
            } else {
                t.tags.remove(&key);
            }
        }
        let tagged = k.is_some();
        if k.is_none() && fq == fa && (fq == FL_C || fq == FL_B) && r[h] > 0.0 {
            let thr_o = [FL_U, FL_D]
                .iter()
                .map(|&x| lowest(e.lk, &[(fq, 0), (x, 1)]).2 + lowest(e.lk, &[(x, 0), (fq, 1)]).2)
                .fold(f64::INFINITY, f64::min);
            if minv < thr_o {
                k = levels::nearest_heavy(fq, aligned as i64, minv);
            }
        }
        let Some(k) = k else { continue };
        if levels::LEVELS[k].ground {
            continue;
        }
        if !tagged {
            t.tags.insert(key, k);
        }
        let ii = canon_order(s, &[m0, m1]);
        let qs_ = quarks_of(s, &ii);
        let chs = levels::channels(t, k, &qs_, minv);
        lvl_done.insert(h);
        r[h] = 0.0;
        if !chs.is_empty() {
            r[h] = total_rate(&chs, &rt.rates, rt.gamma_n);
            exc_ch.insert(h, chs);
        }
    }
    // heavy quarkonia above open-flavor threshold break as strings
    for h in 0..nh {
        if !(hm[h][2] < 0 && hm[h][0] >= 0 && r[h] > 0.0) || lvl_done.contains(&h) {
            continue;
        }
        let (m0, m1) = (hm[h][0] as usize, hm[h][1] as usize);
        let f = s.fl[m0];
        if f != s.fl[m1] || (f != FL_C && f != FL_B) {
            continue;
        }
        let (ek, px, py, pz) = motion_state(e.lk, &[m0, m1], s.vx, s.vy, s.vz, &kd);
        let e_ = en[h] + ek;
        let pc = mq_e0 / c_light;
        let minv = (e_ * e_ - pc * pc * (px * px + py * py + pz * pz)).max(0.0).sqrt() * E0_MEV;
        let thr_o = [FL_U, FL_D]
            .iter()
            .map(|&x| lowest(e.lk, &[(f, 0), (x, 1)]).2 + lowest(e.lk, &[(x, 0), (f, 1)]).2)
            .fold(f64::INFINITY, f64::min);
        if minv >= thr_o {
            let mut ii = canon_order(s, &[m0, m1]);
            ii.sort_by_key(|&i| s.a[i]);
            let qs_ = quarks_of(s, &ii);
            let sp_: Vec<i64> = ii.iter().map(|&i| s.sp[i]).collect();
            let name = format!("{}* ({:.0} MeV)", t.name_of(&qs_, Some(&sp_)), minv);
            let chs = t.strong(&qs_, &sp_, minv, &name);
            r[h] = 0.0;
            if !chs.is_empty() {
                r[h] = total_rate(&chs, &rt.rates, rt.gamma_n).min(p.pi_rate);
                exc_ch.insert(h, chs);
            }
        }
    }
    for h in 0..nh {
        if !(sids[h] >= 0 && excs[h] >= EXC_MIN) {
            continue;
        }
        if lvl_done.contains(&h) {
            continue;
        }
        let m = hm[h];
        let sid = sids[h];
        let exc = excs[h];
        if exc >= p.sigma_s * p.r_break * E0_MEV {
            r[h] = 0.0;
            continue;
        }
        if m[2] >= 0 && (SB_DPP..=SB_DM).contains(&sid) {
            continue;
        }
        if has_strong(rt, hk[h]) {
            continue;
        }
        let mm = (if m[2] >= 0 { e.lk.bar_m[sid as usize] } else { e.lk.mes_m[sid as usize] }) + exc;
        let mem: Vec<usize> = m.iter().filter(|&&i| i >= 0).map(|&i| i as usize).collect();
        let tk = (hk[h], sid);
        let thr = match thr_c.get(&tk) {
            Some(&v) => v,
            None => {
                let ii = canon_order(s, &mem);
                let qs_ = quarks_of(s, &ii);
                let sp_: Vec<i64> = ii.iter().map(|&i| s.sp[i]).collect();
                let t2 = t.strong_products(&qs_, &sp_).iter().map(|x| x.m1 + x.m2).fold(f64::INFINITY, f64::min);
                thr_c.insert(tk, t2);
                t2
            }
        };
        if mm <= thr {
            continue;
        }
        let mut ii = canon_order(s, &mem);
        if m[2] < 0 {
            ii.sort_by_key(|&i| s.a[i]);
        }
        let qs_ = quarks_of(s, &ii);
        let sp_: Vec<i64> = ii.iter().map(|&i| s.sp[i]).collect();
        let name = format!("{}* ({:.0} MeV)", t.name_of(&qs_, Some(&sp_)), mm);
        let chs = t.strong(&qs_, &sp_, mm, &name);
        if !chs.is_empty() {
            r[h] = total_rate(&chs, &rt.rates, rt.gamma_n).min(p.pi_rate);
            exc_ch.insert(h, chs);
        }
    }
    if !r.iter().any(|&x| x != 0.0) {
        return Vec::new();
    }
    let cl2 = c_light * c_light;
    let mut hit = Vec::new();
    for h in 0..nh {
        let m = hm[h];
        let cnt = m.iter().filter(|&&i| i >= 0).count() as f64;
        let mut u = [0.0f64; 3];
        for (c, arr) in [&*s.vx, &*s.vy, &*s.vz].iter().enumerate() {
            let row: Vec<f64> = m.iter().map(|&i| if i >= 0 { arr[i as usize] } else { 0.0 }).collect();
            u[c] = np_sum(&row) / cnt;
        }
        let gam = (1.0 + (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) / cl2).sqrt();
        if np.random() < r[h] * dt / gam {
            hit.push(h);
        }
    }
    let mut seen = HashSet::new();
    let hit: Vec<usize> = hit.into_iter().filter(|&h| comp[h] < 0 || seen.insert(comp[h])).collect();
    let uids_of = |h: usize| -> Vec<i64> { hm[h].iter().filter(|&&i| i >= 0).map(|&i| s.uid[i as usize]).collect() };
    hit.iter()
        .map(|&h| {
            let mut others = Vec::new();
            if comp[h] >= 0 {
                for h2 in 0..nh {
                    if comp[h2] == comp[h] && h2 != h {
                        others.extend(uids_of(h2));
                    }
                }
            }
            Job { uids: uids_of(h), key: hk[h], shift: shift[h], extra: extra[h], others, xch: exc_ch.remove(&h), ef: ecf[h],
                  kind: JobKind::Hadron }
        })
        .collect()
}

/// What run_job did.
pub enum JobOut {
    /// nothing happened
    Skip,
    /// decayed; log (kind, text, cx, cy); ec: the bound 1s lepton (kind) the
    /// capture took from the atom of quark uid
    Done { kind: Kind, text: String, cx: f64, cy: f64, ec: Option<(i64, i64)> },
    /// a gluon channel: for the caller's collider
    Gluon { idx: Vec<usize>, qs: Vec<Q>, ch: Channel, shift: f64, extra: f64, others: Vec<usize> },
}

/// weak.Decays.capture_channel (electron capture: p e- -> n nu)
fn capture_channel(qs: &[Q], anti: bool) -> Channel {
    capture_channel_l(qs, anti, false)
}

/// capture_channel for an electron or (muon) a muon: p l- -> n nu_l
pub(crate) fn capture_channel_l(qs: &[Q], anti: bool, muon: bool) -> Channel {
    use super::tables::LE_NUM;
    let mut heir: Vec<i64> = qs.iter().map(|q| q.0).collect();
    let k = heir.iter().position(|&f| f == FL_U).unwrap();
    heir[k] = FL_D;
    let nu0 = if muon { LE_NUM } else { LE_NU };
    let nu = if anti { LEPTON_CONJ[nu0 as usize] } else { nu0 };
    let text = match (anti, muon) {
        (true, false) => "p̄ e⁺ → n̄ ν̄e (electron capture)",
        (false, false) => "p e⁻ → n νe (electron capture)",
        (true, true) => "p̄ μ⁺ → n̄ ν̄μ (muon capture)",
        (false, true) => "p μ⁻ → n νμ (muon capture)",
    };
    Channel { kind: Kind::Weak, heir: Some(heir), hadrons: vec![], leptons: vec![nu], photons: 0, gamma: 1.0,
              text: text.to_string(), fixed: None, string: false, gluons: None, heir_sp: None, heir_m: None, heir_lv: None, m_nom: None }
}

/// weak.Decays.pick
fn pick<'c>(chs: &'c [Channel], rt: &DecayTables, np: &mut NumbaRng) -> Option<&'c Channel> {
    if chs.is_empty() {
        return None;
    }
    let w = weights(chs, &rt.rates, rt.gamma_n);
    let tot = np_sum(&w);
    if tot <= 0.0 {
        return None;
    }
    let v = np.random() * tot;
    let mut acc = 0.0;
    for (k, x) in w.iter().enumerate() {
        acc += x;
        if acc >= v {
            return Some(&chs[k]);
        }
    }
    Some(&chs[chs.len() - 1])
}

/// weak.Decays.execute up to exec::execute: kinked quarks wait, the pick,
/// the room check; a gluon channel goes back to the caller.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_execute(wd: &mut World, rt: &DecayTables, np: &mut NumbaRng, nb: &mut NumbaRng, bonded: &HashSet<i64>,
               max_n: usize, idx: &[usize], qs: &[Q], chs: &[Channel], forced: Option<&Channel>, shift: f64,
               extra: f64, others: &[usize]) -> Result<Option<(Kind, String, f64, f64)>, JobOut> {
    if idx.iter().any(|&i| bonded.contains(&wd.s.uid[i])) {
        return Ok(None);
    }
    let ch = match forced {
        Some(c) => c,
        None => match pick(chs, rt, np) {
            Some(c) => c,
            None => return Ok(None),
        },
    };
    let nnew: usize = ch.hadrons.iter().map(|h| h.len()).sum();
    if wd.s.n + nnew > max_n || wd.lep.n as usize + ch.leptons.len() > wd.lep.x.len()
        || wd.ph.n as usize + ch.photons as usize > wd.ph.x.len()
    {
        return Ok(None);
    }
    if ch.gluons.is_some() {
        return Err(JobOut::Gluon { idx: idx.to_vec(), qs: qs.to_vec(), ch: ch.clone(), shift, extra,
                                   others: others.to_vec() });
    }
    let out = execute(wd, np, nb, idx, qs, ch, shift, extra, others);
    Ok(if out.ok { Some((ch.kind, ch.text.clone(), out.cx, out.cy)) } else { None })
}

/// The job loop of weak.Decays.decay_hadrons, one job.
#[allow(clippy::too_many_arguments)]
pub fn run_job(wd: &mut World, t: &mut Tables, rt: &DecayTables, cfg: &MixCfg, np: &mut NumbaRng, nb: &mut NumbaRng,
               bonded: &HashSet<i64>, max_n: usize, job: &Job) -> JobOut {
    let pos: HashMap<i64, usize> = (0..wd.s.n).map(|i| (wd.s.uid[i], i)).collect();
    let idx: Vec<usize> = job.uids.iter().filter_map(|u| pos.get(u).copied()).collect();
    if idx.len() != job.uids.len() {
        return JobOut::Skip;
    }
    match &job.kind {
        JobKind::Hadron => {}
        JobKind::Kaon { own, st, ps } => return run_kaon(wd, t, rt, cfg, np, nb, bonded, max_n, &idx, *own, st, *ps),
        JobKind::B { want } => {
            let (qi, ai) = (idx[0], idx[1]);
            let sid = wd.e.lk.species_id([qi as i64, ai as i64, -1], wd.s.a, wd.s.fl, wd.s.sp) as i64;
            if sid != *want {
                b_flip(wd.s, qi, ai);
                wd.osc[1] += 1;
            }
            let idx = canon_order(wd.s, &[qi, ai]);
            let qs = quarks_of(wd.s, &idx);
            let chs = rt.chan.get(want).cloned().unwrap_or_default();
            return match try_execute(wd, rt, np, nb, bonded, max_n, &idx, &qs, &chs, None, 0.0, 0.0, &[]) {
                Ok(Some((kind, text, cx, cy))) => JobOut::Done { kind, text, cx, cy, ec: None },
                Ok(None) => JobOut::Skip,
                Err(g) => g,
            };
        }
    }
    let idx = canon_order(wd.s, &idx);
    let qs = quarks_of(wd.s, &idx);
    let spins: Vec<i64> = idx.iter().map(|&i| wd.s.sp[i]).collect();
    let chs: Vec<Channel> = if job.shift != 0.0 {
        t.enumerate(&qs, &spins, job.shift)
    } else if let Some(x) = &job.xch {
        x.clone()
    } else {
        rt.chan.get(&job.key).cloned().unwrap_or_default()
    };
    let oth: Vec<usize> = job.others.iter().filter_map(|u| pos.get(u).copied()).collect();
    if job.ef > 0.0 && np.random() < job.ef {
        let anti = job.key >= 2 * KEY_B;
        let kd = if anti { LE_EP } else { LE_EM };
        let cap = capture_channel(&qs, anti);
        return match try_execute(wd, rt, np, nb, bonded, max_n, &idx, &qs, &[], Some(&cap), job.shift + ME_REAL,
                                 job.extra, &oth) {
            Ok(Some((kind, text, cx, cy))) => JobOut::Done { kind, text, cx, cy, ec: Some((job.uids[0], kd)) },
            Ok(None) => JobOut::Skip,
            Err(g) => g,
        };
    }
    match try_execute(wd, rt, np, nb, bonded, max_n, &idx, &qs, &chs, None, job.shift, job.extra, &oth) {
        Ok(Some((kind, text, cx, cy))) => {
            // a meson level hands its tag to its heir (or drops it)
            if idx.len() == 2 && !t.tags.is_empty() {
                let key = job.uids.iter().copied().min().unwrap();
                if t.tags.remove(&key).is_some() {
                    if let Some(lv) = chs.iter().find(|c| c.text == text).and_then(|c| c.heir_lv) {
                        if idx.iter().all(|&i| i < wd.s.n) {
                            let k2 = wd.s.uid[idx[0]].min(wd.s.uid[idx[1]]);
                            t.tags.insert(k2, lv);
                        }
                    }
                }
            }
            JobOut::Done { kind, text, cx, cy, ec: None }
        }
        Ok(None) => JobOut::Skip,
        Err(g) => g,
    }
}

/// Decays.k_channel: the K0 (or K0bar) channel named by tag.
fn k_channel(t: &Tables, rt: &DecayTables, cfg: &MixCfg, sid: i64, tag: &str) -> Option<Channel> {
    use super::tables::{FL_S, LE_MUM, LE_MUP};
    if tag == "000" || tag == "+-0" {
        let (u, d) = (FL_U, FL_D);
        let c = if tag == "000" {
            Channel { kind: Kind::Weak, heir: Some(vec![u, u]), hadrons: vec![vec![(u, 0), (u, 1)], vec![(u, 0), (u, 1)]],
                      leptons: vec![], photons: 0, gamma: 1.0, text: "K⁰ → π⁰ π⁰ π⁰".into(), fixed: None,
                      string: false, gluons: None, heir_sp: None, heir_m: None, heir_lv: None, m_nom: None }
        } else {
            Channel { kind: Kind::Weak, heir: Some(vec![d, u]), hadrons: vec![vec![(u, 0), (d, 1)], vec![(u, 0), (u, 1)]],
                      leptons: vec![], photons: 0, gamma: 1.0, text: "K⁰ → π⁻ π⁺ π⁰".into(), fixed: None,
                      string: false, gluons: None, heir_sp: None, heir_m: None, heir_lv: None, m_nom: None }
        };
        return Some(if sid == cfg.k0 { c } else { t.conj_channel(&c, cfg.k0b) });
    }
    for c in rt.chan.get(&sid).map(|v| v.as_slice()).unwrap_or(&[]) {
        let hs = c.heir.as_ref().is_some_and(|h| !h.contains(&FL_S));
        if !hs {
            continue;
        }
        if tag == "e" || tag == "μ" {
            let lk = if tag == "e" { (LE_EM, LE_EP) } else { (LE_MUM, LE_MUP) };
            if c.leptons.iter().any(|&l| l == lk.0 || l == lk.1) {
                return Some(c.clone());
            }
        } else if c.leptons.is_empty() && !c.hadrons.is_empty() && (tag == "00") == c.text.ends_with("π⁰ π⁰") {
            return Some(c.clone());
        }
    }
    None
}

/// The job loop of Decays.kaon_step, one kaon.
#[allow(clippy::too_many_arguments)]
fn run_kaon(wd: &mut World, t: &mut Tables, rt: &DecayTables, cfg: &MixCfg, np: &mut NumbaRng, nb: &mut NumbaRng,
            bonded: &HashSet<i64>, max_n: usize, idx: &[usize], own0: i64, st: &[Cx; 2], ps: f64) -> JobOut {
    const KS_BR: [(&str, f64); 2] = [("+-", 0.6920), ("00", 0.3069)];
    const KL_BR: [(&str, f64); 4] = [("000", 0.1952), ("+-0", 0.1254), ("e", 0.4055), ("μ", 0.2704)];
    const KL_CPV: [(&str, f64); 2] = [("+-", 0.001967), ("00", 0.000864)];
    let (qi, ai) = (idx[0], idx[1]);
    let mut own = own0;
    let (tag, txt);
    if np.random() < ps {
        tag = if np.random() < KS_BR[0].1 / (KS_BR[0].1 + KS_BR[1].1) { KS_BR[0].0 } else { KS_BR[1].0 };
        txt = " (K_S)";
    } else {
        let mut opts: Vec<(&str, f64)> = KL_BR.to_vec();
        if cfg.cpv {
            opts.extend(KL_CPV);
        }
        let w: Vec<f64> = opts.iter().map(|o| o.1).collect();
        let v = np.random() * np_sum(&w);
        let mut acc = 0.0;
        let mut k = opts.len() - 1;
        for (j, x) in w.iter().enumerate() {
            acc += x;
            if acc >= v {
                k = j;
                break;
            }
        }
        tag = opts[k].0;
        txt = if tag == "+-" || tag == "00" { " (K_L, CP violating)" } else { " (K_L)" };
    }
    let u = np.random();
    if tag == "e" || tag == "μ" {
        let (fa, fb) = k_flavor(st, cfg.cpv);
        if u >= (if own > 0 { fa } else { fb }) {
            k_flip(wd.s, qi, ai);
            wd.osc[0] += 1;
            own = -own;
        }
    }
    let sid = if own > 0 { cfg.k0 } else { cfg.k0b };
    let Some(c) = k_channel(t, rt, cfg, sid, tag) else { return JobOut::Skip };
    let ch = Channel { kind: c.kind, heir: c.heir, hadrons: c.hadrons, leptons: c.leptons, photons: c.photons,
                       gamma: c.gamma, text: c.text + txt, fixed: None, string: false, gluons: None, heir_sp: None,
                       heir_m: None, heir_lv: None, m_nom: None };
    let ii = [qi, ai];
    let qs = quarks_of(wd.s, &ii);
    match try_execute(wd, rt, np, nb, bonded, max_n, &ii, &qs, &[], Some(&ch), 0.0, 0.0, &[]) {
        Ok(Some((kind, text, cx, cy))) => JobOut::Done { kind, text, cx, cy, ec: None },
        Ok(None) => JobOut::Skip,
        Err(g) => g,
    }
}

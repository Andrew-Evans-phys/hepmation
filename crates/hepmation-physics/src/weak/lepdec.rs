//! weak.Decays.decay_muons / decay_taus: free muons and taus decay at the
//! W-vertex rate in their own time. A muon gives three leptons with
//! three-body phase space; a tau a neutrino plus leptons or one to two mesons
//! (spawned as sim hadrons), with widths from the muon-decay formula and the
//! meson decay constants. Products are boosted with the parent.

use super::exec::{boost4, decay_momenta, World};
use super::tables::{
    ckm2, f_ps, lep_m, species, DecayTables, FL_D, FL_S, FL_U, G_F, LEPTON_CONJ, LE_EM, LE_EP,
    LE_MUM, LE_MUP, LE_NU, LE_NUB, LE_NUM, LE_NUMB, LE_NUT, LE_TAUM, LE_TAUP, ME_REAL, MMU, MTAU, Q,
};
use crate::em::leptons::Lep;
use crate::pymath::{cpow, np_sum, py_sum, pymod};
use crate::strong::numba_rng::NumbaRng;
use hepmation_core::units::{MQ_MEV, P0_MEV};
use std::f64::consts::PI;

const ALPHA_S_TAU: f64 = 0.33;
const F_RHO: f64 = 210.0;
const F_KSTAR: f64 = 204.0;

#[derive(Clone, Copy, Debug)]
enum Prod {
    Lep(i64),
    Had(&'static str),
}

/// Decays.muon_width (GeV)
pub fn muon_width() -> f64 {
    cpow(G_F, 2.0) * cpow(MMU * 1e-3, 5.0) / (192.0 * cpow(PI, 3.0)) * f_ps(ME_REAL / MMU)
}

/// Decays.muon_rate: compressed rate; g_extra a bound muon's capture width.
pub fn muon_rate(rt: &DecayTables, g_extra: f64) -> f64 {
    rt.rates.weak_n * cpow((muon_width() + g_extra) / rt.gamma_n, rt.rates.weak_exp)
}

/// Decays.tau_channels for the tau-: (text, width GeV, products)
fn tau_channels() -> Vec<(&'static str, f64, Vec<Prod>)> {
    let mt = MTAU * 1e-3;
    let ge = cpow(G_F, 2.0) * cpow(mt, 5.0) / (192.0 * cpow(PI, 3.0));
    let mut out = vec![
        ("τ⁻ → e⁻ ν̄e ντ", ge * f_ps(ME_REAL / MTAU), vec![Prod::Lep(LE_EM), Prod::Lep(LE_NUB)]),
        ("τ⁻ → μ⁻ ν̄μ ντ", ge * f_ps(MMU / MTAU), vec![Prod::Lep(LE_MUM), Prod::Lep(LE_NUMB)]),
    ];
    let ps = |m: f64| cpow(G_F, 2.0) * cpow(mt, 3.0) / (16.0 * PI) * cpow(1.0 - cpow(m / MTAU, 2.0), 2.0);
    let (vud, vus) = (ckm2(FL_U, FL_D), ckm2(FL_U, FL_S));
    let g_pi = ps(139.57) * cpow(130.2e-3, 2.0) * vud;
    let g_rho = ps(775.26) * cpow(F_RHO * 1e-3, 2.0) * vud * (1.0 + 2.0 * cpow(775.26 / MTAU, 2.0));
    out.push(("τ⁻ → π⁻ ντ", g_pi, vec![Prod::Had("pi-")]));
    out.push(("τ⁻ → ρ⁻ ντ", g_rho, vec![Prod::Had("rho-")]));
    out.push(("τ⁻ → K⁻ ντ", ps(493.68) * cpow(155.7e-3, 2.0) * vus, vec![Prod::Had("K-")]));
    out.push((
        "τ⁻ → K*⁻ ντ",
        ps(891.67) * cpow(F_KSTAR * 1e-3, 2.0) * vus * (1.0 + 2.0 * cpow(891.67 / MTAU, 2.0)),
        vec![Prod::Had("K*-")],
    ));
    let rest = 3.0 * vud * (1.0 + ALPHA_S_TAU / PI) * ge - g_pi - g_rho;
    if rest > 0.0 {
        out.push(("τ⁻ → ρ⁰ π⁻ ντ", 0.5 * rest, vec![Prod::Had("rho0"), Prod::Had("pi-")]));
        out.push(("τ⁻ → ρ⁻ π⁰ ντ", 0.5 * rest, vec![Prod::Had("rho-"), Prod::Had("pi0")]));
    }
    out
}

fn tau_rate(rt: &DecayTables) -> f64 {
    let g = py_sum(tau_channels().iter().map(|c| c.1));
    rt.rates.weak_n * cpow(g / rt.gamma_n, rt.rates.weak_exp)
}

fn meson_mass(name: &str) -> f64 {
    match name {
        "pi-" => 139.57,
        "pi0" => 134.977,
        "rho-" | "rho0" => 775.26,
        "K-" => 493.68,
        _ => 891.67,
    }
}

/// Atoms.remove_leptons: drop leptons `gone`, keeping the order.
pub fn remove_leptons(l: &mut Lep, gone: &[usize]) {
    let m = l.n as usize;
    let mut keep = vec![true; m];
    for &g in gone {
        keep[g] = false;
    }
    let mut w = 0;
    for i in 0..m {
        if keep[i] {
            l.x[w] = l.x[i];
            l.y[w] = l.y[i];
            l.z[w] = l.z[i];
            l.vx[w] = l.vx[i];
            l.vy[w] = l.vy[i];
            l.vz[w] = l.vz[i];
            l.k[w] = l.k[i];
            w += 1;
        }
    }
    l.n = w as i64;
}

/// Sim.spawn for the mesons a tau makes. Returns the slots added.
fn spawn_meson(wd: &mut World, np: &mut NumbaRng, name: &str, x: f64, y: f64, z: Option<f64>, anti: bool, max_n: usize)
               -> Vec<usize> {
    let s0 = if np.random() < 0.5 { 1 } else { -1 };
    let rot = np.random() * 2.0 * PI;
    if wd.s.n + 2 > max_n {
        return Vec::new();
    }
    let (fq, fa, aligned): (Option<i64>, Option<i64>, bool) = match name {
        "pi-" => (Some(FL_D), Some(FL_U), false),
        "pi0" => (None, None, false),
        "rho-" => (Some(FL_D), Some(FL_U), true),
        "rho0" => (None, None, true),
        "K-" => (Some(FL_S), Some(FL_U), false),
        _ => (Some(FL_U), Some(FL_S), true), // K*+
    };
    let (fq, fa) = match fq {
        Some(q) => (q, fa.unwrap()),
        None => {
            let f = (np.random() < 0.5) as i64;
            (f, f)
        }
    };
    let col = ((np.random() * 3.0) as i64) % 3;
    let (ox, oy) = (4.0 * rot.cos(), 4.0 * rot.sin());
    let ab = anti as i64;
    let zz = z.unwrap_or(0.5 * wd.e.d());
    let start = wd.s.n;
    wd.add(np, x + ox, y + oy, col, ab, fq, s0, zz);
    wd.add(np, x - ox, y - oy, col, 1 - ab, fa, if aligned { s0 } else { -s0 }, zz);
    let ii: Vec<usize> = (start..wd.s.n).collect();
    wd.bind(&ii);
    if wd.e.p(wd.e.k.all.idx("STRINGS")) > 0.5 {
        wd.to_ground_size(&ii);
    }
    ii
}

fn lepton_velocity(wd: &World, kd: i64, pv: &[f64; 3], dirv: &[f64; 3], m_charged: f64) -> [f64; 3] {
    let c = &wd.e.k.all;
    if wd.e.k.table("LEPTON_Q")[kd as usize] == 0.0 {
        let cn = c.get("C_NU");
        return [cn * dirv[0], cn * dirv[1], cn * dirv[2]];
    }
    let mut v = [pv[0] / P0_MEV / m_charged, pv[1] / P0_MEV / m_charged, pv[2] / P0_MEV / m_charged];
    let vm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let vmax = c.get("VMAX_REL");
    if vm > vmax {
        for x in v.iter_mut() {
            *x *= vmax / vm;
        }
    }
    v
}

fn dir_of(q: &[f64; 4]) -> ([f64; 3], [f64; 3]) {
    let pv = [q[1], q[2], q[3]];
    let pn = (pv[0] * pv[0] + pv[1] * pv[1] + pv[2] * pv[2]).sqrt();
    let d = if pn > 0.0 { [pv[0] / pn, pv[1] / pn, pv[2] / pn] } else { [1.0, 0.0, 0.0] };
    (pv, d)
}

fn parent_beta(wd: &World, p: usize) -> [f64; 3] {
    let u = [wd.lep.vx[p], wd.lep.vy[p], wd.lep.vz[p]];
    let c = wd.e.k.c_light;
    let gu = (1.0 + (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) / (c * c)).sqrt();
    [u[0] / gu / c, u[1] / gu / c, u[2] / gu / c]
}

/// The draw: which of leptons of kinds `kinds` decay this step at rate r.
fn draw(wd: &World, np: &mut NumbaRng, kinds: (i64, i64), r: f64, dt: f64) -> Vec<usize> {
    let m = wd.lep.n as usize;
    let sel: Vec<usize> = (0..m).filter(|&i| wd.lep.k[i] == kinds.0 || wd.lep.k[i] == kinds.1).collect();
    let c = wd.e.k.c_light;
    let mut hit = Vec::new();
    for &p in &sel {
        let (vx, vy, vz) = (wd.lep.vx[p], wd.lep.vy[p], wd.lep.vz[p]);
        let gam = (1.0 + (vx * vx + vy * vy + vz * vz) / (c * c)).sqrt();
        if np.random() < r * dt / gam {
            hit.push(p);
        }
    }
    hit
}

/// One decayed lepton for the log: (text, tau?)
pub type LepLog = (String, bool);

/// Decays.decay_muons
pub fn decay_muons(wd: &mut World, np: &mut NumbaRng, rt: &DecayTables, dt: f64) -> Vec<LepLog> {
    if wd.lep.n == 0 {
        return Vec::new();
    }
    let hit = draw(wd, np, (LE_MUM, LE_MUP), muon_rate(rt, 0.0), dt);
    let mut logs = Vec::new();
    let mut gone = Vec::new();
    for p in hit {
        if let Some(t) = decay_muon(wd, np, p) {
            logs.push((t, false));
            gone.push(p);
        }
    }
    if !gone.is_empty() {
        remove_leptons(wd.lep, &gone);
    }
    logs
}

/// Decays.decay_muon: muon p into its three leptons (the caller removes p).
/// Returns the log text, None if there is no room.
pub fn decay_muon(wd: &mut World, np: &mut NumbaRng, p: usize) -> Option<String> {
    if wd.lep.n as usize + 3 > wd.lep.x.len() {
        return None;
    }
    let three_d = wd.e.d() > 0.0;
    let me = wd.e.p(wd.e.k.all.idx("MEL"));
    let neg = wd.lep.k[p] == LE_MUM;
    let kinds = if neg { [LE_NUM, LE_EM, LE_NUB] } else { [LE_NUMB, LE_EP, LE_NU] };
    let beta = parent_beta(wd, p);
    let moms = decay_momenta(np, MMU, &[0.0, ME_REAL, 0.0], three_d);
    for (kd, mom) in kinds.iter().zip(&moms) {
        let (pv, dirv) = dir_of(&boost4(mom, &beta));
        let v = lepton_velocity(wd, *kd, &pv, &dirv, me);
        let (x, y, z) = (wd.lep.x[p] + 2.0 * dirv[0], wd.lep.y[p] + 2.0 * dirv[1], wd.lep.z[p] + 2.0 * dirv[2]);
        wd.add_lepton(x, y, v[0], v[1], *kd, z, v[2]);
    }
    Some((if neg { "μ⁻ → νμ e⁻ ν̄e" } else { "μ⁺ → ν̄μ e⁺ νe" }).to_string())
}

fn anti_text(t: &str) -> String {
    let s: String = t.chars().map(|c| match c {
        '⁺' => '⁻',
        '⁻' => '⁺',
        c => c,
    }).collect();
    s.replace("ν̄", "ν_").replace('ν', "ν̄").replace("ν̄_", "ν")
}

/// Decays.decay_taus
pub fn decay_taus(wd: &mut World, np: &mut NumbaRng, rt: &DecayTables, max_n: usize, dt: f64) -> Vec<LepLog> {
    if wd.lep.n == 0 {
        return Vec::new();
    }
    let hit = draw(wd, np, (LE_TAUM, LE_TAUP), tau_rate(rt), dt);
    let (w, h, d) = (wd.e.w(), wd.e.h(), wd.e.d());
    let three_d = d > 0.0;
    let chs = tau_channels();
    let wts: Vec<f64> = chs.iter().map(|c| c.1).collect();
    let mut logs = Vec::new();
    let mut gone = Vec::new();
    for p in hit {
        let anti = wd.lep.k[p] == LE_TAUP;
        let v = np.random() * np_sum(&wts);
        let mut acc = 0.0;
        let mut k = chs.len() - 1;
        for (j, x) in wts.iter().enumerate() {
            acc += x;
            if acc >= v {
                k = j;
                break;
            }
        }
        let (text, _, prods0) = &chs[k];
        let mut prods = vec![Prod::Lep(LE_NUT)];
        prods.extend(prods0.iter().copied());
        if wd.lep.n as usize + 3 > wd.lep.x.len() || wd.s.n + 4 > max_n {
            continue;
        }
        let masses: Vec<f64> = prods.iter().map(|q| match q {
            Prod::Lep(l) => lep_m(*l),
            Prod::Had(nm) => meson_mass(nm),
        }).collect();
        let moms = decay_momenta(np, MTAU, &masses, three_d);
        let beta = parent_beta(wd, p);
        let (x0, y0, z0) = (wd.lep.x[p], wd.lep.y[p], wd.lep.z[p]);
        for (q, mom) in prods.iter().zip(&moms) {
            let (pv, dirv) = dir_of(&boost4(mom, &beta));
            match q {
                Prod::Lep(l) => {
                    let kd = if anti { LEPTON_CONJ[*l as usize] } else { *l };
                    let m = lepton_mass(wd, kd);
                    let v = lepton_velocity(wd, kd, &pv, &dirv, m);
                    wd.add_lepton(x0 + 2.0 * dirv[0], y0 + 2.0 * dirv[1], v[0], v[1], kd, z0 + 2.0 * dirv[2], v[2]);
                }
                Prod::Had(what) => {
                    let name = if *what == "K*-" { "K*+" } else { what };
                    let flip = anti != (*what == "K*-");
                    let z = if three_d { Some(z0 + 7.0 * dirv[2]) } else { None };
                    let ii = spawn_meson(wd, np, name, pymod(x0 + 7.0 * dirv[0], w), pymod(y0 + 7.0 * dirv[1], h), z,
                                         flip, max_n);
                    if ii.is_empty() {
                        continue;
                    }
                    let mut so = ii.clone();
                    so.sort_by_key(|&i| wd.s.a[i]);
                    let qs: Vec<Q> = so.iter().map(|&i| (wd.s.fl[i], wd.s.a[i])).collect();
                    let sp: Vec<i64> = so.iter().map(|&i| wd.s.sp[i]).collect();
                    let sid = species(wd.e.lk, &qs, &sp) as usize;
                    let mq = wd.e.lk.mes_m[sid] / MQ_MEV;
                    for &i in &ii {
                        wd.s.vx[i] = pv[0] / P0_MEV / mq;
                        wd.s.vy[i] = pv[1] / P0_MEV / mq;
                        wd.s.vz[i] = if three_d { pv[2] / P0_MEV / mq } else { 0.0 };
                    }
                }
            }
        }
        logs.push((if anti { anti_text(text) } else { text.to_string() }, true));
        gone.push(p);
    }
    if !gone.is_empty() {
        remove_leptons(wd.lep, &gone);
    }
    logs
}

fn lepton_mass(wd: &World, kd: i64) -> f64 {
    let c = &wd.e.k.all;
    if kd == LE_MUM || kd == LE_MUP {
        return c.get("M_MU");
    }
    if kd == LE_TAUM || kd == LE_TAUP {
        return c.get("M_TAU");
    }
    if wd.e.k.table("LEPTON_Q")[kd as usize] == 0.0 {
        0.0
    } else {
        wd.e.p(c.idx("MEL"))
    }
}

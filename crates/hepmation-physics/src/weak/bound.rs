//! Atoms.decay_bound_muons with weak.Decays.muon_capture: a bound muon
//! decays at the free rate, its products starting at the atom, or from an s
//! level is captured by a proton of its nucleus (mu- p -> n nu_mu, Primakoff's
//! rate); the two share the muon's total rate in the ratio of their widths.

use super::exec::World;
use super::lepdec::{decay_muon, muon_rate, muon_width, remove_leptons};
use super::runtime::{canon_order, capture_channel_l, hadron_list, nucleon_rates, quarks_of, try_execute, Params};
use super::tables::{DecayTables, Kind, KEY_B, LE_MUM, LE_MUP, MMU, SB_N, SB_P};
use crate::em::atoms::Bound;
use crate::pymath::cpow;
use crate::strong::numba_rng::NumbaRng;
use std::collections::{HashMap, HashSet};

const HBAR_GEVS: f64 = 6.582119569e-25;

/// weak.mu_capture_width (GeV): Primakoff's formula
pub fn mu_capture_width(z: i64, a: i64) -> f64 {
    if z <= 0 {
        return 0.0;
    }
    let zf = z as f64;
    let zeff = zf / cpow(1.0 + cpow(zf / 42.0, 1.47), 1.0 / 1.47);
    let lam = cpow(zeff, 4.0) * 170.0 * (1.0 - 3.125 * (a - z) as f64 / (2 * a) as f64).max(0.05);
    lam * HBAR_GEVS
}

/// A nucleus as the atomic layer sees it.
pub struct NucInfo {
    pub z: i64,
    pub a: i64,
    pub anti: bool,
}

/// One logged event, in order: Some((kind, cx, cy)) a decay execute() made
/// (flash and dec_<kind>), None a free-muon decay (mu_dec).
pub type Ev = (Option<(Kind, f64, f64)>, String);

/// Decays.muon_capture of bound muon `e` (nucleus k).
#[allow(clippy::too_many_arguments)]
fn muon_capture(wd: &mut World, rt: &DecayTables, np: &mut NumbaRng, nb: &mut NumbaRng, bonded: &HashSet<i64>,
                max_n: usize, p: &Params, uid_nuc: &HashMap<i64, i64>, k: i64, anti: bool, evs: &mut Vec<Ev>) -> bool {
    let kb = if anti { 2 * KEY_B } else { KEY_B };
    let (hm, hk) = hadron_list(wd.e, wd.s);
    let nucl: Vec<usize> = (0..hm.len()).filter(|&h| hk[h] == kb + SB_P || hk[h] == kb + SB_N).collect();
    let cand: Vec<usize> = (0..nucl.len())
        .filter(|&j| hk[nucl[j]] == kb + SB_P && uid_nuc.get(&wd.s.uid[hm[nucl[j]][0] as usize]).copied().unwrap_or(-2) == k)
        .collect();
    if cand.is_empty() {
        return false;
    }
    let hm_n: Vec<[i64; 3]> = nucl.iter().map(|&h| hm[h]).collect();
    let hk_n: Vec<i64> = nucl.iter().map(|&h| hk[h] - kb + KEY_B).collect();
    let zeros = vec![0i64; nucl.len()];
    let nr = nucleon_rates(wd.e, wd.s, rt, p, &hm_n, &hk_n, &zeros);
    let j = cand[((np.random() * cand.len() as f64) as usize) % cand.len()];
    let mut others = Vec::new();
    if nr.comp[j] >= 0 {
        for j2 in 0..nucl.len() {
            if nr.comp[j2] == nr.comp[j] && j2 != j {
                others.extend(hm_n[j2].iter().filter(|&&i| i >= 0).map(|&i| i as usize));
            }
        }
    }
    let mem: Vec<usize> = hm_n[j].iter().filter(|&&i| i >= 0).map(|&i| i as usize).collect();
    let idx = canon_order(wd.s, &mem);
    let qs = quarks_of(wd.s, &idx);
    let ch = capture_channel_l(&qs, anti, true);
    match try_execute(wd, rt, np, nb, bonded, max_n, &idx, &qs, &[], Some(&ch), nr.shift[j] + nr.extra[j] + MMU, 0.0,
                      &others) {
        Ok(Some((kind, text, cx, cy))) => {
            evs.push((Some((kind, cx, cy)), text));
            true
        }
        _ => false,
    }
}

/// Atoms.decay_bound_muons. Returns (events, mu_cap count).
#[allow(clippy::too_many_arguments)]
pub fn bound_muons(wd: &mut World, rt: &DecayTables, np: &mut NumbaRng, nb: &mut NumbaRng, be: &mut Vec<Bound>,
                   nuclei: &[NucInfo], uid_nuc: &HashMap<i64, i64>, bonded: &HashSet<i64>, max_n: usize, p: &Params,
                   dt: f64) -> (Vec<Ev>, i64) {
    let mut evs = Vec::new();
    let mut ncap = 0;
    let mu: Vec<u64> = be.iter().filter(|b| b.kd == LE_MUM || b.kd == LE_MUP).map(|b| b.id).collect();
    if mu.is_empty() {
        return (evs, 0);
    }
    let g_dec = muon_width();
    for id in mu {
        let Some(b) = be.iter().find(|b| b.id == id).cloned() else { continue };
        let k = uid_nuc.get(&b.uid).copied().unwrap_or(-1);
        let mut g_cap = 0.0;
        if b.l == 0 && k >= 0 {
            let nu = &nuclei[k as usize];
            g_cap = mu_capture_width(nu.z.abs(), nu.a) / (b.n * b.n * b.n) as f64;
        }
        if np.random() >= muon_rate(rt, g_cap) * dt {
            continue;
        }
        if g_cap > 0.0 && np.random() < g_cap / (g_dec + g_cap) {
            if k >= 0 && muon_capture(wd, rt, np, nb, bonded, max_n, p, uid_nuc, k, nuclei[k as usize].anti, &mut evs) {
                ncap += 1;
                be.retain(|x| x.id != id);
            }
            continue;
        }
        be.retain(|x| x.id != id);
        if !wd.add_lepton(b.x, b.y, 0.0, 0.0, b.kd, b.z, 0.0) {
            continue;
        }
        let q = wd.lep.n as usize - 1;
        if let Some(t) = decay_muon(wd, np, q) {
            evs.push((None, t));
            remove_leptons(wd.lep, &[q]);
        }
    }
    (evs, ncap)
}

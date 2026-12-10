//! Lund string fragmentation (the fallback: Collider.lund_takeover warns
//! whenever it is used), the final two-meson break of a fast piece and the
//! omega / eta' resonances made as their decay products (collider.py).

use super::shower::frame;
use super::{add4, beta_of, div4, dot3, linspace, mul4, neg3, norm3, pick, End, Hadron, Item, Kind, V4};
use crate::pymath::{cpow, py_sum};
use crate::strong::numba_rng::NumbaRng;
use crate::weak::exec::{boost4, decay_momenta};
use crate::weak::tables::{lowest, FL_B, FL_C, FL_D, FL_S, FL_U, SB_P};
use hepmation_core::species::Lookup;
use hepmation_core::units::MQ_MEV;
use std::sync::OnceLock;

pub const W_FRAG: f64 = 2000.0;
pub const W_SHOWER: f64 = 3.0;
pub const SIM_PP: f64 = 2.0 * W_FRAG;
pub const W_SOFT: f64 = 3.0;
pub const W_STOP: f64 = 0.9;
pub const LUND_A: f64 = 0.68;
pub const LUND_B: f64 = 0.98;
pub const PT_SIGMA: f64 = 0.335;
pub const S_SUPP: f64 = 0.217;
pub const P_QQ: f64 = 0.081;
pub const DEC_FRAC: f64 = 0.15;
pub const ETA_SUP: f64 = 0.60;
pub const ETAP_SUP: f64 = 0.12;
pub const M_OMEGA: f64 = 782.66;
pub const M_ETAP: f64 = 957.78;

fn lund_rq(f: i64) -> (f64, f64) {
    match f {
        FL_C => (1.32, 1.5),
        FL_B => (0.855, 4.8),
        _ => (0.0, 0.0),
    }
}

fn vec_ratio(f: i64) -> f64 {
    match f {
        FL_S => 0.55,
        FL_C => 0.88,
        FL_B => 2.2,
        _ => 0.5,
    }
}

struct ZGrid {
    z: Vec<f64>,
    lz: Vec<f64>,
    l1z: Vec<f64>,
}

fn zgrid() -> &'static ZGrid {
    static G: OnceLock<ZGrid> = OnceLock::new();
    G.get_or_init(|| {
        let z = linspace(0.0005, 0.9995, 2000);
        let lz = z.iter().map(|v| v.ln()).collect();
        let l1z = z.iter().map(|v| (-v).ln_1p()).collect();
        ZGrid { z, lz, l1z }
    })
}

/// lund_z: light-cone fraction of a hadron of transverse mass^2 mT2 (GeV^2)
/// from an end of flavor f_end.
pub fn lund_z(np: &mut NumbaRng, mt2: f64, f_end: i64) -> f64 {
    let g = zgrid();
    let (rq, mq) = lund_rq(f_end);
    let k = -(1.0 + rq * LUND_B * mq * mq);
    let bm = LUND_B * mt2;
    let lf: Vec<f64> = (0..g.z.len()).map(|i| k * g.lz[i] + LUND_A * g.l1z[i] - bm / g.z[i]).collect();
    let mx = lf.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let c = super::cumsum(&lf.iter().map(|v| (v - mx).exp()).collect::<Vec<_>>());
    let r = np.random() * c[c.len() - 1];
    g.z[super::searchsorted(&c, r).min(g.z.len() - 1)]
}

pub fn vac_flavor(np: &mut NumbaRng) -> i64 {
    let r = np.random() * (2.0 + S_SUPP);
    if r < 1.0 {
        FL_U
    } else if r < 2.0 {
        FL_D
    } else {
        FL_S
    }
}

fn mes_m(lk: &Lookup, fq: i64, fa: i64, v: i64) -> f64 {
    lk.mes_m[lk.meson(fq, fa, v != 0) as usize]
}

/// new_meson: (descriptor, mass GeV) or None (eta / eta' suppression).
pub fn new_meson(np: &mut NumbaRng, lk: &Lookup, fq: i64, fa: i64) -> Option<(Hadron, f64)> {
    let r = vec_ratio(fq.max(fa));
    let vec = if np.random() < r / (1.0 + r) { 1 } else { 0 };
    if fq == fa && fq <= FL_S {
        let x = np.random();
        if vec == 1 {
            if fq != FL_S && x < 0.5 {
                return Some((Hadron::Res("ω"), M_OMEGA / 1000.0));
            }
            let f = fq;
            return Some((Hadron::Had { fq: f, fa: f, vec: 1 }, mes_m(lk, f, f, 1) / 1000.0));
        }
        let name = if fq == FL_S {
            if x < 0.475 {
                "η"
            } else {
                "η′"
            }
        } else if x < 0.5 {
            "π⁰"
        } else if x < 0.763 {
            "η"
        } else {
            "η′"
        };
        if name == "η" && np.random() > ETA_SUP {
            return None;
        }
        if name == "η′" {
            if np.random() > ETAP_SUP {
                return None;
            }
            return Some((Hadron::Res("η′"), M_ETAP / 1000.0));
        }
        let f = if name == "η" { FL_S } else { fq };
        return Some((Hadron::Had { fq: f, fa: f, vec: 0 }, mes_m(lk, f, f, 0) / 1000.0));
    }
    Some((Hadron::Had { fq, fa, vec }, mes_m(lk, fq, fa, vec) / 1000.0))
}

fn n_distinct(fs: &[i64; 3]) -> usize {
    if fs[0] == fs[1] && fs[1] == fs[2] {
        1
    } else if fs[0] != fs[1] && fs[1] != fs[2] && fs[0] != fs[2] {
        3
    } else {
        2
    }
}

/// new_baryon
pub fn new_baryon(np: &mut NumbaRng, lk: &Lookup, fs: [i64; 3], anti: bool) -> (Hadron, f64) {
    let code: usize = fs.iter().map(|&f| 1usize << (2 * f)).sum();
    let nd = n_distinct(&fs);
    let mut t: u8 = if nd == 1 || np.random() < DEC_FRAC {
        2
    } else if nd == 3 {
        if np.random() < 0.5 {
            0
        } else {
            1
        }
    } else {
        1
    };
    let mut sid = lk.baryon_code(code, t as usize) as i64;
    if sid < 0 {
        sid = lowest(lk, &fs.iter().map(|&f| (f, 0)).collect::<Vec<_>>()).0;
        t = if nd == 1 { 2 } else { 1 };
    }
    (Hadron::Bar { fs, anti, t }, lk.bar_m[sid as usize] / 1000.0)
}

/// end_rest: lightest hadron (GeV) the two ends can make together.
pub fn end_rest(lk: &Lookup, eq: End, ea: End) -> f64 {
    match (eq, ea) {
        (End::Dq(..), End::Dq(..)) => 2.0 * lk.bar_m[SB_P as usize] / 1000.0 + 0.3,
        (End::Dq(a, b), End::Q(f)) => lowest(lk, &[(a, 0), (b, 0), (f, 0)]).2 / 1000.0,
        (End::Q(f), End::Dq(a, b)) => lowest(lk, &[(f, 0), (a, 0), (b, 0)]).2 / 1000.0,
        (End::Q(q), End::Q(a)) => lowest(lk, &[(q, 0), (a, 1)]).2 / 1000.0,
    }
}

fn dot2(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn add2(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

/// The middle piece of a Lund fragmentation: (fq, fa, p4q, p4a, R), MeV.
pub type Middle = (i64, i64, V4, V4, V4);

/// lund_fragment: Lund hadrons split off the string's ends and the middle
/// piece, or None if a diquark end could not be closed.
pub fn lund_fragment(
    np: &mut NumbaRng,
    lk: &Lookup,
    pq: &V4,
    pa: &V4,
    fq: End,
    fa: End,
    three_d: bool,
) -> Option<(Vec<(Hadron, V4)>, Middle)> {
    let p = div4(&add4(pq, pa), 1000.0);
    let beta = beta_of(&p);
    let w = (p[0] * p[0] - dot3(&p[1..], &p[1..])).max(0.0).sqrt();
    let qc = boost4(&div4(pq, 1000.0), &neg3(&beta));
    let l = norm3(&qc[1..]).max(1e-12);
    let n = [qc[1] / l, qc[2] / l, qc[3] / l];
    let (e1, e2) = frame(&n, three_d);
    let (mut wp, mut wm) = (w, w);
    let (mut tq, mut ta) = ([0.0; 2], [0.0; 2]);
    let (mut endq, mut enda) = (fq, fa);
    let mut out: Vec<(Hadron, V4)> = Vec::new();
    let mut hist: Vec<(f64, f64, [f64; 2], [f64; 2], End, End)> = Vec::new();
    let mut no_qq = 0i64;
    let cm4 = |pp: f64, pm: f64, pt: [f64; 2]| -> V4 {
        let h = 0.5 * (pp - pm);
        [
            0.5 * (pp + pm),
            h * n[0] + pt[0] * e1[0] + pt[1] * e2[0],
            h * n[1] + pt[0] * e1[1] + pt[1] * e2[1],
            h * n[2] + pt[0] * e1[2] + pt[1] * e2[2],
        ]
    };
    for _ in 0..200 {
        let dq = endq.is_dq() || enda.is_dq();
        if !dq && wp * wm - dot2(add2(tq, ta), add2(tq, ta)) < cpow(W_STOP, 2.0) {
            break;
        }
        let mut tn = [0.0 + PT_SIGMA * np.normal(), 0.0 + PT_SIGMA * np.normal()];
        if !three_d {
            tn[1] = 0.0;
        }
        let qside = endq.is_dq() || (!enda.is_dq() && np.random() < 0.5);
        let end = if qside { endq } else { enda };
        let mut got: Option<(Hadron, f64, End)> = None;
        for _t in 0..10 {
            if let End::Dq(a, b) = end {
                let f = vac_flavor(np);
                let fs = if qside { [a, b, f] } else { [f, a, b] };
                let (h, m) = new_baryon(np, lk, fs, qside);
                got = Some((h, m, End::Q(f)));
            } else if no_qq == 0 && np.random() < P_QQ {
                let (f1, f2) = (vac_flavor(np), vac_flavor(np));
                let (h, m) = new_baryon(np, lk, [end.q(), f1, f2], !qside);
                got = Some((h, m, End::Dq(f1, f2)));
            } else {
                let f = vac_flavor(np);
                let g = if qside { new_meson(np, lk, end.q(), f) } else { new_meson(np, lk, f, end.q()) };
                let Some((h, m)) = g else { continue };
                got = Some((h, m, End::Q(f)));
            }
            break;
        }
        let Some((had, m, newend)) = got else { break };
        let zf = if let End::Q(f) = end { f } else { FL_U };
        let (pp, pm, wp2, wm2, tq2, ta2, eq2, ea2, pt);
        if qside {
            pt = [tq[0] - tn[0], tq[1] - tn[1]];
            let mt2 = m * m + dot2(pt, pt);
            pp = lund_z(np, mt2, zf) * wp;
            pm = mt2 / pp;
            (wp2, wm2, tq2, ta2) = (wp - pp, wm - pm, tn, ta);
            (eq2, ea2) = (newend, enda);
        } else {
            pt = [ta[0] + tn[0], ta[1] + tn[1]];
            let mt2 = m * m + dot2(pt, pt);
            pm = lund_z(np, mt2, zf) * wm;
            pp = mt2 / pm;
            (wp2, wm2, tq2, ta2) = (wp - pp, wm - pm, tq, [-tn[0], -tn[1]]);
            (eq2, ea2) = (endq, newend);
        }
        let rest2 = end_rest(lk, eq2, ea2) + 0.1;
        if wp2 <= 0.0 || wm2 <= 0.0 || wp2 * wm2 - dot2(add2(tq2, ta2), add2(tq2, ta2)) < rest2 * rest2 {
            if dq {
                if let Some(h) = hist.last() {
                    if !h.4.is_dq() && !h.5.is_dq() {
                        out.pop();
                        let h = hist.pop().unwrap();
                        (wp, wm, tq, ta, endq, enda) = h;
                        no_qq = 2;
                        continue;
                    }
                }
            }
            break;
        }
        hist.push((wp, wm, tq, ta, endq, enda));
        out.push((had, mul4(&boost4(&cm4(pp, pm, pt), &beta), 1000.0)));
        no_qq = (no_qq - 1).max(0);
        (wp, wm, tq, ta, endq, enda) = (wp2, wm2, tq2, ta2, eq2, ea2);
    }
    if endq.is_dq() || enda.is_dq() {
        return None;
    }
    let r = cm4(wp, wm, add2(tq, ta));
    let wr = (r[0] * r[0] - dot3(&r[1..], &r[1..])).max(1e-9).sqrt();
    let rest = end_rest(lk, endq, enda);
    let g = 1.0 + (wr - rest).max(0.0) / (2.0 * MQ_MEV / 1000.0);
    let pm_ = MQ_MEV / 1000.0 * (g * g - 1.0).sqrt();
    let br = beta_of(&r);
    let e0 = MQ_MEV / 1000.0 * g;
    let q4 = mul4(&boost4(&boost4(&[e0, pm_ * n[0], pm_ * n[1], pm_ * n[2]], &br), &beta), 1000.0);
    let a4 = mul4(&boost4(&boost4(&[e0, -pm_ * n[0], -pm_ * n[1], -pm_ * n[2]], &br), &beta), 1000.0);
    Some((out, (endq.q(), enda.q(), q4, a4, mul4(&boost4(&r, &beta), 1000.0))))
}

/// two_meson_min: lightest pair of mesons (MeV) with a u or d vacuum pair.
pub fn two_meson_min(lk: &Lookup, fq: i64, fa: i64) -> f64 {
    [FL_U, FL_D]
        .iter()
        .map(|&f| lowest(lk, &[(fq, 0), (f, 1)]).2 + lowest(lk, &[(f, 0), (fa, 1)]).2)
        .fold(f64::INFINITY, |a, b| if b < a { b } else { a })
}

/// two_mesons: the last break of a fast piece (ends fq, fa; total R, MeV;
/// quark end along n in its rest frame), or None if too light.
pub fn two_mesons(np: &mut NumbaRng, lk: &Lookup, fq: i64, fa: i64, r: &V4, n: &[f64; 3], three_d: bool) -> Option<Vec<Item>> {
    let w = (r[0] * r[0] - dot3(&r[1..], &r[1..])).max(0.0).sqrt();
    let br = beta_of(r);
    for tries in 0..12 {
        let f = if tries < 6 {
            vac_flavor(np)
        } else if tries % 2 == 1 {
            FL_U
        } else {
            FL_D
        };
        let (h1, h2, mut m1, mut m2);
        if tries < 6 {
            let g1 = new_meson(np, lk, fq, f);
            let g2 = new_meson(np, lk, f, fa);
            let (Some(g1), Some(g2)) = (g1, g2) else { continue };
            (h1, m1) = g1;
            (h2, m2) = g2;
        } else {
            h1 = Hadron::Had { fq, fa: f, vec: 0 };
            h2 = Hadron::Had { fq: f, fa, vec: 0 };
            m1 = mes_m(lk, fq, f, 0) / 1000.0;
            m2 = mes_m(lk, f, fa, 0) / 1000.0;
        }
        m1 *= 1000.0;
        m2 *= 1000.0;
        if m1 + m2 >= w {
            continue;
        }
        let pc = ((w * w - cpow(m1 + m2, 2.0)) * (w * w - cpow(m1 - m2, 2.0))).max(0.0).sqrt() / (2.0 * w);
        let (e1, e2) = frame(n, three_d);
        let mut t = [0.0 + PT_SIGMA * 1000.0 * np.normal(), 0.0 + PT_SIGMA * 1000.0 * np.normal()];
        if !three_d {
            t[1] = 0.0;
        }
        let mut pt = t[0].hypot(t[1]);
        if pt >= pc {
            let k = 0.5 * pc / pt;
            t = [t[0] * k, t[1] * k];
            pt = 0.5 * pc;
        }
        let a = (pc * pc - pt * pt).sqrt();
        let d: Vec<f64> = (0..3).map(|k| a * n[k] + t[0] * e1[k] + t[1] * e2[k]).collect();
        let p1 = boost4(&[(m1 * m1 + pc * pc).sqrt(), d[0], d[1], d[2]], &br);
        let p2 = boost4(&[(m2 * m2 + pc * pc).sqrt(), -d[0], -d[1], -d[2]], &br);
        return Some(vec![Item::of(h1, p1), Item::of(h2, p2)]);
    }
    None
}

/// res_items: omega or eta' (4-momentum p4, MeV) as its decay products.
pub fn res_items(np: &mut NumbaRng, lk: &Lookup, name: &str, p4: &V4, three_d: bool) -> Option<Vec<Item>> {
    let modes: &[(&str, f64)] = if name == "ω" {
        &[("π⁺π⁻π⁰", 0.893), ("π⁰γ", 0.084), ("π⁺π⁻", 0.0153)]
    } else {
        &[("π⁺π⁻η", 0.425), ("ρ⁰γ", 0.295), ("π⁰π⁰η", 0.224), ("ωγ", 0.025), ("γγ", 0.022)]
    };
    let mode = pick(np, modes);
    let parts: &[&str] = match mode {
        "π⁺π⁻π⁰" => &["π⁺", "π⁻", "π⁰"],
        "π⁰γ" => &["π⁰", "γ"],
        "π⁺π⁻" => &["π⁺", "π⁻"],
        "π⁺π⁻η" => &["π⁺", "π⁻", "η"],
        "ρ⁰γ" => &["ρ⁰", "γ"],
        "π⁰π⁰η" => &["π⁰", "π⁰", "η"],
        "ωγ" => &["ω", "γ"],
        _ => &["γ", "γ"],
    };
    let fq = |x: &str| match x {
        "π⁺" => (FL_U, FL_D, 0),
        "π⁻" => (FL_D, FL_U, 0),
        "π⁰" => (FL_U, FL_U, 0),
        "η" => (FL_S, FL_S, 0),
        _ => (FL_U, FL_U, 1),
    };
    let masses: Vec<f64> = parts
        .iter()
        .map(|&x| match x {
            "γ" => 0.0,
            "ω" => M_OMEGA,
            _ => {
                let (a, b, v) = fq(x);
                mes_m(lk, a, b, v)
            }
        })
        .collect();
    let m = if name == "ω" { M_OMEGA } else { M_ETAP };
    if py_sum(masses.iter().cloned()) >= m {
        return None;
    }
    let moms = decay_momenta(np, m, &masses, three_d);
    let beta = beta_of(p4);
    let mut out = Vec::new();
    for (x, q) in parts.iter().zip(moms.iter()) {
        let q = boost4(q, &beta);
        match *x {
            "γ" => out.push(Item::new(Kind::Gam, q)),
            "ω" => out.extend(res_items(np, lk, "ω", &q, three_d).unwrap_or_default()),
            _ => {
                let (a, b, v) = fq(x);
                out.push(Item::new(Kind::Had { fq: a, fa: b, vec: v }, q));
            }
        }
    }
    Some(out)
}

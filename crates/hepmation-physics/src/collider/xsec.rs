//! Electroweak cross sections of e+e- (and l+l-) collisions, the resonances,
//! initial-state radiation and the Sudakov pT of a boson in pp (collider.py).

use super::{cumsum, draw, linspace, searchsorted};
use crate::pymath::{cpow, np_sum, py_sum};
use crate::strong::numba_rng::NumbaRng;
use crate::weak::tables::{FL_B, FL_C, FL_D, FL_S, FL_U, ME_REAL, MMU, MTAU};
use std::f64::consts::PI;

pub const ALPHA: f64 = 1.0 / 137.036;
pub const GEV2_NB: f64 = 389379.0;
pub const E_SPREAD: f64 = 3.0e-4;
pub const LIGHT_ON: f64 = 1.1;
pub const M_D: f64 = 1.8648;
pub const M_B: f64 = 5.2797;
pub const G_F: f64 = 1.1663787e-5;
pub const M_Z: f64 = 91.1876;
pub const M_W: f64 = 80.377;
pub const M_H: f64 = 125.25;
pub const M_T: f64 = 172.57;
pub const SW2: f64 = 0.23153;
pub const ALPHA_S: f64 = 0.118;
pub const H_WIDTH: f64 = 0.0041;
pub const ME_GEV: f64 = 0.00051099895;
pub const ISR_N: usize = 160;
pub const ISR_KT: f64 = 1.0;
pub const EE_RANGE: (f64, f64) = (0.6, 500.0);
pub const PP_RANGE: (f64, f64) = (2.2, 1000.0);
pub const CUSTOM_RANGE: (f64, f64) = (0.6, 1000.0);
/// pp on a fixed target: the beam proton's proper velocity stays below the
/// sim's VMAX_REL (a 4.7 TeV beam), so √s ≤ 90 GeV (SPS 400 GeV: 27.4 GeV)
pub const PP_FIXED_RANGE: (f64, f64) = (2.2, 90.0);

/// Fixed target: the beam's lab energy (GeV) that gives √s on a target at rest,
/// both of mass m (GeV): E = (s - 2 m²) / (2 m).
pub fn fixed_beam_e(rs: f64, m: f64) -> f64 {
    (rs * rs - 2.0 * m * m) / (2.0 * m)
}

/// Fixed target: √s of a beam of lab energy e (GeV) on a target at rest.
pub fn fixed_rs(e: f64, m: f64) -> f64 {
    (2.0 * m * m + 2.0 * m * e).sqrt()
}

pub fn sig_mumu() -> f64 {
    4.0 * PI * cpow(ALPHA, 2.0) / 3.0 * GEV2_NB
}

/// e_q^2 by flavor
pub fn eq2(f: i64) -> f64 {
    if f == FL_U || f == FL_C {
        4.0 / 9.0
    } else {
        1.0 / 9.0
    }
}

/// Vector resonances: name, M (GeV), total width, e+e- width (GeV).
pub const RES: [(&str, f64, f64, f64); 10] = [
    ("ρ", 0.77526, 0.1491, 7.04e-6),
    ("ω", 0.78266, 0.00868, 0.60e-6),
    ("φ", 1.019461, 0.004249, 1.27e-6),
    ("J/ψ", 3.096900, 92.6e-6, 5.53e-6),
    ("Υ", 9.46030, 54.02e-6, 1.340e-6),
    ("ψ(2S)", 3.686097, 294e-6, 2.33e-6),
    ("ψ(3770)", 3.7737, 0.0272, 0.262e-6),
    ("Υ(2S)", 10.02326, 31.98e-6, 0.612e-6),
    ("Υ(3S)", 10.3552, 20.32e-6, 0.443e-6),
    ("Υ(4S)", 10.5794, 0.0205, 0.272e-6),
];

/// A resonance decay mode (RES_DECAY): a lepton pair label, named hadrons,
/// "ggg", "γgg" or "light".
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ResMode {
    Ll(&'static str),
    Had(&'static [&'static str]),
    Ggg,
    Ggam,
    Light,
}

/// RES_DECAY: weight < 0 is None (the rest).
pub fn res_decay(name: &str) -> Option<&'static [(ResMode, f64)]> {
    use ResMode::*;
    const JPSI: [(ResMode, f64); 5] = [(Ll("ee"), 0.0597), (Ll("μμ"), 0.0597), (Light, 0.135), (Ggam, 0.088), (Ggg, -1.0)];
    const UPS: [(ResMode, f64); 6] =
        [(Ll("ee"), 0.0238), (Ll("μμ"), 0.0248), (Ll("ττ"), 0.0260), (Light, 0.088), (Ggam, 0.022), (Ggg, -1.0)];
    const PSI2: [(ResMode, f64); 8] = [
        (Ll("ee"), 0.00793),
        (Ll("μμ"), 0.0080),
        (Ll("ττ"), 0.0031),
        (Had(&["J/ψ", "π⁺", "π⁻"]), 0.3469),
        (Had(&["J/ψ", "π⁰", "π⁰"]), 0.1824),
        (Light, 0.0173),
        (Ggam, 0.0103),
        (Ggg, -1.0),
    ];
    const PSI3770: [(ResMode, f64); 3] = [(Had(&["D⁰", "D̄⁰"]), 0.52), (Had(&["D⁺", "D⁻"]), 0.41), (Light, -1.0)];
    const UPS2: [(ResMode, f64); 8] = [
        (Ll("ee"), 0.0191),
        (Ll("μμ"), 0.0193),
        (Ll("ττ"), 0.0200),
        (Had(&["Υ", "π⁺", "π⁻"]), 0.1785),
        (Had(&["Υ", "π⁰", "π⁰"]), 0.0860),
        (Light, 0.068),
        (Ggam, 0.0187),
        (Ggg, -1.0),
    ];
    const UPS3: [(ResMode, f64); 8] = [
        (Ll("ee"), 0.0218),
        (Ll("μμ"), 0.0218),
        (Ll("ττ"), 0.0229),
        (Had(&["Υ", "π⁺", "π⁻"]), 0.0437),
        (Had(&["Υ", "π⁰", "π⁰"]), 0.0220),
        (Light, 0.077),
        (Ggam, 0.0097),
        (Ggg, -1.0),
    ];
    const UPS4: [(ResMode, f64); 2] = [(Had(&["B⁺", "B⁻"]), 0.514), (Had(&["B⁰", "B̄⁰"]), 0.486)];
    Some(match name {
        "J/ψ" => &JPSI,
        "Υ" => &UPS,
        "ψ(2S)" => &PSI2,
        "ψ(3770)" => &PSI3770,
        "Υ(2S)" => &UPS2,
        "Υ(3S)" => &UPS3,
        "Υ(4S)" => &UPS4,
        _ => return None,
    })
}

/// HAD_Q: the sim's mesons by name (quark, antiquark, vector).
pub fn had_q(name: &str) -> (i64, i64, i64) {
    match name {
        "J/ψ" => (FL_C, FL_C, 1),
        "Υ" => (FL_B, FL_B, 1),
        "π⁺" => (FL_U, FL_D, 0),
        "π⁻" => (FL_D, FL_U, 0),
        "π⁰" => (FL_U, FL_U, 0),
        "K⁺" => (FL_U, FL_S, 0),
        "K⁻" => (FL_S, FL_U, 0),
        "K⁰" => (FL_D, FL_S, 0),
        "K̄⁰" => (FL_S, FL_D, 0),
        "D⁰" => (FL_C, FL_U, 0),
        "D̄⁰" => (FL_U, FL_C, 0),
        "D⁺" => (FL_C, FL_D, 0),
        "D⁻" => (FL_D, FL_C, 0),
        "B⁺" => (FL_U, FL_B, 0),
        "B⁻" => (FL_B, FL_U, 0),
        "B⁰" => (FL_D, FL_B, 0),
        "B̄⁰" => (FL_B, FL_D, 0),
        _ => panic!("HAD_Q {name}"),
    }
}

pub fn ll_txt(lab: &str) -> &'static str {
    match lab {
        "ee" => "e⁺e⁻",
        "μμ" => "μ⁺μ⁻",
        "ττ" => "τ⁺τ⁻",
        _ => "",
    }
}

/// gstar_flavor
pub fn gstar_flavor(np: &mut NumbaRng, m: f64) -> i64 {
    let mut fl = vec![FL_U, FL_D, FL_S];
    if m > 2.0 * M_D {
        fl.push(FL_C);
    }
    let w: Vec<f64> = fl.iter().map(|&f| eq2(f)).collect();
    fl[draw(np, &w)]
}

/// FERMIONS: label -> (charge, T3, colors, threshold mass GeV)
pub fn fermion(lab: &str) -> (f64, f64, i64, f64) {
    match lab {
        "ee" => (-1.0, -0.5, 1, ME_REAL / 1000.0),
        "μμ" => (-1.0, -0.5, 1, MMU / 1000.0),
        "ττ" => (-1.0, -0.5, 1, MTAU / 1000.0),
        "νν" => (0.0, 0.5, 1, 0.0),
        "qu" => (2.0 / 3.0, 0.5, 3, 0.0),
        "qd" => (-1.0 / 3.0, -0.5, 3, 0.0),
        "qs" => (-1.0 / 3.0, -0.5, 3, 0.0),
        "qc" => (2.0 / 3.0, 0.5, 3, M_D),
        "qb" => (-1.0 / 3.0, -0.5, 3, M_B),
        "qt" => (2.0 / 3.0, 0.5, 3, M_T),
        _ => panic!("fermion {lab}"),
    }
}

pub const FERMION_LABS: [&str; 10] = ["ee", "μμ", "ττ", "νν", "qu", "qd", "qs", "qc", "qb", "qt"];

pub fn couplings(lab: &str) -> (f64, f64) {
    let (q, t3, _, _) = fermion(lab);
    (t3 - 2.0 * q * SW2, t3)
}

pub fn z_partial(lab: &str) -> f64 {
    let (_, _, nc, _) = fermion(lab);
    let (gv, ga) = couplings(lab);
    let mut g = nc as f64 * G_F * cpow(M_Z, 3.0) / (6.0 * 2f64.sqrt() * PI) * (gv * gv + ga * ga);
    if nc == 3 {
        g *= 1.0 + ALPHA_S / PI;
    }
    if lab == "νν" {
        g *= 3.0;
    }
    g
}

/// Z_WIDTHS in FERMIONS order (no t t-bar)
pub fn z_widths() -> Vec<(&'static str, f64)> {
    FERMION_LABS.iter().filter(|&&l| l != "qt").map(|&l| (l, z_partial(l))).collect()
}

pub fn gamma_z() -> f64 {
    py_sum(z_widths().iter().map(|w| w.1))
}

pub fn alpha_run(e: f64) -> f64 {
    if e <= 1.0 {
        return ALPHA;
    }
    1.0 / (137.036 - 8.13 * e.ln() / M_Z.ln())
}

pub fn beta_fac(e: f64, m: f64) -> f64 {
    if e <= 2.0 * m {
        return 0.0;
    }
    let b = (1.0 - cpow(2.0 * m / e, 2.0)).sqrt();
    b * (3.0 - b * b) / 2.0
}

pub fn ff_sigma(lab: &str, e: f64) -> f64 {
    let (q, _, nc, m) = fermion(lab);
    let s_ = e * e;
    let a = alpha_run(e);
    let k = 2f64.sqrt() * G_F * cpow(M_Z, 2.0) / (4.0 * PI * a);
    let gz = gamma_z();
    let den = cpow(s_ - cpow(M_Z, 2.0), 2.0) + cpow(M_Z * gz, 2.0);
    let re = k * s_ * (s_ - cpow(M_Z, 2.0)) / den;
    let ab2 = k * k * s_ * s_ / den;
    let (gve, gae) = couplings("ee");
    let (gvf, gaf) = couplings(lab);
    let br = q * q - 2.0 * q * gve * gvf * re + (cpow(gve, 2.0) + cpow(gae, 2.0)) * (cpow(gvf, 2.0) + cpow(gaf, 2.0)) * ab2;
    let mut sg = nc as f64 * 4.0 * PI * a * a / (3.0 * s_) * br * GEV2_NB * beta_fac(e, m);
    if nc == 3 {
        sg *= if e > 20.0 { 1.0 + ALPHA_S / PI } else { 1.0 };
    }
    if lab == "νν" {
        sg *= 3.0;
    }
    sg
}

pub fn zh_sigma(e: f64) -> f64 {
    let s_ = e * e;
    if e <= M_Z + M_H {
        return 0.0;
    }
    let lam = (1.0 - cpow(M_H + M_Z, 2.0) / s_) * (1.0 - cpow(M_H - M_Z, 2.0) / s_);
    let (ve, ae) = (-1.0 + 4.0 * SW2, -1.0);
    cpow(G_F, 2.0) * cpow(M_Z, 4.0) / (96.0 * PI * s_) * (ve * ve + ae * ae) * lam.sqrt() * (lam + 12.0 * cpow(M_Z, 2.0) / s_)
        / cpow(1.0 - cpow(M_Z, 2.0) / s_, 2.0)
        * GEV2_NB
}

pub const WW_TABLE: [(f64, f64); 17] = [
    (155.0, 0.0),
    (158.0, 0.5),
    (160.0, 2.0),
    (161.3, 3.7),
    (162.0, 4.2),
    (165.0, 7.5),
    (172.0, 12.0),
    (183.0, 15.9),
    (189.0, 16.4),
    (196.0, 16.9),
    (200.0, 17.0),
    (207.0, 17.1),
    (240.0, 16.5),
    (300.0, 13.6),
    (350.0, 11.8),
    (400.0, 10.0),
    (500.0, 7.46),
];
pub const ZZ_TABLE: [(f64, f64); 10] = [
    (181.0, 0.0),
    (183.0, 0.25),
    (189.0, 0.66),
    (196.0, 0.88),
    (200.0, 0.95),
    (207.0, 1.0),
    (240.0, 1.05),
    (300.0, 0.85),
    (400.0, 0.6),
    (500.0, 0.45),
];

pub fn table_sigma(tab: &[(f64, f64)], e: f64) -> f64 {
    if e <= tab[0].0 {
        return 0.0;
    }
    if e >= tab[tab.len() - 1].0 {
        return tab[tab.len() - 1].1 * 1e-3;
    }
    for w in tab.windows(2) {
        let ((e0, s0), (e1, s1)) = (w[0], w[1]);
        if e0 <= e && e <= e1 {
            return (s0 + (s1 - s0) * (e - e0) / (e1 - e0)) * 1e-3;
        }
    }
    0.0
}

pub fn res_sigma(e: f64, m: f64, g: f64, gee: f64) -> f64 {
    let sw = E_SPREAD * e;
    if g < 2.0 * sw {
        let area = 6.0 * cpow(PI, 2.0) * gee / (m * m);
        return area / ((2.0 * PI).sqrt() * sw) * (-0.5 * cpow((e - m) / sw, 2.0)).exp() * GEV2_NB;
    }
    let s = e * e;
    12.0 * PI / s * m * m * gee * g / (cpow(s - m * m, 2.0) + m * m * g * g) * GEV2_NB
}

/// Energies for an R scan or its model curve from lo to hi: n even steps plus,
/// for every resonance of RES inside the range, points across its peak (its
/// width folded with the beam-energy spread), so that narrow states such as
/// J/ψ (Γ = 93 keV, a peak about 1 MeV wide) are never stepped over.
pub fn scan_grid(lo: f64, hi: f64, n: usize, per_peak: usize) -> Vec<f64> {
    let mut es = if n > 1 { linspace(lo, hi, n) } else { vec![lo] };
    for (_, m, g, _) in RES {
        if m < lo || m > hi {
            continue;
        }
        let half = (E_SPREAD * m).max(0.5 * g);
        let k = per_peak.max(3);
        for i in 0..k {
            let x = m + 3.0 * half * (2.0 * i as f64 / (k - 1) as f64 - 1.0);
            if x > lo && x < hi {
                es.push(x);
            }
        }
        es.push(m);
    }
    es.sort_by(|a, b| a.partial_cmp(b).unwrap());
    es.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    es
}

/// SPREAD and H_LL by beam lepton
fn spread(beam: &str) -> f64 {
    match beam {
        "μ" => 2.1e-5,
        _ => E_SPREAD,
    }
}

fn h_ll(beam: &str) -> f64 {
    match beam {
        "e" => 0.000218 * cpow(ME_REAL / MMU, 2.0),
        "μ" => 0.000218,
        _ => 0.0627,
    }
}

pub fn beam_m(beam: &str) -> f64 {
    match beam {
        "e" => ME_REAL / 1000.0,
        "μ" => MMU / 1000.0,
        _ => MTAU / 1000.0,
    }
}

pub fn h_sigma(e: f64, beam: &str) -> f64 {
    let sw = spread(beam) * e;
    let gll = h_ll(beam) * H_WIDTH;
    let (mut tot, mut wsum) = (0.0, 0.0);
    for g in linspace(-4.0, 4.0, 41) {
        let ee = e + sw * g;
        let w = (-0.5 * g * g).exp();
        let s = ee * ee;
        tot += w * 4.0 * PI * gll * H_WIDTH / (cpow(s - cpow(M_H, 2.0), 2.0) + cpow(M_H * H_WIDTH, 2.0));
        wsum += w;
    }
    tot / wsum * GEV2_NB
}

/// ee_channels: [(label, sigma nb)]
pub fn ee_channels(e: f64, beam: &str) -> Vec<(&'static str, f64)> {
    let mut out: Vec<(&'static str, f64)> =
        ["ee", "μμ", "ττ", "νν", "qc", "qb", "qt"].iter().map(|&l| (l, ff_sigma(l, e))).collect();
    if e > LIGHT_ON {
        for l in ["qu", "qd", "qs"] {
            out.push((l, ff_sigma(l, e)));
        }
    }
    for (name, m, g, gee) in RES {
        out.push((name, res_sigma(e, m, g, gee)));
    }
    out.push(("WW", table_sigma(&WW_TABLE, e)));
    out.push(("ZZ", table_sigma(&ZZ_TABLE, e)));
    out.push(("ZH", zh_sigma(e)));
    if beam != "e" {
        out.push(("H", h_sigma(e, beam)));
    }
    out
}

fn is_quark_lab(l: &str) -> bool {
    matches!(l, "qu" | "qd" | "qs" | "qc" | "qb")
}

/// ee_rates: (sigma_had, sigma of all mu+mu- events, QED sigma_mumu), nb
pub fn ee_rates(e: f64) -> (f64, f64, f64) {
    let (mut had, mut mm) = (0.0, 0.0);
    let qed = sig_mumu() / (e * e) * beta_fac(e, MMU / 1000.0);
    for (lab, sg) in ee_channels(e, "e") {
        if lab == "μμ" {
            mm += sg;
        } else if let Some(modes) = res_decay(lab) {
            let ll = py_sum(modes.iter().filter(|m| matches!(m.0, ResMode::Ll(_))).map(|m| m.1));
            had += sg * (1.0 - ll);
            mm += sg * py_sum(modes.iter().filter(|m| m.0 == ResMode::Ll("μμ")).map(|m| m.1));
        } else if is_quark_lab(lab) || matches!(lab, "ρ" | "ω" | "φ" | "qt") {
            had += sg;
        }
    }
    (had, mm, qed)
}

pub fn ee_r(e: f64) -> f64 {
    let (had, _, qed) = ee_rates(e);
    if qed > 0.0 {
        had / qed
    } else {
        0.0
    }
}

/// isr_draw: fraction x of s lost to initial-state photons, drawn from
/// G(x) sigma(s'); `sigma_tot` the total cross section at E'.
pub fn isr_draw(np: &mut NumbaRng, e: f64, sigma_tot: impl Fn(f64) -> f64, m: f64) -> f64 {
    let beta = 2.0 * ALPHA / PI * (2.0 * (e / m).ln() - 1.0);
    let xmax = 1.0 - cpow(EE_RANGE.0 / e, 2.0);
    if xmax <= 0.0 {
        return 0.0;
    }
    let um = cpow(xmax, beta);
    let du = um / ISR_N as f64;
    let mut ws = Vec::with_capacity(ISR_N);
    for i in 0..ISR_N {
        let u = (i as f64 + 0.5) * du;
        let x = cpow(u, 1.0 / beta);
        let g = (1.0 + 0.75 * beta) - (1.0 - 0.5 * x) * cpow(x, 1.0 - beta);
        ws.push(g.max(0.0) * du * sigma_tot(e * (1.0 - x).sqrt()));
    }
    let tot = np_sum(&ws);
    if tot <= 0.0 {
        return 0.0;
    }
    let i = searchsorted(&cumsum(&ws), np.random() * tot);
    let u = ((i.min(ISR_N - 1)) as f64 + np.random()) * du;
    cpow(u, 1.0 / beta)
}

pub fn sudakov(pt: f64, q: f64, c: f64, b: f64) -> f64 {
    let n = 120;
    let (l0, l1) = ((pt * pt).ln(), (q * q).ln());
    let mut tot = 0.0;
    for i in 0..n {
        let l = l0 + (i as f64 + 0.5) / n as f64 * (l1 - l0);
        tot += (c * super::shower::alpha_s(l.exp()) / PI * ((l1 - l) - b)).max(0.0);
    }
    (-tot * (l1 - l0) / n as f64).exp()
}

/// isr_pt: boson pT (GeV) from one ISR emission (Sudakov).
pub fn isr_pt(np: &mut NumbaRng, q: f64, gluons: bool) -> f64 {
    let (c, b) = if gluons { (3.0, 1.917) } else { (4.0 / 3.0, 1.5) };
    let r = np.random();
    let mut pt = 0.0;
    if r > sudakov(1.0, q, c, b) {
        let (mut lo, mut hi) = (0.0, q.ln());
        for _ in 0..30 {
            let mid = 0.5 * (lo + hi);
            if sudakov(mid.exp(), q, c, b) < r {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        pt = (0.5 * (lo + hi)).exp();
    }
    pt
}

/// W decay modes: lepton labels or (up, down) quark pairs, with weights.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WMode {
    L(&'static str),
    Q(i64, i64),
}

pub fn w_modes() -> Vec<(WMode, f64)> {
    let k = 3.0 * (1.0 + ALPHA_S / PI);
    vec![
        (WMode::L("eν"), 1.0),
        (WMode::L("μν"), 1.0),
        (WMode::L("τν"), 1.0),
        (WMode::Q(FL_U, FL_D), k * cpow(0.97373, 2.0)),
        (WMode::Q(FL_U, FL_S), k * cpow(0.2243, 2.0)),
        (WMode::Q(FL_U, FL_B), k * cpow(0.00382, 2.0)),
        (WMode::Q(FL_C, FL_D), k * cpow(0.221, 2.0)),
        (WMode::Q(FL_C, FL_S), k * cpow(0.975, 2.0)),
        (WMode::Q(FL_C, FL_B), k * cpow(0.0408, 2.0)),
    ]
}

pub const H_MODES: [(&str, f64); 9] = [
    ("bb", 0.582),
    ("WW*", 0.214),
    ("gg", 0.0818),
    ("ττ", 0.0627),
    ("cc", 0.0289),
    ("ZZ*", 0.0262),
    ("γγ", 0.00227),
    ("Zγ", 0.00153),
    ("μμ", 0.000218),
];

//! Meson levels: the orbital and radial excitations of a quark-antiquark pair
//! (ψ(2S), χ_cJ, h_c, the Υ family, f₂(1270), η′, ...).
//!
//! The sim's hadron species follow from flavors and spins alone (section 2 of
//! MODEL.md); an excited q q̄ is a stretched string. A level gives that string a
//! quantum-mechanical identity: a q q̄ of the level's flavor and spin state with
//! the level's mass. It is made as a real meson of the sim, stretched until its
//! rest energy is the level's mass (`exec::World::stretch_to_mass`), and decays
//! by the mechanisms its quantum numbers allow, with every product a real object
//! of the sim:
//!
//! - lepton pairs (³S₁ only, through a virtual photon);
//! - radiative transitions (E1, M1): a photon, and the same q q̄ restretched to the
//!   lower level's mass with that level's spins (so a cascade ψ(2S) → γ χ_c1 →
//!   γ γ J/ψ → ... happens step by step in the box);
//! - hadronic transitions (two gluons or one η emitted by the heavy pair, which
//!   hadronize into π π or η): the lower level plus the named light hadrons;
//! - annihilation into gluons: a closed string loop (g g for C = + states,
//!   g g g and γ g g for C = − states), or a light q q̄ string (γ* → q q̄; and the
//!   q q̄ g of χ_c1, χ_b1, which Landau–Yang forbids from going to g g);
//! - strong decays through the sim's own vacuum-pair splitting (light levels and
//!   anything above open flavor), weighted by p*^(2ℓ+1) for decay orbital ℓ.
//!
//! Branching fractions are the PDG's (the remainder goes to the annihilation
//! mode), as for J/ψ and Υ; they decide how often each mechanism runs, not what
//! the final hadrons are. Lifetimes longer than `ONIUM_LIFE` (8 fm/c) are
//! compressed to it, like J/ψ's.
//!
//! Heavy quarkonia below open flavor are recognised by mass: a c c̄ or b b̄ is
//! the level of its flavor and spin state nearest its invariant mass (the
//! projection of the classical string onto the nearest eigenstate). The ground
//! states (η_c, J/ψ, η_b, Υ) keep their own decays (tables.rs). Light levels
//! overlap with ordinary stretched strings, so a light q q̄ is a level only when
//! it was made as one (a tag on its quarks' uids, `Tables::tags`).

use super::tables::{FL_B, FL_C, FL_S, FL_U, LE_EM, LE_MUM, LE_TAUM};

/// How a level decays.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Dk {
    /// a lepton pair (the lepton's kind)
    Ll(i64),
    /// a transition: the lower level (by name), photons, light hadrons
    Tr(&'static str, i64, &'static [&'static str]),
    /// annihilation into two gluons (closed string loop)
    Gg,
    /// three gluons (closed string loop, Ore–Powell energies)
    Ggg,
    /// γ g g
    GamGg,
    /// γ* → q q̄ (light string, weight e_q²)
    Gstar,
    /// q q̄ g (light string, flavor blind)
    Qqg,
    /// two photons
    GamGam,
    /// strong decay by the sim's vacuum-pair splitting, decay orbital ℓ
    Strong(i64),
}

/// One meson level.
#[derive(Clone, Copy, Debug)]
pub struct Level {
    pub name: &'static str,
    /// quark flavor (the antiquark has the same); FL_U means u ū or d d̄
    pub fl: i64,
    /// total quark spin (1: aligned spins)
    pub s: i64,
    pub l: i64,
    pub j: i64,
    /// n, the radial quantum number
    pub n: i64,
    pub p: i64,
    pub c: i64,
    /// mass and total width (MeV, PDG)
    pub m: f64,
    pub width: f64,
    /// a species of its own (decays by tables.rs)
    pub ground: bool,
    /// made directly in e⁺e⁻ (J^PC = 1⁻⁻), its e⁺e⁻ width (keV)
    pub gee: f64,
    /// decays, branching fraction (< 0: the rest)
    pub decays: &'static [(Dk, f64)],
}

impl Level {
    pub fn jpc(&self) -> String {
        let sg = |v: i64| if v > 0 { "+" } else { "−" };
        format!("{}{}{}", self.j, sg(self.p), sg(self.c))
    }

    pub fn family(&self) -> &'static str {
        match self.fl {
            FL_C => "Charmonium (c c̄)",
            FL_B => "Bottomonium (b b̄)",
            _ => "Light unflavored",
        }
    }

    pub fn quarks(&self) -> &'static str {
        match self.fl {
            FL_C => "c c̄",
            FL_B => "b b̄",
            FL_S => "s s̄",
            _ => "u ū / d d̄",
        }
    }

    /// heavy quarkonium (recognised by mass)
    pub fn heavy(&self) -> bool {
        self.fl == FL_C || self.fl == FL_B
    }
}

use Dk::*;

const fn lv(name: &'static str, fl: i64, s: i64, l: i64, j: i64, n: i64, p: i64, c: i64, m: f64, width: f64,
            gee: f64, decays: &'static [(Dk, f64)]) -> Level {
    Level { name, fl, s, l, j, n, p, c, m, width, ground: false, gee, decays }
}

const fn gr(name: &'static str, fl: i64, s: i64, m: f64, width: f64, gee: f64) -> Level {
    let (p, c) = if s == 1 { (-1, -1) } else { (-1, 1) };
    Level { name, fl, s, l: 0, j: s, n: 1, p, c, m, width, ground: true, gee, decays: &[] }
}

const PIPI_C: [&str; 2] = ["π⁺", "π⁻"];
const PI0PI0: [&str; 2] = ["π⁰", "π⁰"];
const ETA: [&str; 1] = ["η"];

/// Every level (PDG 2024 masses, widths, branching fractions).
pub const LEVELS: &[Level] = &[
    // ---- light unflavored ----
    gr("π⁰", FL_U, 0, 134.977, 7.8e-6, 0.0),
    gr("ρ⁰", FL_U, 1, 775.26, 149.1, 7.04),
    gr("η", FL_S, 0, 547.862, 1.31e-3, 0.0),
    gr("φ", FL_S, 1, 1019.461, 4.249, 1.27),
    lv("ω(782)", FL_U, 1, 0, 1, 1, -1, -1, 782.66, 8.68, 0.60,
       &[(Tr("π⁰", 0, &PIPI_C), 0.892), (Tr("π⁰", 1, &[]), 0.0835), (Strong(1), -1.0)]),
    lv("η′(958)", FL_S, 0, 0, 0, 1, -1, 1, 957.78, 0.188, 0.0,
       &[(Tr("η", 0, &PIPI_C), 0.425), (Tr("η", 0, &PI0PI0), 0.224), (Tr("ρ⁰", 1, &[]), 0.295), (GamGam, -1.0)]),
    lv("f₂(1270)", FL_U, 1, 1, 2, 1, 1, 1, 1275.4, 186.6, 0.0, &[(Strong(2), 1.0)]),
    lv("f₂′(1525)", FL_S, 1, 1, 2, 1, 1, 1, 1517.4, 86.0, 0.0, &[(Strong(2), 1.0)]),
    lv("f₀(1710)", FL_S, 1, 1, 0, 1, 1, 1, 1733.0, 150.0, 0.0, &[(Strong(0), 1.0)]),
    // ---- charmonium ----
    gr("ηc", FL_C, 0, 2983.9, 30.5, 0.0),
    gr("J/ψ", FL_C, 1, 3096.9, 0.0926, 5.53),
    lv("χc0(1P)", FL_C, 1, 1, 0, 1, 1, 1, 3414.71, 10.7, 0.0, &[(Tr("J/ψ", 1, &[]), 0.0141), (Gg, -1.0)]),
    lv("χc1(1P)", FL_C, 1, 1, 1, 1, 1, 1, 3510.67, 0.84, 0.0, &[(Tr("J/ψ", 1, &[]), 0.343), (Qqg, -1.0)]),
    lv("hc(1P)", FL_C, 0, 1, 1, 1, 1, -1, 3525.37, 0.78, 0.0, &[(Tr("ηc", 1, &[]), 0.60), (Ggg, -1.0)]),
    lv("χc2(1P)", FL_C, 1, 1, 2, 1, 1, 1, 3556.17, 1.97, 0.0, &[(Tr("J/ψ", 1, &[]), 0.195), (Gg, -1.0)]),
    lv("ηc(2S)", FL_C, 0, 0, 0, 2, -1, 1, 3637.7, 11.8, 0.0, &[(Gg, 1.0)]),
    lv("ψ(2S)", FL_C, 1, 0, 1, 2, -1, -1, 3686.10, 0.294, 2.33,
       &[(Ll(LE_EM), 0.00793), (Ll(LE_MUM), 0.0080), (Ll(LE_TAUM), 0.0031), (Tr("J/ψ", 0, &PIPI_C), 0.3469),
         (Tr("J/ψ", 0, &PI0PI0), 0.1824), (Tr("J/ψ", 0, &ETA), 0.0337), (Tr("χc0(1P)", 1, &[]), 0.0977),
         (Tr("χc1(1P)", 1, &[]), 0.0975), (Tr("χc2(1P)", 1, &[]), 0.0936), (Tr("ηc", 1, &[]), 0.0034),
         (Gstar, 0.0173), (GamGg, 0.0103), (Ggg, -1.0)]),
    lv("ψ(3770)", FL_C, 1, 2, 1, 1, -1, -1, 3773.7, 27.2, 0.262, &[(Strong(1), 1.0)]),
    // ---- bottomonium ----
    gr("ηb", FL_B, 0, 9398.7, 10.0, 0.0),
    gr("Υ", FL_B, 1, 9460.30, 0.05402, 1.340),
    lv("χb0(1P)", FL_B, 1, 1, 0, 1, 1, 1, 9859.44, 0.0, 0.0, &[(Tr("Υ", 1, &[]), 0.0194), (Gg, -1.0)]),
    lv("χb1(1P)", FL_B, 1, 1, 1, 1, 1, 1, 9892.78, 0.0, 0.0, &[(Tr("Υ", 1, &[]), 0.352), (Qqg, -1.0)]),
    lv("hb(1P)", FL_B, 0, 1, 1, 1, 1, -1, 9899.3, 0.0, 0.0, &[(Tr("ηb", 1, &[]), 0.52), (Ggg, -1.0)]),
    lv("χb2(1P)", FL_B, 1, 1, 2, 1, 1, 1, 9912.21, 0.0, 0.0, &[(Tr("Υ", 1, &[]), 0.180), (Gg, -1.0)]),
    lv("ηb(2S)", FL_B, 0, 0, 0, 2, -1, 1, 9999.0, 0.0, 0.0, &[(Gg, 1.0)]),
    lv("Υ(2S)", FL_B, 1, 0, 1, 2, -1, -1, 10023.26, 0.03198, 0.612,
       &[(Ll(LE_EM), 0.0191), (Ll(LE_MUM), 0.0193), (Ll(LE_TAUM), 0.0200), (Tr("Υ", 0, &PIPI_C), 0.1785),
         (Tr("Υ", 0, &PI0PI0), 0.0860), (Tr("χb0(1P)", 1, &[]), 0.038), (Tr("χb1(1P)", 1, &[]), 0.069),
         (Tr("χb2(1P)", 1, &[]), 0.0715), (Gstar, 0.068), (GamGg, 0.0187), (Ggg, -1.0)]),
    lv("Υ₂(1D)", FL_B, 1, 2, 2, 1, -1, -1, 10163.7, 0.0, 0.0,
       &[(Tr("χb1(1P)", 1, &[]), 0.6), (Tr("χb2(1P)", 1, &[]), 0.3), (Ggg, -1.0)]),
    lv("χb0(2P)", FL_B, 1, 1, 0, 2, 1, 1, 10232.5, 0.0, 0.0,
       &[(Tr("Υ(2S)", 1, &[]), 0.0138), (Tr("Υ", 1, &[]), 0.009), (Gg, -1.0)]),
    lv("χb1(2P)", FL_B, 1, 1, 1, 2, 1, 1, 10255.46, 0.0, 0.0,
       &[(Tr("Υ(2S)", 1, &[]), 0.199), (Tr("Υ", 1, &[]), 0.099), (Qqg, -1.0)]),
    lv("hb(2P)", FL_B, 0, 1, 1, 2, 1, -1, 10259.8, 0.0, 0.0,
       &[(Tr("ηb(2S)", 1, &[]), 0.48), (Tr("ηb", 1, &[]), 0.22), (Ggg, -1.0)]),
    lv("χb2(2P)", FL_B, 1, 1, 2, 2, 1, 1, 10268.65, 0.0, 0.0,
       &[(Tr("Υ(2S)", 1, &[]), 0.106), (Tr("Υ", 1, &[]), 0.066), (Gg, -1.0)]),
    lv("Υ(3S)", FL_B, 1, 0, 1, 3, -1, -1, 10355.2, 0.02032, 0.443,
       &[(Ll(LE_EM), 0.0218), (Ll(LE_MUM), 0.0218), (Ll(LE_TAUM), 0.0229), (Tr("Υ", 0, &PIPI_C), 0.0437),
         (Tr("Υ", 0, &PI0PI0), 0.0220), (Tr("Υ(2S)", 0, &PIPI_C), 0.0282), (Tr("Υ(2S)", 0, &PI0PI0), 0.0185),
         (Tr("χb0(2P)", 1, &[]), 0.059), (Tr("χb1(2P)", 1, &[]), 0.126), (Tr("χb2(2P)", 1, &[]), 0.131),
         (Gstar, 0.077), (GamGg, 0.0097), (Ggg, -1.0)]),
    lv("Υ(4S)", FL_B, 1, 0, 1, 4, -1, -1, 10579.4, 20.5, 0.272, &[(Strong(1), 1.0)]),
];

pub fn by_name(name: &str) -> Option<usize> {
    LEVELS.iter().position(|l| l.name == name)
}

/// The level of a heavy q q̄ (flavor f, spin state s) nearest mass m (MeV).
/// Below the first excited level (less a margin) it is the ground state.
pub fn nearest_heavy(f: i64, s: i64, m: f64) -> Option<usize> {
    let first = LEVELS.iter().filter(|l| l.fl == f && l.s == s && !l.ground).map(|l| l.m).fold(f64::INFINITY, f64::min);
    if m < first - 60.0 {
        return LEVELS.iter().position(|l| l.fl == f && l.s == s && l.ground);
    }
    let mut best: Option<(usize, f64)> = None;
    for (k, l) in LEVELS.iter().enumerate() {
        if l.fl != f || l.s != s || l.decays.iter().any(|d| matches!(d.0, Strong(_))) {
            continue;
        }
        let d = (l.m - m).abs();
        if best.is_none_or(|b| d < b.1) {
            best = Some((k, d));
        }
    }
    best.map(|b| b.0)
}

/// Whether a q q̄ (flavors fq, fa; spins aligned?) can be level k.
pub fn fits(k: usize, fq: i64, fa: i64, aligned: bool) -> bool {
    let l = &LEVELS[k];
    let fl_ok = if l.fl == FL_U { fq == fa && fq <= 1 } else { fq == l.fl && fa == l.fl };
    let fl_ok = fl_ok || (l.fl == FL_S && fq == fa && fq <= 2 && l.s == 0);
    fl_ok && aligned == (l.s == 1)
}

/// The light hadrons a transition emits: (quark, antiquark) flavors.
pub fn light_q(name: &str) -> (i64, i64) {
    use super::tables::FL_D;
    match name {
        "π⁺" => (FL_U, FL_D),
        "π⁻" => (FL_D, FL_U),
        "π⁰" => (FL_U, FL_U),
        "η" => (FL_S, FL_S),
        _ => panic!("light_q {name}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn targets_exist_and_fractions_fit() {
        for l in LEVELS {
            let mut tot = 0.0;
            let mut rest = 0;
            for (d, b) in l.decays {
                if let Tr(t, _, hs) = d {
                    let k = by_name(t).unwrap_or_else(|| panic!("{} → {t}", l.name));
                    assert!(LEVELS[k].m < l.m, "{} → {t}", l.name);
                    for h in hs.iter() {
                        light_q(h);
                    }
                }
                if *b < 0.0 {
                    rest += 1;
                } else {
                    tot += b;
                }
            }
            assert!(rest <= 1 && tot <= 1.0 + 1e-9, "{}", l.name);
        }
    }

    #[test]
    fn heavy_levels_by_mass() {
        assert_eq!(LEVELS[nearest_heavy(FL_C, 1, 3690.0).unwrap()].name, "ψ(2S)");
        assert_eq!(LEVELS[nearest_heavy(FL_C, 1, 3100.0).unwrap()].name, "J/ψ");
        assert_eq!(LEVELS[nearest_heavy(FL_C, 0, 3520.0).unwrap()].name, "hc(1P)");
        assert_eq!(LEVELS[nearest_heavy(FL_B, 1, 10350.0).unwrap()].name, "Υ(3S)");
    }
}

use super::tables::{p2, Channel, Kind, Tables, LEPTON_CONJ, Q};
use crate::pymath::cpow;

const ONIUM_LIFE: f64 = 8.0;
const HBARC: f64 = 197.327;
/// sim time unit in fm/c (C_LIGHT * L0_FM)
const T_UNIT: f64 = 0.4;
const P_REF: f64 = 227.0;

fn lepton_name(l: i64) -> &'static str {
    ["e⁻", "e⁺", "νe", "ν̄e", "μ⁻", "μ⁺", "νμ", "ν̄μ", "τ⁻", "τ⁺", "ντ", "ν̄τ"][l as usize]
}

/// Decay rate (per sim time unit) of level k: its width, its lifetime
/// compressed to at most ONIUM_LIFE.
pub fn rate(k: usize) -> f64 {
    let g = LEVELS[k].width.max(HBARC / ONIUM_LIFE);
    T_UNIT * g / HBARC
}

/// The channels of level k for a q q̄ with quarks qs (canon order) and
/// invariant mass m (MeV), each with its fixed rate.
pub fn channels(t: &mut Tables, k: usize, qs: &[Q], _m: f64) -> Vec<Channel> {
    let lv = &LEVELS[k];
    let r = rate(k);
    let name = lv.name;
    let known: f64 = lv.decays.iter().filter(|d| d.1 >= 0.0).map(|d| d.1).sum();
    let f0 = qs[0].0;
    let mut chs = Vec::new();
    for &(dk, b0) in lv.decays {
        let b = if b0 < 0.0 { (1.0 - known).max(0.0) } else { b0 };
        if b <= 0.0 {
            continue;
        }
        let mut one = |mut c: Channel, w: f64| {
            c.fixed = Some(r * w);
            c.m_nom = Some(lv.m);
            chs.push(c);
        };
        match dk {
            Ll(l) => {
                let conj = LEPTON_CONJ[l as usize];
                let pair = if qs[0].1 == 0 { vec![l, conj] } else { vec![conj, l] };
                one(Channel::new(Kind::Em, None, vec![], pair, 0, b,
                                 format!("{name} → {} {}", lepton_name(l), lepton_name(conj))), b);
            }
            Tr(tg, ng, hs) => {
                let tk = by_name(tg).expect("level");
                let tl = &LEVELS[tk];
                let hf = if tl.fl == FL_U { if f0 <= 1 { f0 } else { FL_U } } else { tl.fl };
                let hads: Vec<Vec<Q>> = hs.iter().map(|h| {
                    let (q, a) = light_q(h);
                    vec![(q, 0), (a, 1)]
                }).collect();
                let kind = if hads.is_empty() { Kind::Em } else { Kind::Strong };
                let mut txt = format!("{name} → {tg}");
                for _ in 0..ng {
                    txt += " γ";
                }
                for h in hs.iter() {
                    txt += &format!(" {h}");
                }
                let mut c = Channel::new(kind, Some(vec![hf, hf]), hads, vec![], ng, b, txt);
                c.heir_sp = Some(if tl.s == 1 { vec![1, 1] } else { vec![1, -1] });
                c.heir_m = Some(tl.m);
                c.heir_lv = if tl.ground { None } else { Some(tk) };
                one(c, b);
            }
            Gg | Ggg | GamGg => {
                let (g, ph, txt) = match dk {
                    Gg => ("gg", 0, "g g"),
                    Ggg => ("ggg", 0, "g g g"),
                    _ => ("γgg", 1, "γ g g"),
                };
                let mut c = Channel::new(Kind::Strong, None, vec![], vec![], ph, b,
                                         format!("{name} → {txt} (closed string loop)"));
                c.gluons = Some(g);
                one(c, b);
            }
            Gstar | Qqg => {
                let mut fls = vec![FL_U, super::tables::FL_D, FL_S];
                if f0 == FL_B && dk == Gstar {
                    fls.push(FL_C);
                }
                let eq2 = |x: i64| if dk == Qqg { 1.0 } else if x == FL_U || x == FL_C { 4.0 } else { 1.0 };
                let tot: f64 = fls.iter().map(|&x| eq2(x)).sum();
                for &fl in &fls {
                    let fname = ["u", "d", "s", "c", "b"][fl as usize];
                    let w = b * eq2(fl) / tot;
                    let via = if dk == Gstar { "γ* → " } else { "" };
                    let tail = if dk == Gstar { "string" } else { "g (string)" };
                    let mut c = Channel::new(Kind::Strong, Some(vec![fl, fl]), vec![], vec![], 0, w,
                                             format!("{name} → {via}{fname} {fname}\u{304} {tail}"));
                    c.string = true;
                    one(c, w);
                }
            }
            GamGam => {
                one(Channel::new(Kind::Em, None, vec![], vec![], 2, b, format!("{name} → γ γ")), b);
            }
            Strong(ell) => {
                let sp = if lv.j % 2 == 0 { vec![1, -1] } else { vec![1, 1] };
                let mut keys: Vec<(String, String)> = Vec::new();
                let mut vals: Vec<(f64, Vec<i64>, Vec<Q>)> = Vec::new();
                for s in t.strong_products(qs, &sp) {
                    let p = p2(lv.m, s.m1, s.m2);
                    if p <= 0.0 {
                        continue;
                    }
                    let w = cpow(p / P_REF, (2 * ell + 1) as f64);
                    if let Some(i) = keys.iter().position(|k| *k == s.names) {
                        vals[i].0 += w;
                    } else {
                        keys.push(s.names.clone());
                        vals.push((w, s.heir.clone(), s.mes.clone()));
                    }
                }
                let tot: f64 = vals.iter().map(|v| v.0).sum();
                if tot <= 0.0 {
                    continue;
                }
                for ((n1, n2), (w, heir, mes)) in keys.into_iter().zip(vals) {
                    let c = Channel::new(Kind::Strong, Some(heir), vec![mes], vec![], 0, w,
                                         format!("{name} → {n1} {n2}"));
                    one(c, b * w / tot);
                }
            }
        }
    }
    chs
}

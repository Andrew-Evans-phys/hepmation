//! weak.py's channel tables (Decays.build / enumerate): every open decay
//! channel of every hadron species, strong (a vacuum pair splits it, rate
//! ~ p*^3), electromagnetic (M1 photon, two photons, quarkonium channels with
//! fixed rates) and weak (W emission: semileptonic, nonleptonic with the
//! color-rearranged partner and the Delta I = 1/2 rule, and W annihilation
//! of charged mesons). Nothing is a hand-set decay table. The numbers follow
//! the Python engine's arithmetic order so the tables agree exactly.

use crate::pymath::{cpow, np_sum, py_sum};
use hepmation_core::species::{Lookup, Species};
use std::collections::HashMap;
use std::f64::consts::PI;

pub const FL_U: i64 = 0;
pub const FL_D: i64 = 1;
pub const FL_S: i64 = 2;
pub const FL_C: i64 = 3;
pub const FL_B: i64 = 4;
pub const KEY_B: i64 = 100;

pub const LE_EM: i64 = 0;
pub const LE_EP: i64 = 1;
pub const LE_NU: i64 = 2;
pub const LE_NUB: i64 = 3;
pub const LE_MUM: i64 = 4;
pub const LE_MUP: i64 = 5;
pub const LE_NUM: i64 = 6;
pub const LE_NUMB: i64 = 7;
pub const LE_TAUM: i64 = 8;
pub const LE_TAUP: i64 = 9;
pub const LE_NUT: i64 = 10;
pub const LE_NUTB: i64 = 11;
pub const LEPTON_CONJ: [i64; 12] = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10];
const LEPTON_NAMES: [&str; 12] = ["e⁻", "e⁺", "νe", "ν̄e", "μ⁻", "μ⁺", "νμ", "ν̄μ", "τ⁻", "τ⁺", "ντ", "ν̄τ"];
const FL_NAMES: [&str; 5] = ["u", "d", "s", "c", "b"];

pub const G_F: f64 = 1.1663787e-5;
pub const ME_REAL: f64 = 0.51099895;
pub const MMU: f64 = 105.6584;
pub const MTAU: f64 = 1776.86;
const KAPPA_N_GA: f64 = 1.2754;
const KAPPA_B: f64 = 2.5;
const REARR: f64 = 0.5;
const P_DELTA: f64 = 227.0;
const A32_W: f64 = 1.0 / 30.0;
const ONIUM_LIFE: f64 = 8.0;
const ALPHA_EM_K: f64 = 1.0 / 137.036;
const EM_EXP: f64 = 0.5;
const HBARC_MEVFM: f64 = 197.327;
const L0_FM: f64 = 0.1;
const C_LIGHT: f64 = 4.0;
const MQ_MEV: f64 = 330.0;

pub const SB_P: i64 = 0;
pub const SB_N: i64 = 1;
pub const SB_DPP: i64 = 2;
pub const SB_DM: i64 = 5;
pub const SM_PI0: i64 = 2;
pub const SM_RHO0: i64 = 5;

pub type Q = (i64, i64);

pub fn kappa_n() -> f64 {
    1.0 + 3.0 * cpow(KAPPA_N_GA, 2.0)
}

/// |V_ij|^2 (up-type, down-type).
pub fn ckm2(u: i64, d: i64) -> f64 {
    let v = match (u, d) {
        (FL_U, FL_D) => 0.97373,
        (FL_U, FL_S) => 0.2243,
        (FL_U, FL_B) => 0.00382,
        (FL_C, FL_D) => 0.221,
        (FL_C, FL_S) => 0.975,
        (FL_C, FL_B) => 0.0408,
        _ => panic!("no CKM element"),
    };
    cpow(v, 2.0)
}

fn is_up(f: i64) -> bool {
    f == FL_U || f == FL_C
}

/// Meson decay constant (MeV) of a pair of flavors (unordered), 130 if none.
fn f_meson(a: i64, b: i64) -> f64 {
    let (x, y) = if a < b { (a, b) } else { (b, a) };
    match (x, y) {
        (FL_U, FL_D) => 130.2,
        (FL_U, FL_S) | (FL_D, FL_S) => 155.7,
        (FL_U, FL_C) | (FL_D, FL_C) => 212.0,
        (FL_S, FL_C) => 249.9,
        (FL_U, FL_B) | (FL_D, FL_B) => 190.0,
        (FL_S, FL_B) => 230.3,
        (FL_C, FL_B) => 427.0,
        _ => 130.0,
    }
}

pub fn lep_m(l: i64) -> f64 {
    match l {
        LE_EM | LE_EP => ME_REAL,
        LE_MUM | LE_MUP => MMU,
        LE_TAUM | LE_TAUP => MTAU,
        _ => 0.0,
    }
}

/// W- -> (charged lepton, antineutrino); W+ the conjugate.
const W_LEPTONS: [[(i64, i64); 2]; 3] =
    [[(LE_EM, LE_NUB), (LE_EP, LE_NU)], [(LE_MUM, LE_NUMB), (LE_MUP, LE_NUM)], [(LE_TAUM, LE_NUTB), (LE_TAUP, LE_NUT)]];

pub fn lepton_name(l: i64) -> &'static str {
    LEPTON_NAMES[l as usize]
}

/// Two-body decay momentum (MeV/c), 0 if closed.
pub fn p2(m: f64, m1: f64, m2: f64) -> f64 {
    if m <= m1 + m2 {
        return 0.0;
    }
    ((m * m - cpow(m1 + m2, 2.0)) * (m * m - cpow(m1 - m2, 2.0))).sqrt() / (2.0 * m)
}

/// Phase-space suppression of a charged lepton of mass x E0.
pub fn f_ps(x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if x >= 1.0 {
        return 0.0;
    }
    (1.0 - 8.0 * x * x + 8.0 * cpow(x, 6.0) - cpow(x, 8.0) - 24.0 * cpow(x, 4.0) * x.ln()).max(0.0)
}

/// Semileptonic width (GeV), Sargent's rule with a lepton-mass factor.
pub fn gamma_sl(e0: f64, m: f64, m_l: f64, ckm: f64, kappa: f64) -> f64 {
    if e0 <= m_l {
        return 0.0;
    }
    let e = e0 * 1e-3;
    cpow(G_F, 2.0) * ckm * kappa * cpow(e, 5.0) / (60.0 * cpow(PI, 3.0)) * f_ps(m_l / e0) / (1.0 + 2.2 * e0 / m)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Strong,
    Em,
    Weak,
}

impl Kind {
    pub fn name(&self) -> &'static str {
        match self {
            Kind::Strong => "strong",
            Kind::Em => "em",
            Kind::Weak => "weak",
        }
    }
}

/// One decay channel (weak.Channel).
#[derive(Clone, Debug)]
pub struct Channel {
    pub kind: Kind,
    pub heir: Option<Vec<i64>>,
    pub hadrons: Vec<Vec<Q>>,
    pub leptons: Vec<i64>,
    pub photons: i64,
    pub gamma: f64,
    pub text: String,
    pub fixed: Option<f64>,
    pub string: bool,
    pub gluons: Option<&'static str>,
    /// a transition between meson levels: the heir's spins and mass (MeV)
    pub heir_sp: Option<Vec<i64>>,
    pub heir_m: Option<f64>,
    /// the heir's meson level (levels.rs), when not a ground state
    pub heir_lv: Option<usize>,
    /// a level's own mass (MeV): the decay's kinematics use it in place of the
    /// fluctuating invariant mass of the stretched string (the sim's energy is
    /// then made exact by set_motion)
    pub m_nom: Option<f64>,
}

impl Channel {
    pub fn new(kind: Kind, heir: Option<Vec<i64>>, hadrons: Vec<Vec<Q>>, leptons: Vec<i64>, photons: i64, gamma: f64,
           text: String) -> Self {
        Channel { kind, heir, hadrons, leptons, photons, gamma, text, fixed: None, string: false, gluons: None, heir_sp: None,
                  heir_m: None, heir_lv: None, m_nom: None }
    }
}

/// The decay parameters (piRate, emRate, weakN, weakExp).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rates {
    pub pi_rate: f64,
    pub em_rate: f64,
    pub weak_n: f64,
    pub weak_exp: f64,
}

/// The species tables and the strong-split cache.
#[derive(Clone)]
pub struct Tables<'a> {
    pub sp: &'a Species,
    pub lk: &'a Lookup,
    qf3: Vec<f64>,
    mq_hf: Vec<f64>,
    strong_cache: HashMap<(Vec<Q>, Vec<i64>), Vec<Split>>,
    g_m1_ref: f64,
    /// light meson levels made as such: the smaller quark uid -> level index
    pub tags: HashMap<i64, usize>,
}

/// One two-hadron split strong() weighs: names, heir flavors, meson, masses.
#[derive(Clone, Debug)]
pub struct Split {
    pub names: (String, String),
    pub heir: Vec<i64>,
    pub mes: Vec<Q>,
    pub m1: f64,
    pub m2: f64,
}

/// Python's `sorted(products)` key of a channel text (merge).
fn text_key(text: &str) -> String {
    let (a, b) = text.split_once(" → ").unwrap();
    let mut parts: Vec<&str> = b.split(' ').collect();
    parts.sort();
    format!("{} → {}", a, parts.join(" "))
}

/// weak.lowest: (species, baryon?, mass MeV, spins) of the lightest hadron.
pub fn lowest(lk: &Lookup, qs: &[Q]) -> (i64, bool, f64, Vec<i64>) {
    if qs.len() == 2 {
        let qi = if qs[0].1 == 0 { 0 } else { 1 };
        let sid = lk.meson(qs[qi].0, qs[1 - qi].0, false) as i64;
        return (sid, false, lk.mes_m[sid as usize], vec![1, -1]);
    }
    let code: usize = qs.iter().map(|q| 1usize << (2 * q.0)).sum();
    let mut best: Option<(i64, usize)> = None;
    for t in 0..3 {
        let sid = lk.baryon_code(code, t) as i64;
        if sid >= 0 && (best.is_none() || lk.bar_m[sid as usize] < lk.bar_m[best.unwrap().0 as usize]) {
            best = Some((sid, t));
        }
    }
    let (sid, t) = best.unwrap();
    let fs: Vec<i64> = qs.iter().map(|q| q.0).collect();
    (sid, true, lk.bar_m[sid as usize], Tables::spins_for(&fs, t as u8))
}

/// weak.species
pub fn species(lk: &Lookup, qs: &[Q], spins: &[i64]) -> i64 {
    if qs.len() == 2 {
        let qi = if qs[0].1 == 0 { 0 } else { 1 };
        return lk.meson(qs[qi].0, qs[1 - qi].0, spins[0] == spins[1]) as i64;
    }
    lk.baryon([qs[0].0, qs[1].0, qs[2].0], [spins[0], spins[1], spins[2]]) as i64
}

/// weak.merge: channels with the same kind and products become one.
pub fn merge(chs: Vec<Channel>) -> Vec<Channel> {
    let mut keys: Vec<(Kind, String)> = Vec::new();
    let mut out: Vec<Channel> = Vec::new();
    for c in chs {
        let k = (c.kind, text_key(&c.text));
        if let Some(p) = keys.iter().position(|x| *x == k) {
            out[p].gamma += c.gamma;
        } else {
            keys.push(k);
            out.push(c);
        }
    }
    out
}

fn anti_name(nm: &str) -> String {
    let mut it = nm.chars();
    let first = it.next().unwrap();
    let rest: String = it.map(|c| match c {
        '⁺' => '⁻',
        '⁻' => '⁺',
        x => x,
    }).collect();
    let mut out = String::new();
    out.push(first);
    out.push('\u{304}');
    out.push_str(&rest);
    out
}

fn factorial(n: i64) -> f64 {
    let mut r: u128 = 1;
    for k in 2..=n.max(0) as u128 {
        r *= k;
    }
    r as f64
}

fn iround(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// Clebsch-Gordan coefficient <j1 m1 j2 m2 | J M> (Racah's formula).
pub fn cg(j1: f64, m1: f64, j2: f64, m2: f64, jj: f64, mm: f64) -> f64 {
    if (m1 + m2 - mm).abs() > 1e-9 || jj < (j1 - j2).abs() - 1e-9 || jj > j1 + j2 + 1e-9 || mm.abs() > jj + 1e-9
        || m1.abs() > j1 + 1e-9 || m2.abs() > j2 + 1e-9
    {
        return 0.0;
    }
    let f = |x: f64| factorial(iround(x));
    let mut pre = ((2.0 * jj + 1.0) * f(jj + j1 - j2) * f(jj - j1 + j2) * f(j1 + j2 - jj) / f(j1 + j2 + jj + 1.0)).sqrt();
    // the product of integers is exact in Python; these are small
    let prod = f(jj + mm) * f(jj - mm) * f(j1 - m1) * f(j1 + m1) * f(j2 - m2) * f(j2 + m2);
    pre *= prod.sqrt();
    let mut tot = 0.0;
    for k in 0..=iround(j1 + j2 - jj) {
        let a = [iround(j1 + j2 - jj) - k, iround(j1 - m1) - k, iround(j2 + m2) - k, iround(jj - j2 + m1) + k,
                 iround(jj - j1 - m2) + k];
        if *a.iter().min().unwrap() < 0 {
            continue;
        }
        let sgn = if k % 2 == 0 { 1.0 } else { -1.0 };
        let den = factorial(k) * factorial(a[0]) * factorial(a[1]) * factorial(a[2]) * factorial(a[3]) * factorial(a[4]);
        tot += sgn / den;
    }
    pre * tot
}

fn w_half(ip: f64, mp: f64, ms: f64, i1: f64, m1: f64, i2: f64, m2: f64, bose: bool) -> f64 {
    let mut w = 0.0;
    let mf = m1 + m2;
    let mut jf = (i1 - i2).abs();
    while jf <= i1 + i2 + 1e-9 {
        if !bose || iround(i1 + i2 - jf) % 2 == 0 {
            w += cpow(cg(i1, m1, i2, m2, jf, mf) * cg(ip, mp, 0.5, ms, jf, mf), 2.0);
        }
        jf += 1.0;
    }
    w
}

/// Isospin multiplet key: (size, light count, other quarks sorted, I, anti).
type IsoKey = (usize, i64, Vec<Q>, u64, i64);

impl<'a> Tables<'a> {
    pub fn new(sp: &'a Species, lk: &'a Lookup, qf3: &[f64], mq_hf: &[f64]) -> Self {
        let mut t = Tables { sp, lk, qf3: qf3.to_vec(), mq_hf: mq_hf.to_vec(), strong_cache: HashMap::new(), g_m1_ref: 0.0,
                            tags: HashMap::new() };
        let s0 = t.bar_index("Σ⁰");
        let l0 = t.bar_index("Λ");
        t.g_m1_ref = t.m1_width(&[(FL_U, 0), (FL_D, 0), (FL_S, 0)], sp.baryons[s0].mass_mev, sp.baryons[l0].mass_mev,
                                s0 as i64, l0 as i64);
        t
    }

    fn bar_index(&self, nm: &str) -> usize {
        self.sp.baryons.iter().position(|b| b.name == nm).unwrap()
    }

    pub fn bar_m(&self, sid: i64) -> f64 {
        self.lk.bar_m[sid as usize]
    }

    pub fn mes_m(&self, sid: i64) -> f64 {
        self.lk.mes_m[sid as usize]
    }

    fn mu(&self, f: i64) -> f64 {
        self.qf3[f as usize] / 3.0 / (2.0 * self.mq_hf[f as usize] * MQ_MEV)
    }

    /// kernels.m1_width (MeV).
    pub fn m1_width(&self, qs: &[Q], m: f64, mf: f64, sid: i64, sid_f: i64) -> f64 {
        if mf >= m {
            return 0.0;
        }
        let k = (m * m - mf * mf) / (2.0 * m);
        let mu;
        if qs.len() == 2 {
            let (f1, f2) = (qs[0].0, qs[1].0);
            if f1 == f2 && (f1 == FL_U || f1 == FL_D) {
                mu = self.mu(FL_U) + self.mu(FL_D);
            } else {
                mu = self.mu(f1) + self.mu(f2);
            }
        } else {
            let fs: Vec<i64> = qs.iter().map(|q| q.0).collect();
            let t_i = self.sp.baryons[sid as usize].spin_type;
            let t_f = self.sp.baryons[sid_f as usize].spin_type;
            let mut d = fs.clone();
            d.sort();
            let distinct = { let mut e = d.clone(); e.dedup(); e.len() };
            let (a, b);
            if distinct == 3 && t_f == 0 {
                a = d[0];
                b = d[1];
            } else if distinct == 3 {
                a = d[0];
                b = d[2];
            } else {
                let cnt = |x: i64| fs.iter().filter(|&&y| y == x).count();
                a = *fs.iter().find(|&&f| cnt(f) == 2).unwrap();
                b = *fs.iter().find(|&&f| cnt(f) == 1).unwrap();
            }
            if t_i != 2 {
                return 4.0 * ALPHA_EM_K * cpow(k, 3.0) * cpow((self.mu(a) - self.mu(b)) / 3.0f64.sqrt(), 2.0);
            }
            mu = (self.mu(a) - self.mu(b)) * 2.0 * 2.0f64.sqrt() / 3.0;
        }
        4.0 * ALPHA_EM_K / 3.0 * cpow(k, 3.0) * mu * mu
    }

    /// weak.spins_for
    pub fn spins_for(fs: &[i64], t: u8) -> Vec<i64> {
        if t == 2 {
            return vec![1, 1, 1];
        }
        let h = (0..3).max_by_key(|&k| (fs[k], k)).unwrap();
        let ij: Vec<usize> = (0..3).filter(|&k| k != h).collect();
        let mut s = vec![0i64; 3];
        if t == 0 {
            s[ij[0]] = 1;
            s[ij[1]] = -1;
            s[h] = 1;
        } else {
            s[ij[0]] = 1;
            s[ij[1]] = 1;
            s[h] = -1;
        }
        s
    }

    /// weak.lowest: (species, baryon?, mass MeV, spins) of the lightest hadron.
    pub fn lowest(&self, qs: &[Q]) -> (i64, bool, f64, Vec<i64>) {
        lowest(self.lk, qs)
    }

    /// weak.species
    pub fn species(&self, qs: &[Q], spins: &[i64]) -> i64 {
        species(self.lk, qs, spins)
    }

    /// weak.name_of
    pub fn name_of(&self, qs: &[Q], spins: Option<&[i64]>) -> String {
        let (sid, bar) = match spins {
            None => {
                let l = self.lowest(qs);
                (l.0, l.1)
            }
            Some(s) => (self.species(qs, s), qs.len() == 3),
        };
        if !bar {
            return self.sp.mesons[sid as usize].name.clone();
        }
        let nm = &self.sp.baryons[sid as usize].name;
        if qs[0].1 != 0 { anti_name(nm) } else { nm.clone() }
    }

    /// weak.template: quarks and spins of species key.
    pub fn template(&self, key: i64) -> (Vec<Q>, Vec<i64>) {
        if key < KEY_B {
            let m = &self.sp.mesons[key as usize];
            let q = self.sp.flavor(m.quark.chars().next().unwrap()).unwrap() as i64;
            let qb = self.sp.flavor(m.antiquark.chars().next().unwrap()).unwrap() as i64;
            return (vec![(q, 0), (qb, 1)], if m.spin == 1 { vec![1, 1] } else { vec![1, -1] });
        }
        let b = &self.sp.baryons[(key % KEY_B) as usize];
        let anti = if key >= 2 * KEY_B { 1 } else { 0 };
        let fs: Vec<i64> = b.quarks.chars().map(|c| self.sp.flavor(c).unwrap() as i64).collect();
        (fs.iter().map(|&x| (x, anti)).collect(), Self::spins_for(&fs, b.spin_type))
    }

    /// weak.conj_meson
    pub fn conj_meson(&self, key: i64) -> i64 {
        let m = &self.sp.mesons[key as usize];
        for (k, m2) in self.sp.mesons.iter().enumerate() {
            if m2.quark == m.antiquark && m2.antiquark == m.quark && m2.spin == m.spin {
                return k as i64;
            }
        }
        key
    }

    pub fn conj_channel(&self, c: &Channel, key: i64) -> Channel {
        let (qs, _) = self.template(key);
        let heir = c.heir.as_ref().map(|h| vec![h[1], h[0]]);
        let hads: Vec<Vec<Q>> = c.hadrons.iter().map(|h| h.iter().map(|&(f, a)| (f, 1 - a)).collect()).collect();
        let leps: Vec<i64> = c.leptons.iter().map(|&l| LEPTON_CONJ[l as usize]).collect();
        let mut names = Vec::new();
        if let Some(h) = &heir {
            let hq: Vec<Q> = h.iter().zip(&qs).map(|(&f, &(_, a))| (f, a)).collect();
            names.push(self.name_of(&hq, None));
        }
        for h in &hads {
            names.push(self.name_of(h, None));
        }
        for &l in &leps {
            names.push(lepton_name(l).to_string());
        }
        for _ in 0..c.photons {
            names.push("γ".to_string());
        }
        let mut ch = Channel::new(c.kind, heir, hads, leps, c.photons, c.gamma,
                                  format!("{} → {}", self.sp.mesons[key as usize].name, names.join(" ")));
        ch.fixed = None;
        ch
    }

    /// Decays.enumerate: all open channels; shift (MeV) adds to the available energy.
    pub fn enumerate(&mut self, qs: &[Q], spins: &[i64], shift: f64) -> Vec<Channel> {
        let sid = self.species(qs, spins);
        let bar = qs.len() == 3;
        let m = (if bar { self.bar_m(sid) } else { self.mes_m(sid) }) + shift;
        let name = self.name_of(qs, Some(spins));
        let is_delta = bar && SB_DPP <= sid && sid <= SB_DM;
        let mut chs = Vec::new();
        if !is_delta {
            chs = self.strong(qs, spins, m, &name);
        }
        if chs.is_empty() && !is_delta {
            chs = self.em(qs, spins, m, &name, sid, bar);
        }
        if chs.is_empty() && !is_delta && !(!bar && (sid == SM_PI0 || sid == SM_RHO0)) {
            chs = self.weak(qs, m, &name, bar, sid);
        }
        chs
    }

    /// Decays.strong
    pub fn strong(&mut self, qs: &[Q], spins: &[i64], m: f64, name: &str) -> Vec<Channel> {
        let mut keys: Vec<(String, String)> = Vec::new();
        let mut vals: Vec<(f64, Vec<i64>, Vec<Q>)> = Vec::new();
        for s in self.strong_products(qs, spins) {
            let p = p2(m, s.m1, s.m2);
            if p <= 0.0 {
                continue;
            }
            let w = cpow(p / P_DELTA, 3.0);
            if let Some(i) = keys.iter().position(|k| *k == s.names) {
                vals[i].0 += w;
            } else {
                keys.push(s.names.clone());
                vals.push((w, s.heir.clone(), s.mes.clone()));
            }
        }
        let chs = keys.into_iter().zip(vals).map(|((n1, n2), (w, heir, mes))| {
            Channel::new(Kind::Strong, Some(heir), vec![mes], vec![], 0, w, format!("{} → {} {}", name, n1, n2))
        }).collect();
        merge(chs)
    }

    /// Decays._strong_products (cached per quarks and spins).
    pub fn strong_products(&mut self, qs: &[Q], spins: &[i64]) -> Vec<Split> {
        let key = (qs.to_vec(), spins.to_vec());
        if let Some(g) = self.strong_cache.get(&key) {
            return g.clone();
        }
        let mut got = Vec::new();
        let bar = qs.len() == 3;
        let vec_ = !bar && spins[0] == spins[1];
        for x in [FL_U, FL_D, FL_S] {
            if bar {
                let ab = qs[0].1;
                for k in 0..3 {
                    let mut heir: Vec<i64> = qs.iter().map(|q| q.0).collect();
                    heir[k] = x;
                    let mes = if ab == 0 { vec![(qs[k].0, 0), (x, 1)] } else { vec![(x, 0), (qs[k].0, 1)] };
                    self.add_strong(&mut got, qs, heir, mes, vec_);
                }
            } else {
                let ia = if qs[0].1 == 1 { 0 } else { 1 };
                let k = if qs[0].0 == qs[1].0 { ia } else if qs[0].0 < qs[1].0 { 0 } else { 1 };
                let mut heir: Vec<i64> = qs.iter().map(|q| q.0).collect();
                heir[k] = x;
                let mes = if qs[k].1 == 1 { vec![(x, 0), (qs[k].0, 1)] } else { vec![(qs[k].0, 0), (x, 1)] };
                self.add_strong(&mut got, qs, heir, mes, vec_);
            }
        }
        self.strong_cache.insert(key, got.clone());
        got
    }

    fn add_strong(&self, got: &mut Vec<Split>, qs: &[Q], heir: Vec<i64>, mes: Vec<Q>, vec_: bool) {
        let hq: Vec<Q> = heir.iter().zip(qs).map(|(&f, &(_, a))| (f, a)).collect();
        let m1 = self.lowest(&hq).2;
        let m2 = self.lowest(&mes).2;
        let (n1, n2) = (self.name_of(&hq, None), self.name_of(&mes, None));
        if vec_ && n1 == n2 {
            return;
        }
        got.push(Split { names: (n1, n2), heir, mes, m1, m2 });
    }

    /// Decays.em
    fn em(&self, qs: &[Q], spins: &[i64], m: f64, name: &str, sid: i64, bar: bool) -> Vec<Channel> {
        let heir: Vec<i64> = qs.iter().map(|q| q.0).collect();
        if !bar && qs[0].0 == qs[1].0 && (qs[0].0 == FL_C || qs[0].0 == FL_B) {
            let f = qs[0].0;
            let thr = self.onium_threshold(f);
            if m >= thr {
                return vec![];
            }
            if spins[0] == spins[1] {
                return self.onium(qs, m, name);
            }
            return self.onium_ps(qs, name);
        }
        if !bar {
            if spins[0] != spins[1] {
                if qs[0].0 == qs[1].0 && sid != SM_PI0 {
                    return vec![Channel::new(Kind::Em, None, vec![], vec![], 2, 1.0, format!("{} → γ γ", name))];
                }
                return vec![];
            }
            let low = self.lowest(qs);
            if low.2 < m {
                let g = cpow(self.m1_width(qs, m, low.2, -1, -1) / self.g_m1_ref, EM_EXP);
                return vec![Channel::new(Kind::Em, Some(heir), vec![], vec![], 1, g,
                                         format!("{} → {} γ", name, self.name_of(qs, Some(&low.3))))];
            }
            return vec![];
        }
        let low = self.lowest(qs);
        if low.0 != sid && low.2 < m {
            let g = cpow(self.m1_width(qs, m, low.2, sid, low.0) / self.g_m1_ref, EM_EXP);
            return vec![Channel::new(Kind::Em, Some(heir), vec![], vec![], 1, g,
                                     format!("{} → {} γ", name, self.name_of(qs, Some(&low.3))))];
        }
        vec![]
    }

    /// Open-flavor threshold (MeV) of quarkonium of flavor f.
    pub fn onium_threshold(&self, f: i64) -> f64 {
        let mut thr = f64::INFINITY;
        for x in [FL_U, FL_D] {
            let v = self.lowest(&[(f, 0), (x, 1)]).2 + self.lowest(&[(x, 0), (f, 1)]).2;
            if v < thr {
                thr = v;
            }
        }
        thr
    }

    fn onium(&self, qs: &[Q], m: f64, name: &str) -> Vec<Channel> {
        let f = qs[0].0;
        let r = C_LIGHT * L0_FM / ONIUM_LIFE;
        // (what, lepton, branching)
        let br: Vec<(&str, i64, f64)> = if f == FL_C {
            vec![("ll", LE_EM, 0.0597), ("ll", LE_MUM, 0.0596), ("m1", -1, 0.017), ("gstar", -1, 0.135),
                 ("γgg", -1, 0.088)]
        } else {
            vec![("ll", LE_EM, 0.0238), ("ll", LE_MUM, 0.0248), ("ll", LE_TAUM, 0.0260), ("gstar", -1, 0.088),
                 ("γgg", -1, 0.022)]
        };
        let mut chs = Vec::new();
        let mut rest = 1.0;
        for &(what, l, b) in &br {
            rest -= b;
            if what == "gstar" || what == "γgg" {
                continue;
            }
            if what == "ll" {
                let conj = LEPTON_CONJ[l as usize];
                let pair = if qs[0].1 == 0 { vec![l, conj] } else { vec![conj, l] };
                let mut c = Channel::new(Kind::Em, None, vec![], pair, 0, b,
                                         format!("{} → {} {}", name, lepton_name(l), lepton_name(conj)));
                c.fixed = Some(r * b);
                chs.push(c);
            } else {
                let low = self.lowest(qs);
                if low.2 < m {
                    let mut c = Channel::new(Kind::Em, Some(qs.iter().map(|q| q.0).collect()), vec![], vec![], 1, b,
                                             format!("{} → {} γ", name, self.name_of(qs, Some(&low.3))));
                    c.fixed = Some(r * b);
                    chs.push(c);
                }
            }
        }
        for &(what, _, b) in &br {
            if what == "gstar" {
                let mut fls = vec![FL_U, FL_D, FL_S];
                if f == FL_B {
                    fls.push(FL_C);
                }
                let eq2 = |x: i64| if x == FL_U || x == FL_C { 4.0 } else { 1.0 };
                let mut tot = 0.0;
                for &x in &fls {
                    tot += eq2(x);
                }
                for &fl in &fls {
                    let fname = FL_NAMES[fl as usize];
                    let w = b * eq2(fl) / tot;
                    let mut c = Channel::new(Kind::Strong, Some(vec![fl, fl]), vec![], vec![], 0, w,
                                             format!("{} → γ* → {} {}\u{304} string", name, fname, fname));
                    c.fixed = Some(r * w);
                    c.string = true;
                    chs.push(c);
                }
            } else if what == "γgg" {
                let mut c = Channel::new(Kind::Strong, None, vec![], vec![], 1, b,
                                         format!("{} → γ g g (closed string loop)", name));
                c.fixed = Some(r * b);
                c.gluons = Some("γgg");
                chs.push(c);
            }
        }
        let mut c = Channel::new(Kind::Strong, None, vec![], vec![], 0, rest, format!("{} → g g g (closed string loop)", name));
        c.fixed = Some(r * rest);
        c.gluons = Some("ggg");
        chs.push(c);
        chs
    }

    fn onium_ps(&self, qs: &[Q], name: &str) -> Vec<Channel> {
        let (width, bgg) = if qs[0].0 == FL_C { (30.5, 1.6e-4) } else { (10.0, 5e-5) };
        let r = C_LIGHT * L0_FM * width / HBARC_MEVFM;
        let mut a = Channel::new(Kind::Em, None, vec![], vec![], 2, bgg, format!("{} → γ γ", name));
        a.fixed = Some(r * bgg);
        let mut b = Channel::new(Kind::Strong, None, vec![], vec![], 0, 1.0 - bgg, format!("{} → g g (closed string loop)", name));
        b.fixed = Some(r * (1.0 - bgg));
        b.gluons = Some("gg");
        vec![a, b]
    }

    /// W emission by one quark slot: (new flavor, W sign, |V|^2).
    fn w_emission(f: i64, a: i64) -> Vec<(i64, i64, f64)> {
        let mut out = Vec::new();
        if is_up(f) {
            for d in [FL_D, FL_S, FL_B] {
                out.push((d, if a == 0 { 1 } else { -1 }, ckm2(f, d)));
            }
        } else {
            for u in [FL_U, FL_C] {
                out.push((u, if a == 0 { -1 } else { 1 }, ckm2(u, f)));
            }
        }
        out
    }

    fn w_pairs(sign: i64) -> Vec<(i64, i64, f64)> {
        let mut out = Vec::new();
        for u in [FL_U, FL_C] {
            for d in [FL_D, FL_S, FL_B] {
                if sign < 0 {
                    out.push((d, u, ckm2(u, d)));
                } else {
                    out.push((u, d, ckm2(u, d)));
                }
            }
        }
        out
    }

    /// Decays.weak
    fn weak(&self, qs: &[Q], m: f64, name: &str, bar: bool, sid: i64) -> Vec<Channel> {
        let mut chs = Vec::new();
        let kappa = if !bar { 1.0 } else if sid == SB_P || sid == SB_N { kappa_n() } else { KAPPA_B };
        let mut mkeys: Vec<(String, String)> = Vec::new();
        let mut merged: Vec<Channel> = Vec::new();
        let gf2 = cpow(G_F, 2.0);
        for (k, &(f, a)) in qs.iter().enumerate() {
            for (f2, sign, v2) in Self::w_emission(f, a) {
                let mut heir: Vec<i64> = qs.iter().map(|q| q.0).collect();
                heir[k] = f2;
                let hq: Vec<Q> = heir.iter().zip(qs).map(|(&g, &(_, b))| (g, b)).collect();
                let mh = self.lowest(&hq).2;
                let hname = self.name_of(&hq, None);
                for pair in W_LEPTONS.iter() {
                    let (l, nu) = if sign < 0 { pair[0] } else { pair[1] };
                    let g = gamma_sl(m - mh, m, lep_m(l), v2, kappa);
                    if g > 0.0 {
                        chs.push(Channel::new(Kind::Weak, Some(heir.clone()), vec![], vec![l, nu], 0, g,
                                              format!("{} → {} {} {}", name, hname, lepton_name(l), lepton_name(nu))));
                    }
                }
                for (wq, wa, vw) in Self::w_pairs(sign) {
                    let fm = f_meson(wq, wa) * 1e-3;
                    let mes = vec![(wq, 0), (wa, 1)];
                    let mut opts: Vec<(Vec<i64>, Vec<Q>, f64)> = vec![(heir.clone(), mes.clone(), 1.0)];
                    for (j, &(hf, hb)) in hq.iter().enumerate() {
                        let src = if hb == 0 { 0 } else { 1 };
                        if mes[src].0 == hf {
                            continue;
                        }
                        let mut h2 = heir.clone();
                        h2[j] = mes[src].0;
                        let mut m2 = mes.clone();
                        m2[src] = (hf, src as i64);
                        opts.push((h2, m2, REARR));
                    }
                    for (h2, m2, wr) in opts {
                        let hq2: Vec<Q> = h2.iter().zip(qs).map(|(&g, &(_, b))| (g, b)).collect();
                        let ma = self.lowest(&hq2).2;
                        let mb = self.lowest(&m2).2;
                        let p = p2(m, ma, mb);
                        if p <= 0.0 {
                            continue;
                        }
                        let mg = m * 1e-3;
                        let mut g = gf2 * v2 * vw * cpow(fm, 2.0) * cpow(mg, 3.0) / (16.0 * PI) * (2.0 * p / m) * wr;
                        if bar {
                            g *= KAPPA_B;
                        }
                        let key = (self.name_of(&hq2, None), self.name_of(&m2, None));
                        if let Some(i) = mkeys.iter().position(|x| *x == key) {
                            merged[i].gamma += g;
                        } else {
                            merged.push(Channel::new(Kind::Weak, Some(h2.clone()), vec![m2.clone()], vec![], 0, g,
                                                     format!("{} → {} {}", name, key.0, key.1)));
                            mkeys.push(key);
                        }
                    }
                }
            }
        }
        let mut nl = merge(merged);
        self.delta_i_half(qs, sid, &mut nl);
        let mut chs = merge(chs);
        chs.extend(nl);
        if !bar {
            let fq = if qs[0].1 == 0 { qs[0].0 } else { qs[1].0 };
            let fa = if qs[0].1 == 0 { qs[1].0 } else { qs[0].0 };
            if is_up(fq) != is_up(fa) {
                let (up, dn) = if is_up(fq) { (fq, fa) } else { (fa, fq) };
                let sign = if is_up(fq) { 1 } else { -1 };
                let fm = f_meson(fq, fa) * 1e-3;
                for pair in W_LEPTONS.iter() {
                    let (l, nu) = if sign < 0 { pair[0] } else { pair[1] };
                    let ml = lep_m(l);
                    if ml >= m {
                        continue;
                    }
                    let (mg, mlg) = (m * 1e-3, ml * 1e-3);
                    let g = gf2 * ckm2(up, dn) * cpow(fm, 2.0) * cpow(mlg, 2.0) * mg * cpow(1.0 - cpow(ml / m, 2.0), 2.0)
                        / (8.0 * PI);
                    chs.push(Channel::new(Kind::Weak, None, vec![], vec![l, nu], 0, g,
                                          format!("{} → {} {}", name, lepton_name(l), lepton_name(nu))));
                }
            }
        }
        chs
    }

    /// weak.isospin: (I, I3, multiplet key).
    fn isospin(&self, hq: &[Q], sid: Option<i64>) -> (f64, f64, IsoKey) {
        let light = |f: i64| f == FL_U || f == FL_D;
        let nl = hq.iter().filter(|q| light(q.0)).count() as i64;
        let mut i3 = 0.0;
        for &(f, a) in hq {
            if light(f) {
                i3 += (if f == FL_U { 0.5 } else { -0.5 }) * (if a != 0 { -1.0 } else { 1.0 });
            }
        }
        let ii;
        if hq.len() == 2 {
            ii = if nl == 0 { 0.0 } else if nl == 1 { 0.5 } else { 1.0 };
        } else {
            let sid = sid.unwrap_or_else(|| self.lowest(hq).0);
            let t = self.sp.baryons[sid as usize].spin_type;
            ii = match nl {
                0 => 0.0,
                1 => 0.5,
                2 => if t == 0 { 0.0 } else { 1.0 },
                _ => if t == 2 { 1.5 } else { 0.5 },
            };
        }
        let mut others: Vec<Q> = hq.iter().copied().filter(|q| !light(q.0)).collect();
        others.sort();
        let anti = if hq.len() == 3 { hq[0].1 } else { 0 };
        (ii, i3, (hq.len(), nl, others, ii.to_bits(), anti))
    }

    /// weak.delta_i_half
    fn delta_i_half(&self, qs: &[Q], sid: i64, chans: &mut [Channel]) {
        let fl: Vec<i64> = qs.iter().map(|q| q.0).collect();
        if !fl.contains(&FL_S) || fl.iter().any(|&f| f == FL_C || f == FL_B) {
            return;
        }
        let (ip, mp, _) = self.isospin(qs, if qs.len() == 3 { Some(sid) } else { None });
        let ms = if qs.iter().any(|&(f, a)| f == FL_S && a == 0) { -0.5 } else { 0.5 };
        for ch in chans.iter_mut() {
            let heir = ch.heir.as_ref().unwrap();
            let hq: Vec<Q> = heir.iter().zip(qs).map(|(&g, &(_, b))| (g, b)).collect();
            let (i1, m1, k1) = self.isospin(&hq, None);
            let (i2, m2, k2) = self.isospin(&ch.hadrons[0], None);
            if (m1 + m2 - mp - ms).abs() > 1e-9 {
                continue;
            }
            let bose = qs.len() == 2 && k1 == k2;
            let w = w_half(ip, mp, ms, i1, m1, i2, m2, bose);
            let mut tot = 0.0;
            let mut cnt = 0i64;
            let mut mp2 = -ip;
            while mp2 <= ip + 1e-9 {
                let mut m1b = -i1;
                while m1b <= i1 + 1e-9 {
                    let m2b = mp2 + ms - m1b;
                    if m2b.abs() <= i2 + 1e-9 && ((2.0 * m2b).round_ties_even() - 2.0 * m2b).abs() < 1e-9
                        && ((i2 - m2b).round_ties_even() - (i2 - m2b)).abs() < 1e-9 && !(bose && m1b < m2b - 1e-9)
                    {
                        tot += w_half(ip, mp2, ms, i1, m1b, i2, m2b, bose);
                        cnt += 1;
                    }
                    m1b += 1.0;
                }
                mp2 += 1.0;
            }
            let f = if tot > 0.0 { w * cnt as f64 / tot } else { 0.0 };
            ch.gamma *= f.max(A32_W);
        }
    }
}

/// Decays.weights: rate per unit proper time of each channel.
pub fn weights(chs: &[Channel], r: &Rates, gamma_n: f64) -> Vec<f64> {
    let ws = py_sum(chs.iter().filter(|c| c.fixed.is_none() && c.kind == Kind::Strong).map(|c| c.gamma));
    let g_w = py_sum(chs.iter().filter(|c| c.fixed.is_none() && c.kind == Kind::Weak).map(|c| c.gamma));
    let rw = if g_w > 0.0 { r.weak_n * cpow(g_w / gamma_n, r.weak_exp) } else { 0.0 };
    chs.iter().map(|c| {
        if let Some(f) = c.fixed {
            f
        } else {
            match c.kind {
                Kind::Strong => r.pi_rate * c.gamma * ws.max(1.0) / ws,
                Kind::Em => r.em_rate * c.gamma,
                Kind::Weak => rw * c.gamma / g_w,
            }
        }
    }).collect()
}

pub fn total_rate(chs: &[Channel], r: &Rates, gamma_n: f64) -> f64 {
    if chs.is_empty() { 0.0 } else { np_sum(&weights(chs, r, gamma_n)) }
}

/// Decays.build: every species' channels and total rate.
#[derive(Clone)]
pub struct DecayTables {
    pub chan: HashMap<i64, Vec<Channel>>,
    pub rate: HashMap<i64, f64>,
    pub gamma_n: f64,
    pub rates: Rates,
}

pub fn build(t: &mut Tables, r: Rates) -> DecayTables {
    let (qs, spins) = t.template(KEY_B + SB_N);
    let gamma_n = 1.0;
    let gn = py_sum(t.enumerate(&qs, &spins, 0.0).iter().filter(|c| c.kind == Kind::Weak).map(|c| c.gamma));
    let _ = gamma_n;
    let gamma_n = gn;
    let nm = t.sp.mesons.len() as i64;
    let nb = t.sp.baryons.len() as i64;
    let mut keys: Vec<i64> = (0..nm).collect();
    keys.extend((0..nb).map(|b| KEY_B + b));
    keys.extend((0..nb).map(|b| 2 * KEY_B + b));
    let mut chan: HashMap<i64, Vec<Channel>> = HashMap::new();
    let mut rate = HashMap::new();
    for key in keys {
        let ck = if key < KEY_B { t.conj_meson(key) } else { -1 };
        let chs = if 0 <= ck && ck < key && chan.contains_key(&ck) {
            let src = chan[&ck].clone();
            src.iter().map(|c| t.conj_channel(c, key)).collect()
        } else {
            let (qs, spins) = t.template(key);
            t.enumerate(&qs, &spins, 0.0)
        };
        rate.insert(key, total_rate(&chs, &r, gamma_n));
        chan.insert(key, chs);
    }
    DecayTables { chan, rate, gamma_n, rates: r }
}

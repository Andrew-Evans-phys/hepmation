//! Collider: the state of the collider scene (collider.py's Collider class)
//! and its e+e- events, W/Z/H flight and decay, the placement of event
//! products in the sim, inside-out formation of pre-hadrons and the walls as
//! detector. pp, custom beams and photon-hadron (VMD) collisions are in
//! beams.rs.

use super::ctx::{members, Ctx};
use super::lund::{lund_fragment, res_items, two_mesons, W_FRAG, W_SHOWER};
use super::shower::{loop_pieces, ore_powell, rand_perp, shower_loop, shower_pieces};
use super::xsec::{self, ResMode, M_H, M_T, M_W, M_Z};
use super::{add4, beta_of, color, cross, div4, dot3, fmt_g, mass, mul4, neg3, norm3, pick, sign, sub4, End, Item, Kind, V4};
use crate::pymath::{np_sum, py_sum, pymod};
use crate::strong::kinks::{can_stretch, release_bonds};
use crate::strong::numba_rng::RndState;
use crate::strong::strings::{split_leg, split_meson};
use crate::weak::exec::{boost4, decay_momenta, two_body};
use crate::weak::lepdec::remove_leptons;
use crate::weak::tables::{lowest, LEPTON_CONJ, LE_EM, LE_EP, LE_MUM, LE_MUP, LE_NU, LE_NUB, LE_NUM, LE_NUMB, LE_NUT,
                          LE_NUTB, LE_TAUM, LE_TAUP, ME_REAL, MMU, MTAU, FL_B, FL_C, FL_D, FL_S, FL_U};
use hepmation_core::units::{C_LIGHT, E0_MEV, L0_FM, MQ_MEV, P0_MEV};
use std::collections::{HashSet, VecDeque};
use std::f64::consts::PI;
use std::sync::Arc;

pub const R0: f64 = 3.0;
pub const T_IN: f64 = 12.0;
pub const HOLD: f64 = 8.0;
pub const HOLD_RES: f64 = 80.0;
pub const GLOW_T: f64 = 4.0;
pub const TAU0: f64 = 10.0 / C_LIGHT;
pub const R_X: f64 = 10.0;
pub const R_AIM: f64 = 12.0;
pub const FL_TXT: [&str; 5] = ["u", "d", "s", "c", "b"];

pub fn life_fmc(name: &str) -> f64 {
    match name {
        "Z" | "γ*/Z" => 0.0791,
        "W⁺" | "W⁻" => 0.0946,
        "H" => 48.1,
        _ => 0.08,
    }
}

pub fn boson_m(name: &str) -> f64 {
    match name {
        "Z" => M_Z,
        "W⁺" | "W⁻" => M_W,
        _ => M_H,
    }
}

/// A logged event: [t, text, Counter of detected, n charged, hadronic?, tracks]
#[derive(Clone, Debug)]
pub struct Event {
    pub t: f64,
    pub text: String,
    pub det: Vec<(String, i64)>,
    pub nch: i64,
    pub had: bool,
    pub tracks: f64,
}

/// A W, Z or H (or top) of an event's decay tree (collider.py's node dicts).
#[derive(Clone, Debug)]
pub struct Node {
    pub name: &'static str,
    pub p: [f64; 3],
    pub e: f64,
    pub m: f64,
    pub kids: Vec<usize>,
    pub ids: HashSet<u64>,
}

/// What happens when a flying boson decays.
#[derive(Clone, Debug)]
pub enum Done {
    /// its products (and its daughters fly on)
    Node(Arc<Vec<Node>>, usize, Vec<Item>),
    /// a virtual photon / Z of an e+e- event: a lepton pair
    Lep(i64, i64, f64),
    /// or a q q-bar string
    Str(i64, f64),
}

#[derive(Clone, Debug)]
pub struct Boson {
    pub id: u64,
    pub name: &'static str,
    pub x: [f64; 3],
    pub p: [f64; 3],
    pub e: f64,
    pub m: f64,
    pub v: [f64; 3],
    pub t0: f64,
    pub t1: f64,
    pub done: Option<Done>,
}

#[derive(Clone, Debug)]
pub struct Forming {
    pub it: Item,
    pub x0: [f64; 3],
    pub v: [f64; 3],
    pub t0: f64,
    pub t1: f64,
    pub nq: usize,
}

#[derive(Clone, Debug)]
pub struct Pp {
    pub uids: [Vec<i64>; 2],
    pub b: f64,
    pub sep: Option<f64>,
    pub t0: f64,
    pub e: f64,
}

#[derive(Clone, Debug)]
pub enum ObjKind {
    Gam { pos: [f64; 3] },
    Bos { id: u64 },
    Lep { kd: i64, pos: [f64; 3] },
    Had { uids: Vec<i64>, baryon: bool, anti: bool },
}

#[derive(Clone, Debug)]
pub struct Obj {
    pub kind: ObjKind,
    pub lab: &'static str,
}

#[derive(Clone, Debug)]
pub struct Cust {
    pub objs: [Obj; 2],
    pub b: f64,
    pub sep: Option<f64>,
    pub t0: f64,
    pub e: f64,
    pub labs: (&'static str, &'static str),
}

#[derive(Clone, Debug)]
pub struct LundWarn {
    pub reason: String,
    pub n: i64,
    pub t: f64,
    pub t0: f64,
}

/// The collider's state (collider.py Collider).
#[derive(Clone, Default)]
pub struct Collider {
    pub events: VecDeque<Event>,
    pub stats: Vec<(String, i64)>,
    pub nch: Vec<i64>,
    pub ntr: Vec<f64>,
    pub last_fire: f64,
    pub pending: Option<f64>,
    pub pp: Option<Pp>,
    pub scan: Option<(f64, f64, Vec<(f64, f64, f64)>)>,
    pub flying: Vec<Boson>,
    pub forming: Vec<Forming>,
    pub glows: Vec<(&'static str, [f64; 3], f64)>,
    pub cust: Option<Cust>,
    pub last_kind: Option<String>,
    pub origin: Option<[f64; 3]>,
    pub arena: Vec<Node>,
    pub roots: Vec<usize>,
    pub dpar: Option<usize>,
    pub lund_warn: Option<LundWarn>,
    pub lund_reason: Option<String>,
    pub next_string: i64,
    pub n_gluons: i64,
    pub loops_made: i64,
    pub chains: Vec<(Vec<i64>, bool)>,
    pub next_boson: u64,
    /// Diagnostics (off unless rec_on): each hadron at the walls as (name, 3 x charge,
    /// tracks, kinetic energy E0, px, py, pz in momentum units, mass E0).
    pub rec: Vec<(String, i64, f64, f64, f64, f64, f64, f64)>,
    pub rec_on: bool,
    /// The seed of the last collision fired: both random streams are reseeded
    /// from it as it fires, so the same seed in an empty box with the same
    /// settings replays the same collision (only the last is kept)
    pub event_seed: Option<u32>,
    /// the seed the next fire uses (a replay); otherwise a fresh one is drawn
    pub replay_seed: Option<u32>,
    /// state of the fresh-seed generator (splitmix64; 0 = not started)
    pub id_state: u64,
}

/// splitmix64 step
fn splitmix(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub fn inc(c: &mut Vec<(String, i64)>, k: &str, v: i64) {
    if let Some(e) = c.iter_mut().find(|e| e.0 == k) {
        e.1 += v;
    } else {
        c.push((k.to_string(), v));
    }
}

fn r4(e: f64, v: [f64; 3]) -> V4 {
    [e, v[0], v[1], v[2]]
}

fn v3(p: &V4) -> [f64; 3] {
    [p[1], p[2], p[3]]
}

fn unit_or_x(pv: &[f64; 3]) -> [f64; 3] {
    let pn = norm3(pv);
    if pn > 0.0 {
        [pv[0] / pn, pv[1] / pn, pv[2] / pn]
    } else {
        [1.0, 0.0, 0.0]
    }
}

fn lep_m_real(k: i64) -> f64 {
    match k {
        LE_EM | LE_EP => ME_REAL,
        LE_MUM | LE_MUP => MMU,
        LE_TAUM | LE_TAUP => MTAU,
        _ => 0.0,
    }
}

pub fn lep_kind(lab: &str) -> (i64, i64) {
    match lab {
        "ee" => (LE_EM, LE_EP),
        "μμ" => (LE_MUM, LE_MUP),
        _ => (LE_TAUM, LE_TAUP),
    }
}

pub const NU_KINDS: [(i64, i64); 3] = [(LE_NU, LE_NUB), (LE_NUM, LE_NUMB), (LE_NUT, LE_NUTB)];

fn quark_of(lab: &str) -> i64 {
    match lab {
        "qu" => FL_U,
        "qd" => FL_D,
        "qs" => FL_S,
        "qc" => FL_C,
        _ => FL_B,
    }
}

/// Python's float formatting with a thousands separator, '{:,.0f}'.
pub fn fmt_thousands(x: f64) -> String {
    let s = format!("{:.0}", x);
    let (neg, d) = if let Some(r) = s.strip_prefix('-') { (true, r) } else { (false, s.as_str()) };
    let mut out = String::new();
    for (k, ch) in d.chars().enumerate() {
        if k > 0 && (d.len() - k) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    if neg {
        format!("-{out}")
    } else {
        out
    }
}

// ---- charged tracks a detector would see ----
const K0T: f64 = 0.5 * 0.692 * 2.0;
const LAMT: f64 = 0.639 * 2.0;

fn tracks_table(key: &str) -> Option<f64> {
    Some(match key {
        "π⁺" => 1.0,
        "π⁰" => 0.0,
        "ρ⁺" => 1.0,
        "ρ⁰" => 2.0,
        "K⁺" => 1.0,
        "K⁰" => K0T,
        "K*⁺" => 1.0 / 3.0 + 2.0 / 3.0 * (1.0 + K0T),
        "K*⁰" => 2.0 / 3.0 * 2.0 + 1.0 / 3.0 * K0T,
        "η" => 2.0 * (0.2292 + 0.0422),
        "φ" => 0.492 * 2.0 + 0.340 * 2.0 * 0.692 + 0.153 * 2.0,
        "D⁰" => 2.56,
        "D⁺" => 2.38,
        "Ds⁺" => 2.69,
        "D*⁰" => 2.56,
        "D*⁺" => 0.677 * 3.56 + 0.323 * 2.38,
        "Ds*⁺" => 2.69,
        "J/ψ" | "ηc" => 4.1,
        "B⁺" | "B⁰" | "Bs⁰" | "Bc⁺" | "B*⁺" | "B*⁰" | "Bs*⁰" => 5.0,
        "p" => 1.0,
        "n" => 0.0,
        "Λ" => LAMT,
        "Σ⁺" => 1.0,
        "Σ⁰" => LAMT,
        "Ξ⁰" => LAMT,
        "Ξ⁺" => 1.0 + LAMT,
        "Ω⁺" => 0.678 * (1.0 + LAMT) + 0.322 * 2.0,
        "Δ⁺⁺" => 2.0,
        "Δ⁺" => 1.0,
        "Δ⁰" => 2.0 / 3.0,
        "Σ*⁺" => 1.0 + LAMT,
        "Σ*⁰" => LAMT,
        "Ξ*⁰" => 2.0 / 3.0 * (2.0 + LAMT) + 1.0 / 3.0 * LAMT,
        "Ξ*⁺" => 2.0 / 3.0 * (1.0 + LAMT) + 1.0 / 3.0 * (1.0 + LAMT),
        "e⁺" | "μ⁺" => 1.0,
        "τ⁺" => 0.85 + 0.15 * 3.0,
        "γ" => 0.0,
        _ => return None,
    })
}

/// collider.tracks: charged tracks (mean) a real detector would record.
pub fn tracks(name: &str, charged: bool) -> f64 {
    let key = name.replace('\u{304}', "").replace('⁻', "⁺");
    if let Some(v) = tracks_table(&key) {
        return v;
    }
    let tail: String = key.chars().skip(1).collect();
    if tail.contains('b') || key.starts_with('B') || key.starts_with('Υ') {
        return 5.0;
    }
    if tail.contains('c') || key.starts_with('D') {
        return 2.6;
    }
    if charged {
        1.0
    } else {
        0.0
    }
}

/// weak.anti_name
pub fn anti_name(nm: &str) -> String {
    let mut ch = nm.chars();
    let first = ch.next().unwrap();
    let rest: String = ch.collect();
    format!("{first}\u{304}{rest}").chars().map(|c| match c {
        '⁺' => '⁻',
        '⁻' => '⁺',
        c => c,
    }).collect()
}

/// CPython's iteration order of a set of non-negative ints inserted in this
/// order (hash = value; open addressing with perturbation; resizes).
pub fn py_int_set(vals: &[i64]) -> Vec<i64> {
    fn insert(table: &mut Vec<Option<i64>>, v: i64, check: bool) -> bool {
        let mask = table.len() - 1;
        let mut i = (v as u64 as usize) & mask;
        let mut perturb = v as u64;
        loop {
            let probes = if i + 9 <= mask { 9 } else { 0 };
            let mut j = i;
            for _ in 0..=probes {
                match table[j] {
                    None => {
                        table[j] = Some(v);
                        return true;
                    }
                    Some(x) if check && x == v => return false,
                    _ => {}
                }
                j += 1;
            }
            perturb >>= 5;
            i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb as usize)) & mask;
        }
    }
    let mut table: Vec<Option<i64>> = vec![None; 8];
    let mut used = 0usize;
    for &v in vals {
        if insert(&mut table, v, true) {
            used += 1;
            let mask = table.len() - 1;
            if used * 5 >= mask * 3 {
                let minused = if used > 50000 { used * 2 } else { used * 4 };
                let mut newsize = 8;
                while newsize <= minused {
                    newsize <<= 1;
                }
                let old = std::mem::replace(&mut table, vec![None; newsize]);
                for x in old.into_iter().flatten() {
                    insert(&mut table, x, false);
                }
            }
        }
    }
    table.into_iter().flatten().collect()
}

impl Collider {
    pub fn new() -> Self {
        Collider { last_fire: -1e9, next_boson: 1, ..Default::default() }
    }

    // ---- controls ----
    pub fn mode(&self, c: &Ctx) -> &'static str {
        let m = (c.p.col_mode.round_ties_even() as i64).clamp(0, 2);
        ["ee", "pp", "custom"][m as usize]
    }

    pub fn energy(&self, c: &Ctx) -> f64 {
        let (lo, hi) = match self.mode(c) {
            "pp" if c.p.fixed > 0.5 => xsec::PP_FIXED_RANGE,
            "pp" => xsec::PP_RANGE,
            "ee" => xsec::EE_RANGE,
            _ => xsec::CUSTOM_RANGE,
        };
        hi.min(lo.max(c.p.col_e))
    }

    /// Fixed-target pp: the velocity (units of c, along +x) of the collision's
    /// center of mass in the box, where proton B sits at rest. Events are built
    /// in the center of mass (as in a collider) and boosted by it.
    pub fn cm_beta(&self, c: &Ctx) -> Option<[f64; 3]> {
        if c.p.fixed < 0.5 || self.mode(c) != "pp" {
            return None;
        }
        let m = c.lk.bar_m[crate::weak::tables::SB_P as usize] / 1000.0;
        let el = xsec::fixed_beam_e(self.energy(c), m);
        let pl = (el * el - m * m).max(0.0).sqrt();
        Some([pl / (el + m), 0.0, 0.0])
    }

    pub fn busy(&self) -> bool {
        self.pending.is_some() || self.pp.is_some() || self.cust.is_some() || !self.flying.is_empty() || !self.forming.is_empty()
    }

    pub fn fire(&mut self, c: &mut Ctx) -> bool {
        if self.busy() {
            return false;
        }
        self.last_fire = c.t;
        if c.p.event_ids > 0.5 {
            let seed = match self.replay_seed.take() {
                Some(s) => s,
                None => {
                    if self.id_state == 0 {
                        self.id_state = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|t| t.as_nanos() as u64)
                            .unwrap_or(1)
                            | 1;
                    }
                    (splitmix(&mut self.id_state) >> 32) as u32
                }
            };
            *c.np.st = *RndState::seeded(seed);
            *c.nb.st = *RndState::seeded(seed ^ 0x9E37_79B9);
            self.event_seed = Some(seed);
        }
        match self.mode(c) {
            "ee" => {
                self.pending = Some(c.t + T_IN);
                true
            }
            "custom" => self.fire_custom(c),
            _ => self.fire_pp(c),
        }
    }

    pub fn beam_dots(&self, c: &Ctx) -> Vec<(f64, i64)> {
        let Some(p) = self.pending else { return vec![] };
        let dx = C_LIGHT * (p - c.t).max(0.0);
        vec![(c.p.w / 2.0 - dx, LE_EM), (c.p.w / 2.0 + dx, LE_EP)]
    }

    pub fn step(&mut self, c: &mut Ctx, dt: f64) {
        self.step_a(c, dt);
        self.detect(c);
        self.step_b(c);
    }

    /// step up to the detector: beams arriving, flight and formation
    pub fn step_a(&mut self, c: &mut Ctx, dt: f64) {
        if let Some(p) = self.pending {
            if c.t >= p {
                self.pending = None;
                self.ee_event(c, "e", None, None);
            }
        }
        if self.pp.is_some() {
            self.watch_pp(c);
        }
        if self.cust.is_some() {
            self.watch_custom(c);
        }
        self.free_step(c, dt);
    }

    /// step after the detector: the automatic trigger
    pub fn step_b(&mut self, c: &mut Ctx) {
        if c.p.col_auto > 0.5 && !self.busy() {
            let clear = c.s.n == 0 && c.lep.n == 0 && c.ph.n == 0;
            if (clear && c.t - self.last_fire > 4.0) || c.t - self.last_fire > 160.0 {
                self.fire(c);
            }
        }
    }

    pub fn ip(&self, c: &Ctx) -> [f64; 3] {
        if let Some(o) = self.origin {
            return o;
        }
        [c.p.w / 2.0, c.p.h / 2.0, c.p.d / 2.0]
    }

    fn new_string(&mut self) -> i64 {
        self.next_string += 1;
        self.next_string
    }

    pub fn new_event(&mut self, c: &Ctx, text: String, hadronic: bool) {
        if let Some(ev) = self.events.back() {
            if ev.had {
                self.nch.push(ev.nch);
                self.ntr.push(ev.tracks);
            }
        }
        if self.events.len() == 8 {
            self.events.pop_front();
        }
        self.events.push_back(Event { t: c.t, text, det: vec![], nch: 0, had: hadronic, tracks: 0.0 });
    }

    pub fn reset_stats(&mut self) {
        self.stats.clear();
        self.nch.clear();
        self.ntr.clear();
        self.events.clear();
    }

    fn stat(&mut self, k: &str) {
        inc(&mut self.stats, k, 1);
    }

    pub fn axis(&self, c: &mut Ctx) -> [f64; 3] {
        let mut ct;
        loop {
            ct = 2.0 * c.np.random() - 1.0;
            if c.np.random() * 2.0 <= 1.0 + ct * ct {
                break;
            }
        }
        if c.p.d <= 0.0 {
            let s = if c.np.random() < 0.5 { 1.0 } else { -1.0 };
            return [ct, (1.0 - ct * ct).sqrt() * s, 0.0];
        }
        let st = (1.0 - ct * ct).sqrt();
        let ph = 2.0 * PI * c.np.random();
        [ct, st * ph.cos(), st * ph.sin()]
    }

    pub fn axis_iso(&self, c: &mut Ctx) -> [f64; 3] {
        if c.p.d <= 0.0 {
            let a = 2.0 * PI * c.np.random();
            return [a.cos(), a.sin(), 0.0];
        }
        let ct = 2.0 * c.np.random() - 1.0;
        let st = (1.0 - ct * ct).sqrt();
        let ph = 2.0 * PI * c.np.random();
        [st * ph.cos(), st * ph.sin(), ct]
    }

    // ---- e+e- ----
    pub fn ee_event(&mut self, c: &mut Ctx, beam: &str, e0: Option<f64>, who: Option<String>) {
        let e0 = e0.unwrap_or_else(|| self.energy(c));
        let x = if c.p.isr > 0.5 {
            let b = beam.to_string();
            xsec::isr_draw(&mut c.np, e0, |e| py_sum(xsec::ee_channels(e, &b).iter().map(|ch| ch.1)), xsec::beam_m(beam))
        } else {
            0.0
        };
        let e = e0 * (1.0 - x).sqrt();
        let chs = xsec::ee_channels(e, beam);
        let w: Vec<f64> = chs.iter().map(|ch| ch.1).collect();
        if np_sum(&w) <= 0.0 {
            return;
        }
        let em = e * 1000.0;
        // A channel that cannot be made (a full box, a pair below its ground
        // energy) is drawn again: an event never silently vanishes.
        let mut tries = 0;
        let (lab, ok, mut text) = loop {
            let lab = chs[super::draw(&mut c.np, &w)].0;
            let (mut ok, mut text) = (false, String::new());
            self.roots.clear();
            self.arena.clear();
            self.dpar = None;
            let via = if (e - M_Z).abs() < 8.0 {
                "Z → "
            } else if e > 20.0 {
                "γ*/Z → "
            } else {
                ""
            };
            let zname: &'static str = if (e - M_Z).abs() < 8.0 { "Z" } else { "γ*/Z" };
            if matches!(lab, "ee" | "μμ" | "ττ") {
                let (km, kp) = lep_kind(lab);
                ok = self.make(c, e, zname, em, Done::Lep(km, kp, em));
                text = format!("{via}{}", xsec::ll_txt(lab));
            } else if lab == "νν" {
                let k = ((c.np.random() * 3.0) as usize) % 3;
                let (km, kp) = NU_KINDS[k];
                ok = self.make(c, e, zname, em, Done::Lep(km, kp, em));
                text = format!("{via}{} (invisible)", ["νe ν̄e", "νμ ν̄μ", "ντ ν̄τ"][k]);
            } else if lab == "qt" {
                let (o, t) = self.top_pair(c, em);
                ok = o;
                text = format!("{via}{t}");
            } else if lab.starts_with('q') {
                let f = quark_of(lab);
                ok = self.make(c, e, zname, em, Done::Str(f, em));
                text = format!("{via}{}{}̄ jets", FL_TXT[f as usize], FL_TXT[f as usize]);
            } else if matches!(lab, "WW" | "ZZ" | "ZH") {
                (ok, text) = self.boson_pair(c, lab, em);
            } else if lab == "H" {
                (ok, text) = self.h_schannel(c, em);
            } else if xsec::res_decay(lab).is_some() {
                (ok, text) = self.res_decay(c, lab, em, true);
            } else if lab == "ρ" {
                let f = if c.np.random() < 0.5 { FL_U } else { FL_D };
                ok = self.string(c, f, em, true, true);
                text = "ρ⁰".into();
            } else if lab == "φ" {
                ok = self.string(c, FL_S, em, true, true);
                text = "φ".into();
            } else if lab == "ω" {
                let k = crate::weak::levels::by_name("ω(782)").unwrap();
                let ip = self.ip(c);
                ok = self.make_level(c, k, ip);
                text = "ω (bound u ū or d d̄, decays in the sim)".into();
            }
            if !ok && matches!(lab, "ρ" | "φ" | "qu" | "qd" | "qs") {
                // below the pair's ground energy: two or three light hadrons
                let opts: &[&[&str]] = if matches!(lab, "φ" | "qs") {
                    &[&["K⁺", "K⁻"], &["K⁰", "K̄⁰"], &["π⁺", "π⁻", "π⁰"], &["π⁺", "π⁻"]]
                } else {
                    &[&["π⁺", "π⁻"]]
                };
                for names in opts {
                    if self.hadrons_at(c, names, em) {
                        ok = true;
                        let what = if lab.starts_with('q') { "γ* → hadrons".to_string() } else { lab.to_string() };
                        text = format!("{what} → {}", names.join(" "));
                        break;
                    }
                }
            }
            tries += 1;
            if ok || tries >= 8 {
                break (lab, ok, text);
            }
        };
        if !ok {
            let who = who.unwrap_or_else(|| xsec::ll_txt(&format!("{beam}{beam}")).to_string());
            self.new_event(c, format!("{who} {} GeV → nothing could be made (box full?)", fmt_g(e0, 4)), false);
            self.stat("failed");
            return;
        }
        let k_isr = 0.5 * x * e0;
        if k_isr > 0.05 {
            let [cx, cy, cz] = self.ip(c);
            let sg = if c.np.random() < 0.5 { 1.0 } else { -1.0 };
            c.add_photon(cx + 4.0 * sg, cy, sg * k_isr * 1000.0 / P0_MEV, 0.0, cz, 0.0);
            text += &format!(" (+ ISR γ {} GeV)", fmt_g(k_isr, 3));
        }
        let kind = if matches!(lab, "WW" | "ZZ" | "ZH" | "H") {
            lab.to_string()
        } else if lab == "qt" {
            "tt".into()
        } else if lab == "νν" {
            "νν".into()
        } else if text.contains("μ⁺μ⁻") {
            "μμ".into()
        } else if text.contains("e⁺e⁻") {
            "ee".into()
        } else if text.contains("τ⁺τ⁻") {
            "ττ".into()
        } else {
            "had".into()
        };
        self.stat(&kind);
        self.stat("events");
        let who = who.unwrap_or_else(|| xsec::ll_txt(&format!("{beam}{beam}")).to_string());
        self.new_event(c, format!("{who} {} GeV → {text}", fmt_g(e0, 4)), kind == "had");
        self.last_kind = Some(kind);
    }

    /// ee_event's make(): above 20 GeV the pair comes from a Z (virtual
    /// photon) drawn at the vertex for its short life.
    fn make(&mut self, c: &mut Ctx, e: f64, zname: &'static str, em: f64, done: Done) -> bool {
        if e <= 20.0 {
            return self.run_done(c, done);
        }
        let ip = self.ip(c);
        let nd = Node { name: zname, p: [0.0; 3], e: em, m: em, kids: vec![], ids: HashSet::new() };
        self.fly(c, &nd, ip, Some(done));
        true
    }

    fn run_done(&mut self, c: &mut Ctx, done: Done) -> bool {
        match done {
            Done::Lep(km, kp, em) => self.lepton_pair(c, km, kp, em),
            Done::Str(f, em) => self.string(c, f, em, false, true),
            Done::Node(ar, nd, items) => self.decay_node(c, &ar, nd, items),
        }
    }

    pub fn res_decay(&mut self, c: &mut Ctx, lab: &'static str, em: f64, defer: bool) -> (bool, String) {
        if defer && (lab == "J/ψ" || lab == "Υ") {
            let [cx, cy, cz] = self.ip(c);
            let got = self.spawn(c, if lab == "J/ψ" { "J/psi" } else { "Upsilon" }, cx, cy, Some(cz), false);
            if got == 0 {
                return (false, lab.into());
            }
            return (true, format!("{lab} (bound {}, decays in the sim)", if lab == "J/ψ" { "c c̄" } else { "b b̄" }));
        }
        if defer && matches!(lab, "ψ(2S)" | "Υ(2S)" | "Υ(3S)") {
            // a real c c̄ (b b̄) of the sim at the level's mass; its transitions
            // and annihilation are the decay engine's (weak::levels)
            let k = crate::weak::levels::by_name(lab).unwrap();
            let ip = self.ip(c);
            if !self.make_level(c, k, ip) {
                return (false, lab.into());
            }
            let qq = if lab.starts_with('ψ') { "c c̄" } else { "b b̄" };
            return (true, format!("{lab} (bound {qq}, decays in the sim)"));
        }
        let modes = xsec::res_decay(lab).unwrap();
        let mode = super::pick_rest(&mut c.np, modes);
        self.res_make(c, lab, mode, em)
    }

    fn res_make(&mut self, c: &mut Ctx, lab: &'static str, mode: ResMode, em: f64) -> (bool, String) {
        match mode {
            ResMode::Ll(l) => {
                let (km, kp) = lep_kind(l);
                (self.lepton_pair(c, km, kp, em), format!("{lab} → {}", xsec::ll_txt(l)))
            }
            ResMode::Ggg | ResMode::Ggam => {
                let (ok, txt) = self.gluon_decay(c, if mode == ResMode::Ggg { "ggg" } else { "γgg" }, em, [0.0; 3], None);
                (ok, format!("{lab} → {txt}"))
            }
            ResMode::Had(names) if lab == "ψ(3770)" || lab == "Υ(4S)" => self.res_strong(c, lab, names, em),
            ResMode::Had(names) => {
                if self.hadrons_at(c, names, em) {
                    (true, format!("{lab} → {}", names.join(" ")))
                } else {
                    // collider.py goes on to the 'hadrons' string when the named
                    // mesons cannot be placed
                    self.res_hadrons(c, lab, em)
                }
            }
            ResMode::Light if lab == "ψ(3770)" || lab == "Υ(4S)" => {
                let f = xsec::gstar_flavor(&mut c.np, em / 1000.0);
                let ok = self.string(c, f, em, false, true);
                (ok, format!("{lab} → γ* → {} {}̄", FL_TXT[f as usize], FL_TXT[f as usize]))
            }
            ResMode::Light => {
                let f = xsec::gstar_flavor(&mut c.np, em / 1000.0);
                let ok = self.string(c, f, em, false, true);
                (ok, format!("{lab} → γ* → {} {}̄", FL_TXT[f as usize], FL_TXT[f as usize]))
            }
        }
    }

    fn res_hadrons(&mut self, c: &mut Ctx, lab: &str, em: f64) -> (bool, String) {
        // np.random.choice([u, d, s], p=[1, 1, 0.3] / 2.3): cdf normalized, side right
        let p = [1.0 / 2.3, 1.0 / 2.3, 0.3 / 2.3];
        let cdf0 = super::cumsum(&p);
        let last = cdf0[2];
        let cdf: Vec<f64> = cdf0.iter().map(|v| v / last).collect();
        let u = c.np.random();
        let k = cdf.partition_point(|&x| x <= u).min(2);
        let f = [FL_U, FL_D, FL_S][k];
        (self.string(c, f, em, false, true), format!("{lab} → hadrons"))
    }

    /// psi(3770), Upsilon(4S) above open-flavor threshold: a c c-bar (b b-bar)
    /// string the decay engine breaks at once by phase space.
    pub(crate) fn res_strong(&mut self, c: &mut Ctx, lab: &'static str, _names: &[&str], em: f64) -> (bool, String) {
        let f = if lab == "ψ(3770)" { FL_C } else { FL_B };
        if !self.string(c, f, em, true, false) {
            return (false, lab.into());
        }
        let qq = if f == FL_C { "c c̄" } else { "b b̄" };
        let n = c.s.n;
        let co = crate::weak::runtime::canon_order(&c.s, &[n - 2, n - 1]);
        let mut idx = co.clone();
        idx.sort_by_key(|&i| c.s.a[i]);
        let qs = crate::weak::runtime::quarks_of(&c.s, &idx);
        let sp: Vec<i64> = idx.iter().map(|&i| c.s.sp[i]).collect();
        let chs = match c.dec.as_mut() {
            Some(d) => d.t.strong(&qs, &sp, em, lab),
            None => vec![],
        };
        c.to_ground_size(&idx);
        c.pack();
        let mut r0 = c.hadron_energy([idx[0] as i64, idx[1] as i64, -1]);
        r0 += c.cross_with(*idx.iter().min().unwrap(), idx.iter().max().unwrap() + 1);
        let ok = !chs.is_empty() && c.set_motion(&idx, em / E0_MEV - r0, 0.0, 0.0, 0.0) && {
            let max_n = c.p.max_n;
            let bonded: HashSet<i64> = c.bonds.iter().flat_map(|b| [b.0, b.1]).collect();
            c.pack();
            let dec = c.dec.take();
            let r = match &dec {
                Some(d) => {
                    let mut w = crate::world!(c);
                    crate::weak::runtime::try_execute(&mut w, d.d, &mut c.np, &mut c.nb, &bonded, max_n, &idx, &qs, &chs,
                                                      None, 0.0, 0.0, &[])
                }
                None => Ok(None),
            };
            c.dec = dec;
            match r {
                Ok(Some((kind, text, cx, cy))) => {
                    c.dec_log.push((c.t, kind.name().to_string(), text));
                    c.count(&format!("dec_{}", kind.name()), 1);
                    let fk = c.fix.all.get(match kind.name() {
                        "weak" => "FX_WEAK",
                        "em" => "FX_GAM_EMIT",
                        _ => "FX_PI_EMIT",
                    }) as i64;
                    let (w, h) = (c.p.w, c.p.h);
                    let at = c.fx.n as usize;
                    if at < c.fx.x.len() {
                        c.fx.x[at] = pymod(cx, w);
                        c.fx.y[at] = pymod(cy, h);
                        c.fx.t[at] = 0.0;
                        c.fx.c[at] = 0;
                        c.fx.k[at] = fk;
                        c.fx.n += 1;
                    }
                    true
                }
                _ => false,
            }
        };
        if ok {
            c.flip_hold = c.t + HOLD_RES;
            return (true, format!("{lab} ({qq}) → strong decay in the sim"));
        }
        (true, format!("{lab} → {qq} string, broken by the sim"))
    }

    /// hadrons_at: named mesons sharing Em at rest by phase space.
    pub fn hadrons_at(&mut self, c: &mut Ctx, names: &[&str], em: f64) -> bool {
        let d = c.p.d;
        let masses: Vec<f64> = names
            .iter()
            .map(|n| {
                let (q, a, v) = xsec::had_q(n);
                c.lk.mes_m[c.lk.meson(q, a, v != 0) as usize]
            })
            .collect();
        if py_sum(masses.iter().cloned()) >= em || c.s.n + self.forming_nq() + 2 * names.len() > c.p.max_n {
            return false;
        }
        let moms = decay_momenta(&mut c.np, em, &masses, d > 0.0);
        let [cx, cy, cz] = self.ip(c);
        let n0 = c.s.n;
        c.pack();
        let x0 = c.cross_total();
        let mut groups: Vec<[usize; 2]> = Vec::new();
        for (nm, p) in names.iter().zip(moms.iter()) {
            let (fq, fa, vec) = xsec::had_q(nm);
            let mut pv = v3(p);
            if d <= 0.0 {
                pv[2] = 0.0;
            }
            let dd = unit_or_x(&pv);
            let off = if names.len() > 1 { 6.0 } else { 0.0 };
            let col = color(&mut c.np);
            let s0 = sign(&mut c.np);
            let st = c.s.n;
            for a_ in 0..2 {
                c.add(cx + off * dd[0], cy + off * dd[1], col, a_, if a_ == 0 { fq } else { fa },
                      if a_ == 0 || vec != 0 { s0 } else { -s0 }, cz + off * dd[2]);
            }
            c.bind(&[st, st + 1]);
            c.to_ground_size(&[st, st + 1]);
            let mq = masses[groups.len()] / MQ_MEV;
            let u = [pv[0] / P0_MEV / mq, pv[1] / P0_MEV / mq, pv[2] / P0_MEV / mq];
            for i in st..st + 2 {
                c.s.vx[i] = u[0];
                c.s.vy[i] = u[1];
                c.s.vz[i] = if d > 0.0 { u[2] } else { 0.0 };
            }
            groups.push([st, st + 1]);
        }
        c.pack();
        let ii: Vec<usize> = (n0..c.s.n).collect();
        let rest = py_sum(groups.iter().map(|g| c.hadron_energy([g[0] as i64, g[1] as i64, -1])));
        let x1 = c.cross_total();
        let ok = groups.len() >= 2 && c.set_motion(&ii, em / E0_MEV - rest - (x1 - x0), 0.0, 0.0, 0.0);
        if !ok {
            while c.s.n > n0 {
                let k = c.s.n - 1;
                c.remove(k);
            }
            return false;
        }
        c.dirty = true;
        self.flash(c);
        true
    }

    fn h_schannel(&mut self, c: &mut Ctx, em: f64) -> (bool, String) {
        self.roots.clear();
        self.arena.clear();
        self.dpar = None;
        let (items, t) = self.boson_decay(c, "H", [em, 0.0, 0.0, 0.0]);
        let ok = self.launch(c, items);
        (ok, format!("H (s-channel) → {}", t.chars().skip(4).collect::<String>()))
    }

    pub fn lepton_pair(&mut self, c: &mut Ctx, km: i64, kp: i64, em: f64) -> bool {
        if c.lep.n as usize + 2 > c.lep.x.len() {
            return false;
        }
        let m = match km {
            LE_MUM => MMU,
            LE_TAUM => MTAU,
            _ => ME_REAL,
        };
        let msim = c.lepton_mass(km);
        let p = ((em / 2.0) * (em / 2.0) - m * m).max(0.0).sqrt();
        let n = self.axis(c);
        let [cx, cy, cz] = self.ip(c);
        let vmax = c.fix.all.get("VMAX_REL");
        let u = if msim <= 0.0 { c.fix.all.get("C_NU") } else { (p / P0_MEV / msim).min(vmax) };
        for (sgn, kd) in [(1.0, km), (-1.0, kp)] {
            c.add_lepton(cx + sgn * 2.0 * n[0], cy + sgn * 2.0 * n[1], sgn * u * n[0], sgn * u * n[1], kd,
                         cz + sgn * 2.0 * n[2], sgn * u * n[2]);
        }
        true
    }

    /// string: a q q-bar pair of flavor f flying apart with total energy Em.
    pub fn string(&mut self, c: &mut Ctx, f: i64, em: f64, aligned: bool, shower: bool) -> bool {
        if c.s.n + 2 > c.p.max_n {
            return false;
        }
        let mut n = self.axis(c);
        if em > W_FRAG * 1000.0 || (shower && em > W_SHOWER * 1000.0 && c.p.shower > 0.5) {
            if c.p.d <= 0.0 {
                n[2] = 0.0;
            }
            let pm = ((em / 2.0) * (em / 2.0) - MQ_MEV * MQ_MEV).sqrt();
            let sid = self.new_string();
            let items = vec![
                Item::q(End::Q(f), 0, [em / 2.0, pm * n[0], pm * n[1], pm * n[2]], sid),
                Item::q(End::Q(f), 1, [em / 2.0, -pm * n[0], -pm * n[1], -pm * n[2]], sid),
            ];
            return self.realize(c, items, true);
        }
        let [cx, cy, cz] = self.ip(c);
        let s0 = sign(&mut c.np);
        let col = color(&mut c.np);
        let sq = sign(&mut c.np) as f64;
        let start = c.s.n;
        for (sgn, a) in [(sq, 0), (-sq, 1)] {
            c.add(cx + sgn * R0 / 2.0 * n[0], cy + sgn * R0 / 2.0 * n[1], col, a, f,
                  if a == 0 || aligned { s0 } else { -s0 }, cz + sgn * R0 / 2.0 * n[2]);
        }
        let idx = [start, start + 1];
        c.bind(&idx);
        c.pack();
        let rest = c.hadron_energy([idx[0] as i64, idx[1] as i64, -1]) * E0_MEV;
        let c2 = C_LIGHT * C_LIGHT;
        let total = |u: f64| rest + 2.0 * c2 * ((1.0 + u * u / c2).sqrt() - 1.0) * E0_MEV;
        let vmax = c.fix.all.get("VMAX_REL");
        if total(vmax) < em {
            c.remove(start + 1);
            c.remove(start);
            return false;
        }
        if total(0.0) >= em {
            // Below about 1.1 GeV a pair R0 apart already holds more than Em
            // (ρ, ω, φ on their peaks, low continuum, ISR-degraded beams): the
            // pair is made at rest instead, at the separation where its rest
            // energy is Em: a (stretched) meson of mass Em, as an s-channel
            // vector meson is, which the sim then decays or breaks. Below the
            // pair's ground energy it cannot exist; the caller falls back to
            // two light hadrons.
            c.to_ground_size(&idx);
            c.pack();
            let ground = c.hadron_energy([idx[0] as i64, idx[1] as i64, -1]) * E0_MEV;
            if ground >= em {
                c.remove(start + 1);
                c.remove(start);
                return false;
            }
            {
                let mut w = crate::world!(c);
                w.stretch_to_mass(&idx, em);
            }
            for &i in &idx {
                c.s.vx[i] = 0.0;
                c.s.vy[i] = 0.0;
                c.s.vz[i] = 0.0;
            }
            c.dirty = true;
            self.flash(c);
            return true;
        }
        let (mut lo, mut hi) = (0.0, vmax);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if total(mid) < em {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let u = 0.5 * (lo + hi);
        for (k, sgn) in [(0, sq), (1, -sq)] {
            let i = idx[k];
            c.s.vx[i] = sgn * u * n[0];
            c.s.vy[i] = sgn * u * n[1];
            c.s.vz[i] = if c.p.d > 0.0 { sgn * u * n[2] } else { 0.0 };
        }
        self.flash(c);
        true
    }

    // ---- W, Z, H ----
    fn boson_pair(&mut self, c: &mut Ctx, lab: &str, em: f64) -> (bool, String) {
        let e = em / 1000.0;
        let (ma, mut mb) = match lab {
            "WW" => (M_W, M_W),
            "ZZ" => (M_Z, M_Z),
            _ => (M_Z, M_H),
        };
        if ma + mb >= e {
            mb = e - ma - 0.5;
            if mb < 10.0 {
                return (false, String::new());
            }
        }
        let n = self.axis(c);
        let p = ((e * e - (ma + mb) * (ma + mb)) * (e * e - (ma - mb) * (ma - mb))).max(0.0).sqrt() / (2.0 * e);
        let pa = mul4(&r4((p * p + ma * ma).sqrt(), [p * n[0], p * n[1], p * n[2]]), 1000.0);
        let pb = mul4(&r4((p * p + mb * mb).sqrt(), [-p * n[0], -p * n[1], -p * n[2]]), 1000.0);
        let names = match lab {
            "WW" => ("W⁺", "W⁻"),
            "ZZ" => ("Z", "Z"),
            _ => ("Z", "H"),
        };
        self.roots.clear();
        self.arena.clear();
        self.dpar = None;
        let (mut items, ta) = self.boson_decay(c, names.0, pa);
        let (it2, tb) = self.boson_decay(c, names.1, pb);
        items.extend(it2);
        if !self.launch(c, items) {
            return (false, String::new());
        }
        let l = match lab {
            "WW" => "W⁺W⁻",
            "ZZ" => "Z Z",
            _ => "Z H",
        };
        (true, format!("{l}: {ta}; {tb}"))
    }

    fn top_pair(&mut self, c: &mut Ctx, em: f64) -> (bool, String) {
        let e = em / 1000.0;
        if e <= 2.0 * M_T {
            return (false, String::new());
        }
        self.roots.clear();
        self.arena.clear();
        self.dpar = None;
        let n = self.axis(c);
        let (items, txts) = self.top_items(c, e, n, [0.0; 3]);
        if !self.launch(c, items) {
            return (false, String::new());
        }
        (true, format!("t t̄ → W⁺b W⁻b̄: {}", txts.join("; ")))
    }

    pub fn top_items(&mut self, c: &mut Ctx, e: f64, n: [f64; 3], beta0: [f64; 3]) -> (Vec<Item>, Vec<String>) {
        let p = (e * e / 4.0 - M_T * M_T).sqrt();
        let td = c.three_d();
        let (mut items, mut txts) = (Vec::new(), Vec::new());
        let sid = self.new_string();
        for (sgn, wname, anti) in [(1.0, "W⁺", 0), (-1.0, "W⁻", 1)] {
            let beta = [sgn * p * n[0] / (e / 2.0), sgn * p * n[1] / (e / 2.0), sgn * p * n[2] / (e / 2.0)];
            let pt4 = boost4(&mul4(&r4(e / 2.0, [sgn * p * n[0], sgn * p * n[1], sgn * p * n[2]]), 1000.0), &beta0);
            let node = self.dnode(if anti == 1 { "t̄" } else { "t" }, &pt4);
            let par = self.dpar;
            self.dpar = Some(node);
            let [pw, pb] = two_body(&mut c.np, M_T * 1000.0, M_W * 1000.0, MQ_MEV, td);
            let (o, t) = self.boson_decay(c, wname, boost4(&boost4(&pw, &beta), &beta0));
            self.dpar = par;
            let bq = Item::q(End::Q(FL_B), anti, boost4(&boost4(&pb, &beta), &beta0), sid);
            let mut leaves = o.clone();
            leaves.push(bq);
            self.dleaves(node, &leaves);
            items.extend(o);
            items.push(bq);
            txts.push(t);
        }
        (items, txts)
    }

    pub fn boson_decay(&mut self, c: &mut Ctx, name: &'static str, p4: V4) -> (Vec<Item>, String) {
        let node = self.dnode(name, &p4);
        let par = self.dpar;
        self.dpar = Some(node);
        let (out, txt) = self.boson_decay_(c, name, p4);
        self.dpar = par;
        self.dleaves(node, &out);
        (out, txt)
    }

    fn dnode(&mut self, name: &'static str, p4: &V4) -> usize {
        let m = mass(p4, 1.0);
        let k = self.arena.len();
        self.arena.push(Node { name, p: v3(p4), e: p4[0], m, kids: vec![], ids: HashSet::new() });
        match self.dpar {
            Some(p) => self.arena[p].kids.push(k),
            None => self.roots.push(k),
        }
        k
    }

    fn dleaves(&mut self, node: usize, out: &[Item]) {
        let mut inner = HashSet::new();
        for &k in &self.arena[node].kids {
            inner.extend(self.arena[k].ids.iter().cloned());
        }
        inner.extend(out.iter().map(|it| it.id));
        self.arena[node].ids = inner;
    }

    /// launch: products go in now; each W, Z or H's own wait for it to fly
    /// and decay; a top decays at once.
    pub fn launch(&mut self, c: &mut Ctx, items: Vec<Item>) -> bool {
        let roots = std::mem::take(&mut self.roots);
        let arena = Arc::new(std::mem::take(&mut self.arena));
        self.dpar = None;
        let mut later = Vec::new();
        fn walk(ar: &[Node], nd: usize, later: &mut Vec<usize>) {
            if ar[nd].name == "t" || ar[nd].name == "t̄" {
                for &k in &ar[nd].kids {
                    walk(ar, k, later);
                }
            } else {
                later.push(nd);
            }
        }
        for &r in &roots {
            walk(&arena, r, &mut later);
        }
        let mut held = HashSet::new();
        for &nd in &later {
            held.extend(arena[nd].ids.iter().cloned());
        }
        let now: Vec<Item> = items.iter().filter(|it| !held.contains(&it.id)).cloned().collect();
        if !self.realize(c, now, true) {
            return false;
        }
        let ip = self.ip(c);
        for &nd in &later {
            let mine: Vec<Item> = items.iter().filter(|it| arena[nd].ids.contains(&it.id)).cloned().collect();
            self.fly_node(c, &arena, nd, mine, ip);
        }
        true
    }

    fn fly_node(&mut self, c: &mut Ctx, ar: &Arc<Vec<Node>>, nd: usize, items: Vec<Item>, pos: [f64; 3]) {
        let node = ar[nd].clone();
        self.fly(c, &node, pos, Some(Done::Node(ar.clone(), nd, items)));
    }

    fn decay_node(&mut self, c: &mut Ctx, ar: &Arc<Vec<Node>>, nd: usize, items: Vec<Item>) -> bool {
        let mut inner = HashSet::new();
        for &k in &ar[nd].kids {
            inner.extend(ar[k].ids.iter().cloned());
        }
        let here = self.ip(c);
        let own: Vec<Item> = items.iter().filter(|it| !inner.contains(&it.id)).cloned().collect();
        let ok = self.realize(c, own, true);
        for &k in &ar[nd].kids {
            let mine: Vec<Item> = items.iter().filter(|it| ar[k].ids.contains(&it.id)).cloned().collect();
            self.fly_node(c, ar, k, mine, here);
        }
        ok
    }

    /// fly: the boson becomes a particle moving from pos with p / E c, its
    /// lifetime drawn and dilated.
    pub fn fly(&mut self, c: &mut Ctx, nd: &Node, pos: [f64; 3], done: Option<Done>) -> u64 {
        let g = nd.e / nd.m.max(1.0);
        let tau = -(1.0 - c.np.random()).ln() * c.life(nd.name) / (C_LIGHT * L0_FM) * g;
        let mut p = nd.p;
        if c.p.d <= 0.0 {
            p[2] = 0.0;
        }
        let id = self.next_boson;
        self.next_boson += 1;
        let v = [p[0] / nd.e * C_LIGHT, p[1] / nd.e * C_LIGHT, p[2] / nd.e * C_LIGHT];
        self.flying.push(Boson { id, name: nd.name, x: pos, p, e: nd.e, m: nd.m, v, t0: c.t, t1: c.t + tau, done });
        id
    }

    pub fn add_boson(&mut self, c: &mut Ctx, name: &'static str, x: f64, y: f64, z: f64, p3: [f64; 3]) -> u64 {
        let m = boson_m(name) * 1000.0;
        let nd = Node { name, p: p3, e: (m * m + dot3(&p3, &p3)).sqrt(), m, kids: vec![], ids: HashSet::new() };
        self.fly(c, &nd, [x, y, z], None)
    }

    pub fn set_boson_p(&mut self, c: &mut Ctx, id: u64, p3: [f64; 3]) {
        let d = c.p.d;
        let r = c.np.random();
        let Some(b) = self.flying.iter_mut().find(|b| b.id == id) else { return };
        let mut p3 = p3;
        if d <= 0.0 {
            p3[2] = 0.0;
        }
        b.p = p3;
        b.e = (crate::pymath::cpow(b.m, 2.0) + dot3(&p3, &p3)).sqrt();
        b.v = [p3[0] / b.e * C_LIGHT, p3[1] / b.e * C_LIGHT, p3[2] / b.e * C_LIGHT];
        b.t1 = c.t + -(1.0 - r).ln() * c.life(b.name) / (C_LIGHT * L0_FM) * b.e / b.m;
    }

    fn decay_free(&mut self, c: &mut Ctx, b: &Boson) {
        self.roots.clear();
        self.arena.clear();
        self.dpar = None;
        let (items, txt) = self.boson_decay(c, b.name, r4(b.e, b.p));
        let nd = self.roots[0];
        self.roots.clear();
        let ar = Arc::new(std::mem::take(&mut self.arena));
        if self.decay_node(c, &ar, nd, items) {
            c.dec_log.push((c.t, if b.name != "H" { "weak".into() } else { "Higgs".into() }, txt));
        }
    }

    pub fn free_step(&mut self, c: &mut Ctx, dt: f64) {
        self.move_bosons(c, dt);
        self.form_step(c, false);
        if !self.glows.is_empty() {
            let t = c.t;
            self.glows.retain(|g| t - g.2 < GLOW_T);
        }
    }

    fn move_bosons(&mut self, c: &mut Ctx, dt: f64) {
        if self.flying.is_empty() {
            return;
        }
        let (w, h, d) = (c.p.w, c.p.h, c.p.d);
        let (cx, cy, cz) = (w / 2.0, h / 2.0, d / 2.0);
        let col = c.p.collider > 0.5;
        let (mut now, mut keep) = (Vec::new(), Vec::new());
        for mut b in std::mem::take(&mut self.flying) {
            for k in 0..3 {
                b.x[k] += b.v[k] * dt;
            }
            let [x, y, z] = b.x;
            let mut edge = false;
            if col {
                edge = (x - cx).abs() > w / 2.0 - 25.0 || (y - cy).abs() > h / 2.0 - 25.0 || (d > 0.0 && (z - cz).abs() > d / 2.0 - 8.0);
            } else {
                b.x[0] = pymod(b.x[0], w);
                b.x[1] = pymod(b.x[1], h);
                if d > 0.0 {
                    b.x[2] = pymod(b.x[2], d);
                }
            }
            if c.t >= b.t1 || edge {
                now.push(b);
            } else {
                keep.push(b);
            }
        }
        self.flying = keep;
        for mut b in now {
            self.origin = Some(b.x);
            self.glows.push((b.name, b.x, c.t));
            match b.done.take() {
                Some(dn) => {
                    self.run_done(c, dn);
                }
                None => self.decay_free(c, &b),
            }
            self.origin = None;
        }
    }

    pub fn boson_q3(&self) -> i64 {
        3 * self.flying.iter().map(|b| if b.name == "W⁺" { 1 } else if b.name == "W⁻" { -1 } else { 0 }).sum::<i64>()
    }

    // ---- inside-out formation ----
    fn form(&mut self, c: &mut Ctx, it: Item) {
        let p4 = it.p4;
        let mut pv = v3(&p4);
        if c.p.d <= 0.0 {
            pv[2] = 0.0;
        }
        let pn = norm3(&pv);
        let m = mass(&p4, 1.0);
        let e = (m * m + pn * pn).sqrt();
        let v = [pv[0] / e * C_LIGHT, pv[1] / e * C_LIGHT, pv[2] / e * C_LIGHT];
        let vn = norm3(&v);
        let mut tf = TAU0 * e / m;
        let r = 4.0 + 8.0 * (pn / m).asinh();
        if vn > 1e-9 {
            tf = tf.min(r / vn);
        }
        let nq = if matches!(it.kind, Kind::Bar { .. }) { 3 } else { 2 };
        let x0 = self.ip(c);
        self.forming.push(Forming { it, x0, v, t0: c.t, t1: c.t + tf, nq });
        let reason = self.lund_reason.clone().unwrap_or_else(|| "Lund hadron".into());
        self.lund_takeover(c, &reason);
    }

    pub fn lund_takeover(&mut self, c: &mut Ctx, reason: &str) {
        c.count("lund", 1);
        if let Some(w) = self.lund_warn.as_mut() {
            if w.reason == reason && c.t - w.t < 5.0 {
                w.n += 1;
                w.t = c.t;
                return;
            }
        }
        self.lund_warn = Some(LundWarn { reason: reason.into(), n: 1, t: c.t, t0: c.t });
    }

    pub fn forming_nq(&self) -> usize {
        self.forming.iter().map(|f| f.nq).sum()
    }

    pub fn form_step(&mut self, c: &mut Ctx, now: bool) {
        if self.forming.is_empty() {
            return;
        }
        let mut keep = Vec::new();
        for f in std::mem::take(&mut self.forming) {
            if !now && c.t < f.t1 {
                keep.push(f);
                continue;
            }
            if c.s.n + f.nq > c.p.max_n {
                keep.push(f);
                continue;
            }
            let t = if now { f.t1 } else { c.t };
            let pos = [f.x0[0] + f.v[0] * (t - f.t0), f.x0[1] + f.v[1] * (t - f.t0), f.x0[2] + f.v[2] * (t - f.t0)];
            match f.it.kind {
                Kind::Had { fq, fa, vec } => self.place_meson(c, fq, fa, vec, &f.it.p4, Some(pos)),
                Kind::Bar { fs, anti, t } => self.place_baryon(c, fs, anti, t, &f.it.p4, Some(pos)),
                _ => {}
            }
        }
        self.forming = keep;
        c.dirty = true;
    }

    pub fn forming_quarks(&self) -> (Vec<i64>, Vec<i64>) {
        let (mut fl, mut sg) = (Vec::new(), Vec::new());
        for f in &self.forming {
            match f.it.kind {
                Kind::Had { fq, fa, .. } => {
                    fl.extend([fq, fa]);
                    sg.extend([1, -1]);
                }
                Kind::Bar { fs, anti, .. } => {
                    fl.extend(fs);
                    sg.extend([if anti { -1 } else { 1 }; 3]);
                }
                _ => {}
            }
        }
        (fl, sg)
    }

    fn boson_decay_(&mut self, c: &mut Ctx, name: &'static str, p4: V4) -> (Vec<Item>, String) {
        let m = mass(&p4, 1.0);
        let beta = beta_of(&p4);
        let td = c.three_d();
        let mut out = Vec::new();
        if name == "W⁺" || name == "W⁻" {
            let mode = pick(&mut c.np, &xsec::w_modes());
            let sgn = if name == "W⁺" { 1 } else { -1 };
            let txt;
            match mode {
                xsec::WMode::L(l) => {
                    let mut lk = match l {
                        "eν" => (LE_EM, LE_NUB),
                        "μν" => (LE_MUM, LE_NUMB),
                        _ => (LE_TAUM, LE_NUTB),
                    };
                    if sgn > 0 {
                        lk = (LEPTON_CONJ[lk.0 as usize], LEPTON_CONJ[lk.1 as usize]);
                    }
                    out.extend(self.leptons2(c, lk, m, &beta));
                    let s = match l {
                        "eν" => "e",
                        "μν" => "μ",
                        _ => "τ",
                    };
                    txt = format!("{name} → {s}{}", if sgn > 0 { "⁺ν" } else { "⁻ν̄" });
                }
                xsec::WMode::Q(u, d) => {
                    let (fq, fa) = if sgn > 0 { (u, d) } else { (d, u) };
                    out.extend(self.quarks2(c, &[(fq, fa, 1.0)], m, &beta));
                    txt = format!("{name} → {} {}̄", FL_TXT[fq as usize], FL_TXT[fa as usize]);
                }
            }
            return (out, txt);
        }
        if name == "Z" {
            let modes: Vec<(&'static str, f64)> =
                xsec::z_widths().into_iter().filter(|(k, _)| m > 2000.0 * xsec::fermion(k).3).collect();
            let lab = pick(&mut c.np, &modes);
            let txt;
            if matches!(lab, "ee" | "μμ" | "ττ") {
                out.extend(self.leptons2(c, lep_kind(lab), m, &beta));
                txt = format!("Z → {}", xsec::ll_txt(lab));
            } else if lab == "νν" {
                let k = ((c.np.random() * 3.0) as usize) % 3;
                out.extend(self.leptons2(c, NU_KINDS[k], m, &beta));
                txt = "Z → νν̄".into();
            } else {
                let f = quark_of(lab);
                out.extend(self.quarks2(c, &[(f, f, 1.0)], m, &beta));
                txt = format!("Z → {} {}̄", FL_TXT[f as usize], FL_TXT[f as usize]);
            }
            return (out, txt);
        }
        let mode = pick(&mut c.np, &xsec::H_MODES);
        let txt;
        match mode {
            "bb" | "cc" => {
                let f = if mode == "bb" { FL_B } else { FL_C };
                out.extend(self.quarks2(c, &[(f, f, 1.0)], m, &beta));
                txt = format!("H → {} {}̄", FL_TXT[f as usize], FL_TXT[f as usize]);
            }
            "gg" => {
                let ps = two_body(&mut c.np, m, 0.0, 0.0, td);
                let gs: Vec<V4> = ps.iter().map(|q| boost4(q, &beta)).collect();
                out.extend(self.gluon_items(&gs));
                txt = "H → g g".into();
            }
            "ττ" | "μμ" => {
                out.extend(self.leptons2(c, lep_kind(mode), m, &beta));
                txt = format!("H → {}", xsec::ll_txt(mode));
            }
            "γγ" => {
                for q in two_body(&mut c.np, m, 0.0, 0.0, td) {
                    out.push(Item::new(Kind::Gam, boost4(&q, &beta)));
                }
                txt = "H → γ γ".into();
            }
            "Zγ" => {
                let [pa, pb] = two_body(&mut c.np, m, M_Z * 1000.0, 0.0, td);
                let (pa, pb) = (boost4(&pa, &beta), boost4(&pb, &beta));
                let (o1, t1) = self.boson_decay(c, "Z", pa);
                out.extend(o1);
                out.push(Item::new(Kind::Gam, pb));
                return (out, format!("H → Z γ, {t1}"));
            }
            _ => {
                let mv = if mode == "WW*" { M_W } else { M_Z } * 1000.0;
                let gv = if mode == "WW*" { 2085.0 } else { 2495.0 };
                let grid = super::linspace(12000.0, m - mv - 300.0, 300);
                let wgt: Vec<f64> = grid
                    .iter()
                    .map(|&g| {
                        let pp = ((m * m - (mv + g) * (mv + g)) * (m * m - (mv - g) * (mv - g))).max(0.0).sqrt() / (2.0 * m);
                        let a = g * g - crate::pymath::cpow(mv, 2.0);
                        pp * pp * pp * g / (a * a + (mv * gv) * (mv * gv))
                    })
                    .collect();
                let k = super::draw(&mut c.np, &wgt).min(grid.len() - 1);
                let ms = grid[k];
                let [pa, pb] = two_body(&mut c.np, m, mv, ms, td);
                let (pa, pb) = (boost4(&pa, &beta), boost4(&pb, &beta));
                let (n1, n2) = if mode == "WW*" {
                    if c.np.random() < 0.5 {
                        ("W⁺", "W⁻")
                    } else {
                        ("W⁻", "W⁺")
                    }
                } else {
                    ("Z", "Z")
                };
                let (o1, t1) = self.boson_decay(c, n1, pa);
                let (o2, t2) = self.boson_decay(c, n2, pb);
                out.extend(o1);
                out.extend(o2);
                txt = format!("H → {n1}{n2}*, {t1}, {t2}");
            }
        }
        (out, txt)
    }

    fn leptons2(&mut self, c: &mut Ctx, kinds: (i64, i64), m: f64, beta: &[f64; 3]) -> Vec<Item> {
        let td = c.three_d();
        let qs = two_body(&mut c.np, m, lep_m_real(kinds.0), lep_m_real(kinds.1), td);
        vec![Item::new(Kind::Lep(kinds.0), boost4(&qs[0], beta)), Item::new(Kind::Lep(kinds.1), boost4(&qs[1], beta))]
    }

    fn quarks2(&mut self, c: &mut Ctx, pairs: &[(i64, i64, f64)], m: f64, beta: &[f64; 3]) -> Vec<Item> {
        let n = self.axis_iso(c);
        let mut out = Vec::new();
        let share = m / pairs.len() as f64;
        for &(fq, fa, side) in pairs {
            let rest = lowest(c.lk, &[(fq, 0), (fa, 1)]).2;
            let sid = self.new_string();
            if share <= rest {
                continue;
            }
            let g = 1.0 + (share - rest) / (2.0 * MQ_MEV);
            let pm = MQ_MEV * (g * g - 1.0).sqrt();
            for (a, sgn) in [(0, side), (1, -side)] {
                let q = [MQ_MEV * g, sgn * pm * n[0], sgn * pm * n[1], sgn * pm * n[2]];
                out.push(Item::q(End::Q(if a == 0 { fq } else { fa }), a, boost4(&q, beta), sid));
            }
        }
        out
    }

    pub fn gluon_items(&mut self, gs: &[V4]) -> Vec<Item> {
        let sid = self.new_string();
        gs.iter().map(|g| Item::new(Kind::G { sid }, *g)).collect()
    }

    /// gluon_decay: a color singlet of mass M (MeV) moving with beta decays to
    /// gluons ('ggg', 'γgg', 'gg') as one closed string loop at the vertex (or
    /// at `at`).
    pub fn gluon_decay(&mut self, c: &mut Ctx, mode: &str, m: f64, beta: [f64; 3], at: Option<[f64; 3]>) -> (bool, String) {
        let td = c.three_d();
        let ps = if mode == "gg" { two_body(&mut c.np, m, 0.0, 0.0, td).to_vec() } else { ore_powell(&mut c.np, m, td) };
        let mut ps: Vec<V4> = ps.iter().map(|p| boost4(p, &beta)).collect();
        let mut items = Vec::new();
        if mode == "γgg" {
            items.push(Item::new(Kind::Gam, ps[0]));
            ps.remove(0);
        }
        items.extend(self.gluon_items(&ps));
        let old = self.origin;
        if at.is_some() {
            self.origin = at;
        }
        let ok = self.realize(c, items, true);
        self.origin = old;
        let txt = match mode {
            "ggg" => "g g g",
            "γgg" => "γ g g",
            _ => "g g",
        };
        (ok, format!("{txt} (closed string loop)"))
    }

    // ---- products into the box ----
    /// lund: gluon loops and showers cut into pieces; strings heavier than
    /// W_FRAG fragmented by Lund.
    fn lund(&mut self, c: &mut Ctx, items: Vec<Item>) -> Vec<Item> {
        let td = c.three_d();
        let mut out = Vec::new();
        let mut by: Vec<(i64, Vec<Item>)> = Vec::new();
        let mut loops: Vec<(i64, Vec<Item>)> = Vec::new();
        let mut showered = HashSet::new();
        fn put(m: &mut Vec<(i64, Vec<Item>)>, sid: i64, it: Item) {
            if let Some(e) = m.iter_mut().find(|e| e.0 == sid) {
                e.1.push(it);
            } else {
                m.push((sid, vec![it]));
            }
        }
        for it in items {
            match it.kind {
                Kind::Q { sid, .. } => put(&mut by, sid, it),
                Kind::G { sid } => put(&mut loops, sid, it),
                _ => out.push(it),
            }
        }
        let kinks = c.p.kinks > 0.5;
        for (_, mem) in loops {
            let g0: Vec<V4> = mem.iter().map(|it| it.p4).collect();
            let mut got = None;
            let tries = if c.p.shower > 0.5 { 4 } else { 0 };
            let mut gs = g0.clone();
            for t in 0..=tries {
                gs = if t < tries { shower_loop(&mut c.np, &g0, td) } else { g0.clone() };
                got = loop_pieces(&mut c.np, c.lk, &gs, kinks);
                if got.is_some() {
                    break;
                }
            }
            let (pieces, closed) = match got {
                Some(g) => g,
                None => {
                    let mut p = [0.0; 4];
                    for g in &g0 {
                        p = add4(&p, g);
                    }
                    let mut k: Vec<usize> = (0..g0.len()).collect();
                    k.sort_by(|&a, &b| (-g0[a][0]).partial_cmp(&-g0[b][0]).unwrap());
                    let f = if c.np.random() < 0.5 { FL_U } else { FL_D };
                    let rest4 = sub4(&sub4(&p, &g0[k[0]]), &g0[k[1]]);
                    let h = div4(&rest4, 2.0);
                    (vec![(f, f, add4(&g0[k[0]], &h), add4(&g0[k[1]], &h))], false)
                }
            };
            self.n_gluons += gs.len() as i64;
            let mut chain = Vec::new();
            for (fq, fa, pq, pa) in pieces {
                let nid = self.new_string();
                by.push((nid, vec![Item::q(End::Q(fq), 0, pq, nid), Item::q(End::Q(fa), 1, pa, nid)]));
                chain.push(nid);
                showered.insert(nid);
            }
            if kinks && (closed || chain.len() > 1) {
                self.chains.push((chain, closed));
            }
            self.loops_made += 1;
        }
        if c.p.shower > 0.5 {
            let mut by2: Vec<(i64, Vec<Item>)> = Vec::new();
            for (sid, mem) in by {
                let (Kind::Q { anti: a0, .. }, Some(Kind::Q { anti: a1, .. })) = (mem[0].kind, mem.get(1).map(|m| m.kind)) else {
                    by2.push((sid, mem));
                    continue;
                };
                if mem.len() != 2 || a0 == a1 || showered.contains(&sid) {
                    by2.push((sid, mem));
                    continue;
                }
                let (q, a) = if a0 == 0 { (mem[0], mem[1]) } else { (mem[1], mem[0]) };
                let (Kind::Q { fl: fq, .. }, Kind::Q { fl: fa, .. }) = (q.kind, a.kind) else { unreachable!() };
                let pieces = shower_pieces(&mut c.np, c.lk, fq.q(), fa.q(), &q.p4, &a.p4, td, kinks);
                self.n_gluons += pieces.len() as i64 - 1;
                let mut chain = Vec::new();
                for (k, (pf, pa_, pq4, pa4)) in pieces.iter().enumerate() {
                    let nid = if k == 0 { sid } else { self.new_string() };
                    by2.push((nid, vec![Item::q(End::Q(*pf), 0, *pq4, nid), Item::q(End::Q(*pa_), 1, *pa4, nid)]));
                    chain.push(nid);
                }
                if kinks && chain.len() > 1 {
                    self.chains.push((chain, false));
                }
            }
            by = by2;
        }
        for (sid, mem) in by {
            let pair = mem.len() == 2
                && matches!((mem[0].kind, mem[1].kind), (Kind::Q { anti: a0, .. }, Kind::Q { anti: a1, .. }) if a0 != a1);
            if !pair {
                out.extend(mem);
                continue;
            }
            let (q, a) = if matches!(mem[0].kind, Kind::Q { anti: 0, .. }) { (mem[0], mem[1]) } else { (mem[1], mem[0]) };
            match self.frag_string(c, q, a, sid, td) {
                Some(g) => out.extend(g),
                None => out.extend(mem),
            }
        }
        out
    }

    fn q_end(it: &Item) -> End {
        match it.kind {
            Kind::Q { fl, .. } => fl,
            _ => unreachable!(),
        }
    }

    fn fast(it: Item) -> Item {
        match it.kind {
            Kind::Q { fl, anti, sid, .. } => Item { id: it.id, kind: Kind::Q { fl, anti, sid, fast: true }, p4: it.p4 },
            _ => it,
        }
    }

    fn slow(it: Item) -> Item {
        match it.kind {
            Kind::Q { fl, anti, sid, .. } => Item { id: it.id, kind: Kind::Q { fl, anti, sid, fast: false }, p4: it.p4 },
            _ => it,
        }
    }

    /// frag_string: left to the sim (marked fast) or the Lund path.
    pub fn frag_string(&mut self, c: &mut Ctx, q: Item, a: Item, sid: i64, td: bool) -> Option<Vec<Item>> {
        let p4 = add4(&q.p4, &a.p4);
        let w = mass(&p4, 0.0) / 1000.0;
        let dq = Self::q_end(&q).is_dq() || Self::q_end(&a).is_dq();
        if w <= W_FRAG && !dq {
            return Some(vec![Self::fast(q), Self::fast(a)]);
        }
        self.lund_reason = Some(if dq { "string with a diquark end".into() } else { format!("string heavier than {W_FRAG:.0} GeV") });
        self.lund_piece(c, q, a, sid, td, Some((w, dq)))
    }

    fn lund_piece(&mut self, c: &mut Ctx, q: Item, a: Item, sid: i64, td: bool, wdq: Option<(f64, bool)>) -> Option<Vec<Item>> {
        let p4 = add4(&q.p4, &a.p4);
        let (w, dq) = wdq.unwrap_or_else(|| (mass(&p4, 0.0) / 1000.0, Self::q_end(&q).is_dq() || Self::q_end(&a).is_dq()));
        let (mut out, fq, fa, q4, a4, r);
        if w <= super::lund::W_STOP && !dq {
            out = Vec::new();
            (fq, fa, q4, a4, r) = (Self::q_end(&q), Self::q_end(&a), q.p4, a.p4, p4);
        } else {
            let (hads, m) = lund_fragment(&mut c.np, c.lk, &q.p4, &a.p4, Self::q_end(&q), Self::q_end(&a), td)?;
            out = hads.iter().map(|(h, p)| Item::of(*h, *p)).collect::<Vec<_>>();
            (fq, fa, q4, a4, r) = (End::Q(m.0), End::Q(m.1), m.2, m.3, m.4);
        }
        let plain = !fq.is_dq() && !fa.is_dq();
        if plain && !out.is_empty() {
            out.push(Item::new(Kind::Q { fl: fq, anti: 0, sid, fast: true }, q4));
            out.push(Item::new(Kind::Q { fl: fa, anti: 1, sid, fast: true }, a4));
            return Some(out);
        }
        if norm3(&r[1..]) > 0.3 * r[0] && plain {
            let qc = boost4(&q4, &neg3(&beta_of(&r)));
            let l = norm3(&qc[1..]).max(1e-12);
            let nq = [qc[1] / l, qc[2] / l, qc[3] / l];
            if let Some(two) = two_mesons(&mut c.np, c.lk, fq.q(), fa.q(), &r, &nq, td) {
                out.extend(two);
                return Some(out);
            }
        }
        out.push(Item::q(fq, 0, q4, sid));
        out.push(Item::q(fa, 1, a4, sid));
        Some(out)
    }

    /// realize: put products in the box at the vertex.
    pub fn realize(&mut self, c: &mut Ctx, items: Vec<Item>, frag: bool) -> bool {
        let d = c.p.d;
        let items = if frag { self.lund(c, items) } else { items };
        let items = self.place_fast(c, items);
        let mut flat = Vec::new();
        for it in items {
            if let Kind::Res(nm) = it.kind {
                flat.extend(res_items(&mut c.np, c.lk, nm, &it.p4, d > 0.0).unwrap_or_default());
            } else {
                flat.push(it);
            }
        }
        let items = flat;
        let nq: usize = items
            .iter()
            .map(|it| match it.kind {
                Kind::Q { .. } => 1,
                Kind::Had { .. } => 2,
                Kind::Bar { .. } => 3,
                _ => 0,
            })
            .sum();
        let nl = items.iter().filter(|it| matches!(it.kind, Kind::Lep(_))).count();
        let ng = items.iter().filter(|it| matches!(it.kind, Kind::Gam)).count();
        if c.s.n + self.forming_nq() + nq > c.p.max_n || c.lep.n as usize + nl > c.lep.x.len() || c.ph.n as usize + ng > c.ph.x.len() {
            return false;
        }
        let [cx, cy, cz] = self.ip(c);
        let mut strings: Vec<(i64, (i64, i64, Vec<usize>))> = Vec::new();
        let vmax = c.fix.all.get("VMAX_REL");
        let c_nu = c.fix.all.get("C_NU");
        for it in items {
            if matches!(it.kind, Kind::Had { .. } | Kind::Bar { .. }) {
                self.form(c, it);
                continue;
            }
            let mut pv = v3(&it.p4);
            if d <= 0.0 {
                pv[2] = 0.0;
            }
            let dd = unit_or_x(&pv);
            match it.kind {
                Kind::Lep(kd) => {
                    let msim = c.lepton_mass(kd);
                    let mut v = if msim <= 0.0 {
                        [c_nu * dd[0], c_nu * dd[1], c_nu * dd[2]]
                    } else {
                        [(pv[0] / P0_MEV / msim).min(vmax), (pv[1] / P0_MEV / msim).min(vmax), (pv[2] / P0_MEV / msim).min(vmax)]
                    };
                    if msim > 0.0 {
                        let vm = norm3(&v);
                        if vm > vmax {
                            v = [v[0] * vmax / vm, v[1] * vmax / vm, v[2] * vmax / vm];
                        }
                    }
                    c.add_lepton(cx + 2.0 * dd[0], cy + 2.0 * dd[1], v[0], v[1], kd, cz + 2.0 * dd[2], v[2]);
                }
                Kind::Gam => {
                    let q = [pv[0] / P0_MEV, pv[1] / P0_MEV, pv[2] / P0_MEV];
                    c.add_photon(cx + 3.0 * dd[0], cy + 3.0 * dd[1], q[0], q[1], cz + 3.0 * dd[2], q[2]);
                }
                Kind::Q { fl, anti, sid, .. } => {
                    if !strings.iter().any(|e| e.0 == sid) {
                        let col = color(&mut c.np);
                        let s0 = sign(&mut c.np);
                        strings.push((sid, (col, s0, vec![])));
                    }
                    let k = strings.iter().position(|e| e.0 == sid).unwrap();
                    let (col, s0) = (strings[k].1 .0, strings[k].1 .1);
                    let u = [pv[0] / P0_MEV, pv[1] / P0_MEV, pv[2] / P0_MEV];
                    let st = c.s.n;
                    c.add(cx + R0 / 2.0 * dd[0], cy + R0 / 2.0 * dd[1], col, anti, fl.q(), if anti == 0 { s0 } else { -s0 },
                          cz + R0 / 2.0 * dd[2]);
                    c.s.vx[st] = u[0];
                    c.s.vy[st] = u[1];
                    c.s.vz[st] = if d > 0.0 { u[2] } else { 0.0 };
                    strings[k].1 .2.push(st);
                }
                _ => {}
            }
        }
        for (_, (_, _, mem)) in strings {
            if mem.len() == 2 {
                c.bind(&mem);
            }
        }
        self.flash(c);
        true
    }

    fn place_fast(&mut self, c: &mut Ctx, items: Vec<Item>) -> Vec<Item> {
        let mut fast: Vec<(i64, Vec<Item>)> = Vec::new();
        let mut rest = Vec::new();
        for it in items {
            if let Kind::Q { sid, fast: true, .. } = it.kind {
                if let Some(e) = fast.iter_mut().find(|e| e.0 == sid) {
                    e.1.push(it);
                } else {
                    fast.push((sid, vec![it]));
                }
            } else {
                rest.push(it);
            }
        }
        let td = c.three_d();
        for (chain, closed) in std::mem::take(&mut self.chains) {
            if !chain.iter().all(|sid| fast.iter().any(|e| e.0 == *sid && e.1.len() == 2)) {
                continue;
            }
            let mut prs = Vec::new();
            for sid in &chain {
                let m: Vec<Item> = fast.iter().find(|e| e.0 == *sid).unwrap().1.iter().map(|&i| Self::slow(i)).collect();
                prs.push(if matches!(m[0].kind, Kind::Q { anti: 0, .. }) { (m[0], m[1]) } else { (m[1], m[0]) });
            }
            if c.s.n + self.forming_nq() + 2 * prs.len() <= c.p.max_n && self.add_chain(c, &prs, closed) {
                fast.retain(|e| !chain.contains(&e.0));
            }
        }
        for (sid, mem) in fast {
            let mem: Vec<Item> = mem.into_iter().map(Self::slow).collect();
            let pair = mem.len() == 2
                && matches!((mem[0].kind, mem[1].kind), (Kind::Q { anti: a0, .. }, Kind::Q { anti: a1, .. }) if a0 != a1);
            if pair {
                let (q, a) = if matches!(mem[0].kind, Kind::Q { anti: 0, .. }) { (mem[0], mem[1]) } else { (mem[1], mem[0]) };
                if c.s.n + self.forming_nq() + 2 <= c.p.max_n && self.add_fast(c, &q, &a, false) {
                    continue;
                }
                self.lund_reason = Some("string piece the sim could not place".into());
                match self.lund_piece(c, q, a, sid, td, None) {
                    None => rest.extend(mem),
                    Some(got) => rest.extend(got.into_iter().map(Self::slow)),
                }
            } else {
                rest.extend(mem);
            }
        }
        rest
    }

    /// add_fast: a q q-bar string at the vertex, its motion solved for exactly.
    pub fn add_fast(&mut self, c: &mut Ctx, q: &Item, a: &Item, aligned: bool) -> bool {
        let d = c.p.d;
        let [cx, cy, cz] = self.ip(c);
        let col = color(&mut c.np);
        let s0 = sign(&mut c.np);
        let st = c.s.n;
        let p4 = add4(&q.p4, &a.p4);
        let vmax = c.fix.all.get("VMAX_REL");
        for it in [q, a] {
            let mut pv = v3(&it.p4);
            if d <= 0.0 {
                pv[2] = 0.0;
            }
            let dd = unit_or_x(&pv);
            let u = [(pv[0] / P0_MEV).clamp(-vmax, vmax), (pv[1] / P0_MEV).clamp(-vmax, vmax), (pv[2] / P0_MEV).clamp(-vmax, vmax)];
            let i = c.s.n;
            let Kind::Q { fl, anti, .. } = it.kind else { unreachable!() };
            c.add(cx + R0 / 2.0 * dd[0], cy + R0 / 2.0 * dd[1], col, anti, fl.q(), if anti == 0 || aligned { s0 } else { -s0 },
                  cz + R0 / 2.0 * dd[2]);
            c.s.vx[i] = u[0];
            c.s.vy[i] = u[1];
            c.s.vz[i] = if d > 0.0 { u[2] } else { 0.0 };
        }
        let idx = [st, st + 1];
        c.bind(&idx);
        let h = 0.5 * c.ground_size(&idx);
        let mut qr = v3(&boost4(&q.p4, &neg3(&beta_of(&p4))));
        if d <= 0.0 {
            qr[2] = 0.0;
        }
        let dd = unit_or_x(&qr);
        let mut pvv = v3(&p4);
        if d <= 0.0 {
            pvv[2] = 0.0;
        }
        let pn = norm3(&pvv);
        let f = if pn > 0.0 { [pvv[0] / pn, pvv[1] / pn, pvv[2] / pn] } else { [0.0; 3] };
        let (w, hh) = (c.p.w, c.p.h);
        let u0: [[f64; 2]; 3] = [[c.s.vx[st], c.s.vx[st + 1]], [c.s.vy[st], c.s.vy[st + 1]], [c.s.vz[st], c.s.vz[st + 1]]];
        let mut pm = [p4[1] / P0_MEV, p4[2] / P0_MEV, p4[3] / P0_MEV];
        if d <= 0.0 {
            pm[2] = 0.0;
        }
        for off in [0.0, 4.0, 8.0, 16.0] {
            for (i, sg) in [(st, 1.0), (st + 1, -1.0)] {
                c.s.x[i] = pymod(cx + off * f[0] + sg * h * dd[0], w);
                c.s.y[i] = pymod(cy + off * f[1] + sg * h * dd[1], hh);
                if d > 0.0 {
                    c.s.z[i] = cz + off * f[2] + sg * h * dd[2];
                }
            }
            for k in 0..2 {
                c.s.vx[st + k] = u0[0][k];
                c.s.vy[st + k] = u0[1][k];
                c.s.vz[st + k] = u0[2][k];
            }
            c.pack();
            let mut eh = c.hadron_energy([st as i64, st as i64 + 1, -1]);
            eh += c.cross_with(st, st + 2);
            if c.set_motion(&idx, p4[0] / E0_MEV - eh, pm[0], pm[1], pm[2]) && vmax_ok(c, st, vmax) {
                return true;
            }
        }
        c.remove(st + 1);
        c.remove(st);
        false
    }

    /// add_chain: a shower's color chain as one string with gluon kinks.
    pub fn add_chain(&mut self, c: &mut Ctx, prs: &[(Item, Item)], closed: bool) -> bool {
        let d = c.p.d;
        let (w, hh) = (c.p.w, c.p.h);
        let [cx, cy, cz] = self.ip(c);
        let st0 = c.s.n;
        let nb0 = c.bonds.len();
        let vmax = c.fix.all.get("VMAX_REL");
        let mut sts = Vec::new();
        for (q, a) in prs {
            let col = color(&mut c.np);
            let s0 = sign(&mut c.np);
            let st = c.s.n;
            for it in [q, a] {
                let mut pv = v3(&it.p4);
                if d <= 0.0 {
                    pv[2] = 0.0;
                }
                let u = [(pv[0] / P0_MEV).clamp(-vmax, vmax), (pv[1] / P0_MEV).clamp(-vmax, vmax), (pv[2] / P0_MEV).clamp(-vmax, vmax)];
                let Kind::Q { fl, anti, .. } = it.kind else { unreachable!() };
                if !c.add(cx, cy, col, anti, fl.q(), if anti == 0 { s0 } else { -s0 }, cz) {
                    for i in (st0..c.s.n).rev() {
                        c.remove(i);
                    }
                    return false;
                }
                let k = c.s.n - 1;
                c.s.vx[k] = u[0];
                c.s.vy[k] = u[1];
                c.s.vz[k] = if d > 0.0 { u[2] } else { 0.0 };
            }
            c.bind(&[st, st + 1]);
            sts.push(st);
        }
        let mut pos: Vec<[f64; 3]> = Vec::new();
        let mut p = [0.0; 3];
        for ((q, a), &st) in prs.iter().zip(sts.iter()) {
            let p4 = add4(&q.p4, &a.p4);
            let h = 0.5 * c.ground_size(&[st, st + 1]);
            let mut qr = v3(&boost4(&q.p4, &neg3(&beta_of(&p4))));
            if d <= 0.0 {
                qr[2] = 0.0;
            }
            let dd = unit_or_x(&qr);
            pos.push(p);
            p = [p[0] - 2.0 * h * dd[0], p[1] - 2.0 * h * dd[1], p[2] - 2.0 * h * dd[2]];
            pos.push(p);
        }
        if closed {
            let last = pos[pos.len() - 1];
            let gap = [last[0] - pos[0][0], last[1] - pos[0][1], last[2] - pos[0][2]];
            let npc = prs.len();
            for k in 0..npc {
                let f0 = k as f64 / npc as f64;
                let f1 = (k + 1) as f64 / npc as f64;
                for j in 0..3 {
                    pos[2 * k][j] -= gap[j] * f0;
                    pos[2 * k + 1][j] -= gap[j] * f1;
                }
            }
        }
        let mut cen = [0.0; 3];
        for r in &pos {
            for j in 0..3 {
                cen[j] += r[j];
            }
        }
        let np_ = pos.len() as f64;
        cen = [cen[0] / np_, cen[1] / np_, cen[2] / np_];
        for (k, r) in pos.iter().enumerate() {
            let i = st0 + k;
            c.s.x[i] = pymod(cx + r[0] - cen[0], w);
            c.s.y[i] = pymod(cy + r[1] - cen[1], hh);
            if d > 0.0 {
                c.s.z[i] = cz + r[2] - cen[2];
            }
        }
        let uids: Vec<i64> = (0..pos.len()).map(|k| c.s.uid[st0 + k]).collect();
        for k in 0..prs.len() - 1 {
            c.bonds.push((uids[2 * k + 1], uids[2 * k + 2]));
        }
        if closed {
            c.bonds.push((uids[uids.len() - 1], uids[0]));
        }
        for ((q, a), &st) in prs.iter().zip(sts.iter()) {
            let p4 = add4(&q.p4, &a.p4);
            let mut pm = [p4[1] / P0_MEV, p4[2] / P0_MEV, p4[3] / P0_MEV];
            if d <= 0.0 {
                pm[2] = 0.0;
            }
            c.pack();
            let idx = [st, st + 1];
            let mut eh = c.hadron_energy([st as i64, st as i64 + 1, -1]);
            eh += c.cross_with(st, st + 2);
            if !(c.set_motion(&idx, p4[0] / E0_MEV - eh, pm[0], pm[1], pm[2]) && vmax_ok(c, st, vmax)) {
                c.bonds.truncate(nb0);
                for i in (st0..c.s.n).rev() {
                    c.remove(i);
                }
                return false;
            }
        }
        true
    }

    pub fn place_meson(&mut self, c: &mut Ctx, fq: i64, fa: i64, vec: i64, p4: &V4, at: Option<[f64; 3]>) {
        let d = c.p.d;
        let mut pv = v3(p4);
        if d <= 0.0 {
            pv[2] = 0.0;
        }
        let pn = norm3(&pv);
        let dd = unit_or_x(&pv);
        let st = c.s.n;
        let col = color(&mut c.np);
        let s0 = sign(&mut c.np);
        for (a, f) in [(0, fq), (1, fa)] {
            c.add(0.0, 0.0, col, a, f, if a == 0 || vec != 0 { s0 } else { -s0 }, 0.0);
        }
        let ii = [st, st + 1];
        let m = c.lk.mes_m[c.species_id(&ii) as usize];
        let mut r = 4.0 + 8.0 * (pn / m).asinh();
        let [mut cx, mut cy, mut cz] = self.ip(c);
        if let Some(a) = at {
            r = 0.0;
            [cx, cy, cz] = a;
        }
        let e = rand_perp(&mut c.np, &dd, d > 0.0);
        let h = 0.5 * c.ground_size(&ii);
        for (k, sgn) in [(0, 1.0), (1, -1.0)] {
            let i = ii[k];
            c.s.x[i] = pymod(cx + r * dd[0] + sgn * h * e[0], c.p.w);
            c.s.y[i] = pymod(cy + r * dd[1] + sgn * h * e[1], c.p.h);
            if d > 0.0 {
                c.s.z[i] = cz + r * dd[2] + sgn * h * e[2];
            }
        }
        let u = proper_u(&pv, m, c.fix.all.get("VMAX_REL"));
        for &i in &ii {
            c.s.vx[i] = u[0];
            c.s.vy[i] = u[1];
            c.s.vz[i] = if d > 0.0 { u[2] } else { 0.0 };
        }
        c.bind(&ii);
    }

    pub fn place_baryon(&mut self, c: &mut Ctx, fs: [i64; 3], anti: bool, t: u8, p4: &V4, at: Option<[f64; 3]>) {
        let d = c.p.d;
        let mut pv = v3(p4);
        if d <= 0.0 {
            pv[2] = 0.0;
        }
        let pn = norm3(&pv);
        let dd = unit_or_x(&pv);
        let st = c.s.n;
        let s0 = sign(&mut c.np);
        let sps: Vec<i64> = crate::weak::tables::Tables::spins_for(&fs, t).iter().map(|v| s0 * v).collect();
        for k in 0..3 {
            c.add(0.0, 0.0, k as i64, anti as i64, fs[k], sps[k], 0.0);
        }
        let ii = [st, st + 1, st + 2];
        let m = c.lk.bar_m[c.species_id(&ii) as usize];
        let mut r = 4.0 + 8.0 * (pn / m).asinh();
        let [mut cx, mut cy, mut cz] = self.ip(c);
        if let Some(a) = at {
            r = 0.0;
            [cx, cy, cz] = a;
        }
        let e1 = rand_perp(&mut c.np, &dd, d > 0.0);
        let e2 = if d > 0.0 { cross(&dd, &e1) } else { dd };
        let rot = 2.0 * PI * c.np.random();
        let rc = c.ground_size(&ii) / 3f64.sqrt();
        for (k, &i) in ii.iter().enumerate() {
            let ang = rot + 2.0 * PI * k as f64 / 3.0;
            let (ca, sa) = (ang.cos(), ang.sin());
            let off = [rc * (ca * e1[0] + sa * e2[0]), rc * (ca * e1[1] + sa * e2[1]), rc * (ca * e1[2] + sa * e2[2])];
            c.s.x[i] = pymod(cx + r * dd[0] + off[0], c.p.w);
            c.s.y[i] = pymod(cy + r * dd[1] + off[1], c.p.h);
            if d > 0.0 {
                c.s.z[i] = cz + r * dd[2] + off[2];
            }
        }
        let u = proper_u(&pv, m, c.fix.all.get("VMAX_REL"));
        for &i in &ii {
            c.s.vx[i] = u[0];
            c.s.vy[i] = u[1];
            c.s.vz[i] = if d > 0.0 { u[2] } else { 0.0 };
        }
        c.bind(&ii);
    }

    pub fn pions3(&mut self, c: &mut Ctx, em: f64) -> bool {
        if c.s.n + 6 > c.p.max_n {
            return false;
        }
        let [cx, cy, cz] = self.ip(c);
        c.pack();
        let d = c.p.d;
        let (mut made, mut masses) = (Vec::new(), Vec::new());
        for (name, off) in [("pi+", 0.0), ("pi-", 1.0), ("pi0", 2.0)] {
            let ang = 2.0 * PI * off / 3.0;
            let st = c.s.n;
            self.spawn(c, name, cx + 9.0 * ang.cos(), cy + 9.0 * ang.sin(), Some(cz), false);
            let ii: Vec<usize> = (st..c.s.n).collect();
            masses.push(c.hadron_energy([ii[0] as i64, ii[1] as i64, -1]) * E0_MEV);
            made.push(ii);
        }
        if py_sum(masses.iter().cloned()) >= em {
            let mut all: Vec<usize> = made.concat();
            all.sort();
            for &i in all.iter().rev() {
                c.remove(i);
            }
            return false;
        }
        let moms = decay_momenta(&mut c.np, em, &masses, d > 0.0);
        for (ii, p) in made.iter().zip(moms.iter()) {
            let mq = c.lk.mes_m[c.species_id(ii) as usize] / MQ_MEV;
            let u = [p[1] / P0_MEV / mq, p[2] / P0_MEV / mq, p[3] / P0_MEV / mq];
            for &i in ii {
                c.s.vx[i] = u[0];
                c.s.vy[i] = u[1];
                c.s.vz[i] = if d > 0.0 { u[2] } else { 0.0 };
            }
        }
        self.flash(c);
        true
    }

    pub fn flash(&self, c: &mut Ctx) {
        let fx = c.fx.n as usize;
        if fx < c.fx.x.len() {
            let [cx, cy, _] = self.ip(c);
            c.fx.x[fx] = cx;
            c.fx.y[fx] = cy;
            c.fx.t[fx] = 0.0;
            c.fx.c[fx] = 0;
            c.fx.k[fx] = c.fix.all.get("FX_ANN") as i64;
            c.fx.n = fx as i64 + 1;
        }
        c.dirty = true;
    }

    // ---- the walls as detector ----
    pub fn detect(&mut self, c: &mut Ctx) {
        let (w, h, d) = (c.p.w, c.p.h, c.p.d);
        let [cx, cy, cz] = self.ip(c);
        let (mx, my, mz) = (w / 2.0 - 15.0, h / 2.0 - 15.0, d / 2.0 - 6.0);
        let outside = |c: &Ctx, x: f64, y: f64, z: f64| -> bool {
            let dx = (pymod(x - cx + w / 2.0, w) - w / 2.0).abs();
            let dy = (pymod(y - cy + h / 2.0, h) - h / 2.0).abs();
            let mut o = dx > mx || dy > my;
            if d > 0.0 {
                o |= c.dz(z - cz).abs() > mz;
            }
            o
        };
        let has_ev = !self.events.is_empty();
        let n = c.s.n;
        if n > 0 {
            let mem: Vec<usize> = (0..n).filter(|&i| c.s.hg[i] >= 0).collect();
            // np.unique(return_index, return_inverse)
            let mut hs: Vec<i64> = mem.iter().map(|&i| c.s.hg[i]).collect();
            hs.sort();
            hs.dedup();
            let mut out_h = Vec::new();
            if !hs.is_empty() {
                let inv: Vec<usize> = mem.iter().map(|&i| hs.binary_search(&c.s.hg[i]).unwrap()).collect();
                let mut first = vec![usize::MAX; hs.len()];
                for (k, &g) in inv.iter().enumerate() {
                    if first[g] == usize::MAX {
                        first[g] = mem[k];
                    }
                }
                let mut cnt = vec![0.0; hs.len()];
                let (mut sx, mut sy, mut sz) = (vec![0.0; hs.len()], vec![0.0; hs.len()], vec![0.0; hs.len()]);
                for (k, &i) in mem.iter().enumerate() {
                    let g = inv[k];
                    let r = first[g];
                    cnt[g] += 1.0;
                    sx[g] += pymod(c.s.x[i] - c.s.x[r] + w / 2.0, w) - w / 2.0;
                    sy[g] += pymod(c.s.y[i] - c.s.y[r] + h / 2.0, h) - h / 2.0;
                    sz[g] += c.dz(c.s.z[i] - c.s.z[r]);
                }
                for g in 0..hs.len() {
                    let r = first[g];
                    let (xm, ym, zm) = (c.s.x[r] + sx[g] / cnt[g], c.s.y[r] + sy[g] / cnt[g], c.s.z[r] + sz[g] / cnt[g]);
                    if outside(c, xm, ym, zm) {
                        out_h.push(hs[g]);
                    }
                }
            }
            if !out_h.is_empty() && !c.bonds.is_empty() {
                let idx: Vec<usize> = (0..n).filter(|&i| out_h.contains(&c.s.hg[i])).collect();
                c.pack();
                let ended = {
                    let env = crate::strong::env::Env { prm: &c.prm, k: c.fix, lk: c.lk };
                    release_bonds(&env, &mut c.s, &idx)
                };
                c.count("kink_end", ended.iter().filter(|&&e| e).count() as i64);
                let keep: Vec<(i64, i64)> = c.bonds.iter().zip(ended.iter()).filter(|(_, &e)| !e).map(|(b, _)| *b).collect();
                c.bonds = keep;
                c.pack();
            }
            let mut groups = Vec::new();
            for &hh in &out_h {
                let g = c.group_of_hg(hh);
                groups.extend(self.finish_breaks(c, g, 200));
            }
            let mut gone = Vec::new();
            for ii in groups {
                let qf3 = c.fix.table("QF3");
                let sgn: Vec<i64> = ii.iter().map(|&i| if c.s.a[i] == 1 { -1 } else { 1 }).collect();
                let q3: i64 = ii.iter().zip(sgn.iter()).map(|(&i, &s)| qf3[c.s.fl[i] as usize] as i64 * s).sum();
                let cnt = |f: i64| -> i64 { ii.iter().zip(sgn.iter()).map(|(&i, &s)| if c.s.fl[i] == f { s } else { 0 }).sum() };
                let add = [q3, sgn.iter().sum(), -cnt(FL_S), cnt(FL_C), -cnt(FL_B)];
                for k in 0..5 {
                    c.carried[k] += add[k];
                }
                if has_ev {
                    let nm = hadron_name(c, &ii);
                    let ev = self.events.back_mut().unwrap();
                    inc(&mut ev.det, &nm, 1);
                    ev.nch += (q3 != 0) as i64;
                    ev.tracks += tracks(&nm, q3 != 0);
                }
                if self.rec_on {
                    let nm = hadron_name(c, &ii);
                    let (ek, px, py, pz) = c.motion_state(&ii);
                    let m = c.species_mass(&ii);
                    let tr = tracks(&nm, q3 != 0);
                    self.rec.push((nm, q3, tr, ek, px, py, pz, m));
                }
                gone.extend(ii);
            }
            gone.sort();
            for &i in gone.iter().rev() {
                c.remove(i);
            }
            if !gone.is_empty() {
                c.dirty = true;
            }
        }
        let m = c.lep.n as usize;
        if m > 0 {
            let o: Vec<usize> = (0..m).filter(|&k| outside(c, c.lep.x[k], c.lep.y[k], c.lep.z[k])).collect();
            if !o.is_empty() {
                let lq = c.fix.table("LEPTON_Q");
                for &k in &o {
                    let kd = c.lep.k[k];
                    c.esc[kd as usize] += 1;
                    if self.rec_on && lq[kd as usize] != 0.0 {
                        let nm = ["e⁻", "e⁺", "", "", "μ⁻", "μ⁺", "", "", "τ⁻", "τ⁺"][kd as usize];
                        let ms = c.lepton_mass(kd);
                        let (px, py, pz) = (ms * c.lep.vx[k], ms * c.lep.vy[k], ms * c.lep.vz[k]);
                        let (mq, pu, e0) = (hepmation_core::units::MQ_MEV, hepmation_core::units::P0_MEV, E0_MEV);
                        let en = ((px * px + py * py + pz * pz) * pu * pu + ms * ms * mq * mq).sqrt();
                        let q3 = if lq[kd as usize] > 0.0 { 3 } else { -3 };
                        self.rec.push((nm.to_string(), q3, tracks(nm, true), en / e0 - ms * mq / e0, px, py, pz, ms * mq / e0));
                    }
                    if has_ev && lq[kd as usize] != 0.0 {
                        let nm = ["e⁻", "e⁺", "", "", "μ⁻", "μ⁺", "", "", "τ⁻", "τ⁺"][kd as usize];
                        let ev = self.events.back_mut().unwrap();
                        inc(&mut ev.det, nm, 1);
                        ev.nch += 1;
                        ev.tracks += tracks(nm, true);
                    }
                }
                remove_leptons(&mut c.lep, &o);
            }
        }
        let m = c.ph.n as usize;
        if m > 0 {
            let keep: Vec<bool> = (0..m).map(|k| !outside(c, c.ph.x[k], c.ph.y[k], c.ph.z[k])).collect();
            let nout = keep.iter().filter(|&&k| !k).count();
            if nout > 0 {
                if has_ev {
                    inc(&mut self.events.back_mut().unwrap().det, "γ", nout as i64);
                }
                if self.rec_on {
                    for k in (0..m).filter(|&k| !keep[k]) {
                        let (px, py, pz) = (c.ph.px[k], c.ph.py[k], c.ph.pz[k]);
                        let en = (px * px + py * py + pz * pz).sqrt() * hepmation_core::units::P0_MEV / E0_MEV;
                        self.rec.push(("γ".to_string(), 0, 0.0, en, px, py, pz, 0.0));
                    }
                }
                let mut w_ = 0;
                for k in 0..m {
                    if keep[k] {
                        c.ph.x[w_] = c.ph.x[k];
                        c.ph.y[w_] = c.ph.y[k];
                        c.ph.z[w_] = c.ph.z[k];
                        c.ph.px[w_] = c.ph.px[k];
                        c.ph.py[w_] = c.ph.py[k];
                        c.ph.pz[w_] = c.ph.pz[k];
                        c.ph.t[w_] = c.ph.t[k];
                        w_ += 1;
                    }
                }
                c.ph.n = w_ as i64;
            }
        }
    }

    /// finish_breaks: a hadron leaving through the walls finishes breaking.
    pub fn finish_breaks(&mut self, c: &mut Ctx, g: Vec<usize>, mut limit: i64) -> Vec<Vec<usize>> {
        let (w_, h_) = (c.p.w, c.p.h);
        let flav = c.p.flavor > 0.5;
        let exc_fin = c.fix.all.get("EXC_FIN");
        let p_qq_s = c.fix.all.get("P_QQ_S");
        let mq_e0 = hepmation_core::units::MQ_E0;
        let mut work = vec![g];
        let mut done = Vec::new();
        while let Some(g) = work.pop() {
            if !(g.len() == 2 || g.len() == 3) || limit <= 0 || c.s.n + 4 > c.p.max_n.min(c.s.x.len()) {
                done.push(g);
                continue;
            }
            c.pack();
            if g.iter().any(|&i| c.env().bond_of(i as i64) >= 0) {
                done.push(g);
                continue;
            }
            let m3 = members(&g);
            let mut fin = false;
            if !can_stretch(&c.env(), &c.s, &g) {
                let eh = c.hadron_energy(m3);
                let (ek, px, py, pz) = c.motion_state(&g);
                let pc = mq_e0 / C_LIGHT;
                let mm = ((eh + ek) * (eh + ek) - pc * pc * (px * px + py * py + pz * pz)).max(0.0).sqrt();
                if mm - c.species_mass(&g) < exc_fin / E0_MEV {
                    done.push(g);
                    continue;
                }
                fin = true;
            }
            let w = c.s.n;
            limit -= 1;
            let (ok, nnew);
            let hc = c.hc;
            if g.len() == 2 {
                let dq = c.np.random() < p_qq_s;
                nnew = if dq { 4 } else { 2 };
                let env = crate::strong::env::Env { prm: &c.prm, k: c.fix, lk: c.lk };
                ok = split_meson(&env, &mut c.s, &mut c.nb, g[0], g[1], w, fin, dq, hc);
            } else {
                let xs: Vec<[f64; 3]> = g.iter().map(|&i| [c.s.x[i], c.s.y[i], c.s.z[i]]).collect();
                let mut dv: Vec<[f64; 3]> = xs
                    .iter()
                    .map(|x| {
                        [pymod(x[0] - xs[0][0] + w_ / 2.0, w_) - w_ / 2.0, pymod(x[1] - xs[0][1] + h_ / 2.0, h_) - h_ / 2.0,
                         c.dz(x[2] - xs[0][2])]
                    })
                    .collect();
                let mean: Vec<f64> = (0..3).map(|j| (dv[0][j] + dv[1][j] + dv[2][j]) / 3.0).collect();
                for v in dv.iter_mut() {
                    for j in 0..3 {
                        v[j] -= mean[j];
                    }
                }
                let d2: Vec<f64> = dv.iter().map(|v| v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).collect();
                let mut k = 0;
                for j in 1..3 {
                    if d2[j] > d2[k] {
                        k = j;
                    }
                }
                let ex = g[k];
                let os: Vec<usize> = g.iter().cloned().filter(|&i| i != ex).collect();
                nnew = 2;
                let env = crate::strong::env::Env { prm: &c.prm, k: c.fix, lk: c.lk };
                ok = split_leg(&env, &mut c.s, &mut c.nb, ex, os[0], os[1], w, fin, flav, hc);
            }
            if !ok {
                done.push(g);
                continue;
            }
            for i in w..w + nnew {
                c.s.uid[i] = c.uidc;
                c.uidc += 1;
                c.s.age[i] = 0.0;
            }
            c.hc += 2;
            c.s.n = w + nnew;
            c.count("pair", 1);
            c.count("wall_break", 1);
            let hs: Vec<i64> = g.iter().cloned().chain(w..w + nnew).map(|i| c.s.hg[i]).collect();
            for hh in py_int_set(&hs) {
                work.push(c.group_of_hg(hh));
            }
        }
        done
    }
}

fn vmax_ok(c: &Ctx, st: usize, vmax: f64) -> bool {
    let mut m = 0.0f64;
    for v in [&c.s.vx, &c.s.vy, &c.s.vz] {
        for k in 0..2 {
            m = m.max(v[st + k].abs());
        }
    }
    m < vmax
}

/// np.minimum(np.abs(pv / P0 / (M / MQ)), VMAX) * np.sign(pv)
fn proper_u(pv: &[f64; 3], m: f64, vmax: f64) -> [f64; 3] {
    let f = |x: f64| {
        let s = if x > 0.0 {
            1.0
        } else if x < 0.0 {
            -1.0
        } else {
            0.0
        };
        (x / P0_MEV / (m / MQ_MEV)).abs().min(vmax) * s
    };
    [f(pv[0]), f(pv[1]), f(pv[2])]
}

/// Sim.hadron_name
pub fn hadron_name(c: &Ctx, ii: &[usize]) -> String {
    let k = c.species_id(ii);
    if k < 0 {
        return "?".into();
    }
    let sp = crate::collider::col::species();
    if ii.len() == 2 {
        // a meson level made as one (weak::levels) goes by its own name
        if let Some(d) = c.dec.as_ref() {
            let key = c.s.uid[ii[0]].min(c.s.uid[ii[1]]);
            if let Some(&lv) = d.t.tags.get(&key) {
                return crate::weak::levels::LEVELS[lv].name.to_string();
            }
        }
        return sp.mesons[k as usize].name.clone();
    }
    let nm = &sp.baryons[k as usize].name;
    if c.s.a[ii[0]] == 1 {
        anti_name(nm)
    } else {
        nm.clone()
    }
}

pub fn species() -> &'static hepmation_core::species::Species {
    static S: std::sync::OnceLock<hepmation_core::species::Species> = std::sync::OnceLock::new();
    S.get_or_init(hepmation_core::species::Species::builtin)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_order() {
        assert_eq!(py_int_set(&[3, 1, 2]), vec![1, 2, 3]);
        assert_eq!(py_int_set(&[9, 1]), vec![9, 1]);
        assert_eq!(py_int_set(&[16, 8, 0]), vec![16, 8, 0]);
        assert_eq!(anti_name("Σ⁺"), "Σ̄⁻");
        assert_eq!(fmt_thousands(1234567.0), "1,234,567");
        assert_eq!(tracks("π⁻", true), 1.0);
    }
}

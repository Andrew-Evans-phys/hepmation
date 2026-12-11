//! Hard QCD 2 → 2 scattering in pp collisions (jets).
//!
//! Leading-order matrix elements for every parton pair (q q', q q, q q̄,
//! q q̄ → g g, g g → q q̄, q g, g g) over the collider's parton densities
//! (hard.rs), with one-loop running αs at the scale p⊥. Each event picks a
//! leading-color flow with the weights of the color-ordered amplitudes, so
//! every outgoing parton knows which beam remnant or other parton its string
//! ends on. The collider then puts the outgoing quarks, antiquarks and gluons
//! (a gluon is a string kink: a q̄ q pair bonded at one point) into the sim
//! together with the remnants, and the sim's strings break into the jets.

use super::hard::{pid, Parton, E_LEFT, X_MAX};
use super::V4;
use crate::strong::numba_rng::NumbaRng;
use crate::weak::tables::{FL_B, FL_C, FL_D, FL_S, FL_U};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Arc, Mutex, OnceLock};

/// GeV⁻² to nb
const GEV2_NB: f64 = 389379.0;
/// Quark flavors in the beams and in g g → q q̄, q q̄ → q' q̄'
const FLS: [i64; 5] = [FL_U, FL_D, FL_S, FL_C, FL_B];
/// Phase-space points per (√s, p⊥ min) table
const N_PTS: usize = 120_000;

/// The collider's αs (pdf.rs: one loop, αs(M_Z) = 0.118, flavor thresholds)
pub fn alpha_s(q2: f64) -> f64 {
    crate::pdf::alpha_s(q2)
}

/// A color tag pair (color, anticolor) for each of the four partons
/// (1, 2 incoming; 3, 4 outgoing), Pythia's convention: an incoming color
/// leaves as an outgoing color or meets the same incoming anticolor.
pub type Flow = [(u8, u8); 4];

/// One 2 → 2 subprocess at a phase-space point: partons, weight, color flows.
#[derive(Clone, Copy, Debug)]
pub struct Chan {
    pub p: [Parton; 4],
    pub w: f64,
}

/// A sampled jet event.
#[derive(Clone, Debug)]
pub struct Jet {
    /// incoming 1 (beam +x), incoming 2 (beam −x), outgoing 3, 4
    pub p: [Parton; 4],
    pub x1: f64,
    pub x2: f64,
    pub pt: f64,
    /// outgoing 4-momenta (MeV, lab = pp center of mass)
    pub k3: V4,
    pub k4: V4,
    pub flow: Flow,
    /// σ(p⊥ > p⊥min) in nb
    pub sigma: f64,
}

fn q(f: i64) -> Parton {
    Parton::Q(f)
}
fn a(f: i64) -> Parton {
    Parton::A(f)
}
const G: Parton = Parton::G;

fn is_q(p: Parton) -> bool {
    matches!(p, Parton::Q(_))
}
fn is_a(p: Parton) -> bool {
    matches!(p, Parton::A(_))
}

/// x f(x, Q²) of every parton of `partons()` from one look-up of all flavors
fn pdfs(pd: &crate::pdf::Pdf, ps: &[Parton], x: f64, q2: f64) -> Vec<f64> {
    let all = pd.xfx_all(x, q2);
    ps.iter().map(|&p| crate::pdf::grid::slot(pid(p)).map_or(0.0, |k| all[k])).collect()
}

/// Spin- and color-averaged |M|²/g⁴ of the subprocesses (Ellis, Stirling,
/// Webber table 7.1), identical-particle factors 1/2 included, for the
/// incoming pair (p1, p2). Appends (outgoing 3, outgoing 4, weight).
fn me(p1: Parton, p2: Parton, s: f64, t: f64, u: f64, out: &mut Vec<(Parton, Parton, f64)>) {
    let (s2, t2, u2) = (s * s, t * t, u * u);
    match (p1, p2) {
        (Parton::G, Parton::G) => {
            out.push((G, G, 0.5 * 4.5 * (3.0 - t * u / s2 - s * u / t2 - s * t / u2)));
            let m = (t2 + u2) / (6.0 * t * u) - 3.0 / 8.0 * (t2 + u2) / s2;
            for f in FLS {
                out.push((q(f), a(f), m));
            }
        }
        (Parton::G, x) => {
            // g q → g q: the q g result with t ↔ t (swapping both pairs keeps t)
            out.push((G, x, -4.0 / 9.0 * (s2 + u2) / (s * u) + (u2 + s2) / t2));
        }
        (x, Parton::G) => {
            out.push((x, G, -4.0 / 9.0 * (s2 + u2) / (s * u) + (u2 + s2) / t2));
        }
        (x, y) if (is_q(x) && is_q(y)) || (is_a(x) && is_a(y)) => {
            if x == y {
                let m = 4.0 / 9.0 * ((s2 + u2) / t2 + (s2 + t2) / u2) - 8.0 / 27.0 * s2 / (u * t);
                out.push((x, y, 0.5 * m));
            } else {
                out.push((x, y, 4.0 / 9.0 * (s2 + u2) / t2));
            }
        }
        (x, y) => {
            // a quark and an antiquark
            if x.flavor() == y.flavor() {
                let same = 4.0 / 9.0 * ((s2 + u2) / t2 + (t2 + u2) / s2) - 8.0 / 27.0 * u2 / (s * t);
                out.push((x, y, same));
                let new = 4.0 / 9.0 * (t2 + u2) / s2;
                for f in FLS {
                    if f != x.flavor() {
                        let (o3, o4) = if is_q(x) { (q(f), a(f)) } else { (a(f), q(f)) };
                        out.push((o3, o4, new));
                    }
                }
                out.push((G, G, 0.5 * (32.0 / 27.0 * (t2 + u2) / (t * u) - 8.0 / 3.0 * (t2 + u2) / s2)));
            } else {
                out.push((x, y, 4.0 / 9.0 * (s2 + u2) / t2));
            }
        }
    }
}

fn partons() -> Vec<Parton> {
    let mut v = vec![G];
    for f in FLS {
        v.push(q(f));
        v.push(a(f));
    }
    v
}

/// x1, x2, ŝ, t̂, û of a point (p⊥², y3, y4) at √s (GeV)
fn kin(rs: f64, pt2: f64, y3: f64, y4: f64) -> (f64, f64, f64, f64, f64) {
    let pt = pt2.sqrt();
    let x1 = pt / rs * (y3.exp() + y4.exp());
    let x2 = pt / rs * ((-y3).exp() + (-y4).exp());
    let t = -pt2 * (1.0 + (y4 - y3).exp());
    let u = -pt2 * (1.0 + (y3 - y4).exp());
    (x1, x2, x1 * x2 * rs * rs, t, u)
}

/// All channels at a point, with weights x1 f1 x2 f2 dσ̂/dt̂ (nb GeV⁻²).
pub fn channels(rs: f64, pt2: f64, y3: f64, y4: f64) -> Vec<Chan> {
    channels_reg(rs, pt2, y3, y4, 0.0)
}

/// channels with the multiparton-interaction regularization at p⊥0:
/// dσ/dp⊥² × (p⊥²/(p⊥² + p⊥0²))² and αs at p⊥² + p⊥0² (Sjöstrand and van Zijl).
pub fn channels_reg(rs: f64, pt2: f64, y3: f64, y4: f64, pt0: f64) -> Vec<Chan> {
    let (x1, x2, s, t, u) = kin(rs, pt2, y3, y4);
    let mut out = Vec::new();
    if x1.max(x2) > X_MAX || rs / 2.0 * (1.0 - x1.max(x2)) < E_LEFT {
        return out;
    }
    let p02 = pt0 * pt0;
    let damp = (pt2 / (pt2 + p02)).powi(2);
    let pre = PI * alpha_s(pt2 + p02).powi(2) / (s * s) * GEV2_NB * damp;
    let ps = partons();
    // factorization scale p⊥ (the densities freeze below their lowest Q)
    let pd = crate::pdf::active();
    let f1 = pdfs(&pd, &ps, x1, pt2);
    let f2 = pdfs(&pd, &ps, x2, pt2);
    let mut m = Vec::new();
    for (i, &p1) in ps.iter().enumerate() {
        for (j, &p2) in ps.iter().enumerate() {
            let l = f1[i] * f2[j];
            if l <= 0.0 {
                continue;
            }
            m.clear();
            me(p1, p2, s, t, u, &mut m);
            for &(p3, p4, w) in &m {
                if w > 0.0 {
                    out.push(Chan { p: [p1, p2, p3, p4], w: l * w * pre });
                }
            }
        }
    }
    out
}

/// The phase-space table of one (√s, p⊥ min): points drawn from a 1/p⊥⁴
/// shape and flat rapidities, with their weights; σ is their mean.
pub struct Table {
    pt0: f64,
    pts: Vec<[f64; 3]>,
    cum: Vec<f64>,
    pub sigma: f64,
}

fn build(rs: f64, ptmin: f64, pt0: f64) -> Table {
    // a private generator: the table must not depend on the sim's RNG state
    let mut st: u64 = 0x9E3779B97F4A7C15 ^ ((rs * 1e3) as u64) ^ (((ptmin * 1e3) as u64) << 20) ^ (((pt0 * 1e3) as u64) << 40);
    let mut rnd = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        (st >> 11) as f64 / (1u64 << 53) as f64
    };
    let p02 = pt0 * pt0;
    let ymax = (rs / ptmin.max(0.3)).ln();
    let (mut pts, mut cum) = (Vec::with_capacity(N_PTS), Vec::with_capacity(N_PTS));
    let mut tot = 0.0;
    for _ in 0..N_PTS {
        let r = rnd().max(1e-12);
        // proposal in p⊥²: p⊥min²/p⊥⁴ above p⊥min, or p⊥0²/(p⊥² + p⊥0²)² from 0
        let (pt2, dens) = if pt0 > 0.0 {
            let q = (p02 * r / (1.0 - r).max(1e-12)).max(1e-6);
            (q, p02 / ((q + p02) * (q + p02)))
        } else {
            let q = ptmin * ptmin / r;
            (q, ptmin * ptmin / (q * q))
        };
        let y3 = (2.0 * rnd() - 1.0) * ymax;
        let y4 = (2.0 * rnd() - 1.0) * ymax;
        let w: f64 = if pt2 >= ptmin * ptmin { channels_reg(rs, pt2, y3, y4, pt0).iter().map(|c| c.w).sum() } else { 0.0 };
        // and 1/(2 ymax) in each rapidity
        let w = w / dens * 4.0 * ymax * ymax;
        tot += w;
        pts.push([pt2, y3, y4]);
        cum.push(tot);
    }
    Table { pt0, pts, cum, sigma: tot / N_PTS as f64 }
}

/// Built tables by key. Each entry is filled once: a caller that asks while
/// another thread (the warm-up) is building it waits for that table instead
/// of building it again.
static CACHE: OnceLock<Mutex<HashMap<(i64, i64, u64), Arc<OnceLock<Arc<Table>>>>>> = OnceLock::new();


pub fn table(rs: f64, ptmin: f64) -> Arc<Table> {
    table_reg(rs, ptmin, 0.0)
}

/// The table for √s, p⊥ min and the regularization p⊥0 (0: none), cached.
pub fn table_reg(rs: f64, ptmin: f64, pt0: f64) -> Arc<Table> {
    let key = ((rs * 1e3).round() as i64, (ptmin * 1e3).round() as i64 + ((pt0 * 1e3).round() as i64) * 1_000_000_000,
               crate::pdf::generation());
    let c = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let cell = {
        let mut g = c.lock().unwrap();
        if g.len() > 8 && !g.contains_key(&key) {
            g.clear();
        }
        g.entry(key).or_default().clone()
    };
    cell.get_or_init(|| Arc::new(build(rs, ptmin, pt0))).clone()
}

/// σ(p⊥ > p⊥min) if its table is built already (for displays, which must
/// not wait for a new table).
pub fn sigma_cached(rs: f64, ptmin: f64) -> Option<f64> {
    if rs <= 2.0 * ptmin + 2.0 * E_LEFT {
        return Some(0.0);
    }
    let key = ((rs * 1e3).round() as i64, (ptmin * 1e3).round() as i64, crate::pdf::generation());
    CACHE.get().and_then(|c| c.lock().unwrap().get(&key).and_then(|t| t.get().map(|t| t.sigma)))
}

/// σ(p⊥ > p⊥min) of QCD 2 → 2 (nb).
pub fn sigma(rs: f64, ptmin: f64) -> f64 {
    if rs <= 2.0 * ptmin + 2.0 * E_LEFT {
        return 0.0;
    }
    table(rs, ptmin).sigma
}

fn pick(np: &mut NumbaRng, w: &[f64]) -> usize {
    let tot: f64 = w.iter().sum();
    let r = np.random() * tot;
    let mut acc = 0.0;
    for (k, &v) in w.iter().enumerate() {
        acc += v;
        if r < acc {
            return k;
        }
    }
    w.len() - 1
}

/// The leading-color flow of a channel, drawn with the weights of its
/// color-ordered pieces (Pythia's SigmaQCD choices). Written for the
/// canonical orders (quark before gluon, quark lines before antiquark ones)
/// and mapped to the others by relabeling and charge conjugation.
fn flow(np: &mut NumbaRng, p: [Parton; 4], s: f64, t: f64, u: f64) -> Flow {
    // charge conjugation: an event with antiquarks first is the mirror image
    let conj = |f: Flow| -> Flow { [(f[0].1, f[0].0), (f[1].1, f[1].0), (f[2].1, f[2].0), (f[3].1, f[3].0)] };
    let swap12 = |f: Flow| -> Flow { [f[1], f[0], f[3], f[2]] };
    let (s2, t2, u2) = (s * s, t * t, u * u);
    match (p[0], p[1]) {
        (Parton::G, Parton::G) => {
            if p[2] == G {
                let ts = 9.0 / 4.0 * (t2 / s2 + 2.0 * t / s + 3.0 + 2.0 * s / t + s2 / t2);
                let us = 9.0 / 4.0 * (u2 / s2 + 2.0 * u / s + 3.0 + 2.0 * s / u + s2 / u2);
                let tu = 9.0 / 4.0 * (t2 / u2 + 2.0 * t / u + 3.0 + 2.0 * u / t + u2 / t2);
                match pick(np, &[ts.max(0.0), us.max(0.0), tu.max(0.0)]) {
                    0 => [(1, 2), (2, 3), (1, 4), (4, 3)],
                    1 => [(1, 2), (3, 1), (3, 4), (4, 2)],
                    _ => [(1, 2), (3, 4), (1, 4), (3, 2)],
                }
            } else {
                // g g → q q̄ (p3 the quark)
                let f = if pick(np, &[(u / t).max(0.0), (t / u).max(0.0)]) == 0 {
                    [(1, 2), (3, 1), (3, 0), (0, 2)]
                } else {
                    [(1, 2), (2, 3), (1, 0), (0, 3)]
                };
                if is_a(p[2]) {
                    // q̄ first: relabel outgoing (t ↔ u was drawn already in the kinematics)
                    [f[0], f[1], f[3], f[2]]
                } else {
                    f
                }
            }
        }
        (Parton::G, _) => {
            // g q → g q is q g → q g with both pairs swapped
            swap12(flow(np, [p[1], p[0], p[3], p[2]], s, t, u))
        }
        (x, Parton::G) => {
            let ts = (u2 / t2 - 4.0 / 9.0 * u / s).max(0.0);
            let tu = (s2 / t2 - 4.0 / 9.0 * s / u).max(0.0);
            let f = if pick(np, &[ts, tu]) == 0 { [(1, 0), (2, 1), (3, 0), (2, 3)] } else { [(1, 0), (2, 3), (2, 0), (1, 3)] };
            if is_a(x) {
                conj(f)
            } else {
                f
            }
        }
        (x, y) if is_a(x) && is_a(y) => conj(flow(np, [conjp(p[0]), conjp(p[1]), conjp(p[2]), conjp(p[3])], s, t, u)),
        (x, y) if is_q(x) && is_q(y) => {
            if x == y && pick(np, &[(s2 + u2) / t2, (s2 + t2) / u2]) == 1 {
                [(1, 0), (2, 0), (1, 0), (2, 0)]
            } else {
                [(1, 0), (2, 0), (2, 0), (1, 0)]
            }
        }
        (x, _) if is_a(x) => {
            // q̄ q: mirror of q q̄ with the beams swapped
            swap12(flow(np, [p[1], p[0], p[3], p[2]], s, t, u))
        }
        (x, y) => {
            // q q̄
            let sch: Flow = [(1, 0), (0, 2), (1, 0), (0, 2)];
            let tch: Flow = [(1, 0), (0, 1), (2, 0), (0, 2)];
            if p[2] == G {
                if pick(np, &[(u / t).max(0.0), (t / u).max(0.0)]) == 0 {
                    [(1, 0), (0, 2), (1, 3), (3, 2)]
                } else {
                    [(1, 0), (0, 2), (3, 2), (1, 3)]
                }
            } else if x.flavor() != y.flavor() {
                tch
            } else if p[2].flavor() != x.flavor() {
                sch
            } else if pick(np, &[(t2 + u2) / s2, (s2 + u2) / t2]) == 0 {
                sch
            } else {
                tch
            }
        }
    }
}

fn conjp(p: Parton) -> Parton {
    match p {
        Parton::Q(f) => Parton::A(f),
        Parton::A(f) => Parton::Q(f),
        Parton::G => Parton::G,
    }
}

/// Draw a jet event at √s (GeV) with p⊥ > p⊥min (GeV). `three_d`: azimuth
/// free, otherwise the jets lie in the x-y plane (the screen). The physics
/// does not depend on the azimuth, so putting the jets in the screen plane
/// is a choice of viewing angle about the beam.
pub fn sample(np: &mut NumbaRng, rs: f64, ptmin: f64, three_d: bool) -> Option<Jet> {
    if rs <= 2.0 * ptmin + 2.0 * E_LEFT {
        return None;
    }
    sample_from(np, &table(rs, ptmin), rs, three_d)
}

/// Draw a scatter from a table (jets or multiparton interactions).
pub fn sample_from(np: &mut NumbaRng, tb: &Table, rs: f64, three_d: bool) -> Option<Jet> {
    let r = np.random() * tb.cum[tb.cum.len() - 1];
    let k = tb.cum.partition_point(|&c| c <= r).min(tb.pts.len() - 1);
    let [pt2, y3, y4] = tb.pts[k];
    let ch = channels_reg(rs, pt2, y3, y4, tb.pt0);
    if ch.is_empty() {
        return None;
    }
    let w: Vec<f64> = ch.iter().map(|c| c.w).collect();
    let c = ch[pick(np, &w)];
    let (x1, x2, s, t, u) = kin(rs, pt2, y3, y4);
    let fl = flow(np, c.p, s, t, u);
    let pt = pt2.sqrt();
    let phi = if three_d { 2.0 * PI * np.random() } else if np.random() < 0.5 { 0.0 } else { PI };
    let (cp, sp) = (phi.cos(), if three_d { phi.sin() } else { 0.0 });
    let m = pt * 1000.0;
    let k3 = [m * y3.cosh(), m * y3.sinh(), m * cp, m * sp];
    let k4 = [m * y4.cosh(), m * y4.sinh(), -m * cp, -m * sp];
    Some(Jet { p: c.p, x1, x2, pt, k3, k4, flow: fl, sigma: tb.sigma })
}


// ---- the event in the sim ----

use super::col::{Collider, FL_TXT, HOLD, R0};
use super::ctx::{members, Ctx};
use super::hard::is_valence;
use super::{color, fmt_g, sign};
use crate::pymath::pymod;
use hepmation_core::units::{E0_MEV, MQ_MEV, P0_MEV};

/// A sim particle of the event: one there already (uid) or a new one.
#[derive(Clone, Copy, Debug)]
enum Who {
    Old(i64),
    New(usize),
}

/// A new particle: flavor, anti, position, momentum (MeV).
struct NewQ {
    fl: i64,
    anti: i64,
    at: [f64; 3],
}

/// A string end: color (true, a quark) or anticolor (an antiquark or a
/// diquark), its tag, and its particles with their momenta.
struct EndS {
    tri: bool,
    tag: u8,
    parts: Vec<(Who, V4)>,
}

fn light(np: &mut NumbaRng) -> i64 {
    if np.random() < 0.5 {
        FL_U
    } else {
        FL_D
    }
}

fn ptxt(p: Parton) -> String {
    match p {
        Parton::Q(f) => FL_TXT[f as usize].to_string(),
        Parton::A(f) => format!("{}̄", FL_TXT[f as usize]),
        Parton::G => "g".to_string(),
    }
}

fn m4(p: &V4) -> f64 {
    (p[0] * p[0] - p[1] * p[1] - p[2] * p[2] - p[3] * p[3]).max(0.0).sqrt()
}

impl Collider {
    /// A hard QCD 2 → 2 scattering of protons a and b at √s = e (GeV), p⊥ >
    /// ptmin. The struck partons leave their remnants; the outgoing quarks,
    /// antiquarks and gluon kinks join the remnants in strings as the color
    /// flow says. Returns the event text, or None (nothing changed).
    pub fn jet_pp(&mut self, c: &mut Ctx, a: &[usize], b: &[usize], e: f64, ptmin: f64) -> Option<String> {
        let td = c.p.d > 0.0;
        if a.len() != 3 || b.len() != 3 || c.s.n + 14 > c.p.max_n {
            return None;
        }
        let (_, pxa, ..) = c.motion_state(a);
        let (a, b) = if pxa >= 0.0 { (a, b) } else { (b, a) };
        // jetPlane: turn the event about the beam so the jets lie in the screen plane
        let j = sample(&mut c.np, e, ptmin, td && c.p.jet_plane < 0.5)?;
        let ip = self.ip(c);
        let eb = e / 2.0 * 1000.0;
        let mut news: Vec<NewQ> = Vec::new();
        let mut ends: Vec<EndS> = Vec::new();
        let mut gone: Vec<i64> = Vec::new();
        // intact protons (a sea parton was struck): uids and momentum
        let mut intact: Vec<(Vec<i64>, V4)> = Vec::new();
        let mut bonds: Vec<(usize, usize)> = Vec::new();
        let center = |c: &Ctx, ii: &[usize]| -> [f64; 3] {
            let k = ii[0];
            [c.s.x[k], c.s.y[k], c.s.z[k]]
        };
        for (k, (ii, x)) in [(a, j.x1), (b, j.x2)].into_iter().enumerate() {
            let sg = if k == 0 { 1.0 } else { -1.0 };
            let pr = (1.0 - x) * eb;
            let rem: V4 = [pr, sg * pr, 0.0, 0.0];
            let (cin, ain) = j.flow[k];
            let uid: Vec<i64> = ii.iter().map(|&i| c.s.uid[i]).collect();
            let p = j.p[k];
            let val = match p {
                Parton::Q(f) if is_valence(&mut c.np, p, x, j.pt * j.pt) => ii.iter().position(|&i| c.s.fl[i] == f && c.s.a[i] == 0),
                _ => None,
            };
            let z = c.np.beta(1.0, 3.0).clamp(0.02, 0.5);
            let at = center(c, ii);
            match (p, val) {
                (Parton::Q(_), Some(ks)) => {
                    gone.push(uid[ks]);
                    let dq: Vec<(Who, V4)> = (0..3).filter(|&m| m != ks).map(|m| (Who::Old(uid[m]), mul(&rem, 0.5))).collect();
                    ends.push(EndS { tri: false, tag: cin, parts: dq });
                }
                (Parton::G, _) => {
                    let kr = (c.np.random() * 3.0) as usize % 3;
                    ends.push(EndS { tri: true, tag: ain, parts: vec![(Who::Old(uid[kr]), mul(&rem, z))] });
                    let dq: Vec<(Who, V4)> =
                        (0..3).filter(|&m| m != kr).map(|m| (Who::Old(uid[m]), mul(&rem, (1.0 - z) / 2.0))).collect();
                    ends.push(EndS { tri: false, tag: cin, parts: dq });
                }
                (Parton::Q(f), None) | (Parton::A(f), _) => {
                    // a sea parton: its partner stays behind next to the proton
                    let tri = matches!(p, Parton::A(_));
                    news.push(NewQ { fl: f, anti: if tri { 0 } else { 1 }, at: [at[0] - sg * 2.0, at[1], at[2]] });
                    ends.push(EndS { tri, tag: if tri { ain } else { cin }, parts: vec![(Who::New(news.len() - 1), mul(&rem, z))] });
                    intact.push((uid, mul(&rem, 1.0 - z)));
                }
            }
        }
        for (k, kv) in [(2usize, j.k3), (3usize, j.k4)] {
            let (col, acol) = j.flow[k];
            let n = norm3(&kv[1..]).max(1e-9);
            let dir = [kv[1] / n, kv[2] / n, kv[3] / n];
            let at = [ip[0] + R0 / 2.0 * dir[0], ip[1] + R0 / 2.0 * dir[1], ip[2] + if td { R0 / 2.0 * dir[2] } else { 0.0 }];
            match j.p[k] {
                Parton::Q(f) => {
                    news.push(NewQ { fl: f, anti: 0, at });
                    ends.push(EndS { tri: true, tag: col, parts: vec![(Who::New(news.len() - 1), kv)] });
                }
                Parton::A(f) => {
                    news.push(NewQ { fl: f, anti: 1, at });
                    ends.push(EndS { tri: false, tag: acol, parts: vec![(Who::New(news.len() - 1), kv)] });
                }
                Parton::G => {
                    // a kink: the q̄ half ends one string, the q half starts the next
                    let f = light(&mut c.np);
                    let h = mul(&kv, 0.5);
                    news.push(NewQ { fl: f, anti: 0, at });
                    news.push(NewQ { fl: f, anti: 1, at });
                    let (nq, na) = (news.len() - 2, news.len() - 1);
                    ends.push(EndS { tri: true, tag: col, parts: vec![(Who::New(nq), h)] });
                    ends.push(EndS { tri: false, tag: acol, parts: vec![(Who::New(na), h)] });
                    bonds.push((na, nq));
                }
            }
        }
        // fixed target: built in the center of mass, boosted into the box
        if let Some(bc) = self.cm_beta(c) {
            for x in ends.iter_mut() {
                for pt in x.parts.iter_mut() {
                    pt.1 = crate::weak::exec::boost4(&pt.1, &bc);
                }
            }
            for x in intact.iter_mut() {
                x.1 = crate::weak::exec::boost4(&x.1, &bc);
            }
        }
        // strings: the color end and the anticolor end of each tag
        let mut groups: Vec<Vec<(Who, V4)>> = Vec::new();
        for tag in 1..=8u8 {
            let tr: Vec<&EndS> = ends.iter().filter(|x| x.tri && x.tag == tag).collect();
            let an: Vec<&EndS> = ends.iter().filter(|x| !x.tri && x.tag == tag).collect();
            match (tr.len(), an.len()) {
                (0, 0) => continue,
                (1, 1) => {}
                _ => return None,
            }
            let mut g = tr[0].parts.clone();
            g.extend(an[0].parts.iter().cloned());
            let p = g.iter().fold([0.0; 4], |acc, x| add(&acc, &x.1));
            // too light to be a hadron of the sim: give up (nothing changed yet)
            if m4(&p) < if g.len() == 3 { 1300.0 } else { 800.0 } {
                return None;
            }
            groups.push(g);
        }
        if groups.is_empty() {
            return None;
        }
        let e0 = event_energy(c, &[a.to_vec(), b.to_vec()]);
        // apply: drop the struck valence quarks, add the new particles
        for &ug in &gone {
            if let Some(i) = (0..c.s.n).find(|&i| c.s.uid[i] == ug) {
                c.remove(i);
            }
        }
        let mut new_uid = Vec::with_capacity(news.len());
        let (w, hh) = (c.p.w, c.p.h);
        for nq in &news {
            let s0 = sign(&mut c.np);
            if !c.add(pymod(nq.at[0], w), pymod(nq.at[1], hh), 0, nq.anti, nq.fl, s0, if td { nq.at[2] } else { 0.0 }) {
                return None;
            }
            new_uid.push(c.s.uid[c.s.n - 1]);
        }
        let idx_of = |c: &Ctx, wh: Who| -> usize {
            let u = match wh {
                Who::Old(u) => u,
                Who::New(k) => new_uid[k],
            };
            (0..c.s.n).find(|&i| c.s.uid[i] == u).expect("event particle")
        };
        let vmax = c.fix.all.get("VMAX_REL");
        let mut all_groups: Vec<Vec<usize>> = Vec::new();
        let mut targets: Vec<(Vec<i64>, V4)> = Vec::new();
        for g in &groups {
            let ii: Vec<usize> = g.iter().map(|x| idx_of(c, x.0)).collect();
            for (k, &i) in ii.iter().enumerate() {
                let p = g[k].1;
                c.s.vx[i] = (p[1] / P0_MEV).clamp(-vmax, vmax);
                c.s.vy[i] = (p[2] / P0_MEV).clamp(-vmax, vmax);
                c.s.vz[i] = if td { (p[3] / P0_MEV).clamp(-vmax, vmax) } else { 0.0 };
            }
            // colors and spins: a meson is k k̄, a baryon three colors
            let q: Vec<usize> = ii.iter().cloned().filter(|&i| c.s.a[i] == 0).collect();
            if ii.len() == 3 {
                let lone = ii[0];
                let (d0, d1) = (ii[1], ii[2]);
                c.s.c[lone] = 3 - c.s.c[d0] - c.s.c[d1];
                if matches!(g[0].0, Who::New(_)) && c.s.sp[d0] == c.s.sp[d1] {
                    c.s.sp[lone] = -c.s.sp[d0];
                }
            } else {
                let qi = q[0];
                let ai = if ii[0] == qi { ii[1] } else { ii[0] };
                if matches!(g[if ii[0] == qi { 0 } else { 1 }].0, Who::New(_)) {
                    c.s.c[qi] = color(&mut c.np);
                }
                c.s.c[ai] = c.s.c[qi];
                c.s.sp[ai] = -c.s.sp[qi];
            }
            c.bind(&ii);
            let uids: Vec<i64> = ii.iter().map(|&i| c.s.uid[i]).collect();
            targets.push((uids, g.iter().fold([0.0; 4], |acc, x| add(&acc, &x.1))));
        }
        for (uids, p) in &intact {
            let ii: Vec<usize> = uids.iter().map(|&u| idx_of(c, Who::Old(u))).collect();
            let m = c.lk.bar_m[c.species_id(&ii) as usize] / MQ_MEV;
            for &i in &ii {
                c.s.vx[i] = (p[1] / P0_MEV / m).clamp(-vmax, vmax);
                c.s.vy[i] = 0.0;
                c.s.vz[i] = 0.0;
            }
        }
        // each string gets its 4-momentum exactly where the sim allows
        c.pack();
        for (uids, p) in &targets {
            let ii: Vec<usize> = uids.iter().map(|&u| idx_of(c, Who::Old(u))).collect();
            let eh = c.hadron_energy(members(&ii));
            let pz = if td { p[3] / P0_MEV } else { 0.0 };
            c.set_motion(&ii, p[0] / E0_MEV - eh, p[1] / P0_MEV, p[2] / P0_MEV, pz);
            all_groups.push(ii);
        }
        for (uids, _) in &intact {
            all_groups.push(uids.iter().map(|&u| idx_of(c, Who::Old(u))).collect());
        }
        if c.p.kinks > 0.5 {
            for &(na, nq) in &bonds {
                c.bonds.push((new_uid[na], new_uid[nq]));
            }
        }
        let every: Vec<usize> = all_groups.iter().flatten().cloned().collect();
        for _ in 0..4 {
            let de = e0 - event_energy(c, &all_groups);
            if de.abs() < 0.01 {
                break;
            }
            if !c.give_energy(&every, de / E0_MEV) {
                break;
            }
        }
        c.flip_hold = c.t + HOLD;
        c.dirty = true;
        self.flash(c);
        let sg = if j.sigma < 1e3 { format!("{} nb", fmt_g(j.sigma, 3)) } else { format!("{} mb", fmt_g(j.sigma / 1e6, 3)) };
        let one_in = super::hard::sigma_inel(e) / j.sigma;
        Some(format!(
            "{} {} → {} {}: jets p⊥ {} GeV  (σ(p⊥ > {}) {sg}, 1 in {} collisions)",
            ptxt(j.p[0]),
            ptxt(j.p[1]),
            ptxt(j.p[2]),
            ptxt(j.p[3]),
            fmt_g(j.pt, 3),
            fmt_g(ptmin, 3),
            fmt_g(one_in.max(1.0), 2)
        ))
    }
}

/// Energy (MeV) of the groups plus the potential between all hadrons and
/// along every gluon bond (what the ledger counts; differences only matter).
pub fn event_energy(c: &mut Ctx, groups: &[Vec<usize>]) -> f64 {
    let e = c.group_energy(groups);
    e + c.cross_total() * E0_MEV
}

fn mul(p: &V4, k: f64) -> V4 {
    [p[0] * k, p[1] * k, p[2] * k, p[3] * k]
}
fn add(p: &V4, q: &V4) -> V4 {
    [p[0] + q[0], p[1] + q[1], p[2] + q[2], p[3] + q[3]]
}
fn norm3(v: &[f64]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// every color tag ends once as a color and once as an anticolor among
    /// the outgoing partons and the remnants (the incoming tags conjugated)
    fn balanced(f: &Flow, p: &[Parton; 4]) -> bool {
        let mut col = [0i32; 8];
        let mut acol = [0i32; 8];
        for k in 0..4 {
            let (c, a) = f[k];
            let inc = k < 2;
            // the remnant of an incoming parton holds the conjugate tags
            let (c, a) = if inc { (a, c) } else { (c, a) };
            if c > 0 {
                col[c as usize] += 1;
            }
            if a > 0 {
                acol[a as usize] += 1;
            }
            let need = match p[k] {
                Parton::G => (true, true),
                Parton::Q(_) => (!inc, inc),
                Parton::A(_) => (inc, !inc),
            };
            if (c > 0) != need.0 || (a > 0) != need.1 {
                return false;
            }
        }
        (1..8).all(|t| col[t] == acol[t])
    }

    #[test]
    fn flows_balance() {
        let mut st = crate::strong::numba_rng::RndState::seeded(7);
        let mut np = NumbaRng { st: &mut st };
        for _ in 0..3000 {
            let j = sample(&mut np, 900.0, 5.0, true).unwrap();
            assert!(balanced(&j.flow, &j.p), "{:?} {:?}", j.p, j.flow);
        }
    }

    #[test]
    fn cross_section_scale() {
        // LO dijets: σ(p⊥ > 5 GeV) at 900 GeV is a few mb with these densities
        let s = sigma(900.0, 5.0);
        assert!(s > 2e5 && s < 2e7, "{s}");
    }
}

#[cfg(test)]
mod print {
    #[test]
    #[ignore]
    fn sigmas() {
        for rs in [53.0, 200.0, 546.0, 900.0, 1000.0] {
            let inel = super::super::hard::sigma_inel(rs);
            println!("rs {rs} MPI tuned <n> {:.2}", super::table_reg(rs, 0.0, super::super::mpi::pt0(rs)).sigma / inel);
            for pt0 in [1.2, 1.5, 2.0, 2.5] {
                let s = super::table_reg(rs, 0.0, pt0).sigma;
                println!("rs {rs} MPI pt0 {pt0}: {:.1} mb  (<n> {:.2})", s / 1e6, s / inel);
            }
            for pt in [2.0, 3.0, 5.0, 10.0] {
                let s = super::sigma(rs, pt);
                println!("rs {rs} ptmin {pt}: {:.3} mb  ({:.3} of inel {:.1} mb)", s / 1e6, s / inel, inel / 1e6);
            }
        }
    }
}

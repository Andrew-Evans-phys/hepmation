//! pp collisions (hard parton processes, soft Lund strings, the sim's own
//! color exchange), custom beams (any two of BEAMS head-on), photon-hadron
//! collisions by vector-meson dominance, the R scan and Sim.spawn
//! (collider.py, sim.py).

use super::col::{boson_m, inc, Boson, Collider, Cust, Obj, ObjKind, Pp, FL_TXT, HOLD, R_AIM, R_X};
use super::ctx::Ctx;
use super::hard::{self, Parton};
use super::jets;
use super::lund::{res_items, SIM_PP, W_SOFT};
use super::shower::rand_perp;
use super::xsec::{self, ISR_KT};
use super::{color, cumsum, dot3, fmt_g, norm3, searchsorted, sign, End, Item, Kind, V4};
use crate::pymath::{cpow, np_sum, py_sum, pymod};
use crate::weak::lepdec::remove_leptons;
use crate::weak::tables::{Tables, FL_B, FL_C, FL_D, FL_S, FL_U, LEPTON_CONJ, LE_EM, LE_EP, LE_MUM, LE_MUP, LE_NU, LE_NUB, LE_NUM,
                          LE_NUMB, LE_NUT, LE_NUTB, LE_TAUM, LE_TAUP, ME_REAL, MMU, MTAU, SB_P};
use hepmation_core::units::{C_LIGHT, E0_MEV, L0_FM, MQ_MEV, P0_MEV};
use std::f64::consts::PI;

pub const SIG_QQ: f64 = 32.0 / 9.0;
pub const Q_WEIGHT: [f64; 5] = [1.0, 1.0, 0.6, 0.25, 0.1];
pub const VMD_V: [(&str, f64, &[i64]); 3] = [("ρ⁰", 2.2, &[FL_U, FL_D]), ("ω", 23.6, &[FL_U, FL_D]), ("φ", 18.4, &[FL_S])];
pub const VMD_G: f64 = 1.4;
pub const VMD_EL: f64 = 0.1;
pub const E_VMD: f64 = 500.0;

/// custom beams: (Sim.spawn name, antiparticle, label)
pub const BEAMS: [(&str, bool, &str); 24] = [
    ("e-", false, "e⁻"),
    ("e-", true, "e⁺"),
    ("mu-", false, "μ⁻"),
    ("mu-", true, "μ⁺"),
    ("tau-", false, "τ⁻"),
    ("tau-", true, "τ⁺"),
    ("p", false, "p"),
    ("p", true, "p̄"),
    ("n", false, "n"),
    ("n", true, "n̄"),
    ("pi+", false, "π⁺"),
    ("pi+", true, "π⁻"),
    ("K+", false, "K⁺"),
    ("K+", true, "K⁻"),
    ("Lambda", false, "Λ"),
    ("D0", false, "D⁰"),
    ("B+", false, "B⁺"),
    ("J/psi", false, "J/ψ"),
    ("Upsilon", false, "Υ"),
    ("gamma", false, "γ"),
    ("Z", false, "Z"),
    ("W+", false, "W⁺"),
    ("W+", true, "W⁻"),
    ("H", false, "H"),
];

/// What Sim.spawn makes of a name.
#[derive(Clone, Copy, Debug)]
pub enum Spawn {
    Bar(i64, [i64; 3], u8),
    Mes(Option<(i64, i64)>, bool),
    Lep(i64),
    Bos(&'static str),
    Gam,
}

/// BARYON_SPAWN, MESON_SPAWN, LEPTON_SPAWN, BOSON_SPAWN of sim.py
pub fn spawn_kind(name: &str) -> Option<Spawn> {
    use Spawn::*;
    let (u, d, s, c, b) = (FL_U, FL_D, FL_S, FL_C, FL_B);
    Some(match name {
        "p" => Bar(0, [u, u, d], 1),
        "n" => Bar(0, [u, d, d], 1),
        "Delta++" => Bar(0, [u, u, u], 2),
        "Delta+" => Bar(0, [u, u, d], 2),
        "Delta0" => Bar(0, [u, d, d], 2),
        "Delta-" => Bar(0, [d, d, d], 2),
        "pbar" => Bar(1, [u, u, d], 1),
        "nbar" => Bar(1, [u, d, d], 1),
        "Lambda" => Bar(0, [u, d, s], 0),
        "Sigma+" => Bar(0, [u, u, s], 1),
        "Sigma0" => Bar(0, [u, d, s], 1),
        "Sigma-" => Bar(0, [d, d, s], 1),
        "Xi0" => Bar(0, [u, s, s], 1),
        "Xi-" => Bar(0, [d, s, s], 1),
        "Omega-" => Bar(0, [s, s, s], 2),
        "Lambdac+" => Bar(0, [u, d, c], 0),
        "Xicc++" => Bar(0, [u, c, c], 1),
        "Lambdab" => Bar(0, [u, d, b], 0),
        "pi+" => Mes(Some((u, d)), false),
        "pi-" => Mes(Some((d, u)), false),
        "pi0" => Mes(None, false),
        "rho+" => Mes(Some((u, d)), true),
        "rho-" => Mes(Some((d, u)), true),
        "rho0" => Mes(None, true),
        "K+" => Mes(Some((u, s)), false),
        "K0" => Mes(Some((d, s)), false),
        "K-" => Mes(Some((s, u)), false),
        "K0bar" => Mes(Some((s, d)), false),
        "K*+" => Mes(Some((u, s)), true),
        "eta" => Mes(Some((s, s)), false),
        "phi" => Mes(Some((s, s)), true),
        "D0" => Mes(Some((c, u)), false),
        "D+" => Mes(Some((c, d)), false),
        "D-" => Mes(Some((d, c)), false),
        "Ds+" => Mes(Some((c, s)), false),
        "D*+" => Mes(Some((c, d)), true),
        "etac" => Mes(Some((c, c)), false),
        "J/psi" => Mes(Some((c, c)), true),
        "B+" => Mes(Some((u, b)), false),
        "B0" => Mes(Some((d, b)), false),
        "B-" => Mes(Some((b, u)), false),
        "Bs0" => Mes(Some((s, b)), false),
        "Bc+" => Mes(Some((c, b)), false),
        "B*+" => Mes(Some((u, b)), true),
        "etab" => Mes(Some((b, b)), false),
        "Upsilon" => Mes(Some((b, b)), true),
        "e-" => Lep(LE_EM),
        "e+" => Lep(LE_EP),
        "mu-" => Lep(LE_MUM),
        "mu+" => Lep(LE_MUP),
        "nu" => Lep(LE_NU),
        "nubar" => Lep(LE_NUB),
        "numu" => Lep(LE_NUM),
        "numubar" => Lep(LE_NUMB),
        "tau-" => Lep(LE_TAUM),
        "tau+" => Lep(LE_TAUP),
        "nutau" => Lep(LE_NUT),
        "nutaubar" => Lep(LE_NUTB),
        "W+" => Bos("W⁺"),
        "W-" => Bos("W⁻"),
        "Z" => Bos("Z"),
        "H" => Bos("H"),
        "gamma" => Gam,
        _ => return None,
    })
}

fn lep_beam(kd: i64) -> &'static str {
    match kd {
        LE_MUM => "μ",
        LE_TAUM => "τ",
        _ => "e",
    }
}

fn find_uid(c: &Ctx, u: i64) -> Option<usize> {
    (0..c.s.n).find(|&i| c.s.uid[i] == u)
}

/// np.mean of the wrapped offsets: the x center of a group.
fn center_x(c: &Ctx, ii: &[usize]) -> f64 {
    let w = c.p.w;
    let x0 = c.s.x[ii[0]];
    let off: Vec<f64> = ii.iter().map(|&i| pymod(c.s.x[i] - x0 + w / 2.0, w) - w / 2.0).collect();
    x0 + np_sum(&off) / ii.len() as f64
}

/// Where a tracked beam is now: (indices, x). A boson gives no indices.
pub fn locate(flying: &[Boson], c: &Ctx, o: &mut Obj) -> Option<(Vec<usize>, f64)> {
    let (w, h) = (c.p.w, c.p.h);
    let (xs, ys, zs, m, kd, pos): (&[f64], &[f64], &[f64], usize, Option<i64>, &mut [f64; 3]) = match &mut o.kind {
        ObjKind::Bos { id } => return flying.iter().find(|b| b.id == *id).map(|b| (vec![], b.x[0])),
        ObjKind::Had { uids, .. } => {
            let mut ii = Vec::with_capacity(uids.len());
            for &u in uids.iter() {
                ii.push(find_uid(c, u)?);
            }
            let x = center_x(c, &ii);
            return Some((ii, x));
        }
        ObjKind::Lep { kd, pos } => {
            let m = c.lep.n as usize;
            (&*c.lep.x, &*c.lep.y, &*c.lep.z, m, Some(*kd), pos)
        }
        ObjKind::Gam { pos } => {
            let m = c.ph.n as usize;
            (&*c.ph.x, &*c.ph.y, &*c.ph.z, m, None, pos)
        }
    };
    let ok = |k: usize| kd.map_or(true, |kd| c.lep.k[k] == kd);
    if !(0..m).any(ok) {
        return None;
    }
    let mut best = (0usize, f64::INFINITY);
    for k in 0..m {
        let d2 = if ok(k) {
            let dx = pymod(xs[k] - pos[0] + w / 2.0, w) - w / 2.0;
            let dy = pymod(ys[k] - pos[1] + h / 2.0, h) - h / 2.0;
            let dz = c.dz(zs[k] - pos[2]);
            dx * dx + dy * dy + dz * dz
        } else {
            1e18
        };
        if d2 < best.1 {
            best = (k, d2);
        }
    }
    let k = best.0;
    if best.1 > 40.0 * 40.0 {
        return None;
    }
    *pos = [xs[k], ys[k], zs[k]];
    Some((vec![k], xs[k]))
}

impl Collider {
    /// Sim.spawn: a composite (baryon r g b triangle, meson pair), lepton,
    /// photon or boson at (x, y). Returns the number of particles added.
    pub fn spawn(&mut self, c: &mut Ctx, name: &str, x: f64, y: f64, z: Option<f64>, anti: bool) -> usize {
        let Some(kind) = spawn_kind(name) else { return 0 };
        let s0 = sign(&mut c.np);
        let z = z.unwrap_or(0.5 * c.p.d);
        match kind {
            Spawn::Bos(nm) => {
                if c.p.strings < 0.5 || c.p.flavor < 0.5 {
                    return 0;
                }
                let nm = match (anti, nm) {
                    (true, "W⁺") => "W⁻",
                    (true, "W⁻") => "W⁺",
                    _ => nm,
                };
                let (w, h) = (c.p.w, c.p.h);
                self.add_boson(c, nm, pymod(x, w), pymod(y, h), z, [0.0; 3]);
                1
            }
            Spawn::Lep(kd) => {
                let kd = if anti { LEPTON_CONJ[kd as usize] } else { kd };
                c.add_lepton(x, y, 0.0, 0.0, kd, z, 0.0) as usize
            }
            Spawn::Gam => {
                let ang = c.np.random() * 2.0 * PI;
                let e = c.p.p_gam;
                c.add_photon(x, y, e * ang.cos(), e * ang.sin(), z, 0.0) as usize
            }
            Spawn::Bar(ab, fls, t) => {
                let rot = c.np.random() * 2.0 * PI;
                if c.s.n + 3 > c.p.max_n {
                    return 0;
                }
                let ab = ab ^ anti as i64;
                let sps: Vec<i64> = Tables::spins_for(&fls, t).iter().map(|v| s0 * v).collect();
                let order = c.np.permutation(3);
                for k in 0..3 {
                    let ang = rot + k as f64 * 2.0 * PI / 3.0;
                    c.add(x + 5.0 * ang.cos(), y + 5.0 * ang.sin(), k as i64, ab, fls[order[k]], sps[order[k]], z);
                }
                let n = c.s.n;
                c.bind(&[n - 3, n - 2, n - 1]);
                if c.p.strings > 0.5 {
                    c.to_ground_size(&[n - 3, n - 2, n - 1]);
                }
                3
            }
            Spawn::Mes(fl, aligned) => {
                let rot = c.np.random() * 2.0 * PI;
                if c.s.n + 2 > c.p.max_n {
                    return 0;
                }
                let (fq, fa) = fl.unwrap_or_else(|| {
                    let f = (c.np.random() < 0.5) as i64;
                    (f, f)
                });
                let col = color(&mut c.np);
                let (ox, oy) = (4.0 * rot.cos(), 4.0 * rot.sin());
                let ab = anti as i64;
                c.add(x + ox, y + oy, col, ab, fq, s0, z);
                c.add(x - ox, y - oy, col, 1 - ab, fa, if aligned { s0 } else { -s0 }, z);
                let n = c.s.n;
                c.bind(&[n - 2, n - 1]);
                if c.p.strings > 0.5 {
                    c.to_ground_size(&[n - 2, n - 1]);
                }
                2
            }
        }
    }

    // ---- pp ----
    pub fn fire_pp(&mut self, c: &mut Ctx) -> bool {
        if c.s.n + 6 > c.p.max_n {
            return false;
        }
        let e = self.energy(c) * 1000.0;
        let mp = c.lk.bar_m[SB_P as usize];
        let p = (e * e / 4.0 - mp * mp).max(0.0).sqrt();
        let vmax = c.fix.all.get("VMAX_REL");
        let u = (p / P0_MEV / (mp / MQ_MEV)).min(vmax);
        // fixed target: proton A carries the whole lab momentum, B waits at the vertex
        let fixed = self.cm_beta(c).is_some();
        let us = if fixed {
            let el = xsec::fixed_beam_e(e / 1000.0, mp / 1000.0) * 1000.0;
            let pl = (el * el - mp * mp).max(0.0).sqrt();
            [(pl / P0_MEV / (mp / MQ_MEV)).min(vmax), 0.0]
        } else {
            [u, -u]
        };
        let [cx, cy, cz] = self.ip(c);
        let (r, by, bz) = self.aim(c);
        let l = 80.0;
        let mut uids: [Vec<i64>; 2] = [vec![], vec![]];
        for (k, (sgn, oy, oz)) in [(1.0, by / 2.0, bz / 2.0), (-1.0, -by / 2.0, -bz / 2.0)].into_iter().enumerate() {
            let st = c.s.n;
            let x0 = if fixed && k == 1 { cx + 4.0 } else { cx - sgn * l };
            self.spawn(c, "p", x0, cy + oy, Some(cz + oz), false);
            for i in st..c.s.n {
                c.s.vx[i] = us[k];
                c.s.vy[i] = 0.0;
                c.s.vz[i] = 0.0;
                uids[k].push(c.s.uid[i]);
            }
        }
        self.pp = Some(Pp { uids, b: r, sep: None, t0: c.t, e: self.energy(c) });
        c.dirty = true;
        warm_pp_tables(self.energy(c), c.p.jet_pt.max(1.0));
        true
    }

    /// The impact parameter: (r, offset y, offset z).
    fn aim(&self, c: &mut Ctx) -> (f64, f64, f64) {
        let d = c.p.d;
        let r = R_AIM * c.np.random().sqrt();
        let ph = 2.0 * PI * c.np.random();
        let (mut by, bz) = (r * ph.cos(), if d > 0.0 { r * ph.sin() } else { 0.0 });
        if d <= 0.0 {
            by = r * if c.np.random() < 0.5 { 1.0 } else { -1.0 };
        }
        (r, by, bz)
    }

    pub fn watch_pp(&mut self, c: &mut Ctx) {
        let pp = self.pp.clone().unwrap();
        let a: Option<Vec<usize>> = pp.uids[0].iter().map(|&u| find_uid(c, u)).collect();
        let b: Option<Vec<usize>> = pp.uids[1].iter().map(|&u| find_uid(c, u)).collect();
        let (Some(a), Some(b)) = (a, b) else {
            self.pp = None;
            return;
        };
        if c.t - pp.t0 > 60.0 {
            self.pp = None;
            return;
        }
        let w = c.p.w;
        let (xa, xb) = (center_x(c, &a), center_x(c, &b));
        let sep = pymod(xb - xa + w / 2.0, w) - w / 2.0;
        if let Some(s) = pp.sep {
            if s > 0.0 && 0.0 >= sep {
                self.pp = None;
                let lab = if self.cm_beta(c).is_some() {
                    let m = c.lk.bar_m[SB_P as usize] / 1000.0;
                    format!("p ({} GeV beam) on p at rest, √s", fmt_g(xsec::fixed_beam_e(pp.e, m), 4))
                } else {
                    "pp".to_string()
                };
                self.pp_interact(c, &a, &b, pp.e, pp.b, true, &lab);
                return;
            }
        }
        self.pp.as_mut().unwrap().sep = Some(sep);
    }

    pub fn pp_interact(&mut self, c: &mut Ctx, a: &[usize], b: &[usize], e: f64, bimp: f64, hard_ok: bool, lab: &str) {
        let rx = R_X * self.lumi_r(c);
        // for the multiparton interactions after the first one
        let old: Vec<i64> = a.iter().chain(b.iter()).map(|&i| c.s.uid[i]).collect();
        let uid0 = c.uidc;
        let mut hard = None;
        let jet_pt = c.p.jet_pt.max(1.0);
        if hard_ok && bimp < rx && c.np.random() < c.p.pp_hard {
            hard = match c.p.pp_proc as i64 {
                5 => self.jet_pp(c, a, b, e, jet_pt).map(|t| ("jets", t)),
                6 => {
                    // the trigger keeps the ticked hard processes, each as
                    // often as its cross section says
                    let mask = c.p.pp_trig as i64;
                    let pr = hard::processes(e);
                    let ew: Vec<&'static str> = pr
                        .iter()
                        .filter(|p| p.1 > 0.0 && mask & trig_bit(p.0) != 0)
                        .map(|p| p.0)
                        .collect();
                    let s_ew: f64 = pr.iter().filter(|p| ew.contains(&p.0)).map(|p| p.1).sum();
                    let s_j = if mask & 1 != 0 { jets::sigma(e, jet_pt) } else { 0.0 };
                    if s_j + s_ew <= 0.0 {
                        None
                    } else if c.np.random() * (s_j + s_ew) < s_j {
                        self.jet_pp(c, a, b, e, jet_pt).map(|t| ("jets", t))
                    } else {
                        self.hard_pp_only(c, a, b, e, Some(&ew))
                    }
                }
                _ => self.hard_pp(c, a, b, e),
            };
        }
        // W, Z, H and t t̄ at their real rate, σ / σ_inel (about one W in 10⁶
        // collisions at 1 TeV): real physics, rare as in nature
        if hard.is_none() && hard_ok && bimp < rx && c.p.jets > 0.5 {
            let s_ew: f64 = hard::processes(e).iter().map(|p| p.1).sum();
            let f = s_ew / hard::sigma_inel(e);
            if f > 0.0 && c.np.random() < f {
                hard = self.hard_pp_only(c, a, b, e, None);
            }
        }
        // QCD jets at their real rate: σ(p⊥ > jetPt) / σ_inel of the collisions
        if hard.is_none() && hard_ok && bimp < rx && c.p.jets > 0.5 {
            let f = jets::sigma(e, jet_pt) / hard::sigma_inel(e);
            if f > 0.0 && c.np.random() < f {
                hard = self.jet_pp(c, a, b, e, jet_pt).map(|t| ("jets", t));
            }
        }
        let eg = fmt_g(e, 3);
        let more = |me: &mut Self, c: &mut Ctx| -> String {
            if !hard_ok {
                return String::new();
            }
            let n = me.mpi(c, &old, uid0, e, bimp, rx);
            if n > 0 {
                inc(&mut me.stats, "mpi", n);
                format!(" + {n} more parton scatter{} (MPI)", if n > 1 { "s" } else { "" })
            } else {
                String::new()
            }
        };
        if let Some((kind, text)) = hard {
            inc(&mut self.stats, kind, 1);
            inc(&mut self.stats, "events", 1);
            let m = more(self, c);
            self.new_event(c, format!("{lab} {eg} GeV → {text}{m}"), true);
        } else if bimp < rx && e <= SIM_PP && self.exchange(c, a, b) {
            inc(&mut self.stats, "had", 1);
            inc(&mut self.stats, "events", 1);
            let m = more(self, c);
            self.new_event(c, format!("{lab} {eg} GeV → color exchange, two strings{m}"), true);
        } else if bimp < rx && self.soft_lund(c, a, b, e) {
            inc(&mut self.stats, "had", 1);
            inc(&mut self.stats, "events", 1);
            self.new_event(c, format!("{lab} {eg} GeV → color exchange, two strings (Lund)"), true);
        } else if bimp < rx && self.exchange(c, a, b) {
            inc(&mut self.stats, "had", 1);
            inc(&mut self.stats, "events", 1);
            let m = more(self, c);
            self.new_event(c, format!("{lab} {eg} GeV → color exchange, two strings{m}"), true);
        } else {
            inc(&mut self.stats, "miss", 1);
            self.new_event(c, format!("{lab} {eg} GeV → passed {:.1} fm apart: no interaction", bimp / 10.0), false);
        }
    }

    // ---- custom beams ----
    pub fn beam_mass(&self, c: &Ctx, k: usize) -> f64 {
        match spawn_kind(BEAMS[k].0).unwrap() {
            Spawn::Gam => 0.0,
            Spawn::Bos(nm) => boson_m(nm) * 1000.0,
            Spawn::Lep(kd) => match kd {
                LE_EM => ME_REAL,
                LE_MUM => MMU,
                LE_TAUM => MTAU,
                _ => 0.0,
            },
            Spawn::Bar(_, fls, t) => {
                let code: usize = fls.iter().map(|&f| 1usize << (2 * f)).sum();
                c.lk.bar_m[c.lk.baryon_code(code, t as usize) as usize]
            }
            Spawn::Mes(fl, al) => {
                let (fq, fa) = fl.unwrap();
                c.lk.mes_m[c.lk.meson(fq, fa, al) as usize]
            }
        }
    }

    pub fn fire_custom(&mut self, c: &mut Ctx) -> bool {
        let nb = BEAMS.len() as i64;
        let ka = (c.p.col_a as i64).rem_euclid(nb) as usize;
        let kb = (c.p.col_b as i64).rem_euclid(nb) as usize;
        let (ma, mb) = (self.beam_mass(c, ka), self.beam_mass(c, kb));
        let e = (self.energy(c) * 1000.0).max(ma + mb + 1.0);
        let p = ((e * e - (ma + mb) * (ma + mb)) * (e * e - (ma - mb) * (ma - mb))).max(0.0).sqrt() / (2.0 * e);
        let [cx, cy, cz] = self.ip(c);
        let (r, by, bz) = self.aim(c);
        let l = 80.0;
        let mut objs: Vec<Obj> = Vec::new();
        for (sgn, k, oy, oz) in [(1.0, ka, by / 2.0, bz / 2.0), (-1.0, kb, -by / 2.0, -bz / 2.0)] {
            match self.beam_obj(c, k, cx - sgn * l, cy + oy, cz + oz, sgn * p) {
                Some(o) => objs.push(o),
                None => {
                    for mut q in objs {
                        self.drop_obj(c, &mut q);
                    }
                    return false;
                }
            }
        }
        let o1 = objs.pop().unwrap();
        let o0 = objs.pop().unwrap();
        self.cust = Some(Cust { objs: [o0, o1], b: r, sep: None, t0: c.t, e: e / 1000.0, labs: (BEAMS[ka].2, BEAMS[kb].2) });
        c.dirty = true;
        true
    }

    pub fn beam_obj(&mut self, c: &mut Ctx, k: usize, x: f64, y: f64, z: f64, px: f64) -> Option<Obj> {
        let (nm, anti, lab) = BEAMS[k];
        if nm == "gamma" {
            let m = c.ph.n as usize;
            if !c.add_photon(x, y, px / P0_MEV, 0.0, z, 0.0) {
                return None;
            }
            return Some(Obj { kind: ObjKind::Gam { pos: [c.ph.x[m], c.ph.y[m], c.ph.z[m]] }, lab });
        }
        let (n0, m0, f0) = (c.s.n, c.lep.n as usize, self.flying.len());
        if self.spawn(c, nm, x, y, Some(z), anti) == 0 {
            return None;
        }
        if self.flying.len() > f0 {
            let id = self.flying.last().unwrap().id;
            self.set_boson_p(c, id, [px, 0.0, 0.0]);
            return Some(Obj { kind: ObjKind::Bos { id }, lab });
        }
        if c.lep.n as usize > m0 {
            let kd = c.lep.k[m0];
            let msim = c.lepton_mass(kd);
            let v = if msim <= 0.0 {
                c.fix.all.get("C_NU").copysign(px)
            } else {
                (px.abs() / P0_MEV / msim).min(c.p.vmax).copysign(px)
            };
            c.lep.vx[m0] = v;
            c.lep.vy[m0] = 0.0;
            c.lep.vz[m0] = 0.0;
            return Some(Obj { kind: ObjKind::Lep { kd, pos: [c.lep.x[m0], c.lep.y[m0], c.lep.z[m0]] }, lab });
        }
        let ii: Vec<usize> = (n0..c.s.n).collect();
        let m = c.species_mass(&ii) * E0_MEV;
        let u = (px.abs() / P0_MEV / (m / MQ_MEV)).min(c.p.vmax).copysign(px);
        for &i in &ii {
            c.s.vx[i] = u;
            c.s.vy[i] = 0.0;
            c.s.vz[i] = 0.0;
        }
        let baryon = ii.len() == 3;
        let anti = baryon && c.s.a[ii[0]] != 0;
        Some(Obj { kind: ObjKind::Had { uids: ii.iter().map(|&i| c.s.uid[i]).collect(), baryon, anti }, lab })
    }

    /// True if A and B are still two whole hadrons.
    pub fn intact(&self, c: &Ctx, a: &[usize], b: &[usize]) -> bool {
        let hg = &c.s.hg[..c.s.n];
        for g in [a, b] {
            let h = hg[g[0]];
            if h < 0 || g.iter().any(|&i| hg[i] != h) || hg.iter().filter(|&&x| x == h).count() != g.len() {
                return false;
            }
        }
        hg[a[0]] != hg[b[0]]
    }

    pub fn drop_obj(&mut self, c: &mut Ctx, o: &mut Obj) {
        let Some((ii, _)) = locate(&self.flying, c, o) else { return };
        match &o.kind {
            ObjKind::Bos { id } => {
                let id = *id;
                self.flying.retain(|b| b.id != id);
            }
            ObjKind::Had { .. } => {
                let mut s = ii.clone();
                s.sort();
                for &i in s.iter().rev() {
                    c.remove(i);
                }
            }
            ObjKind::Lep { .. } => remove_leptons(&mut c.lep, &ii),
            ObjKind::Gam { .. } => remove_photon(c, ii[0]),
        }
    }

    pub fn watch_custom(&mut self, c: &mut Ctx) {
        let mut cu = self.cust.take().unwrap();
        let (la, lb) = cu.labs;
        let e = cu.e;
        let eg4 = fmt_g(e, 4);
        let ga = locate(&self.flying, c, &mut cu.objs[0]);
        let gb = locate(&self.flying, c, &mut cu.objs[1]);
        if ga.is_none() || gb.is_none() || c.t - cu.t0 > 60.0 {
            let gone = if ga.is_none() { la } else { lb };
            inc(&mut self.stats, "miss", 1);
            let text = if ga.is_none() || gb.is_none() {
                format!("{la} {lb} {eg4} GeV → {gone} was gone (decayed or absorbed) before they met")
            } else {
                format!("{la} {lb} {eg4} GeV → they never met")
            };
            self.new_event(c, text, false);
            return;
        }
        let (ga, gb) = (ga.unwrap(), gb.unwrap());
        let w = c.p.w;
        let sep = pymod(gb.1 - ga.1 + w / 2.0, w) - w / 2.0;
        if !matches!(cu.sep, Some(s) if s > 0.0 && 0.0 >= sep) {
            cu.sep = Some(sep);
            self.cust = Some(cu);
            return;
        }
        // closest approach
        let [oa, ob] = &cu.objs;
        let lq = c.fix.table("LEPTON_Q");
        if let (ObjKind::Lep { kd: ka, .. }, ObjKind::Lep { kd: kb, .. }) = (&oa.kind, &ob.kind) {
            let (ka, kb) = (*ka, *kb);
            if lq[ka as usize] != 0.0 && kb == LEPTON_CONJ[ka as usize] {
                let km = if lq[ka as usize] < 0.0 { ka } else { kb };
                let beam = lep_beam(km);
                let (i, j) = (ga.0[0], gb.0[0]);
                let pa = [c.lep.x[i], c.lep.y[i], c.lep.z[i]];
                let pb = [c.lep.x[j], c.lep.y[j], c.lep.z[j]];
                let mut gone = vec![i, j];
                gone.sort();
                gone.dedup();
                remove_leptons(&mut c.lep, &gone);
                self.origin = Some([0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), 0.5 * (pa[2] + pb[2])]);
                self.ee_event(c, beam, Some(e), Some(format!("{la} {lb}")));
                self.origin = None;
                return;
            }
        }
        let had_a = matches!(oa.kind, ObjKind::Had { .. });
        let had_b = matches!(ob.kind, ObjKind::Had { .. });
        if had_a && had_b && !self.intact(c, &ga.0, &gb.0) {
            inc(&mut self.stats, "had", 1);
            inc(&mut self.stats, "events", 1);
            self.new_event(c, format!("{la} {lb} {eg4} GeV → regrouped on the way in by the sim's own string flips"), true);
            return;
        }
        let nuc = |l: &str| l == "p" || l == "n";
        if had_a && had_b && nuc(oa.lab) && nuc(ob.lab) {
            let hard_ok = oa.lab == "p" && ob.lab == "p";
            self.pp_interact(c, &ga.0, &gb.0, e, cu.b, hard_ok, &format!("{la}{lb}"));
            return;
        }
        if had_a && had_b {
            self.hadron_interact(c, &ga.0, &gb.0, e, cu.b, &format!("{la} {lb}"));
            return;
        }
        let gam_a = matches!(oa.kind, ObjKind::Gam { .. });
        let gam_b = matches!(ob.kind, ObjKind::Gam { .. });
        if (gam_a && had_b) || (had_a && gam_b) {
            let g = if had_b { gb.0.clone() } else { ga.0.clone() };
            let sig = py_sum(self.vmd_parts(c, &g).iter().map(|p| p.1));
            let r = (sig * 0.1 / PI).sqrt() / L0_FM * self.lumi_r(c);
            inc(&mut self.stats, "miss", 1);
            let mh = c.species_mass(&g) * E0_MEV;
            let why = if cu.b < r {
                format!(
                    "√s is below m_ρ + m({}) = {:.2} GeV, too little to make a vector meson; left to the sim's photon absorption",
                    if la == "γ" { lb } else { la },
                    (mh + 775.3) / 1000.0
                )
            } else {
                "no interaction".to_string()
            };
            self.new_event(
                c,
                format!(
                    "{la} {lb} {eg4} GeV → passed {:.2} fm apart (σ {:.0} μb, reach {:.3} fm): {why}",
                    cu.b / 10.0,
                    sig * 1000.0,
                    r / 10.0
                ),
                false,
            );
            return;
        }
        inc(&mut self.stats, "events", 1);
        self.new_event(c, format!("{la} {lb} {eg4} GeV → met {:.1} fm apart: the sim's own forces act", cu.b / 10.0), false);
    }

    /// A hard parton collision between protons A (moving +x) and B: a W, Z,
    /// H or t t-bar at the vertex, the remnants fly on.
    pub fn hard_pp(&mut self, c: &mut Ctx, a: &[usize], b: &[usize], e: f64) -> Option<(&'static str, String)> {
        let only: Option<&[&str]> = match c.p.pp_proc as i64 {
            1 => Some(&["W⁺", "W⁻"]),
            2 => Some(&["Z"]),
            3 => Some(&["H"]),
            4 => Some(&["tt"]),
            _ => None,
        };
        self.hard_pp_only(c, a, b, e, only)
    }

    /// hard_pp with the processes to draw from (None: all, by cross section).
    pub fn hard_pp_only(&mut self, c: &mut Ctx, a: &[usize], b: &[usize], e: f64, only: Option<&[&str]>)
        -> Option<(&'static str, String)> {
        let d = c.p.d;
        let (name, p1, p2, x1, x2, sig) = hard::sample(&mut c.np, e, only)?;
        self.roots.clear();
        self.arena.clear();
        self.dpar = None;
        let eb = e / 2.0 * 1000.0;
        let mut ph: V4 = [(x1 + x2) * eb, (x1 - x2) * eb, 0.0, 0.0];
        if let Some(bc) = self.cm_beta(c) {
            ph = crate::weak::exec::boost4(&ph, &bc);
        }
        let beta = [ph[1] / ph[0], ph[2] / ph[0], ph[3] / ph[0]];
        let (items, text);
        if name == "tt" {
            let mh = (x1 * x2).sqrt() * e;
            let n = self.axis_iso(c);
            let (it, txts) = self.top_items(c, mh, n, beta);
            items = it;
            text = format!("t t̄ → W⁺b W⁻b̄: {}", txts.join("; "));
        } else {
            let isr = c.p.isr > 0.5;
            let pt = if isr { xsec::isr_pt(&mut c.np, (x1 * x2).sqrt() * e, name == "H") * 1000.0 } else { 0.0 };
            let kt = if isr {
                let k0 = c.np.normal() * ISR_KT * 1000.0 / 2f64.sqrt();
                let k1 = c.np.normal() * ISR_KT * 1000.0 / 2f64.sqrt();
                [k0, k1]
            } else {
                [0.0, 0.0]
            };
            let rp = rand_perp(&mut c.np, &[1.0, 0.0, 0.0], d > 0.0);
            let mut dpt = [rp[0] * pt, rp[1] * pt, rp[2] * pt];
            dpt[1] += kt[0];
            if d > 0.0 {
                dpt[2] += kt[1];
            }
            ph = [(ph[0] * ph[0] + dpt[1] * dpt[1] + dpt[2] * dpt[2]).sqrt(), ph[1], dpt[1], dpt[2]];
            let (it, t) = self.boson_decay(c, name, ph);
            items = it;
            text = format!("{t}; boson pT {} GeV (ISR)", fmt_g(dpt[1].hypot(dpt[2]) / 1000.0, 3));
        }
        let e0 = c.group_energy(&[a.to_vec(), b.to_vec()]);
        if !self.launch(c, items) {
            return None;
        }
        // the remnants
        let mut rest = [0.0; 2];
        for (k, (ii, x)) in [(a, x1), (b, x2)].into_iter().enumerate() {
            let u = c.s.vx[ii[0]] * (1.0 - x);
            for &i in ii {
                c.s.vx[i] = u;
                c.s.vy[i] = 0.0;
                c.s.vz[i] = 0.0;
            }
            rest[k] = u;
        }
        let q2 = x1 * x2 * e * e;
        let val1 = hard::is_valence(&mut c.np, p1, x1, q2);
        let val2 = hard::is_valence(&mut c.np, p2, x2, q2);
        let mut rem: Vec<usize> = a.iter().chain(b.iter()).cloned().collect();
        if p1 == Parton::G && p2 == Parton::G {
            let ia = a[(c.np.random() * 3.0) as usize % 3];
            let ib = b[(c.np.random() * 3.0) as usize % 3];
            let (hga, hgb, ca, cb) = (c.s.hg[ia], c.s.hg[ib], c.s.c[ia], c.s.c[ib]);
            c.s.hg[ia] = hgb;
            c.s.hg[ib] = hga;
            c.s.c[ia] = cb;
            c.s.c[ib] = ca;
        } else if val1 || val2 {
            let (vi, vp, op, ou) = if val1 { (a, p1, p2, rest[1]) } else { (b, p2, p1, rest[0]) };
            if let Some(&i) = vi.iter().find(|&&i| c.s.fl[i] == vp.flavor() && c.s.a[i] == 0) {
                c.s.fl[i] = op.flavor();
                c.s.vx[i] = ou;
            }
        } else {
            if c.s.n + 2 > c.p.max_n {
                return None;
            }
            let [cx, cy, cz] = self.ip(c);
            let col = color(&mut c.np);
            let s0 = sign(&mut c.np);
            let st = c.s.n;
            for (pn, u) in [(p1, rest[0]), (p2, rest[1])] {
                let anti = if matches!(pn, Parton::A(_)) { 0 } else { 1 };
                c.add(cx + if u > 0.0 { 2.0 } else { -2.0 }, cy, col, anti, pn.flavor(), if anti == 0 { s0 } else { -s0 }, cz);
                let j = c.s.n - 1;
                c.s.vx[j] = u;
                c.s.vy[j] = 0.0;
                c.s.vz[j] = 0.0;
            }
            c.bind(&[st, st + 1]);
            rem.extend([st, st + 1]);
        }
        let mut groups: Vec<(i64, Vec<usize>)> = Vec::new();
        for &i in &rem {
            let h = c.s.hg[i];
            match groups.iter_mut().find(|g| g.0 == h) {
                Some(g) => g.1.push(i),
                None => groups.push((h, vec![i])),
            }
        }
        let groups: Vec<Vec<usize>> = groups.into_iter().map(|g| g.1).collect();
        if name != "tt" && (ph[2] != 0.0 || ph[3] != 0.0) {
            let mut mt = 0.0;
            for g in &groups {
                if g.len() == 2 || g.len() == 3 {
                    let sid = c.species_id(g) as usize;
                    mt += if g.len() == 3 { c.lk.bar_m[sid] } else { c.lk.mes_m[sid] } / MQ_MEV;
                } else {
                    mt += g.len() as f64;
                }
            }
            for &i in &rem {
                c.s.vy[i] -= ph[2] / P0_MEV / mt;
                if d > 0.0 {
                    c.s.vz[i] -= ph[3] / P0_MEV / mt;
                }
            }
        }
        let e_prod = ph[0];
        for _ in 0..4 {
            let de = e0 - e_prod - c.group_energy(&groups);
            if de.abs() < 0.01 {
                break;
            }
            if !c.give_energy(&rem, de / E0_MEV) {
                break;
            }
        }
        c.flip_hold = c.t + HOLD;
        c.dirty = true;
        let ptxt = |p: Parton| match p {
            Parton::Q(f) => FL_TXT[f as usize].to_string(),
            Parton::A(f) => format!("{}̄", FL_TXT[f as usize]),
            Parton::G => "g".to_string(),
        };
        let sg = if sig < 1.0 { format!("{} pb", fmt_g(sig * 1e3, 3)) } else { format!("{} nb", fmt_g(sig, 3)) };
        let one_in = hard::sigma_inel(e) / sig;
        let kind = match name {
            "W⁺" | "W⁻" => "W",
            "Z" => "Z",
            "H" => "H",
            _ => "tt",
        };
        Some((kind, format!("{} {} → {text}  (σ {sg}, 1 in {} collisions)", ptxt(p1), ptxt(p2), fmt_g(one_in, 2))))
    }

    /// A soft collision fragmented by Lund (two quark-diquark strings).
    pub fn soft_lund(&mut self, c: &mut Ctx, a: &[usize], b: &[usize], e: f64) -> bool {
        let d = c.p.d;
        let eb = e / 2.0 * 1000.0;
        let mp = c.lk.bar_m[SB_P as usize];
        if eb <= mp {
            return false;
        }
        let pz = (eb * eb - mp * mp).sqrt();
        let pa: V4 = [eb, pz, 0.0, 0.0];
        let pb: V4 = [eb, -pz, 0.0, 0.0];
        let ia = a[(c.np.random() * 3.0) as usize % 3];
        let ib = b[(c.np.random() * 3.0) as usize % 3];
        let dq = |g: &[usize], x: usize| {
            let f: Vec<i64> = g.iter().filter(|&&i| i != x).map(|&i| c.s.fl[i]).collect();
            End::Dq(f[0], f[1])
        };
        let (dqa, dqb) = (dq(a, ia), dq(b, ib));
        let mut xs = [0.0; 2];
        for x in xs.iter_mut() {
            *x = c.np.beta(0.6, 4.8).max(1e-3).min(0.9);
        }
        let (xa, xb) = (xs[0], xs[1]);
        let m4 = |v: &V4, s: f64| [v[0] * s, v[1] * s, v[2] * s, v[3] * s];
        let strs = [
            ((End::Q(c.s.fl[ib]), m4(&pb, xb)), (dqa, m4(&pa, 1.0 - xa))),
            ((End::Q(c.s.fl[ia]), m4(&pa, xa)), (dqb, m4(&pb, 1.0 - xb))),
        ];
        for (q, an) in &strs {
            let p4 = [q.1[0] + an.1[0], q.1[1] + an.1[1], q.1[2] + an.1[2], q.1[3] + an.1[3]];
            if p4[0] * p4[0] - dot3(&p4[1..], &p4[1..]) <= (W_SOFT * 1000.0) * (W_SOFT * 1000.0) {
                return false;
            }
        }
        let mut items = Vec::new();
        for (q, an) in strs {
            self.next_string += 1;
            let nid = self.next_string;
            let Some(got) = self.frag_string(c, Item::q(q.0, 0, q.1, nid), Item::q(an.0, 1, an.1, nid), nid, d > 0.0) else {
                return false;
            };
            items.extend(got);
        }
        let mut flat = Vec::new();
        for it in items {
            if let Kind::Res(nm) = it.kind {
                flat.extend(res_items(&mut c.np, c.lk, nm, &it.p4, d > 0.0).unwrap_or_default());
            } else {
                flat.push(it);
            }
        }
        let nq: usize = flat
            .iter()
            .map(|it| match it.kind {
                Kind::Q { .. } => 1,
                Kind::Had { .. } => 2,
                Kind::Bar { .. } => 3,
                _ => 0,
            })
            .sum();
        let ng = flat.iter().filter(|it| matches!(it.kind, Kind::Gam)).count();
        if c.s.n + nq > c.p.max_n + 6 || c.ph.n as usize + ng > c.ph.x.len() {
            return false;
        }
        let mut all: Vec<usize> = a.iter().chain(b.iter()).cloned().collect();
        all.sort();
        for &i in all.iter().rev() {
            c.remove(i);
        }
        self.lund_reason = Some("soft pp collision (sim exchange failed)".into());
        self.realize(c, flat, false);
        c.flip_hold = c.t + HOLD;
        true
    }

    /// One quark of each hadron changes partners (soft color exchange).
    pub fn exchange(&mut self, c: &mut Ctx, a: &[usize], b: &[usize]) -> bool {
        // fixed target: the exchange is made in the center of mass (where the
        // two protons meet head on, as in a collider) and the new strings are
        // boosted back into the box
        let Some(bc) = self.cm_beta(c) else { return self.exchange_here(c, a, b) };
        let ab: Vec<usize> = a.iter().chain(b.iter()).cloned().collect();
        let lab_v = save_vel(c, &ab);
        let e_lab = c.group_energy(&[a.to_vec(), b.to_vec()]);
        let back = [-bc[0], -bc[1], -bc[2]];
        let ba = boost_group(c, a, &back);
        let bb = ba && boost_group(c, b, &back);
        if !(ba && bb) || !self.exchange_here(c, a, b) {
            restore_vel(c, &ab, &lab_v);
            return false;
        }
        c.pack();
        let mut groups: Vec<Vec<usize>> = Vec::new();
        for &i in &ab {
            let h = c.s.hg[i];
            if h >= 0 && !groups.iter().any(|g| c.s.hg[g[0]] == h) {
                groups.push(c.group_of_hg(h));
            }
        }
        for g in &groups {
            boost_group(c, g, &bc);
        }
        // the sim's hadrons boost their rest energy but not their excitation,
        // so the box energy is put back exactly
        for _ in 0..4 {
            let de = e_lab - c.group_energy(&groups);
            if de.abs() < 0.01 || !c.give_energy(&ab, de / E0_MEV) {
                break;
            }
        }
        true
    }

    fn exchange_here(&mut self, c: &mut Ctx, a: &[usize], b: &[usize]) -> bool {
        let e0 = c.group_energy(&[a.to_vec(), b.to_vec()]);
        let (ia, ib);
        if a.len() == 3 && b.len() == 3 && c.s.a[a[0]] == c.s.a[b[0]] {
            ia = a[(c.np.random() * 3.0) as usize % 3];
            ib = b[(c.np.random() * 3.0) as usize % 3];
        } else {
            let mut pairs = Vec::new();
            for &i in a {
                for &j in b {
                    if c.s.a[i] == c.s.a[j] {
                        pairs.push((i, j));
                    }
                }
            }
            if pairs.is_empty() {
                return false;
            }
            let k = (c.np.random() * pairs.len() as f64) as usize % pairs.len();
            (ia, ib) = pairs[k];
        }
        let save = (c.s.hg[ia], c.s.hg[ib], c.s.c[ia], c.s.c[ib]);
        let ab: Vec<usize> = a.iter().chain(b.iter()).cloned().collect();
        let vel = save_vel(c, &ab);
        let mixed = !(a.len() == 3 && b.len() == 3);
        let w0 = if mixed { c.qmass() } else { vec![] };
        c.s.hg[ia] = save.1;
        c.s.hg[ib] = save.0;
        c.s.c[ia] = save.3;
        c.s.c[ib] = save.2;
        let mut a2: Vec<usize> = a.iter().filter(|&&i| i != ia).cloned().collect();
        a2.push(ib);
        let mut b2: Vec<usize> = b.iter().filter(|&&i| i != ib).cloned().collect();
        b2.push(ia);
        if mixed {
            keep_momenta(c, &ab, &w0);
        }
        let mut ok = true;
        for _ in 0..4 {
            let de = e0 - c.group_energy(&[a2.clone(), b2.clone()]);
            if de.abs() < 0.01 {
                break;
            }
            if !c.give_energy(&ab, de / E0_MEV) {
                ok = false;
                break;
            }
        }
        if !ok {
            c.s.hg[ia] = save.0;
            c.s.hg[ib] = save.1;
            c.s.c[ia] = save.2;
            c.s.c[ib] = save.3;
            restore_vel(c, &ab, &vel);
            return false;
        }
        c.flip_hold = c.t + HOLD;
        c.dirty = true;
        self.flash(c);
        true
    }

    pub fn hadron_sigma(&self, c: &Ctx, a: &[usize], b: &[usize]) -> f64 {
        let wa = py_sum(a.iter().map(|&i| Q_WEIGHT[c.s.fl[i] as usize]));
        let wb = py_sum(b.iter().map(|&i| Q_WEIGHT[c.s.fl[i] as usize]));
        SIG_QQ * wa * wb
    }

    /// A baryon A and an antibaryon B regroup into three mesons.
    pub fn annihilate_bb(&mut self, c: &mut Ctx, a: &[usize], b: &[usize]) -> bool {
        let e0 = c.group_energy(&[a.to_vec(), b.to_vec()]);
        let perm = c.np.permutation(3);
        let bp: Vec<usize> = perm.iter().map(|&k| b[k]).collect();
        let ab: Vec<usize> = a.iter().chain(b.iter()).cloned().collect();
        let save: Vec<(i64, i64)> = ab.iter().map(|&i| (c.s.hg[i], c.s.c[i])).collect();
        let vel = save_vel(c, &ab);
        let w0 = c.qmass();
        let mut groups = Vec::new();
        for (&q, &qb) in a.iter().zip(bp.iter()) {
            c.s.c[qb] = c.s.c[q];
            c.bind(&[q, qb]);
            groups.push(vec![q, qb]);
        }
        keep_momenta(c, &ab, &w0);
        let mut ok = true;
        for _ in 0..4 {
            let de = e0 - c.group_energy(&groups);
            if de.abs() < 0.01 {
                break;
            }
            if !c.give_energy(&ab, de / E0_MEV) {
                ok = false;
                break;
            }
        }
        if !ok {
            for (k, &i) in ab.iter().enumerate() {
                c.s.hg[i] = save[k].0;
                c.s.c[i] = save[k].1;
            }
            restore_vel(c, &ab, &vel);
            return false;
        }
        c.flip_hold = c.t + HOLD;
        c.dirty = true;
        self.flash(c);
        true
    }

    pub fn hadron_interact(&mut self, c: &mut Ctx, a: &[usize], b: &[usize], e: f64, bimp: f64, lab: &str) {
        let sig = self.hadron_sigma(c, a, b);
        let r = (sig * 0.1 / PI).sqrt() / L0_FM * self.lumi_r(c);
        let bar = a.len() == 3 && b.len() == 3;
        let ann = bar && c.s.a[a[0]] != c.s.a[b[0]];
        let eg = fmt_g(e, 3);
        if bimp < r {
            let (ok, what) = if ann {
                let (qa, qb) = if c.s.a[a[0]] == 0 { (a, b) } else { (b, a) };
                (self.annihilate_bb(c, qa, qb), "annihilation into three strings")
            } else {
                (self.exchange(c, a, b), "color exchange, two strings")
            };
            if ok {
                inc(&mut self.stats, "had", 1);
                inc(&mut self.stats, "events", 1);
                self.new_event(c, format!("{lab} {eg} GeV → {what} (σ {sig:.0} mb)"), true);
                return;
            }
        }
        inc(&mut self.stats, "miss", 1);
        self.new_event(
            c,
            format!("{lab} {eg} GeV → passed {:.1} fm apart (σ {sig:.0} mb, reach {:.2} fm): no interaction", bimp / 10.0, r / 10.0),
            false,
        );
    }

    pub fn lumi_r(&self, c: &Ctx) -> f64 {
        if c.p.col_mode as i64 != 2 {
            return 1.0;
        }
        cpow(10.0, 0.5 * c.p.lumi.max(0.0))
    }

    pub fn vmd_parts(&self, c: &Ctx, g: &[usize]) -> Vec<(&'static str, f64, &'static [i64])> {
        let wh = py_sum(g.iter().map(|&i| Q_WEIGHT[c.s.fl[i] as usize]));
        VMD_V
            .iter()
            .map(|&(nm, f2, fls)| {
                let wv = 2.0 * Q_WEIGHT[fls[0] as usize];
                (nm, VMD_G / 137.036 / f2 * SIG_QQ * wv * wh, fls)
            })
            .collect()
    }

    /// After the photons moved: photons above E_VMD in a hadron's frame that
    /// passed within the radius of sigma(gamma h) hit it (vmd_hit).
    pub fn vmd_scan(&mut self, c: &mut Ctx, dt: f64) {
        let m = c.ph.n as usize;
        let n = c.s.n;
        if m == 0 || n == 0 {
            return;
        }
        let pm: Vec<f64> =
            (0..m).map(|k| (c.ph.px[k] * c.ph.px[k] + c.ph.py[k] * c.ph.py[k] + c.ph.pz[k] * c.ph.pz[k]).sqrt()).collect();
        let fast: Vec<usize> = (0..m).filter(|&k| pm[k] * P0_MEV > E_VMD * 0.5).collect();
        if fast.is_empty() {
            return;
        }
        let (w, h) = (c.p.w, c.p.h);
        let inh: Vec<usize> = (0..n).filter(|&i| c.s.hg[i] >= 0).collect();
        if inh.is_empty() {
            return;
        }
        // np.unique(return_index, return_inverse, return_counts)
        let mut hs: Vec<i64> = inh.iter().map(|&i| c.s.hg[i]).collect();
        hs.sort();
        hs.dedup();
        let nh = hs.len();
        let inv: Vec<usize> = inh.iter().map(|&i| hs.binary_search(&c.s.hg[i]).unwrap()).collect();
        let mut first = vec![usize::MAX; nh];
        let mut cnt = vec![0usize; nh];
        for (k, &g) in inv.iter().enumerate() {
            if first[g] == usize::MAX {
                first[g] = k;
            }
            cnt[g] += 1;
        }
        let ok: Vec<bool> = cnt.iter().map(|&k| k >= 2).collect();
        let bonded: Vec<i64> = c.bonds.iter().flat_map(|&(a, b)| [a, b]).collect();
        let rf: Vec<usize> = first.iter().map(|&k| inh[k]).collect();
        let (mut sx, mut sy, mut sz, mut su, mut sv, mut sw) =
            (vec![0.0; nh], vec![0.0; nh], vec![0.0; nh], vec![0.0; nh], vec![0.0; nh], vec![0.0; nh]);
        for (k, &i) in inh.iter().enumerate() {
            let g = inv[k];
            let r = rf[g];
            sx[g] += pymod(c.s.x[i] - c.s.x[r] + w / 2.0, w) - w / 2.0;
            sy[g] += pymod(c.s.y[i] - c.s.y[r] + h / 2.0, h) - h / 2.0;
            sz[g] += c.dz(c.s.z[i] - c.s.z[r]);
            su[g] += c.s.vx[i];
            sv[g] += c.s.vy[i];
            sw[g] += c.s.vz[i];
        }
        let cc = C_LIGHT * C_LIGHT;
        let mut hx = vec![[0.0; 3]; nh];
        let mut hu = vec![[0.0; 3]; nh];
        let mut hv = vec![[0.0; 3]; nh];
        for g in 0..nh {
            let k = cnt[g] as f64;
            let r = rf[g];
            hx[g] = [c.s.x[r] + sx[g] / k, c.s.y[r] + sy[g] / k, c.s.z[r] + sz[g] / k];
            let u = [su[g] / k, sv[g] / k, sw[g] / k];
            let gh = (1.0 + (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]) / cc).sqrt();
            hu[g] = u;
            hv[g] = [u[0] / gh, u[1] / gh, u[2] / gh];
        }
        let mut beam: i64 = -1;
        if let Some(mut cu) = self.cust.take() {
            for o in cu.objs.iter_mut() {
                if matches!(o.kind, ObjKind::Gam { .. }) {
                    beam = locate(&self.flying, c, o).map_or(-1, |g| g.0[0] as i64);
                }
            }
            self.cust = Some(cu);
        }
        let c_gam = c.fix.all.get("C_GAM");
        let mut hits = Vec::new();
        for &k in &fast {
            let dv = [c.ph.px[k] / pm[k], c.ph.py[k] / pm[k], c.ph.pz[k] / pm[k]];
            let step = c_gam * dt;
            let (x0, y0, z0) = (c.ph.x[k] - dv[0] * step, c.ph.y[k] - dv[1] * step, c.ph.z[k] - dv[2] * step);
            let mut tt = vec![0.0; nh];
            let mut b2 = vec![0.0; nh];
            let mut cand = Vec::new();
            for g in 0..nh {
                let [vx, vy, vz] = hv[g];
                let rx = pymod(hx[g][0] - vx * dt - x0 + w / 2.0, w) - w / 2.0;
                let ry = pymod(hx[g][1] - vy * dt - y0 + h / 2.0, h) - h / 2.0;
                let rz = c.dz(hx[g][2] - vz * dt - z0);
                let (qx, qy, qz) = (dv[0] * step - vx * dt, dv[1] * step - vy * dt, dv[2] * step - vz * dt);
                let s2 = qx * qx + qy * qy + qz * qz + 1e-12;
                let t = (rx * qx + ry * qy + rz * qz) / s2;
                let (ex, ey, ez) = (rx - t * qx, ry - t * qy, rz - t * qz);
                tt[g] = t;
                b2[g] = ex * ex + ey * ey + ez * ez;
                if ok[g] && t >= 0.0 && t < 1.0 && b2[g] < 1e4 {
                    cand.push(g);
                }
            }
            cand.sort_by(|&p, &q| tt[p].partial_cmp(&tt[q]).unwrap());
            for g in cand {
                let gm: Vec<usize> = inh.iter().zip(inv.iter()).filter(|(_, &v)| v == g).map(|(&i, _)| i).collect();
                if gm.iter().any(|&i| bonded.contains(&c.s.uid[i])) {
                    continue;
                }
                let u = hu[g];
                let u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
                let gg = (1.0 + u2 / cc).sqrt();
                let bd = (u[0] * dv[0] + u[1] * dv[1] + u[2] * dv[2]) / C_LIGHT;
                let e_h = pm[k] * P0_MEV * (gg - bd);
                if e_h < E_VMD {
                    continue;
                }
                let parts = self.vmd_parts(c, &gm);
                let sig = py_sum(parts.iter().map(|p| p.1));
                let lum = if k as i64 == beam { self.lumi_r(c) } else { 1.0 };
                let r = (sig * 0.1 / PI).sqrt() / L0_FM * lum;
                if b2[g] < r * r {
                    hits.push((k, gm, parts, sig, k as i64 == beam));
                    break;
                }
            }
        }
        hits.sort_by(|p, q| q.0.cmp(&p.0));
        for (k, g, parts, sig, isbeam) in hits {
            self.vmd_hit(c, k, &g, &parts, sig, isbeam);
        }
    }

    /// Photon k becomes a vector meson that swaps a quark with hadron G (or,
    /// VMD_EL of the time, flies apart from it whole).
    pub fn vmd_hit(&mut self, c: &mut Ctx, k: usize, g: &[usize], parts: &[(&'static str, f64, &'static [i64])], sig: f64, isbeam: bool) -> bool {
        let d = c.p.d;
        if c.s.n + 2 > c.p.max_n {
            return false;
        }
        let w: Vec<f64> = parts.iter().map(|p| p.1).collect();
        let ws = np_sum(&w);
        let wn: Vec<f64> = w.iter().map(|x| x / ws).collect();
        let j = searchsorted(&cumsum(&wn), c.np.random()).min(parts.len() - 1);
        let (vname, _, fls) = parts[j];
        let f = fls[(c.np.random() * fls.len() as f64) as usize % fls.len()];
        let p = [c.ph.px[k], c.ph.py[k], c.ph.pz[k]];
        let eg = norm3(&p) * P0_MEV;
        c.pack();
        let x0 = c.cross_total();
        let e0 = c.group_energy(&[g.to_vec()]) + eg + x0 * E0_MEV;
        let vel = save_vel(c, g);
        let save: Vec<(i64, i64)> = g.iter().map(|&i| (c.s.hg[i], c.s.c[i])).collect();
        let st = c.s.n;
        let col = color(&mut c.np);
        let s0 = sign(&mut c.np);
        for a in [0, 1] {
            let (x, y, z) = (c.ph.x[k], c.ph.y[k], c.ph.z[k]);
            c.add(x, y, col, a, f, s0, z);
        }
        let v = [st, st + 1];
        c.bind(&v);
        c.to_ground_size(&v);
        let m = c.species_mass(&v) * E0_MEV;
        let u = [p[0] / (m / MQ_MEV), p[1] / (m / MQ_MEV), p[2] / (m / MQ_MEV)];
        for &i in &v {
            c.s.vx[i] = u[0];
            c.s.vy[i] = u[1];
            c.s.vz[i] = if d > 0.0 { u[2] } else { 0.0 };
        }
        let elastic = c.np.random() < VMD_EL;
        let mut ok = elastic || self.exchange(c, &v, g);
        if ok {
            let idx: Vec<usize> = g.iter().chain(v.iter()).cloned().collect();
            let mut hs: Vec<i64> = idx.iter().map(|&i| c.s.hg[i]).collect();
            hs.sort();
            hs.dedup();
            let groups: Vec<Vec<usize>> = hs.iter().map(|&h| c.group_of_hg(h)).collect();
            ok = false;
            for _ in 0..6 {
                c.pack();
                let x1 = c.cross_total();
                let de = e0 - c.group_energy(&groups) - x1 * E0_MEV;
                if de.abs() < 0.05 {
                    ok = true;
                    break;
                }
                if !c.give_energy(&idx, de / E0_MEV) {
                    break;
                }
            }
        }
        if !ok {
            while c.s.n > st {
                let i = c.s.n - 1;
                c.remove(i);
            }
            for (q, &i) in g.iter().enumerate() {
                c.s.hg[i] = save[q].0;
                c.s.c[i] = save[q].1;
            }
            restore_vel(c, g, &vel);
            return false;
        }
        remove_photon(c, k);
        c.count("vmd", 1);
        c.flip_hold = c.t + HOLD;
        c.dirty = true;
        let fx = c.fx.n as usize;
        if fx < c.fx.x.len() {
            c.fx.x[fx] = c.s.x[st];
            c.fx.y[fx] = c.s.y[st];
            c.fx.t[fx] = 0.0;
            c.fx.c[fx] = 0;
            c.fx.k[fx] = c.fix.all.get("FX_ANN") as i64;
            c.fx.n = fx as i64 + 1;
        }
        if isbeam && self.cust.is_some() {
            let cu = self.cust.take().unwrap();
            let (la, lb) = cu.labs;
            let lh = if la == "γ" { lb } else { la };
            let what = if elastic {
                format!("{vname} produced, {vname} and {lh} fly apart")
            } else {
                format!("{vname} {lh} color exchange, two strings")
            };
            let lum = self.lumi_r(c);
            let lt = if lum > 1.0 { format!(", luminosity ×{}", super::col::fmt_thousands(lum * lum)) } else { String::new() };
            inc(&mut self.stats, "had", 1);
            inc(&mut self.stats, "events", 1);
            self.new_event(
                c,
                format!("{la} {lb} {} GeV → γ→{vname} (VMD): {what} (σ {:.0} μb{lt})", fmt_g(cu.e, 3), sig * 1000.0),
                true,
            );
        }
        true
    }

    /// R at npts energies from Poisson-drawn hadronic counts (no fragmentation).
    pub fn run_scan(&mut self, c: &mut Ctx, lo: f64, hi: f64, npts: usize, n_ref: f64) {
        let mut pts = Vec::new();
        for e in xsec::scan_grid(lo, hi, npts, 9) {
            let (had, _, qed) = xsec::ee_rates(e);
            if qed <= 0.0 {
                continue;
            }
            let nh = c.np.poisson(n_ref * had / qed);
            let r = nh as f64 / n_ref;
            pts.push((e, r, (nh.max(1) as f64).sqrt() / n_ref));
        }
        self.scan = Some((lo, hi, pts));
    }
}

/// Lorentz-boost the quarks ii by velocity beta (units of c): every quark's
/// proper velocity is boosted, which boosts each hadron's motion and keeps its
/// inside as it was. Fails (changing nothing) past the sim's speed limit.
pub fn boost_group(c: &mut Ctx, ii: &[usize], beta: &[f64; 3]) -> bool {
    use crate::inertia::boost_u;
    let b2 = beta[0] * beta[0] + beta[1] * beta[1] + beta[2] * beta[2];
    if b2 < 1e-30 {
        return true;
    }
    let g = 1.0 / (1.0 - b2).sqrt();
    // the frame's proper velocity, in the sim's units (C_LIGHT)
    let w = [g * beta[0] * C_LIGHT, g * beta[1] * C_LIGHT, g * beta[2] * C_LIGHT];
    let vmax = c.fix.all.get("VMAX_REL");
    let mut out = Vec::with_capacity(ii.len());
    for &i in ii {
        // sgn −1: into the box frame from a frame moving with w
        let (x, y, z) = boost_u(c.s.vx[i], c.s.vy[i], c.s.vz[i], w[0], w[1], w[2], g, -1.0);
        if x.abs() > vmax || y.abs() > vmax || z.abs() > vmax {
            return false;
        }
        out.push((x, y, if c.p.d > 0.0 { z } else { 0.0 }));
    }
    for (k, &i) in ii.iter().enumerate() {
        (c.s.vx[i], c.s.vy[i], c.s.vz[i]) = out[k];
    }
    true
}

fn save_vel(c: &Ctx, ii: &[usize]) -> Vec<[f64; 3]> {
    ii.iter().map(|&i| [c.s.vx[i], c.s.vy[i], c.s.vz[i]]).collect()
}

fn restore_vel(c: &mut Ctx, ii: &[usize], v: &[[f64; 3]]) {
    for (k, &i) in ii.iter().enumerate() {
        c.s.vx[i] = v[k][0];
        c.s.vy[i] = v[k][1];
        c.s.vz[i] = v[k][2];
    }
}

/// keep_momenta: each quark keeps its momentum w0 u under its new hadron's inertia.
pub fn keep_momenta(c: &mut Ctx, ii: &[usize], w0: &[f64]) {
    let p: Vec<[f64; 3]> = ii.iter().map(|&i| [w0[i] * c.s.vx[i], w0[i] * c.s.vy[i], w0[i] * c.s.vz[i]]).collect();
    for _ in 0..6 {
        let w = c.qmass();
        for (k, &i) in ii.iter().enumerate() {
            c.s.vx[i] = p[k][0] / w[i];
            c.s.vy[i] = p[k][1] / w[i];
            c.s.vz[i] = p[k][2] / w[i];
        }
    }
}

pub fn remove_photon(c: &mut Ctx, k: usize) {
    let m = c.ph.n as usize;
    for arr in [&mut *c.ph.x, &mut *c.ph.y, &mut *c.ph.z, &mut *c.ph.px, &mut *c.ph.py, &mut *c.ph.pz, &mut *c.ph.t] {
        arr.copy_within(k + 1..m, k);
    }
    c.ph.n = m as i64 - 1;
}


/// The ppTrig bit of a hard process of hard::processes.
pub fn trig_bit(name: &str) -> i64 {
    match name {
        "W⁺" | "W⁻" => 2,
        "Z" => 4,
        "H" => 8,
        "tt" => 16,
        _ => 0,
    }
}

/// Builds, on a background thread, the cross-section tables that the collision
/// of the protons just fired will read: the PDF set, the W/Z/H/tt processes,
/// the QCD 2 → 2 jet table and the MPI table at this √s. The first collision
/// at a new energy took ~1 s to build them inside one step (a visible freeze);
/// the protons now fly for ~2 s while they are built. Each table is a pure
/// function of √s, the cuts and the PDF set (its own fixed random numbers),
/// and the caches fill each entry once, so the physics is unchanged.
pub fn warm_pp_tables(e: f64, jet_pt: f64) {
    let _ = std::thread::Builder::new().name("pp-tables".into()).spawn(move || {
        let _ = crate::pdf::active();
        let _ = hard::processes(e);
        let _ = jets::sigma(e, jet_pt);
        let _ = super::mpi::mean_n(e, 0.0, 1.0);
    });
}


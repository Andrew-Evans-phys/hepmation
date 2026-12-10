//! Meson levels (weak::levels) made in the collider scene: a real q q̄ of the
//! sim at rest, stretched to the level's mass, which the decay engine then
//! decays by the level's own mechanisms.

use super::col::Collider;
use super::ctx::Ctx;
use super::{color, sign};
use crate::weak::levels::{self, LEVELS};
use crate::weak::tables::{Tables, FL_D, FL_U};
use std::f64::consts::PI;

impl Collider {
    /// Level k as a q q̄ at rest at `at`. Returns whether it was made.
    pub fn make_level(&mut self, c: &mut Ctx, k: usize, at: [f64; 3]) -> bool {
        let lv = &LEVELS[k];
        if c.s.n + 2 > c.p.max_n {
            return false;
        }
        let fl = if lv.fl == FL_U { if c.np.random() < 0.5 { FL_U } else { FL_D } } else { lv.fl };
        let s0 = sign(&mut c.np);
        let col = color(&mut c.np);
        let rot = c.np.random() * 2.0 * PI;
        let (ox, oy) = (2.0 * rot.cos(), 2.0 * rot.sin());
        let [x, y, z] = at;
        c.add(x + ox, y + oy, col, 0, fl, s0, z);
        c.add(x - ox, y - oy, col, 1, fl, if lv.s == 1 { s0 } else { -s0 }, z);
        let n = c.s.n;
        let ii = [n - 2, n - 1];
        c.bind(&ii);
        {
            let mut w = crate::world!(c);
            w.stretch_to_mass(&ii, lv.m);
        }
        for &i in &ii {
            c.s.vx[i] = 0.0;
            c.s.vy[i] = 0.0;
            c.s.vz[i] = 0.0;
        }
        if !lv.ground {
            let key = c.s.uid[ii[0]].min(c.s.uid[ii[1]]);
            if let Some(d) = c.dec.as_mut() {
                d.t.tags.insert(key, k);
            }
        }
        c.dirty = true;
        true
    }

    /// "Make at rest": level `name` at the vertex, logged as an event.
    pub fn make_level_event(&mut self, c: &mut Ctx, name: &str) -> bool {
        let Some(k) = levels::by_name(name) else { return false };
        if self.busy() {
            return false;
        }
        let lv = &LEVELS[k];
        let ip = self.ip(c);
        if lv.heavy() && lv.decays.iter().any(|d| matches!(d.0, levels::Dk::Strong(_))) {
            // above open flavor: the collider's c c̄ (b b̄) string, decayed at
            // once by the strong-decay engine (as in e⁺e⁻)
            let (ok, text) = self.res_strong(c, lv.name, &[], lv.m);
            if !ok {
                return false;
            }
            self.last_fire = c.t;
            self.new_event(c, format!("{} at rest → {}", lv.name, text), true);
            self.last_kind = Some("had".into());
            return true;
        }
        if !self.make_level(c, k, ip) {
            return false;
        }
        self.last_fire = c.t;
        self.new_event(c, format!("{} ({}, {}, {} MeV) at rest", lv.name, lv.quarks(), lv.jpc(), lv.m), true);
        self.last_kind = Some("had".into());
        true
    }

    /// Any hadron species of the tables (by its name, e.g. "Λc⁺", "D*⁰",
    /// "Σb*⁻"; an antibaryon with anti) at rest at the vertex in its ground
    /// state, logged as an event. Its decays are the decay engine's.
    pub fn make_species_event(&mut self, c: &mut Ctx, name: &str, anti: bool) -> bool {
        if self.busy() {
            return false;
        }
        let sp = super::col::species();
        let fl = |ch: char| "udscb".find(ch).map(|v| v as i64);
        let [x, y, z] = self.ip(c);
        let (txt, ii): (String, Vec<usize>);
        if let Some(m) = sp.mesons.iter().find(|m| m.name == name) {
            let (Some(fq), Some(fa)) = (m.quark.chars().next().and_then(fl), m.antiquark.chars().next().and_then(fl)) else {
                return false;
            };
            if c.s.n + 2 > c.p.max_n {
                return false;
            }
            let s0 = sign(&mut c.np);
            let col = color(&mut c.np);
            let rot = c.np.random() * 2.0 * PI;
            let (ox, oy) = (2.0 * rot.cos(), 2.0 * rot.sin());
            c.add(x + ox, y + oy, col, 0, fq, s0, z);
            c.add(x - ox, y - oy, col, 1, fa, if m.spin == 1 { s0 } else { -s0 }, z);
            let n = c.s.n;
            ii = vec![n - 2, n - 1];
            txt = format!("{} ({} {}\u{304}, {} MeV) at rest", m.name, m.quark, m.antiquark, m.mass_mev);
        } else if let Some(b) = sp.baryons.iter().find(|b| b.name == name) {
            let fls: Vec<i64> = b.quarks.chars().filter_map(fl).collect();
            if fls.len() != 3 || c.s.n + 3 > c.p.max_n {
                return false;
            }
            let s0 = sign(&mut c.np);
            let sps = Tables::spins_for(&fls, b.spin_type);
            let rot = c.np.random() * 2.0 * PI;
            for k in 0..3 {
                let ang = rot + k as f64 * 2.0 * PI / 3.0;
                c.add(x + 3.0 * ang.cos(), y + 3.0 * ang.sin(), k as i64, anti as i64, fls[k], s0 * sps[k], z);
            }
            let n = c.s.n;
            ii = vec![n - 3, n - 2, n - 1];
            let nm = if anti { super::col::anti_name(&b.name) } else { b.name.clone() };
            txt = format!("{nm} ({}, {} MeV) at rest", b.quarks, b.mass_mev);
        } else {
            return false;
        }
        c.bind(&ii);
        c.to_ground_size(&ii);
        for &i in &ii {
            c.s.vx[i] = 0.0;
            c.s.vy[i] = 0.0;
            c.s.vz[i] = 0.0;
        }
        c.dirty = true;
        self.last_fire = c.t;
        self.new_event(c, txt, true);
        self.last_kind = Some("had".into());
        true
    }
}

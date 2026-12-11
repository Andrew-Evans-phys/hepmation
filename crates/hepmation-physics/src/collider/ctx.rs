//! What the collider touches in the sim during one call: the particle, gluon,
//! lepton, photon and flash arrays, the counters, the gluon bonds (by uid, so
//! `pack` puts them in prm by current index as Sim._pack does), the two random
//! streams and the settings. The Python engine copies the results back.

use crate::em::leptons::Lep;
use crate::pymath::pymod;
use crate::strong::energy::{cross_total, cross_with, hadron_energy, quark_masses};
use crate::strong::env::{Env, Fixed, St};
use crate::strong::events::{Gl, Ph};
use crate::strong::kinematics::{motion_state, set_motion, Kind as MKind};
use crate::strong::numba_rng::NumbaRng;
use crate::strong::strings::{give_energy, Fx};
use hepmation_core::species::Lookup;
use hepmation_core::units::E0_MEV;

/// The settings (Sim.P) the collider reads, with Sim's defaults.
#[derive(Clone, Debug, Default)]
pub struct Params {
    pub w: f64,
    pub h: f64,
    pub d: f64,
    pub max_n: usize,
    pub m_e: f64,
    pub vmax: f64,
    pub strings: f64,
    pub flavor: f64,
    pub kinks: f64,
    pub shower: f64,
    pub isr: f64,
    pub collider: f64,
    pub col_mode: f64,
    pub col_e: f64,
    pub col_auto: f64,
    pub pp_hard: f64,
    pub pp_proc: f64,
    /// QCD jets: p⊥ min (GeV) and whether soft collisions make them at their real rate
    pub jet_pt: f64,
    pub jets: f64,
    pub jet_plane: f64,
    /// ppProc 6: which hard processes the trigger keeps (bits: 1 QCD jets,
    /// 2 W, 4 Z, 8 H, 16 t t̄), drawn by their cross sections
    pub pp_trig: f64,
    /// fixed target: beam A hits B at rest (√s is still the setting)
    pub fixed: f64,
    /// reseed the random streams from a fresh (or replayed) seed at each fire
    pub event_ids: f64,
    /// multiparton interactions on
    pub mpi: f64,
    pub col_a: f64,
    pub col_b: f64,
    pub lumi: f64,
    pub p_gam: f64,
    pub flip_rate: f64,
    /// LIFE_FMC['H'] (tests shorten it)
    pub life_h: f64,
}

pub struct Ctx<'a, 'b> {
    pub fix: &'a Fixed,
    pub lk: &'a Lookup,
    pub prm: Vec<f64>,
    pub s: St<'b>,
    pub gl: Gl<'b>,
    pub lep: Lep<'b>,
    pub ph: Ph<'b>,
    pub fx: Fx<'b>,
    pub uidc: i64,
    pub hc: i64,
    /// gluon bonds as uid pairs (Sim.bonds)
    pub bonds: Vec<(i64, i64)>,
    pub np: NumbaRng<'b>,
    pub nb: NumbaRng<'b>,
    pub t: f64,
    pub p: Params,
    pub flip_hold: f64,
    /// Sim.counts increments
    pub counts: Vec<(String, i64)>,
    pub carried: [i64; 5],
    pub esc: Vec<i64>,
    /// Decays.log entries (t, kind, text)
    pub dec_log: Vec<(f64, String, String)>,
    /// class_n / tubes_valid to be reset
    pub dirty: bool,
    pub dec: Option<DecRef<'a>>,
}

/// The decay engine's tables, for strong decays the collider starts.
pub struct DecRef<'a> {
    pub t: &'a mut crate::weak::tables::Tables<'static>,
    pub d: &'a crate::weak::tables::DecayTables,
}

/// A World (weak.rs's view of the sim) over a Ctx's arrays.
#[macro_export]
macro_rules! world {
    ($c:expr) => {
        $crate::weak::exec::World {
            e: &$crate::strong::env::Env { prm: &$c.prm, k: $c.fix, lk: $c.lk },
            s: &mut $c.s,
            gl: &mut $c.gl,
            lep: &mut $c.lep,
            ph: &mut $c.ph,
            uidc: &mut $c.uidc,
            hc: &mut $c.hc,
            osc: [0, 0],
        }
    };
}

impl<'a, 'b> Ctx<'a, 'b> {
    pub fn env(&self) -> Env<'_> {
        Env { prm: &self.prm, k: self.fix, lk: self.lk }
    }

    /// LIFE_FMC (fm/c), with the H's from the settings
    pub fn life(&self, name: &str) -> f64 {
        if name == "H" && self.p.life_h > 0.0 {
            return self.p.life_h;
        }
        super::col::life_fmc(name)
    }

    pub fn three_d(&self) -> bool {
        self.p.d > 0.0
    }

    pub fn count(&mut self, k: &str, v: i64) {
        if let Some(e) = self.counts.iter_mut().find(|e| e.0 == k) {
            e.1 += v;
        } else {
            self.counts.push((k.to_string(), v));
        }
    }

    pub fn n(&self) -> usize {
        self.s.n
    }

    /// Sim._pack: the flip hold and the bonds by current index.
    pub fn pack(&mut self) {
        let fr = if self.t < self.flip_hold { 0.0 } else { self.p.flip_rate };
        self.prm[self.fix.fliprate] = fr;
        let (pn, pb) = (self.fix.pbond_n, self.fix.pbond);
        if self.bonds.is_empty() {
            self.prm[pn] = 0.0;
            return;
        }
        let maxb = self.fix.all.get("MAXBOND") as usize;
        let n = self.s.n;
        let pos = |u: i64| (0..n).find(|&i| self.s.uid[i] == u);
        let mut keep = Vec::new();
        let mut lost = 0;
        for &(ua, ub) in &self.bonds {
            match (pos(ua), pos(ub)) {
                (Some(i), Some(j)) if keep.len() < maxb => {
                    self.prm[pb + 2 * keep.len()] = i as f64;
                    self.prm[pb + 2 * keep.len() + 1] = j as f64;
                    keep.push((ua, ub));
                }
                _ => lost += 1,
            }
        }
        if lost > 0 {
            self.count("bond_lost", lost);
        }
        self.prm[pn] = keep.len() as f64;
        self.bonds = keep;
    }

    pub fn wrapz(&self, z: f64) -> f64 {
        if self.p.d > 0.0 {
            pymod(z, self.p.d)
        } else {
            0.0
        }
    }

    /// Sim.dz
    pub fn dz(&self, d: f64) -> f64 {
        let dd = self.p.d;
        if dd <= 0.0 {
            return d * 0.0;
        }
        pymod(d + dd / 2.0, dd) - dd / 2.0
    }

    pub fn add(&mut self, x: f64, y: f64, c: i64, a: i64, fl: i64, sp: i64, z: f64) -> bool {
        if self.s.n >= self.s.x.len() {
            return false;
        }
        let mut w = world!(self);
        w.add(&mut self.np, x, y, c, a, fl, sp, z);
        self.dirty = true;
        true
    }

    pub fn remove(&mut self, i: usize) {
        let mut w = world!(self);
        w.remove(i);
        self.dirty = true;
    }

    pub fn bind(&mut self, idx: &[usize]) {
        let mut w = world!(self);
        w.bind(idx);
    }

    pub fn to_ground_size(&mut self, idx: &[usize]) {
        let mut w = world!(self);
        w.to_ground_size(idx);
    }

    pub fn ground_size(&self, idx: &[usize]) -> f64 {
        let k = self.lk.species_id(members(idx), self.s.a, self.s.fl, self.s.sp) as usize;
        if idx.len() == 2 {
            self.prm[self.fix.pgs_m + k]
        } else {
            self.prm[self.fix.all.idx("PGS_B") + k]
        }
    }

    pub fn add_lepton(&mut self, x: f64, y: f64, vx: f64, vy: f64, kd: i64, z: f64, vz: f64) -> bool {
        let mut w = world!(self);
        w.add_lepton(x, y, vx, vy, kd, z, vz)
    }

    pub fn add_photon(&mut self, x: f64, y: f64, px: f64, py: f64, z: f64, pz: f64) -> bool {
        let mut w = world!(self);
        w.add_photon(x, y, px, py, z, pz)
    }

    /// Sim.lepton_mass (quark masses)
    pub fn lepton_mass(&self, kd: i64) -> f64 {
        use crate::weak::tables::{LE_MUM, LE_MUP, LE_TAUM, LE_TAUP};
        let c = &self.fix.all;
        if kd == LE_MUM || kd == LE_MUP {
            return c.get("M_MU");
        }
        if kd == LE_TAUM || kd == LE_TAUP {
            return c.get("M_TAU");
        }
        if self.fix.table("LEPTON_Q")[kd as usize] == 0.0 {
            0.0
        } else {
            self.p.m_e
        }
    }

    pub fn hadron_energy(&self, m: [i64; 3]) -> f64 {
        hadron_energy(&self.env(), &self.s, m)
    }

    pub fn cross_with(&self, i0: usize, i1: usize) -> f64 {
        cross_with(&self.env(), &self.s, i0, i1)
    }

    pub fn cross_total(&self) -> f64 {
        cross_total(&self.env(), &self.s, self.s.n)
    }

    pub fn species_id(&self, idx: &[usize]) -> i32 {
        self.lk.species_id(members(idx), self.s.a, self.s.fl, self.s.sp)
    }

    pub fn species_mass(&self, idx: &[usize]) -> f64 {
        self.lk.species_mass(members(idx), self.s.a, self.s.fl, self.s.sp)
    }

    pub fn motion_state(&self, idx: &[usize]) -> (f64, f64, f64, f64) {
        let kd = MKind { hg: &*self.s.hg, a: &*self.s.a, fl: &*self.s.fl, sp: &*self.s.sp };
        motion_state(self.lk, idx, self.s.vx, self.s.vy, self.s.vz, &kd)
    }

    pub fn set_motion(&mut self, idx: &[usize], ek: f64, px: f64, py: f64, pz: f64) -> bool {
        let s = &mut self.s;
        let kd = MKind { hg: &*s.hg, a: &*s.a, fl: &*s.fl, sp: &*s.sp };
        set_motion(self.lk, idx, ek, px, py, pz, s.vx, s.vy, s.vz, &kd)
    }

    pub fn give_energy(&mut self, idx: &[usize], de: f64) -> bool {
        let d = self.p.d;
        give_energy(&mut self.nb, idx, self.s.vx, self.s.vy, self.s.vz, de, d)
    }

    /// Sim.qmass
    pub fn qmass(&self) -> Vec<f64> {
        let mut m = vec![1.0; self.s.x.len()];
        if self.p.strings > 0.5 && self.s.n > 0 {
            quark_masses(&self.env(), &self.s, self.s.n, &mut m);
        }
        m
    }

    /// Collider.group_energy: rest plus kinetic energy (MeV) of the groups.
    pub fn group_energy(&mut self, groups: &[Vec<usize>]) -> f64 {
        self.pack();
        let mut e = 0.0;
        for g in groups {
            e += self.hadron_energy(members(g));
            let (ek, ..) = self.motion_state(g);
            e += ek;
        }
        e * E0_MEV
    }

    /// The members of the hadron that particle i belongs to (hg order).
    pub fn group_of_hg(&self, h: i64) -> Vec<usize> {
        (0..self.s.n).filter(|&i| self.s.hg[i] == h).collect()
    }
}

/// [m0, m1, m2 or -1]
pub fn members(idx: &[usize]) -> [i64; 3] {
    [idx[0] as i64, idx[1] as i64, if idx.len() == 3 { idx[2] as i64 } else { -1 }]
}

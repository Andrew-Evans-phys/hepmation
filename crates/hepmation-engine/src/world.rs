//! The sim's state, owned by Rust: every array Sim holds (quarks, gluon
//! lines, flashes, drawn virtual pions, photons, leptons, cluster labels),
//! its counters and settings. Capacities and layouts are Sim's, so the
//! physics code (written against the arrays the Python engine shared) runs
//! on these unchanged.

use crate::consts::data;
use std::collections::HashMap;

/// Sim.P: the settings by name (the app's sliders and the presets).
#[derive(Clone, Debug, Default)]
pub struct Params(pub HashMap<String, f64>);

impl Params {
    pub fn defaults() -> Self {
        Params(data().default_p.clone())
    }
    /// P[k] (panics if missing, like the dict)
    pub fn at(&self, k: &str) -> f64 {
        *self.0.get(k).unwrap_or_else(|| panic!("setting {k} missing"))
    }
    /// P.get(k, d)
    pub fn get(&self, k: &str, d: f64) -> f64 {
        self.0.get(k).copied().unwrap_or(d)
    }
    pub fn set(&mut self, k: &str, v: f64) {
        self.0.insert(k.to_string(), v);
    }
}

/// Sim.counts: insertion-ordered counters.
#[derive(Clone, Debug, Default)]
pub struct Counts(pub Vec<(String, i64)>);

impl Counts {
    pub fn new() -> Self {
        let mut c = Counts(Vec::new());
        for k in [
            "swap", "pair", "ann", "pi_ex", "pi_abs", "delta", "pi0_gg", "gam_abs", "compton", "vmd", "gam_esc", "m1",
            "e1", "beta", "pi_weak", "nu_left", "ee_ann", "flip", "gam_x", "mu_dec", "at_lines", "at_ion", "dec_weak",
            "dec_strong", "dec_em", "alpha", "nuc_np", "nuc_gam",
        ] {
            c.0.push((k.to_string(), 0));
        }
        c
    }
    pub fn add(&mut self, k: &str, v: i64) {
        if let Some(e) = self.0.iter_mut().find(|e| e.0 == k) {
            e.1 += v;
        } else {
            self.0.push((k.to_string(), v));
        }
    }
    pub fn set(&mut self, k: &str, v: i64) {
        if let Some(e) = self.0.iter_mut().find(|e| e.0 == k) {
            e.1 = v;
        } else {
            self.0.push((k.to_string(), v));
        }
    }
    pub fn get(&self, k: &str) -> i64 {
        self.0.iter().find(|e| e.0 == k).map(|e| e.1).unwrap_or(0)
    }
}

/// One end of a drawn virtual photon: a quark (by uid) or a lepton (by kind,
/// with its last position).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VEnd {
    pub lepton: bool,
    pub id: i64,
    pub x: f64,
    pub y: f64,
}

/// A virtual photon drawn between two charges (Sim.vg): age, life, ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VPhoton {
    pub age: f64,
    pub life: f64,
    pub a: VEnd,
    pub b: VEnd,
}

#[derive(Clone, Debug, Default)]
pub struct GlBuf {
    pub a: Vec<i64>,
    pub b: Vec<i64>,
    pub t: Vec<f64>,
    pub ca: Vec<i64>,
    pub cb: Vec<i64>,
    pub n: i64,
}

#[derive(Clone, Debug, Default)]
pub struct FxBuf {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub t: Vec<f64>,
    pub c: Vec<i64>,
    pub k: Vec<i64>,
    pub n: i64,
}

#[derive(Clone, Debug, Default)]
pub struct PvBuf {
    pub x0: Vec<f64>,
    pub y0: Vec<f64>,
    pub x1: Vec<f64>,
    pub y1: Vec<f64>,
    pub t: Vec<f64>,
    pub l: Vec<f64>,
    pub k: Vec<i64>,
    pub c: Vec<i64>,
    pub q: Vec<i64>,
    pub ua: Vec<i64>,
    pub ub: Vec<i64>,
    pub n: i64,
}

#[derive(Clone, Debug, Default)]
pub struct PhBuf {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    pub px: Vec<f64>,
    pub py: Vec<f64>,
    pub pz: Vec<f64>,
    pub t: Vec<f64>,
    pub n: i64,
}

#[derive(Clone, Debug, Default)]
pub struct LepBuf {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    pub vx: Vec<f64>,
    pub vy: Vec<f64>,
    pub vz: Vec<f64>,
    pub k: Vec<i64>,
    pub n: i64,
}

#[derive(Clone, Debug, Default)]
pub struct LabBuf {
    pub label: Vec<i64>,
    pub kinds: Vec<i64>,
    pub sub: Vec<i64>,
    pub first: Vec<i64>,
    pub stats: Vec<i64>,
    pub n: usize,
}

/// The quark arrays.
#[derive(Clone, Debug, Default)]
pub struct Quarks {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    pub vx: Vec<f64>,
    pub vy: Vec<f64>,
    pub vz: Vec<f64>,
    pub c: Vec<i64>,
    pub a: Vec<i64>,
    pub fl: Vec<i64>,
    pub sp: Vec<i64>,
    pub uid: Vec<i64>,
    pub age: Vec<f64>,
    pub hg: Vec<i64>,
}

#[derive(Clone, Debug)]
pub struct World {
    pub p: Params,
    pub cap: usize,
    pub n: usize,
    pub q: Quarks,
    /// next quark id (Sim.uidc[0])
    pub uidc: i64,
    /// next hadron id (Sim.hc[0])
    pub hc: i64,
    pub near: Vec<f64>,
    pub near_j: Vec<i64>,
    pub near_n: usize,
    pub tubes_valid: bool,
    pub gl: GlBuf,
    pub fx: FxBuf,
    pub pv: PvBuf,
    pub ph: PhBuf,
    pub lep: LepBuf,
    pub out: [i64; 5],
    pub pout: [i64; 9],
    pub gout: [i64; 2],
    pub lout: Vec<i64>,
    pub hout: [i64; 5],
    pub heo: [f64; 2],
    /// leptons that left the box, by kind
    pub esc: Vec<i64>,
    pub prm: Vec<f64>,
    pub t: f64,
    pub stepc: u64,
    pub counts: Counts,
    pub vg: Vec<VPhoton>,
    /// Q x3, B x3, S, C, B' carried out through the walls
    pub carried: [i64; 5],
    pub flip_hold: f64,
    /// hadron-level clusters (bond rBond) and nucleon-level ones (rNuc)
    pub cl: LabBuf,
    pub ncl_n: LabBuf,
    pub class_n: i64,
    pub hg0: Vec<i64>,
    pub uid0: Vec<i64>,
    pub vx0: Vec<f64>,
    pub vy0: Vec<f64>,
    pub vz0: Vec<f64>,
    /// thermostat friction / noise per particle (capacity x 3)
    pub thf: Vec<f64>,
    pub thn: Vec<f64>,
    pub string_energy: f64,
    pub screen_len: f64,
    /// gluon kinks: uid pairs (Sim.bonds)
    pub bonds: Vec<(i64, i64)>,
    /// (sigmaS, alphaS) the ground tables were made for
    pub eg_key: Option<(f64, f64)>,
}

impl World {
    /// Sim(P): empty, with Sim's capacities.
    pub fn new(p: Params) -> Self {
        let cap = p.at("maxN") as usize + 8;
        let gcap = 4096.max(12 * cap);
        let fcap = 2048.max(4 * cap);
        let pcap = 1024.max(cap);
        let phcap = 2048.max(cap);
        let lcap = 2048.max(cap);
        let nlep = crate::consts::k("NLEP") as usize;
        let nstats = crate::consts::k("NSTATS") as usize;
        let lab = |n: usize| LabBuf {
            label: vec![0; n],
            kinds: vec![0; n],
            sub: vec![0; n],
            first: vec![0; n],
            stats: vec![0; nstats],
            n: 0,
        };
        World {
            p,
            cap,
            n: 0,
            q: Quarks {
                x: vec![0.0; cap],
                y: vec![0.0; cap],
                z: vec![0.0; cap],
                vx: vec![0.0; cap],
                vy: vec![0.0; cap],
                vz: vec![0.0; cap],
                c: vec![0; cap],
                a: vec![0; cap],
                fl: vec![0; cap],
                sp: vec![1; cap],
                uid: vec![0; cap],
                age: vec![0.0; cap],
                hg: vec![-1; cap],
            },
            uidc: 1,
            hc: 1,
            near: vec![1e9; cap],
            near_j: vec![-1; cap],
            near_n: 0,
            tubes_valid: false,
            gl: GlBuf { a: vec![0; gcap], b: vec![0; gcap], t: vec![0.0; gcap], ca: vec![0; gcap], cb: vec![0; gcap], n: 0 },
            fx: FxBuf { x: vec![0.0; fcap], y: vec![0.0; fcap], t: vec![0.0; fcap], c: vec![0; fcap], k: vec![0; fcap], n: 0 },
            pv: PvBuf {
                x0: vec![0.0; pcap],
                y0: vec![0.0; pcap],
                x1: vec![0.0; pcap],
                y1: vec![0.0; pcap],
                t: vec![0.0; pcap],
                l: vec![1.0; pcap],
                k: vec![0; pcap],
                c: vec![0; pcap],
                q: vec![0; pcap],
                ua: vec![0; pcap],
                ub: vec![0; pcap],
                n: 0,
            },
            ph: PhBuf {
                x: vec![0.0; phcap],
                y: vec![0.0; phcap],
                z: vec![0.0; phcap],
                px: vec![0.0; phcap],
                py: vec![0.0; phcap],
                pz: vec![0.0; phcap],
                t: vec![0.0; phcap],
                n: 0,
            },
            lep: LepBuf {
                x: vec![0.0; lcap],
                y: vec![0.0; lcap],
                z: vec![0.0; lcap],
                vx: vec![0.0; lcap],
                vy: vec![0.0; lcap],
                vz: vec![0.0; lcap],
                k: vec![0; lcap],
                n: 0,
            },
            out: [0; 5],
            pout: [0; 9],
            gout: [0; 2],
            lout: vec![0; 4 + nlep],
            hout: [0; 5],
            heo: [0.0; 2],
            esc: vec![0; nlep],
            prm: vec![0.0; crate::consts::k("NPRM_ALL") as usize],
            t: 0.0,
            stepc: 0,
            counts: Counts::new(),
            vg: Vec::new(),
            carried: [0; 5],
            flip_hold: -1.0,
            cl: lab(cap),
            ncl_n: lab(cap),
            class_n: -1,
            hg0: vec![0; cap],
            uid0: vec![0; cap],
            vx0: vec![0.0; cap],
            vy0: vec![0.0; cap],
            vz0: vec![0.0; cap],
            thf: vec![0.0; 3 * cap],
            thn: vec![0.0; 3 * cap],
            string_energy: 0.0,
            screen_len: 0.0,
            bonds: Vec::new(),
            eg_key: None,
        }
    }

    pub fn w(&self) -> f64 {
        self.p.at("W")
    }
    pub fn h(&self) -> f64 {
        self.p.at("H")
    }
    pub fn d(&self) -> f64 {
        self.p.get("D", 0.0)
    }
}

/// St over a World's quark arrays (full capacity, n live).
#[macro_export]
macro_rules! st {
    ($w:expr) => {
        hepmation_physics::strong::env::St {
            n: $w.n,
            x: &mut $w.q.x,
            y: &mut $w.q.y,
            z: &mut $w.q.z,
            vx: &mut $w.q.vx,
            vy: &mut $w.q.vy,
            vz: &mut $w.q.vz,
            c: &mut $w.q.c,
            a: &mut $w.q.a,
            fl: &mut $w.q.fl,
            sp: &mut $w.q.sp,
            hg: &mut $w.q.hg,
            uid: &mut $w.q.uid,
            age: &mut $w.q.age,
        }
    };
}

#[macro_export]
macro_rules! gl {
    ($w:expr) => {
        hepmation_physics::strong::events::Gl {
            a: &mut $w.gl.a,
            b: &mut $w.gl.b,
            t: &mut $w.gl.t,
            ca: &mut $w.gl.ca,
            cb: &mut $w.gl.cb,
            n: $w.gl.n,
        }
    };
}

#[macro_export]
macro_rules! fx {
    ($w:expr) => {
        hepmation_physics::strong::strings::Fx {
            x: &mut $w.fx.x,
            y: &mut $w.fx.y,
            t: &mut $w.fx.t,
            c: &mut $w.fx.c,
            k: &mut $w.fx.k,
            n: $w.fx.n,
        }
    };
}

#[macro_export]
macro_rules! ph {
    ($w:expr) => {
        hepmation_physics::strong::events::Ph {
            x: &mut $w.ph.x,
            y: &mut $w.ph.y,
            z: &mut $w.ph.z,
            px: &mut $w.ph.px,
            py: &mut $w.ph.py,
            pz: &mut $w.ph.pz,
            t: &mut $w.ph.t,
            n: $w.ph.n,
        }
    };
}

#[macro_export]
macro_rules! lep {
    ($w:expr) => {
        hepmation_physics::em::leptons::Lep {
            x: &mut $w.lep.x,
            y: &mut $w.lep.y,
            z: &mut $w.lep.z,
            vx: &mut $w.lep.vx,
            vy: &mut $w.lep.vy,
            vz: &mut $w.lep.vz,
            k: &mut $w.lep.k,
            n: $w.lep.n,
        }
    };
}

#[macro_export]
macro_rules! pv {
    ($w:expr) => {
        hepmation_physics::em::pions::Pv {
            x0: &mut $w.pv.x0,
            y0: &mut $w.pv.y0,
            x1: &mut $w.pv.x1,
            y1: &mut $w.pv.y1,
            t: &mut $w.pv.t,
            l: &mut $w.pv.l,
            k: &mut $w.pv.k,
            c: &mut $w.pv.c,
            q: &mut $w.pv.q,
            ua: &mut $w.pv.ua,
            ub: &mut $w.pv.ub,
            n: $w.pv.n,
        }
    };
}

#[macro_export]
macro_rules! labels {
    ($l:expr) => {
        hepmation_physics::em::pions::Labels {
            label: &mut $l.label,
            kinds: &mut $l.kinds,
            sub: &mut $l.sub,
            first: &mut $l.first,
            stats: &mut $l.stats,
        }
    };
}

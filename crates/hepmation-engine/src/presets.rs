//! Building scenes: Sim.add / spawn / launch and the presets of
//! sim.load_preset, with the Python engine's random draws (numpy's
//! default_rng(seed) for placing, its legacy stream for the depth jitter and
//! random spins), so a seed gives the same scene in both engines.

use crate::consts::{data, k};
use crate::engine::Engine;
use crate::pcg::Pcg64;
use crate::world::Params;
use crate::{gl, lep, ph, st};
use hepmation_core::units::{E0_MEV, MQ_MEV, P0_MEV};
use hepmation_physics::pymath::{cpow, pymod};
use hepmation_physics::strong::env::Env;
use hepmation_physics::strong::numba_rng::{NumbaRng, RndState};
use hepmation_physics::weak::exec::World as WWorld;
use std::f64::consts::PI;

/// sim.make_params(scale)
pub fn make_params(scale: f64) -> Params {
    let mut p = Params::defaults();
    let s = scale.sqrt();
    p.set("W", 800.0 * s);
    p.set("H", 520.0 * s);
    p.set("maxN", (700.0 * scale).round_ties_even());
    p
}

/// (name, description) of every scene
pub fn presets() -> &'static [(String, String)] {
    &data().presets
}

fn boson_static(name: &str) -> &'static str {
    match name {
        "W⁺" => "W⁺",
        "W⁻" => "W⁻",
        "Z" => "Z",
        _ => "H",
    }
}

impl Engine {
    /// Engine.load(preset, scale, seed): a new scene. Returns it with the
    /// temperature the scene cools to (plasma), if any.
    pub fn load(name: &str, scale: f64, seed: Option<u64>) -> (Engine, Option<f64>) {
        Self::load_with(name, scale, seed, &[])
    }

    /// load with some settings put in first (the app's box: preset_box and
    /// sync_height set W, H and D before the scene is built).
    pub fn load_with(name: &str, scale: f64, seed: Option<u64>, set: &[(&str, f64)]) -> (Engine, Option<f64>) {
        let d = data();
        let mut p = make_params(scale);
        for (key, v) in &d.preset_base {
            p.set(key, *v);
        }
        if let Some(pp) = d.preset_p.get(name) {
            for (key, v) in pp {
                p.set(key, *v);
            }
        }
        for (key, v) in set {
            p.set(key, *v);
        }
        let mut e = Engine::new(p);
        let s = seed.unwrap_or_else(|| {
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|t| t.as_nanos() as u64).unwrap_or(1)
        });
        if let Some(s) = seed {
            e.np = RndState::seeded(s as u32);
            e.nb = RndState::seeded(s as u32);
        } else {
            e.np = RndState::seeded(s as u32);
            e.nb = RndState::seeded((s >> 32) as u32 ^ 0x5bd1_e995);
        }
        let mut rng = Pcg64::new(s);
        let cool = e.build_preset(name, scale, &mut rng);
        e.classify();
        (e, cool)
    }

    fn build_preset(&mut self, name: &str, scale: f64, rng: &mut Pcg64) -> Option<f64> {
        let (w, h, d) = (self.w.w(), self.w.h(), self.w.d());
        let flav = self.w.p.at("flavor") > 0.5;
        let sc = |m: f64| (m * scale).round_ties_even() as usize;
        let rnd = |r: &mut Pcg64, lo: f64, hi: f64| lo + r.random() * (hi - lo);
        let rz = |r: &mut Pcg64| if d > 0.0 { rnd(r, 0.0, d) } else { 0.0 };
        let rflav = |r: &mut Pcg64| if flav { (r.random() < 0.5) as i64 } else { 0 };
        let le_em = k("LE_EM") as i64;
        let le_ep = k("LE_EP") as i64;
        let mut cool = None;
        match name {
            "soup" | "mix" | "plasma" => {
                let (nq, na) = match name {
                    "soup" => (sc(270.0), 0),
                    "mix" => (sc(180.0), sc(120.0)),
                    _ => (sc(240.0), sc(60.0)),
                };
                for (cnt, anti) in [(nq, 0), (na, 1)] {
                    for i in 0..cnt {
                        let x = rnd(rng, 0.0, w);
                        let y = rnd(rng, 0.0, h);
                        let f = rflav(rng);
                        let z = rz(rng);
                        self.add(x, y, (i % 3) as i64, anti, 0.0, 0.0, f, 0, Some(z), 0.0);
                    }
                }
                if name == "plasma" {
                    cool = Some(0.06);
                }
            }
            "nucleons" => {
                for _ in 0..sc(60.0) {
                    let x = rnd(rng, 0.0, w);
                    let y = rnd(rng, 0.0, h);
                    let z = rz(rng);
                    self.triple(rng, x, y, 0.0, 0.0, None, None, Some(z));
                }
            }
            "deuteron" => {
                self.triple(rng, w / 2.0 - 12.0, h / 2.0, 0.0, 0.0, Some(true), None, None);
                self.triple(rng, w / 2.0 + 12.0, h / 2.0, 0.0, 0.0, Some(false), None, None);
            }
            "nucleus" => self.droplet(rng, w / 2.0, h / 2.0, 20, 0.0, 0.0),
            "collide" => {
                let off = (0.25 * w).min(200.0 * scale.sqrt());
                self.droplet(rng, w / 2.0 - off, h / 2.0, 8, 3.5, 0.0);
                self.droplet(rng, w / 2.0 + off, h / 2.0 + 6.0, 8, -3.5, 0.0);
            }
            "atoms" => {
                for kk in 0..sc(12.0) {
                    let cx = rnd(rng, 40.0, w - 40.0);
                    let cy = rnd(rng, 40.0, h - 40.0);
                    let nz = match kk % 4 {
                        3 => {
                            self.droplet(rng, cx, cy, 4, 0.0, 0.0);
                            2
                        }
                        2 => {
                            self.triple(rng, cx - 11.0, cy, 0.0, 0.0, Some(true), None, None);
                            self.triple(rng, cx + 11.0, cy, 0.0, 0.0, Some(false), None, None);
                            1
                        }
                        _ => {
                            self.triple(rng, cx, cy, 0.0, 0.0, Some(true), None, None);
                            1
                        }
                    };
                    for _ in 0..nz {
                        let ang = rnd(rng, 0.0, 2.0 * PI);
                        let r = rnd(rng, 40.0, 80.0);
                        self.add_lepton(cx + r * ang.cos(), cy + r * ang.sin(), 0.0, 0.0, le_em, None, 0.0);
                    }
                }
                self.droplet(rng, w / 2.0, h / 2.0, 12, 0.0, 0.0);
                for j in 0..6 {
                    let ang = j as f64 * PI / 3.0;
                    self.add_lepton(w / 2.0 + 70.0 * ang.cos(), h / 2.0 + 70.0 * ang.sin(), 0.0, 0.0, le_em, None, 0.0);
                }
            }
            "positronium" => {
                for _ in 0..sc(8.0) {
                    let cx = rnd(rng, 60.0, w - 60.0);
                    let cy = rnd(rng, 60.0, h - 60.0);
                    let ang = rnd(rng, 0.0, 2.0 * PI);
                    let (ox, oy) = (15.0 * ang.cos(), 15.0 * ang.sin());
                    let v = rnd(rng, 0.0, 0.6);
                    self.add_lepton(cx + ox, cy + oy, -oy / 15.0 * v, ox / 15.0 * v, le_em, None, 0.0);
                    self.add_lepton(cx - ox, cy - oy, oy / 15.0 * v, -ox / 15.0 * v, le_ep, None, 0.0);
                }
                self.triple(rng, w / 2.0, h / 2.0, 0.0, 0.0, Some(true), None, None);
                self.add_lepton(w / 2.0 + 40.0, h / 2.0, 0.0, 0.0, le_em, None, 0.0);
            }
            _ => {}
        }
        cool
    }

    /// load_preset's triple: a color-neutral nucleon
    #[allow(clippy::too_many_arguments)]
    fn triple(&mut self, rng: &mut Pcg64, cx: f64, cy: f64, vx: f64, vy: f64, proton: Option<bool>, up: Option<bool>,
              cz: Option<f64>) {
        let flav = self.w.p.at("flavor") > 0.5;
        let zm = 0.5 * self.w.d();
        let rot = rng.random() * 7.0;
        let perm = rng.permutation(3);
        let proton = proton.unwrap_or_else(|| rng.random() < 0.5);
        let fls = if flav { rng.shuffled(if proton { &[0i64, 0, 1] } else { &[0i64, 1, 1] }) } else { vec![0, 0, 0] };
        let up = up.unwrap_or_else(|| rng.random() < 0.5);
        let sps = rng.shuffled(&[1i64, 1, -1]);
        let sgn = if up { 1 } else { -1 };
        for kq in 0..3 {
            let ang = rot + kq as f64 * 2.094;
            self.add(cx + 5.0 * ang.cos(), cy + 5.0 * ang.sin(), perm[kq] as i64, 0, vx, vy, fls[kq], sps[kq] * sgn,
                     Some(cz.unwrap_or(zm)), 0.0);
        }
        let n = self.w.n;
        self.bind(&[n - 3, n - 2, n - 1]);
    }

    /// load_preset's droplet: m nucleons on a sunflower spiral (a ball in 3D)
    fn droplet(&mut self, rng: &mut Pcg64, cx: f64, cy: f64, m: usize, vx: f64, vy: f64) {
        let d = self.w.d();
        let zm = 0.5 * d;
        for i in 0..m {
            let fi = i as f64;
            let (ox, oy, oz) = if d > 0.0 {
                let r = 13.5 * cpow(fi, 1.0 / 3.0);
                let ct = 2.0 * pymod(fi * 0.7548776662, 1.0) - 1.0;
                let st = (1.0 - ct * ct).max(0.0).sqrt();
                let ph = fi * 2.39996;
                (r * st * ph.cos(), r * st * ph.sin(), r * ct)
            } else {
                let (ang, r) = (fi * 2.4, 13.0 * fi.sqrt());
                (r * ang.cos(), r * ang.sin(), 0.0)
            };
            self.triple(rng, cx + ox, cy + oy, vx, vy, Some(i % 2 == 0), Some((i / 2) % 2 == 0), Some(zm + oz));
        }
    }

    // ---- Sim's editing methods ----

    pub fn wrapz(&self, z: f64) -> f64 {
        let d = self.w.d();
        if d > 0.0 {
            pymod(z, d)
        } else {
            0.0
        }
    }

    pub fn zmid(&self) -> f64 {
        0.5 * self.w.d()
    }

    /// Sim.add: one quark (spin 0 = random)
    #[allow(clippy::too_many_arguments)]
    pub fn add(&mut self, x: f64, y: f64, c: i64, anti: i64, vx: f64, vy: f64, flav: i64, spin: i64, z: Option<f64>,
               vz: f64) -> bool {
        let w = &mut self.w;
        if w.n >= w.cap {
            return false;
        }
        let i = w.n;
        let (ww, hh, d) = (w.w(), w.h(), w.d());
        let mut np = NumbaRng { st: &mut self.np };
        w.q.x[i] = pymod(x, ww);
        w.q.y[i] = pymod(y, hh);
        let jit = if d > 0.0 { 1.5 * (np.random() - 0.5) } else { 0.0 };
        let z0 = z.unwrap_or(0.5 * d) + jit;
        w.q.z[i] = if d > 0.0 { pymod(z0, d) } else { 0.0 };
        w.q.vx[i] = vx;
        w.q.vy[i] = vy;
        w.q.vz[i] = if d > 0.0 { vz } else { 0.0 };
        w.q.c[i] = c;
        w.q.a[i] = (anti != 0) as i64;
        w.q.fl[i] = flav;
        w.q.sp[i] = if spin != 0 { spin } else if np.random() < 0.5 { 1 } else { -1 };
        w.q.uid[i] = w.uidc;
        w.uidc += 1;
        w.q.age[i] = 0.0;
        w.q.hg[i] = -1;
        w.n += 1;
        w.class_n = -1;
        true
    }

    /// Sim.bind
    pub fn bind(&mut self, idx: &[usize]) {
        let w = &mut self.w;
        for &i in idx {
            w.q.hg[i] = w.hc;
        }
        w.hc += 1;
    }

    pub fn add_lepton(&mut self, x: f64, y: f64, vx: f64, vy: f64, kind: i64, z: Option<f64>, vz: f64) -> bool {
        let z = self.wrapz(z.unwrap_or(self.zmid()));
        let w = &mut self.w;
        let m = w.lep.n as usize;
        if m >= w.lep.x.len() {
            return false;
        }
        w.lep.x[m] = pymod(x, w.w());
        w.lep.y[m] = pymod(y, w.h());
        w.lep.z[m] = z;
        w.lep.vx[m] = vx;
        w.lep.vy[m] = vy;
        w.lep.vz[m] = if w.d() > 0.0 { vz } else { 0.0 };
        w.lep.k[m] = kind;
        w.lep.n += 1;
        true
    }

    pub fn add_photon(&mut self, x: f64, y: f64, px: f64, py: f64, z: Option<f64>, pz: f64) -> bool {
        let z = self.wrapz(z.unwrap_or(self.zmid()));
        let w = &mut self.w;
        let m = w.ph.n as usize;
        if m >= w.ph.x.len() {
            return false;
        }
        w.ph.x[m] = pymod(x, w.w());
        w.ph.y[m] = pymod(y, w.h());
        w.ph.z[m] = z;
        w.ph.px[m] = px;
        w.ph.py[m] = py;
        w.ph.pz[m] = if w.d() > 0.0 { pz } else { 0.0 };
        w.ph.t[m] = 0.0;
        w.ph.n += 1;
        true
    }

    /// Sim.to_ground_size
    pub fn to_ground_size(&mut self, idx: &[usize]) {
        self.ground_energies();
        let w = &mut self.w;
        let prm = w.prm.clone();
        let env = Env { prm: &prm, k: &self.fix, lk: &crate::engine::builtin().1 };
        let mut s = st!(w);
        let mut g = gl!(w);
        let mut l = lep!(w);
        let mut p = ph!(w);
        let (mut u, mut h) = (w.uidc, w.hc);
        let mut wd = WWorld { e: &env, s: &mut s, gl: &mut g, lep: &mut l, ph: &mut p, uidc: &mut u, hc: &mut h,
                              osc: [0, 0] };
        wd.to_ground_size(idx);
    }

    /// Sim.spawn: a named hadron, lepton, photon or boson at (x, y), at rest
    /// (a photon flies off with momentum pGam). Returns particles added.
    pub fn spawn(&mut self, name: &str, x: f64, y: f64, z: Option<f64>, anti: bool) -> usize {
        let d = data();
        let mut np = NumbaRng { st: &mut self.np };
        let s0: i64 = if np.random() < 0.5 { 1 } else { -1 };
        let strings = self.w.p.get("strings", 0.0) > 0.5;
        if let Some(nm) = d.boson_spawn.get(name) {
            if !strings || self.w.p.at("flavor") < 0.5 {
                return 0;
            }
            let mut nm = nm.as_str();
            if anti && (nm == "W⁺" || nm == "W⁻") {
                nm = if nm == "W⁺" { "W⁻" } else { "W⁺" };
            }
            let nm = boson_static(nm);
            let (bx, by) = (pymod(x, self.w.w()), pymod(y, self.w.h()));
            let bz = z.unwrap_or(self.zmid());
            self.col_op(|col, c| col.add_boson(c, nm, bx, by, bz, [0.0, 0.0, 0.0]));
            return 1;
        }
        if let Some(&kd) = d.lepton_spawn.get(name) {
            let kd = if anti { crate::consts::table("LEPTON_CONJ")[kd as usize] as i64 } else { kd };
            return self.add_lepton(x, y, 0.0, 0.0, kd, z, 0.0) as usize;
        }
        if name == "gamma" {
            let ang = np.random() * 2.0 * PI;
            let e = self.w.p.at("pGam");
            return self.add_photon(x, y, e * ang.cos(), e * ang.sin(), z, 0.0) as usize;
        }
        let rot = np.random() * 2.0 * PI;
        if let Some((ab, fls, sps)) = d.baryon_spawn.get(name) {
            if (self.w.n + 3) as f64 > self.w.p.at("maxN") {
                return 0;
            }
            let ab = ab ^ anti as i64;
            let sps: Vec<i64> = sps.iter().map(|v| s0 * v).collect();
            let order = np.permutation(3);
            let fls: Vec<i64> = order.iter().map(|&o| fls[o]).collect();
            let sps: Vec<i64> = order.iter().map(|&o| sps[o]).collect();
            for kq in 0..3 {
                let ang = rot + kq as f64 * 2.0 * PI / 3.0;
                self.add(x + 5.0 * ang.cos(), y + 5.0 * ang.sin(), kq as i64, ab, 0.0, 0.0, fls[kq], sps[kq], z, 0.0);
            }
            let n = self.w.n;
            self.bind(&[n - 3, n - 2, n - 1]);
            if strings {
                self.to_ground_size(&[n - 3, n - 2, n - 1]);
            }
            return 3;
        }
        let Some(&(fq, fa, aligned)) = d.meson_spawn.get(name) else { return 0 };
        if (self.w.n + 2) as f64 > self.w.p.at("maxN") {
            return 0;
        }
        let mut np = NumbaRng { st: &mut self.np };
        let (fq, fa) = if fq < 0 {
            let f = (np.random() < 0.5) as i64;
            (f, f)
        } else {
            (fq, fa)
        };
        let col = ((np.random() * 3.0) as i64) % 3;
        let (ox, oy) = (4.0 * rot.cos(), 4.0 * rot.sin());
        let ab = anti as i64;
        self.add(x + ox, y + oy, col, ab, 0.0, 0.0, fq, s0, z, 0.0);
        self.add(x - ox, y - oy, col, 1 - ab, 0.0, 0.0, fa, if aligned { s0 } else { -s0 }, z, 0.0);
        let n = self.w.n;
        self.bind(&[n - 2, n - 1]);
        if strings {
            self.to_ground_size(&[n - 2, n - 1]);
        }
        2
    }

    /// Sim.launch: spawn moving along (dx, dy, dz) with kinetic energy t_mev.
    #[allow(clippy::too_many_arguments)]
    pub fn launch(&mut self, name: &str, x: f64, y: f64, dx: f64, dy: f64, t_mev: f64, anti: bool, z: Option<f64>,
                  dz: f64) -> usize {
        let dd = (dx * dx + dy * dy + dz * dz).sqrt();
        if dd <= 0.0 {
            return self.spawn(name, x, y, z, anti);
        }
        let (ux, uy) = (dx / dd, dy / dd);
        let uz = if self.w.d() <= 0.0 { 0.0 } else { dz / dd };
        if name == "gamma" {
            let p = t_mev / P0_MEV;
            return self.add_photon(x, y, p * ux, p * uy, z, p * uz) as usize;
        }
        if data().boson_spawn.contains_key(name) {
            let f0 = self.col.flying.len();
            if self.spawn(name, x, y, z, anti) == 0 {
                return 0;
            }
            let (id, m) = (self.col.flying[f0].id, self.col.flying[f0].m);
            let p = (t_mev * t_mev + 2.0 * t_mev * m).sqrt();
            self.col_op(|col, c| col.set_boson_p(c, id, [p * ux, p * uy, p * uz]));
            return 1;
        }
        let (n0, m0) = (self.w.n, self.w.lep.n as usize);
        let kk = self.spawn(name, x, y, z, anti);
        if kk == 0 {
            return 0;
        }
        let w = &mut self.w;
        if w.lep.n as usize > m0 {
            let kd = w.lep.k[m0];
            let v = if crate::consts::table("LEPTON_Q")[kd as usize] == 0.0 {
                k("C_NU")
            } else {
                let lm = self.lepton_mass(kd);
                let mm = lm * MQ_MEV;
                let p = (t_mev * t_mev + 2.0 * t_mev * mm).sqrt();
                (p / P0_MEV / lm).min(self.w.p.at("vmax"))
            };
            let w = &mut self.w;
            w.lep.vx[m0] = v * ux;
            w.lep.vy[m0] = v * uy;
            w.lep.vz[m0] = v * uz;
            return kk;
        }
        let mut idx: Vec<usize> = (n0..w.n).collect();
        idx.sort_by_key(|&i| w.q.a[i]);
        let mem = [idx[0] as i64, idx[1] as i64, if idx.len() == 3 { idx[2] as i64 } else { -1 }];
        let mm = crate::engine::builtin().1.species_mass(mem, &w.q.a, &w.q.fl, &w.q.sp) * E0_MEV;
        let p = (t_mev * t_mev + 2.0 * t_mev * mm).sqrt();
        let u = (p / P0_MEV / (mm / MQ_MEV)).min(w.p.at("vmax"));
        for i in n0..w.n {
            w.q.vx[i] = u * ux;
            w.q.vy[i] = u * uy;
            w.q.vz[i] = u * uz;
        }
        kk
    }

    /// Sim.lepton_mass (quark masses)
    pub fn lepton_mass(&self, kd: i64) -> f64 {
        if kd == k("LE_MUM") as i64 || kd == k("LE_MUP") as i64 {
            return k("M_MU");
        }
        if kd == k("LE_TAUM") as i64 || kd == k("LE_TAUP") as i64 {
            return k("M_TAU");
        }
        if crate::consts::table("LEPTON_Q")[kd as usize] == 0.0 {
            0.0
        } else {
            self.w.p.at("mE")
        }
    }

    /// Sim.classify (string-flip model): clusters within rBond, and the hadrons.
    pub fn classify(&mut self) {
        use hepmation_physics::em::pions::{classify, hadron_labels};
        self.pack();
        let w = &mut self.w;
        let rb = w.p.at("rBond");
        let prm = w.prm.clone();
        let env = Env { prm: &prm, k: &self.fix, lk: &crate::engine::builtin().1 };
        let s = st!(w);
        let mut lb = crate::labels!(w.cl);
        w.cl.n = classify(&env, &s, rb, &mut lb);
        let mut lb = crate::labels!(w.ncl_n);
        w.ncl_n.n = hadron_labels(&env, &s, &mut lb);
        w.class_n = w.n as i64;
    }
}

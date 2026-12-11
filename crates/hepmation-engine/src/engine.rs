//! The whole simulation step in Rust: Sim.step and the schedules around it
//! (atoms, decays, nuclear decays, the collider, the drawn virtual photons),
//! in the order and with the random draws of the Python engine under
//! QCD_PHYS=rust, so the two can be checked against each other bit for bit.
//!
//! Random numbers: `nb` is the state Numba's kernels drew from (the strong,
//! electromagnetic and pion processes), `np` numpy's legacy global state (the
//! atoms, decays, collider and drawing extras). Both are Mersenne Twister
//! states in Numba's rnd_state_t layout.

use crate::consts::{data, fixed, k, table};
use crate::world::{Params, VEnd, VPhoton, World};
use crate::{fx, gl, labels, lep, ph, pv, st};
use hepmation_core::species::{Lookup, Species};
use hepmation_core::units::{E0_MEV, P0_MEV};
use hepmation_physics::collider::col::Collider;
use hepmation_physics::collider::ctx::{Ctx, DecRef, Params as ColParams};
use hepmation_physics::em;
use hepmation_physics::em::atoms::{APh, Atoms, Bound, Nuc, Nuclei};
use hepmation_physics::hadron::{hadron_forces, HadronParams};
use hepmation_physics::inertia::{Inertia, Start};
use hepmation_physics::motion::{Motion, MotionParams, Particles};
use hepmation_physics::pymath::{np_sum, pymod};
use hepmation_physics::strong::energy::{hadron_energy, local_energy};
use hepmation_physics::strong::env::{Env, Fixed, St};
use hepmation_physics::strong::events::{step_events, Extra};
use hepmation_physics::strong::flips::hadron_ac;
use hepmation_physics::strong::kinematics::{motion_state, Kind as MKind};
use hepmation_physics::strong::kinks;
use hepmation_physics::strong::numba_rng::{NumbaRng, RndState};
use hepmation_physics::strong::strings::hadron_ef_keep;
use hepmation_physics::weak::exec::World as WWorld;
use hepmation_physics::weak::mixing::{b_plan, kaon_plan, Cx, MixCfg};
use hepmation_physics::weak::runtime::{plan, run_job, Job, JobOut, Params as DecParams};
use hepmation_physics::weak::tables::{build, Channel, DecayTables, Rates, Tables};
use std::collections::{HashMap, HashSet, VecDeque};

/// The built-in species and their lookup (static, as the decay tables borrow them).
pub fn builtin() -> &'static (Species, Lookup) {
    static B: std::sync::OnceLock<(Species, Lookup)> = std::sync::OnceLock::new();
    B.get_or_init(|| {
        let sp = Species::builtin();
        let lk = Lookup::new(&sp);
        (sp, lk)
    })
}

/// weak.Decays' state: tables, the excited-split thresholds, this step's jobs,
/// the neutral K and B states.
pub struct DecayRt {
    pub t: Tables<'static>,
    pub d: DecayTables,
    pub thr: HashMap<(i64, i64), f64>,
    pub jobs: Vec<Job>,
    pub key: [f64; 4],
}

/// Atoms: bound leptons, atomic photons, the nuclei found this step.
#[derive(Default)]
pub struct AtomState {
    pub at: Atoms,
    /// nuclei: x y z Z A r anti
    pub nuc: Vec<(f64, f64, f64, i64, i64, f64, bool)>,
    pub mu: Vec<i64>,
    pub mk: Vec<i64>,
    pub mi: Vec<i64>,
    pub uid_nuc: HashMap<i64, i64>,
    pub lines: i64,
    pub absorbed: i64,
    pub ionized: i64,
    pub escaped: i64,
}

impl AtomState {
    fn nucleus_of(&self, b: &Bound) -> i64 {
        self.uid_nuc.get(&b.uid).copied().unwrap_or(-1)
    }
}

/// The engine: the state plus everything that persists between steps.
pub struct Engine {
    pub w: World,
    pub fix: Fixed,
    pub motion: Motion,
    pub inertia: Inertia,
    pub hadron: HadronParams,
    pub dec: Option<DecayRt>,
    pub kst: HashMap<(i64, i64), [Cx; 2]>,
    pub bst: HashMap<(i64, i64), (i64, f64)>,
    pub mix: MixCfg,
    pub col: Collider,
    pub atoms: AtomState,
    /// Decays.log (deque maxlen 6): (t, kind, text)
    pub log: VecDeque<(f64, String, String)>,
    /// Numba's random state (the kernels' draws)
    pub nb: Box<RndState>,
    /// numpy's legacy global state (atoms, decays, collider, drawing)
    pub np: Box<RndState>,
    /// LIFE_FMC['H'] override (tests shorten it); 0 = the table's
    pub life_h: f64,
    /// the last collision's seed and ID (event_id.rs)
    pub last_event_seed: Option<u32>,
    pub last_event_id: Option<String>,
}

fn lookup() -> &'static Lookup {
    &builtin().1
}

impl Engine {
    pub fn new(p: Params) -> Self {
        let fix = fixed();
        let mut hadron = HadronParams::default();
        hadron.mes_hf = table("MES_HF").to_vec();
        hadron.bar_hf = table("BAR_HF").to_vec();
        Engine {
            w: World::new(p),
            fix,
            motion: Motion::new(),
            inertia: Inertia::new(),
            hadron,
            dec: None,
            kst: HashMap::new(),
            bst: HashMap::new(),
            // as the Python binding starts it: filled by the first kaon and B steps
            mix: MixCfg { k0: -1, k0b: -1, b_partner: HashMap::new(), x_b: HashMap::new(), cpv: true },
            col: Collider::new(),
            atoms: AtomState::default(),
            log: VecDeque::new(),
            nb: RndState::seeded(0),
            np: RndState::seeded(0),
            life_h: 0.0,
            last_event_seed: None,
            last_event_id: None,
        }
    }

    pub fn log_push(&mut self, kind: &str, text: String) {
        if self.log.len() == 6 {
            self.log.pop_front();
        }
        self.log.push_back((self.w.t, kind.to_string(), text));
    }

    // ---- packing the settings (Sim._pack) ----

    /// Sim.ground_energies
    pub fn ground_energies(&mut self) {
        use hepmation_physics::strong::ground::{ground_energy, species_ground};
        let w = &mut self.w;
        let key = (w.p.at("sigmaS"), w.p.at("alphaS"));
        if w.eg_key != Some(key) {
            let zp = k("KZP") * (k("HBAR") * k("HBAR"));
            let ac = key.1 * k("HBARC");
            let f = &self.fix;
            species_ground(f, key.0, ac, zp, f.table("MES_HF"), f.table("BAR_HF"), &mut w.prm);
            let (gm, gb) = (ground_energy(f, key.0, ac, zp, false), ground_energy(f, key.0, ac, zp, true));
            w.p.set("eGM", gm);
            w.p.set("eGB", gb);
            w.eg_key = Some(key);
        }
    }

    /// Sim._pack
    pub fn pack(&mut self) {
        self.ground_energies();
        let w = &mut self.w;
        w.p.set("stepc", w.stepc as f64);
        for (i, key) in data().param_order.iter().enumerate() {
            w.prm[i] = w.p.at(key);
        }
        if w.t < w.flip_hold {
            let i = data().param_order.iter().position(|s| s == "flipRate").unwrap();
            w.prm[i] = 0.0;
        }
        Self::pack_bonds(w);
    }

    /// Sim.pack_bonds
    pub fn pack_bonds(w: &mut World) {
        let (pn, pb) = (k("PBOND_N") as usize, k("PBOND") as usize);
        if w.bonds.is_empty() {
            w.prm[pn] = 0.0;
            return;
        }
        let n = w.n;
        let mut pos: HashMap<i64, usize> = HashMap::with_capacity(n);
        for i in 0..n {
            pos.insert(w.q.uid[i], i);
        }
        let maxb = k("MAXBOND") as usize;
        let mut keep = Vec::new();
        let mut lost = 0;
        for &(ua, ub) in &w.bonds {
            match (pos.get(&ua), pos.get(&ub)) {
                (Some(&i), Some(&j)) if keep.len() < maxb => {
                    w.prm[pb + 2 * keep.len()] = i as f64;
                    w.prm[pb + 2 * keep.len() + 1] = j as f64;
                    keep.push((ua, ub));
                }
                _ => lost += 1,
            }
        }
        for _ in 0..lost {
            w.counts.add("bond_lost", 1);
        }
        w.prm[pn] = keep.len() as f64;
        w.bonds = keep;
    }

    // ---- the step ----

    /// Sim.substeps
    pub fn substeps(&self, dt: f64) -> usize {
        let w = &self.w;
        let n = w.n;
        if n < 2 || w.p.get("thermo", 0.0) as i64 != k("TH_OFF") as i64 {
            return 1;
        }
        let mut idx: Vec<usize> = (0..n).filter(|&i| w.q.hg[i] >= 0).collect();
        if idx.len() < 2 {
            return 1;
        }
        let c2 = k("C_LIGHT") * k("C_LIGHT");
        let u2 = |i: usize| w.q.vx[i] * w.q.vx[i] + w.q.vy[i] * w.q.vy[i] + w.q.vz[i] * w.q.vz[i];
        let umax = idx.iter().map(|&i| u2(i)).fold(f64::NEG_INFINITY, |a, b| if b > a || b.is_nan() { b } else { a });
        if umax <= 3.0 * c2 {
            return 1;
        }
        idx.sort_by_key(|&i| w.q.hg[i]);
        let v: Vec<[f64; 3]> = idx
            .iter()
            .map(|&i| {
                let g = (1.0 + u2(i) / c2).sqrt();
                [w.q.vx[i] / g, w.q.vy[i] / g, w.q.vz[i] / g]
            })
            .collect();
        let mut vrel = k("C_LIGHT");
        let mut best: Option<f64> = None;
        for t in 1..idx.len() {
            if w.q.hg[idx[t]] == w.q.hg[idx[t - 1]] {
                let d = |c: usize| (v[t][c] - v[t - 1][c]) * (v[t][c] - v[t - 1][c]);
                let dv2 = d(0) + d(1) + d(2);
                best = Some(match best {
                    Some(b) if !(dv2 > b) => b,
                    _ => dv2,
                });
            }
        }
        if let Some(b) = best {
            vrel = vrel.max(b.sqrt());
        }
        let s = &data().sim;
        ((dt * vrel / s.sub_len).ceil() as usize).clamp(1, s.nsub_max)
    }

    /// Sim.step
    pub fn step(&mut self, dt: f64) {
        let sc = &data().sim;
        self.ground_energies();
        self.pack();
        let sfm = self.w.p.get("strings", 0.0) > 0.5;
        let nsub = if sfm { self.substeps(dt) } else { 1 };
        let dts = dt / nsub as f64;
        let mut n_start = 0;
        for s_ in 0..nsub {
            let mut n0 = self.w.n;
            if s_ > 0 {
                self.pack();
            }
            if sfm && n0 > 0 {
                self.hadron_step(dts, n0);
                let w = &mut self.w;
                w.string_energy = w.heo[0];
                w.screen_len = w.heo[1];
                n0 = w.hout[0] as usize;
                w.counts.add("flip", w.hout[1]);
                w.counts.add("pair", w.hout[3]);
            }
            n_start = n0;
            if sfm && n0 > 0 {
                let w = &mut self.w;
                w.hg0[..n0].copy_from_slice(&w.q.hg[..n0]);
                w.uid0[..n0].copy_from_slice(&w.q.uid[..n0]);
                w.vx0[..n0].copy_from_slice(&w.q.vx[..n0]);
                w.vy0[..n0].copy_from_slice(&w.q.vy[..n0]);
                w.vz0[..n0].copy_from_slice(&w.q.vz[..n0]);
            }
            assert!(sfm, "the native engine runs the string-flip model only");
            self.motion_step(dts, n0);
            let w = &mut self.w;
            w.n = w.out[0] as usize;
            if !w.bonds.is_empty() {
                Self::pack_bonds(w);
            }
            w.counts.add("swap", w.out[1]);
            w.counts.add("pair", w.out[2]);
            w.counts.add("ann", w.out[3]);
            w.tubes_valid = w.out[4] != 0;
            w.near_n = n0;
            if s_ < nsub - 1 && sfm && n_start > 0 && self.w.n > 0 {
                self.apply_inertia(n_start);
            }
        }
        if self.w.lep.n > 0 {
            self.lepton_step(dt);
        }
        if sfm && self.w.stepc % sc.atom_every == 0 {
            self.atoms_step(dt * sc.atom_every as f64);
            let (l, i) = (self.atoms.lines, self.atoms.ionized);
            self.w.counts.set("at_lines", l);
            self.w.counts.set("at_ion", i);
        }
        if sfm && self.w.stepc % sc.phx_every == 0 {
            self.photon_exchange(dt * sc.phx_every as f64);
        }
        self.age_pions(dt);
        if sfm && n_start > 0 && self.w.n > 0 {
            self.apply_inertia(n_start);
        }
        if self.w.ph.n > 0 {
            self.photon_step(dt);
        }
        if self.w.ph.n > 0 && self.w.n > 0 && self.w.p.at("flavor") > 0.5 && self.w.p.get("strings", 1.0) > 0.5 {
            self.col_op(|col, c| col.vmd_scan(c, dt));
        }
        if self.w.p.at("flavor") > 0.5 && self.w.n > 0 && self.w.stepc % sc.pion_every == 0 {
            self.pion_step(dt * sc.pion_every as f64);
        }
        if sfm && self.w.p.at("flavor") > 0.5 && self.w.stepc % sc.dec_every == 0 {
            self.decays_step(dt * sc.dec_every as f64);
            self.nuclear_step(dt * sc.dec_every as f64);
        }
        if sfm && !self.w.bonds.is_empty() {
            self.bond_step();
        }
        if sfm && self.w.p.get("collider", 0.0) > 0.5 {
            self.col_op(|col, c| col.step(c, dt));
        } else if sfm {
            self.col_op(|col, c| col.free_step(c, dt));
        }
        self.w.stepc += 1;
        self.w.t += dt;
    }

    /// hadron_kernel: flips and formation (A-C), forces inside hadrons (D),
    /// loose-color strings and breaking (E-F).
    fn hadron_step(&mut self, dt: f64, n0: usize) {
        let w = &mut self.w;
        w.hout[..4].copy_from_slice(&[n0 as i64, 0, 0, 0]);
        w.heo = [0.0, 0.0];
        let lk = lookup();
        let env = Env { prm: &w.prm, k: &self.fix, lk };
        let mut rng = NumbaRng { st: &mut self.nb };
        let mut s = St { n: n0, ..st!(w) };
        let g = hadron_ac(&env, &mut s, &mut rng, &mut w.hc, dt);
        if n0 == 0 {
            return;
        }
        let prm = &w.prm;
        let hp = &mut self.hadron;
        hp.w = prm[self.fix.pw];
        hp.h = prm[self.fix.ph];
        hp.d = prm[self.fix.pd];
        hp.sig = prm[self.fix.sigmas];
        hp.ac = prm[self.fix.alphas] * k("HBARC");
        hp.zp = k("KZP") * k("HBAR") * k("HBAR");
        hp.eps_q2 = k("EPS_Q2");
        hp.dmin2 = k("DMIN2");
        hp.r_hfs = k("R_HFS");
        let r = k("RC_HF") * k("RC_HF");
        hp.rc_hf4 = r * r;
        let rows: Vec<[i64; 3]> = g.hm.iter().take(g.nh).copied().collect();
        hadron_forces(hp, lk, &rows, &w.q.x, &w.q.y, &w.q.z, &mut w.q.vx, &mut w.q.vy, &mut w.q.vz, &w.q.a, &w.q.fl,
                      &w.q.sp, dt);
        let env = Env { prm: &w.prm, k: &self.fix, lk };
        let mut s = St { n: n0, ..st!(w) };
        let mut f = fx!(w);
        let keep: HashSet<i64> = match self.dec.as_ref() {
            Some(d) if !d.t.tags.is_empty() => {
                let tagged: HashSet<i64> = d.t.tags.keys().copied().collect();
                let mut k = HashSet::new();
                for r_ in &rows {
                    if r_[2] < 0 && r_[0] >= 0 && r_[1] >= 0 {
                        let (u0, u1) = (s.uid[r_[0] as usize], s.uid[r_[1] as usize]);
                        if tagged.contains(&u0.min(u1)) {
                            k.insert(u0);
                            k.insert(u1);
                        }
                    }
                }
                k
            }
            _ => HashSet::new(),
        };
        let r = hadron_ef_keep(&env, &mut s, &mut rng, &mut f, &mut w.hc, &mut w.uidc, &rows, g.nh, dt, &keep);
        w.fx.n = f.n;
        w.hout[0] = r.n as i64;
        w.hout[1] = g.nflip as i64;
        w.hout[2] = g.nform as i64;
        w.hout[3] = r.nbrk as i64;
        w.hout[4] = r.nvac as i64;
        w.heo = r.eo;
    }

    /// forces and motion, then the step's random events
    fn motion_step(&mut self, dt: f64, n0: usize) {
        let w = &mut self.w;
        let prm = &w.prm;
        let f = &self.fix;
        let mp = MotionParams {
            w: prm[f.pw],
            h: prm[f.ph],
            d: prm[f.pd],
            rc: prm[f.rc],
            r0: prm[f.r0],
            core: prm[f.core],
            pauli: prm[f.pauli],
            rpauli: prm[f.rpauli],
            rswap: prm[k("RSWAP") as usize],
            rann: prm[k("RANN") as usize],
            alphas: prm[f.alphas],
            gamma: prm[k("GAMMA") as usize],
            temp: prm[f.temp],
            rdpd: prm[k("RDPD") as usize],
            vmax: prm[k("VMAX") as usize],
            thermo: prm[k("THERMO") as usize] as i64,
            flavor: prm[f.flavor] > 0.5,
            stepc: prm[k("STEPC") as usize] as i64,
            sigmas: prm[f.sigmas],
            hbarc: k("HBARC"),
            eps_q2: k("EPS_Q2"),
            g_dpd: k("G_DPD"),
            c_light: k("C_LIGHT"),
            sig_adj: k("SIG_ADJ"),
            eps_bond: k("EPS_BOND"),
            cvx: f.cvx,
            cvy: f.cvy,
        };
        let nb = prm[f.pbond_n] as usize;
        let bonds: Vec<(i64, i64)> = (0..nb).map(|b| (prm[f.pbond + 2 * b] as i64, prm[f.pbond + 2 * b + 1] as i64)).collect();
        {
            let q = &mut w.q;
            let mut p = Particles {
                x: &mut q.x[..n0],
                y: &mut q.y[..n0],
                z: &mut q.z[..n0],
                vx: &mut q.vx[..n0],
                vy: &mut q.vy[..n0],
                vz: &mut q.vz[..n0],
                c: &q.c[..n0],
                a: &q.a[..n0],
                fl: &q.fl[..n0],
                sp: &q.sp[..n0],
                hg: &q.hg[..n0],
                age: &mut q.age[..n0],
                thf: &mut w.thf[..3 * n0],
                thn: &mut w.thn[..3 * n0],
                near: &mut w.near[..n0],
                near_j: &mut w.near_j[..n0],
            };
            self.motion.step(&mut p, n0, &mp, &bonds, dt);
        }
        let env = Env { prm: &w.prm, k: &self.fix, lk: lookup() };
        let mut rng = NumbaRng { st: &mut self.nb };
        let mut s = St { n: n0, ..st!(w) };
        let mut ex = Extra { near: &mut w.near, near_j: &w.near_j, thf: &mut w.thf, thn: &mut w.thn };
        let mut g = gl!(w);
        let mut fxs = fx!(w);
        let mut phs = ph!(w);
        let m = &mut self.motion;
        let (ci, cj, cf) = (m.cand_i.clone(), m.cand_j.clone(), m.cand_f.clone());
        let mut mid = |s: &mut St, ex: &mut Extra, rng: &mut NumbaRng| {
            m.integrate_langevin(s.x, s.y, s.z, s.vx, s.vy, s.vz, s.age, ex.thf, ex.thn, rng);
        };
        let r = step_events(&env, &mut s, &mut rng, &mut ex, &mut g, &mut fxs, &mut phs, &mut w.uidc, &ci, &cj, &cf, dt,
                            &mut mid);
        w.gl.n = g.n;
        w.fx.n = fxs.n;
        w.ph.n = phs.n;
        w.out.copy_from_slice(&r);
    }

    /// hadron inertia (kernels.inertia_kernel)
    fn apply_inertia(&mut self, n0: usize) {
        let w = &mut self.w;
        let start = Start { hg: &w.hg0[..n0], uid: &w.uid0[..n0], vx: &w.vx0[..n0], vy: &w.vy0[..n0], vz: &w.vz0[..n0] };
        self.inertia.apply(lookup(), &mut w.q.vx, &mut w.q.vy, &mut w.q.vz, &w.q.hg, &w.q.uid, &w.q.a, &w.q.fl, &w.q.sp,
                           w.n, &start, &w.thf, &w.thn);
    }

    fn lepton_step(&mut self, dt: f64) {
        let w = &mut self.w;
        w.lout.iter_mut().for_each(|v| *v = 0);
        let env = Env { prm: &w.prm, k: &self.fix, lk: lookup() };
        let mut rng = NumbaRng { st: &mut self.nb };
        let mut s = st!(w);
        let mut l = lep!(w);
        let mut p = ph!(w);
        let mut f = fx!(w);
        em::leptons::lepton_step(&env, &mut s, &mut rng, &mut l, &mut p, &mut f, &mut w.lout, dt);
        w.fx.n = f.n;
        w.ph.n = p.n;
        w.lep.n = l.n;
        let nlep = w.esc.len();
        w.counts.add("nu_left", w.lout[0]);
        for t in 0..nlep {
            w.esc[t] += w.lout[4 + t];
        }
        w.counts.add("ee_ann", w.lout[1]);
        w.counts.add("mu_dec", w.lout[3]);
        w.counts.add("compton", w.lout[2]);
    }

    fn photon_step(&mut self, dt: f64) {
        let w = &mut self.w;
        let env = Env { prm: &w.prm, k: &self.fix, lk: lookup() };
        let mut rng = NumbaRng { st: &mut self.nb };
        let mut s = st!(w);
        let mut p = ph!(w);
        let mut f = fx!(w);
        let r = em::photons::photon_step(&env, &mut s, &mut rng, &mut p, &mut f, dt);
        w.fx.n = f.n;
        w.ph.n = p.n;
        w.gout = r;
        w.counts.add("gam_abs", r[0]);
        w.counts.add("gam_esc", r[1]);
    }

    fn pion_step(&mut self, dt: f64) {
        let w = &mut self.w;
        let env = Env { prm: &w.prm, k: &self.fix, lk: lookup() };
        let mut rng = NumbaRng { st: &mut self.nb };
        let mut s = st!(w);
        let mut lb = labels!(w.ncl_n);
        let mut g = gl!(w);
        let mut f = fx!(w);
        let mut v = pv!(w);
        let mut p = ph!(w);
        let ncl = em::pions::pion_step(&env, &mut s, &mut rng, &mut lb, &mut g, &mut f, &mut v, &mut p, &mut w.uidc,
                                       &mut w.pout, dt);
        w.ncl_n.n = ncl;
        w.gl.n = g.n;
        w.fx.n = f.n;
        w.ph.n = p.n;
        w.pv.n = v.n;
        if w.pout[0] as usize != w.n {
            w.tubes_valid = false;
        }
        w.n = w.pout[0] as usize;
        if !w.bonds.is_empty() {
            Self::pack_bonds(w);
        }
        let po = w.pout;
        w.counts.add("pi_ex", po[1]);
        w.counts.add("pi_abs", po[2]);
        w.counts.add("delta", po[3]);
        let nd = po[3] as usize;
        if nd > 0 && w.p.get("strings", 0.0) > 0.5 {
            // each Delta decay appended its pion's quark and antiquark last:
            // they leave as one pion
            for t in 0..nd {
                let i = w.n - 2 * nd + 2 * t;
                w.q.hg[i] = w.hc;
                w.q.hg[i + 1] = w.hc;
                w.hc += 1;
            }
        }
        w.counts.add("pi0_gg", po[4]);
        w.counts.add("m1", po[5]);
        w.counts.add("e1", po[8]);
        w.counts.add("beta", po[6]);
        w.counts.add("pi_weak", po[7]);
        w.class_n = -1;
    }

    /// age the drawn virtual pions
    fn age_pions(&mut self, dt: f64) {
        let pv = &mut self.w.pv;
        let p = pv.n as usize;
        if p == 0 {
            return;
        }
        for v in &mut pv.t[..p] {
            *v += dt;
        }
        let keep: Vec<bool> = (0..p).map(|i| pv.t[i] < pv.l[i]).collect();
        if keep.iter().all(|&b| b) {
            return;
        }
        let mut m = 0;
        for i in 0..p {
            if keep[i] {
                pv.x0[m] = pv.x0[i];
                pv.y0[m] = pv.y0[i];
                pv.x1[m] = pv.x1[i];
                pv.y1[m] = pv.y1[i];
                pv.t[m] = pv.t[i];
                pv.l[m] = pv.l[i];
                pv.k[m] = pv.k[i];
                pv.c[m] = pv.c[i];
                pv.q[m] = pv.q[i];
                pv.ua[m] = pv.ua[i];
                pv.ub[m] = pv.ub[i];
                m += 1;
            }
        }
        pv.n = m as i64;
    }

    /// Sim.bond_step
    fn bond_step(&mut self) {
        self.pack();
        let w = &mut self.w;
        if w.bonds.is_empty() {
            return;
        }
        let env = Env { prm: &w.prm, k: &self.fix, lk: lookup() };
        let mut s = st!(w);
        let ended = kinks::bond_step(&env, &mut s);
        let ne = ended.iter().filter(|&&e| e).count() as i64;
        w.counts.add("kink_end", ne);
        let mut keep = Vec::new();
        for (b, e) in w.bonds.iter().zip(ended.iter()) {
            if !e {
                keep.push(*b);
            }
        }
        w.bonds = keep;
        Self::pack_bonds(w);
    }

    /// Sim.release_bonds
    pub fn release_bonds(&mut self, idx: &[usize]) {
        if self.w.bonds.is_empty() {
            return;
        }
        self.pack();
        let w = &mut self.w;
        let env = Env { prm: &w.prm, k: &self.fix, lk: lookup() };
        let mut s = st!(w);
        let ended = kinks::release_bonds(&env, &mut s, idx);
        let ne = ended.iter().filter(|&&e| e).count() as i64;
        w.counts.add("kink_end", ne);
        let mut keep = Vec::new();
        for (b, e) in w.bonds.iter().zip(ended.iter()) {
            if !e {
                keep.push(*b);
            }
        }
        w.bonds = keep;
        Self::pack_bonds(w);
    }

    // ---- the collider ----

    fn col_params(&self) -> ColParams {
        let p = &self.w.p;
        ColParams {
            w: p.at("W"),
            h: p.at("H"),
            d: p.get("D", 0.0),
            max_n: p.at("maxN") as usize,
            m_e: p.at("mE"),
            vmax: p.at("vmax"),
            strings: p.get("strings", 0.0),
            flavor: p.get("flavor", 1.0),
            kinks: p.get("kinks", 1.0),
            shower: p.get("shower", 1.0),
            isr: p.get("isr", 1.0),
            collider: p.get("collider", 0.0),
            col_mode: p.get("colMode", 0.0),
            col_e: p.get("colE", 3.0),
            col_auto: p.get("colAuto", 0.0),
            pp_hard: p.get("ppHard", 0.0),
            pp_proc: p.get("ppProc", 0.0),
            jet_pt: p.get("jetPt", 5.0),
            jets: p.get("jets", 1.0),
            jet_plane: p.get("jetPlane", 1.0),
            pp_trig: p.get("ppTrig", 31.0),
            fixed: p.get("colFixed", 0.0),
            event_ids: p.get("eventIds", 1.0),
            mpi: p.get("mpi", 1.0),
            col_a: p.get("colA", 2.0),
            col_b: p.get("colB", 3.0),
            lumi: p.get("lumi", 0.0),
            p_gam: p.get("pGam", 0.0),
            flip_rate: p.get("flipRate", 0.0),
            life_h: if self.life_h > 0.0 { self.life_h } else { hepmation_physics::collider::col::life_fmc("H") },
        }
    }

    /// One collider call (RustCollider._call): the sim packed, the collider
    /// given a view of it, the results written back.
    pub fn col_op<R>(&mut self, f: impl FnOnce(&mut Collider, &mut Ctx) -> R) -> R {
        self.pack();
        let p = self.col_params();
        let w = &mut self.w;
        let dec = self.dec.as_mut().map(|rt| DecRef { t: &mut rt.t, d: &rt.d });
        let mut c = Ctx {
            fix: &self.fix,
            lk: lookup(),
            prm: w.prm.clone(),
            s: st!(w),
            gl: gl!(w),
            lep: lep!(w),
            ph: ph!(w),
            fx: fx!(w),
            uidc: w.uidc,
            hc: w.hc,
            bonds: w.bonds.clone(),
            np: NumbaRng { st: &mut self.np },
            nb: NumbaRng { st: &mut self.nb },
            t: w.t,
            p,
            flip_hold: w.flip_hold,
            counts: vec![],
            carried: w.carried,
            esc: w.esc.clone(),
            dec_log: vec![],
            dirty: false,
            dec,
        };
        let r = f(&mut self.col, &mut c);
        let (n, gn, ln, pn, fxn) = (c.s.n, c.gl.n, c.lep.n, c.ph.n, c.fx.n);
        let (uidc, hc, fh, carried) = (c.uidc, c.hc, c.flip_hold, c.carried);
        let (prm, bonds, esc, counts, dirty, dlog) = (c.prm, c.bonds, c.esc, c.counts, c.dirty, c.dec_log);
        w.n = n;
        w.gl.n = gn;
        w.lep.n = ln;
        w.ph.n = pn;
        w.fx.n = fxn;
        w.uidc = uidc;
        w.hc = hc;
        w.flip_hold = fh;
        w.carried = carried;
        w.prm = prm;
        w.esc = esc;
        w.bonds = bonds;
        for (k, v) in counts {
            w.counts.add(&k, v);
        }
        if dirty {
            w.class_n = -1;
            w.tubes_valid = false;
        }
        for (t, kind, text) in dlog {
            if self.log.len() == 6 {
                self.log.pop_front();
            }
            self.log.push_back((t, kind, text));
        }
        self.note_event();
        r
    }

    /// A meson level (weak::levels, by name) at rest at the collider's
    /// vertex: a real q q̄ the decay engine then decays.
    pub fn make_level(&mut self, name: &str) -> bool {
        self.ensure_tables();
        let name = name.to_string();
        self.col_op(|col, c| col.make_level_event(c, &name))
    }

    /// Any hadron species (by its table name) at rest at the collider's vertex.
    pub fn make_species(&mut self, name: &str, anti: bool) -> bool {
        self.ensure_tables();
        let name = name.to_string();
        self.col_op(|col, c| col.make_species_event(c, &name, anti))
    }

    // ---- virtual photons (drawing) ----

    /// Sim.charged_objects: (lepton?, id, x, y, charge)
    fn charged_objects(&self) -> Vec<(bool, i64, f64, f64, f64)> {
        let w = &self.w;
        let n = w.n;
        let qf3 = table("QF3");
        let mut objs = Vec::new();
        if n > 0 {
            let q: Vec<f64> =
                (0..n).map(|i| qf3[w.q.fl[i] as usize] / 3.0 * if w.q.a[i] == 1 { -1.0 } else { 1.0 }).collect();
            for i in 0..n {
                if w.q.hg[i] < 0 {
                    objs.push((false, w.q.uid[i], w.q.x[i], w.q.y[i], q[i]));
                }
            }
            // hadrons in hg order: the first member stands for each
            let mut hs: Vec<(i64, usize)> = (0..n).filter(|&i| w.q.hg[i] >= 0).map(|i| (w.q.hg[i], i)).collect();
            hs.sort();
            let mut t = 0;
            while t < hs.len() {
                let h = hs[t].0;
                let first = hs[t].1;
                let mut qq = 0.0;
                // np.bincount adds in index order
                let mut members: Vec<usize> = Vec::new();
                while t < hs.len() && hs[t].0 == h {
                    members.push(hs[t].1);
                    t += 1;
                }
                members.sort();
                for &i in &members {
                    qq += q[i];
                }
                if qq.abs() > 0.01 {
                    objs.push((false, w.q.uid[first], w.q.x[first], w.q.y[first], qq));
                }
            }
        }
        let m = w.lep.n as usize;
        let lq = table("LEPTON_Q");
        for i in 0..m {
            let qk = lq[w.lep.k[i] as usize];
            if qk != 0.0 {
                objs.push((true, w.lep.k[i], w.lep.x[i], w.lep.y[i], qk));
            }
        }
        objs
    }

    /// Sim.photon_exchange: draw virtual photons between charges.
    fn photon_exchange(&mut self, dt: f64) {
        let (ww, hh) = (self.w.w(), self.w.h());
        if !self.w.vg.is_empty() {
            for v in &mut self.w.vg {
                v.age += dt;
            }
            self.w.vg.retain(|v| v.age < v.life);
            let m = self.w.lep.n as usize;
            let w = &mut self.w;
            let mut ends: Vec<&mut VEnd> = Vec::new();
            for v in &mut w.vg {
                if v.a.lepton {
                    ends.push(&mut v.a);
                }
                if v.b.lepton {
                    ends.push(&mut v.b);
                }
            }
            if !ends.is_empty() && m > 0 {
                for e in ends {
                    let mut best = f64::INFINITY;
                    let mut kk = 0;
                    for j in 0..m {
                        let d2 = if w.lep.k[j] == e.id {
                            let dx = pymod(w.lep.x[j] - e.x + ww / 2.0, ww) - ww / 2.0;
                            let dy = pymod(w.lep.y[j] - e.y + hh / 2.0, hh) - hh / 2.0;
                            dx * dx + dy * dy
                        } else {
                            f64::INFINITY
                        };
                        if d2 < best {
                            best = d2;
                            kk = j;
                        }
                    }
                    if best < 400.0 {
                        e.x = w.lep.x[kk];
                        e.y = w.lep.y[kk];
                    }
                }
            }
        }
        let rate = self.w.p.get("phxRate", 0.0);
        if rate <= 0.0 || self.w.vg.len() >= 60 {
            return;
        }
        let objs = self.charged_objects();
        if objs.len() < 2 {
            return;
        }
        let nn = objs.len();
        let qm = objs.iter().map(|o| o.4.abs()).fold(f64::NEG_INFINITY, f64::max);
        let lam = rate * dt * qm * qm * nn as f64 * (nn as f64 - 1.0) / 2.0;
        let mut rng = NumbaRng { st: &mut self.np };
        let mm = (rng.poisson(lam) as usize).min(4000);
        if mm == 0 {
            return;
        }
        let ii: Vec<usize> = (0..mm).map(|_| rng.interval(nn as u64 - 1) as usize).collect();
        let jj: Vec<usize> = (0..mm).map(|_| rng.interval(nn as u64 - 1) as usize).collect();
        let rr: Vec<f64> = (0..mm).map(|_| rng.random()).collect();
        let r_phx = data().sim.r_phx;
        let cl = k("C_LIGHT");
        for t in 0..mm {
            let (a, b) = (objs[ii[t]], objs[jj[t]]);
            let dx = pymod(b.2 - a.2 + ww / 2.0, ww) - ww / 2.0;
            let dy = pymod(b.3 - a.3 + hh / 2.0, hh) - hh / 2.0;
            let d = dx.hypot(dy);
            if ii[t] != jj[t] && d < r_phx && rr[t] * qm * qm < (a.4 * b.4).abs() {
                let life = (d / cl).max(1.0);
                let end = |o: (bool, i64, f64, f64, f64)| VEnd { lepton: o.0, id: o.1, x: o.2, y: o.3 };
                self.w.vg.push(VPhoton { age: 0.0, life, a: end(a), b: end(b) });
                self.w.counts.add("gam_x", 1);
                if self.w.vg.len() >= 60 {
                    break;
                }
            }
        }
    }

    // ---- atoms ----

    /// Atoms.find_nuclei
    fn find_nuclei(&mut self) {
        let w = &self.w;
        let a = &mut self.atoms;
        a.nuc.clear();
        a.mu.clear();
        a.mk.clear();
        a.mi.clear();
        a.uid_nuc.clear();
        if w.n == 0 {
            return;
        }
        let (nucs, mem) = em::nuclei::find_nuclei(&w.q.x, &w.q.y, &w.q.z, &w.q.a, &w.q.fl, &w.q.hg, &w.q.uid, w.n, w.w(),
                                                  w.h(), w.d(), table("QF3"));
        if nucs.is_empty() {
            return;
        }
        a.nuc = nucs.iter().map(|u| (u.x, u.y, u.z, u.zc, u.a, u.r, u.anti)).collect();
        for m in &mem {
            a.mu.push(m.0);
            a.mk.push(m.1);
            a.mi.push(m.2);
            a.uid_nuc.insert(m.0, m.1);
        }
    }

    /// Atoms.step (QCD_PHYS=rust path: Atoms._rust_step)
    fn atoms_step(&mut self, dt: f64) {
        self.find_nuclei();
        for part in ["a", "b"] {
            if part == "b" {
                self.bound_muons(dt);
            }
            let w = &mut self.w;
            let a = &mut self.atoms;
            // ids as the binding numbers them (1.. in be order)
            a.at.next_id = 0;
            for b in &mut a.at.be {
                a.at.next_id += 1;
                b.id = a.at.next_id;
            }
            a.at.lines = 0;
            a.at.absorbed = 0;
            a.at.ionized = 0;
            a.at.escaped = 0;
            a.at.ee_ann = 0;
            let nuclei = Nuclei {
                nuc: a.nuc.iter().map(|u| Nuc { x: u.0, y: u.1, z: u.2, zc: u.3, r: u.5 }).collect(),
                mu: &a.mu,
                mk: &a.mk,
                mi: &a.mi,
            };
            let env = Env { prm: &w.prm, k: &self.fix, lk: lookup() };
            let mut nb = NumbaRng { st: &mut self.nb };
            let mut np = NumbaRng { st: &mut self.np };
            let mut l = lep!(w);
            let mut p = ph!(w);
            if part == "a" {
                let mut s = st!(w);
                em::atoms::step_a(&env, &mut s, &mut np, &mut nb, &mut a.at, &nuclei, &mut l, &mut p, dt);
            } else {
                em::atoms::step_b(&env, &mut np, &mut a.at, &nuclei, &mut l, &mut p, dt);
            }
            w.ph.n = p.n;
            w.lep.n = l.n;
            a.lines += a.at.lines;
            a.absorbed += a.at.absorbed;
            a.ionized += a.at.ionized;
            a.escaped += a.at.escaped;
            w.counts.add("ee_ann", a.at.ee_ann);
        }
    }

    /// Atoms.decay_bound_muons (weak::bound)
    fn bound_muons(&mut self, dt: f64) {
        use hepmation_physics::weak::bound::{bound_muons, NucInfo};
        let (mum, mup) = (k("LE_MUM") as i64, k("LE_MUP") as i64);
        if self.dec.is_none() || !self.atoms.at.be.iter().any(|b| b.kd == mum || b.kd == mup) {
            return;
        }
        self.pack();
        let w = &mut self.w;
        let a = &mut self.atoms;
        let rt = self.dec.as_ref().unwrap();
        let nuclei: Vec<NucInfo> = a.nuc.iter().map(|u| NucInfo { z: u.3, a: u.4, anti: u.6 }).collect();
        let uid_nuc: HashMap<i64, i64> = a.mu.iter().copied().zip(a.mk.iter().copied()).collect();
        let mut bl: Vec<Bound> = a.at.be.iter().enumerate().map(|(t, b)| Bound { id: t as u64 + 1, ..*b }).collect();
        let pp = DecParams { pi_rate: 0.0, sigma_s: 0.0, r_break: 0.0, max_n: w.p.at("maxN") as usize, r_pi: w.p.at("rPi"),
                             g_pi: w.p.at("gPi") };
        let bset: HashSet<i64> = w.bonds.iter().flat_map(|b| [b.0, b.1]).collect();
        let max_n = w.p.at("maxN") as usize;
        let env = Env { prm: &w.prm, k: &self.fix, lk: lookup() };
        let mut nb = NumbaRng { st: &mut self.nb };
        let mut np = NumbaRng { st: &mut self.np };
        let (evs, ncap) = {
            let mut s = st!(w);
            let mut g = gl!(w);
            let mut l = lep!(w);
            let mut p = ph!(w);
            let r = {
                let mut wd = WWorld { e: &env, s: &mut s, gl: &mut g, lep: &mut l, ph: &mut p, uidc: &mut w.uidc,
                                      hc: &mut w.hc, osc: [0, 0] };
                bound_muons(&mut wd, &rt.d, &mut np, &mut nb, &mut bl, &nuclei, &uid_nuc, &bset, max_n, &pp, dt)
            };
            w.n = s.n;
            w.gl.n = g.n;
            w.lep.n = l.n;
            w.ph.n = p.n;
            r
        };
        a.at.be = bl;
        for (d, text) in evs {
            match d {
                Some((kind, x, y)) => {
                    self.w.class_n = -1;
                    self.w.tubes_valid = false;
                    self.logged(kind.name(), text, x, y);
                }
                None => {
                    self.log_push("weak", text);
                    self.w.counts.add("mu_dec", 1);
                }
            }
        }
        if ncap > 0 {
            self.w.counts.add("mu_cap", ncap);
        }
    }

    /// Decays._logged: log, count, flash where it happened.
    fn logged(&mut self, kind: &str, text: String, cx: f64, cy: f64) {
        self.log_push(kind, text);
        let w = &mut self.w;
        w.counts.add(&format!("dec_{kind}"), 1);
        let fx = w.fx.n as usize;
        if fx < w.fx.x.len() {
            w.fx.x[fx] = pymod(cx, w.w());
            w.fx.y[fx] = pymod(cy, w.h());
            w.fx.t[fx] = 0.0;
            w.fx.c[fx] = 0;
            w.fx.k[fx] = match kind {
                "weak" => k("FX_WEAK"),
                "em" => k("FX_GAM_EMIT"),
                _ => k("FX_PI_EMIT"),
            } as i64;
            w.fx.n = fx as i64 + 1;
        }
    }

    // ---- decays ----

    /// Decays.build when its settings changed (and the first time)
    fn ensure_tables(&mut self) {
        let p = &self.w.p;
        let key = [p.at("piRate"), p.get("emRate", 0.1), p.at("weakN"), p.get("weakExp", 0.12)];
        if self.dec.as_ref().is_some_and(|d| d.key == key) {
            return;
        }
        let b = builtin();
        let mut t = Tables::new(&b.0, &b.1, table("QF3"), table("MQ_HF"));
        if let Some(old) = self.dec.take() {
            t.tags = old.t.tags;
        }
        let d = build(&mut t, Rates { pi_rate: key[0], em_rate: key[1], weak_n: key[2], weak_exp: key[3] });
        self.dec = Some(DecayRt { t, d, thr: HashMap::new(), jobs: Vec::new(), key });
    }

    /// Decays.step
    fn decays_step(&mut self, dt: f64) {
        self.ensure_tables();
        if self.w.n > 0 {
            self.decay_hadrons(dt);
        }
        self.mix_step(true, dt);
        self.mix_step(false, dt);
        self.lepton_decays(dt);
    }

    /// Decays._n1s: the 1s electrons and positrons at each quark's atom
    fn n1s(&self) -> (Vec<i64>, Vec<i64>) {
        let n = self.w.n;
        let mut out = (vec![0i64; n], vec![0i64; n]);
        let a = &self.atoms;
        if a.at.be.is_empty() {
            return out;
        }
        for (o, kd) in [(&mut out.0, k("LE_EM") as i64), (&mut out.1, k("LE_EP") as i64)] {
            let mut cnt: HashMap<i64, i64> = HashMap::new();
            for e in &a.at.be {
                if e.kd == kd && e.n == 1 && e.l == 0 {
                    *cnt.entry(a.nucleus_of(e)).or_insert(0) += 1;
                }
            }
            if !cnt.is_empty() {
                for i in 0..n {
                    let nk = a.uid_nuc.get(&self.w.q.uid[i]).copied().unwrap_or(-2);
                    o[i] = cnt.get(&nk).copied().unwrap_or(0);
                }
            }
        }
        out
    }

    fn decay_hadrons(&mut self, dt: f64) {
        let (n1m, n1a) = self.n1s();
        let wk = &data().weak;
        let mut zero = vec![wk.sm_k0, wk.sm_k0b];
        zero.extend(wk.b_partner.iter().map(|p| p.0));
        self.pack();
        let w = &mut self.w;
        let p = &w.p;
        let pp = DecParams { pi_rate: p.at("piRate"), sigma_s: p.at("sigmaS"), r_break: p.at("rBreak"),
                             max_n: p.at("maxN") as usize, r_pi: p.at("rPi"), g_pi: p.at("gPi") };
        let rt = self.dec.as_mut().unwrap();
        let env = Env { prm: &w.prm, k: &self.fix, lk: lookup() };
        let mut np = NumbaRng { st: &mut self.np };
        let s = st!(w);
        rt.jobs = plan(&env, &s, &mut rt.t, &rt.d, &mut rt.thr, &mut np, &n1m, &n1a, &zero, &pp, dt);
        self.run_jobs();
    }

    /// Decays.kaon_step (kaons) / b_step
    fn mix_step(&mut self, kaons: bool, dt: f64) {
        let w = &mut self.w;
        let wk = &data().weak;
        if kaons {
            self.mix.cpv = w.p.get("cpViol", 1.0) > 0.5;
            self.mix.k0 = wk.sm_k0;
            self.mix.k0b = wk.sm_k0b;
        } else {
            self.mix.b_partner = wk.b_partner.iter().map(|p| (p.0, p.1)).collect();
            self.mix.x_b = wk.b_partner.iter().map(|p| (p.0, p.2)).collect();
        }
        let rt = self.dec.as_mut().unwrap();
        let env = Env { prm: &w.prm, k: &self.fix, lk: lookup() };
        let mut np = NumbaRng { st: &mut self.np };
        let mut s = st!(w);
        let (jobs, osc) = if kaons {
            kaon_plan(&env, &mut s, &rt.d, &mut self.kst, &self.mix, &mut np, dt)
        } else {
            b_plan(&env, &mut s, &rt.d, &mut self.bst, &self.mix, &mut np, dt)
        };
        rt.jobs = jobs;
        self.osc(if kaons { [osc, 0] } else { [0, osc] });
        self.run_jobs();
    }

    fn osc(&mut self, osc: [i64; 2]) {
        for (name, v) in [("k_osc", osc[0]), ("b_osc", osc[1])] {
            if v != 0 {
                self.w.class_n = -1;
                self.w.counts.add(name, v);
            }
        }
    }

    /// Decays._rust_jobs
    fn run_jobs(&mut self) {
        let nj = self.dec.as_ref().unwrap().jobs.len();
        for j in 0..nj {
            self.pack();
            let w = &mut self.w;
            let rt = self.dec.as_mut().unwrap();
            let bset: HashSet<i64> = w.bonds.iter().flat_map(|b| [b.0, b.1]).collect();
            let max_n = w.p.at("maxN") as usize;
            let env = Env { prm: &w.prm, k: &self.fix, lk: lookup() };
            let mut nb = NumbaRng { st: &mut self.nb };
            let mut np = NumbaRng { st: &mut self.np };
            let (out, osc) = {
                let mut s = st!(w);
                let mut g = gl!(w);
                let mut l = lep!(w);
                let mut p = ph!(w);
                let r = {
                    let mut wd = WWorld { e: &env, s: &mut s, gl: &mut g, lep: &mut l, ph: &mut p, uidc: &mut w.uidc,
                                          hc: &mut w.hc, osc: [0, 0] };
                    let job = &rt.jobs[j];
                    let o = run_job(&mut wd, &mut rt.t, &rt.d, &self.mix, &mut np, &mut nb, &bset, max_n, job);
                    (o, wd.osc)
                };
                w.n = s.n;
                w.gl.n = g.n;
                w.lep.n = l.n;
                w.ph.n = p.n;
                r
            };
            self.osc(osc);
            match out {
                JobOut::Skip => {}
                JobOut::Done { kind, text, cx, cy, ec } => {
                    self.w.class_n = -1;
                    self.w.tubes_valid = false;
                    self.logged(kind.name(), text, cx, cy);
                    if let Some((uid, kd)) = ec {
                        self.remove_bound(uid, kd);
                        self.w.counts.add("ec", 1);
                    }
                }
                JobOut::Gluon { idx, qs: _, ch, shift: _, extra: _, others: _ } => {
                    self.execute_gluons(&idx, &ch);
                }
            }
        }
    }

    /// Decays.remove_bound (shell 1s)
    fn remove_bound(&mut self, uid: i64, kd: i64) -> bool {
        let a = &mut self.atoms;
        let kn = a.uid_nuc.get(&uid).copied().unwrap_or(-2);
        let pos = a.at.be.iter().position(|e| e.kd == kd && e.n == 1 && e.l == 0 && a.uid_nuc.get(&e.uid).copied().unwrap_or(-1) == kn);
        if let Some(p) = pos {
            a.at.be.remove(p);
            return true;
        }
        false
    }

    /// Decays.execute for a gluon channel (forced): the onium annihilates into
    /// a closed string loop made by the collider.
    fn execute_gluons(&mut self, idx: &[usize], ch: &Channel) -> bool {
        {
            let w = &self.w;
            if !w.bonds.is_empty() {
                let bu: HashSet<i64> = w.bonds.iter().flat_map(|b| [b.0, b.1]).collect();
                if idx.iter().any(|&i| bu.contains(&w.q.uid[i])) {
                    return false;
                }
            }
            let nnew: usize = ch.hadrons.iter().map(|h| h.len()).sum();
            if (w.n + nnew) as f64 > w.p.at("maxN")
                || w.lep.n as usize + ch.leptons.len() > w.lep.x.len()
                || w.ph.n as usize + ch.photons as usize > w.ph.x.len()
            {
                return false;
            }
        }
        self.pack();
        let w = &mut self.w;
        let (ww, hh, dd) = (w.w(), w.h(), w.d());
        let lk = lookup();
        let env = Env { prm: &w.prm, k: &self.fix, lk };
        let s = st!(w);
        let mem = [idx[0] as i64, idx[1] as i64, if idx.len() == 3 { idx[2] as i64 } else { -1 }];
        let rest = hadron_energy(&env, &s, mem) * E0_MEV;
        let kd = MKind { hg: &*s.hg, a: &*s.a, fl: &*s.fl, sp: &*s.sp };
        let (ek, ppx, ppy, ppz) = motion_state(lk, idx, s.vx, s.vy, s.vz, &kd);
        let e_par = rest + ek * E0_MEV;
        let x_par = local_energy(&env, &s, idx, s.n) * E0_MEV - rest;
        let p_par = [ppx * P0_MEV, ppy * P0_MEV, ppz * P0_MEV];
        let x0 = s.x[idx[0]];
        let y0 = s.y[idx[0]];
        let z0 = s.z[idx[0]];
        let dz = |d: f64| if dd <= 0.0 { d * 0.0 } else { pymod(d + dd / 2.0, dd) - dd / 2.0 };
        let dxs: Vec<f64> = idx.iter().map(|&i| pymod(s.x[i] - x0 + ww / 2.0, ww) - ww / 2.0).collect();
        let dys: Vec<f64> = idx.iter().map(|&i| pymod(s.y[i] - y0 + hh / 2.0, hh) - hh / 2.0).collect();
        let dzs: Vec<f64> = idx.iter().map(|&i| dz(s.z[i] - z0)).collect();
        let kk = idx.len() as f64;
        let at = [x0 + np_sum(&dxs) / kk, y0 + np_sum(&dys) / kk, z0 + np_sum(&dzs) / kk];
        // annihilate_gluons
        let e_tot = e_par + x_par;
        let mut pm = p_par;
        if dd <= 0.0 {
            pm[2] = 0.0;
        }
        let m = (e_tot * e_tot - (pm[0] * pm[0] + pm[1] * pm[1] + pm[2] * pm[2])).max(0.0).sqrt();
        if m < 600.0 || (w.n - idx.len() + 8) as f64 > w.p.at("maxN") || w.ph.n as usize + 1 > w.ph.x.len() {
            return false;
        }
        if !self.w.bonds.is_empty() {
            self.release_bonds(idx);
        }
        let mut sorted = idx.to_vec();
        sorted.sort_unstable_by(|a, b| b.cmp(a));
        for i in sorted {
            self.remove(i);
        }
        self.w.class_n = -1;
        self.w.tubes_valid = false;
        let beta = [pm[0] / e_tot, pm[1] / e_tot, pm[2] / e_tot];
        let mode = ch.gluons.unwrap().to_string();
        let (ok, _) = self.col_op(|col, c| col.gluon_decay(c, &mode, m, beta, Some(at)));
        if !ok {
            self.w.counts.add("gluon_fail", 1);
        }
        let cx = at[0];
        let cy = at[1];
        self.logged(ch.kind.name(), ch.text.clone(), cx, cy);
        true
    }

    /// Decays._rust_leptons
    fn lepton_decays(&mut self, dt: f64) {
        use hepmation_physics::weak::lepdec::{decay_muons, decay_taus};
        if self.w.lep.n == 0 {
            return;
        }
        self.pack();
        let n0 = self.w.n;
        let w = &mut self.w;
        let rt = self.dec.as_ref().unwrap();
        let max_n = w.p.at("maxN") as usize;
        let env = Env { prm: &w.prm, k: &self.fix, lk: lookup() };
        let mut np = NumbaRng { st: &mut self.np };
        let logs = {
            let mut s = st!(w);
            let mut g = gl!(w);
            let mut l = lep!(w);
            let mut p = ph!(w);
            let r = {
                let mut wd = WWorld { e: &env, s: &mut s, gl: &mut g, lep: &mut l, ph: &mut p, uidc: &mut w.uidc,
                                      hc: &mut w.hc, osc: [0, 0] };
                let mut lg = decay_muons(&mut wd, &mut np, &rt.d, dt);
                lg.extend(decay_taus(&mut wd, &mut np, &rt.d, max_n, dt));
                lg
            };
            w.n = s.n;
            w.gl.n = g.n;
            w.lep.n = l.n;
            w.ph.n = p.n;
            r
        };
        for (text, tau) in logs {
            self.log_push("weak", text);
            if tau {
                self.w.counts.add("dec_weak", 1);
            } else {
                self.w.counts.add("mu_dec", 1);
            }
        }
        if self.w.n != n0 {
            self.w.class_n = -1;
            self.w.tubes_valid = false;
        }
    }

    /// NuclearDecays.step
    fn nuclear_step(&mut self, dt: f64) {
        use hepmation_physics::weak::nuclear::{nuclear_step, NucParams};
        if self.w.p.at("piRate") <= 0.0 {
            return;
        }
        if self.dec.is_none() {
            self.ensure_tables();
        }
        self.pack();
        let w = &mut self.w;
        let p = &w.p;
        let pp = NucParams { pi_rate: p.at("piRate"), m1_rate: p.at("m1Rate"), weak_exp: p.get("weakExp", 0.12),
                             r_pi: p.at("rPi"), g_pi: p.at("gPi"), bath: p.at("thermo") as i64 != k("TH_OFF") as i64 };
        let rt = self.dec.as_ref().unwrap();
        let env = Env { prm: &w.prm, k: &self.fix, lk: lookup() };
        let mut nb = NumbaRng { st: &mut self.nb };
        let mut np = NumbaRng { st: &mut self.np };
        let out = {
            let mut s = st!(w);
            let mut g = gl!(w);
            let mut l = lep!(w);
            let mut ph = ph!(w);
            let r = {
                let mut wd = WWorld { e: &env, s: &mut s, gl: &mut g, lep: &mut l, ph: &mut ph, uidc: &mut w.uidc,
                                      hc: &mut w.hc, osc: [0, 0] };
                nuclear_step(&mut wd, &rt.t, &pp, &mut np, &mut nb, dt)
            };
            w.n = s.n;
            w.gl.n = g.n;
            w.lep.n = l.n;
            w.ph.n = ph.n;
            r
        };
        for (name, v) in [("alpha", out.alpha), ("nuc_np", out.nuc_np), ("nuc_gam", out.nuc_gam),
                          ("nuc_bath", out.nuc_bath), ("nnbar_ann", out.nnbar_ann)] {
            if v != 0 {
                self.w.counts.add(name, v);
            }
        }
        let any = !out.marks.is_empty();
        for (kind, text, x, y, fxk) in out.marks {
            self.log_push(kind, text);
            let w = &mut self.w;
            let fx = w.fx.n as usize;
            if fx < w.fx.x.len() {
                w.fx.x[fx] = pymod(x, w.w());
                w.fx.y[fx] = pymod(y, w.h());
                w.fx.t[fx] = 0.0;
                w.fx.c[fx] = 0;
                w.fx.k[fx] = fxk;
                w.fx.n = fx as i64 + 1;
            }
        }
        if any {
            self.w.class_n = -1;
            self.w.tubes_valid = false;
        }
    }

    // ---- editing ----

    /// Sim.remove
    pub fn remove(&mut self, i: usize) {
        let w = &mut self.w;
        let env_prm = w.prm.clone();
        let env = Env { prm: &env_prm, k: &self.fix, lk: lookup() };
        let mut s = st!(w);
        let mut g = gl!(w);
        let mut l = lep!(w);
        let mut p = ph!(w);
        let (mut u, mut h) = (w.uidc, w.hc);
        {
            let mut wd = WWorld { e: &env, s: &mut s, gl: &mut g, lep: &mut l, ph: &mut p, uidc: &mut u, hc: &mut h,
                                  osc: [0, 0] };
            wd.remove(i);
        }
        w.n = s.n;
        w.gl.n = g.n;
        w.tubes_valid = false;
        w.class_n = -1;
    }

    // ---- reading ----

    /// The atoms' bound leptons and photons as atoms.py rows (be, ap).
    pub fn atoms_rows(&self) -> (Vec<[f64; 8]>, Vec<[f64; 9]>) {
        let a = &self.atoms.at;
        (
            a.be.iter().map(|b| [b.uid as f64, b.n as f64, b.l as f64, b.ang, b.x, b.y, b.z, b.kd as f64]).collect(),
            a.ap.iter().map(|p| [p.x, p.y, p.ux, p.uy, p.ev, p.age, p.src as f64, p.z, p.uz]).collect(),
        )
    }

    pub fn set_atoms_rows(&mut self, be: &[Vec<f64>], ap: &[Vec<f64>]) {
        let a = &mut self.atoms.at;
        a.be = be
            .iter()
            .enumerate()
            .map(|(t, r)| Bound { id: t as u64 + 1, uid: r[0] as i64, n: r[1] as i64, l: r[2] as i64, ang: r[3], x: r[4],
                                  y: r[5], z: r[6], kd: r[7] as i64 })
            .collect();
        a.ap = ap
            .iter()
            .map(|r| APh { x: r[0], y: r[1], ux: r[2], uy: r[3], ev: r[4], age: r[5], src: r[6] as i64, z: r[7], uz: r[8] })
            .collect();
    }
}

/// One conserved number of Sim.ledger: (in the box, carried out of it).
pub type LedgerEntry = (f64, f64);

impl Engine {
    /// Sim.ledger: Q, B, L_e, L_mu, L_tau, S, C, B' as (in the box, carried
    /// out), in that order.
    pub fn ledger(&self) -> [(&'static str, LedgerEntry); 8] {
        let w = &self.w;
        let n = w.n;
        let mut fl: Vec<i64> = w.q.fl[..n].to_vec();
        let mut sgn: Vec<i64> = w.q.a[..n].iter().map(|&a| if a == 1 { -1 } else { 1 }).collect();
        let (ffl, fsg) = self.col.forming_quarks();
        fl.extend(ffl);
        sgn.extend(fsg);
        let qf3 = table("QF3");
        let mut q3: i64 = fl.iter().zip(&sgn).map(|(&f, &s)| qf3[f as usize] as i64 * s).sum::<i64>() + self.col.boson_q3();
        let lq = table("LEPTON_Q");
        let (le, lmu, ltau) = (table("LEP_LE"), table("LEP_LMU"), table("LEP_LTAU"));
        let m = w.lep.n as usize;
        let kinds: Vec<usize> = w.lep.k[..m].iter().map(|&k| k as usize)
            .chain(self.atoms.at.be.iter().map(|b| b.kd as usize)).collect();
        let sum = |t: &[f64]| kinds.iter().map(|&k| t[k] as i64).sum::<i64>();
        let esc = |t: &[f64]| w.esc.iter().enumerate().map(|(k, &c)| t[k] as i64 * c).sum::<i64>();
        q3 += 3 * sum(lq);
        let b3: i64 = sgn.iter().sum();
        let [cq, cb, cs, cc, cbt] = w.carried;
        let qout = cq as f64 / 3.0 + esc(lq) as f64;
        let cnt = |f: f64| fl.iter().zip(&sgn).filter(|(&x, _)| x == f as i64).map(|(_, &s)| s).sum::<i64>();
        [
            ("Q", (q3 as f64 / 3.0, qout)),
            ("B", (b3 as f64 / 3.0, cb as f64 / 3.0)),
            ("L_e", (sum(le) as f64, esc(le) as f64)),
            ("L_mu", (sum(lmu) as f64, esc(lmu) as f64)),
            ("L_tau", (sum(ltau) as f64, esc(ltau) as f64)),
            ("S", (-cnt(k("FL_S")) as f64, cs as f64)),
            ("C", (cnt(k("FL_C")) as f64, cc as f64)),
            ("Bt", (-cnt(k("FL_B")) as f64, cbt as f64)),
        ]
    }
}

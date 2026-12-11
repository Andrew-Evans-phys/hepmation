//! The native engine (hepmation-engine) from Python: `Engine` runs whole
//! steps in Rust. For the phase 6 parity checks it can take over a Python
//! Sim's complete state (arrays, counters, atoms, random states, and the
//! collider and decay state of its hepmation.Physics) and hand its own back.

use hepmation_engine::world::{Counts, VEnd, VPhoton, World};
use hepmation_engine::{Engine as NEngine, Params};
use hepmation_physics::strong::numba_rng::RndState;
use numpy::{IntoPyArray, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::HashMap;

/// Sim attribute name -> World f64 array
fn f_arrays(w: &mut World) -> Vec<(&'static str, &mut Vec<f64>)> {
    vec![
        ("x", &mut w.q.x),
        ("y", &mut w.q.y),
        ("z", &mut w.q.z),
        ("vx", &mut w.q.vx),
        ("vy", &mut w.q.vy),
        ("vz", &mut w.q.vz),
        ("age", &mut w.q.age),
        ("near", &mut w.near),
        ("gl_t", &mut w.gl.t),
        ("fx_x", &mut w.fx.x),
        ("fx_y", &mut w.fx.y),
        ("fx_t", &mut w.fx.t),
        ("pv_x0", &mut w.pv.x0),
        ("pv_y0", &mut w.pv.y0),
        ("pv_x1", &mut w.pv.x1),
        ("pv_y1", &mut w.pv.y1),
        ("pv_t", &mut w.pv.t),
        ("pv_L", &mut w.pv.l),
        ("ph_x", &mut w.ph.x),
        ("ph_y", &mut w.ph.y),
        ("ph_z", &mut w.ph.z),
        ("ph_px", &mut w.ph.px),
        ("ph_py", &mut w.ph.py),
        ("ph_pz", &mut w.ph.pz),
        ("ph_t", &mut w.ph.t),
        ("lx", &mut w.lep.x),
        ("ly", &mut w.lep.y),
        ("lz", &mut w.lep.z),
        ("lvx", &mut w.lep.vx),
        ("lvy", &mut w.lep.vy),
        ("lvz", &mut w.lep.vz),
        ("prm", &mut w.prm),
        ("_vx0", &mut w.vx0),
        ("_vy0", &mut w.vy0),
        ("_vz0", &mut w.vz0),
        ("_thf", &mut w.thf),
        ("_thn", &mut w.thn),
    ]
}

/// Sim attribute name -> World i64 array
fn i_arrays(w: &mut World) -> Vec<(&'static str, &mut Vec<i64>)> {
    vec![
        ("c", &mut w.q.c),
        ("a", &mut w.q.a),
        ("fl", &mut w.q.fl),
        ("sp", &mut w.q.sp),
        ("uid", &mut w.q.uid),
        ("hg", &mut w.q.hg),
        ("nearJ", &mut w.near_j),
        ("gl_a", &mut w.gl.a),
        ("gl_b", &mut w.gl.b),
        ("gl_ca", &mut w.gl.ca),
        ("gl_cb", &mut w.gl.cb),
        ("fx_c", &mut w.fx.c),
        ("fx_k", &mut w.fx.k),
        ("pv_k", &mut w.pv.k),
        ("pv_c", &mut w.pv.c),
        ("pv_q", &mut w.pv.q),
        ("pv_ua", &mut w.pv.ua),
        ("pv_ub", &mut w.pv.ub),
        ("lk", &mut w.lep.k),
        ("esc", &mut w.esc),
        ("lout", &mut w.lout),
        ("label", &mut w.cl.label),
        ("kinds", &mut w.cl.kinds),
        ("sub", &mut w.cl.sub),
        ("first", &mut w.cl.first),
        ("stats_arr", &mut w.cl.stats),
        ("nlabel", &mut w.ncl_n.label),
        ("nkinds", &mut w.ncl_n.kinds),
        ("nsub", &mut w.ncl_n.sub),
        ("nfirst", &mut w.ncl_n.first),
        ("nstats_arr", &mut w.ncl_n.stats),
        ("_hg0", &mut w.hg0),
        ("_uid0", &mut w.uid0),
    ]
}

fn params_of(d: &Bound<'_, PyDict>) -> Params {
    let mut m = HashMap::new();
    for (k, v) in d.iter() {
        if let (Ok(k), Ok(v)) = (k.extract::<String>(), v.extract::<f64>()) {
            m.insert(k, v);
        }
    }
    Params(m)
}

fn copy_state(dst: &mut RndState, addr: usize) {
    // SAFETY: the caller passes a live rnd_state_t (Numba's, or numpy's laid out as one)
    let src = unsafe { &*(addr as *const RndState) };
    dst.index = src.index;
    dst.mt = src.mt;
    dst.has_gauss = src.has_gauss;
    dst.gauss = src.gauss;
    dst.is_initialized = src.is_initialized;
}

fn write_state(src: &RndState, addr: usize) {
    // SAFETY: as copy_state, written instead of read
    let dst = unsafe { &mut *(addr as *mut RndState) };
    dst.index = src.index;
    dst.mt = src.mt;
    dst.has_gauss = src.has_gauss;
    dst.gauss = src.gauss;
    dst.is_initialized = src.is_initialized;
}

/// The native engine.
#[pyclass(module = "hepmation", unsendable)]
pub struct Engine {
    pub(crate) e: NEngine,
    cool: Option<f64>,
}

#[pymethods]
impl Engine {
    /// An empty sim with settings P (a dict of numbers).
    #[new]
    fn new(p: &Bound<'_, PyDict>) -> Self {
        Engine { e: NEngine::new(params_of(p)), cool: None }
    }

    /// Take over a Python Sim's state. arrs: its arrays by attribute name
    /// (2-D ones flattened); sc: n uidc hc near_n tubes_valid t stepc
    /// carried flip_hold class_n string_energy screen_len eg_key counts vg
    /// bonds be ap log out pout gout hout heo atoms (lines absorbed ionized
    /// escaped) life_h; phys: its hepmation.Physics (collider and decay
    /// state are copied); nb_addr / np_addr: Numba's and numpy's random
    /// states (rnd_state_t layout).
    fn import_sim(&mut self, p: &Bound<'_, PyDict>, arrs: &Bound<'_, PyDict>, sc: &Bound<'_, PyDict>,
                  phys: PyRef<'_, crate::physics::Physics>, nb_addr: usize, np_addr: usize) -> PyResult<()> {
        let e = &mut self.e;
        e.w = World::new(params_of(p));
        let w = &mut e.w;
        let get = |k: &str| -> PyResult<Bound<'_, PyAny>> {
            sc.get_item(k)?.ok_or_else(|| PyKeyError::new_err(k.to_string()))
        };
        for (name, v) in f_arrays(w) {
            let a = arrs.get_item(name)?.ok_or_else(|| PyKeyError::new_err(name))?;
            let a: PyReadonlyArray1<f64> = a.extract()?;
            if a.len() != v.len() {
                return Err(PyValueError::new_err(format!("{name}: length {} vs {}", a.len(), v.len())));
            }
            v.copy_from_slice(a.as_slice()?);
        }
        for (name, v) in i_arrays(w) {
            let a = arrs.get_item(name)?.ok_or_else(|| PyKeyError::new_err(name))?;
            let a: PyReadonlyArray1<i64> = a.extract()?;
            if a.len() != v.len() {
                return Err(PyValueError::new_err(format!("{name}: length {} vs {}", a.len(), v.len())));
            }
            v.copy_from_slice(a.as_slice()?);
        }
        w.n = get("n")?.extract()?;
        w.uidc = get("uidc")?.extract()?;
        w.hc = get("hc")?.extract()?;
        w.gl.n = get("gl_n")?.extract()?;
        w.fx.n = get("fx_n")?.extract()?;
        w.pv.n = get("pv_n")?.extract()?;
        w.ph.n = get("ph_n")?.extract()?;
        w.lep.n = get("ln")?.extract()?;
        w.near_n = get("near_n")?.extract()?;
        w.tubes_valid = get("tubes_valid")?.extract()?;
        w.t = get("t")?.extract()?;
        w.stepc = get("stepc")?.extract()?;
        w.carried = get("carried")?.extract()?;
        w.flip_hold = get("flip_hold")?.extract()?;
        w.class_n = get("class_n")?.extract()?;
        w.string_energy = get("string_energy")?.extract()?;
        w.screen_len = get("screen_len")?.extract()?;
        w.eg_key = get("eg_key")?.extract()?;
        w.out = get("out")?.extract()?;
        w.pout = get("pout")?.extract()?;
        w.gout = get("gout")?.extract()?;
        w.hout = get("hout")?.extract()?;
        w.heo = get("heo")?.extract()?;
        w.counts = Counts(get("counts")?.extract()?);
        let vg: Vec<(f64, f64, (bool, i64, f64, f64), (bool, i64, f64, f64))> = get("vg")?.extract()?;
        let end = |t: (bool, i64, f64, f64)| VEnd { lepton: t.0, id: t.1, x: t.2, y: t.3 };
        w.vg = vg.into_iter().map(|v| VPhoton { age: v.0, life: v.1, a: end(v.2), b: end(v.3) }).collect();
        w.bonds = get("bonds")?.extract()?;
        let be: Vec<Vec<f64>> = get("be")?.extract()?;
        let ap: Vec<Vec<f64>> = get("ap")?.extract()?;
        e.set_atoms_rows(&be, &ap);
        let ac: [i64; 4] = get("atoms")?.extract()?;
        e.atoms.lines = ac[0];
        e.atoms.absorbed = ac[1];
        e.atoms.ionized = ac[2];
        e.atoms.escaped = ac[3];
        let log: Vec<(f64, String, String)> = get("log")?.extract()?;
        e.log = log.into_iter().collect();
        e.life_h = get("life_h")?.extract()?;
        copy_state(&mut e.nb, nb_addr);
        copy_state(&mut e.np, np_addr);
        phys.export_native(e);
        Ok(())
    }

    /// Engine.load: the scene `preset` (scale, seed), as the Python engine
    /// builds it. Returns the engine (the cooling temperature is `cool_t`).
    #[staticmethod]
    #[pyo3(signature = (preset, scale = 1.0, seed = None, set = None))]
    fn load(preset: &str, scale: f64, seed: Option<u64>, set: Option<HashMap<String, f64>>) -> Self {
        let set: Vec<(String, f64)> = set.unwrap_or_default().into_iter().collect();
        let refs: Vec<(&str, f64)> = set.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        let (e, cool) = NEngine::load_with(preset, scale, seed, &refs);
        Engine { e, cool }
    }

    #[getter]
    fn cool_t(&self) -> Option<f64> {
        self.cool
    }

    /// Sim.spawn
    #[pyo3(signature = (name, x, y, z=None, anti=false))]
    fn spawn(&mut self, name: &str, x: f64, y: f64, z: Option<f64>, anti: bool) -> usize {
        self.e.spawn(name, x, y, z, anti)
    }

    /// Sim.launch
    #[pyo3(signature = (name, x, y, dx, dy, t_mev, anti=false, z=None, dz=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn launch(&mut self, name: &str, x: f64, y: f64, dx: f64, dy: f64, t_mev: f64, anti: bool, z: Option<f64>, dz: f64) -> usize {
        self.e.launch(name, x, y, dx, dy, t_mev, anti, z, dz)
    }

    fn classify(&mut self) {
        self.e.classify();
    }

    /// A meson level (ψ(2S), χc1(1P), f₂(1270), ...) at rest at the collider's
    /// vertex, as a real q q̄ that decays in the sim. Returns whether it was made.
    fn make_level(&mut self, name: &str) -> bool {
        self.e.make_level(name)
    }

    /// Set a setting (P[key] = value).
    fn set(&mut self, key: &str, value: f64) {
        self.e.w.p.set(key, value);
    }

    /// One step (Sim.step).
    #[pyo3(signature = (dt=0.5))]
    fn step(&mut self, py: Python<'_>, dt: f64) {
        let e = &mut self.e;
        py.detach(|| e.step(dt));
    }

    /// Run `steps` steps.
    #[pyo3(signature = (steps, dt=0.5))]
    fn run(&mut self, py: Python<'_>, steps: usize, dt: f64) {
        let e = &mut self.e;
        py.detach(|| {
            for _ in 0..steps {
                e.step(dt);
            }
        });
    }

    /// Sim.ledger(): name -> (in the box, carried out).
    fn ledger<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in self.e.ledger() {
            d.set_item(k, v)?;
        }
        Ok(d)
    }

    /// The state as a dict (arrays copied; names as Sim's).
    fn export<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        let e = &mut self.e;
        let w = &mut e.w;
        for (name, v) in f_arrays(w) {
            d.set_item(name, v.clone().into_pyarray(py))?;
        }
        for (name, v) in i_arrays(w) {
            d.set_item(name, v.clone().into_pyarray(py))?;
        }
        d.set_item("n", w.n)?;
        d.set_item("uidc", w.uidc)?;
        d.set_item("hc", w.hc)?;
        d.set_item("gl_n", w.gl.n)?;
        d.set_item("fx_n", w.fx.n)?;
        d.set_item("pv_n", w.pv.n)?;
        d.set_item("ph_n", w.ph.n)?;
        d.set_item("ln", w.lep.n)?;
        d.set_item("near_n", w.near_n)?;
        d.set_item("tubes_valid", w.tubes_valid)?;
        d.set_item("t", w.t)?;
        d.set_item("stepc", w.stepc)?;
        d.set_item("carried", w.carried.to_vec())?;
        d.set_item("flip_hold", w.flip_hold)?;
        d.set_item("class_n", w.class_n)?;
        d.set_item("string_energy", w.string_energy)?;
        d.set_item("screen_len", w.screen_len)?;
        d.set_item("eg_key", w.eg_key)?;
        d.set_item("out", w.out.to_vec())?;
        d.set_item("pout", w.pout.to_vec())?;
        d.set_item("gout", w.gout.to_vec())?;
        d.set_item("hout", w.hout.to_vec())?;
        d.set_item("heo", w.heo.to_vec())?;
        d.set_item("counts", w.counts.0.clone())?;
        let vg = PyList::empty(py);
        for v in &w.vg {
            vg.append((v.age, v.life, (v.a.lepton, v.a.id, v.a.x, v.a.y), (v.b.lepton, v.b.id, v.b.x, v.b.y)))?;
        }
        d.set_item("vg", vg)?;
        d.set_item("bonds", w.bonds.clone())?;
        let p = PyDict::new(py);
        for (k, v) in &w.p.0 {
            p.set_item(k, *v)?;
        }
        d.set_item("P", p)?;
        let (be, ap) = e.atoms_rows();
        d.set_item("be", be.iter().map(|r| r.to_vec()).collect::<Vec<_>>())?;
        d.set_item("ap", ap.iter().map(|r| r.to_vec()).collect::<Vec<_>>())?;
        d.set_item("atoms", [e.atoms.lines, e.atoms.absorbed, e.atoms.ionized, e.atoms.escaped])?;
        d.set_item("log", e.log.iter().cloned().collect::<Vec<_>>())?;
        Ok(d)
    }

    /// Write the engine's random states to the given rnd_state_t addresses
    /// (Numba's layout), for comparison.
    fn rng_out(&self, nb_addr: usize, np_addr: usize) {
        write_state(&self.e.nb, nb_addr);
        write_state(&self.e.np, np_addr);
    }

    /// Sim.add: one quark.
    #[pyo3(signature = (x, y, c, anti=false, vx=0.0, vy=0.0, flav=0, spin=0, z=None, vz=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn add(&mut self, x: f64, y: f64, c: i64, anti: bool, vx: f64, vy: f64, flav: i64, spin: i64, z: Option<f64>, vz: f64) -> bool {
        self.e.add(x, y, c, anti as i64, vx, vy, flav, spin, z, vz)
    }

    /// Remove quark i (Sim.remove).
    fn remove(&mut self, i: usize) {
        self.e.remove(i);
    }

    /// One parameter, or `default` when unset.
    #[pyo3(signature = (key, default=0.0))]
    fn get(&self, key: &str, default: f64) -> f64 {
        self.e.w.p.get(key, default)
    }

    /// All parameters as a dict.
    fn params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.e.w.p.0 {
            d.set_item(k, *v)?;
        }
        Ok(d)
    }

    /// A copy of one live quark array (first n entries): x y z vx vy vz
    /// (float), uid c a fl hg label nlabel kinds (int; label/nlabel/kinds as of
    /// the last classify).
    fn array<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
        let w = &self.e.w;
        let n = w.n;
        let q = &w.q;
        let f = |v: &Vec<f64>| v[..n].to_vec().into_pyarray(py).into_any();
        let i = |v: &Vec<i64>, m: usize| v[..m.min(v.len())].to_vec().into_pyarray(py).into_any();
        Ok(match name {
            "x" => f(&q.x),
            "y" => f(&q.y),
            "z" => f(&q.z),
            "vx" => f(&q.vx),
            "vy" => f(&q.vy),
            "vz" => f(&q.vz),
            "uid" => i(&q.uid, n),
            "c" => i(&q.c, n),
            "a" => i(&q.a, n),
            "fl" => i(&q.fl, n),
            "hg" => i(&q.hg, n),
            "label" => i(&w.cl.label, n),
            "nlabel" => i(&w.ncl_n.label, n),
            "kinds" => i(&w.cl.kinds, w.cl.n),
            "nkinds" => i(&w.ncl_n.kinds, w.ncl_n.n),
            _ => return Err(PyKeyError::new_err(name.to_string())),
        })
    }

    /// Add (dvx, dvy, dvz) to the velocities of quarks idx (Group.kick).
    #[pyo3(signature = (idx, dvx, dvy, dvz=0.0))]
    fn kick(&mut self, idx: Vec<usize>, dvx: f64, dvy: f64, dvz: f64) {
        let n = self.e.w.n;
        let q = &mut self.e.w.q;
        for i in idx.into_iter().filter(|&i| i < n) {
            q.vx[i] += dvx;
            q.vy[i] += dvy;
            q.vz[i] += dvz;
        }
    }

    /// The nuclei the atoms layer sees: [(x, y, Z, A)], biggest A first.
    fn nuclei(&self) -> Vec<(f64, f64, i64, i64)> {
        let mut v: Vec<_> = self.e.atoms.nuc.iter().map(|n| (n.0, n.1, n.3, n.4)).collect();
        v.sort_by(|a, b| b.3.cmp(&a.3));
        v
    }

    /// Collider.fire: one beam crossing; False while one is in flight.
    fn fire(&mut self) -> bool {
        self.e.col_op(|col, c| col.fire(c))
    }

    /// The ID of the last collision fired (e.g. 'pp-900-3141592653'), or None.
    #[getter]
    fn event_id(&self) -> Option<String> {
        self.e.event_id().map(str::to_string)
    }

    /// Fire collision `id` again (its settings, an emptied box, its seed).
    fn replay(&mut self, id: &str) -> PyResult<()> {
        self.e.replay(id).map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// Collider.pending: the time the beams meet, while they close in.
    #[getter]
    fn col_pending(&self) -> Option<f64> {
        self.e.col.pending
    }

    /// Collider.reset_stats
    fn reset_stats(&mut self) {
        self.e.col.reset_stats();
    }

    /// The decay log (Decays.log): [(t, kind, text)], oldest first.
    fn log(&self) -> Vec<(f64, String, String)> {
        self.e.log.iter().cloned().collect()
    }

    /// Collider event log: [(t, text)], oldest first.
    fn events(&self) -> Vec<(f64, String)> {
        self.e.col.events.iter().map(|e| (e.t, e.text.clone())).collect()
    }

    #[getter]
    fn n(&self) -> usize {
        self.e.w.n
    }

    #[getter]
    fn t(&self) -> f64 {
        self.e.w.t
    }
}

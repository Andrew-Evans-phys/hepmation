//! Python module `hepmation`: the Rust engine as seen from Python.
//!
//! Phase 1 of the rebuild: the particle state lives in arrays Rust allocates
//! and Python shares (no copies), so the Python engine and its Numba kernels
//! run unchanged on Rust-allocated memory while modules move to Rust one by
//! one. Also exposes the core's random numbers, neighbor grid and species
//! tables so Python tests can check them.

use numpy::{IntoPyArray, PyArray1, PyArrayMethods, PyReadonlyArray1};
use pyo3::prelude::*;
use hepmation_core::{grid::Grid, rng, species::Species, units};

/// Backend name, as `color_charge.engine.BACKEND`.
const BACKEND: &str = "rust";

mod collider;
mod native;
mod render;
mod physics;

fn f64_zeros(py: Python<'_>, n: usize) -> Py<PyArray1<f64>> {
    vec![0.0f64; n].into_pyarray(py).unbind()
}

fn i64_full(py: Python<'_>, n: usize, v: i64) -> Py<PyArray1<i64>> {
    vec![v; n].into_pyarray(py).unbind()
}

/// Quark, photon and lepton arrays, allocated by Rust and shared with Python.
/// Attribute names follow the Python engine's (Sim) so it can adopt them as
/// they are: x y z vx vy vz c a fl sp uid age hg (quarks), ph_* (photons),
/// l* (leptons).
#[pyclass(module = "hepmation")]
pub struct State {
    #[pyo3(get)]
    cap: usize,
    #[pyo3(get)]
    x: Py<PyArray1<f64>>,
    #[pyo3(get)]
    y: Py<PyArray1<f64>>,
    #[pyo3(get)]
    z: Py<PyArray1<f64>>,
    #[pyo3(get)]
    vx: Py<PyArray1<f64>>,
    #[pyo3(get)]
    vy: Py<PyArray1<f64>>,
    #[pyo3(get)]
    vz: Py<PyArray1<f64>>,
    #[pyo3(get)]
    c: Py<PyArray1<i64>>,
    #[pyo3(get)]
    a: Py<PyArray1<i64>>,
    #[pyo3(get)]
    fl: Py<PyArray1<i64>>,
    #[pyo3(get)]
    sp: Py<PyArray1<i64>>,
    #[pyo3(get)]
    uid: Py<PyArray1<i64>>,
    #[pyo3(get)]
    age: Py<PyArray1<f64>>,
    #[pyo3(get)]
    hg: Py<PyArray1<i64>>,
    #[pyo3(get)]
    ph_x: Py<PyArray1<f64>>,
    #[pyo3(get)]
    ph_y: Py<PyArray1<f64>>,
    #[pyo3(get)]
    ph_z: Py<PyArray1<f64>>,
    #[pyo3(get)]
    ph_px: Py<PyArray1<f64>>,
    #[pyo3(get)]
    ph_py: Py<PyArray1<f64>>,
    #[pyo3(get)]
    ph_pz: Py<PyArray1<f64>>,
    #[pyo3(get)]
    ph_t: Py<PyArray1<f64>>,
    #[pyo3(get)]
    ph_n: Py<PyArray1<i64>>,
    #[pyo3(get)]
    lx: Py<PyArray1<f64>>,
    #[pyo3(get)]
    ly: Py<PyArray1<f64>>,
    #[pyo3(get)]
    lz: Py<PyArray1<f64>>,
    #[pyo3(get)]
    lvx: Py<PyArray1<f64>>,
    #[pyo3(get)]
    lvy: Py<PyArray1<f64>>,
    #[pyo3(get)]
    lvz: Py<PyArray1<f64>>,
    #[pyo3(get)]
    lk: Py<PyArray1<i64>>,
    #[pyo3(get)]
    ln: Py<PyArray1<i64>>,
}

#[pymethods]
impl State {
    #[new]
    #[pyo3(signature = (cap, phcap, lcap))]
    fn new(py: Python<'_>, cap: usize, phcap: usize, lcap: usize) -> Self {
        State {
            cap,
            x: f64_zeros(py, cap),
            y: f64_zeros(py, cap),
            z: f64_zeros(py, cap),
            vx: f64_zeros(py, cap),
            vy: f64_zeros(py, cap),
            vz: f64_zeros(py, cap),
            c: i64_full(py, cap, 0),
            a: i64_full(py, cap, 0),
            fl: i64_full(py, cap, 0),
            sp: i64_full(py, cap, 1),
            uid: i64_full(py, cap, 0),
            age: f64_zeros(py, cap),
            hg: i64_full(py, cap, -1),
            ph_x: f64_zeros(py, phcap),
            ph_y: f64_zeros(py, phcap),
            ph_z: f64_zeros(py, phcap),
            ph_px: f64_zeros(py, phcap),
            ph_py: f64_zeros(py, phcap),
            ph_pz: f64_zeros(py, phcap),
            ph_t: f64_zeros(py, phcap),
            ph_n: i64_full(py, 1, 0),
            lx: f64_zeros(py, lcap),
            ly: f64_zeros(py, lcap),
            lz: f64_zeros(py, lcap),
            lvx: f64_zeros(py, lcap),
            lvy: f64_zeros(py, lcap),
            lvz: f64_zeros(py, lcap),
            lk: i64_full(py, lcap, 0),
            ln: i64_full(py, 1, 0),
        }
    }

    /// Slots of `uids` among the first n quarks (-1 where absent).
    fn slots_of<'py>(&self, py: Python<'py>, n: usize, uids: PyReadonlyArray1<'py, i64>) -> Bound<'py, PyArray1<i64>> {
        let cur = self.uid.bind(py).readonly();
        let cur = &cur.as_slice().unwrap()[..n];
        let mut map = hepmation_core::ids::IdMap::new();
        map.rebuild(cur);
        uids.as_array().iter().map(|&u| map.get(u).map_or(-1, |s| s as i64)).collect::<Vec<_>>().into_pyarray(py)
    }

    /// (charge x 3, baryon number x 3) of the first n quarks.
    fn charge3_baryon3(&self, py: Python<'_>, n: usize) -> (i64, i64) {
        let fl = self.fl.bind(py).readonly();
        let a = self.a.bind(py).readonly();
        let (fl, a) = (fl.as_slice().unwrap(), a.as_slice().unwrap());
        let q3 = [2i64, -1, -1, 2, -1];
        let (mut q, mut b) = (0, 0);
        for i in 0..n {
            let s = if a[i] != 0 { -1 } else { 1 };
            q += s * q3[fl[i] as usize];
            b += s;
        }
        (q, b)
    }

    /// Pairs (i < j) of the first n quarks closer than r, periodic box (W, H, D),
    /// found with the core's neighbor grid: an array of shape (m, 2).
    fn pairs_within<'py>(&self, py: Python<'py>, n: usize, r: f64, w: f64, h: f64, d: f64) -> Bound<'py, PyArray1<i64>> {
        let (x, y, z) = (self.x.bind(py).readonly(), self.y.bind(py).readonly(), self.z.bind(py).readonly());
        let (x, y, z) = (x.as_slice().unwrap(), y.as_slice().unwrap(), z.as_slice().unwrap());
        let mut g = Grid::new(w, h, d, r);
        g.build(x, y, z, n);
        let p = g.pairs_within(x, y, z, r);
        p.iter().flat_map(|&(i, j)| [i as i64, j as i64]).collect::<Vec<_>>().into_pyarray(py)
    }
}

/// Counter-based random numbers (Philox4x64-10).
#[pyclass(module = "hepmation")]
pub struct Rng(rng::Rng);

#[pymethods]
impl Rng {
    #[new]
    fn new(seed: u64) -> Self {
        Rng(rng::Rng::new(seed))
    }

    /// Four uniforms in [0, 1) for (step, uid, process, draw).
    fn uniform4(&self, step: u64, uid: u64, process: u64, draw: u64) -> [f64; 4] {
        self.0.uniform4(step, uid, process, draw)
    }
}

/// One raw Philox4x64-10 block (for checks against numpy.random.Philox).
#[pyfunction]
fn philox4x64(ctr: [u64; 4], key: [u64; 2]) -> [u64; 4] {
    rng::philox4x64(ctr, key)
}

/// Species tables: dict with baryons, mesons, leptons (lists of dicts).
#[pyfunction]
fn species(py: Python<'_>) -> PyResult<Py<PyAny>> {
    let s = Species::builtin();
    let d = pyo3::types::PyDict::new(py);
    let b = pyo3::types::PyList::empty(py);
    for x in &s.baryons {
        let e = pyo3::types::PyDict::new(py);
        e.set_item("name", &x.name)?;
        e.set_item("quarks", &x.quarks)?;
        e.set_item("spin_type", x.spin_type)?;
        e.set_item("mass_mev", x.mass_mev)?;
        b.append(e)?;
    }
    let m = pyo3::types::PyList::empty(py);
    for x in &s.mesons {
        let e = pyo3::types::PyDict::new(py);
        e.set_item("name", &x.name)?;
        e.set_item("quark", &x.quark)?;
        e.set_item("antiquark", &x.antiquark)?;
        e.set_item("spin", x.spin)?;
        e.set_item("mass_mev", x.mass_mev)?;
        m.append(e)?;
    }
    let l = pyo3::types::PyList::empty(py);
    for x in &s.leptons {
        l.append(&x.name)?;
    }
    d.set_item("baryons", b)?;
    d.set_item("mesons", m)?;
    d.set_item("leptons", l)?;
    Ok(d.into_any().unbind())
}

/// The collider's custom-beam labels, in colA/colB order.
#[pyfunction]
fn beam_labels() -> Vec<&'static str> {
    hepmation_physics::collider::beams::BEAMS.iter().map(|b| b.2).collect()
}

/// Use an LHAPDF set the user downloaded (its folder, .info or member file)
/// for the collider's parton densities; returns (name, description,
/// reference). Pictures made while it is active carry a label naming it.
#[pyfunction]
fn load_pdf_set(path: &str) -> PyResult<(String, String, String)> {
    let p = hepmation_physics::pdf::load_set(std::path::Path::new(path))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok((p.info.name.clone(), p.info.desc.clone(), p.info.reference.clone()))
}

/// Go back to HEPmation's built-in toy parton densities.
#[pyfunction]
fn use_toy_pdf() {
    hepmation_physics::pdf::use_toy();
}

/// The label pictures carry while a user PDF set is active (None with the toy).
#[pyfunction]
fn pdf_label() -> Option<String> {
    hepmation_physics::pdf::label()
}

/// x f(x, Q) of PDG id pid (21 the gluon) from the active densities.
#[pyfunction]
fn pdf_xfx(pid: i32, x: f64, q: f64) -> f64 {
    hepmation_physics::pdf::active().xfx(pid, x, q * q)
}

#[pymodule]
#[pyo3(name = "_native")]
fn hepmation(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("BACKEND", BACKEND)?;
    m.add("PRODUCT_NAME", hepmation_core::PRODUCT_NAME)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("E0_MEV", units::E0_MEV)?;
    m.add("P0_MEV", units::P0_MEV)?;
    m.add("C_LIGHT", units::C_LIGHT)?;
    m.add("CONSTS_JSON", hepmation_engine::consts::raw())?;
    m.add_class::<State>()?;
    m.add_class::<Rng>()?;
    m.add_class::<physics::Physics>()?;
    m.add_class::<native::Engine>()?;
    m.add_class::<render::Renderer>()?;
    m.add_function(wrap_pyfunction!(philox4x64, m)?)?;
    m.add_function(wrap_pyfunction!(species, m)?)?;
    m.add_function(wrap_pyfunction!(beam_labels, m)?)?;
    m.add_function(wrap_pyfunction!(collider::collider_gen, m)?)?;
    m.add_function(wrap_pyfunction!(load_pdf_set, m)?)?;
    m.add_function(wrap_pyfunction!(use_toy_pdf, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_label, m)?)?;
    m.add_function(wrap_pyfunction!(pdf_xfx, m)?)?;
    Ok(())
}

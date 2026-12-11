//! Phase 2 bindings: forces, integrator and hadron inertia in Rust, called by
//! the Python engine's Sim.step when QCD_PHYS=rust. Arrays come in a dict by
//! the Python engine's names and are changed in place; the GIL is released
//! while the physics runs.

use hepmation_core::species::{Lookup, Species};
use hepmation_physics::hadron::{hadron_forces, HadronParams};
use hepmation_physics::inertia::{Inertia, Start};
use hepmation_physics::strong::env::{Consts, Env, Fixed, St};
use hepmation_physics::strong::flips::hadron_ac;
use hepmation_physics::strong::kinks;
use hepmation_physics::em;
use hepmation_physics::em::leptons::Lep;
use hepmation_physics::em::pions::{Labels, Pv};
use hepmation_physics::strong::numba_rng::NumbaRng;
use hepmation_physics::strong::strings::{hadron_ef, Fx};
use hepmation_physics::strong::events::{step_events, Extra, Gl, Ph};
use hepmation_physics::motion::{Motion, MotionParams, Particles};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn get<'py, T: FromPyObjectOwned<'py>>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<T> {
    d.get_item(k)?.ok_or_else(|| PyKeyError::new_err(k.to_string()))?.extract::<T>().map_err(Into::into)
}

fn chan_tuple(c: &hepmation_physics::weak::tables::Channel) -> ChanTuple {
    (c.kind.name().to_string(), c.heir.clone(), c.hadrons.clone(), c.leptons.clone(), c.photons, c.gamma, c.text.clone(),
     c.fixed, c.string, c.gluons.map(|g| g.to_string()))
}

type ChanTuple = (String, Option<Vec<i64>>, Vec<Vec<(i64, i64)>>, Vec<i64>, i64, f64, String, Option<f64>, bool, Option<String>);

fn f1<'py>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<Bound<'py, PyArray1<f64>>> {
    Ok(d.get_item(k)?.ok_or_else(|| PyKeyError::new_err(k.to_string()))?.cast_into::<PyArray1<f64>>()?)
}

fn i1<'py>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<Bound<'py, PyArray1<i64>>> {
    Ok(d.get_item(k)?.ok_or_else(|| PyKeyError::new_err(k.to_string()))?.cast_into::<PyArray1<i64>>()?)
}

fn f2<'py>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<Bound<'py, PyArray2<f64>>> {
    Ok(d.get_item(k)?.ok_or_else(|| PyKeyError::new_err(k.to_string()))?.cast_into::<PyArray2<f64>>()?)
}

fn params(p: &Bound<'_, PyDict>) -> PyResult<MotionParams> {
    let cvx: Vec<f64> = get(p, "cvx")?;
    let cvy: Vec<f64> = get(p, "cvy")?;
    Ok(MotionParams {
        w: get(p, "W")?,
        h: get(p, "H")?,
        d: get(p, "D")?,
        rc: get(p, "rc")?,
        r0: get(p, "r0")?,
        core: get(p, "core")?,
        pauli: get(p, "pauli")?,
        rpauli: get(p, "rPauli")?,
        rswap: get(p, "rSwap")?,
        rann: get(p, "rAnn")?,
        alphas: get(p, "alphaS")?,
        gamma: get(p, "gamma")?,
        temp: get(p, "T")?,
        rdpd: get(p, "rDPD")?,
        vmax: get(p, "vmax")?,
        thermo: get(p, "thermo")?,
        flavor: get::<f64>(p, "flavor")? > 0.5,
        stepc: get(p, "stepc")?,
        sigmas: get(p, "sigmaS")?,
        hbarc: get(p, "HBARC")?,
        eps_q2: get(p, "EPS_Q2")?,
        g_dpd: get(p, "G_DPD")?,
        c_light: get(p, "C_LIGHT")?,
        sig_adj: get(p, "SIG_ADJ")?,
        eps_bond: get(p, "EPS_BOND")?,
        cvx: [cvx[0], cvx[1], cvx[2]],
        cvy: [cvy[0], cvy[1], cvy[2]],
    })
}

/// Forces, motion and hadron inertia of the Rust engine, with scratch kept
/// between steps.
#[pyclass(module = "hepmation")]
pub struct Physics {
    motion: Motion,
    inertia: Inertia,
    lookup: Lookup,
    hadron: HadronParams,
    fixed: Option<Fixed>,
    decay: Option<DecayRt>,
    col: Option<hepmation_physics::collider::col::Collider>,
}

/// The decay engine's tables, the excited-split thresholds and this step's jobs.
pub(crate) struct DecayRt {
    pub(crate) t: hepmation_physics::weak::tables::Tables<'static>,
    pub(crate) d: hepmation_physics::weak::tables::DecayTables,
    thr: std::collections::HashMap<(i64, i64), f64>,
    jobs: Vec<hepmation_physics::weak::runtime::Job>,
    kst: std::collections::HashMap<(i64, i64), [hepmation_physics::weak::mixing::Cx; 2]>,
    bst: std::collections::HashMap<(i64, i64), (i64, f64)>,
    cfg: hepmation_physics::weak::mixing::MixCfg,
}

pub(crate) fn builtin() -> &'static (Species, Lookup) {
    static B: std::sync::OnceLock<(Species, Lookup)> = std::sync::OnceLock::new();
    B.get_or_init(|| {
        let sp = Species::builtin();
        let lk = Lookup::new(&sp);
        (sp, lk)
    })
}

macro_rules! state {
    ($arrs:expr, $n:expr, $s:ident) => {
        let (x, y, z) = (f1($arrs, "x")?, f1($arrs, "y")?, f1($arrs, "z")?);
        let (vx, vy, vz) = (f1($arrs, "vx")?, f1($arrs, "vy")?, f1($arrs, "vz")?);
        let (c, a, fl, sp, hg, uid) = (i1($arrs, "c")?, i1($arrs, "a")?, i1($arrs, "fl")?, i1($arrs, "sp")?, i1($arrs, "hg")?, i1($arrs, "uid")?);
        let age = f1($arrs, "age")?;
        let (mut x, mut y, mut z) = (x.readwrite(), y.readwrite(), z.readwrite());
        let (mut vx, mut vy, mut vz) = (vx.readwrite(), vy.readwrite(), vz.readwrite());
        let (mut c, mut a, mut fl, mut sp, mut hg, mut uid) = (c.readwrite(), a.readwrite(), fl.readwrite(), sp.readwrite(), hg.readwrite(), uid.readwrite());
        let mut age = age.readwrite();
        #[allow(unused_mut)]
        let mut $s = St {
            n: $n,
            x: x.as_slice_mut()?,
            y: y.as_slice_mut()?,
            z: z.as_slice_mut()?,
            vx: vx.as_slice_mut()?,
            vy: vy.as_slice_mut()?,
            vz: vz.as_slice_mut()?,
            c: c.as_slice_mut()?,
            a: a.as_slice_mut()?,
            fl: fl.as_slice_mut()?,
            sp: sp.as_slice_mut()?,
            hg: hg.as_slice_mut()?,
            uid: uid.as_slice_mut()?,
            age: age.as_slice_mut()?,
        };
    };
}


macro_rules! fx_state {
    ($d:expr, $f:ident, $ns:ident) => {
        let (fxx, fxy, fxt) = (f1($d, "fx_x")?, f1($d, "fx_y")?, f1($d, "fx_t")?);
        let (fxc, fxk, fxn) = (i1($d, "fx_c")?, i1($d, "fx_k")?, i1($d, "fx_n")?);
        let (mut fxx, mut fxy, mut fxt) = (fxx.readwrite(), fxy.readwrite(), fxt.readwrite());
        let (mut fxc, mut fxk, mut fxn) = (fxc.readwrite(), fxk.readwrite(), fxn.readwrite());
        let $ns = fxn.as_slice_mut()?;
        let n0 = $ns[0];
        // Some call sites only read this state.
        #[allow(unused_mut)]
        let mut $f = Fx { x: fxx.as_slice_mut()?, y: fxy.as_slice_mut()?, t: fxt.as_slice_mut()?, c: fxc.as_slice_mut()?,
                          k: fxk.as_slice_mut()?, n: n0 };
    };
}

macro_rules! ph_state {
    ($d:expr, $p:ident, $ns:ident) => {
        let (px, py, pz) = (f1($d, "ph_x")?, f1($d, "ph_y")?, f1($d, "ph_z")?);
        let (ppx, ppy, ppz, pt, pn) = (f1($d, "ph_px")?, f1($d, "ph_py")?, f1($d, "ph_pz")?, f1($d, "ph_t")?, i1($d, "ph_n")?);
        let (mut px, mut py, mut pz) = (px.readwrite(), py.readwrite(), pz.readwrite());
        let (mut ppx, mut ppy, mut ppz, mut pt, mut pn) = (ppx.readwrite(), ppy.readwrite(), ppz.readwrite(), pt.readwrite(), pn.readwrite());
        let $ns = pn.as_slice_mut()?;
        let n0 = $ns[0];
        // Some call sites only read this state.
        #[allow(unused_mut)]
        let mut $p = Ph { x: px.as_slice_mut()?, y: py.as_slice_mut()?, z: pz.as_slice_mut()?, px: ppx.as_slice_mut()?,
                          py: ppy.as_slice_mut()?, pz: ppz.as_slice_mut()?, t: pt.as_slice_mut()?, n: n0 };
    };
}

macro_rules! lep_state {
    ($d:expr, $l:ident, $ns:ident) => {
        let (lx, ly, lz) = (f1($d, "lx")?, f1($d, "ly")?, f1($d, "lz")?);
        let (lvx, lvy, lvz, lk, ln) = (f1($d, "lvx")?, f1($d, "lvy")?, f1($d, "lvz")?, i1($d, "lk")?, i1($d, "ln")?);
        let (mut lx, mut ly, mut lz) = (lx.readwrite(), ly.readwrite(), lz.readwrite());
        let (mut lvx, mut lvy, mut lvz, mut lk, mut ln) = (lvx.readwrite(), lvy.readwrite(), lvz.readwrite(), lk.readwrite(), ln.readwrite());
        let $ns = ln.as_slice_mut()?;
        let n0 = $ns[0];
        // Some call sites only read this state.
        #[allow(unused_mut)]
        let mut $l = Lep { x: lx.as_slice_mut()?, y: ly.as_slice_mut()?, z: lz.as_slice_mut()?, vx: lvx.as_slice_mut()?,
                           vy: lvy.as_slice_mut()?, vz: lvz.as_slice_mut()?, k: lk.as_slice_mut()?, n: n0 };
    };
}

#[pymethods]
impl Physics {
    #[new]
    fn new() -> Self {
        Physics {
            motion: Motion::new(),
            inertia: Inertia::new(),
            lookup: Lookup::new(&Species::builtin()),
            hadron: HadronParams::default(),
            fixed: None,
            decay: None,
            col: None,
        }
    }

    /// One step of forces and motion for the first n quarks (string-flip
    /// model, thermostat pair or off). arrs: x y z vx vy vz c a fl sp hg age
    /// near nearJ (1-D) and thf thn (capacity x 3). bonds: flat (i, j) slot
    /// pairs. Returns the random-event candidates (i, j, flags) in pair order:
    /// flags bit 0 asks for a gluon-exchange draw, bit 1 an annihilation draw.
    #[allow(clippy::type_complexity)]
    fn motion_step<'py>(
        &mut self,
        py: Python<'py>,
        arrs: &Bound<'py, PyDict>,
        n: usize,
        prm: &Bound<'py, PyDict>,
        bonds: PyReadonlyArray1<'py, i64>,
        dt: f64,
    ) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<u8>>)> {
        let mp = params(prm)?;
        let b: Vec<(i64, i64)> = bonds.as_slice()?.chunks_exact(2).map(|c| (c[0], c[1])).collect();
        let (x, y, z) = (f1(arrs, "x")?, f1(arrs, "y")?, f1(arrs, "z")?);
        let (vx, vy, vz) = (f1(arrs, "vx")?, f1(arrs, "vy")?, f1(arrs, "vz")?);
        let (c, a, fl, sp, hg) = (i1(arrs, "c")?, i1(arrs, "a")?, i1(arrs, "fl")?, i1(arrs, "sp")?, i1(arrs, "hg")?);
        let (age, near, near_j) = (f1(arrs, "age")?, f1(arrs, "near")?, i1(arrs, "nearJ")?);
        let (thf, thn) = (f2(arrs, "thf")?, f2(arrs, "thn")?);
        let (mut x, mut y, mut z) = (x.readwrite(), y.readwrite(), z.readwrite());
        let (mut vx, mut vy, mut vz) = (vx.readwrite(), vy.readwrite(), vz.readwrite());
        let (c, a, fl, sp, hg) = (c.readonly(), a.readonly(), fl.readonly(), sp.readonly(), hg.readonly());
        let (mut age, mut near, mut near_j) = (age.readwrite(), near.readwrite(), near_j.readwrite());
        let (mut thf, mut thn) = (thf.readwrite(), thn.readwrite());
        let mut p = Particles {
            x: &mut x.as_slice_mut()?[..n],
            y: &mut y.as_slice_mut()?[..n],
            z: &mut z.as_slice_mut()?[..n],
            vx: &mut vx.as_slice_mut()?[..n],
            vy: &mut vy.as_slice_mut()?[..n],
            vz: &mut vz.as_slice_mut()?[..n],
            c: &c.as_slice()?[..n],
            a: &a.as_slice()?[..n],
            fl: &fl.as_slice()?[..n],
            sp: &sp.as_slice()?[..n],
            hg: &hg.as_slice()?[..n],
            age: &mut age.as_slice_mut()?[..n],
            thf: &mut thf.as_slice_mut()?[..3 * n],
            thn: &mut thn.as_slice_mut()?[..3 * n],
            near: &mut near.as_slice_mut()?[..n],
            near_j: &mut near_j.as_slice_mut()?[..n],
        };
        let m = &mut self.motion;
        py.detach(|| m.step(&mut p, n, &mp, &b, dt));
        Ok((
            m.cand_i.clone().into_pyarray(py),
            m.cand_j.clone().into_pyarray(py),
            m.cand_f.clone().into_pyarray(py),
        ))
    }

    /// Hadron inertia (kernels.inertia_kernel) for the first n quarks, from
    /// the start state hg0 uid0 vx0 vy0 vz0 (first n0). Returns the number of
    /// hadrons fixed.
    fn inertia(&mut self, py: Python<'_>, arrs: &Bound<'_, PyDict>, n: usize, n0: usize) -> PyResult<usize> {
        let (vx, vy, vz) = (f1(arrs, "vx")?, f1(arrs, "vy")?, f1(arrs, "vz")?);
        let (hg, uid, a, fl, sp) = (i1(arrs, "hg")?, i1(arrs, "uid")?, i1(arrs, "a")?, i1(arrs, "fl")?, i1(arrs, "sp")?);
        let (hg0, uid0) = (i1(arrs, "hg0")?, i1(arrs, "uid0")?);
        let (vx0, vy0, vz0) = (f1(arrs, "vx0")?, f1(arrs, "vy0")?, f1(arrs, "vz0")?);
        let (thf, thn) = (f2(arrs, "thf")?, f2(arrs, "thn")?);
        let (mut vx, mut vy, mut vz) = (vx.readwrite(), vy.readwrite(), vz.readwrite());
        let (hg, uid, a, fl, sp) = (hg.readonly(), uid.readonly(), a.readonly(), fl.readonly(), sp.readonly());
        let (hg0, uid0, vx0, vy0, vz0) = (hg0.readonly(), uid0.readonly(), vx0.readonly(), vy0.readonly(), vz0.readonly());
        let (thf, thn) = (thf.readonly(), thn.readonly());
        let st = Start {
            hg: &hg0.as_slice()?[..n0],
            uid: &uid0.as_slice()?[..n0],
            vx: &vx0.as_slice()?[..n0],
            vy: &vy0.as_slice()?[..n0],
            vz: &vz0.as_slice()?[..n0],
        };
        let (vxs, vys, vzs) = (vx.as_slice_mut()?, vy.as_slice_mut()?, vz.as_slice_mut()?);
        let (hgs, uids, as_, fls, sps) = (hg.as_slice()?, uid.as_slice()?, a.as_slice()?, fl.as_slice()?, sp.as_slice()?);
        let (thfs, thns) = (thf.as_slice()?, thn.as_slice()?);
        let (inr, lk) = (&mut self.inertia, &self.lookup);
        Ok(py.detach(|| inr.apply(lk, vxs, vys, vzs, hgs, uids, as_, fls, sps, n, &st, thfs, thns)))
    }

    /// The hyperfine coefficient (E0) of every meson and baryon species
    /// (kernels.MES_HF, BAR_HF), needed by hadron_forces.
    fn set_hyperfine(&mut self, mes_hf: Vec<f64>, bar_hf: Vec<f64>) -> PyResult<()> {
        if mes_hf.len() != self.lookup.mes_m.len() || bar_hf.len() != self.lookup.bar_m.len() {
            return Err(pyo3::exceptions::PyValueError::new_err("hyperfine tables do not match the species tables"));
        }
        self.hadron.mes_hf = mes_hf;
        self.hadron.bar_hf = bar_hf;
        Ok(())
    }

    /// The forces inside hadrons (kernels.hadron_kernel section D). hm: the
    /// hadrons' members (rows of 3, -1 for none), first nh rows. prm: W H D
    /// sigmaS ac zp EPS_Q2 DMIN2 R_HFS RC_HF4.
    fn hadron_forces(&mut self, py: Python<'_>, arrs: &Bound<'_, PyDict>, hm: PyReadonlyArray2<'_, i64>, nh: usize,
                     prm: &Bound<'_, PyDict>, dt: f64) -> PyResult<()> {
        if self.hadron.mes_hf.is_empty() {
            return Err(pyo3::exceptions::PyRuntimeError::new_err("call set_hyperfine first"));
        }
        let hp = &mut self.hadron;
        hp.w = get(prm, "W")?;
        hp.h = get(prm, "H")?;
        hp.d = get(prm, "D")?;
        hp.sig = get(prm, "sigmaS")?;
        hp.ac = get(prm, "ac")?;
        hp.zp = get(prm, "zp")?;
        hp.eps_q2 = get(prm, "EPS_Q2")?;
        hp.dmin2 = get(prm, "DMIN2")?;
        hp.r_hfs = get(prm, "R_HFS")?;
        hp.rc_hf4 = get(prm, "RC_HF4")?;
        let rows: Vec<[i64; 3]> = hm.as_slice()?.chunks_exact(3).take(nh).map(|r| [r[0], r[1], r[2]]).collect();
        let (x, y, z) = (f1(arrs, "x")?, f1(arrs, "y")?, f1(arrs, "z")?);
        let (vx, vy, vz) = (f1(arrs, "vx")?, f1(arrs, "vy")?, f1(arrs, "vz")?);
        let (a, fl, sp) = (i1(arrs, "a")?, i1(arrs, "fl")?, i1(arrs, "sp")?);
        let (x, y, z) = (x.readonly(), y.readonly(), z.readonly());
        let (mut vx, mut vy, mut vz) = (vx.readwrite(), vy.readwrite(), vz.readwrite());
        let (a, fl, sp) = (a.readonly(), fl.readonly(), sp.readonly());
        let (xs, ys, zs) = (x.as_slice()?, y.as_slice()?, z.as_slice()?);
        let (vxs, vys, vzs) = (vx.as_slice_mut()?, vy.as_slice_mut()?, vz.as_slice_mut()?);
        let (as_, fls, sps) = (a.as_slice()?, fl.as_slice()?, sp.as_slice()?);
        let (hp, lk) = (&self.hadron, &self.lookup);
        py.detach(|| hadron_forces(hp, lk, &rows, xs, ys, zs, vxs, vys, vzs, as_, fls, sps, dt));
        Ok(())
    }

    /// kernels.py's constants and prm offsets (a dict of name -> number),
    /// the color arrows and the hyperfine tables, for the strong events.
    #[pyo3(signature = (consts, cvx, cvy, mes_hf, bar_hf, tables=None))]
    fn set_constants(&mut self, consts: std::collections::HashMap<String, f64>, cvx: [f64; 3], cvy: [f64; 3],
                     mes_hf: Vec<f64>, bar_hf: Vec<f64>, tables: Option<std::collections::HashMap<String, Vec<f64>>>) {
        let mut f = Fixed::new(Consts(consts), cvx, cvy, mes_hf, bar_hf);
        f.tables = tables.unwrap_or_default();
        self.fixed = Some(f);
    }

    /// hadron_kernel sections A-C (validate, flips, formation) on the first n
    /// particles, drawing from Numba's random state at rng_addr. Returns
    /// (hm, nh, flips, formed); hc (1 element) is the hadron id counter.
    #[allow(clippy::too_many_arguments)]
    fn hadron_ac<'py>(&mut self, py: Python<'py>, arrs: &Bound<'py, PyDict>, n: usize, prm: PyReadonlyArray1<'py, f64>,
                      hc: &Bound<'py, PyArray1<i64>>, dt: f64, rng_addr: usize)
                      -> PyResult<(Bound<'py, PyArray2<i64>>, usize, usize, usize)> {
        let fixed = self.fixed.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call set_constants first"))?;
        state!(arrs, n, st);
        let mut hcw = hc.readwrite();
        let hcs = hcw.as_slice_mut()?;
        let prm = prm.as_slice()?;
        let env = Env { prm, k: fixed, lk: &self.lookup };
        let mut hcv = hcs[0];
        // SAFETY: the address is Numba's live state for this thread, and no
        // Numba code runs while this call holds it (the GIL is held)
        let mut rng = unsafe { NumbaRng::from_addr(rng_addr) };
        let g = hadron_ac(&env, &mut st, &mut rng, &mut hcv, dt);
        hcs[0] = hcv;
        let flat: Vec<i64> = g.hm.iter().flat_map(|r| r.iter().copied()).collect();
        let arr = numpy::ndarray::Array2::from_shape_vec((g.hm.len(), 3), flat).unwrap();
        Ok((arr.into_pyarray(py), g.nh, g.nflip, g.nform))
    }

    /// hadron_kernel sections E-F (strings on loose color, vacuum pairs,
    /// string breaking) after hadron_ac and the forces. fx holds the flash
    /// arrays (fx_x, fx_y, fx_t, fx_c, fx_k, fx_n); out <- [new n, flips,
    /// formed, breaks, vacuum pairs], eo <- [loose-string energy, mean
    /// screening length].
    #[allow(clippy::too_many_arguments)]
    fn hadron_ef<'py>(&mut self, arrs: &Bound<'py, PyDict>, n: usize, prm: PyReadonlyArray1<'py, f64>,
                      hc: &Bound<'py, PyArray1<i64>>, uidc: &Bound<'py, PyArray1<i64>>, fx: &Bound<'py, PyDict>,
                      out: &Bound<'py, PyArray1<i64>>, eo: &Bound<'py, PyArray1<f64>>,
                      hm: PyReadonlyArray2<'py, i64>, nh: usize, nflip: i64, nform: i64, dt: f64, rng_addr: usize)
                      -> PyResult<()> {
        let fixed = self.fixed.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call set_constants first"))?;
        let mut outw = out.readwrite();
        let outs = outw.as_slice_mut()?;
        let mut eow = eo.readwrite();
        let eos = eow.as_slice_mut()?;
        if n == 0 {
            return Ok(());
        }
        state!(arrs, n, st);
        let mut hcw = hc.readwrite();
        let hcs = hcw.as_slice_mut()?;
        let mut uw = uidc.readwrite();
        let us = uw.as_slice_mut()?;
        let (fxx, fxy, fxt) = (f1(fx, "fx_x")?, f1(fx, "fx_y")?, f1(fx, "fx_t")?);
        let (fxc, fxk, fxn) = (i1(fx, "fx_c")?, i1(fx, "fx_k")?, i1(fx, "fx_n")?);
        let (mut fxx, mut fxy, mut fxt) = (fxx.readwrite(), fxy.readwrite(), fxt.readwrite());
        let (mut fxc, mut fxk, mut fxn) = (fxc.readwrite(), fxk.readwrite(), fxn.readwrite());
        let fxns = fxn.as_slice_mut()?;
        let mut fxs = Fx {
            x: fxx.as_slice_mut()?,
            y: fxy.as_slice_mut()?,
            t: fxt.as_slice_mut()?,
            c: fxc.as_slice_mut()?,
            k: fxk.as_slice_mut()?,
            n: fxns[0],
        };
        let hm = hm.as_array();
        let rows: Vec<[i64; 3]> = (0..nh).map(|h| [hm[[h, 0]], hm[[h, 1]], hm[[h, 2]]]).collect();
        let prm = prm.as_slice()?;
        let env = Env { prm, k: fixed, lk: &self.lookup };
        let (mut hcv, mut uv) = (hcs[0], us[0]);
        // SAFETY: as in hadron_ac
        let mut rng = unsafe { NumbaRng::from_addr(rng_addr) };
        let r = hadron_ef(&env, &mut st, &mut rng, &mut fxs, &mut hcv, &mut uv, &rows, nh, dt);
        hcs[0] = hcv;
        us[0] = uv;
        fxns[0] = fxs.n;
        outs[0] = r.n as i64;
        outs[1] = nflip;
        outs[2] = nform;
        outs[3] = r.nbrk as i64;
        if outs.len() > 4 {
            outs[4] = r.nvac as i64;
        }
        eos[0] = r.eo[0];
        eos[1] = r.eo[1];
        Ok(())
    }

    /// The random events of one step (kernels.step_events, string-flip
    /// model) on the force pass's candidates. ev holds near, nearJ, gl_*,
    /// fx_*, ph_*, thf, thn by their Sim names (without self.); out <-
    /// [new n, exchanges, pairs, annihilations, nothing removed].
    #[allow(clippy::too_many_arguments)]
    fn step_events<'py>(&mut self, arrs: &Bound<'py, PyDict>, ev: &Bound<'py, PyDict>, n: usize, prm: PyReadonlyArray1<'py, f64>,
                        uidc: &Bound<'py, PyArray1<i64>>, out: &Bound<'py, PyArray1<i64>>,
                        cand_i: PyReadonlyArray1<'py, i64>, cand_j: PyReadonlyArray1<'py, i64>, cand_f: PyReadonlyArray1<'py, u8>,
                        dt: f64, rng_addr: usize) -> PyResult<()> {
        let fixed = self.fixed.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call set_constants first"))?;
        state!(arrs, n, st);
        let mut uw = uidc.readwrite();
        let us = uw.as_slice_mut()?;
        let mut ow = out.readwrite();
        let os = ow.as_slice_mut()?;
        let near = f1(ev, "near")?;
        let near_j = i1(ev, "nearJ")?;
        let (thf, thn) = (f2(ev, "thf")?, f2(ev, "thn")?);
        let (mut near, near_j, mut thf, mut thn) = (near.readwrite(), near_j.readonly(), thf.readwrite(), thn.readwrite());
        let (ga, gb, gt, gca, gcb, gn) = (i1(ev, "gl_a")?, i1(ev, "gl_b")?, f1(ev, "gl_t")?, i1(ev, "gl_ca")?, i1(ev, "gl_cb")?, i1(ev, "gl_n")?);
        let (mut ga, mut gb, mut gt, mut gca, mut gcb, mut gn) = (ga.readwrite(), gb.readwrite(), gt.readwrite(), gca.readwrite(), gcb.readwrite(), gn.readwrite());
        let (fxx, fxy, fxt) = (f1(ev, "fx_x")?, f1(ev, "fx_y")?, f1(ev, "fx_t")?);
        let (fxc, fxk, fxn) = (i1(ev, "fx_c")?, i1(ev, "fx_k")?, i1(ev, "fx_n")?);
        let (mut fxx, mut fxy, mut fxt) = (fxx.readwrite(), fxy.readwrite(), fxt.readwrite());
        let (mut fxc, mut fxk, mut fxn) = (fxc.readwrite(), fxk.readwrite(), fxn.readwrite());
        let (px, py, pz) = (f1(ev, "ph_x")?, f1(ev, "ph_y")?, f1(ev, "ph_z")?);
        let (ppx, ppy, ppz, pt, pn) = (f1(ev, "ph_px")?, f1(ev, "ph_py")?, f1(ev, "ph_pz")?, f1(ev, "ph_t")?, i1(ev, "ph_n")?);
        let (mut px, mut py, mut pz) = (px.readwrite(), py.readwrite(), pz.readwrite());
        let (mut ppx, mut ppy, mut ppz, mut pt, mut pn) = (ppx.readwrite(), ppy.readwrite(), ppz.readwrite(), pt.readwrite(), pn.readwrite());
        let gns = gn.as_slice_mut()?;
        let fxns = fxn.as_slice_mut()?;
        let pns = pn.as_slice_mut()?;
        let mut exs = Extra { near: near.as_slice_mut()?, near_j: near_j.as_slice()?, thf: thf.as_slice_mut()?, thn: thn.as_slice_mut()? };
        let mut gls = Gl { a: ga.as_slice_mut()?, b: gb.as_slice_mut()?, t: gt.as_slice_mut()?, ca: gca.as_slice_mut()?, cb: gcb.as_slice_mut()?, n: gns[0] };
        let mut fxs = Fx { x: fxx.as_slice_mut()?, y: fxy.as_slice_mut()?, t: fxt.as_slice_mut()?, c: fxc.as_slice_mut()?, k: fxk.as_slice_mut()?, n: fxns[0] };
        let mut phs = Ph { x: px.as_slice_mut()?, y: py.as_slice_mut()?, z: pz.as_slice_mut()?, px: ppx.as_slice_mut()?, py: ppy.as_slice_mut()?,
                           pz: ppz.as_slice_mut()?, t: pt.as_slice_mut()?, n: pns[0] };
        let prm = prm.as_slice()?;
        let env = Env { prm, k: fixed, lk: &self.lookup };
        let mut uv = us[0];
        // SAFETY: as in hadron_ac
        let mut rng = unsafe { NumbaRng::from_addr(rng_addr) };
        let m = &mut self.motion;
        let mut mid = |s: &mut St, ex: &mut Extra, rng: &mut NumbaRng| {
            m.integrate_langevin(s.x, s.y, s.z, s.vx, s.vy, s.vz, s.age, ex.thf, ex.thn, rng);
        };
        let r = step_events(&env, &mut st, &mut rng, &mut exs, &mut gls, &mut fxs, &mut phs, &mut uv,
                            cand_i.as_slice()?, cand_j.as_slice()?, cand_f.as_slice()?, dt, &mut mid);
        us[0] = uv;
        gns[0] = gls.n;
        fxns[0] = fxs.n;
        pns[0] = phs.n;
        os[..5].copy_from_slice(&r);
        Ok(())
    }

    /// Sim.bond_step on the bonds packed in prm: which ended (energy into
    /// the hadrons' relative motion).
    fn bond_step<'py>(&mut self, arrs: &Bound<'py, PyDict>, n: usize, prm: PyReadonlyArray1<'py, f64>) -> PyResult<Vec<bool>> {
        let fixed = self.fixed.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call set_constants first"))?;
        state!(arrs, n, st);
        let prm = prm.as_slice()?;
        let env = Env { prm, k: fixed, lk: &self.lookup };
        Ok(kinks::bond_step(&env, &mut st))
    }

    /// Sim.release_bonds: end every packed bond holding one of idx.
    fn release_bonds<'py>(&mut self, arrs: &Bound<'py, PyDict>, n: usize, prm: PyReadonlyArray1<'py, f64>, idx: Vec<usize>) -> PyResult<Vec<bool>> {
        let fixed = self.fixed.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call set_constants first"))?;
        state!(arrs, n, st);
        let prm = prm.as_slice()?;
        let env = Env { prm, k: fixed, lk: &self.lookup };
        Ok(kinks::release_bonds(&env, &mut st, &idx))
    }

    /// kernels.photon_kernel: move photons, absorption by hadrons, escape.
    /// ev holds ph_* and fx_*; out <- [absorbed, escaped].
    #[allow(clippy::too_many_arguments)]
    fn photon_step<'py>(&mut self, arrs: &Bound<'py, PyDict>, ev: &Bound<'py, PyDict>, n: usize, prm: PyReadonlyArray1<'py, f64>,
                        out: &Bound<'py, PyArray1<i64>>, dt: f64, rng_addr: usize) -> PyResult<()> {
        let fixed = self.fixed.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call set_constants first"))?;
        state!(arrs, n, st);
        fx_state!(ev, fxs, fxn_s);
        ph_state!(ev, phs, pn_s);
        let mut ow = out.readwrite();
        let os = ow.as_slice_mut()?;
        let prm = prm.as_slice()?;
        let env = Env { prm, k: fixed, lk: &self.lookup };
        // SAFETY: as in hadron_ac
        let mut rng = unsafe { NumbaRng::from_addr(rng_addr) };
        let r = em::photons::photon_step(&env, &mut st, &mut rng, &mut phs, &mut fxs, dt);
        fxn_s[0] = fxs.n;
        pn_s[0] = phs.n;
        os[0] = r[0];
        os[1] = r[1];
        Ok(())
    }

    /// kernels.lepton_kernel. ev holds lx .. lk, ln, ph_*, fx_*; out is
    /// kernels' lout.
    #[allow(clippy::too_many_arguments)]
    fn lepton_step<'py>(&mut self, arrs: &Bound<'py, PyDict>, ev: &Bound<'py, PyDict>, n: usize, prm: PyReadonlyArray1<'py, f64>,
                        out: &Bound<'py, PyArray1<i64>>, dt: f64, rng_addr: usize) -> PyResult<()> {
        let fixed = self.fixed.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call set_constants first"))?;
        state!(arrs, n, st);
        fx_state!(ev, fxs, fxn_s);
        ph_state!(ev, phs, pn_s);
        lep_state!(ev, lep, ln_s);
        let mut ow = out.readwrite();
        let os = ow.as_slice_mut()?;
        let prm = prm.as_slice()?;
        let env = Env { prm, k: fixed, lk: &self.lookup };
        // SAFETY: as in hadron_ac
        let mut rng = unsafe { NumbaRng::from_addr(rng_addr) };
        em::leptons::lepton_step(&env, &mut st, &mut rng, &mut lep, &mut phs, &mut fxs, os, dt);
        fxn_s[0] = fxs.n;
        pn_s[0] = phs.n;
        ln_s[0] = lep.n;
        Ok(())
    }

    /// kernels.pion_kernel (string-flip model): nuclear force, drawn pion
    /// exchange, hadron Coulomb, absorption, Delta / pi0 / M1 / E1 decays.
    /// ev holds gl_*, fx_*, ph_*, pv_* and the cluster outputs label, kinds,
    /// sub, first, stats. Returns the number of clusters.
    #[allow(clippy::too_many_arguments)]
    fn pion_step<'py>(&mut self, arrs: &Bound<'py, PyDict>, ev: &Bound<'py, PyDict>, n: usize, prm: PyReadonlyArray1<'py, f64>,
                      uidc: &Bound<'py, PyArray1<i64>>, out: &Bound<'py, PyArray1<i64>>, dt: f64, rng_addr: usize) -> PyResult<usize> {
        let fixed = self.fixed.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call set_constants first"))?;
        state!(arrs, n, st);
        fx_state!(ev, fxs, fxn_s);
        ph_state!(ev, phs, pn_s);
        let mut uw = uidc.readwrite();
        let us = uw.as_slice_mut()?;
        let mut ow = out.readwrite();
        let os = ow.as_slice_mut()?;
        let (ga, gb, gt, gca, gcb, gn) = (i1(ev, "gl_a")?, i1(ev, "gl_b")?, f1(ev, "gl_t")?, i1(ev, "gl_ca")?, i1(ev, "gl_cb")?, i1(ev, "gl_n")?);
        let (mut ga, mut gb, mut gt, mut gca, mut gcb, mut gn) = (ga.readwrite(), gb.readwrite(), gt.readwrite(), gca.readwrite(), gcb.readwrite(), gn.readwrite());
        let gns = gn.as_slice_mut()?;
        let mut gls = Gl { a: ga.as_slice_mut()?, b: gb.as_slice_mut()?, t: gt.as_slice_mut()?, ca: gca.as_slice_mut()?, cb: gcb.as_slice_mut()?, n: gns[0] };
        let (vx0, vy0, vx1, vy1, vt, vl) = (f1(ev, "pv_x0")?, f1(ev, "pv_y0")?, f1(ev, "pv_x1")?, f1(ev, "pv_y1")?, f1(ev, "pv_t")?, f1(ev, "pv_L")?);
        let (vk, vc, vq, vua, vub, vn) = (i1(ev, "pv_k")?, i1(ev, "pv_c")?, i1(ev, "pv_q")?, i1(ev, "pv_ua")?, i1(ev, "pv_ub")?, i1(ev, "pv_n")?);
        let (mut vx0, mut vy0, mut vx1, mut vy1, mut vt, mut vl) = (vx0.readwrite(), vy0.readwrite(), vx1.readwrite(), vy1.readwrite(), vt.readwrite(), vl.readwrite());
        let (mut vk, mut vc, mut vq, mut vua, mut vub, mut vn) = (vk.readwrite(), vc.readwrite(), vq.readwrite(), vua.readwrite(), vub.readwrite(), vn.readwrite());
        let vns = vn.as_slice_mut()?;
        let mut pvs = Pv { x0: vx0.as_slice_mut()?, y0: vy0.as_slice_mut()?, x1: vx1.as_slice_mut()?, y1: vy1.as_slice_mut()?, t: vt.as_slice_mut()?,
                           l: vl.as_slice_mut()?, k: vk.as_slice_mut()?, c: vc.as_slice_mut()?, q: vq.as_slice_mut()?, ua: vua.as_slice_mut()?,
                           ub: vub.as_slice_mut()?, n: vns[0] };
        let (la, lk, ls, lf, lst) = (i1(ev, "label")?, i1(ev, "kinds")?, i1(ev, "sub")?, i1(ev, "first")?, i1(ev, "stats")?);
        let (mut la, mut lk, mut ls, mut lf, mut lst) = (la.readwrite(), lk.readwrite(), ls.readwrite(), lf.readwrite(), lst.readwrite());
        let mut lb = Labels { label: la.as_slice_mut()?, kinds: lk.as_slice_mut()?, sub: ls.as_slice_mut()?, first: lf.as_slice_mut()?, stats: lst.as_slice_mut()? };
        let prm = prm.as_slice()?;
        let env = Env { prm, k: fixed, lk: &self.lookup };
        let mut uv = us[0];
        // SAFETY: as in hadron_ac
        let mut rng = unsafe { NumbaRng::from_addr(rng_addr) };
        let ncl = em::pions::pion_step(&env, &mut st, &mut rng, &mut lb, &mut gls, &mut fxs, &mut pvs, &mut phs, &mut uv, os, dt);
        us[0] = uv;
        gns[0] = gls.n;
        fxn_s[0] = fxs.n;
        pn_s[0] = phs.n;
        vns[0] = pvs.n;
        Ok(ncl)
    }

    /// Atoms.step in two parts around the bound muons' decays (Python until
    /// phase 5): part "a" releases, captures, emits, screens and annihilates;
    /// part "b" moves atomic photons and lets nuclear photons ionize. nuc holds
    /// the nuclei (x y z Z r) and member quarks (mu mk mi); be rows are
    /// [uid, n, l, angle, x, y, z, kind], ap rows [x, y, ux, uy, eV, age, src,
    /// z, uz]. np_addr is numpy's legacy random state laid out as Numba's.
    /// Returns (be, ap, [lines, absorbed, ionized, escaped, ee_ann]).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn atoms_step<'py>(&mut self, part: &str, arrs: &Bound<'py, PyDict>, ev: &Bound<'py, PyDict>, n: usize,
                       prm: PyReadonlyArray1<'py, f64>, nuc: &Bound<'py, PyDict>, be: Vec<Vec<f64>>, ap: Vec<Vec<f64>>,
                       dt: f64, rng_addr: usize, np_addr: usize) -> PyResult<(Vec<Vec<f64>>, Vec<Vec<f64>>, [i64; 5])> {
        use hepmation_physics::em::atoms::{APh, Atoms, Bound as BL, Nuc, Nuclei};
        let fixed = self.fixed.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call set_constants first"))?;
        state!(arrs, n, st);
        ph_state!(ev, phs, pn_s);
        lep_state!(ev, lep, ln_s);
        let (nx, ny, nz, nr) = (f1(nuc, "x")?, f1(nuc, "y")?, f1(nuc, "z")?, f1(nuc, "r")?);
        let (nzc, mu, mk, mi) = (i1(nuc, "Z")?, i1(nuc, "mu")?, i1(nuc, "mk")?, i1(nuc, "mi")?);
        let (nx, ny, nz, nr, nzc) = (nx.readonly(), ny.readonly(), nz.readonly(), nr.readonly(), nzc.readonly());
        let (mu, mk, mi) = (mu.readonly(), mk.readonly(), mi.readonly());
        let (nx, ny, nz, nr, nzc) = (nx.as_slice()?, ny.as_slice()?, nz.as_slice()?, nr.as_slice()?, nzc.as_slice()?);
        let nuclei = Nuclei {
            nuc: (0..nx.len()).map(|k| Nuc { x: nx[k], y: ny[k], z: nz[k], zc: nzc[k], r: nr[k] }).collect(),
            mu: mu.as_slice()?,
            mk: mk.as_slice()?,
            mi: mi.as_slice()?,
        };
        let mut at = Atoms::default();
        for r in &be {
            at.next_id += 1;
            at.be.push(BL { id: at.next_id, uid: r[0] as i64, n: r[1] as i64, l: r[2] as i64, ang: r[3], x: r[4], y: r[5],
                            z: r[6], kd: r[7] as i64 });
        }
        at.ap = ap.iter().map(|r| APh { x: r[0], y: r[1], ux: r[2], uy: r[3], ev: r[4], age: r[5], src: r[6] as i64,
                                       z: r[7], uz: r[8] }).collect();
        let prm = prm.as_slice()?;
        let env = Env { prm, k: fixed, lk: &self.lookup };
        // SAFETY: both addresses point at live rnd_state_t layouts owned by the caller
        let mut rng = unsafe { NumbaRng::from_addr(rng_addr) };
        let mut npr = unsafe { NumbaRng::from_addr(np_addr) };
        match part {
            "a" => em::atoms::step_a(&env, &mut st, &mut npr, &mut rng, &mut at, &nuclei, &mut lep, &mut phs, dt),
            "b" => em::atoms::step_b(&env, &mut npr, &mut at, &nuclei, &mut lep, &mut phs, dt),
            _ => return Err(pyo3::exceptions::PyValueError::new_err("part is 'a' or 'b'")),
        }
        pn_s[0] = phs.n;
        ln_s[0] = lep.n;
        let be_out = at.be.iter().map(|b| vec![b.uid as f64, b.n as f64, b.l as f64, b.ang, b.x, b.y, b.z, b.kd as f64]).collect();
        let ap_out = at.ap.iter().map(|p| vec![p.x, p.y, p.ux, p.uy, p.ev, p.age, p.src as f64, p.z, p.uz]).collect();
        Ok((be_out, ap_out, [at.lines, at.absorbed, at.ionized, at.escaped, at.ee_ann]))
    }

    /// weak.Decays.build in Rust: (gamma_n, {key: (rate, [channel tuples])}),
    /// a channel as (kind, heir, hadrons, leptons, photons, gamma, text,
    /// fixed, string, gluons). rates: piRate emRate weakN weakExp.
    #[allow(clippy::type_complexity)]
    fn decay_tables(&mut self, rates: &Bound<'_, PyDict>) -> PyResult<(f64, Vec<(i64, f64, Vec<ChanTuple>, Vec<f64>)>)> {
        use hepmation_physics::weak::tables::{build, Rates, Tables};
        let fixed = self.fixed.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call set_constants first"))?;
        let r = Rates { pi_rate: get(rates, "piRate")?, em_rate: get(rates, "emRate")?, weak_n: get(rates, "weakN")?,
                        weak_exp: get(rates, "weakExp")? };
        let b = builtin();
        let mut t = Tables::new(&b.0, &b.1, fixed.table("QF3"), fixed.table("MQ_HF"));
        let d = build(&mut t, r);
        let mut keys: Vec<i64> = d.chan.keys().copied().collect();
        keys.sort();
        let out = keys.iter().map(|k| {
            let chs = d.chan[k].iter().map(chan_tuple).collect();
            (*k, d.rate[k], chs, hepmation_physics::weak::tables::weights(&d.chan[k], &d.rates, d.gamma_n))
        }).collect();
        let gn = d.gamma_n;
        let (kst, bst, cfg) = match self.decay.take() {
            Some(o) => (o.kst, o.bst, o.cfg),
            None => (Default::default(), Default::default(),
                     hepmation_physics::weak::mixing::MixCfg { k0: -1, k0b: -1, b_partner: Default::default(),
                                                               x_b: Default::default(), cpv: true }),
        };
        self.decay = Some(DecayRt { t, d, thr: Default::default(), jobs: Vec::new(), kst, bst, cfg });
        Ok((gn, out))
    }

    /// weak.Decays.decay_hadrons up to its jobs (kept here; returns how many).
    /// n1s_m / n1s_a: 1s electrons / positrons at each quark's atom; zero_keys:
    /// species whose decays run elsewhere (neutral K and B: mixing); p:
    /// piRate sigmaS rBreak maxN rPi gPi.
    #[allow(clippy::too_many_arguments)]
    fn decay_plan<'py>(&mut self, arrs: &Bound<'py, PyDict>, n: usize, prm: PyReadonlyArray1<'py, f64>,
                       n1s_m: Vec<i64>, n1s_a: Vec<i64>, zero_keys: Vec<i64>, p: &Bound<'py, PyDict>, dt: f64,
                       np_addr: usize) -> PyResult<usize> {
        use hepmation_physics::weak::runtime::{plan, Params};
        let fixed = self.fixed.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call set_constants first"))?;
        let rt = self.decay.as_mut().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call decay_tables first"))?;
        let pp = Params { pi_rate: get(p, "piRate")?, sigma_s: get(p, "sigmaS")?, r_break: get(p, "rBreak")?,
                          max_n: get::<f64>(p, "maxN")? as usize, r_pi: get(p, "rPi")?, g_pi: get(p, "gPi")? };
        state!(arrs, n, st);
        let prm = prm.as_slice()?;
        let env = Env { prm, k: fixed, lk: &self.lookup };
        // SAFETY: a live rnd_state_t buffer the caller keeps
        let mut np = unsafe { NumbaRng::from_addr(np_addr) };
        rt.jobs = plan(&env, &st, &mut rt.t, &rt.d, &mut rt.thr, &mut np, &n1s_m, &n1s_a, &zero_keys, &pp, dt);
        Ok(rt.jobs.len())
    }

    /// Decays.kaon_step (mode "k": cpv, k0, k0b) or b_step (mode "b": pairs
    /// (made, partner, x)) up to their jobs, which decay_run then runs.
    /// Returns (jobs, flavor flips).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (mode, arrs, n, prm, dt, np_addr, cpv=true, k0=-1, k0b=-1, pairs=Vec::new()))]
    fn decay_mix_plan<'py>(&mut self, mode: &str, arrs: &Bound<'py, PyDict>, n: usize, prm: PyReadonlyArray1<'py, f64>,
                           dt: f64, np_addr: usize, cpv: bool, k0: i64, k0b: i64, pairs: Vec<(i64, i64, f64)>)
                           -> PyResult<(usize, i64)> {
        use hepmation_physics::weak::mixing::{b_plan, kaon_plan};
        let fixed = self.fixed.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call set_constants first"))?;
        let rt = self.decay.as_mut().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call decay_tables first"))?;
        state!(arrs, n, st);
        let prm = prm.as_slice()?;
        let env = Env { prm, k: fixed, lk: &self.lookup };
        // SAFETY: a live rnd_state_t buffer the caller keeps
        let mut np = unsafe { NumbaRng::from_addr(np_addr) };
        let (jobs, osc) = if mode == "k" {
            rt.cfg.cpv = cpv;
            rt.cfg.k0 = k0;
            rt.cfg.k0b = k0b;
            kaon_plan(&env, &mut st, &rt.d, &mut rt.kst, &rt.cfg, &mut np, dt)
        } else {
            rt.cfg.b_partner = pairs.iter().map(|p| (p.0, p.1)).collect();
            rt.cfg.x_b = pairs.iter().map(|p| (p.0, p.2)).collect();
            b_plan(&env, &mut st, &rt.d, &mut rt.bst, &rt.cfg, &mut np, dt)
        };
        rt.jobs = jobs;
        Ok((rt.jobs.len(), osc))
    }

    /// Decays.decay_muons then decay_taus in Rust. Returns (n, logs), a log
    /// (text, tau?): a tau decay counts as dec_weak, a muon's as mu_dec.
    #[allow(clippy::too_many_arguments)]
    fn lepton_decays<'py>(&mut self, arrs: &Bound<'py, PyDict>, ev: &Bound<'py, PyDict>, n: usize,
                          prm: PyReadonlyArray1<'py, f64>, uidc: &Bound<'py, PyArray1<i64>>, hc: &Bound<'py, PyArray1<i64>>,
                          max_n: usize, dt: f64, np_addr: usize) -> PyResult<(usize, Vec<(String, bool)>)> {
        use hepmation_physics::weak::exec::World;
        use hepmation_physics::weak::lepdec::{decay_muons, decay_taus};
        let fixed = self.fixed.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call set_constants first"))?;
        let rt = self.decay.as_mut().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call decay_tables first"))?;
        state!(arrs, n, st);
        ph_state!(ev, phs, pn_s);
        lep_state!(ev, lep, ln_s);
        let (ga, gb, gt, gca, gcb, gn) = (i1(ev, "gl_a")?, i1(ev, "gl_b")?, f1(ev, "gl_t")?, i1(ev, "gl_ca")?, i1(ev, "gl_cb")?, i1(ev, "gl_n")?);
        let (mut ga, mut gb, mut gt, mut gca, mut gcb, mut gn) = (ga.readwrite(), gb.readwrite(), gt.readwrite(), gca.readwrite(), gcb.readwrite(), gn.readwrite());
        let gns = gn.as_slice_mut()?;
        let mut gls = Gl { a: ga.as_slice_mut()?, b: gb.as_slice_mut()?, t: gt.as_slice_mut()?, ca: gca.as_slice_mut()?, cb: gcb.as_slice_mut()?, n: gns[0] };
        let mut uw = uidc.readwrite();
        let us = uw.as_slice_mut()?;
        let mut hw = hc.readwrite();
        let hs = hw.as_slice_mut()?;
        let (mut uv, mut hv) = (us[0], hs[0]);
        let prm = prm.as_slice()?;
        let env = Env { prm, k: fixed, lk: &self.lookup };
        // SAFETY: a live rnd_state_t buffer the caller keeps
        let mut np = unsafe { NumbaRng::from_addr(np_addr) };
        let logs = {
            let mut wd = World { e: &env, s: &mut st, gl: &mut gls, lep: &mut lep, ph: &mut phs, uidc: &mut uv, hc: &mut hv,
                                 osc: [0, 0] };
            let mut l = decay_muons(&mut wd, &mut np, &rt.d, dt);
            l.extend(decay_taus(&mut wd, &mut np, &rt.d, max_n, dt));
            l
        };
        us[0] = uv;
        hs[0] = hv;
        gns[0] = gls.n;
        pn_s[0] = phs.n;
        ln_s[0] = lep.n;
        Ok((st.n, logs))
    }

    /// NuclearDecays.step in Rust: N N-bar annihilation, nucleon and alpha
    /// emission, gammas. p: piRate m1Rate weakExp rPi gPi bath. Returns (marks,
    /// counts): marks (kind, text, x, y, flash kind); counts [alpha, nuc_np,
    /// nuc_gam, nuc_bath, nnbar_ann].
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn nuclear_step<'py>(&mut self, arrs: &Bound<'py, PyDict>, ev: &Bound<'py, PyDict>, n: usize,
                         prm: PyReadonlyArray1<'py, f64>, uidc: &Bound<'py, PyArray1<i64>>, hc: &Bound<'py, PyArray1<i64>>,
                         p: &Bound<'py, PyDict>, dt: f64, np_addr: usize, rng_addr: usize)
                         -> PyResult<(Vec<(String, String, f64, f64, i64)>, [i64; 5])> {
        use hepmation_physics::weak::exec::World;
        use hepmation_physics::weak::nuclear::{nuclear_step, NucParams};
        let fixed = self.fixed.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call set_constants first"))?;
        let rt = self.decay.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call decay_tables first"))?;
        let pp = NucParams { pi_rate: get(p, "piRate")?, m1_rate: get(p, "m1Rate")?, weak_exp: get(p, "weakExp")?,
                             r_pi: get(p, "rPi")?, g_pi: get(p, "gPi")?, bath: get(p, "bath")? };
        state!(arrs, n, st);
        ph_state!(ev, phs, pn_s);
        lep_state!(ev, lep, ln_s);
        let (ga, gb, gt, gca, gcb, gn) = (i1(ev, "gl_a")?, i1(ev, "gl_b")?, f1(ev, "gl_t")?, i1(ev, "gl_ca")?, i1(ev, "gl_cb")?, i1(ev, "gl_n")?);
        let (mut ga, mut gb, mut gt, mut gca, mut gcb, mut gn) = (ga.readwrite(), gb.readwrite(), gt.readwrite(), gca.readwrite(), gcb.readwrite(), gn.readwrite());
        let gns = gn.as_slice_mut()?;
        let mut gls = Gl { a: ga.as_slice_mut()?, b: gb.as_slice_mut()?, t: gt.as_slice_mut()?, ca: gca.as_slice_mut()?, cb: gcb.as_slice_mut()?, n: gns[0] };
        let mut uw = uidc.readwrite();
        let us = uw.as_slice_mut()?;
        let mut hw = hc.readwrite();
        let hs = hw.as_slice_mut()?;
        let (mut uv, mut hv) = (us[0], hs[0]);
        let prm = prm.as_slice()?;
        let env = Env { prm, k: fixed, lk: &self.lookup };
        // SAFETY: both addresses are live rnd_state_t buffers the caller keeps
        let mut np = unsafe { NumbaRng::from_addr(np_addr) };
        let mut nb = unsafe { NumbaRng::from_addr(rng_addr) };
        let out = {
            let mut wd = World { e: &env, s: &mut st, gl: &mut gls, lep: &mut lep, ph: &mut phs, uidc: &mut uv, hc: &mut hv,
                                 osc: [0, 0] };
            nuclear_step(&mut wd, &rt.t, &pp, &mut np, &mut nb, dt)
        };
        us[0] = uv;
        hs[0] = hv;
        gns[0] = gls.n;
        pn_s[0] = phs.n;
        ln_s[0] = lep.n;
        let marks = out.marks.into_iter().map(|(k, t, x, y, f)| (k.to_string(), t, x, y, f)).collect();
        Ok((marks, [out.alpha, out.nuc_np, out.nuc_gam, out.nuc_bath, out.nnbar_ann]))
    }

    /// Atoms.decay_bound_muons in Rust (with Decays.muon_capture). nuc: the
    /// nuclei's Z, A, anti and member uids (mu) and nucleus (mk); be rows as
    /// atoms_step. Returns (be, events, captures): an event (decay?, kind,
    /// text, x, y), decay? false for a free-muon decay (log only).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn bound_muons<'py>(&mut self, arrs: &Bound<'py, PyDict>, ev: &Bound<'py, PyDict>, n: usize,
                        prm: PyReadonlyArray1<'py, f64>, nuc: &Bound<'py, PyDict>, be: Vec<Vec<f64>>,
                        uidc: &Bound<'py, PyArray1<i64>>, hc: &Bound<'py, PyArray1<i64>>, bonded: Vec<i64>, max_n: usize,
                        r_pi: f64, g_pi: f64, dt: f64, np_addr: usize, rng_addr: usize)
                        -> PyResult<(Vec<Vec<f64>>, Vec<(bool, String, String, f64, f64)>, i64)> {
        use hepmation_physics::em::atoms::Bound as BL;
        use hepmation_physics::weak::bound::{bound_muons, NucInfo};
        use hepmation_physics::weak::exec::World;
        use hepmation_physics::weak::runtime::Params;
        let fixed = self.fixed.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call set_constants first"))?;
        let rt = self.decay.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call decay_tables first"))?;
        let zs: Vec<i64> = get(nuc, "Z")?;
        let as_: Vec<i64> = get(nuc, "A")?;
        let an: Vec<bool> = get(nuc, "anti")?;
        let mu: Vec<i64> = get(nuc, "mu")?;
        let mk: Vec<i64> = get(nuc, "mk")?;
        let nuclei: Vec<NucInfo> = (0..zs.len()).map(|k| NucInfo { z: zs[k], a: as_[k], anti: an[k] }).collect();
        let uid_nuc: std::collections::HashMap<i64, i64> = mu.iter().copied().zip(mk.iter().copied()).collect();
        let mut bl: Vec<BL> = be.iter().enumerate().map(|(k, r)| BL { id: k as u64 + 1, uid: r[0] as i64, n: r[1] as i64,
            l: r[2] as i64, ang: r[3], x: r[4], y: r[5], z: r[6], kd: r[7] as i64 }).collect();
        let pp = Params { pi_rate: 0.0, sigma_s: 0.0, r_break: 0.0, max_n, r_pi, g_pi };
        state!(arrs, n, st);
        ph_state!(ev, phs, pn_s);
        lep_state!(ev, lep, ln_s);
        let (ga, gb, gt, gca, gcb, gn) = (i1(ev, "gl_a")?, i1(ev, "gl_b")?, f1(ev, "gl_t")?, i1(ev, "gl_ca")?, i1(ev, "gl_cb")?, i1(ev, "gl_n")?);
        let (mut ga, mut gb, mut gt, mut gca, mut gcb, mut gn) = (ga.readwrite(), gb.readwrite(), gt.readwrite(), gca.readwrite(), gcb.readwrite(), gn.readwrite());
        let gns = gn.as_slice_mut()?;
        let mut gls = Gl { a: ga.as_slice_mut()?, b: gb.as_slice_mut()?, t: gt.as_slice_mut()?, ca: gca.as_slice_mut()?, cb: gcb.as_slice_mut()?, n: gns[0] };
        let mut uw = uidc.readwrite();
        let us = uw.as_slice_mut()?;
        let mut hw = hc.readwrite();
        let hs = hw.as_slice_mut()?;
        let (mut uv, mut hv) = (us[0], hs[0]);
        let prm = prm.as_slice()?;
        let env = Env { prm, k: fixed, lk: &self.lookup };
        // SAFETY: both addresses are live rnd_state_t buffers the caller keeps
        let mut np = unsafe { NumbaRng::from_addr(np_addr) };
        let mut nb = unsafe { NumbaRng::from_addr(rng_addr) };
        let bset: std::collections::HashSet<i64> = bonded.into_iter().collect();
        let (evs, ncap) = {
            let mut wd = World { e: &env, s: &mut st, gl: &mut gls, lep: &mut lep, ph: &mut phs, uidc: &mut uv, hc: &mut hv,
                                 osc: [0, 0] };
            bound_muons(&mut wd, &rt.d, &mut np, &mut nb, &mut bl, &nuclei, &uid_nuc, &bset, max_n, &pp, dt)
        };
        us[0] = uv;
        hs[0] = hv;
        gns[0] = gls.n;
        pn_s[0] = phs.n;
        ln_s[0] = lep.n;
        let be_out = bl.iter().map(|b| vec![b.uid as f64, b.n as f64, b.l as f64, b.ang, b.x, b.y, b.z, b.kd as f64]).collect();
        let ev_out = evs.into_iter().map(|(d, t)| match d {
            Some((k, x, y)) => (true, k.name().to_string(), t, x, y),
            None => (false, "weak".to_string(), t, 0.0, 0.0),
        }).collect();
        Ok((be_out, ev_out, ncap))
    }

    /// Run job k of decay_plan. Returns (status, n, done, gluon): status 0
    /// nothing happened, 1 decayed (done = (kind, text, cx, cy, ec), ec the
    /// (uid, lepton kind) of a captured bound lepton or None), 2 a gluon
    /// channel for the collider (gluon = (idx, qs, channel, shift, extra,
    /// others)).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn decay_run<'py>(&mut self, k: usize, arrs: &Bound<'py, PyDict>, ev: &Bound<'py, PyDict>, n: usize,
                      prm: PyReadonlyArray1<'py, f64>, uidc: &Bound<'py, PyArray1<i64>>, hc: &Bound<'py, PyArray1<i64>>,
                      bonded: Vec<i64>, max_n: usize, np_addr: usize, rng_addr: usize)
                      -> PyResult<(i64, usize, Option<(String, String, f64, f64, Option<(i64, i64)>)>,
                                   Option<(Vec<usize>, Vec<(i64, i64)>, ChanTuple, f64, f64, Vec<usize>)>, [i64; 2])> {
        use hepmation_physics::weak::exec::World;
        use hepmation_physics::weak::runtime::{run_job, JobOut};
        let fixed = self.fixed.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call set_constants first"))?;
        let rt = self.decay.as_mut().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call decay_tables first"))?;
        state!(arrs, n, st);
        ph_state!(ev, phs, pn_s);
        lep_state!(ev, lep, ln_s);
        let (ga, gb, gt, gca, gcb, gn) = (i1(ev, "gl_a")?, i1(ev, "gl_b")?, f1(ev, "gl_t")?, i1(ev, "gl_ca")?, i1(ev, "gl_cb")?, i1(ev, "gl_n")?);
        let (mut ga, mut gb, mut gt, mut gca, mut gcb, mut gn) = (ga.readwrite(), gb.readwrite(), gt.readwrite(), gca.readwrite(), gcb.readwrite(), gn.readwrite());
        let gns = gn.as_slice_mut()?;
        let mut gls = Gl { a: ga.as_slice_mut()?, b: gb.as_slice_mut()?, t: gt.as_slice_mut()?, ca: gca.as_slice_mut()?, cb: gcb.as_slice_mut()?, n: gns[0] };
        let mut uw = uidc.readwrite();
        let us = uw.as_slice_mut()?;
        let mut hw = hc.readwrite();
        let hs = hw.as_slice_mut()?;
        let (mut uv, mut hv) = (us[0], hs[0]);
        let prm = prm.as_slice()?;
        let env = Env { prm, k: fixed, lk: &self.lookup };
        // SAFETY: both addresses are live rnd_state_t buffers the caller keeps
        let mut np = unsafe { NumbaRng::from_addr(np_addr) };
        let mut nb = unsafe { NumbaRng::from_addr(rng_addr) };
        let bset: std::collections::HashSet<i64> = bonded.into_iter().collect();
        let job = rt.jobs.get(k).ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("no such decay job"))?;
        let (out, osc) = {
            let mut wd = World { e: &env, s: &mut st, gl: &mut gls, lep: &mut lep, ph: &mut phs, uidc: &mut uv, hc: &mut hv,
                                 osc: [0, 0] };
            let o = run_job(&mut wd, &mut rt.t, &rt.d, &rt.cfg, &mut np, &mut nb, &bset, max_n, job);
            (o, wd.osc)
        };
        us[0] = uv;
        hs[0] = hv;
        gns[0] = gls.n;
        pn_s[0] = phs.n;
        ln_s[0] = lep.n;
        Ok(match out {
            JobOut::Skip => (0, st.n, None, None, osc),
            JobOut::Done { kind, text, cx, cy, ec } => (1, st.n, Some((kind.name().to_string(), text, cx, cy, ec)), None, osc),
            JobOut::Gluon { idx, qs, ch, shift, extra, others } => (2, st.n, None, Some((idx, qs, chan_tuple(&ch), shift, extra, others)), osc),
        })
    }

    /// weak.Decays.execute after the pick, in Rust: decay the hadron of
    /// quarks idx (canon order) by channel ch = (heir, hadrons, leptons,
    /// photons, string). uidc and hc are the Sim's counters; np_addr is
    /// numpy's legacy state laid out as Numba's, rng_addr Numba's own.
    /// Returns (ok, n, cx, cy).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn decay_execute<'py>(&mut self, arrs: &Bound<'py, PyDict>, ev: &Bound<'py, PyDict>, n: usize,
                          prm: PyReadonlyArray1<'py, f64>, uidc: &Bound<'py, PyArray1<i64>>, hc: &Bound<'py, PyArray1<i64>>,
                          idx: Vec<usize>, qs: Vec<(i64, i64)>,
                          ch: (Option<Vec<i64>>, Vec<Vec<(i64, i64)>>, Vec<i64>, i64, bool),
                          shift: f64, extra: f64, others: Vec<usize>, np_addr: usize, rng_addr: usize)
                          -> PyResult<(bool, usize, f64, f64)> {
        use hepmation_physics::weak::exec::{execute, World};
        use hepmation_physics::weak::tables::{Channel, Kind};
        let fixed = self.fixed.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call set_constants first"))?;
        state!(arrs, n, st);
        ph_state!(ev, phs, pn_s);
        lep_state!(ev, lep, ln_s);
        let (ga, gb, gt, gca, gcb, gn) = (i1(ev, "gl_a")?, i1(ev, "gl_b")?, f1(ev, "gl_t")?, i1(ev, "gl_ca")?, i1(ev, "gl_cb")?, i1(ev, "gl_n")?);
        let (mut ga, mut gb, mut gt, mut gca, mut gcb, mut gn) = (ga.readwrite(), gb.readwrite(), gt.readwrite(), gca.readwrite(), gcb.readwrite(), gn.readwrite());
        let gns = gn.as_slice_mut()?;
        let mut gls = Gl { a: ga.as_slice_mut()?, b: gb.as_slice_mut()?, t: gt.as_slice_mut()?, ca: gca.as_slice_mut()?, cb: gcb.as_slice_mut()?, n: gns[0] };
        let mut uw = uidc.readwrite();
        let us = uw.as_slice_mut()?;
        let mut hw = hc.readwrite();
        let hs = hw.as_slice_mut()?;
        let (mut uv, mut hv) = (us[0], hs[0]);
        let prm = prm.as_slice()?;
        let env = Env { prm, k: fixed, lk: &self.lookup };
        let chan = Channel { kind: Kind::Weak, heir: ch.0, hadrons: ch.1, leptons: ch.2, photons: ch.3, gamma: 0.0,
                             text: String::new(), fixed: None, string: ch.4, gluons: None, heir_sp: None, heir_m: None, heir_lv: None, m_nom: None };
        // SAFETY: both addresses are live rnd_state_t buffers the caller keeps
        let mut np = unsafe { NumbaRng::from_addr(np_addr) };
        let mut nb = unsafe { NumbaRng::from_addr(rng_addr) };
        let out = {
            let mut wd = World { e: &env, s: &mut st, gl: &mut gls, lep: &mut lep, ph: &mut phs, uidc: &mut uv, hc: &mut hv,
                                 osc: [0, 0] };
            execute(&mut wd, &mut np, &mut nb, &idx, &qs, &chan, shift, extra, &others)
        };
        us[0] = uv;
        hs[0] = hv;
        gns[0] = gls.n;
        pn_s[0] = phs.n;
        ln_s[0] = lep.n;
        Ok((out.ok, st.n, out.cx, out.cy))
    }

    /// One call into the Rust collider (collider.py Collider under
    /// QCD_PHYS=rust): op names the method, args its arguments. The sim's
    /// arrays are changed in place; returns (n, flip_hold, bonds, counts
    /// added, dirty, decay log entries, result).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn col_call<'py>(&mut self, py: Python<'py>, op: &str, args: &Bound<'py, pyo3::types::PyTuple>,
                     arrs: &Bound<'py, PyDict>, ev: &Bound<'py, PyDict>, n: usize, prm: &Bound<'py, PyArray1<f64>>,
                     uidc: &Bound<'py, PyArray1<i64>>, hc: &Bound<'py, PyArray1<i64>>, bonds: Vec<(i64, i64)>,
                     params: &Bound<'py, PyDict>, t: f64, flip_hold: f64, carried: &Bound<'py, PyArray1<i64>>,
                     esc: &Bound<'py, PyArray1<i64>>, np_addr: usize, rng_addr: usize)
                     -> PyResult<(usize, f64, Vec<(i64, i64)>, Vec<(String, i64)>, bool, Vec<(f64, String, String)>, Py<PyAny>)> {
        use hepmation_physics::collider::ctx::{Ctx, DecRef};
        let fixed = self.fixed.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call set_constants first"))?;
        state!(arrs, n, st);
        ph_state!(ev, phs, pn_s);
        lep_state!(ev, lep, ln_s);
        fx_state!(ev, fxs, fxn_s);
        let (ga, gb, gt, gca, gcb, gn) = (i1(ev, "gl_a")?, i1(ev, "gl_b")?, f1(ev, "gl_t")?, i1(ev, "gl_ca")?, i1(ev, "gl_cb")?, i1(ev, "gl_n")?);
        let (mut ga, mut gb, mut gt, mut gca, mut gcb, mut gn) = (ga.readwrite(), gb.readwrite(), gt.readwrite(), gca.readwrite(), gcb.readwrite(), gn.readwrite());
        let gns = gn.as_slice_mut()?;
        let gls = Gl { a: ga.as_slice_mut()?, b: gb.as_slice_mut()?, t: gt.as_slice_mut()?, ca: gca.as_slice_mut()?, cb: gcb.as_slice_mut()?, n: gns[0] };
        let mut uw = uidc.readwrite();
        let us = uw.as_slice_mut()?;
        let mut hw = hc.readwrite();
        let hs = hw.as_slice_mut()?;
        let mut pw = prm.readwrite();
        let prm_s = pw.as_slice_mut()?;
        let mut cw = carried.readwrite();
        let car = cw.as_slice_mut()?;
        let mut ew = esc.readwrite();
        let esc_s = ew.as_slice_mut()?;
        let p = crate::collider::col_params(params)?;
        // SAFETY: both addresses are live rnd_state_t buffers the caller keeps
        let np = unsafe { NumbaRng::from_addr(np_addr) };
        let nb = unsafe { NumbaRng::from_addr(rng_addr) };
        let dec = self.decay.as_mut().map(|rt| DecRef { t: &mut rt.t, d: &rt.d });
        let mut c = Ctx {
            fix: fixed,
            lk: &self.lookup,
            prm: prm_s.to_vec(),
            s: st,
            gl: gls,
            lep,
            ph: phs,
            fx: fxs,
            uidc: us[0],
            hc: hs[0],
            bonds,
            np,
            nb,
            t,
            p,
            flip_hold,
            counts: vec![],
            carried: [car[0], car[1], car[2], car[3], car[4]],
            esc: esc_s.to_vec(),
            dec_log: vec![],
            dirty: false,
            dec,
        };
        let col = self.col.get_or_insert_with(hepmation_physics::collider::col::Collider::new);
        let res = crate::collider::col_dispatch(py, col, &mut c, op, args)?;
        us[0] = c.uidc;
        hs[0] = c.hc;
        gns[0] = c.gl.n;
        pn_s[0] = c.ph.n;
        ln_s[0] = c.lep.n;
        fxn_s[0] = c.fx.n;
        prm_s.copy_from_slice(&c.prm);
        car.copy_from_slice(&c.carried);
        esc_s.copy_from_slice(&c.esc);
        Ok((c.s.n, c.flip_hold, c.bonds, c.counts, c.dirty, c.dec_log, res))
    }

    /// The Rust collider's state for the Python facade (a dict).
    fn col_state<'py>(&mut self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        let col = self.col.get_or_insert_with(hepmation_physics::collider::col::Collider::new);
        crate::collider::col_state(py, col)
    }

    /// Sim.ground_energies in Rust: species_ground into prm's tail; returns
    /// (eGM, eGB), the spinless meson and baryon ground energies.
    fn ground_tables(&self, sig: f64, ac: f64, zp: f64, prm: &Bound<'_, PyArray1<f64>>) -> PyResult<(f64, f64)> {
        use hepmation_physics::strong::ground::{ground_energy, species_ground};
        let fixed = self.fixed.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call set_constants first"))?;
        let mut pw = prm.readwrite();
        species_ground(fixed, sig, ac, zp, fixed.table("MES_HF"), fixed.table("BAR_HF"), pw.as_slice_mut()?);
        Ok((ground_energy(fixed, sig, ac, zp, false), ground_energy(fixed, sig, ac, zp, true)))
    }

    /// Sim.classify in Rust: groups by distance rbond (kernels.classify_kernel)
    /// into the lab arrays label kinds sub first stats, or, with rbond < 0, the
    /// string-flip hadrons (kernels.hadron_labels). Returns the group count.
    fn classify<'py>(&self, arrs: &Bound<'py, PyDict>, n: usize, prm: PyReadonlyArray1<'py, f64>, rbond: f64,
                     lab: &Bound<'py, PyDict>) -> PyResult<usize> {
        let fixed = self.fixed.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call set_constants first"))?;
        state!(arrs, n, st);
        let (la, lk, ls, lf, lst) = (i1(lab, "label")?, i1(lab, "kinds")?, i1(lab, "sub")?, i1(lab, "first")?, i1(lab, "stats")?);
        let (mut la, mut lk, mut ls, mut lf, mut lst) = (la.readwrite(), lk.readwrite(), ls.readwrite(), lf.readwrite(), lst.readwrite());
        let mut lb = Labels { label: la.as_slice_mut()?, kinds: lk.as_slice_mut()?, sub: ls.as_slice_mut()?, first: lf.as_slice_mut()?, stats: lst.as_slice_mut()? };
        let prm = prm.as_slice()?;
        let env = Env { prm, k: fixed, lk: &self.lookup };
        Ok(if rbond < 0.0 { em::pions::hadron_labels(&env, &st, &mut lb) } else { em::pions::classify(&env, &st, rbond, &mut lb) })
    }

    /// fast.nuclei_kernel in Rust (same arguments and outputs).
    #[allow(clippy::too_many_arguments)]
    fn nuclei_kernel<'py>(&self, x: PyReadonlyArray1<'py, f64>, y: PyReadonlyArray1<'py, f64>, z: PyReadonlyArray1<'py, f64>,
                          a: PyReadonlyArray1<'py, i64>, fl: PyReadonlyArray1<'py, i64>, hg: PyReadonlyArray1<'py, i64>,
                          uid: PyReadonlyArray1<'py, i64>, n: usize, w: f64, h: f64, d: f64,
                          nx: &Bound<'py, PyArray1<f64>>, ny: &Bound<'py, PyArray1<f64>>, nz: &Bound<'py, PyArray1<f64>>,
                          nzc: &Bound<'py, PyArray1<i64>>, na: &Bound<'py, PyArray1<i64>>, nr: &Bound<'py, PyArray1<f64>>,
                          nanti: &Bound<'py, PyArray1<bool>>, mu: &Bound<'py, PyArray1<i64>>, mk: &Bound<'py, PyArray1<i64>>,
                          mi: &Bound<'py, PyArray1<i64>>) -> PyResult<(usize, usize)> {
        let fixed = self.fixed.as_ref().ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("call set_constants first"))?;
        let (nucs, mem) = em::nuclei::find_nuclei(x.as_slice()?, y.as_slice()?, z.as_slice()?, a.as_slice()?, fl.as_slice()?,
                                                  hg.as_slice()?, uid.as_slice()?, n, w, h, d, fixed.table("QF3"));
        let (mut nx, mut ny, mut nz, mut nzc, mut na, mut nr, mut nanti) =
            (nx.readwrite(), ny.readwrite(), nz.readwrite(), nzc.readwrite(), na.readwrite(), nr.readwrite(), nanti.readwrite());
        let (nx, ny, nz, nzc, na, nr, nanti) = (nx.as_slice_mut()?, ny.as_slice_mut()?, nz.as_slice_mut()?, nzc.as_slice_mut()?,
                                                na.as_slice_mut()?, nr.as_slice_mut()?, nanti.as_slice_mut()?);
        for (g, u) in nucs.iter().enumerate() {
            nx[g] = u.x;
            ny[g] = u.y;
            nz[g] = u.z;
            nzc[g] = u.zc;
            na[g] = u.a;
            nr[g] = u.r;
            nanti[g] = u.anti;
        }
        let (mut mu, mut mk, mut mi) = (mu.readwrite(), mk.readwrite(), mi.readwrite());
        let (mu, mk, mi) = (mu.as_slice_mut()?, mk.as_slice_mut()?, mi.as_slice_mut()?);
        for (t, m) in mem.iter().enumerate() {
            mu[t] = m.0;
            mk[t] = m.1;
            mi[t] = m.2;
        }
        Ok((nucs.len(), mem.len()))
    }

    /// Species index of the hadron made of slots m (m[2] < 0: a meson), for checks.
    fn species_id(&self, m: [i64; 3], a: PyReadonlyArray1<'_, i64>, fl: PyReadonlyArray1<'_, i64>, sp: PyReadonlyArray1<'_, i64>) -> PyResult<i32> {
        Ok(self.lookup.species_id(m, a.as_slice()?, fl.as_slice()?, sp.as_slice()?))
    }
}

impl Physics {
    /// Copy the collider and decay state into a native engine (parity checks).
    pub(crate) fn export_native(&self, e: &mut hepmation_engine::Engine) {
        e.col = self.col.clone().unwrap_or_else(hepmation_physics::collider::col::Collider::new);
        match &self.decay {
            Some(rt) => {
                let r = rt.d.rates;
                e.dec = Some(hepmation_engine::engine::DecayRt {
                    t: rt.t.clone(),
                    d: rt.d.clone(),
                    thr: rt.thr.clone(),
                    jobs: Vec::new(),
                    key: [r.pi_rate, r.em_rate, r.weak_n, r.weak_exp],
                });
                e.kst = rt.kst.clone();
                e.bst = rt.bst.clone();
                e.mix = rt.cfg.clone();
            }
            None => e.dec = None,
        }
    }
}

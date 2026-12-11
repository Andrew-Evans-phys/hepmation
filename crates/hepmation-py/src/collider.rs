//! Phase 5 bindings for the collider's event generators: `collider_gen`
//! calls one generator by name with numpy's legacy random state (its address,
//! the rnd_state_t layout of atoms._np_state_in), so parity checks can run the
//! Python and Rust versions on the same random numbers.

use hepmation_physics::collider::{hard, lund, shower, xsec, End, Hadron, Item, Kind, V4};
use hepmation_physics::strong::numba_rng::NumbaRng;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use pyo3::IntoPyObjectExt;

fn end_py(py: Python<'_>, e: End) -> PyResult<Py<PyAny>> {
    match e {
        End::Q(f) => f.into_py_any(py),
        End::Dq(a, b) => (a, b).into_py_any(py),
    }
}

fn end_of(o: &Bound<'_, PyAny>) -> PyResult<End> {
    if let Ok(f) = o.extract::<i64>() {
        return Ok(End::Q(f));
    }
    let (a, b): (i64, i64) = o.extract()?;
    Ok(End::Dq(a, b))
}

fn v4(o: &Bound<'_, PyAny>) -> PyResult<V4> {
    let v: Vec<f64> = o.extract()?;
    Ok([v[0], v[1], v[2], v[3]])
}

fn had_py(py: Python<'_>, h: &Hadron) -> PyResult<Py<PyAny>> {
    match *h {
        Hadron::Had { fq, fa, vec } => ("had", fq, fa, vec).into_py_any(py),
        Hadron::Bar { fs, anti, t } => ("bar", (fs[0], fs[1], fs[2]), anti, t).into_py_any(py),
        Hadron::Res(n) => ("res", n, py.None(), py.None()).into_py_any(py),
    }
}

/// An item as collider.py's tuple.
pub(crate) fn item_py(py: Python<'_>, it: &Item) -> PyResult<Py<PyAny>> {
    let p = it.p4.to_vec();
    match it.kind {
        Kind::Lep(k) => ("lep", k, p).into_py_any(py),
        Kind::Gam => ("gam", py.None(), p).into_py_any(py),
        Kind::Q { fl, anti, sid, fast } => {
            if fast {
                ("q", end_py(py, fl)?, anti, p, sid, true).into_py_any(py)
            } else {
                ("q", end_py(py, fl)?, anti, p, sid).into_py_any(py)
            }
        }
        Kind::G { sid } => ("g", py.None(), py.None(), p, sid).into_py_any(py),
        Kind::Had { fq, fa, vec } => ("had", fq, fa, vec, p).into_py_any(py),
        Kind::Bar { fs, anti, t } => ("bar", (fs[0], fs[1], fs[2]), anti, t, p).into_py_any(py),
        Kind::Res(n) => ("res", n, p).into_py_any(py),
    }
}

fn items_py(py: Python<'_>, its: &[Item]) -> PyResult<Py<PyAny>> {
    let l = PyList::empty(py);
    for it in its {
        l.append(item_py(py, it)?)?;
    }
    l.into_py_any(py)
}

fn parton_py(py: Python<'_>, p: hard::Parton) -> PyResult<Py<PyAny>> {
    match p {
        hard::Parton::Q(f) => ("q", f).into_py_any(py),
        hard::Parton::A(f) => ("a", f).into_py_any(py),
        hard::Parton::G => ("g",).into_py_any(py),
    }
}

fn parton_of(o: &Bound<'_, PyAny>) -> PyResult<hard::Parton> {
    let k: String = o.get_item(0)?.extract()?;
    Ok(match k.as_str() {
        "q" => hard::Parton::Q(o.get_item(1)?.extract()?),
        "a" => hard::Parton::A(o.get_item(1)?.extract()?),
        _ => hard::Parton::G,
    })
}

fn pieces_py(py: Python<'_>, ps: &[shower::Piece]) -> PyResult<Py<PyAny>> {
    let l = PyList::empty(py);
    for p in ps {
        l.append((p.0, p.1, p.2.to_vec(), p.3.to_vec()))?;
    }
    l.into_py_any(py)
}

/// Call collider generator `name` with `args` on numpy's legacy state at
/// `np_addr`. Results are collider.py's shapes (4-vectors as lists).
#[pyfunction]
pub fn collider_gen(py: Python<'_>, name: &str, args: &Bound<'_, PyTuple>, np_addr: usize) -> PyResult<Py<PyAny>> {
    // SAFETY: the caller passes a live rnd_state_t buffer it does not touch meanwhile
    let mut np = unsafe { NumbaRng::from_addr(np_addr) };
    let lk = &crate::physics::builtin().1;
    let a = |k: usize| args.get_item(k);
    let f = |k: usize| -> PyResult<f64> { a(k)?.extract() };
    let b = |k: usize| -> PyResult<bool> { a(k)?.extract() };
    match name {
        "ee_channels" => {
            let beam: String = a(1)?.extract()?;
            xsec::ee_channels(f(0)?, &beam).into_py_any(py)
        }
        "ee_rates" => xsec::ee_rates(f(0)?).into_py_any(py),
        "isr_draw" => {
            let beam: String = a(1)?.extract()?;
            let bm = beam.clone();
            let x = xsec::isr_draw(
                &mut np,
                f(0)?,
                |e| hepmation_physics::pymath::py_sum(xsec::ee_channels(e, &bm).iter().map(|c| c.1)),
                xsec::beam_m(&beam),
            );
            x.into_py_any(py)
        }
        "isr_pt" => xsec::isr_pt(&mut np, f(0)?, b(1)?).into_py_any(py),
        "shower" => {
            let c = shower::shower(&mut np, &v4(&a(0)?)?, &v4(&a(1)?)?, b(2)?);
            c.iter().map(|p| p.to_vec()).collect::<Vec<_>>().into_py_any(py)
        }
        "shower_loop" => {
            let gs: Vec<Vec<f64>> = a(0)?.extract()?;
            let gs: Vec<V4> = gs.iter().map(|g| [g[0], g[1], g[2], g[3]]).collect();
            let c = shower::shower_loop(&mut np, &gs, b(1)?);
            c.iter().map(|p| p.to_vec()).collect::<Vec<_>>().into_py_any(py)
        }
        "ore_powell" => {
            let c = shower::ore_powell(&mut np, f(0)?, b(1)?);
            c.iter().map(|p| p.to_vec()).collect::<Vec<_>>().into_py_any(py)
        }
        "loop_pieces" => {
            let gs: Vec<Vec<f64>> = a(0)?.extract()?;
            let gs: Vec<V4> = gs.iter().map(|g| [g[0], g[1], g[2], g[3]]).collect();
            match shower::loop_pieces(&mut np, lk, &gs, b(2)?) {
                None => Ok(py.None()),
                Some((p, c)) => (pieces_py(py, &p)?, c).into_py_any(py),
            }
        }
        "shower_pieces" => {
            let p = shower::shower_pieces(
                &mut np,
                lk,
                a(0)?.extract()?,
                a(1)?.extract()?,
                &v4(&a(2)?)?,
                &v4(&a(3)?)?,
                b(4)?,
                b(5)?,
            );
            pieces_py(py, &p)
        }
        "lund_fragment" => {
            let r = lund::lund_fragment(&mut np, lk, &v4(&a(0)?)?, &v4(&a(1)?)?, end_of(&a(2)?)?, end_of(&a(3)?)?, b(4)?);
            match r {
                None => Ok(py.None()),
                Some((hs, m)) => {
                    let l = PyList::empty(py);
                    for (h, p) in &hs {
                        l.append((had_py(py, h)?, p.to_vec()))?;
                    }
                    (l, (m.0, m.1, m.2.to_vec(), m.3.to_vec(), m.4.to_vec())).into_py_any(py)
                }
            }
        }
        "two_mesons" => {
            let n: Vec<f64> = a(3)?.extract()?;
            match lund::two_mesons(&mut np, lk, a(0)?.extract()?, a(1)?.extract()?, &v4(&a(2)?)?, &[n[0], n[1], n[2]], b(4)?) {
                None => Ok(py.None()),
                Some(it) => items_py(py, &it),
            }
        }
        "res_items" => {
            let nm: String = a(0)?.extract()?;
            let nm: &'static str = if nm == "ω" { "ω" } else { "η′" };
            match lund::res_items(&mut np, lk, nm, &v4(&a(1)?)?, b(2)?) {
                None => Ok(py.None()),
                Some(it) => items_py(py, &it),
            }
        }
        "new_meson" => match lund::new_meson(&mut np, lk, a(0)?.extract()?, a(1)?.extract()?) {
            None => Ok(py.None()),
            Some((h, m)) => (had_py(py, &h)?, m).into_py_any(py),
        },
        "new_baryon" => {
            let fs: Vec<i64> = a(0)?.extract()?;
            let (h, m) = lund::new_baryon(&mut np, lk, [fs[0], fs[1], fs[2]], b(1)?);
            (had_py(py, &h)?, m).into_py_any(py)
        }
        "rand_perp" => {
            let d: Vec<f64> = a(0)?.extract()?;
            shower::rand_perp(&mut np, &[d[0], d[1], d[2]], b(1)?).to_vec().into_py_any(py)
        }
        "hard_sample" => {
            let only: Option<Vec<String>> = a(1)?.extract()?;
            let o: Option<Vec<&str>> = only.as_ref().map(|v| v.iter().map(|s| s.as_str()).collect());
            match hard::sample(&mut np, f(0)?, o.as_deref()) {
                None => Ok(py.None()),
                Some((n, p1, p2, x1, x2, s)) => (n, parton_py(py, p1)?, parton_py(py, p2)?, x1, x2, s).into_py_any(py),
            }
        }
        // optional third argument: the scale Q (GeV), default 100
        "is_valence" => {
            let q = f(2).unwrap_or(100.0);
            hard::is_valence(&mut np, parton_of(&a(0)?)?, f(1)?, q * q).into_py_any(py)
        }
        "sigma_inel" => hard::sigma_inel(f(0)?).into_py_any(py),
        "processes" => {
            let p = hard::processes(f(0)?);
            p.iter().map(|(n, t, c)| (*n, *t, c.len())).collect::<Vec<_>>().into_py_any(py)
        }
        "xf" => {
            let k: String = a(0)?.extract()?;
            hard::xf(k.as_bytes()[0], a(1)?.extract()?, f(2)?, f(3).unwrap_or(100.0)).into_py_any(py)
        }
        "beta" => np.beta(f(0)?, f(1)?).into_py_any(py),
        "poisson" => np.poisson(f(0)?).into_py_any(py),
        "permutation" => np.permutation(a(0)?.extract()?).into_py_any(py),
        _ => Err(PyValueError::new_err(format!("unknown generator {name}"))),
    }
}

// ---- the stateful collider (Physics.col_call / col_state) ----

use hepmation_physics::collider::col::{Collider, Done, ObjKind};
use hepmation_physics::collider::ctx::{Ctx, Params};
use pyo3::types::PyDict;

pub(crate) fn col_params(d: &Bound<'_, PyDict>) -> PyResult<Params> {
    let g = |k: &str| -> PyResult<f64> {
        d.get_item(k)?.ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(k.to_string()))?.extract()
    };
    Ok(Params {
        w: g("W")?,
        h: g("H")?,
        d: g("D")?,
        max_n: g("maxN")? as usize,
        m_e: g("mE")?,
        vmax: g("vmax")?,
        strings: g("strings")?,
        flavor: g("flavor")?,
        kinks: g("kinks")?,
        shower: g("shower")?,
        isr: g("isr")?,
        collider: g("collider")?,
        col_mode: g("colMode")?,
        col_e: g("colE")?,
        col_auto: g("colAuto")?,
        pp_hard: g("ppHard")?,
        pp_proc: g("ppProc")?,
        jet_pt: g("jetPt").unwrap_or(5.0),
        jets: g("jets").unwrap_or(1.0),
        jet_plane: g("jetPlane").unwrap_or(1.0),
        pp_trig: g("ppTrig").unwrap_or(31.0),
        fixed: g("colFixed").unwrap_or(0.0),
        event_ids: g("eventIds").unwrap_or(1.0),
        mpi: g("mpi").unwrap_or(1.0),
        col_a: g("colA")?,
        col_b: g("colB")?,
        lumi: g("lumi")?,
        p_gam: g("pGam")?,
        flip_rate: g("flipRate")?,
        life_h: g("lifeH")?,
    })
}

fn static_name(nm: &str) -> PyResult<&'static str> {
    const NAMES: [&str; 6] = ["Z", "γ*/Z", "W⁺", "W⁻", "H", "tt"];
    if let Some(n) = NAMES.iter().find(|n| **n == nm) {
        return Ok(n);
    }
    if let Some(r) = xsec::RES.iter().find(|r| r.0 == nm) {
        return Ok(r.0);
    }
    Err(PyValueError::new_err(format!("unknown name {nm}")))
}

fn v3(o: &Bound<'_, PyAny>) -> PyResult<[f64; 3]> {
    let v: Vec<f64> = o.extract()?;
    Ok([v[0], v[1], v[2]])
}

pub(crate) fn col_dispatch(py: Python<'_>, col: &mut Collider, c: &mut Ctx, op: &str, a: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
    let arg = |k: usize| a.get_item(k);
    let none = py.None();
    Ok(match op {
        "fire" => col.fire(c).into_py_any(py)?,
        "step" => {
            col.step(c, arg(0)?.extract()?);
            none
        }
        "step_a" => {
            col.step_a(c, arg(0)?.extract()?);
            none
        }
        "step_b" => {
            col.step_b(c);
            none
        }
        "detect" => {
            col.detect(c);
            none
        }
        "free_step" => {
            col.free_step(c, arg(0)?.extract()?);
            none
        }
        "vmd_scan" => {
            col.vmd_scan(c, arg(0)?.extract()?);
            none
        }
        "form_all" => {
            col.form_step(c, true);
            none
        }
        "new_event" => {
            col.new_event(c, arg(0)?.extract()?, arg(1)?.extract()?);
            none
        }
        "reset_stats" => {
            col.reset_stats();
            none
        }
        "run_scan" => {
            col.run_scan(c, arg(0)?.extract()?, arg(1)?.extract()?, arg(2)?.extract()?, arg(3)?.extract()?);
            none
        }
        "res_decay" => {
            let lab: String = arg(0)?.extract()?;
            col.res_decay(c, static_name(&lab)?, arg(1)?.extract()?, arg(2)?.extract()?).into_py_any(py)?
        }
        "string" => col.string(c, arg(0)?.extract()?, arg(1)?.extract()?, arg(2)?.extract()?, arg(3)?.extract()?).into_py_any(py)?,
        "ee_event" => {
            let beam: String = arg(0)?.extract()?;
            col.ee_event(c, &beam, arg(1)?.extract()?, arg(2)?.extract()?);
            none
        }
        "soft_lund" => {
            let (x, y): (Vec<usize>, Vec<usize>) = (arg(0)?.extract()?, arg(1)?.extract()?);
            col.soft_lund(c, &x, &y, arg(2)?.extract()?).into_py_any(py)?
        }
        "exchange" => {
            let (x, y): (Vec<usize>, Vec<usize>) = (arg(0)?.extract()?, arg(1)?.extract()?);
            col.exchange(c, &x, &y).into_py_any(py)?
        }
        "gluon_decay" => {
            let mode: String = arg(0)?.extract()?;
            let at = arg(3)?;
            let at = if at.is_none() { None } else { Some(v3(&at)?) };
            col.gluon_decay(c, &mode, arg(1)?.extract()?, v3(&arg(2)?)?, at).into_py_any(py)?
        }
        "group_energy" => {
            let gs: Vec<Vec<usize>> = arg(0)?.extract()?;
            c.group_energy(&gs).into_py_any(py)?
        }
        "add_boson" => {
            let nm: String = arg(0)?.extract()?;
            let id = col.add_boson(c, static_name(&nm)?, arg(1)?.extract()?, arg(2)?.extract()?, arg(3)?.extract()?, v3(&arg(4)?)?);
            id.into_py_any(py)?
        }
        "set_boson_p" => {
            col.set_boson_p(c, arg(0)?.extract()?, v3(&arg(1)?)?);
            none
        }
        "spawn" => {
            let nm: String = arg(0)?.extract()?;
            col.spawn(c, &nm, arg(1)?.extract()?, arg(2)?.extract()?, arg(3)?.extract()?, arg(4)?.extract()?).into_py_any(py)?
        }
        "set" => {
            let k: String = arg(0)?.extract()?;
            let v = arg(1)?;
            match k.as_str() {
                "last_kind" => col.last_kind = v.extract()?,
                "pending" => col.pending = v.extract()?,
                "last_fire" => col.last_fire = v.extract()?,
                "scan" => {
                    col.scan = if v.is_none() { None } else { Some(v.extract()?) };
                }
                "forming" => col.forming.clear(),
                "flying" => col.flying.clear(),
                "pp" => col.pp = None,
                "cust" => col.cust = None,
                "boson_x" => {
                    let (id, x): (u64, Vec<f64>) = v.extract()?;
                    if let Some(b) = col.flying.iter_mut().find(|b| b.id == id) {
                        b.x = [x[0], x[1], x[2]];
                    }
                }
                _ => return Err(PyValueError::new_err(format!("unknown collider field {k}"))),
            }
            none
        }
        _ => return Err(PyValueError::new_err(format!("unknown collider op {op}"))),
    })
}

pub(crate) fn col_state(py: Python<'_>, col: &Collider) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    let evs = PyList::empty(py);
    for e in &col.events {
        evs.append((e.t, &e.text, e.det.clone(), e.nch, e.had, e.tracks))?;
    }
    d.set_item("events", evs)?;
    d.set_item("stats", col.stats.clone())?;
    d.set_item("nch", col.nch.clone())?;
    d.set_item("ntr", col.ntr.clone())?;
    d.set_item("last_fire", col.last_fire)?;
    d.set_item("pending", col.pending)?;
    d.set_item("pp", col.pp.is_some())?;
    d.set_item("cust", col.cust.as_ref().map(|c| {
        let kinds: Vec<&str> = c.objs.iter().map(|o| match o.kind {
            ObjKind::Gam { .. } => "gam",
            ObjKind::Bos { .. } => "bos",
            ObjKind::Lep { .. } => "lep",
            ObjKind::Had { .. } => "had",
        }).collect();
        (c.labs.0, c.labs.1, c.e, c.b, kinds)
    }))?;
    d.set_item("scan", col.scan.clone())?;
    d.set_item("last_kind", col.last_kind.clone())?;
    d.set_item("lund_warn", col.lund_warn.as_ref().map(|w| (w.reason.clone(), w.n, w.t, w.t0)))?;
    let gl: Vec<(&str, Vec<f64>, f64)> = col.glows.iter().map(|g| (g.0, g.1.to_vec(), g.2)).collect();
    d.set_item("glows", gl)?;
    let fl = PyList::empty(py);
    for b in &col.flying {
        let bd = PyDict::new(py);
        bd.set_item("id", b.id)?;
        bd.set_item("name", b.name)?;
        bd.set_item("x", b.x.to_vec())?;
        bd.set_item("p", b.p.to_vec())?;
        bd.set_item("E", b.e)?;
        bd.set_item("M", b.m)?;
        bd.set_item("v", b.v.to_vec())?;
        bd.set_item("t0", b.t0)?;
        bd.set_item("t1", b.t1)?;
        bd.set_item("done", match &b.done {
            None => "free",
            Some(Done::Node(..)) => "node",
            Some(Done::Lep(..)) => "lep",
            Some(Done::Str(..)) => "str",
        })?;
        fl.append(bd)?;
    }
    d.set_item("flying", fl)?;
    let fm = PyList::empty(py);
    for f in &col.forming {
        fm.append((item_py(py, &f.it)?, f.x0.to_vec(), f.v.to_vec(), f.t0, f.t1, f.nq))?;
    }
    d.set_item("forming", fm)?;
    d.set_item("boson_q3", col.boson_q3())?;
    let (ffl, fsg) = col.forming_quarks();
    d.set_item("forming_quarks", (ffl, fsg))?;
    d.set_item("busy", col.busy())?;
    d.into_py_any(py)
}

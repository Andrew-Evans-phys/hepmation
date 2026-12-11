use super::dglap::{moment, Coupling, Evolution};
use super::grid::{self, G};
use super::*;

/// The Les Houches LO benchmark (hep-ph/0204316) starting densities
fn lh_start(slot: usize, x: f64) -> f64 {
    let uv = 5.107200 * x.powf(0.8) * (1.0 - x).powi(3);
    let dv = 3.064320 * x.powf(0.8) * (1.0 - x).powi(4);
    let g = 1.7 * x.powf(-0.1) * (1.0 - x).powi(5);
    let db = 0.1939875 * x.powf(-0.1) * (1.0 - x).powi(6);
    let ub = (1.0 - x) * db;
    let s = 0.2 * (ub + db);
    match slot as i64 - 6 {
        0 => g,
        1 => dv + db,
        -1 => db,
        2 => uv + ub,
        -2 => ub,
        3 | -3 => s,
        _ => 0.0,
    }
}

#[test]
fn les_houches_benchmark_against_hoppet() {
    // HOPPET 2.3.1 (run separately: LO, pole-mass VFN mc = √2, mb = 4.5,
    // αs(√2) = 0.35) at Q = 100 GeV: x, then x f of ū, g, u, b
    let r2 = 2f64.sqrt();
    let c = Coupling { a_ref: 0.35, q_ref: r2, mc: r2, mb: 4.5, nf_max: 5 };
    let ev = Evolution { coupling: c, q0: r2, q_max: 1e3, x_min: 1e-8, nx: 150, dlq2: 0.25, dtau: 0.002 };
    let g = ev.run(lh_start);
    let want = [
        (1e-5, 6.173207e+00, 2.528213e+02, 6.175108e+00, 5.018742e+00),
        (1e-3, 1.260063e+00, 3.133318e+01, 1.310956e+00, 7.291083e-01),
        (1e-1, 9.602508e-02, 8.435841e-01, 6.676817e-01, 1.752807e-02),
        (5e-1, 4.914949e-04, 7.471853e-03, 1.333278e-01, 6.760866e-05),
    ];
    for (x, ub, gl, u, b) in want {
        let v = g.xfx_all(x, 1e4);
        for (got, w, tol) in [(v[4], ub, 1e-3), (v[G], gl, 1e-3), (v[8], u, 1e-3), (v[11], b, 3e-3)] {
            assert!((got / w - 1.0).abs() < tol, "x {x}: {got} vs HOPPET {w}");
        }
    }
}

#[test]
fn toy_sum_rules_hold_under_evolution() {
    let g = &toy_pdf().grid;
    for q in [Q0, 10.0, 1000.0] {
        let mom: f64 = (1..12).map(|s| moment(g, s, q, 1)).sum();
        assert!((mom - 1.0).abs() < 2e-3, "momentum {mom} at Q {q}");
        let uv = moment(g, 8, q, 0) - moment(g, 4, q, 0);
        let dv = moment(g, 7, q, 0) - moment(g, 5, q, 0);
        assert!((uv - 2.0).abs() < 3e-3 && (dv - 1.0).abs() < 3e-3, "valence {uv} {dv} at Q {q}");
    }
    // heavy quarks appear only above their thresholds
    assert!(g.xfx(4, 0.01, 1.2 * 1.2).abs() < 1e-12);
    assert!(g.xfx(5, 0.01, 4.0 * 4.0).abs() < 1e-12);
    assert!(g.xfx(5, 0.01, 100.0 * 100.0) > 0.0);
}

#[test]
fn coupling_matches_at_mz_and_is_continuous() {
    assert!((alpha_s(M_Z * M_Z) - AS_MZ).abs() < 1e-12);
    for m in [M_C, M_B] {
        let (a, b) = (alpha_s(m * m * (1.0 - 1e-9)), alpha_s(m * m * (1.0 + 1e-9)));
        assert!((a - b).abs() < 1e-8);
    }
    // the shower's five-flavor coupling agrees above m_b
    let q2 = 400.0;
    assert!((alpha_s(q2) / crate::collider::shower::alpha_s(q2) - 1.0).abs() < 2e-3);
}

#[test]
fn lhapdf_files_round_trip() {
    let dir = std::env::temp_dir().join(format!("hepmation_pdf_test_{}", std::process::id()));
    let g = &toy_pdf().grid;
    let p = grid::write_set(&dir, "RoundTrip", "test", g, AS_MZ).unwrap();
    let (info, back) = grid::read_set(&p).unwrap();
    assert_eq!(info.name, "RoundTrip");
    assert_eq!(info.reference, "HEPmation MODEL.md section 15.4");
    assert_eq!(back.subs.len(), g.subs.len());
    for &(x, q) in &[(1e-6, 2.0), (3e-4, 4.75), (0.02, 91.0), (0.4, 5000.0), (0.93, 30.0)] {
        let (a, b) = (g.xfx_all(x, q * q), back.xfx_all(x, q * q));
        for k in 1..12 {
            assert!((a[k] - b[k]).abs() <= 1e-7 * a[k].abs() + 1e-14, "x {x} Q {q} slot {k}");
        }
    }
    // pointing at the .info file or the member file finds the same set
    assert!(grid::read_set(&p.join("RoundTrip.info")).is_ok());
    assert!(grid::read_set(&p.join("RoundTrip_0000.dat")).is_ok());
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn info_values_are_read() {
    let t = "SetDesc: \"A set, LO\"\nAuthors: Someone\nReference: arXiv:0000.00000\n\
             Format: lhagrid1\nAlphaS_MZ: 0.130\nOrderQCD: 0\nFlavors: [-5, 5, 21]\n";
    let i = grid::parse_info("X", t);
    assert_eq!(i.desc, "A set, LO");
    assert_eq!(i.reference, "arXiv:0000.00000");
    assert_eq!(i.alpha_s_mz, Some(0.130));
    assert_eq!(i.order_qcd, Some(0));
}

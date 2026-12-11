//! Parton-density tool.
//!
//!   pdf_dump toy  Q x...          x f of the toy densities (−5..5, g) at Q
//!   pdf_dump lh   Q x...          the Les Houches LO benchmark evolved to Q
//!   pdf_dump set  DIR Q x...      a user LHAPDF set read by our reader
//!   pdf_dump write DIR            write the toy as an LHAPDF set in DIR
//!   pdf_dump moments Q            momentum fractions and valence numbers
//!
//! Output rows: x then x f for bb̄ c̄ s̄ ū d̄ g d u s c b.

use hepmation_physics::pdf::{self, dglap::{Coupling, Evolution}, grid::{self, Grid}};
use std::path::Path;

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

fn rows(g: &Grid, q: f64, xs: &[f64]) {
    for &x in xs {
        let v = g.xfx_all(x, q * q);
        let r: Vec<String> = (1..12).map(|k| format!("{:.6e}", v[k])).collect();
        println!("{x:e} {}", r.join(" "));
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let f = |k: usize| a[k].parse::<f64>().unwrap();
    match a[1].as_str() {
        "toy" => {
            let xs: Vec<f64> = (3..a.len()).map(f).collect();
            rows(&pdf::toy_pdf().grid, f(2), &xs);
        }
        "lh" => {
            let r2 = 2f64.sqrt();
            let c = Coupling { a_ref: 0.35, q_ref: r2, mc: r2, mb: 4.5, nf_max: 5 };
            let ev = Evolution { coupling: c, q0: r2, q_max: 1e4, x_min: 1e-8, nx: 150, dlq2: 0.25, dtau: 0.002 };
            let t = std::time::Instant::now();
            let g = ev.run(lh_start);
            eprintln!("evolved in {:.2} s", t.elapsed().as_secs_f64());
            let xs: Vec<f64> = (3..a.len()).map(f).collect();
            rows(&g, f(2), &xs);
        }
        "set" => {
            let (info, g) = grid::read_set(Path::new(&a[2])).unwrap();
            eprintln!("{} | {} | {}", info.name, info.desc, info.reference);
            let xs: Vec<f64> = (4..a.len()).map(f).collect();
            rows(&g, f(3), &xs);
        }
        "write" => {
            let p = grid::write_set(Path::new(&a[2]), "HEPmationToy", "HEPmation toy densities", &pdf::toy_pdf().grid, pdf::AS_MZ).unwrap();
            println!("{}", p.display());
        }
        "moments" => {
            let q = f(2);
            let g = &pdf::toy_pdf().grid;
            let m = |s: usize| pdf::dglap::moment(g, s, q, 1);
            let n = |s: usize| pdf::dglap::moment(g, s, q, 0);
            let tot: f64 = (1..12).map(m).sum();
            println!("Q {q}: momentum g {:.4} uv {:.4} dv {:.4} sea {:.4} total {:.5}", m(6), m(8) - m(4), m(7) - m(5),
                     tot - m(6) - (m(8) - m(4)) - (m(7) - m(5)), tot);
            println!("  u - ubar {:.4}, d - dbar {:.4}, s - sbar {:.2e}, c {:.4}, b {:.4}", n(8) - n(4), n(7) - n(5), n(9) - n(3), m(10), m(11));
            for q in [1.3, 2.0, 4.75, 10.0, 91.1876, 1000.0] {
                println!("  alpha_s({q}) = {:.4}", pdf::alpha_s(q * q));
            }
        }
        "xsec" => {
            // pdf_dump xsec [SET] : hard cross sections, jets and MPI at several √s
            if a.len() > 2 {
                pdf::load_set(Path::new(&a[2])).unwrap();
            }
            use hepmation_physics::collider::{hard, jets, mpi};
            for e in [200.0, 500.0, 546.0, 900.0, 1960.0, 7000.0, 13000.0] {
                let pr = hard::processes(e);
                let t: Vec<String> = pr.iter().map(|p| format!("{} {:.4} nb", p.0, p.1)).collect();
                let p0 = mpi::pt0(e);
                let smpi = jets::table_reg(e, 0.0, p0).sigma;
                println!("{e} GeV: {} | jets pT>5 {:.3} mb | MPI sigma_int {:.1} mb (pT0 {:.2}), <n> {:.2}", t.join(", "),
                         jets::sigma(e, 5.0) / 1e6, smpi / 1e6, p0, smpi / hard::sigma_inel(e));
            }
        }
        "mpiscan" => {
            // pdf_dump mpiscan rs pt0... : <n> of MPI per inelastic collision
            use hepmation_physics::collider::{hard, jets};
            let e = f(2);
            for k in 3..a.len() {
                let s = jets::table_reg(e, 0.0, f(k)).sigma;
                println!("rs {e} pT0 {:.2}: sigma_int {:.1} mb, <n> {:.2}", f(k), s / 1e6, s / hard::sigma_inel(e));
            }
        }
        _ => eprintln!("unknown mode"),
    }
}

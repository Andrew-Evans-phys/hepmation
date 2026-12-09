//! Times Motion::step on a state dumped from the Python engine:
//! cargo run --release --example bench_motion -- DIR [reps]
use hepmation_physics::motion::{Motion, MotionParams, Particles};
use std::time::Instant;

fn rf(d: &str, k: &str) -> Vec<f64> {
    std::fs::read(format!("{d}/{k}.f64")).unwrap().chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}
fn ri(d: &str, k: &str) -> Vec<i64> {
    std::fs::read(format!("{d}/{k}.i64")).unwrap().chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let d = &a[1];
    let reps: usize = a.get(2).map_or(50, |s| s.parse().unwrap());
    let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(format!("{d}/p.json")).unwrap()).unwrap();
    let g = |k: &str| j[k].as_f64().unwrap();
    let cv = |k: &str| { let v = j[k].as_array().unwrap(); [v[0].as_f64().unwrap(), v[1].as_f64().unwrap(), v[2].as_f64().unwrap()] };
    let p = MotionParams {
        w: g("W"), h: g("H"), d: g("D"), rc: g("rc"), r0: g("r0"), core: g("core"), pauli: g("pauli"),
        rpauli: g("rPauli"), rswap: g("rSwap"), rann: g("rAnn"), alphas: g("alphaS"), gamma: g("gamma"),
        temp: g("T"), rdpd: g("rDPD"), vmax: g("vmax"), thermo: g("thermo") as i64, flavor: g("flavor") > 0.5,
        stepc: g("stepc") as i64, sigmas: g("sigmaS"), hbarc: g("HBARC"), eps_q2: g("EPS_Q2"), g_dpd: g("G_DPD"),
        c_light: g("C_LIGHT"), sig_adj: g("SIG_ADJ"), eps_bond: g("EPS_BOND"), cvx: cv("cvx"), cvy: cv("cvy"),
    };
    let n = j["n"].as_u64().unwrap() as usize;
    let (x0, y0, z0, vx0, vy0, vz0, age0) = (rf(d, "x"), rf(d, "y"), rf(d, "z"), rf(d, "vx"), rf(d, "vy"), rf(d, "vz"), rf(d, "age"));
    let (c, aa, fl, sp, hg) = (ri(d, "c"), ri(d, "a"), ri(d, "fl"), ri(d, "sp"), ri(d, "hg"));
    let mut m = Motion::new();
    let mut best = f64::MAX;
    let mut tot = 0.0;
    for r in 0..reps {
        let (mut x, mut y, mut z, mut vx, mut vy, mut vz, mut age) = (x0.clone(), y0.clone(), z0.clone(), vx0.clone(), vy0.clone(), vz0.clone(), age0.clone());
        let (mut thf, mut thn, mut near, mut nj) = (vec![0.0; 3 * n], vec![0.0; 3 * n], vec![0.0; n], vec![0i64; n]);
        let mut pa = Particles { x: &mut x, y: &mut y, z: &mut z, vx: &mut vx, vy: &mut vy, vz: &mut vz, c: &c, a: &aa, fl: &fl, sp: &sp, hg: &hg, age: &mut age, thf: &mut thf, thn: &mut thn, near: &mut near, near_j: &mut nj };
        let t = Instant::now();
        m.step(&mut pa, n, &p, &[], 1e-3);
        let e = t.elapsed().as_secs_f64();
        if r > 2 { best = best.min(e); tot += e; }
        if r == reps - 1 {
            let s: f64 = vx.iter().sum::<f64>() + vy.iter().sum::<f64>() + x.iter().sum::<f64>();
            println!("n {n} best {:.3} ms mean {:.3} ms cands {} checksum {s:.12e}", best * 1e3, tot / (reps - 3) as f64 * 1e3, m.cand_i.len());
        }
    }
}

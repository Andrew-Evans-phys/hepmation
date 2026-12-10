//! Event dump of collider events, for event-shape checks (tools/validate).
//!
//! cargo run --release --example pp_shape -- <mode 0 ee | 1 pp> <sqrt s GeV> <events> <seed> [ppHard]
//!
//! stdout, one line per hadron that reaches the walls:
//!   H <event> <name> <3 x charge> <tracks> <E> <px> <py> <pz> <m>      (MeV; beams along x)
//! and one line per logged event once it is complete:
//!   E <event> <hadronic 0/1> <tracks> <text>
use hepmation_engine::{consts::data, Engine};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |k: usize, d: f64| a.get(k).map(|s| s.parse().unwrap()).unwrap_or(d);
    let mode = arg(1, 1.0);
    let rs = arg(2, 500.0);
    let nev = arg(3, 20.0) as usize;
    let seed = arg(4, 1.0) as u64;
    let hard = arg(5, 0.0);
    let (mut e, _) = Engine::load_with("collider", 3.0, Some(seed), &[("colMode", mode), ("colE", rs), ("colAuto", 1.0), ("ppHard", hard)]);
    e.col.rec_on = true;
    let dt = data().sim.dt;
    let (e0, pu) = (hepmation_core::units::E0_MEV, hepmation_core::units::P0_MEV);
    let mut fired = e.col.last_fire;
    let mut ev_i = 0usize;
    let mut last_t: Option<f64> = None;
    // the event being logged: (index, hadronic, tracks, text)
    let mut cur: Option<(usize, bool, f64, String)> = None;
    let print_ev = |c: &(usize, bool, f64, String)| println!("E {} {} {:.4} {}", c.0, c.1 as i32, c.2, c.3.replace('\n', " | "));
    let mut steps = 0usize;
    loop {
        e.step(dt);
        steps += 1;
        if e.col.last_fire != fired {
            fired = e.col.last_fire;
            ev_i += 1;
        }
        if let Some(b) = e.col.events.back() {
            if last_t != Some(b.t) {
                if let Some(c) = cur.take() {
                    print_ev(&c);
                }
                last_t = Some(b.t);
                cur = Some((ev_i, b.had, b.tracks, b.text.clone()));
            } else if let Some(c) = cur.as_mut() {
                c.2 = b.tracks;
            }
        }
        let lab = cur.as_ref().map(|c| c.0).unwrap_or(0);
        for r in e.col.rec.drain(..) {
            println!("H {} {} {} {:.3} {:.2} {:.2} {:.2} {:.2} {:.2}", lab, r.0.replace(' ', "_"), r.1, r.2, (r.3 + r.7) * e0, r.4 * pu, r.5 * pu, r.6 * pu, r.7 * e0);
        }
        // stop once the event after the last wanted one is fired (the last is complete)
        if ev_i > nev || steps > 50_000_000 {
            break;
        }
    }
    if let Some(c) = cur {
        if c.0 <= nev {
            print_ev(&c);
        }
    }
}

//! Event dump of collider events, for event-shape checks (tools/validate).
//!
//! cargo run --release --example pp_shape -- <mode 0 ee | 1 pp> <sqrt s GeV> <events> <seed> [ppHard] [ppProc] [jetPt] [jets] [key=value ...]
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
    let mut kv: Vec<(String, f64)> = vec![("colMode".into(), mode), ("colE".into(), rs), ("colAuto".into(), 0.0), ("ppHard".into(), hard),
        ("ppProc".into(), arg(6, 0.0)), ("jetPt".into(), arg(7, 5.0)), ("jets".into(), arg(8, 1.0)),
        // collision IDs reseed every event from the clock; validation runs must repeat
        ("eventIds".into(), 0.0)];
    // further arguments: key=value parameters (e.g. colFixed=1)
    for s in a.iter().skip(9) {
        if let Some((k, v)) = s.split_once('=') {
            kv.push((k.into(), v.parse().unwrap()));
        }
    }
    let kvr: Vec<(&str, f64)> = kv.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let (mut e, _) = Engine::load_with("collider", 3.0, Some(seed), &kvr);
    e.col.rec_on = true;
    let dt = data().sim.dt;
    let (e0, pu) = (hepmation_core::units::E0_MEV, hepmation_core::units::P0_MEV);
    // Events are fired one at a time: the next only once the box is empty
    // (or after T_MAX, when what is left is cleared and counted on stderr),
    // so no products of one event are counted in the next.
    const T_MAX: f64 = 2000.0;
    let mut t_fire = f64::NEG_INFINITY;
    let mut ev_i = 0usize;
    let mut last_t: Option<f64> = None;
    // the event being logged: (index, hadronic, tracks, text)
    let mut cur: Option<(usize, bool, f64, String)> = None;
    let print_ev = |c: &(usize, bool, f64, String)| println!("E {} {} {:.4} {}", c.0, c.1 as i32, c.2, c.3.replace('\n', " | "));
    let mut steps = 0usize;
    loop {
        let empty = e.w.n == 0 && e.w.lep.n == 0 && e.w.ph.n == 0 && !e.col.busy();
        if empty || e.w.t - t_fire > T_MAX {
            if !empty {
                eprintln!("event {ev_i}: cleared {} quarks, {} leptons, {} photons after {T_MAX} time units", e.w.n, e.w.lep.n, e.w.ph.n);
                e.col_op(|_, c| {
                    while c.s.n > 0 {
                        c.remove(c.s.n - 1);
                    }
                    c.lep.n = 0;
                    c.ph.n = 0;
                    c.bonds.clear();
                });
            }
            if ev_i >= nev {
                break;
            }
            if e.col_op(|col, c| col.fire(c)) {
                ev_i += 1;
                t_fire = e.w.t;
            }
        }
        e.step(dt);
        steps += 1;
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
        if steps > 50_000_000 {
            break;
        }
    }
    if let Some(c) = cur {
        print_ev(&c);
    }
}

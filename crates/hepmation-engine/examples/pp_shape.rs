//! Diagnostic: event shapes of collider events. Prints one line per hadron that
//! reaches the walls: event, name, 3 x charge, tracks, E px py pz m (MeV);
//! beams along x. Event texts go to stderr.
//! cargo run --release --example pp_shape -- <mode 0 ee/1 pp> <sqrt s GeV> <events> <seed> [ppHard]
use hepmation_engine::{consts::data, Engine};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mode: f64 = a.get(1).map(|s| s.parse().unwrap()).unwrap_or(1.0);
    let rs: f64 = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(500.0);
    let nev: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(20);
    let seed: u64 = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(1);
    let hard: f64 = a.get(5).map(|s| s.parse().unwrap()).unwrap_or(0.0);
    let (mut e, _) = Engine::load_with(
        "collider",
        3.0,
        Some(seed),
        &[
            ("colMode", mode),
            ("colE", rs),
            ("colAuto", 1.0),
            ("ppHard", hard),
        ],
    );
    e.col.rec_on = true;
    let dt = data().sim.dt;
    let mut last = 0usize;
    let mut done = 0usize;
    let mut steps = 0usize;
    // one line per hadron: ev name q3 tracks E px py pz m (MeV)
    let mut ev_i = 0usize;
    let mut fired = e.col.last_fire;
    while done < nev && steps < 4_000_000 {
        e.step(dt);
        steps += 1;
        if e.col.last_fire != fired {
            fired = e.col.last_fire;
            ev_i += 1;
            done = ev_i.saturating_sub(1);
        }
        while last < e.col.rec.len() {
            let r = &e.col.rec[last];
            let e0 = 20.625;
            let pu = 82.5;
            println!(
                "{} {} {} {:.3} {:.2} {:.2} {:.2} {:.2} {:.2}",
                ev_i,
                r.0.replace(' ', "_"),
                r.1,
                r.2,
                (r.3 + r.7) * e0,
                r.4 * pu,
                r.5 * pu,
                r.6 * pu,
                r.7 * e0
            );
            last += 1;
        }
    }
    for ev in e.col.events.iter() {
        eprintln!("EV {:.1} {}", ev.t, ev.text.replace('\n', " | "));
    }
}

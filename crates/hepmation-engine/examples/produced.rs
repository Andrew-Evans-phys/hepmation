//! Which hadrons and meson levels collisions actually make.
//!
//! cargo run --release -p hepmation-engine --example produced -- <mode 0 ee | 1 pp | 2 custom> <sqrt s GeV> <events> <seed> [key=value ...]
//!
//! Every step, the quarks are grouped into hadrons (by their hadron group) and
//! named as the collider names them (a tagged level by its level name); every
//! decay the log records names its parent. stdout: one line per name,
//!   N <events it appeared in> <name>
//! and a last line `T <events fired>`.
use std::collections::{BTreeMap, HashSet};

use hepmation_engine::{consts::data, Engine};
use hepmation_physics::collider::col::hadron_name;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let arg = |k: usize, d: f64| a.get(k).map(|s| s.parse().unwrap()).unwrap_or(d);
    let mode = arg(1, 0.0);
    let rs = arg(2, 10.0);
    let nev = arg(3, 20.0) as usize;
    let seed = arg(4, 1.0) as u64;
    let mut kv: Vec<(String, f64)> = vec![("colMode".into(), mode), ("colE".into(), rs), ("colAuto".into(), 0.0)];
    for s in a.iter().skip(5) {
        let (k, v) = s.split_once('=').expect("key=value");
        kv.push((k.into(), v.parse().unwrap()));
    }
    let kvr: Vec<(&str, f64)> = kv.iter().map(|(k, v)| (k.as_str(), *v)).collect();
    let (mut e, _) = Engine::load_with("collider", 3.0, Some(seed), &kvr);
    let dt = data().sim.dt;
    const T_MAX: f64 = 2000.0;
    let mut t_fire = f64::NEG_INFINITY;
    let mut fired = 0usize;
    let mut seen: HashSet<String> = HashSet::new();
    let mut count: BTreeMap<String, usize> = BTreeMap::new();
    let mut last_log = 0.0f64;
    let mut last_ev: Option<f64> = None;
    let flush = |seen: &mut HashSet<String>, count: &mut BTreeMap<String, usize>| {
        for s in seen.drain() {
            *count.entry(s).or_default() += 1;
        }
    };
    loop {
        let empty = e.w.n == 0 && e.w.lep.n == 0 && e.w.ph.n == 0 && !e.col.busy();
        if empty || e.w.t - t_fire > T_MAX {
            if !empty {
                e.col_op(|_, c| {
                    while c.s.n > 0 {
                        c.remove(c.s.n - 1);
                    }
                    c.lep.n = 0;
                    c.ph.n = 0;
                    c.bonds.clear();
                });
            }
            flush(&mut seen, &mut count);
            if fired >= nev {
                break;
            }
            if e.col_op(|col, c| col.fire(c)) {
                fired += 1;
                t_fire = e.w.t;
            }
        }
        e.step(dt);
        // hadrons in the box now
        let n = e.w.n;
        let mut groups: BTreeMap<i64, Vec<usize>> = BTreeMap::new();
        for i in 0..n {
            let h = e.w.q.hg[i];
            if h >= 0 {
                groups.entry(h).or_default().push(i);
            }
        }
        let names: Vec<String> = e.col_op(|_, c| {
            groups.values().filter(|g| g.len() == 2 || g.len() == 3).map(|g| hadron_name(c, g)).collect()
        });
        seen.extend(names);
        for (t, _, text) in e.log.iter() {
            if *t > last_log {
                if let Some((p, _)) = text.split_once('→') {
                    seen.insert(format!("decay:{}", p.trim()));
                }
            }
        }
        if std::env::var("SHOW_EVENTS").is_ok() {
            if let Some(b) = e.col.events.back() {
                if last_ev != Some(b.t) {
                    last_ev = Some(b.t);
                    eprintln!("E {}", b.text);
                }
            }
        }
        if let Some(l) = e.log.back() {
            last_log = l.0;
        }
    }
    for (k, v) in &count {
        println!("N {v} {k}");
    }
    println!("T {fired}");
}

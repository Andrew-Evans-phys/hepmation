//! Make each meson level at rest in the collider scene and print its decays.
//! cargo run --release -p hepmation-engine --example levels [name] [events]
use hepmation_engine::Engine;
use hepmation_physics::weak::levels::LEVELS;
use std::collections::BTreeMap;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let only = args.get(1).cloned().filter(|s| s != "ALL" && !s.is_empty());
    let nev: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(40);
    for lv in LEVELS.iter().filter(|l| !l.ground) {
        if only.as_deref().is_some_and(|o| o != lv.name) {
            continue;
        }
        let mut first: BTreeMap<String, usize> = BTreeMap::new();
        let mut made = 0;
        for ev in 0..nev {
            let (mut e, _) = Engine::load("collider", 1.0, Some(1000 + ev as u64));
            if !e.make_level(lv.name) {
                continue;
            }
            made += 1;
            let mut seen = 0;
            let mut got = None;
            for _ in 0..400 {
                e.step(0.5);
                for (_, _, text) in e.log.iter().skip(seen) {
                    if got.is_none() && text.starts_with(lv.name) {
                        got = Some(text.clone());
                    }
                }
                seen = e.log.len();
                if got.is_some() {
                    break;
                }
            }
            if std::env::var("DBG").is_ok() { println!("{:?} n={} log={:?}", e.w.counts.0, e.w.n, e.log); }
            *first.entry(got.unwrap_or("(no decay in 200 time units)".into())).or_insert(0) += 1;
        }
        println!("== {} ({} MeV) made {made}/{nev}", lv.name, lv.m);
        let mut v: Vec<_> = first.into_iter().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        for (t, n) in v {
            println!("  {:5.1}%  {t}", 100.0 * n as f64 / made.max(1) as f64);
        }
    }
}

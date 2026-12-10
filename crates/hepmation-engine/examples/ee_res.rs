//! Fire e+e- at a resonance and print the event and the decays that follow.
use hepmation_engine::Engine;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let e_gev: f64 = args[1].parse().unwrap();
    for ev in 0..4u64 {
        let (mut e, _) = Engine::load_with("collider", 1.0, Some(7 + ev), &[("colE", e_gev), ("colMode", 0.0)]);
        e.col_op(|col, c| col.fire(c));
        for _ in 0..200 {
            e.step(0.5);
        }
        let evs: Vec<String> = e.col.events.iter().map(|x| x.text.clone()).collect();
        println!("{evs:?}");
        for l in &e.log {
            println!("   {}", l.2);
        }
    }
}

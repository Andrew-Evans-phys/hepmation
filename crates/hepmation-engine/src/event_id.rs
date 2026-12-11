//! Collision IDs: every collider fire reseeds the random streams from a fresh
//! seed (Collider::fire), so a collision is named by its beams, √s, seed and
//! the settings that differ from their defaults, e.g.
//!
//!   `pp-900-3141592653`  or  `pp-900-3141592653~ppHard=1,ppProc=5`
//!
//! Fired again in an empty box with the same settings, the same ID gives the
//! same collision (Engine::replay), in the app and in Studio scenes.

use crate::engine::Engine;

/// The collider settings an ID carries: (key, default).
pub const KEYS: [(&str, f64); 14] = [
    ("colFixed", 0.0),
    ("colA", 2.0),
    ("colB", 3.0),
    ("ppHard", 0.0),
    ("ppProc", 0.0),
    ("ppTrig", 31.0),
    ("jetPt", 5.0),
    ("jets", 1.0),
    ("mpi", 1.0),
    ("jetPlane", 1.0),
    ("shower", 1.0),
    ("isr", 1.0),
    ("kinks", 1.0),
    ("lumi", 0.0),
];

const MODES: [&str; 3] = ["ee", "pp", "custom"];

fn num(v: f64) -> String {
    let s = format!("{v:.6}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() || s == "-0" { "0".into() } else { s.into() }
}

/// The ID of a collision fired with `seed` under the engine's settings now.
pub fn make(e: &Engine, seed: u32) -> String {
    let p = &e.w.p;
    let mode = (p.get("colMode", 0.0).round() as usize).min(2);
    let mut id = format!("{}-{}-{seed}", MODES[mode], num(p.get("colE", 3.0)));
    let extra: Vec<String> = KEYS
        .iter()
        .filter(|(k, d)| {
            // beams only matter for custom beams
            (mode == 2 || !k.starts_with("colA") && !k.starts_with("colB")) && (p.get(k, *d) - d).abs() > 1e-9
        })
        .map(|(k, d)| format!("{k}={}", num(p.get(k, *d))))
        .collect();
    if !extra.is_empty() {
        id += "~";
        id += &extra.join(",");
    }
    id
}

/// An ID read back: (settings to apply, seed).
pub fn parse(id: &str) -> Result<(Vec<(String, f64)>, u32), String> {
    let id = id.trim();
    let (head, tail) = id.split_once('~').unwrap_or((id, ""));
    let parts: Vec<&str> = head.split('-').collect();
    if parts.len() != 3 {
        return Err(format!("not a collision ID: {id:?} (expected mode-energy-seed, e.g. pp-900-3141592653)"));
    }
    let mode = MODES.iter().position(|m| *m == parts[0]).ok_or_else(|| format!("unknown beam mode {:?}", parts[0]))?;
    let en: f64 = parts[1].parse().map_err(|_| format!("bad energy {:?}", parts[1]))?;
    let seed: u32 = parts[2].parse().map_err(|_| format!("bad seed {:?}", parts[2]))?;
    // every key back to its default first, so an ID means the same everywhere
    let mut set: Vec<(String, f64)> = KEYS.iter().map(|(k, d)| (k.to_string(), *d)).collect();
    set.push(("colMode".into(), mode as f64));
    set.push(("colE".into(), en));
    for kv in tail.split(',').filter(|s| !s.is_empty()) {
        let (k, v) = kv.split_once('=').ok_or_else(|| format!("bad setting {kv:?}"))?;
        if !KEYS.iter().any(|(kk, _)| *kk == k) {
            return Err(format!("unknown setting {k:?}"));
        }
        let v: f64 = v.parse().map_err(|_| format!("bad value in {kv:?}"))?;
        set.retain(|(kk, _)| kk != k);
        set.push((k.into(), v));
    }
    Ok((set, seed))
}

impl Engine {
    /// The ID of the last collision fired (only the last one is kept).
    pub fn event_id(&self) -> Option<&str> {
        self.last_event_id.as_deref()
    }

    /// Notes the ID of a collision just fired (col_op and step call this).
    pub(crate) fn note_event(&mut self) {
        if let Some(s) = self.col.event_seed {
            if self.last_event_seed != Some(s) {
                self.last_event_seed = Some(s);
                self.last_event_id = Some(make(self, s));
            }
        }
    }

    /// Fire the collision `id` again: its settings are applied, the box is
    /// emptied (a collision replays exactly only in an empty box) and the
    /// collider fires with its seed.
    pub fn replay(&mut self, id: &str) -> Result<(), String> {
        if self.w.p.get("collider", 0.0) < 0.5 {
            return Err("this scene has no collider (load the collider preset)".into());
        }
        let (set, seed) = parse(id)?;
        for (k, v) in &set {
            self.w.p.set(k, *v);
        }
        self.w.p.set("eventIds", 1.0);
        self.col_op(|col, c| {
            col.pending = None;
            col.pp = None;
            col.cust = None;
            col.flying.clear();
            col.forming.clear();
            while c.s.n > 0 {
                c.remove(c.s.n - 1);
            }
            c.lep.n = 0;
            c.ph.n = 0;
            c.bonds.clear();
            col.replay_seed = Some(seed);
            if col.fire(c) {
                Ok(())
            } else {
                col.replay_seed = None;
                Err("the collider could not fire".to_string())
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_round_trip() {
        let (mut e, _) = Engine::load_with("collider", 3.0, Some(5), &[("colMode", 1.0), ("colE", 900.0), ("ppHard", 1.0), ("ppProc", 5.0)]);
        e.col_op(|col, c| col.fire(c));
        let id = e.event_id().unwrap().to_string();
        assert!(id.starts_with("pp-900-"), "{id}");
        assert!(id.ends_with("~ppHard=1,ppProc=5"), "{id}");
        let (set, seed) = parse(&id).unwrap();
        assert_eq!(Some(seed), e.col.event_seed);
        assert!(set.contains(&("ppProc".to_string(), 5.0)));
        assert!(parse("pp-900").is_err());
        assert!(parse("zz-1-2").is_err());
    }

    /// The same ID replays the same collision, whatever happened before.
    #[test]
    fn replay_is_deterministic() {
        for (mode, en, hard) in [(0.0, 91.1876, 0.0), (1.0, 200.0, 0.0), (0.0, 1.0195, 0.0), (1.0, 200.0, 1.0)] {
        let run = |warm: usize, id: Option<&str>| -> (String, String) {
            let (mut e, _) = Engine::load_with("collider", 3.0, Some(11 + warm as u64), &[("colMode", mode), ("colE", en), ("ppHard", hard), ("ppProc", 5.0 * hard)]);
            let dt = crate::consts::data().sim.dt;
            for _ in 0..warm {
                e.col_op(|col, c| col.fire(c));
                for _ in 0..400 {
                    e.step(dt);
                }
            }
            match id {
                Some(id) => e.replay(id).unwrap(),
                None => {
                    e.col_op(|col, c| {
                        while c.s.n > 0 {
                            c.remove(c.s.n - 1);
                        }
                        c.lep.n = 0;
                        c.ph.n = 0;
                        col.fire(c)
                    });
                }
            }
            for _ in 0..300 {
                e.step(dt);
            }
            let id = e.event_id().unwrap().to_string();
            let mut st: Vec<String> = (0..e.w.n).map(|i| format!("{:.6} {:.6} {}", e.w.q.x[i], e.w.q.vx[i], e.w.q.fl[i])).collect();
            st.push(e.col.events.back().map(|v| v.text.clone()).unwrap_or_default());
            (id, st.join("\n"))
        };
        let (id, a) = run(0, None);
        let (id2, b) = run(2, Some(&id));
        assert_eq!(id, id2);
        assert_eq!(a, b);
        }
    }
}

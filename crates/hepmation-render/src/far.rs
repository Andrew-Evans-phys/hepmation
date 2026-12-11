//! Far zoom: below FAR_PXFM pixels per fm the quark icons, gluon curls and
//! hadron rings are smaller than a pixel, so each hadron and charged lepton
//! is drawn as one ball in the quark-icon look with its name inside
//! (look::ball). Products that leave through the walls keep flying beyond
//! the box as "flyers" (drawing only). Flyers live in 3D world coordinates
//! and are projected through the camera every frame, like everything else.

use crate::gpu::{Blend, Gpu, Image, Layer};
use crate::look::{ball, Rgb};
use std::collections::{HashMap, HashSet};

/// Below this many pixels per fm (extreme zoom-out) the far look takes over.
pub const FAR_PXFM: f64 = 1.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Baryon,
    AntiBaryon,
    Meson,
    /// loose quark (not yet in a hadron), anti flag
    Quark(bool),
    Lepton,
    Neutrino,
    Photon,
}

/// One thing to draw far out.
#[derive(Clone, Debug)]
pub struct Item {
    /// on the stage (view units, 0.1 fm, as projected by the camera)
    pub x: f64,
    pub y: f64,
    /// in the world (units), the image nearest the box center, and its
    /// velocity (units per time unit)
    pub w: [f64; 3],
    pub wv: [f64; 3],
    /// near a wall of the box (where products leave)
    pub edge: bool,
    pub kind: Kind,
    pub col: Rgb,
    /// quark uids (hadrons), empty otherwise
    pub uids: Vec<i64>,
    /// species name shown inside the ball, empty: none
    pub name: String,
}

#[derive(Clone, Debug)]
struct Flyer {
    it: Item,
    /// world position now (unwrapped)
    p: [f64; 3],
}

#[derive(Default)]
pub struct Far {
    prev: Vec<Item>,
    prev_t: f64,
    flyers: Vec<Flyer>,
    names: Vec<(u32, i64, String)>,
    balls: Vec<(Image, i64)>,
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn add3(a: [f64; 3], v: [f64; 3], t: f64) -> [f64; 3] {
    [a[0] + v[0] * t, a[1] + v[1] * t, a[2] + v[2] * t]
}

impl Far {
    /// Ball radius (px) and the name shown inside it.
    fn ball_size(it: &Item, k: f64) -> (f64, String) {
        let (r, nm) = match it.kind {
            Kind::Baryon | Kind::AntiBaryon => (9.0, it.name.clone()),
            Kind::Meson => (8.0, it.name.clone()),
            Kind::Lepton => (7.0, it.name.clone()),
            Kind::Quark(_) => (4.0, String::new()),
            Kind::Neutrino => (3.0, String::new()),
            Kind::Photon => (2.6, String::new()),
        };
        (r * k, nm)
    }

    /// Draw. items as above; s px per view unit; t sim time; vw, vh the stage
    /// in px; proj: a world point (unwrapped) -> view units on the stage, or
    /// None when it is behind the eye.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(&mut self, gpu: &mut Gpu, st: &mut Layer, items: &[Item], s: f64, t: f64, vw: f64, vh: f64,
                proj: &dyn Fn([f64; 3]) -> Option<(f64, f64)>) {
        let k = (vh / 720.0).max(0.6);
        if t < self.prev_t || t - self.prev_t > 200.0 {
            self.flyers.clear();
            self.prev.clear();
        }
        let dt = t - self.prev_t;
        if dt > 0.0 {
            // what vanished at a wall since the last frame keeps flying
            let now: HashSet<i64> = items.iter().flat_map(|i| i.uids.iter().copied()).collect();
            let prev = std::mem::take(&mut self.prev);
            for p in prev {
                if !p.edge {
                    continue;
                }
                let gone = if !p.uids.is_empty() {
                    !p.uids.iter().any(|u| now.contains(u))
                } else {
                    let pred = add3(p.w, p.wv, dt);
                    let sp = dist3(p.wv, [0.0; 3]);
                    let tol = 20.0 + 2.0 * sp * dt;
                    !items.iter().any(|i| {
                        i.kind == p.kind && i.uids.is_empty() && i.col == p.col
                            && (dist3(i.w, pred) < tol || dist3(i.w, p.w) < tol)
                    })
                };
                if gone && p.kind != Kind::Neutrino {
                    self.flyers.push(Flyer { p: add3(p.w, p.wv, dt), it: p });
                }
            }
            for f in self.flyers.iter_mut() {
                f.p = add3(f.p, f.it.wv, dt);
            }
            // drop flyers well off the stage (or behind the eye)
            let m = 300.0;
            self.flyers.retain(|f| match proj(f.p) {
                Some((x, y)) => {
                    let (px, py) = (x * s, y * s);
                    px > -m && px < vw + m && py > -m && py < vh + m
                }
                None => false,
            });
        }
        self.prev = items.to_vec();
        self.prev_t = t;

        let mut all: Vec<(&Item, f64, f64)> = items.iter().map(|i| (i, i.x, i.y)).collect();
        for f in &self.flyers {
            if let Some((x, y)) = proj(f.p) {
                all.push((&f.it, x, y));
            }
        }
        if self.names.len() > 600 {
            self.names.clear();
            self.balls.clear();
        }
        let mut imgs: Vec<Image> = vec![];
        let mut idx: HashMap<usize, usize> = HashMap::new();
        let (mut ki, mut xs, mut ys) = (vec![], vec![], vec![]);
        for (it, x, y) in all {
            let (px, py) = (x * s, y * s);
            if px < -20.0 || px > vw + 20.0 || py < -20.0 || py > vh + 20.0 {
                continue;
            }
            let ck = ((it.col[0] as u32) << 16) | ((it.col[1] as u32) << 8) | it.col[2] as u32;
            let (rb, nm) = Self::ball_size(it, k);
            let nk = (ck, (rb * 8.0).round() as i64, nm);
            let pos = match self.names.iter().position(|n| *n == nk) {
                Some(p) => p,
                None => {
                    self.balls.push(ball(it.col, rb, &nk.2));
                    self.names.push(nk);
                    self.names.len() - 1
                }
            };
            let half = self.balls[pos].1 as f32;
            let j = *idx.entry(pos).or_insert_with(|| {
                imgs.push(self.balls[pos].0.clone());
                imgs.len() - 1
            });
            ki.push(j);
            xs.push(px as f32 - half);
            ys.push(py as f32 - half);
        }
        if !ki.is_empty() {
            let refs: Vec<&Image> = imgs.iter().collect();
            st.sprites(gpu, &refs, &ki, &xs, &ys, Blend::Alpha, &[1.0]);
        }
    }
}

//! Far zoom: below FAR_PXFM pixels per fm the quark icons, gluon curls and
//! hadron rings are smaller than a pixel, so each hadron is drawn as one
//! "badge" in the baryon look (bright core, soft halo, thin rim) with a floor
//! on its size in pixels, colored by species. Products that leave through
//! the walls keep flying beyond the box as "flyers" (drawing only).
//! Optional: speed trails, curling in a pretend magnetic field outside the
//! box, and a cartoon detector (rings, calorimeter splashes).

use crate::gpu::{Blend, Gpu, Image, Layer};
use crate::look::*;
use crate::look::ball;
use std::collections::{HashMap, HashSet};

/// Below this many pixels per fm the far look takes over.
pub const FAR_PXFM: f64 = 3.0;
/// Speed of light in sim units (0.1 fm) per time unit.
const C: f64 = 4.0;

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

/// One thing to draw far out (view units, 0.1 fm; velocity per time unit).
#[derive(Clone, Debug)]
pub struct Item {
    pub x: f64,
    pub y: f64,
    /// depth in the box (0..D)
    pub z: f64,
    pub vx: f64,
    pub vy: f64,
    pub vz: f64,
    pub kind: Kind,
    pub col: Rgb,
    /// 3 x electric charge
    pub q3: i32,
    /// mass in GeV (for the pretend field)
    pub m: f64,
    /// quark uids (hadrons), empty otherwise
    pub uids: Vec<i64>,
    /// label (species name), empty: none
    pub name: String,
}

/// A label to draw (px, left/top), as Text items for the stage.
pub struct Label {
    pub x: f64,
    pub y: f64,
    pub text: String,
    pub col: Rgb,
    pub size: f64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Style {
    pub trails: bool,
    pub curl: bool,
    pub detector: bool,
    /// species labels beside the badges
    pub labels: bool,
    /// quark-icon balls with the name inside (Andrew's pick)
    pub balls: bool,
}

#[derive(Clone, Debug)]
struct Flyer {
    it: Item,
    /// position, velocity (view units) now
    p: (f64, f64),
    v: (f64, f64),
    /// past positions for the trail
    hist: Vec<(f64, f64)>,
    /// stopped in the calorimeter at time
    stop: Option<f64>,
    /// radius it stops at (detector), units
    r_stop: f64,
    out: bool,
}

#[derive(Default)]
pub struct Far {
    imgs: HashMap<(u32, i64, u8), Image>,
    prev: Vec<Item>,
    prev_t: f64,
    flyers: Vec<Flyer>,
    seed: u64,
    names: Vec<(u32, i64, String)>,
    balls: Vec<(Image, i64)>,
}

fn mixw(c: Rgb, a: f32) -> Rgb {
    [c[0] + (255.0 - c[0]) * a, c[1] + (255.0 - c[1]) * a, c[2] + (255.0 - c[2]) * a]
}

fn smooth(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Far {
    fn rnd(&mut self) -> f64 {
        self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.seed >> 11) as f64) / ((1u64 << 53) as f64)
    }

    /// Badge sprite: core radius r px. style 0 baryon (solid rim), 1 meson
    /// (dashed rim), 2 antibaryon (dark core, solid rim), 3 dot (lepton /
    /// loose quark: core + halo only).
    fn badge(&mut self, col: Rgb, r: f64, style: u8) -> (Image, f32) {
        let ck = ((col[0] as u32) << 16) | ((col[1] as u32) << 8) | col[2] as u32;
        let key = (ck, (r * 8.0).round() as i64, style);
        let half = (3.2 * r).ceil() + 2.0;
        if let Some(i) = self.imgs.get(&key) {
            return (i.clone(), half as f32);
        }
        let n = (2.0 * half) as u32;
        let mut px = vec![0u8; (n * n * 4) as usize];
        let ss = 4;
        let core_c = match style {
            2 => [col[0] * 0.25, col[1] * 0.25, col[2] * 0.25],
            1 => mixw(col, 0.35),
            _ => mixw(col, 0.75),
        };
        // mesons: dashed rim only once it is big enough to read
        let dashed = style == 1 && r >= 4.0;
        for j in 0..n {
            for i in 0..n {
                let (mut acc, mut aa) = ([0.0f64; 3], 0.0f64);
                for sj in 0..ss {
                    for si in 0..ss {
                        let x = i as f64 + (si as f64 + 0.5) / ss as f64 - half;
                        let y = j as f64 + (sj as f64 + 0.5) / ss as f64 - half;
                        let d = (x * x + y * y).sqrt();
                        // back to front: halo, body, rim, core (straight alpha "over")
                        let mut c = [0.0f64; 3];
                        let mut a = 0.0f64;
                        let mut over = |cc: Rgb, al: f64| {
                            let al = al.clamp(0.0, 1.0);
                            for k in 0..3 {
                                c[k] = cc[k] as f64 * al + c[k] * (1.0 - al);
                            }
                            a = al + a * (1.0 - al);
                        };
                        let hr = 3.2 * r;
                        if d < hr {
                            over(col, 0.42 * (1.0 - d / hr).powi(2));
                        }
                        if style != 3 {
                            if d < r {
                                over(col, 0.55);
                            }
                            let rim_w = (0.22 * r).clamp(0.7, 1.6);
                            if (d - r).abs() < rim_w {
                                let ang = y.atan2(x);
                                let on = !dashed || ((ang / std::f64::consts::PI * 6.0).rem_euclid(2.0) < 1.2);
                                if on {
                                    over(mixw(col, 0.35), 1.0);
                                }
                            }
                            let cr = if style == 1 { 0.62 } else { 0.5 };
                            if d < cr * r {
                                over(core_c, 1.0);
                            }
                        } else if d < r {
                            over(mixw(col, 0.6), 1.0 - smooth(0.6 * r, r, d));
                        }
                        if a > 0.0 {
                            for k in 0..3 {
                                acc[k] += c[k];
                            }
                        }
                        aa += a;
                    }
                }
                let ns = (ss * ss) as f64;
                let o = ((j * n + i) * 4) as usize;
                let al = aa / ns;
                if al > 0.0 {
                    for k in 0..3 {
                        px[o + k] = (acc[k] / ns / al).clamp(0.0, 255.0) as u8;
                    }
                    px[o + 3] = (al * 255.0).round() as u8;
                }
            }
        }
        let img = Image::new(n, n, px);
        self.imgs.insert(key, img.clone());
        (img, half as f32)
    }

    fn radius(&self, it: &Item, k: f64) -> f64 {
        k * match it.kind {
            Kind::Baryon | Kind::AntiBaryon => 7.0,
            Kind::Meson => 5.4,
            Kind::Quark(_) => 2.2,
            Kind::Lepton => 3.6,
            Kind::Neutrino => 2.2,
            Kind::Photon => 2.6,
        }
    }

    /// Ball radius (px) and the name shown inside it.
    fn ball_size(&self, it: &Item, k: f64) -> (f64, String) {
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

    fn style_of(it: &Item) -> u8 {
        match it.kind {
            Kind::Baryon => 0,
            Kind::Meson => 1,
            Kind::AntiBaryon => 2,
            _ => 3,
        }
    }

    /// Draw. items in view units; s px per unit; t sim time; bx the box
    /// in view units [x0, y0, x1, y1]; d its depth; vw, vh the stage in px.
    #[allow(clippy::too_many_arguments)]
    pub fn draw(&mut self, gpu: &mut Gpu, st: &mut Layer, add: &mut Layer, items: &[Item], s: f64, t: f64, bx: [f64; 4],
                d: f64, vw: f64, vh: f64, sty: Style) -> Vec<Label> {
        let k = (vh / 720.0).max(0.6);
        let (cx, cy) = (0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3]));
        let half_diag = 0.5 * ((bx[2] - bx[0]).hypot(bx[3] - bx[1]));
        // detector radii (units): tracker edge, calorimeter, muon
        let (r_trk, r_cal0, r_cal1, r_mu) = (half_diag * 1.08, half_diag * 1.9, half_diag * 2.6, half_diag * 3.3);
        // ---- flyers: what vanished at the walls since the last frame
        if t < self.prev_t || t - self.prev_t > 200.0 {
            self.flyers.clear();
            self.prev.clear();
        }
        let dt = t - self.prev_t;
        if dt > 0.0 {
            let now: HashSet<i64> = items.iter().flat_map(|i| i.uids.iter().copied()).collect();
            let margin = 45.0;
            let near_wall = |x: f64, y: f64, z: f64| {
                x - bx[0] < margin || bx[2] - x < margin || y - bx[1] < margin || bx[3] - y < margin
                    || (d > 0.0 && (z - 0.5 * d).abs() > 0.5 * d - 25.0)
            };
            let prev = std::mem::take(&mut self.prev);
            for p in prev {
                if std::env::var("FAR_DEBUG").is_ok() && !p.uids.is_empty() && !p.uids.iter().any(|u| now.contains(u)) {
                    eprintln!("gone {:?} x {:.0} y {:.0} z {:.0} near {}", p.kind, p.x - bx[0], p.y - bx[1], p.z, near_wall(p.x, p.y, p.z));
                }
                if !near_wall(p.x, p.y, p.z) {
                    continue;
                }
                let gone = if !p.uids.is_empty() {
                    !p.uids.iter().any(|u| now.contains(u))
                } else {
                    let (px, py) = (p.x + p.vx * dt, p.y + p.vy * dt);
                    let tol = 20.0 + 2.0 * p.vx.hypot(p.vy) * dt;
                    !items.iter().any(|i| {
                        i.kind == p.kind && i.uids.is_empty() && i.col == p.col
                            && ((i.x - px).hypot(i.y - py) < tol || (i.x - p.x).hypot(i.y - p.y) < tol)
                    })
                };
                if gone {
                    let cal = matches!(p.kind, Kind::Photon) || (matches!(p.kind, Kind::Lepton) && p.m < 0.01);
                    let r_stop = match p.kind {
                        Kind::Neutrino => f64::INFINITY,
                        Kind::Lepton if p.m > 0.01 => f64::INFINITY,
                        _ if cal => r_cal0 + 0.15 * (r_cal1 - r_cal0) * self.rnd(),
                        _ => r_cal0 + (0.25 + 0.6 * self.rnd()) * (r_cal1 - r_cal0),
                    };
                    let (x, y) = (p.x + p.vx * dt, p.y + p.vy * dt);
                    self.flyers.push(Flyer { p: (x, y), v: (p.vx, p.vy), hist: vec![(p.x, p.y), (x, y)], stop: None, r_stop,
                                             out: false, it: p });
                }
            }
            // move flyers (curl in the pretend field outside the box)
            let nsub = 8;
            let h = dt / nsub as f64;
            for f in self.flyers.iter_mut() {
                if f.stop.is_some() || f.out {
                    continue;
                }
                for _ in 0..nsub {
                    let (vx, vy) = f.v;
                    if sty.curl && f.it.q3 != 0 {
                        // r = p / (q B): p = gamma beta m (GeV), r in units
                        let vz = f.it.vz;
                        let b = ((vx * vx + vy * vy + vz * vz).sqrt() / C).min(0.995);
                        let g = 1.0 / (1.0 - b * b).sqrt();
                        let pt = g * f.it.m * (vx.hypot(vy) / C);
                        let r = (pt * 900.0 / (f.it.q3.abs() as f64 / 3.0)).max(20.0);
                        let om = vx.hypot(vy) / r * f.it.q3.signum() as f64;
                        let a = om * h;
                        let (ca, sa) = (a.cos(), a.sin());
                        f.v = (vx * ca - vy * sa, vx * sa + vy * ca);
                    }
                    f.p = (f.p.0 + f.v.0 * h, f.p.1 + f.v.1 * h);
                    let r = (f.p.0 - cx).hypot(f.p.1 - cy);
                    if sty.detector && r >= f.r_stop {
                        f.stop = Some(t);
                        break;
                    }
                }
                f.hist.push(f.p);
                if f.hist.len() > 400 {
                    f.hist.remove(0);
                }
                let (px, py) = (f.p.0 * s, f.p.1 * s);
                let m = 200.0;
                if px < -m || px > vw + m || py < -m || py > vh + m {
                    f.out = true;
                }
            }
            self.flyers.retain(|f| !f.out && f.stop.map(|t0| t - t0 < 60.0).unwrap_or(true));
        }
        self.prev = items.to_vec();
        self.prev_t = t;

        // ---- detector
        if sty.detector {
            let (pcx, pcy) = ((cx * s) as f32, (cy * s) as f32);
            let ring = |add: &mut Layer, r: f64, col: Rgb, w: f32| {
                add.rings(&[pcx], &[pcy], &[(r * s) as f32], &[col], w, 0.0, false);
            };
            ring(add, r_trk, [38.0, 44.0, 70.0], 1.0);
            // calorimeter: a band of faint spokes between two rings
            ring(add, r_cal0, [60.0, 58.0, 96.0], 1.0);
            ring(add, r_cal1, [60.0, 58.0, 96.0], 1.0);
            let nsp = 72;
            let (mut a0, mut b0, mut a1, mut b1) = (vec![], vec![], vec![], vec![]);
            for i in 0..nsp {
                let a = i as f64 / nsp as f64 * std::f64::consts::TAU;
                let (ca, sa) = (a.cos(), a.sin());
                a0.push(((cx + r_cal0 * ca) * s) as f32);
                b0.push(((cy + r_cal0 * sa) * s) as f32);
                a1.push(((cx + r_cal1 * ca) * s) as f32);
                b1.push(((cy + r_cal1 * sa) * s) as f32);
            }
            add.segments(&a0, &b0, &a1, &b1, &[[30.0, 30.0, 52.0]], &[1.0]);
            ring(add, r_mu, [44.0, 40.0, 64.0], 2.0);
            // the box as the inner tracker volume
            let r = [(bx[0] * s) as f32, (bx[1] * s) as f32, ((bx[2] - bx[0]) * s) as f32, ((bx[3] - bx[1]) * s) as f32];
            add.rect([34.0, 40.0, 66.0, 255.0], r, 1.0);
        }

        // ---- trails (glow layer)
        let (mut x0, mut y0, mut x1, mut y1, mut cs) = (vec![], vec![], vec![], vec![], vec![]);
        let mut seg = |x0: &mut Vec<f32>, a: (f64, f64), b: (f64, f64), col: Rgb, al: f64| {
            x0.push((a.0 * s) as f32);
            y0.push((a.1 * s) as f32);
            x1.push((b.0 * s) as f32);
            y1.push((b.1 * s) as f32);
            cs.push(scaled(col, al));
        };
        if sty.trails {
            for it in items {
                let sp = it.vx.hypot(it.vy);
                if sp * s < 1e-3 || matches!(it.kind, Kind::Quark(_)) {
                    continue;
                }
                // streak: 28 px at light speed
                let lpx = 28.0 * k * (sp / C).min(1.0);
                let l = lpx / s;
                let (ux, uy) = (it.vx / sp, it.vy / sp);
                let nseg = 6;
                for j in 0..nseg {
                    let (f0, f1) = (j as f64 / nseg as f64, (j + 1) as f64 / nseg as f64);
                    seg(&mut x0, (it.x - ux * l * f0, it.y - uy * l * f0), (it.x - ux * l * f1, it.y - uy * l * f1), it.col,
                        0.55 * (1.0 - f0).powi(2));
                }
            }
        }
        for f in &self.flyers {
            let fade = f.stop.map(|t0| (1.0 - (t - t0) / 60.0).max(0.0)).unwrap_or(1.0);
            let hist_px = if sty.trails || sty.curl { 70.0 * k } else { 0.0 };
            if hist_px > 0.0 {
                // walk back along the history up to hist_px pixels (whole path if curling)
                let lim = if sty.curl { 1e9 } else { hist_px };
                let mut acc = 0.0;
                let hl = f.hist.len();
                for j in (1..hl).rev() {
                    let (a, b) = (f.hist[j], f.hist[j - 1]);
                    let d = (a.0 - b.0).hypot(a.1 - b.1) * s;
                    let fr = if sty.curl { 0.35 } else { 0.55 * (1.0 - acc / lim).max(0.0).powi(2) };
                    seg(&mut x0, a, b, f.it.col, fr * fade);
                    acc += d;
                    if acc > lim {
                        break;
                    }
                }
            }
        }
        if !x0.is_empty() {
            let w = (1.6 * k).round().max(1.0) as f32;
            add.segments(&x0, &y0, &x1, &y1, &cs, &[w]);
        }
        // calorimeter splashes
        if sty.detector {
            let (mut hx, mut hy, mut r0, mut r1, mut hc) = (vec![], vec![], vec![], vec![], vec![]);
            for f in &self.flyers {
                if let Some(t0) = f.stop {
                    let a = (t - t0) / 60.0;
                    let rr = (5.0 + 10.0 * a) * k;
                    hx.push((f.p.0 * s) as f32);
                    hy.push((f.p.1 * s) as f32);
                    r0.push((0.2 * rr) as f32);
                    r1.push(rr as f32);
                    let c = mixw(f.it.col, 0.3);
                    hc.push([c[0], c[1], c[2], (0.9 * (1.0 - a).powi(2)) as f32]);
                }
            }
            if !hx.is_empty() {
                st.halos_each(&hx, &hy, &r0, &r1, &hc);
            }
        }
        st.add_layer(gpu, add);

        // ---- badges (stage, alpha)
        let mut imgs: Vec<Image> = vec![];
        let mut idx: HashMap<(u32, i64, u8), usize> = HashMap::new();
        let (mut ki, mut xs, mut ys) = (vec![], vec![], vec![]);
        let mut all: Vec<(Item, f64, f64)> = items.iter().map(|i| (i.clone(), i.x, i.y)).collect();
        all.extend(self.flyers.iter().filter(|f| f.stop.is_none()).map(|f| (f.it.clone(), f.p.0, f.p.1)));
        let mut labels = Vec::new();
        // greedy placement: rarer kinds first, skip labels that would overlap
        let mut taken: Vec<[f64; 4]> = Vec::new();
        let fs = (15.0 * k).round();
        let mut order: Vec<usize> = (0..all.len()).collect();
        let rank = |it: &Item| match it.kind {
            Kind::Baryon | Kind::AntiBaryon => 0,
            Kind::Lepton => 1,
            Kind::Meson if !it.name.starts_with('π') => 2,
            Kind::Meson => 3,
            _ => 4,
        };
        order.sort_by_key(|&i| rank(&all[i].0));
        if sty.labels {
            // badges are obstacles too
            for (it, x, y) in &all {
                let (px, py, r) = (x * s, y * s, 0.9 * self.radius(it, k));
                taken.push([px - r, py - r, px + r, py + r]);
            }
            for &i in &order {
                let (it, x, y) = &all[i];
                if it.name.is_empty() {
                    continue;
                }
                let (px, py) = (x * s, y * s);
                if px < 0.0 || px > vw || py < 0.0 || py > vh {
                    continue;
                }
                let r = self.radius(it, k);
                let tw = 0.6 * fs * it.name.chars().filter(|c| !('\u{300}'..='\u{36f}').contains(c)).count() as f64 + 2.0;
                let g = 0.75 * r + 1.0;
                // right-up, right-down, left-up, left-down
                let spots = [[px + g, py - g - fs], [px + g, py + g - 0.3 * fs], [px - g - tw, py - g - fs], [px - g - tw, py + g - 0.3 * fs]];
                let Some(bb) = spots.iter().map(|p| [p[0], p[1], p[0] + tw, p[1] + fs])
                    .find(|bb| !taken.iter().any(|t| bb[0] < t[2] && bb[2] > t[0] && bb[1] < t[3] && bb[3] > t[1])) else { continue };
                taken.push(bb);
                labels.push(Label { x: bb[0] + 1.0, y: bb[1] + 1.0, text: it.name.clone(), col: [0.0; 3], size: fs });
                labels.push(Label { x: bb[0], y: bb[1], text: it.name.clone(), col: mixw(it.col, 0.35), size: fs });
            }
        }
        for (it, x, y) in &all {
            let (px, py) = (x * s, y * s);
            if px < -20.0 || px > vw + 20.0 || py < -20.0 || py > vh + 20.0 {
                continue;
            }
            let r = self.radius(it, k);
            let st_ = Self::style_of(it);
            let ck = ((it.col[0] as u32) << 16) | ((it.col[1] as u32) << 8) | it.col[2] as u32;
            let (img, half, key) = if sty.balls {
                let (rb, nm) = self.ball_size(it, k);
                let nk = (ck, (rb * 8.0).round() as i64, nm.clone());
                if self.names.len() > 600 {
                    self.names.clear();
                    self.balls.clear();
                }
                let pos = match self.names.iter().position(|n| *n == nk) {
                    Some(p) => p,
                    None => {
                        self.names.push(nk);
                        self.balls.push(ball(it.col, rb, &nm));
                        self.names.len() - 1
                    }
                };
                let (img, h) = self.balls[pos].clone();
                (img, h as f32, (pos as u32, -1, 255))
            } else {
                let key = (ck, (r * 8.0).round() as i64, st_);
                let (img, half) = self.badge(it.col, r, st_);
                (img, half, key)
            };
            let j = *idx.entry(key).or_insert_with(|| {
                imgs.push(img);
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
        labels
    }
}

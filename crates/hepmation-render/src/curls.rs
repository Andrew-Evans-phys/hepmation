//! Feynman gluon curls and plane-wave propagators (app.py gluon_curls,
//! curl_backing, plane_waves, draw_waves), GPU branches.

use crate::gpu::Layer;
use crate::look::Rgb;
use std::f64::consts::PI;

pub const FLOW_LAM: f64 = 2.2;
pub const FLOW_DIM: f64 = 0.6;
pub const FLOW_SPEED: f64 = 1.0;

/// Python's round() to an int (half to even)
pub fn pyround(x: f64) -> i64 {
    x.round_ties_even() as i64
}

fn pmod1(x: f64) -> f64 {
    let r = x % 1.0;
    if r < 0.0 { r + 1.0 } else { r }
}

/// Optional arguments of gluon_curls.
pub struct CurlOpts<'a> {
    pub lean: f64,
    pub ends: bool,
    pub size: f64,
    pub flow: bool,
    pub on1: Option<&'a [bool]>,
    pub on2: Option<&'a [bool]>,
    pub base: Option<f64>,
    pub d1: Option<&'a [f64]>,
    pub d2: Option<&'a [f64]>,
    pub duty: f64,
    /// (a1, a2, ad1, ad2)
    pub alt: Option<(&'a [Rgb], &'a [Rgb], &'a [f64], &'a [f64])>,
    pub alt_lo: Option<&'a [bool]>,
    pub alt_hi: Option<&'a [bool]>,
    pub bow: Option<&'a [f64]>,
    pub taper: f64,
}

impl Default for CurlOpts<'_> {
    fn default() -> Self {
        CurlOpts { lean: 0.0, ends: false, size: 1.0, flow: false, on1: None, on2: None, base: None, d1: None,
                   d2: None, duty: 0.42, alt: None, alt_lo: None, alt_hi: None, bow: None, taper: 0.25 }
    }
}

/// Where a curl goes besides the additive layer.
pub enum CurlTo<'a> {
    Add(&'a mut Layer),
    /// a dark band under it on `under`, then the curl on the add layer
    Band(&'a mut Layer, &'a mut Layer),
    /// solid colors drawn over the stage (no add layer)
    Solid(&'a mut Layer),
}

/// App.gluon_curls (screen px). `ls` is the app's line scale, `t` the sim time.
#[allow(clippy::too_many_arguments)]
pub fn gluon_curls(to: CurlTo, ls_app: f64, t: f64, x0: &[f64], y0: &[f64], ex: &[f64], ey: &[f64], c1: &[Rgb],
                   c2: &[Rgb], lt: &[f64], o: &CurlOpts) {
    let n = x0.len();
    if n == 0 {
        return;
    }
    let ll: Vec<f64> = (0..n).map(|i| ex[i].hypot(ey[i]).max(1e-9)).collect();
    let ls = ls_app.max(1.0);
    let (r0, pitch0) = (1.4 * o.size * ls, 3.6 * o.size * ls);
    let w0 = pyround(0.5 * o.size * ls_app).max(1) as f64;
    let sh: Vec<f64> = ll.iter().map(|l| (l / (5.0 * pitch0)).min(1.0)).collect();
    let rr: Vec<f64> = sh.iter().map(|s| r0 * s).collect();
    let pitch: Vec<f64> = sh.iter().map(|s| pitch0 * s).collect();
    let shmax = sh.iter().cloned().fold(f64::MIN, f64::max);
    let w = pyround(w0 * shmax.max(0.5)).max(1) as f64;
    let m = (0..n).map(|i| ((ll[i] / pitch[i] * 24.0) as i64).max(16)).max().unwrap() as usize;
    let u: Vec<f64> = (0..m).map(|j| if m == 1 { 0.0 } else { j as f64 / (m - 1) as f64 }).collect();
    let env: Vec<f64> = u.iter().map(|&uu| {
        let mut e = ((1.0 - uu) / o.taper).clamp(0.0, 1.0);
        if o.ends {
            e = e.min((uu / o.taper).clamp(0.0, 1.0));
        }
        0.5 - 0.5 * (PI * e).cos()
    }).collect();
    let ph = if o.flow { 0.0 } else { 2.0 * t };
    let mut xs = vec![0.0; n * m];
    let mut ys = vec![0.0; n * m];
    let mut first = vec![false; n * m];
    for i in 0..n {
        let (ux, uy) = (ex[i] / ll[i], ey[i] / ll[i]);
        for j in 0..m {
            let x = u[j] * ll[i];
            let th = 2.0 * PI * x / pitch[i] - ph;
            let r = rr[i] * env[j];
            let al = x - r * th.sin();
            let mut sd = r * (1.0 - th.cos()) - r;
            if let Some(b) = o.bow {
                sd += b[i] * ll[i] * (PI * u[j]).sin();
            }
            xs[i * m + j] = x0[i] + ux * al - uy * sd;
            ys[i * m + j] = y0[i] + uy * al + ux * sd;
            let cyc = (th + ph) / (2.0 * PI) + 0.5;
            first[i * m + j] = if o.lean > 0.0 {
                cyc - cyc.floor() < 0.5 + o.lean * (1.0 - env[j])
            } else {
                (cyc.floor() as i64).rem_euclid(2) == 0
            };
        }
    }
    // colors per segment
    let ns = m - 1;
    let mut col = vec![[0.0f64; 3]; n * ns];
    for i in 0..n {
        let tt = t;
        let lam = FLOW_LAM * pitch[i];
        let v = 1.4 * pitch[i] * FLOW_SPEED;
        for j in 0..ns {
            let f = first[i * m + j];
            let a = if f { c1[i] } else { c2[i] };
            let mut c = [a[0] as f64, a[1] as f64, a[2] as f64];
            if o.flow {
                let xm = 0.5 * (u[j + 1] + u[j]) * ll[i];
                let um = 0.5 * (u[j + 1] + u[j]);
                let (mut cc1, mut cc2) = (c1[i], c2[i]);
                let mut dd1 = o.d1.map_or(1.0, |d| d[i]);
                let mut dd2 = o.d2.map_or(-1.0, |d| d[i]);
                if let Some((a1, a2, ad1, ad2)) = o.alt {
                    let lo = o.alt_lo.is_some_and(|v| v[i]);
                    let hi = o.alt_hi.is_some_and(|v| v[i]);
                    if (um < 0.5 && lo) || (um >= 0.5 && hi) {
                        cc1 = a1[i];
                        cc2 = a2[i];
                        dd1 = ad1[i];
                        dd2 = ad2[i];
                    }
                }
                let f1 = pmod1((dd1 * xm - v * tt) / lam);
                let f2 = pmod1((dd2 * xm - v * tt) / lam + 0.5);
                let k1 = [cc1[0] as f64, cc1[1] as f64, cc1[2] as f64];
                let k2 = [cc2[0] as f64, cc2[1] as f64, cc2[2] as f64];
                if o.duty >= 0.5 {
                    let b1 = FLOW_DIM + (1.0 - FLOW_DIM) * (0.5 + 0.5 * (2.0 * PI * f1).cos());
                    let b2 = FLOW_DIM + (1.0 - FLOW_DIM) * (0.5 + 0.5 * (2.0 * PI * f2).cos());
                    c = if f { k1.map(|q| q * b1) } else { k2.map(|q| q * b2) };
                } else {
                    let mut p1 = f1 < o.duty;
                    let mut p2 = f2 < o.duty;
                    if let Some(on) = o.on1 {
                        p1 &= on[i];
                    }
                    if let Some(on) = o.on2 {
                        p2 &= on[i];
                    }
                    let bf = o.base.unwrap_or(0.28);
                    let bb = [bf * 0.5 * (k1[0] + k2[0]), bf * 0.5 * (k1[1] + k2[1]), bf * 0.5 * (k1[2] + k2[2])];
                    c = if p1 { k1 } else { bb };
                    if p2 {
                        c = if p1 { [0.5 * (k1[0] + k2[0]), 0.5 * (k1[1] + k2[1]), 0.5 * (k1[2] + k2[2])] } else { k2 };
                    }
                }
            }
            col[i * ns + j] = c.map(|q| q * lt[i]);
        }
    }
    let seg = |xs: &[f64], ys: &[f64]| {
        let mut a = (Vec::with_capacity(n * ns), Vec::with_capacity(n * ns), Vec::with_capacity(n * ns),
                     Vec::with_capacity(n * ns));
        for i in 0..n {
            for j in 0..ns {
                a.0.push(xs[i * m + j] as f32);
                a.1.push(ys[i * m + j] as f32);
                a.2.push(xs[i * m + j + 1] as f32);
                a.3.push(ys[i * m + j + 1] as f32);
            }
        }
        a
    };
    let (sx0, sy0, sx1, sy1) = seg(&xs, &ys);
    let backing = |layer: &mut Layer, colr: Option<&[[f64; 3]]>| {
        let wu = if colr.is_none() { w + 2.0 * pyround(0.5 * w).max(1) as f64 } else { w };
        let mut cs = Vec::with_capacity(n * ns);
        for i in 0..n {
            let a = (if colr.is_none() { 220.0 } else { 255.0 }) * lt[i].clamp(0.0, 1.0);
            for j in 0..ns {
                let c = colr.map_or([0.0; 3], |c| c[i * ns + j].map(|q| q.clamp(0.0, 255.0)));
                cs.push([c[0] as f32, c[1] as f32, c[2] as f32, a as f32]);
            }
        }
        layer.segments4(&sx0, &sy0, &sx1, &sy1, &cs, wu as f32);
    };
    let add = match to {
        CurlTo::Add(a) => a,
        CurlTo::Band(under, a) => {
            backing(under, None);
            a
        }
        CurlTo::Solid(st) => {
            let cs: Vec<[f64; 3]> = (0..n * ns).map(|q| {
                let l = lt[q / ns].max(1e-6);
                col[q].map(|v| v / l)
            }).collect();
            backing(st, Some(&cs));
            return;
        }
    };
    let cf: Vec<[f32; 3]> = col.iter().map(|c| c.map(|v| v.floor() as f32)).collect();
    add.segments(&sx0, &sy0, &sx1, &sy1, &cf, &[w as f32]);
    if w >= 3.0 && m > 2 {
        let (mut rx, mut ry, mut rc) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..n {
            for j in 1..m - 1 {
                rx.push(xs[i * m + j] as f32);
                ry.push(ys[i * m + j] as f32);
                rc.push(cf[i * ns + j]);
            }
        }
        add.rings(&rx, &ry, &vec![(0.5 * w) as f32; rx.len()], &rc, 0.0, 0.0, false);
    }
}

/// App.plane_waves: k points per curve; returns X, Y (n x k, world), near
/// (n x k) and the taper tp (k).
#[allow(clippy::too_many_arguments)]
pub fn plane_waves(cx: &[f64], cy: &[f64], n3: &[[f64; 3]], l: &[f64], lam: &[f64], amp: &[f64], phase: f64,
                   saw: Option<&[f64]>, k: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = cx.len();
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let u: Vec<f64> = (0..k).map(|j| -1.0 + 2.0 * j as f64 / (k - 1) as f64).collect();
    let tp: Vec<f64> = u.iter().map(|uu| {
        let ta = ((1.0 - uu.abs()) / 0.3).clamp(0.0, 1.0);
        0.5 - 0.5 * (PI * ta).cos()
    }).collect();
    let (mut xx, mut yy, mut near) = (vec![0.0; n * k], vec![0.0; n * k], vec![0.0; n * k]);
    for i in 0..n {
        let d = n3[i];
        let rf = if d[2].abs() > 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] };
        let mut e1 = cross(d, rf);
        let nn = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt() + 1e-12;
        e1 = e1.map(|v| v / nn);
        let e2 = cross(d, e1);
        let e = [0.8 * e1[0] + 0.6 * e2[0], 0.8 * e1[1] + 0.6 * e2[1], 0.8 * e1[2] + 0.6 * e2[2]];
        for j in 0..k {
            let x = (l[i] / lam[i]) * u[j] - phase;
            let mut w = (2.0 * PI * x).sin();
            if let Some(sw) = saw {
                if sw[i] != 0.0 {
                    let f = pmod1(if sw[i] < 0.0 { -x } else { x });
                    w = if f < 0.82 { -1.0 + 2.0 * f / 0.82 } else { 1.0 - 2.0 * (f - 0.82) / 0.18 };
                }
            }
            w = w * tp[j] * amp[i];
            let along = u[j] * l[i];
            xx[i * k + j] = cx[i] + d[0] * along + e[0] * w;
            yy[i * k + j] = cy[i] + d[1] * along + e[1] * w;
            let z = d[2] * along + e[2] * w;
            near[i * k + j] = 0.5 + 0.5 * (0.75 * (e[2] * w) / (amp[i] + 1e-9) + 0.6 * z / (l[i] + 1e-9)).clamp(-1.0, 1.0);
        }
    }
    (xx, yy, near, tp)
}

/// App.draw_waves (GPU): X, Y screen px (n x k); col one color or one per curve.
#[allow(clippy::too_many_arguments)]
pub fn draw_waves(layer: &mut Layer, x: &[f64], y: &[f64], near: &[f64], tp: &[f64], col: &[Rgb], lt: &[f64],
                  width: &[f64]) {
    let k = tp.len();
    let n = if k == 0 { 0 } else { x.len() / k };
    let (mut a0, mut b0, mut a1, mut b1, mut cs, mut ws) = (vec![], vec![], vec![], vec![], vec![], vec![]);
    for i in 0..n {
        let c = if col.len() == 1 { col[0] } else { col[i] };
        let a = |j: usize| lt[i] * (0.45 + 0.55 * near[i * k + j]) * (0.25 + 0.75 * tp[j]);
        for j in 0..k - 1 {
            let am = 0.5 * (a(j + 1) + a(j));
            a0.push(x[i * k + j] as f32);
            b0.push(y[i * k + j] as f32);
            a1.push(x[i * k + j + 1] as f32);
            b1.push(y[i * k + j + 1] as f32);
            cs.push([(c[0] as f64 * am).floor() as f32, (c[1] as f64 * am).floor() as f32, (c[2] as f64 * am).floor() as f32]);
            ws.push(width[i] as f32);
        }
    }
    if !a0.is_empty() {
        layer.segments(&a0, &b0, &a1, &b1, &cs, &ws);
    }
}

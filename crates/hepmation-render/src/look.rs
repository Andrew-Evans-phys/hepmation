//! The one look (app.py): palette, depth cue and the sprite images (quark
//! icons, lepton dots, electron-cloud blobs, ghost fermions), rasterized on
//! the CPU the way the pygame app makes them and cached by key.

use crate::gpu::Image;
use ab_glyph::{Font, FontRef, PxScale, ScaleFont};
use std::collections::HashMap;
use std::sync::OnceLock;

pub type Rgb = [f32; 3];

pub const fn hexc(h: u32) -> Rgb {
    [((h >> 16) & 255) as f32, ((h >> 8) & 255) as f32, (h & 255) as f32]
}

pub const COL: [Rgb; 3] = [hexc(0xff4d5e), hexc(0x3ddc84), hexc(0x4d8dff)];
pub const ACOL: [Rgb; 3] = [hexc(0x3ee8ff), hexc(0xff5ce1), hexc(0xffd23f)];
pub const PROTON: Rgb = [255.0, 255.0, 255.0];
pub const NEUTRON: Rgb = hexc(0x8fa6d8);
pub const DELTA: Rgb = hexc(0xff8fd0);
pub const PI_COL: [Rgb; 3] = [hexc(0xffaa50), hexc(0xb48cff), hexc(0xd8d8d8)];
pub const RHO_COL: [Rgb; 3] = [hexc(0xff5a2a), hexc(0x7a4dff), hexc(0x8fb4c8)];
pub const STRANGE: Rgb = hexc(0xa8e05a);
pub const CHARM: Rgb = hexc(0xff9f43);
pub const BOTTOM: Rgb = hexc(0xff6f91);
pub const GAM: Rgb = hexc(0xfff3a0);
pub const ACCENT: Rgb = hexc(0x8f9bff);
pub const MUTE: Rgb = hexc(0x9a9db3);
pub const INK: Rgb = hexc(0xe9eaf2);
pub const ELECTRON: Rgb = hexc(0x7fd8ff);
pub const POSITRON: Rgb = hexc(0xffa07a);
pub const NEUTRINO: Rgb = hexc(0xaaa0e6);
pub const MUON: Rgb = hexc(0x8fe8b0);
pub const ANTIMUON: Rgb = hexc(0xe8b08f);
pub const TAU: Rgb = hexc(0xc9a0ff);
pub const ANTITAU: Rgb = hexc(0xffc0a0);
pub const LUND_WARN: Rgb = hexc(0xffb347);
pub const GRID_COL: Rgb = [20.0, 23.0, 34.0];
pub const GRID_MAJOR: Rgb = [34.0, 38.0, 56.0];
pub const GHOST: Rgb = [209.0, 214.0, 224.0];

pub fn meson_col(k: usize) -> Option<Rgb> {
    if k < 3 { Some(PI_COL[k]) } else if k < 6 { Some(RHO_COL[k - 3]) } else { None }
}

/// LEP_COL by lepton kind (LE_EM 0, LE_EP 1, LE_MUM 4, LE_MUP 5, LE_TAUM 8, LE_TAUP 9)
pub fn lep_col(kd: i64) -> Rgb {
    match kd {
        1 => POSITRON,
        4 => MUON,
        5 => ANTIMUON,
        8 => TAU,
        9 => ANTITAU,
        _ => ELECTRON,
    }
}

/// app.scaled: a color dimmed by a (integer channels, truncated)
pub fn scaled(c: Rgb, a: f64) -> Rgb {
    let a = a.clamp(0.0, 1.0);
    [(c[0] as f64 * a) as i64 as f32, (c[1] as f64 * a) as i64 as f32, (c[2] as f64 * a) as i64 as f32]
}

pub const NDEPTH: i64 = 8;
pub const ICON_Z: f64 = 12.0;
pub const ICON_P: f64 = 0.4;
pub const ICON_CAP: f64 = 24.0;
pub const SPR_CAP: f64 = 6.0;
pub const SEA_S: f64 = 4.0;
pub const SEA_K: f64 = 0.34;

pub fn depth_size(dp: i64) -> f64 {
    if dp < 0 { 1.0 } else { 0.8 + 0.4 * (dp as f64 + 0.5) / NDEPTH as f64 }
}

pub fn depth_light(dp: i64) -> f64 {
    if dp < 0 { 1.0 } else { 0.42 + 0.58 * ((dp as f64 + 0.5) / NDEPTH as f64).powf(0.8) }
}

pub fn depth_bin(z: f64, d: f64) -> i64 {
    if d <= 0.0 {
        return -1;
    }
    ((z * (NDEPTH as f64 / d)) as i64).clamp(0, NDEPTH - 1)
}

pub fn icon_scale(s: f64) -> f64 {
    if s <= ICON_Z { s } else { ICON_Z * (s / ICON_Z).powf(ICON_P) }
}

fn supersample(r: i64) -> i64 {
    if r <= 24 { 4 } else if r <= 48 { 3 } else if r <= 120 { 2 } else { 1 }
}

// ---------------------------------------------------------------- canvas

/// An RGBA canvas with pygame.draw semantics: every primitive overwrites the
/// pixels it covers (no blending), as pygame does on a SRCALPHA surface.
pub struct Canvas {
    pub w: i64,
    pub h: i64,
    pub px: Vec<[u8; 4]>,
}

fn c8(c: [f32; 4]) -> [u8; 4] {
    [c[0].clamp(0.0, 255.0) as u8, c[1].clamp(0.0, 255.0) as u8, c[2].clamp(0.0, 255.0) as u8, c[3].clamp(0.0, 255.0) as u8]
}

impl Canvas {
    pub fn new(w: i64, h: i64, fill: [f32; 4]) -> Self {
        Canvas { w, h, px: vec![c8(fill); (w * h) as usize] }
    }

    fn put(&mut self, x: i64, y: i64, c: [u8; 4]) {
        if x >= 0 && y >= 0 && x < self.w && y < self.h {
            self.px[(y * self.w + x) as usize] = c;
        }
    }

    fn hline(&mut self, c: [u8; 4], x1: i64, y: i64, x2: i64) {
        for x in x1..=x2 {
            self.put(x, y, c);
        }
    }

    /// pygame.draw.circle (pygame-ce's integer algorithm: center and radius
    /// truncated to ints): filled (width 0) or a ring width px thick inward
    pub fn circle(&mut self, col: [f32; 4], cx: f64, cy: f64, r: f64, width: i64) {
        let c = c8(col);
        let (x0, y0, r) = (cx as i64, cy as i64, r as i64);
        if r < 1 {
            return;
        }
        if width <= 0 || width >= r {
            let (mut f, mut ddx, mut ddy, mut x, mut y) = (1 - r, 0, -2 * r, 0, r);
            while x < y {
                if f >= 0 {
                    y -= 1;
                    ddy += 2;
                    f += ddy;
                }
                x += 1;
                ddx += 2;
                f += ddx + 1;
                if f >= 0 {
                    self.hline(c, x0 - x, y0 + y - 1, x0 + x - 1);
                    self.hline(c, x0 - x, y0 - y, x0 + x - 1);
                }
                self.hline(c, x0 - y, y0 + x - 1, x0 + y - 1);
                self.hline(c, x0 - y, y0 - x, x0 + y - 1);
            }
            return;
        }
        // Bresenham ring (pygame's, up to a few pixels near the diagonals)
        let (mut f, mut ddx, mut ddy, mut x, mut y) = (1 - r, 0, -2 * r, 0, r);
        let (mut iy, mut i_f, mut iddx, mut iddy) = (r - width, 1 - (r - width), 0, -2 * (r - width));
        let mut th = width;
        while x < y {
            if f >= 0 {
                y -= 1;
                ddy += 2;
                f += ddy;
            }
            if i_f >= 0 {
                iy -= 1;
                iddy += 2;
                i_f += iddy;
            }
            x += 1;
            ddx += 2;
            f += ddx + 1;
            iddx += 2;
            i_f += iddx + 1;
            if th > 1 {
                th = y - iy;
            }
            for i in 0..th {
                let y1 = y - i;
                if y1 >= x {
                    for (u, v) in [(x0 + x - 1, y0 + y1 - 1), (x0 - x, y0 + y1 - 1), (x0 + x - 1, y0 - y1), (x0 - x, y0 - y1),
                                   (x0 + y1 - 1, y0 + x - 1), (x0 + y1 - 1, y0 - x), (x0 - y1, y0 + x - 1), (x0 - y1, y0 - x)] {
                        self.put(u, v, c);
                    }
                }
            }
        }
    }

    /// pygame.draw.line (flat ends)
    pub fn line(&mut self, col: [f32; 4], a: [f64; 2], b: [f64; 2], width: i64) {
        let c = c8(col);
        if a[1] as i64 == b[1] as i64 {
            let w = width.max(1);
            let y = a[1] as i64 - (w - 1) / 2;
            let (x1, x2) = ((a[0] as i64).min(b[0] as i64), (a[0] as i64).max(b[0] as i64));
            for yy in y..y + w {
                self.hline(c, x1, yy, x2);
            }
            return;
        }
        let hw = 0.5 * width.max(1) as f64;
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let l2 = (dx * dx + dy * dy).max(1e-12);
        let (x0, x1) = ((a[0].min(b[0]) - hw - 1.0).floor() as i64, (a[0].max(b[0]) + hw + 1.0).ceil() as i64);
        let (y0, y1) = ((a[1].min(b[1]) - hw - 1.0).floor() as i64, (a[1].max(b[1]) + hw + 1.0).ceil() as i64);
        for y in y0..=y1 {
            for x in x0..=x1 {
                let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                let t = ((px - a[0]) * dx + (py - a[1]) * dy) / l2;
                if !(-0.5 / l2.sqrt()..=1.0 + 0.5 / l2.sqrt()).contains(&t) {
                    continue;
                }
                let (qx, qy) = (a[0] + t * dx - px, a[1] + t * dy - py);
                if qx * qx + qy * qy <= hw * hw {
                    self.put(x, y, c);
                }
            }
        }
    }

    /// pygame.draw.rect outline (width > 0) or filled
    pub fn rect(&mut self, col: [f32; 4], x: i64, y: i64, w: i64, h: i64, width: i64) {
        let c = c8(col);
        for yy in y..y + h {
            for xx in x..x + w {
                let edge = width <= 0 || xx < x + width || xx >= x + w - width || yy < y + width || yy >= y + h - width;
                if edge {
                    self.put(xx, yy, c);
                }
            }
        }
    }

    /// blit a coverage mask (0..1) of ink with normal alpha blending at (x, y)
    pub fn blit_mask(&mut self, m: &Mask, x: i64, y: i64, ink: Rgb, max_mode: bool) {
        for j in 0..m.h {
            for i in 0..m.w {
                let a = m.a[(j * m.w + i) as usize];
                if a <= 0.0 {
                    continue;
                }
                let (xx, yy) = (x + i, y + j);
                if xx < 0 || yy < 0 || xx >= self.w || yy >= self.h {
                    continue;
                }
                let p = &mut self.px[(yy * self.w + xx) as usize];
                let sa = (a * 255.0).round().clamp(0.0, 255.0) as u32;
                if max_mode {
                    // an opaque text image (ink x coverage on black), BLEND_MAX
                    for k in 0..3 {
                        p[k] = p[k].max(((ink[k] as u32 * sa) / 255) as u8);
                    }
                } else {
                    // SDL alpha blend onto a SRCALPHA surface
                    let da = p[3] as u32;
                    for k in 0..3 {
                        p[k] = ((ink[k] as u32 * sa + p[k] as u32 * (255 - sa)) / 255) as u8;
                    }
                    p[3] = (sa + da * (255 - sa) / 255) as u8;
                }
            }
        }
    }

    /// pygame.transform.smoothscale down by an integer factor k (box average
    /// of every channel)
    pub fn shrink(&self, k: i64) -> Canvas {
        if k <= 1 {
            return Canvas { w: self.w, h: self.h, px: self.px.clone() };
        }
        // two passes (x, then y), each (sum * (0x10000 / k)) >> 16, as
        // pygame's filter_shrink_X / _Y do for an integer ratio
        let (w, h) = (self.w / k, self.h / k);
        let xr = (0x10000 / k) as u64;
        let mut mid = vec![[0u32; 4]; (w * self.h) as usize];
        for y in 0..self.h {
            for x in 0..w {
                let mut acc = [0u64; 4];
                for i in 0..k {
                    let p = self.px[(y * self.w + x * k + i) as usize];
                    for c in 0..4 {
                        acc[c] += p[c] as u64;
                    }
                }
                mid[(y * w + x) as usize] = acc.map(|v| ((v * xr) >> 16) as u32);
            }
        }
        let mut out = vec![[0u8; 4]; (w * h) as usize];
        for y in 0..h {
            for x in 0..w {
                let mut acc = [0u64; 4];
                for j in 0..k {
                    let p = mid[((y * k + j) * w + x) as usize];
                    for c in 0..4 {
                        acc[c] += p[c] as u64;
                    }
                }
                out[(y * w + x) as usize] = acc.map(|v| ((v * xr) >> 16) as u8);
            }
        }
        Canvas { w, h, px: out }
    }

    pub fn image(self) -> Image {
        let w = self.w as u32;
        let h = self.h as u32;
        Image::new(w, h, self.px.into_iter().flatten().collect())
    }
}

// ---------------------------------------------------------------- text

static FONT: &[u8] = include_bytes!("../data/DejaVuSans-Bold.ttf");

static FONT_REG: &[u8] = include_bytes!("../data/DejaVuSans.ttf");

pub fn font() -> &'static FontRef<'static> {
    static F: OnceLock<FontRef<'static>> = OnceLock::new();
    F.get_or_init(|| FontRef::try_from_slice(FONT).expect("font"))
}

/// The regular (not bold) face, for captions.
pub fn font_regular() -> &'static FontRef<'static> {
    static F: OnceLock<FontRef<'static>> = OnceLock::new();
    F.get_or_init(|| FontRef::try_from_slice(FONT_REG).expect("font"))
}

/// A rendered line of text: coverage mask laid out like a pygame text
/// surface (height = ascent - descent, baseline at `ascent`).
pub struct Mask {
    pub w: i64,
    pub h: i64,
    pub a: Vec<f32>,
    /// ink extent rows (top, bottom exclusive), pygame get_bounding_rect
    pub top: i64,
    pub bottom: i64,
}

/// Render text at a pygame font size of px (the em size in pixels).
pub fn text_mask(s: &str, px: f64) -> Mask {
    text_mask_in(font(), s, px)
}

/// text_mask in a given face.
pub fn text_mask_in(f: &FontRef<'static>, s: &str, px: f64) -> Mask {
    let em = f.units_per_em().unwrap_or(2048.0);
    let scale = PxScale::from((px * f.height_unscaled() as f64 / em as f64) as f32);
    let sf = f.as_scaled(scale);
    let asc = sf.ascent().ceil();
    let h = (sf.ascent() - sf.descent()).ceil() as i64 + 1;
    let mut x = 0.0f32;
    let mut glyphs = Vec::new();
    for ch in s.chars() {
        let id = f.glyph_id(ch);
        glyphs.push(id.with_scale_and_position(scale, ab_glyph::point(x, asc)));
        x += sf.h_advance(id);
    }
    let w = x.ceil().max(1.0) as i64;
    let mut a = vec![0.0f32; (w * h) as usize];
    let (mut top, mut bottom) = (h, 0);
    for g in glyphs {
        if let Some(o) = f.outline_glyph(g) {
            let b = o.px_bounds();
            o.draw(|gx, gy, c| {
                let (xx, yy) = (b.min.x as i64 + gx as i64, b.min.y as i64 + gy as i64);
                if xx >= 0 && yy >= 0 && xx < w && yy < h && c > 0.0 {
                    let p = &mut a[(yy * w + xx) as usize];
                    *p = (*p + c).min(1.0);
                    if c > 0.02 {
                        top = top.min(yy);
                        bottom = bottom.max(yy + 1);
                    }
                }
            });
        }
    }
    if bottom < top {
        top = 0;
        bottom = 0;
    }
    Mask { w, h, a, top, bottom }
}

// ---------------------------------------------------------------- sprites

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct QKey(i64, i64, i64, i64, i64, i64, bool, bool);

/// Caches of every sprite kind, keyed like app.py's.
#[derive(Default)]
pub struct Sprites {
    quark: HashMap<QKey, (Image, i64)>,
    lepton: HashMap<(i64, i64, i64, i64, i64), (Image, i64)>,
    blob: HashMap<(i64, i64, i64), Image>,
    ghost: HashMap<(i64, bool, i64, i64, bool), (Image, i64)>,
}

impl Sprites {
    /// App.sprite: quark icon of color c (anti a), flavor f at scale s (already
    /// icon_scale / icon_f), spin pip, depth slice; core: without the glow.
    #[allow(clippy::too_many_arguments)]
    pub fn quark(&mut self, c: i64, a: i64, f: i64, s: f64, spin: i64, depth: i64, core: bool, letters: bool,
                 flavor: bool) -> (Image, i64) {
        let key = QKey(c, a, f, (s * 1000.0).round_ties_even() as i64, spin, depth, core, letters);
        if let Some(v) = self.quark.get(&key) {
            return v.clone();
        }
        if self.quark.len() > 4000 {
            self.quark.clear();
        }
        let lt = depth_light(depth);
        let s0 = s * depth_size(depth);
        let col = scaled(if a != 0 { ACOL } else { COL }[c as usize], lt);
        let r = (8.0 * s0).ceil() as i64 + 2;
        let k = supersample(r);
        let s = s0 * k as f64;
        let rk = r * k;
        let c4 = |al: f32| [col[0], col[1], col[2], al];
        let mut sp = Canvas::new(2 * rk, 2 * rk, c4(0.0));
        let (cx, cy) = (rk as f64, rk as f64);
        if !core {
            sp.circle(c4(46.0), cx, cy, 8.0 * s, 0);
        }
        let mut f = f;
        let mark;
        if letters {
            sp.circle(c4(255.0), cx, cy, 3.6 * s, 0);
            if flavor {
                flavor_letter(&mut sp, rk, s, f, a);
            }
            f = -1;
            mark = [0.0; 4];
        } else {
            sp.circle(c4(255.0), cx, cy, 3.6 * s, 0);
            mark = [10.0, 10.0, 18.0, 255.0];
        }
        let kf = k as f64;
        match f {
            1 => sp.circle(mark, cx, cy, (kf * 1.0).max(if a != 0 { 1.2 } else { 1.4 } * s), 0),
            2 => {
                let h = 2.2 * s;
                sp.line(mark, [cx - h, cy], [cx + h, cy], ((1.3 * s).round_ties_even() as i64).max(1))
            }
            3 => sp.circle(mark, cx, cy, (1.5 * kf).max(1.9 * s), ((0.9 * s).round_ties_even() as i64).max(1)),
            4 => {
                let h = 1.6 * s;
                let x0 = (cx - h).round_ties_even() as i64;
                let wd = (2.0 * h).round_ties_even() as i64;
                sp.rect(mark, x0, x0, wd, wd, ((0.9 * s).round_ties_even() as i64).max(1))
            }
            _ => {}
        }
        if spin != 0 {
            let wc = scaled([255.0; 3], lt);
            sp.circle([wc[0], wc[1], wc[2], 235.0], cx, cy - spin as f64 * 6.2 * s, (1.0 * kf).max(1.25 * s), 0);
        }
        let img = sp.shrink(k).image();
        let v = (img, r);
        self.quark.insert(key, v.clone());
        v
    }

    /// App.lepton_sprite: soft glow of radius glow px around a core of radius
    /// core px, with a rim (sizes already divided by the GPU sprite factor).
    pub fn lepton(&mut self, col: Rgb, core: f64, glow: f64, depth: i64) -> (Image, i64) {
        let ck = ((col[0] as i64) << 16) | ((col[1] as i64) << 8) | col[2] as i64;
        let key = (ck, (core * 100.0).round_ties_even() as i64, (glow * 100.0).round_ties_even() as i64, depth, 0);
        if let Some(v) = self.lepton.get(&key) {
            return v.clone();
        }
        if self.lepton.len() > 600 {
            self.lepton.clear();
        }
        let lt = depth_light(depth);
        let sz = depth_size(depth);
        let (core, glow) = ((core * sz).max(1.2), glow * sz);
        let r = glow.ceil() as i64 + 2;
        let c = scaled(col, lt);
        let mut px = Vec::with_capacity((4 * r * r * 4) as usize);
        for j in -r..r {
            for i in -r..r {
                // float32 throughout, as numpy does it
                let (xx, yy) = (i as f32 + 0.5, j as f32 + 0.5);
                let rr = (xx * xx + yy * yy).sqrt();
                let (cf, gf) = (core as f32, glow as f32);
                let a_core = (cf + 0.5 - rr).clamp(0.0, 1.0);
                let a_glow = 0.30f32 * (1.0 - rr / gf.max(1.0)).clamp(0.0, 1.0).powf(1.5);
                let rim = 0.72f32 * gf;
                let a_rim = 0.42f32 * (1.0 - (rr - rim).abs() / (0.06 * gf).max(0.6)).clamp(0.0, 1.0);
                let al = a_core.max(a_glow).max(a_rim);
                px.extend_from_slice(&[c[0] as u8, c[1] as u8, c[2] as u8, (255.0 * al) as u8]);
            }
        }
        let v = (Image::new(2 * r as u32, 2 * r as u32, px), r);
        self.lepton.insert(key, v.clone());
        v
    }

    /// App.blob: an electron-cloud lobe of radius r px (kind 0 filled, 1 a
    /// ring), premultiplied on black, drawn additively.
    pub fn blob(&mut self, kind: i64, r: i64, lep: i64) -> Image {
        let key = (kind, r, lep);
        if let Some(v) = self.blob.get(&key) {
            return v.clone();
        }
        let col = lep_col(lep);
        let n = 2 * r + 1;
        let mut px = Vec::with_capacity((n * n * 4) as usize);
        for j in -r..=r {
            for i in -r..=r {
                let rr = ((i * i + j * j) as f64).sqrt() / r.max(1) as f64;
                let mut f = if kind == 0 {
                    0.55 * (-2.6 * rr * rr).exp() + 0.45 * (-((rr - 0.9) / 0.05).powi(2)).exp()
                } else {
                    0.3 * (-5.0 * rr * rr).exp() + 0.6 * (-((rr - 0.72) / 0.12).powi(2)).exp()
                        + 0.6 * (-((rr - 0.9) / 0.05).powi(2)).exp()
                };
                f = if rr <= 1.0 { f } else { 0.0 } * 0.17;
                px.extend_from_slice(&[(f * col[0] as f64) as u8, (f * col[1] as f64) as u8, (f * col[2] as f64) as u8, 255]);
            }
        }
        let img = Image::new(n as u32, n as u32, px);
        self.blob.insert(key, img.clone());
        img
    }

    /// ghost.fermion_sprite: the baryon icon without its core, in gray, on
    /// black (drawn additively): faint fill, hollow rim, flavor letter.
    pub fn ghost(&mut self, f: i64, anti: bool, r: f64, b: f64, halo: bool) -> (Image, i64) {
        const LEVELS: f64 = 8.0;
        let lev = ((b * LEVELS).round_ties_even() as i64).clamp(1, LEVELS as i64);
        let r = (2.0 * r).round_ties_even().max(4.0) / 2.0;
        let key = (f, anti, (r * 2.0) as i64, lev, halo);
        if let Some(v) = self.ghost.get(&key) {
            return v.clone();
        }
        if self.ghost.len() > 600 {
            self.ghost.clear();
        }
        let a = lev as f64 / LEVELS;
        let k: i64 = if r <= 24.0 { 4 } else { 2 };
        let big_r = (r * if halo { 2.0 } else { 1.0 }).ceil() as i64 + 2;
        let (rk_i, rk) = (big_r * k, r * k as f64);
        let mut sp = Canvas::new(2 * rk_i, 2 * rk_i, [0.0, 0.0, 0.0, 255.0]);
        let c = rk_i as f64;
        let tone4 = |al: f64| {
            let t = tone(al);
            [t[0], t[1], t[2], 255.0]
        };
        if halo {
            sp.circle(tone4(0.10 * a), c, c, 2.0 * rk, 0);
            for j in 0..4 {
                sp.circle(tone4(0.05 * a * 0.25), c, c, rk * (1.0 + 0.1 * (j + 1) as f64), 0);
            }
        }
        sp.circle(tone4(0.07 * a), c, c, rk, 0);
        sp.circle(tone4(0.75 * a), c, c, rk, k.max((0.15 * rk).round_ties_even() as i64));
        if (0..5).contains(&f) {
            let px = ((1.05 * rk).round_ties_even() as i64).max(6) as f64;
            let ink = tone(0.8 * a);
            let img = text_mask(&"udscb"[f as usize..f as usize + 1], px);
            let top = text_mask("d", px).top as f64;
            let base = img.bottom as f64;
            let (gap, th) = (0.2 * rk, ((0.11 * rk).round_ties_even() as i64).max(1));
            let hi = top - if anti { gap + th as f64 } else { 0.0 };
            let y0 = c - 0.5 * (hi + base);
            sp.blit_mask(&img, (c - img.w as f64 / 2.0).round_ties_even() as i64, y0.round_ties_even() as i64, ink, true);
            if anti {
                let y = y0 + top - gap - 0.5 * th as f64;
                let hw = (0.42 * img.w as f64).max(0.3 * rk);
                sp.line([ink[0], ink[1], ink[2], 255.0], [c - hw, y], [c + hw, y], th);
            }
        }
        let v = (sp.shrink(k).image(), big_r);
        self.ghost.insert(key, v.clone());
        v
    }
}

/// ghost.tone: GHOST at brightness a, integer channels
pub fn tone(a: f64) -> Rgb {
    let a = a.clamp(0.0, 1.0);
    [(GHOST[0] as f64 * a) as i64 as f32, (GHOST[1] as f64 * a) as i64 as f32, (GHOST[2] as f64 * a) as i64 as f32]
}

/// App.flavor_letter: the flavor's letter, dark, centered on the disc (an
/// antiquark's barred).
fn flavor_letter(sp: &mut Canvas, rk: i64, s: f64, f: i64, a: i64) {
    if !(0..5).contains(&f) {
        return;
    }
    let px = ((5.4 * s).round_ties_even() as i64).max(6) as f64;
    let ink = [10.0, 10.0, 18.0];
    let img = text_mask(&"udscb"[f as usize..f as usize + 1], px);
    let top = text_mask("d", px).top as f64;
    let base = img.bottom as f64;
    let (gap, th) = (0.9 * s, ((0.55 * s).round_ties_even() as i64).max(1));
    let hi = top - if a != 0 { gap + th as f64 } else { 0.0 };
    let c = rk as f64;
    let y0 = c - 0.5 * (hi + base);
    sp.blit_mask(&img, (c - img.w as f64 / 2.0).round_ties_even() as i64, y0.round_ties_even() as i64, ink, false);
    if a != 0 {
        let y = y0 + top - gap - 0.5 * th as f64;
        let hw = (0.42 * img.w as f64).max(1.3 * s);
        sp.line([10.0, 10.0, 18.0, 255.0], [c - hw, y], [c + hw, y], th);
    }
}

/// atoms.wavelength_color
pub fn wavelength_color(ev: f64) -> Rgb {
    let lam = 1239.84 / ev.max(1e-6);
    if lam < 380.0 {
        return [190.0, 160.0, 255.0];
    }
    if lam > 750.0 {
        return [150.0, 40.0, 30.0];
    }
    let stops: [(f64, [f64; 3]); 7] = [(380.0, [130.0, 0.0, 200.0]), (440.0, [60.0, 60.0, 255.0]), (490.0, [0.0, 200.0, 255.0]),
                                       (510.0, [0.0, 255.0, 120.0]), (580.0, [255.0, 255.0, 0.0]), (645.0, [255.0, 60.0, 0.0]),
                                       (750.0, [200.0, 0.0, 0.0])];
    for w in stops.windows(2) {
        let ((l0, c0), (l1, c1)) = (w[0], w[1]);
        if lam <= l1 {
            let f = (lam - l0) / (l1 - l0);
            return [(c0[0] + f * (c1[0] - c0[0])) as i64 as f32, (c0[1] + f * (c1[1] - c0[1])) as i64 as f32,
                    (c0[2] + f * (c1[2] - c0[2])) as i64 as f32];
        }
    }
    [200.0, 0.0, 0.0]
}

/// A hadron or lepton drawn as one ball in the quark-icon look (faint
/// halo disc, solid disc of radius r px), its name in dark ink inside like
/// the Letters-mode flavor letters; a combining macron (antiparticle) is
/// drawn as a bar over the first letter.
pub fn ball(col: Rgb, r: f64, label: &str) -> (Image, i64) {
    let ri = (2.2 * r).ceil() as i64 + 2;
    let k = supersample(ri);
    let kf = k as f64;
    let rk = ri * k;
    let c4 = |al: f32| [col[0], col[1], col[2], al];
    let mut sp = Canvas::new(2 * rk, 2 * rk, c4(0.0));
    let c = rk as f64;
    sp.circle(c4(46.0), c, c, 2.2 * r * kf, 0);
    sp.circle(c4(255.0), c, c, r * kf, 0);
    let anti = label.contains('\u{304}');
    let txt: String = label.chars().filter(|&ch| ch != '\u{304}').collect();
    if !txt.is_empty() {
        let ink = [10.0, 10.0, 18.0];
        let mut px = 1.45 * r * kf;
        let mut m = text_mask(&txt, px);
        let fit = 1.7 * r * kf;
        if m.w as f64 > fit {
            px *= fit / m.w as f64;
            m = text_mask(&txt, px);
        }
        let (top, base) = (m.top as f64, m.bottom as f64);
        let (gap, th) = (0.12 * px, ((0.08 * px).round() as i64).max(1));
        let hi = top - if anti { gap + th as f64 } else { 0.0 };
        let y0 = c - 0.5 * (hi + base);
        let x0 = (c - m.w as f64 / 2.0).round();
        sp.blit_mask(&m, x0 as i64, y0.round() as i64, ink, false);
        if anti {
            let first: String = txt.chars().take(1).collect();
            let fw = text_mask(&first, px).w as f64;
            let y = y0 + top - gap - 0.5 * th as f64;
            sp.line([ink[0], ink[1], ink[2], 255.0], [x0 + 0.1 * fw, y], [x0 + 0.9 * fw, y], th);
        }
    }
    (sp.shrink(k).image(), ri)
}

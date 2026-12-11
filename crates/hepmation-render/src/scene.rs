//! The stage: everything app.py `_draw_stage` draws on the GPU path, from the
//! native engine's state. Text overlays (ledger, collider panel, labels) come
//! back as `Text` items for the app (egui) or the video writer to draw.

use crate::camera::{Camera, Proj};
use crate::curls::{draw_waves, gluon_curls, plane_waves, pyround, CurlOpts, CurlTo};
use crate::gpu::{Blend, Gpu, Image, Layer};
use crate::look::*;
use hepmation_engine::consts::{k, table};
use hepmation_engine::pcg::Pcg64;
use hepmation_engine::Engine;
use std::collections::HashMap;
use std::f64::consts::PI;

/// Display toggles (App.show).
#[derive(Clone, Debug)]
pub struct Show {
    pub tubes: bool,
    pub gluons: bool,
    pub halos: bool,
    pub grid: bool,
    pub sea: bool,
    pub bosons: bool,
    pub quarks: bool,
    pub photons: bool,
    pub leptons: bool,
    pub neutrinos: bool,
    pub virtual_: bool,
    pub pions: bool,
    pub atoms: bool,
    pub flashes: bool,
    pub bloom: bool,
    pub letters: bool,
    pub loops: bool,
    pub hud: bool,
    /// far-zoom look: below FAR_PXFM each hadron is one labeled ball
    pub far: bool,
    /// a small x/y/z axis marker at the box center
    pub origin: bool,
}

impl Default for Show {
    fn default() -> Self {
        Show { tubes: true, gluons: true, halos: true, grid: false, sea: true, bosons: true, quarks: true,
               photons: true, leptons: true, neutrinos: true, virtual_: true, pions: true, atoms: true, flashes: true,
               bloom: true, letters: false, loops: true, hud: true, origin: false, far: true }
    }
}

/// The camera and what the pointer is doing.
#[derive(Clone, Debug)]
pub struct View {
    /// stage size, px
    pub w: u32,
    pub h: u32,
    pub zoom: f64,
    /// world point at the view's top left (zoomed in)
    pub cam: (f64, f64),
    pub show: Show,
    /// kick arrow from this quark to the mouse
    pub kick: Option<usize>,
    /// aim arrow from this world point to the mouse (gamma: photon color)
    pub aim: Option<(f64, f64, bool)>,
    /// the mouse in world units (plane units when the camera is turned)
    pub mouse_w: (f64, f64),
    /// how the box is looked at (front = the original head-on view)
    pub camera: Camera,
}

impl View {
    pub fn new(w: u32, h: u32) -> Self {
        View { w, h, zoom: 1.0, cam: (0.0, 0.0), show: Show::default(), kick: None, aim: None, mouse_w: (0.0, 0.0),
               camera: Camera::FRONT }
    }
}

/// A line of text to draw over the stage (px, top left).
#[derive(Clone, Debug)]
pub struct Text {
    pub x: f64,
    pub y: f64,
    pub text: String,
    pub col: Rgb,
    pub size: f64,
    /// centered horizontally on x
    pub center: bool,
}

pub struct Scene {
    pub sprites: Sprites,
    bow_rng: Pcg64,
    swap_memo: HashMap<(i64, i64, i64, i64, i64), f64>,
    texts: HashMap<(String, u32, i64), Image>,
    far: crate::far::Far,
}

impl Default for Scene {
    fn default() -> Self {
        Scene { sprites: Sprites::default(), bow_rng: Pcg64::new(7), swap_memo: HashMap::new(), texts: HashMap::new(),
               far: Default::default() }
    }
}

/// a wrap length that never wraps (turned cameras draw the unwrapped scene)
const NOWRAP: f64 = 1e12;

/// Zoomed out past the whole box (zoom < 1): the shift (plane units) that
/// keeps the box (front view) or the camera target in the middle of the stage.
pub fn out_off(v: &View, w: f64, h: f64) -> (f64, f64) {
    if v.zoom >= 1.0 {
        return (0.0, 0.0);
    }
    let s = v.w as f64 / w * v.zoom;
    (0.5 * (v.w as f64 / s - w), 0.5 * (v.h as f64 / s - h))
}

fn wrap_h(d: f64, l: f64) -> f64 {
    // (d + L/2) % L - L/2 (Python modulo)
    (d + l / 2.0).rem_euclid(l) - l / 2.0
}

fn wrap_round(d: f64, l: f64) -> f64 {
    d - l * (d / l).round_ties_even()
}

fn kwrap(d: f64, l: f64) -> f64 {
    let h = 0.5 * l;
    if d > h {
        d - l
    } else if d < -h {
        d + l
    } else {
        d
    }
}

fn floor3(c: Rgb, a: f64) -> Rgb {
    [(c[0] as f64 * a).floor() as f32, (c[1] as f64 * a).floor() as f32, (c[2] as f64 * a).floor() as f32]
}

/// Positions in view coordinates (App.view_shift): the periodic box shifted
/// so the camera corner is at the origin when zoomed in.
struct Frame {
    x: Vec<f64>,
    y: Vec<f64>,
    lx: Vec<f64>,
    ly: Vec<f64>,
    phx: Vec<f64>,
    phy: Vec<f64>,
    pvx0: Vec<f64>,
    pvy0: Vec<f64>,
    pvx1: Vec<f64>,
    pvy1: Vec<f64>,
    fxx: Vec<f64>,
    fxy: Vec<f64>,
    nucx: Vec<f64>,
    nucy: Vec<f64>,
    apx: Vec<f64>,
    apy: Vec<f64>,
    vg: Vec<[f64; 4]>,
    /// depths (z in the front view) of quarks, leptons, photons
    z: Vec<f64>,
    lz: Vec<f64>,
    phz: Vec<f64>,
    /// lepton velocities and photon momenta in camera axes
    lv: Vec<[f64; 3]>,
    php: Vec<[f64; 3]>,
}

pub struct Ctx<'a> {
    e: &'a Engine,
    v: &'a View,
    s: f64,
    ls: f64,
    /// wrap lengths (the box in the front view; none when the camera is turned)
    w: f64,
    h: f64,
    d: f64,
    /// depth wrap length
    dw: f64,
    /// the box
    bw: f64,
    bh: f64,
    pj: Option<Proj>,
    spr_f: f64,
    icon_f: f64,
    strings: bool,
    flav: bool,
    f: Frame,
}

impl Ctx<'_> {
    fn p(&self, name: &str) -> f64 {
        self.e.w.p.at(name)
    }
    fn p_or(&self, name: &str, d: f64) -> f64 {
        self.e.w.p.0.get(name).copied().unwrap_or(d)
    }
    fn on_stage(&self, px: f64, py: f64, r: f64) -> bool {
        let (w, h) = (self.v.w as f64, self.v.h as f64);
        px + r >= 0.0 && px - r <= w && py + r >= 0.0 && py - r <= h
    }
    fn dbin(&self, z: f64) -> i64 {
        depth_bin(z, self.d)
    }
    /// plane point -> view (pan and zoom)
    fn to_view(&self, x: f64, y: f64) -> (f64, f64) {
        if self.v.zoom <= 1.0 {
            let (ox, oy) = out_off(self.v, self.bw, self.bh);
            return (x + ox, y + oy);
        }
        if self.pj.is_some() {
            return (x - self.v.cam.0, y - self.v.cam.1);
        }
        let (mx, my) = (0.08 * self.w / self.v.zoom, 0.08 * self.h / self.v.zoom);
        ((x - self.v.cam.0 + mx).rem_euclid(self.w) - mx, (y - self.v.cam.1 + my).rem_euclid(self.h) - my)
    }
    /// world point -> view and depth
    fn pt(&self, x: f64, y: f64, z: f64) -> (f64, f64, f64) {
        match &self.pj {
            None => {
                let (a, b) = self.to_view(x, y);
                (a, b, z)
            }
            Some(p) => {
                let (a, b, d, _) = p.point(x, y, z);
                let (a, b) = self.to_view(a, b);
                (a, b, d)
            }
        }
    }
    /// world vector -> camera axes
    fn rv(&self, v: [f64; 3]) -> [f64; 3] {
        match &self.pj {
            None => v,
            Some(p) => p.rot(v),
        }
    }
    /// a view position back into the periodic box (front view only)
    fn modx(&self, x: f64) -> f64 {
        let o = out_off(self.v, self.bw, self.bh).0;
        if self.pj.is_some() { x } else { (x - o).rem_euclid(self.w) + o }
    }
    fn mody(&self, y: f64) -> f64 {
        let o = out_off(self.v, self.bw, self.bh).1;
        if self.pj.is_some() { y } else { (y - o).rem_euclid(self.h) + o }
    }
}

impl Scene {
    pub(crate) fn text_img(&mut self, t: &str, size: f64, col: Rgb) -> Image {
        let ck = ((col[0] as i64) << 16) | ((col[1] as i64) << 8) | col[2] as i64;
        let key = (t.to_string(), (size * 10.0) as u32, ck);
        if let Some(i) = self.texts.get(&key) {
            return i.clone();
        }
        if self.texts.len() > 3000 {
            self.texts.clear();
        }
        let m = text_mask_in(font_regular(), t, size);
        let mut px = Vec::with_capacity((m.w * m.h * 4) as usize);
        for a in &m.a {
            px.extend_from_slice(&[col[0] as u8, col[1] as u8, col[2] as u8, (a * 255.0).round() as u8]);
        }
        let img = Image::new(m.w as u32, m.h as u32, px);
        self.texts.insert(key, img.clone());
        img
    }

    /// Draw text items onto a layer (straight alpha).
    pub fn draw_texts(&mut self, gpu: &mut Gpu, st: &mut Layer, items: &[Text]) {
        for t in items {
            let img = self.text_img(&t.text, t.size, t.col);
            let x = if t.center { t.x - img.w as f64 / 2.0 } else { t.x };
            st.sprites(gpu, &[&img], &[0], &[x.round() as f32], &[t.y.round() as f32], Blend::Alpha, &[1.0]);
        }
    }

    /// App._draw_stage (GPU path) into st (the stage, alpha) using add (the
    /// glow layer, max); returns the text overlays.
    pub fn draw(&mut self, gpu: &mut Gpu, st: &mut Layer, add: &mut Layer, e: &Engine, v: &View) -> Vec<Text> {
        let wd = &e.w;
        let p = &wd.p;
        let (w, h) = (p.at("W"), p.at("H"));
        let s = v.w as f64 / w * v.zoom;
        let ls = if s <= 2.0 { s } else { 2.0 + 0.4 * (s - 2.0) };
        let spr_f = (s / SPR_CAP).max(1.0);
        let mut icon_f = 1.0;
        let si = icon_scale(s);
        if si > SPR_CAP {
            let sb = ICON_CAP.min(SPR_CAP * 2f64.powf((2.0 * (si / SPR_CAP).log2()).ceil() / 2.0));
            icon_f = si / sb;
        }
        let d = p.0.get("D").copied().unwrap_or(0.0);
        let pj = if v.camera.is_front() { None } else { Some(v.camera.proj(w, h, d)) };
        let f = self.frame(e, v, pj.as_ref());
        let (ww, wh, dw) = if pj.is_some() { (NOWRAP, NOWRAP, NOWRAP) } else { (w, h, d) };
        let c = Ctx { e, v, s, ls, w: ww, h: wh, d, dw, bw: w, bh: h, pj, spr_f, icon_f,
                      strings: p.0.get("strings").copied().unwrap_or(0.0) > 0.5, flav: p.at("flavor") > 0.5, f };
        let mut texts = Vec::new();
        st.fill(gpu, [0.0, 0.0, 0.0]);
        add.fill(gpu, [0.0, 0.0, 0.0]);
        let lw = pyround(ls).max(1) as f32;
        let mut grid_fm = None;
        if v.show.grid {
            if c.pj.is_none() {
                grid_fm = self.draw_grid(st, &c, &mut texts);
            } else {
                draw_sky_grid(st, &c, &mut texts);
            }
        }
        let n = wd.n;
        let far = v.show.far && s / k("L0_FM") < crate::far::FAR_PXFM;
        let near = !far;
        // hadron halos
        if near && v.show.halos && wd.class_n == n as i64 && wd.cl.n > 0 {
            let (cx, cy, rad) = halo_geometry(&c, &wd.cl.label, &wd.cl.first, wd.cl.n);
            let kinds = &wd.cl.kinds[..wd.cl.n];
            let kmulti = k("K_MULTI") as i64;
            let mut show_k: Vec<bool> =
                kinds.iter().map(|&kd| if c.flav { kd == kmulti } else { kd >= k("K_BARYON") as i64 }).collect();
            if c.flav && c.strings && e.dec.is_some() {
                show_k.iter_mut().for_each(|b| *b = false);
                for (rx, ry, rr) in nuclear_rings(&c) {
                    let rpx = rr * s;
                    st.halos(&[(rx * s) as f32], &[(ry * s) as f32], (0.2 * rpx) as f32, (1.25 * rpx) as f32,
                             [255.0, 198.0, 92.0], 0.16);
                    let col = scaled([255.0, 198.0, 92.0], 0.55);
                    add.circle([col[0], col[1], col[2], 255.0], [(rx * s) as f32, (ry * s) as f32], rpx as f32, lw);
                }
            }
            gl_halos(st, add, &c, &show_k, kinds, &cx, &cy, &rad, lw);
        }
        // nucleon-level rings
        if near && v.show.halos && c.flav && wd.class_n == n as i64 && wd.ncl_n.n > 0 {
            let nb = &wd.ncl_n;
            let (cx, cy, rad) = halo_geometry(&c, &nb.label, &nb.first, nb.n);
            let (kb, ka, km) = (k("K_BARYON") as i64, k("K_ANTIBARYON") as i64, k("K_MESON") as i64);
            let sel: Vec<usize> = (0..nb.n).filter(|&l| [kb, ka, km].contains(&nb.kinds[l])).collect();
            gl_nucleon_rings(add, &c, &sel, &nb.kinds, &nb.sub, &cx, &cy, &rad);
        }
        // exchanged pions in flight
        let mut pv_items: Vec<(Image, f32, f32)> = Vec::new();
        let pn = wd.pv.n as usize;
        if near && c.flav && pn > 0 && v.show.pions {
            self.pion_pairs(add, &c, &mut pv_items);
        }
        if v.show.tubes && c.strings && n > 0 {
            if near {
                draw_hadron_strings(add, &c);
            }
            if !wd.bonds.is_empty() {
                draw_kinks(add, &c);
            }
        }
        if near && wd.ph.n > 0 && v.show.photons {
            draw_photons(add, &c);
        }
        if near && !wd.vg.is_empty() && v.show.virtual_ && v.show.loops {
            draw_virtual(add, &c);
        }
        let mut lep_items: Vec<(Image, f32, f32, f64)> = Vec::new();
        if near {
            self.leptons(add, &c, &mut lep_items);
        }
        if near && c.strings {
            self.draw_atoms(gpu, add, &c, v.show.atoms, v.show.photons);
        }
        draw_arrow(add, &c);
        // flashes
        let nf = wd.fx.n as usize;
        if v.show.flashes && nf > 0 {
            let life = k("FX_LIFE");
            let (fa, fp, fg) = (k("FX_ANN") as i64, k("FX_PAIR") as i64, k("FX_GAM_EMIT") as i64);
            let (mut xs, mut ys, mut rs, mut cs) = (vec![], vec![], vec![], vec![]);
            for q in 0..nf {
                let kk = wd.fx.k[q];
                let base = if kk == fa {
                    [255.0; 3]
                } else if kk == fp {
                    ACOL[wd.fx.c[q].clamp(0, 2) as usize]
                } else if kk >= fg {
                    GAM
                } else {
                    PI_COL[0]
                };
                let t = wd.fx.t[q];
                let al = (0.8 * (1.0 - t / life).powi(2)).clamp(0.0, 1.0);
                let (fx, fy, fr) = (c.f.fxx[q] * s, c.f.fxy[q] * s, (2.0 + t * 0.5) * s);
                if c.on_stage(fx, fy, fr) {
                    xs.push(fx as f32);
                    ys.push(fy as f32);
                    rs.push(fr as f32);
                    cs.push(base.map(|b| (b as f64 * al) as i64 as f32));
                }
            }
            add.rings(&xs, &ys, &rs, &cs, pyround(1.2 * ls).max(1) as f32, 0.0, false);
        }
        st.add_layer(gpu, add);
        if far {
            let items = far_items(&c);
            self.far.draw(gpu, st, &items, s, wd.t, v.w as f64, v.h as f64, &|p| far_proj(&c, p));
        }
        // particles far to near
        if near {
            self.particles(gpu, st, &c, pv_items, lep_items);
        }
        if near && v.show.sea && v.show.loops && s >= SEA_S && c.strings && n > 0 {
            add.fill(gpu, [0.0; 3]);
            if self.draw_sea(gpu, add, &c) {
                st.add_layer(gpu, add);
            }
        }
        if near && v.show.gluons && wd.gl.n > 0 && n > 0 && v.show.quarks {
            add.fill(gpu, [0.0; 3]);
            let ends = self.draw_swap_curls(st, &c);
            st.add_layer(gpu, add);
            if !ends.is_empty() {
                self.redraw_cores(gpu, st, &c, &ends);
            }
        }
        if c.strings && v.show.bosons {
            draw_bosons(st, &c, &mut texts);
        }
        if c.p_or("collider", 0.0) > 0.5 {
            draw_beams(st, &c);
        }
        if v.show.origin {
            draw_origin(st, &c, &mut texts);
        }
        if c.strings {
            // scale bar: 10 length units = 1 fm
            let (bx, by) = (14.0f32, v.h as f32 - 16.0);
            let l = (10.0 * s) as f32;
            for (a, b) in [([bx, by], [bx + l, by]), ([bx, by - 4.0], [bx, by + 4.0]), ([bx + l, by - 4.0], [bx + l, by + 4.0])] {
                st.line([MUTE[0], MUTE[1], MUTE[2], 255.0], a, b, 2.0);
            }
            texts.push(Text { x: (bx + l + 8.0) as f64, y: (by - 9.0) as f64, text: "1 fm".into(), col: MUTE, size: 13.0,
                              center: false });
            if let Some(g) = grid_fm.filter(|_| v.show.grid) {
                texts.push(Text { x: (bx + l + 46.0) as f64, y: (by - 9.0) as f64, text: format!("grid {} fm", crate::hud::fmt_g(g, 6)),
                                  col: MUTE, size: 13.0, center: false });
            }
        }
        if (v.zoom - 1.0).abs() > 1e-4 && v.show.hud {
            texts.push(Text { x: 14.0, y: v.h as f64 - 38.0,
                              text: format!("zoom x{}  (wheel: zoom, middle-drag: pan, Z: reset)", fmt_g2(v.zoom)),
                              col: MUTE, size: 13.0, center: false });
        }
        texts
    }

    fn frame(&self, e: &Engine, v: &View, pj: Option<&Proj>) -> Frame {
        if let Some(pj) = pj {
            return self.frame_turned(e, v, pj);
        }
        let wd = &e.w;
        let (w, h) = (wd.p.at("W"), wd.p.at("H"));
        let n = wd.n;
        let (m, q, pn, nf) = (wd.lep.n as usize, wd.ph.n as usize, wd.pv.n as usize, wd.fx.n as usize);
        let zoomed = v.zoom > 1.0;
        let (cx, cy) = v.cam;
        let (mx, my) = (0.08 * w / v.zoom, 0.08 * h / v.zoom);
        let (ox, oy) = out_off(v, w, h);
        let sx = |a: &[f64]| -> Vec<f64> {
            if zoomed { a.iter().map(|&x| (x - cx + mx).rem_euclid(w) - mx).collect() } else { a.iter().map(|&x| x + ox).collect() }
        };
        let sy = |a: &[f64]| -> Vec<f64> {
            if zoomed { a.iter().map(|&y| (y - cy + my).rem_euclid(h) - my).collect() } else { a.iter().map(|&y| y + oy).collect() }
        };
        let nucx: Vec<f64> = e.atoms.nuc.iter().map(|n| n.0).collect();
        let nucy: Vec<f64> = e.atoms.nuc.iter().map(|n| n.1).collect();
        let apx: Vec<f64> = e.atoms.at.ap.iter().map(|a| a.x).collect();
        let apy: Vec<f64> = e.atoms.at.ap.iter().map(|a| a.y).collect();
        let vga: Vec<f64> = wd.vg.iter().flat_map(|g| [g.a.x, g.b.x]).collect();
        let vgb: Vec<f64> = wd.vg.iter().flat_map(|g| [g.a.y, g.b.y]).collect();
        let (vgx, vgy) = (sx(&vga), sy(&vgb));
        Frame {
            x: sx(&wd.q.x[..n]),
            y: sy(&wd.q.y[..n]),
            lx: sx(&wd.lep.x[..m]),
            ly: sy(&wd.lep.y[..m]),
            phx: sx(&wd.ph.x[..q]),
            phy: sy(&wd.ph.y[..q]),
            pvx0: sx(&wd.pv.x0[..pn]),
            pvy0: sy(&wd.pv.y0[..pn]),
            pvx1: sx(&wd.pv.x1[..pn]),
            pvy1: sy(&wd.pv.y1[..pn]),
            fxx: sx(&wd.fx.x[..nf]),
            fxy: sy(&wd.fx.y[..nf]),
            nucx: sx(&nucx),
            nucy: sy(&nucy),
            apx: sx(&apx),
            apy: sy(&apy),
            vg: (0..wd.vg.len()).map(|i| [vgx[2 * i], vgy[2 * i], vgx[2 * i + 1], vgy[2 * i + 1]]).collect(),
            z: wd.q.z[..n].to_vec(),
            lz: wd.lep.z[..m].to_vec(),
            phz: wd.ph.z[..q].to_vec(),
            lv: (0..m).map(|i| [wd.lep.vx[i], wd.lep.vy[i], wd.lep.vz[i]]).collect(),
            php: (0..q).map(|i| [wd.ph.px[i], wd.ph.py[i], wd.ph.pz[i]]).collect(),
        }
    }

    /// frame for a turned camera: every point projected, nothing wrapped
    fn frame_turned(&self, e: &Engine, v: &View, pj: &Proj) -> Frame {
        let wd = &e.w;
        let n = wd.n;
        let (m, q, pn, nf) = (wd.lep.n as usize, wd.ph.n as usize, wd.pv.n as usize, wd.fx.n as usize);
        let zmid = 0.5 * wd.p.0.get("D").copied().unwrap_or(0.0);
        let (cx, cy) = if v.zoom > 1.0 {
            v.cam
        } else {
            let (ox, oy) = out_off(v, wd.p.at("W"), wd.p.at("H"));
            (-ox, -oy)
        };
        let mut f = Frame { x: vec![], y: vec![], lx: vec![], ly: vec![], phx: vec![], phy: vec![], pvx0: vec![], pvy0: vec![],
                            pvx1: vec![], pvy1: vec![], fxx: vec![], fxy: vec![], nucx: vec![], nucy: vec![], apx: vec![],
                            apy: vec![], vg: vec![], z: vec![], lz: vec![], phz: vec![], lv: vec![], php: vec![] };
        let put = |xs: &mut Vec<f64>, ys: &mut Vec<f64>, zs: Option<&mut Vec<f64>>, x: f64, y: f64, z: f64| {
            let (a, b, d, _) = pj.point(x, y, z);
            xs.push(a - cx);
            ys.push(b - cy);
            if let Some(zs) = zs {
                zs.push(d);
            }
        };
        // a hadron's quarks stay together where it crosses the box edge
        // (bound clusters, nuclei included, when the labels are current)
        let grp: &[i64] = if wd.class_n == n as i64 && wd.cl.label.len() >= n { &wd.cl.label[..n] } else { &wd.q.hg[..n] };
        let off = pj.offsets_grouped(&wd.q.x[..n], &wd.q.y[..n], &wd.q.z[..n], grp);
        for o in off {
            let (a, b, d, _) = pj.point_off(o);
            f.x.push(a - cx);
            f.y.push(b - cy);
            f.z.push(d);
        }
        for i in 0..m {
            put(&mut f.lx, &mut f.ly, Some(&mut f.lz), wd.lep.x[i], wd.lep.y[i], wd.lep.z[i]);
            f.lv.push(pj.rot([wd.lep.vx[i], wd.lep.vy[i], wd.lep.vz[i]]));
        }
        for i in 0..q {
            put(&mut f.phx, &mut f.phy, Some(&mut f.phz), wd.ph.x[i], wd.ph.y[i], wd.ph.z[i]);
            f.php.push(pj.rot([wd.ph.px[i], wd.ph.py[i], wd.ph.pz[i]]));
        }
        for i in 0..pn {
            put(&mut f.pvx0, &mut f.pvy0, None, wd.pv.x0[i], wd.pv.y0[i], zmid);
            put(&mut f.pvx1, &mut f.pvy1, None, wd.pv.x1[i], wd.pv.y1[i], zmid);
        }
        for i in 0..nf {
            put(&mut f.fxx, &mut f.fxy, None, wd.fx.x[i], wd.fx.y[i], zmid);
        }
        for nu in &e.atoms.nuc {
            put(&mut f.nucx, &mut f.nucy, None, nu.0, nu.1, nu.2);
        }
        for a in &e.atoms.at.ap {
            put(&mut f.apx, &mut f.apy, None, a.x, a.y, a.z);
        }
        for g in &wd.vg {
            let (a0, b0, _, _) = pj.point(g.a.x, g.a.y, zmid);
            let (a1, b1, _, _) = pj.point(g.b.x, g.b.y, zmid);
            f.vg.push([a0 - cx, b0 - cy, a1 - cx, b1 - cy]);
        }
        f
    }

    fn draw_grid(&self, st: &mut Layer, c: &Ctx, _texts: &mut Vec<Text>) -> Option<f64> {
        let unit = if c.strings { 1.0 / k("L0_FM") } else { 10.0 };
        let Some(step) = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0].into_iter()
            .find(|m| m * unit * c.s >= 45.0) else { return None };
        let g = step * unit;
        let (sw, sh) = (c.v.w as f64, c.v.h as f64);
        let (wx0, wy0) = if c.v.zoom <= 1.0 {
            let (ox, oy) = out_off(c.v, c.bw, c.bh);
            (-ox, -oy)
        } else {
            c.v.cam
        };
        for (axis, w0, npx) in [(0, wx0, sw), (1, wy0, sh)] {
            let mut vv = (w0 / g).ceil() * g;
            while (vv - w0) * c.s <= npx {
                let pp = ((vv - w0) * c.s) as f32;
                let kk = (vv / g).round_ties_even() as i64;
                let col = if kk % 5 == 0 { GRID_MAJOR } else { GRID_COL };
                let c4 = [col[0], col[1], col[2], 255.0];
                if axis == 0 {
                    st.line(c4, [pp, 0.0], [pp, sh as f32], 1.0);
                } else {
                    st.line(c4, [0.0, pp], [sw as f32, pp], 1.0);
                }
                vv += g;
            }
        }
        if c.strings { Some(step) } else { None }
    }

    fn pion_pairs(&mut self, add: &mut Layer, c: &Ctx, items: &mut Vec<(Image, f32, f32)>) {
        let wd = &c.e.w;
        let (w, h, s) = (c.w, c.h, c.s);
        let pn = wd.pv.n as usize;
        let n = wd.n;
        let (mut x0, mut y0, mut x1, mut y1) = (c.f.pvx0.clone(), c.f.pvy0.clone(), c.f.pvx1.clone(), c.f.pvy1.clone());
        if n > 0 {
            let pos: HashMap<i64, usize> = (0..n).map(|i| (wd.q.uid[i], i)).collect();
            for k_ in 0..pn {
                if let Some(&j) = pos.get(&wd.pv.ua[k_]) {
                    x0[k_] = c.f.x[j];
                    y0[k_] = c.f.y[j];
                }
                if let Some(&j) = pos.get(&wd.pv.ub[k_]) {
                    x1[k_] = c.f.x[j];
                    y1[k_] = c.f.y[j];
                }
            }
        }
        let sep = 3.5;
        let (mut a0, mut b0, mut a1, mut b1, mut cs) = (vec![], vec![], vec![], vec![], vec![]);
        let (mut rx, mut ry, mut rc) = (vec![], vec![], vec![]);
        let si = icon_scale(s) / c.icon_f;
        let pi0 = k("SM_PI0") as i64;
        for k_ in 0..pn {
            let fr = wd.pv.t[k_] / wd.pv.l[k_];
            let dx = wrap_h(x1[k_] - x0[k_], w);
            let dy = wrap_h(y1[k_] - y0[k_], h);
            let hx = c.modx(x0[k_] + dx * fr);
            let hy = c.mody(y0[k_] + dy * fr);
            let an = 2.0 * fr + 1.7 * k_ as f64;
            let (ox, oy) = (sep * an.cos(), sep * an.sin());
            let cc = wd.pv.c[k_] as usize;
            let kd = wd.pv.k[k_];
            a0.push(((hx + ox) * s) as f32);
            b0.push(((hy + oy) * s) as f32);
            a1.push(((hx - ox) * s) as f32);
            b1.push(((hy - oy) * s) as f32);
            cs.push(floor3(COL[cc], 0.5));
            rx.push((hx * s) as f32);
            ry.push((hy * s) as f32);
            rc.push(floor3(PI_COL[kd.clamp(0, 2) as usize], 0.8));
            let fq = wd.pv.q[k_];
            let fa = if kd == pi0 { fq } else { 1 - fq };
            let (qx, qy) = ((hx + ox) * s, (hy + oy) * s);
            let (ax, ay) = ((hx - ox) * s, (hy - oy) * s);
            let (spq, r) = self.sprites.quark(cc as i64, 0, fq, si, 1, -1, false, c.v.show.letters, c.flav);
            let (spa, _) = self.sprites.quark(cc as i64, 1, fa, si, -1, -1, false, c.v.show.letters, c.flav);
            items.push((spq, (qx as i64 - r) as f32, (qy as i64 - r) as f32));
            items.push((spa, (ax as i64 - r) as f32, (ay as i64 - r) as f32));
        }
        add.segments(&a0, &b0, &a1, &b1, &cs, &[pyround(2.0 * c.ls).max(1) as f32]);
        if c.v.show.halos {
            let rpx = (sep + 6.0) * s;
            let seg = ((2.0 * PI * rpx / (5.0 * s)) as i64).max(8);
            add.rings(&rx, &ry, &vec![rpx as f32; pn], &rc, pyround(1.5 * c.ls).max(1) as f32, seg as f32, true);
        }
    }

    fn leptons(&mut self, add: &mut Layer, c: &Ctx, items: &mut Vec<(Image, f32, f32, f64)>) {
        let wd = &c.e.w;
        let m = wd.lep.n as usize;
        if m == 0 {
            return;
        }
        let s = c.s;
        let lq = table("LEPTON_Q");
        let bonds = if c.strings { lepton_bonds(c) } else { HashMap::new() };
        let (nub, numb, nutb) = (k("LE_NUB") as i64, k("LE_NUMB") as i64, k("LE_NUTB") as i64);
        for k_ in 0..m {
            let (lxk, lyk) = (c.f.lx[k_] * s, c.f.ly[k_] * s);
            if !c.on_stage(lxk, lyk, 24.0 * s) {
                continue;
            }
            let kd = wd.lep.k[k_];
            let dp = c.dbin(c.f.lz[k_]);
            if lq[kd as usize] == 0.0 {
                if !c.v.show.neutrinos {
                    continue;
                }
                let [vx, vy, vz] = c.f.lv[k_];
                let vxy = vx.hypot(vy) + 1e-9;
                let vm = (vxy * vxy + vz * vz).sqrt() + 1e-9;
                let lt = depth_light(dp);
                let l = 16.0 * s * (vxy / vm).max(0.15) * depth_size(dp);
                let (ux, uy) = (vx / vxy, vy / vxy);
                for j in 0..3 {
                    let (f0, f1) = (j as f64 / 3.0, (j + 1) as f64 / 3.0);
                    let col = scaled(NEUTRINO, 0.55 * lt * (1.0 - f0));
                    add.line([col[0], col[1], col[2], 255.0], [(lxk - ux * l * f0) as f32, (lyk - uy * l * f0) as f32],
                             [(lxk - ux * l * f1) as f32, (lyk - uy * l * f1) as f32], pyround(c.ls).max(1) as f32);
                }
                let (core, glow) = (0.9 * s / c.spr_f, 3.2 * s / c.spr_f);
                let (sp, r) = self.sprites.lepton(NEUTRINO, core, glow, dp);
                items.push((sp, (lxk as i64 - r) as f32, (lyk as i64 - r) as f32, c.f.lz[k_]));
                if kd == nub || kd == numb || kd == nutb {
                    let col = scaled(NEUTRINO, 0.7 * lt);
                    add.circle([col[0], col[1], col[2], 255.0], [lxk as f32, lyk as f32], (2.2 * s) as f32, 1.0);
                }
            } else {
                if !c.v.show.leptons {
                    continue;
                }
                let col = lep_col(kd);
                if lq[kd as usize] < 0.0 && c.strings {
                    if let Some(&q) = bonds.get(&k_) {
                        let dx = wrap_h(c.f.lx[q] - c.f.lx[k_], c.w);
                        let dy = wrap_h(c.f.ly[q] - c.f.ly[k_], c.h);
                        add.line([70.0, 40.0, 90.0, 255.0], [lxk as f32, lyk as f32],
                                 [(lxk + dx * s) as f32, (lyk + dy * s) as f32], pyround(1.5 * c.ls).max(1) as f32);
                    }
                }
                let heavy = [4, 5, 8, 9].contains(&kd);
                let (core, glow) = (if heavy { 3.0 } else { 2.4 } * s / c.spr_f, if heavy { 7.5 } else { 6.0 } * s / c.spr_f);
                let (sp, r) = self.sprites.lepton(col, core, glow, dp);
                items.push((sp, (lxk as i64 - r) as f32, (lyk as i64 - r) as f32, c.f.lz[k_]));
            }
        }
    }

    fn draw_atoms(&mut self, gpu: &mut Gpu, add: &mut Layer, c: &Ctx, clouds: bool, photons: bool) {
        let a = &c.e.atoms;
        let s = c.s;
        let mut imgs: Vec<Image> = Vec::new();
        let mut idx: HashMap<(i64, i64, i64), usize> = HashMap::new();
        let (mut ks, mut xs, mut ys, mut sc) = (vec![], vec![], vec![], vec![]);
        if clouds {
            for b in &a.at.be {
                let kn = a.uid_nuc.get(&b.uid).copied().unwrap_or(-1);
                if kn < 0 {
                    continue;
                }
                let kn = kn as usize;
                let (cx, cy) = (c.f.nucx[kn] * s, c.f.nucy[kn] * s);
                let heavy = b.kd == 4 || b.kd == 5;
                let rr = (a.nuc[kn].5 + if heavy { 2.0 } else { 11.0 } * (b.n as f64).powf(1.5)) * s;
                let lobes: Vec<(f64, f64, f64, i64)> = if b.l == 0 {
                    vec![(0.0, 0.0, rr, if b.n > 1 { 1 } else { 0 })]
                } else {
                    let m = if b.l < 3 { 2 * b.l } else { 6 };
                    let lr = rr * if b.l == 1 { 0.62 } else { 0.5 };
                    (0..m).map(|j| {
                        let an = b.ang + 2.0 * PI * j as f64 / m as f64;
                        (an.cos() * (rr - lr), an.sin() * (rr - lr), lr, 0)
                    }).collect()
                };
                for (ox, oy, rl, kd) in lobes {
                    let r = (rl as i64).max(2);
                    let rc = r.min(48);
                    let key = (kd, rc, b.kd);
                    let ki = *idx.entry(key).or_insert_with(|| {
                        imgs.push(self.sprites.blob(kd, rc, b.kd));
                        imgs.len() - 1
                    });
                    let (x_, y_) = ((cx + ox) as i64 - r, (cy + oy) as i64 - r);
                    ks.push(ki);
                    xs.push((x_ + r - rc) as f32);
                    ys.push((y_ + r - rc) as f32);
                    sc.push(((2 * r + 1) as f64 / (2 * rc + 1) as f64) as f32);
                }
            }
        }
        if !ks.is_empty() {
            let refs: Vec<&Image> = imgs.iter().collect();
            add.sprites(gpu, &refs, &ks, &xs, &ys, Blend::Add, &sc);
        }
        if photons && !a.at.ap.is_empty() {
            let na = a.at.ap.len();
            let lam: Vec<f64> = a.at.ap.iter().map(|p| ((1239.84 / p.ev).sqrt() / 2.2).clamp(3.0, 14.0)).collect();
            let n3: Vec<[f64; 3]> =
                a.at.ap.iter().map(|p| if c.pj.is_some() { c.rv([p.ux, p.uy, p.uz]) } else { [p.ux, p.uy, 0.0] }).collect();
            let cols: Vec<Rgb> = a.at.ap.iter().map(|p| wavelength_color(p.ev)).collect();
            photon_waves(add, c, &c.f.apx, &c.f.apy, &n3, &vec![16.0; na], &lam, &vec![3.0; na], &cols, &vec![1.0; na],
                         &vec![1.0; na], 1.4);
        }
    }

    fn particles(&mut self, gpu: &mut Gpu, st: &mut Layer, c: &Ctx, pv: Vec<(Image, f32, f32)>,
                 lep: Vec<(Image, f32, f32, f64)>) {
        let wd = &c.e.w;
        let n = wd.n;
        let s = c.s;
        let mut imgs: Vec<Image> = Vec::new();
        let mut sfac: Vec<f32> = Vec::new();
        // (sprite, x, y, z)
        let mut parts: Vec<(usize, f32, f32, f64)> = Vec::new();
        let mut nparts = 0;
        let mut first_len = 0;
        if n > 0 && c.v.show.quarks {
            let mut cache: HashMap<(i64, i64, i64, i64, i64), (usize, i64)> = HashMap::new();
            let si = icon_scale(s) / c.icon_f;
            let zd = draw_depth(c);
            for i in 0..n {
                let (cc, a) = (wd.q.c[i], wd.q.a[i]);
                let (fl, spin) = if c.flav { (wd.q.fl[i], if wd.q.sp[i] > 0 { 1 } else { -1 }) } else { (0, 0) };
                let dp = if c.d > 0.0 { c.dbin(c.f.z[i]) } else { -1 };
                let key = (cc, a, fl, spin, dp);
                let (ki, r) = *cache.entry(key).or_insert_with(|| {
                    let (img, r) = self.sprites.quark(cc, a, fl, si, spin, dp, false, c.v.show.letters, c.flav);
                    imgs.push(img);
                    sfac.push(c.icon_f as f32);
                    (imgs.len() - 1, r)
                });
                parts.push((ki, ((c.f.x[i] * s) as i64 - r) as f32, ((c.f.y[i] * s) as i64 - r) as f32, zd[i]));
            }
            nparts += 1;
            first_len = n;
        }
        if !pv.is_empty() {
            for (img, x, y) in pv {
                imgs.push(img);
                sfac.push(c.icon_f as f32);
                parts.push((imgs.len() - 1, x, y, 0.5 * c.d));
            }
            nparts += 1;
        }
        if !lep.is_empty() {
            for (img, x, y, z) in lep {
                imgs.push(img);
                sfac.push(c.spr_f as f32);
                parts.push((imgs.len() - 1, x, y, z));
            }
            nparts += 1;
        }
        if parts.is_empty() {
            return;
        }
        if c.d > 0.0 && nparts + (first_len > 1) as usize > 1 {
            parts.sort_by(|a, b| a.3.partial_cmp(&b.3).unwrap_or(std::cmp::Ordering::Equal));
        }
        let refs: Vec<&Image> = imgs.iter().collect();
        let ki: Vec<usize> = parts.iter().map(|p| p.0).collect();
        let xs: Vec<f32> = parts.iter().map(|p| p.1).collect();
        let ys: Vec<f32> = parts.iter().map(|p| p.2).collect();
        let sc: Vec<f32> = ki.iter().map(|&k| sfac[k]).collect();
        st.sprites(gpu, &refs, &ki, &xs, &ys, Blend::Alpha, &sc);
    }

    fn draw_sea(&mut self, gpu: &mut Gpu, add: &mut Layer, c: &Ctx) -> bool {
        let Some((ids, cx, cy, rad)) = sea_hadrons(c) else { return false };
        let t = c.e.w.t;
        let s = c.s;
        let zf = (s / SEA_S).max(1.0);
        let lz = zf.log2();
        let nslot = (12.0f64).min(2.0 + 3.0 * lz) as i64;
        let per = 24.0 / zf.sqrt();
        let rq = 3.6 * icon_scale(s) * SEA_K / zf.powf(0.15);
        let lw = pyround(0.28 * c.ls).max(1);
        let (fu, fd, fs) = (0i64, 1i64, 2i64);
        let mut fer: Vec<(i64, bool, f64, f64, f64, f64)> = Vec::new();
        let (mut gx, mut gy, mut gex, mut gey, mut gb) = (vec![], vec![], vec![], vec![], vec![]);
        let tone_line = |add: &mut Layer, pts: &[[f32; 2]], b: f64| {
            if b > 0.02 && pts.len() > 1 {
                let tc = tone(0.45 * b);
                add.lines([tc[0], tc[1], tc[2], 255.0], false, pts, lw as f32);
            }
        };
        for slot in 0..nslot {
            for k_ in 0..ids.len() {
                let id = ids[k_];
                let ph = t / per + (id.wrapping_mul(2654435761).wrapping_add(slot * 40503)).rem_euclid(1000) as f64 / 1000.0;
                let cyc = ph.floor() as i64;
                let u = ph - cyc as f64;
                let hh = (id.wrapping_mul(73856093).wrapping_add(slot * 19349663).wrapping_add(cyc.wrapping_mul(83492791)))
                    & 0x7fffffff;
                let ang = (hh % 6283) as f64 / 1000.0;
                let off = (((hh >> 13) % 1000) as f64 / 1000.0).sqrt() * rad[k_] * 0.85;
                let fr = (hh >> 21) % 10;
                let fl = if fr < 4 { fu } else if fr < 8 { fd } else { fs };
                let span = if fl == fs { 0.6 } else { 1.0 };
                if u >= 0.6 * span {
                    continue;
                }
                let uk = u / span;
                let life = (PI * uk / 0.6).sin();
                let r = rq * if fl == fs { 0.72 } else { 1.0 };
                let x0 = (cx[k_] + off * ang.cos()) * s;
                let y0 = (cy[k_] + off * ang.sin()) * s;
                if slot % 3 == 2 {
                    let l = 7.0 * r * (0.5 + 0.5 * life);
                    let a2 = ang + 0.7;
                    gx.push(x0 - 0.5 * l * a2.cos());
                    gy.push(y0 - 0.5 * l * a2.sin());
                    gex.push(l * a2.cos());
                    gey.push(l * a2.sin());
                    gb.push(life);
                    continue;
                }
                let big_r = (0.35 + life) * 2.3 * r;
                let rot = ang + 2.5 * uk;
                let pts: Vec<[f32; 2]> = (0..49).map(|j| {
                    let th = 2.0 * PI * j as f64 / 48.0;
                    [(x0 + big_r * th.cos()) as f32, (y0 + big_r * th.sin()) as f32]
                }).collect();
                tone_line(add, &pts, life);
                let (ca, sa) = (big_r * rot.cos(), big_r * rot.sin());
                fer.push((fl, false, r, x0 + ca, y0 + sa, life));
                fer.push((fl, true, r, x0 - ca, y0 - sa, life));
            }
        }
        // (Python loops slot-major and hadron-minor in the same order)
        if !gx.is_empty() {
            let nn = gx.len();
            let c1 = vec![GHOST; nn];
            let c2 = vec![[GHOST[0] * 0.72, GHOST[1] * 0.72, GHOST[2] * 0.72]; nn];
            let lt: Vec<f64> = gb.iter().map(|b| 0.55 * b.clamp(0.0, 1.0)).collect();
            let size = 0.42 * zf.powf(-0.15).clamp(0.6, 1.6);
            gluon_curls(CurlTo::Add(add), c.ls, t, &gx, &gy, &gex, &gey, &c1, &c2, &lt,
                        &CurlOpts { ends: true, size, flow: true, duty: 0.5, ..Default::default() });
        }
        self.ghost_fermions(gpu, add, &fer);
        true
    }

    fn ghost_fermions(&mut self, gpu: &mut Gpu, add: &mut Layer, items: &[(i64, bool, f64, f64, f64, f64)]) {
        for &(f, anti, r, x, y, b) in items {
            if b <= 0.02 {
                continue;
            }
            let (img, big_r) = self.sprites.ghost(f, anti, r, b, false);
            add.sprites(gpu, &[&img], &[0], &[(x as i64 - big_r) as f32], &[(y as i64 - big_r) as f32], Blend::Add, &[1.0]);
        }
    }

    /// App.draw_swap_curls (SWAP_STYLE bow: solid over the stage); returns the
    /// quarks whose cores go on top again.
    fn draw_swap_curls(&mut self, st: &mut Layer, c: &Ctx) -> Vec<usize> {
        let wd = &c.e.w;
        let n = wd.n;
        let g = wd.gl.n as usize;
        let life = c.p("glLife");
        let mut idx = Vec::new();
        for q in 0..g {
            if (wd.gl.a[q] as usize) < n && (wd.gl.b[q] as usize) < n && wd.gl.a[q] >= 0 && wd.gl.b[q] >= 0 {
                idx.push(q);
            }
        }
        if idx.is_empty() {
            return vec![];
        }
        let ga: Vec<usize> = idx.iter().map(|&q| wd.gl.a[q] as usize).collect();
        let gb: Vec<usize> = idx.iter().map(|&q| wd.gl.b[q] as usize).collect();
        let m = ga.len();
        let alpha: Vec<f64> = idx.iter().map(|&q| (1.0 - wd.gl.t[q] / life).clamp(0.0, 1.0)).collect();
        let oa: Vec<i64> = idx.iter().map(|&q| wd.gl.ca[q]).collect();
        let ob: Vec<i64> = idx.iter().map(|&q| wd.gl.cb[q]).collect();
        let aa: Vec<i64> = ga.iter().map(|&i| wd.q.a[i]).collect();
        let ab: Vec<i64> = gb.iter().map(|&i| wd.q.a[i]).collect();
        let ua: Vec<i64> = ga.iter().map(|&i| wd.q.uid[i]).collect();
        let ub: Vec<i64> = gb.iter().map(|&i| wd.q.uid[i]).collect();
        let mut ca_now: Vec<i64> = ga.iter().map(|&i| wd.q.c[i]).collect();
        let mut cb_now: Vec<i64> = gb.iter().map(|&i| wd.q.c[i]).collect();
        let mut nxt: HashMap<i64, i64> = HashMap::new();
        for k_ in (0..m).rev() {
            ca_now[k_] = *nxt.get(&ua[k_]).unwrap_or(&ca_now[k_]);
            cb_now[k_] = *nxt.get(&ub[k_]).unwrap_or(&cb_now[k_]);
            nxt.insert(ua[k_], oa[k_]);
            nxt.insert(ub[k_], ob[k_]);
        }
        let mut new_memo = HashMap::new();
        let mut seen: HashMap<(i64, i64, i64, i64), i64> = HashMap::new();
        let mut bowv = vec![0.0; m];
        for k_ in 0..m {
            let key = (ua[k_], ub[k_], oa[k_], ob[k_]);
            let cnt = seen.entry(key).or_insert(0);
            *cnt += 1;
            let key5 = (key.0, key.1, key.2, key.3, *cnt);
            let v = match self.swap_memo.get(&key5) {
                Some(&v) => v,
                None => {
                    let r0 = self.bow_rng.random();
                    let r1 = self.bow_rng.random();
                    (0.2 + 0.2 * r0) * if r1 < 0.5 { 1.0 } else { -1.0 }
                }
            };
            new_memo.insert(key5, v);
            bowv[k_] = v;
        }
        self.swap_memo = new_memo;
        let both_anti: Vec<bool> = (0..m).map(|k_| aa[k_] > 0 && ab[k_] > 0).collect();
        // color flow: a -> b carries a's old color, b -> a b's old color
        let mut c_ab = vec![0i64; m];
        let mut c_ba = vec![0i64; m];
        for k_ in 0..m {
            c_ab[k_] = if aa[k_] == 0 { oa[k_] } else if ab[k_] == 0 { cb_now[k_] } else { ob[k_] };
            c_ba[k_] = if ab[k_] == 0 { ob[k_] } else if aa[k_] == 0 { ca_now[k_] } else { oa[k_] };
            if aa[k_] == 0 && ab[k_] == 0 {
                c_ab[k_] = oa[k_];
                c_ba[k_] = ob[k_];
            }
        }
        let s = c.s;
        let trim = 0.5 * 3.6 * icon_scale(s) / s;
        let (mut x0, mut y0, mut exv, mut eyv, mut c1, mut c2, mut lt, mut a1, mut a2, mut lo, mut bw) =
            (vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        let mut ends = Vec::new();
        for k_ in 0..m {
            let (i, j) = (ga[k_], gb[k_]);
            let dx = wrap_round(c.f.x[j] - c.f.x[i], c.w);
            let dy = wrap_round(c.f.y[j] - c.f.y[i], c.h);
            let ra = trim * depth_size(c.dbin(c.f.z[i]));
            let rb = trim * depth_size(c.dbin(c.f.z[j]));
            let d = dx.hypot(dy).max(1e-9);
            if d <= ra + rb + 0.5 {
                continue;
            }
            let (f0, f1) = (ra / d, 1.0 - rb / d);
            x0.push((c.f.x[i] + f0 * dx) * s);
            y0.push((c.f.y[i] + f0 * dy) * s);
            exv.push((f1 - f0) * dx * s);
            eyv.push((f1 - f0) * dy * s);
            c1.push(COL[c_ab[k_] as usize]);
            c2.push(COL[c_ba[k_] as usize]);
            a1.push(ACOL[c_ba[k_] as usize]);
            a2.push(ACOL[c_ab[k_] as usize]);
            lo.push(both_anti[k_]);
            lt.push(alpha[k_]);
            bw.push(bowv[k_] * if (aa[k_] > 0) != (ab[k_] > 0) { 1.0 } else { 0.0 });
            ends.push(i);
            ends.push(j);
        }
        if x0.is_empty() {
            return vec![];
        }
        let nv = x0.len();
        let ones = vec![1.0; nv];
        let mones = vec![-1.0; nv];
        let o = CurlOpts { ends: true, size: 1.4, flow: true, duty: 0.5, taper: 0.15,
                           alt: Some((&a1, &a2, &ones, &mones)), alt_lo: Some(&lo), alt_hi: Some(&lo), bow: Some(&bw),
                           ..Default::default() };
        gluon_curls(CurlTo::Solid(st), c.ls, wd.t, &x0, &y0, &exv, &eyv, &c1, &c2, &lt, &o);
        ends.sort_unstable();
        ends.dedup();
        ends
    }

    fn redraw_cores(&mut self, gpu: &mut Gpu, st: &mut Layer, c: &Ctx, idx: &[usize]) {
        let wd = &c.e.w;
        let mut idx = idx.to_vec();
        if c.d > 0.0 {
            idx.sort_by(|&a, &b| c.f.z[a].partial_cmp(&c.f.z[b]).unwrap_or(std::cmp::Ordering::Equal));
        }
        let si = icon_scale(c.s) / c.icon_f;
        let mut imgs: Vec<Image> = Vec::new();
        let mut cache: HashMap<(i64, i64, i64, i64, i64), (usize, i64)> = HashMap::new();
        let (mut ks, mut xs, mut ys) = (vec![], vec![], vec![]);
        for &i in &idx {
            let dp = if c.d > 0.0 { c.dbin(c.f.z[i]) } else { -1 };
            let key = (wd.q.c[i], wd.q.a[i], if c.flav { wd.q.fl[i] } else { 0 },
                       if c.flav { if wd.q.sp[i] > 0 { 1 } else { -1 } } else { 0 }, dp);
            let (k_, r) = *cache.entry(key).or_insert_with(|| {
                let (img, r) = self.sprites.quark(key.0, key.1, key.2, si, key.3, dp, true, c.v.show.letters, c.flav);
                imgs.push(img);
                (imgs.len() - 1, r)
            });
            ks.push(k_);
            xs.push(((c.f.x[i] * c.s) as i64 - r) as f32);
            ys.push(((c.f.y[i] * c.s) as i64 - r) as f32);
        }
        let refs: Vec<&Image> = imgs.iter().collect();
        st.sprites(gpu, &refs, &ks, &xs, &ys, Blend::Alpha, &[c.icon_f as f32]);
    }
}

fn fmt_g2(v: f64) -> String {
    // Python f"{v:.2g}"
    if v == 0.0 {
        return "0".into();
    }
    let e = v.abs().log10().floor() as i32;
    if !(-4..2).contains(&e) {
        let s = format!("{:.1e}", v);
        return s.replace("e", "e+");
    }
    let dec = (1 - e).max(0) as usize;
    let s = format!("{:.*}", dec, v);
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
}

/// kernels.halo_geometry: center and radius of each cluster (view coords).
fn halo_geometry(c: &Ctx, label: &[i64], first: &[i64], ncl: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let wd = &c.e.w;
    let n = wd.n;
    let (x, y, z) = (&c.f.x, &c.f.y, &c.f.z);
    let (mut sx, mut sy, mut sz, mut cnt) = (vec![0.0; ncl], vec![0.0; ncl], vec![0.0; ncl], vec![0i64; ncl]);
    let wz = |d: f64| if c.d <= 0.0 { 0.0 } else { kwrap(d, c.dw) };
    for i in 0..n {
        let l = label[i] as usize;
        let p0 = first[l] as usize;
        sx[l] += kwrap(x[i] - x[p0], c.w);
        sy[l] += kwrap(y[i] - y[p0], c.h);
        sz[l] += wz(z[i] - z[p0]);
        cnt[l] += 1;
    }
    let (mut cx, mut cy, mut cz, mut rad) = (vec![0.0; ncl], vec![0.0; ncl], vec![0.0; ncl], vec![0.0f64; ncl]);
    for l in 0..ncl {
        let p0 = first[l] as usize;
        let cn = cnt[l].max(1) as f64;
        cx[l] = x[p0] + sx[l] / cn;
        cy[l] = y[p0] + sy[l] / cn;
        cz[l] = z[p0] + sz[l] / cn;
    }
    for i in 0..n {
        let l = label[i] as usize;
        let dx = kwrap(x[i] - cx[l], c.w);
        let dy = kwrap(y[i] - cy[l], c.h);
        let dz = wz(z[i] - cz[l]);
        rad[l] = rad[l].max((dx * dx + dy * dy + dz * dz).sqrt());
    }
    (cx, cy, rad)
}

#[allow(clippy::too_many_arguments)]
fn gl_halos(st: &mut Layer, add: &mut Layer, c: &Ctx, show_k: &[bool], kinds: &[i64], cx: &[f64], cy: &[f64],
            rad: &[f64], lw: f32) {
    let s = c.s;
    let (kmulti, kmes) = (k("K_MULTI") as i64, k("K_MESON") as i64);
    let gold = [255.0, 198.0, 92.0];
    for l in 0..show_k.len() {
        if !show_k[l] {
            continue;
        }
        let kd = kinds[l];
        let rpx = (rad[l] + 7.0) * s;
        let nuc = kd == kmulti;
        let (px, py) = ((cx[l] * s) as f32, (cy[l] * s) as f32);
        st.halos(&[px], &[py], (0.2 * rpx) as f32, (1.25 * rpx) as f32, if nuc { gold } else { [255.0; 3] },
                 if nuc { 0.16 } else { 0.10 });
        let col = if nuc { floor3(gold, 0.55) } else if kd == kmes { floor3([200.0, 220.0, 255.0], 0.45) } else { floor3([255.0; 3], 0.35) };
        if kd == kmes {
            let seg = ((2.0 * PI * rpx / (6.0 * s)) as i64).max(8);
            add.rings(&[px], &[py], &[rpx as f32], &[col], lw, seg as f32, true);
        } else {
            add.rings(&[px], &[py], &[rpx as f32], &[col], lw, 0.0, false);
        }
    }
}

fn ring_color(bar: bool, sb: i64) -> Rgb {
    scaled(species_col(bar, sb), if bar { 0.55 } else { 0.8 })
}

/// A hadron's color by species (baryons: p white, n blue, Δ pink, strange
/// green, charm orange, bottom rose; mesons: π, ρ colors, then by flavor).
fn species_col(bar: bool, sb: i64) -> Rgb {
    if bar {
        let hv = table("BAR_HV");
        let sb = sb.clamp(0, hv.len() as i64 - 1);
        let h = hv[sb as usize] as i64;
        let col = if sb < k("SB_DELTA") as i64 {
            if sb == 0 { PROTON } else { NEUTRON }
        } else if sb <= k("SB_DM") as i64 {
            DELTA
        } else if h & 4 != 0 {
            BOTTOM
        } else if h & 2 != 0 {
            CHARM
        } else {
            STRANGE
        };
        col
    } else {
        let hv = table("MES_HV");
        let sb = sb.clamp(0, hv.len() as i64 - 1);
        let h = hv[sb as usize] as i64;
        let col = meson_col(sb as usize).unwrap_or(if h & 4 != 0 {
            BOTTOM
        } else if h & 2 != 0 {
            CHARM
        } else if h & 1 != 0 {
            STRANGE
        } else {
            [200.0, 200.0, 210.0]
        });
        col
    }
}

#[allow(clippy::too_many_arguments)]
fn gl_nucleon_rings(add: &mut Layer, c: &Ctx, sel: &[usize], kinds: &[i64], subs: &[i64], cx: &[f64], cy: &[f64],
                    rad: &[f64]) {
    let s = c.s;
    let w = pyround(1.5 * c.ls).max(1) as f32;
    let kmes = k("K_MESON") as i64;
    for &l in sel {
        let rpx = (rad[l] + 6.0) * s;
        let (px, py) = (cx[l] * s, cy[l] * s);
        if !c.on_stage(px, py, rpx) {
            continue;
        }
        let mes = kinds[l] == kmes;
        let col = ring_color(!mes, subs[l]);
        if mes {
            let seg = ((2.0 * PI * rpx / (5.0 * s)) as i64).max(8);
            add.rings(&[px as f32], &[py as f32], &[rpx as f32], &[col], w, seg as f32, true);
        } else {
            add.rings(&[px as f32], &[py as f32], &[rpx as f32], &[col], w, 0.0, false);
        }
    }
}

/// NuclearDecays.rings: (x, y, r) of every group of 2+ baryons (or 2+
/// antibaryons) linked closer than R_NUC.
fn nuclear_rings(c: &Ctx) -> Vec<(f64, f64, f64)> {
    const R_NUC: f64 = 45.0;
    let wd = &c.e.w;
    let n = wd.n;
    let hg = &wd.q.hg[..n];
    let mut ids: Vec<usize> = (0..n).collect();
    ids.sort_by_key(|&i| hg[i]);
    let mut bars: [Vec<[usize; 3]>; 2] = [vec![], vec![]];
    let mut q = 0;
    while q < n {
        let hh = hg[ids[q]];
        let mut r = q;
        while r < n && hg[ids[r]] == hh {
            r += 1;
        }
        if hh >= 0 && r - q == 3 {
            let m = [ids[q], ids[q + 1], ids[q + 2]];
            bars[(wd.q.a[m[0]] == 1) as usize].push(m);
        }
        q = r;
    }
    let dz = |d: f64| if c.d <= 0.0 { 0.0 } else { wrap_h(d, c.dw) };
    let rel = |d: [f64; 3]| [wrap_h(d[0], c.w), wrap_h(d[1], c.h), dz(d[2])];
    let mut out = Vec::new();
    for sel in &bars {
        if sel.len() < 2 {
            continue;
        }
        let cen: Vec<[f64; 3]> = sel.iter().map(|m| {
            let (x0, y0, z0) = (c.f.x[m[0]], c.f.y[m[0]], c.f.z[m[0]]);
            let mut a = [0.0; 3];
            for &i in m {
                let r = rel([c.f.x[i] - x0, c.f.y[i] - y0, c.f.z[i] - z0]);
                a = [a[0] + r[0], a[1] + r[1], a[2] + r[2]];
            }
            [x0 + a[0] / 3.0, y0 + a[1] / 3.0, z0 + a[2] / 3.0]
        }).collect();
        let nn = cen.len();
        let mut comp = vec![-1i64; nn];
        let mut g = 0;
        for k0 in 0..nn {
            if comp[k0] >= 0 {
                continue;
            }
            comp[k0] = g;
            let mut stack = vec![k0];
            while let Some(j) = stack.pop() {
                for m in 0..nn {
                    let r = rel([cen[m][0] - cen[j][0], cen[m][1] - cen[j][1], cen[m][2] - cen[j][2]]);
                    if comp[m] < 0 && r[0] * r[0] + r[1] * r[1] + r[2] * r[2] < R_NUC * R_NUC {
                        comp[m] = g;
                        stack.push(m);
                    }
                }
            }
            g += 1;
        }
        for qg in 0..g {
            let ks: Vec<usize> = (0..nn).filter(|&k_| comp[k_] == qg).collect();
            if ks.len() < 2 {
                continue;
            }
            let c0 = cen[ks[0]];
            let rs: Vec<[f64; 3]> = ks.iter().map(|&k_| rel([cen[k_][0] - c0[0], cen[k_][1] - c0[1], cen[k_][2] - c0[2]])).collect();
            let na = rs.len() as f64;
            let cm = [rs.iter().map(|r| r[0]).sum::<f64>() / na, rs.iter().map(|r| r[1]).sum::<f64>() / na];
            let rms = (rs.iter().map(|r| (r[0] - cm[0]).powi(2) + (r[1] - cm[1]).powi(2)).sum::<f64>() / na).sqrt();
            out.push((c0[0] + cm[0], c0[1] + cm[1], 1.58 * rms + 9.0));
        }
    }
    out
}

/// App.draw_hadron_strings (GPU)
fn draw_hadron_strings(add: &mut Layer, c: &Ctx) {
    let wd = &c.e.w;
    let n = wd.n;
    let s = c.s;
    let hg = &wd.q.hg[..n];
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| hg[i]);
    let wid = pyround(2.5 * c.ls).max(1) as f32;
    let bonded: std::collections::HashSet<i64> = wd.bonds.iter().flat_map(|b| [b.0, b.1]).collect();
    let leg = |k_: usize| scaled(if k_ < 3 { COL[k_] } else { ACOL[k_ - 3] }, 0.55);
    let (mut a0, mut b0, mut a1, mut b1, mut cs) = (vec![], vec![], vec![], vec![], vec![]);
    let mut q = 0;
    while q < n {
        let hh = hg[order[q]];
        let mut r = q;
        while r < n && hg[order[r]] == hh {
            r += 1;
        }
        let sz = r - q;
        if hh >= 0 && (sz == 2 || sz == 3) {
            let f0 = order[q];
            let rx: Vec<f64> = (q..r).map(|j| wrap_round(c.f.x[order[j]] - c.f.x[f0], c.w)).collect();
            let ry: Vec<f64> = (q..r).map(|j| wrap_round(c.f.y[order[j]] - c.f.y[f0], c.h)).collect();
            let gx = rx.iter().sum::<f64>() / sz as f64;
            let gy = ry.iter().sum::<f64>() / sz as f64;
            for (t, j) in (q..r).enumerate() {
                let i = order[j];
                if bonded.contains(&wd.q.uid[i]) {
                    continue;
                }
                let (ax, ay) = ((c.f.x[f0] + rx[t]) * s, (c.f.y[f0] + ry[t]) * s);
                let (bx, by) = ((c.f.x[f0] + gx) * s, (c.f.y[f0] + gy) * s);
                if !(c.on_stage(ax, ay, wid as f64) || c.on_stage(bx, by, wid as f64)) {
                    continue;
                }
                a0.push(ax as f32);
                b0.push(ay as f32);
                a1.push(bx as f32);
                b1.push(by as f32);
                cs.push(leg((wd.q.c[i] + 3 * wd.q.a[i]) as usize));
            }
        }
        q = r;
    }
    add.segments(&a0, &b0, &a1, &b1, &cs, &[wid]);
    // loose color: a thin line toward the partner its string pulls it to
    let u: Vec<usize> = (0..n).filter(|&i| hg[i] < 0).collect();
    if u.len() >= 2 && u.len() <= 600 {
        let (cvx, cvy) = (table("CVX"), table("CVY"));
        let w1 = pyround(1.2 * c.ls).max(1) as f32;
        let (mut a0, mut b0, mut a1, mut b1, mut cs) = (vec![], vec![], vec![], vec![], vec![]);
        for &i in &u {
            let sg = if wd.q.a[i] > 0 { -1.0 } else { 1.0 };
            let (vxi, vyi) = (sg * cvx[wd.q.c[i] as usize], sg * cvy[wd.q.c[i] as usize]);
            let mut best = (f64::INFINITY, 0.0, 0.0);
            for &j in &u {
                if j == i {
                    continue;
                }
                let sj = if wd.q.a[j] > 0 { -1.0 } else { 1.0 };
                let kk = -(vxi * sj * cvx[wd.q.c[j] as usize] + vyi * sj * cvy[wd.q.c[j] as usize]);
                if kk <= 0.01 {
                    continue;
                }
                let dx = wrap_round(c.f.x[j] - c.f.x[i], c.w);
                let dy = wrap_round(c.f.y[j] - c.f.y[i], c.h);
                let d2 = dx * dx + dy * dy;
                if d2 < best.0 {
                    best = (d2, dx, dy);
                }
            }
            if !best.0.is_finite() {
                continue;
            }
            let (x0, y0) = (c.f.x[i] * s, c.f.y[i] * s);
            a0.push(x0 as f32);
            b0.push(y0 as f32);
            a1.push((x0 + 0.5 * best.1 * s) as f32);
            b1.push((y0 + 0.5 * best.2 * s) as f32);
            cs.push(floor3(if wd.q.a[i] > 0 { ACOL } else { COL }[wd.q.c[i] as usize], 0.3));
        }
        add.segments(&a0, &b0, &a1, &b1, &cs, &[w1]);
    }
}

/// App.kink_legs + draw_kinks (KINK_FLOW)
fn draw_kinks(add: &mut Layer, c: &Ctx) {
    let wd = &c.e.w;
    let n = wd.n;
    let s = c.s;
    let pos: HashMap<i64, usize> = (0..n).map(|i| (wd.q.uid[i], i)).collect();
    let hg = &wd.q.hg[..n];
    // (x0, y0, x1, y1, z, out_of_kink, c_in, c_out, far_anti)
    let mut legs: Vec<(f64, f64, f64, f64, f64, bool, usize, usize, bool)> = Vec::new();
    for &(ua, ub) in &wd.bonds {
        let (Some(&i0), Some(&j0)) = (pos.get(&ua), pos.get(&ub)) else { continue };
        let (mut i, mut j) = (i0, j0);
        if wd.q.a[i] == 0 && wd.q.a[j] != 0 {
            std::mem::swap(&mut i, &mut j);
        }
        let dx = wrap_round(c.f.x[j] - c.f.x[i], c.w);
        let dy = wrap_round(c.f.y[j] - c.f.y[i], c.h);
        let (kx, ky) = (c.f.x[i] + 0.5 * dx, c.f.y[i] + 0.5 * dy);
        let kz = 0.5 * (c.f.z[i] + c.f.z[j]);
        let ci = (wd.q.c[i].rem_euclid(3)) as usize;
        let cj = (wd.q.c[j].rem_euclid(3)) as usize;
        for (qq, is_cc) in [(i, false), (j, true)] {
            let hh = hg[qq];
            if hh < 0 {
                continue;
            }
            let mem: Vec<usize> = (0..n).filter(|&m| hg[m] == hh && m != qq).collect();
            if mem.is_empty() {
                continue;
            }
            let ln = mem.len() as f64;
            let ex = mem.iter().map(|&m| wrap_round(c.f.x[m] - kx, c.w)).sum::<f64>() / ln;
            let ey = mem.iter().map(|&m| wrap_round(c.f.y[m] - ky, c.h)).sum::<f64>() / ln;
            let f = ln / (ln + 1.0);
            let far = mem.iter().map(|&m| wd.q.a[m]).sum::<i64>() * 2 > mem.len() as i64;
            // fc is cc: the leg of the quark half (j)
            legs.push((kx, ky, kx + f * ex, ky + f * ey, kz, is_cc, ci, cj, far));
        }
    }
    if legs.is_empty() {
        return;
    }
    let (mut x0, mut y0, mut ex, mut ey, mut lt, mut cin, mut cout, mut d, mut far, mut ain, mut aout) =
        (vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    for l in &legs {
        let (a, b, cc, dd) = (l.0 * s, l.1 * s, l.2 * s, l.3 * s);
        let (exx, eyy) = (cc - a, dd - b);
        if exx.hypot(eyy) <= 1.0 {
            continue;
        }
        x0.push(a);
        y0.push(b);
        ex.push(exx);
        ey.push(eyy);
        lt.push(depth_light(c.dbin(l.4)));
        cin.push(COL[l.6]);
        cout.push(COL[l.7]);
        ain.push(ACOL[l.6]);
        aout.push(ACOL[l.7]);
        d.push(if l.5 { 1.0 } else { -1.0 });
        far.push(l.8);
    }
    if x0.is_empty() {
        return;
    }
    let md: Vec<f64> = d.iter().map(|v| -v).collect();
    let o = CurlOpts { flow: true, d1: Some(&d), d2: Some(&d), base: Some(0.42), duty: 0.5,
                       alt: Some((&ain, &aout, &md, &md)), alt_lo: Some(&far), alt_hi: Some(&far), ..Default::default() };
    gluon_curls(CurlTo::Add(add), c.ls, wd.t, &x0, &y0, &ex, &ey, &cin, &cout, &lt, &o);
}

/// App.photon_waves: plane wave with a soft glow under it.
#[allow(clippy::too_many_arguments)]
fn photon_waves(add: &mut Layer, c: &Ctx, x: &[f64], y: &[f64], n3: &[[f64; 3]], l: &[f64], lam: &[f64], amp: &[f64],
                col: &[Rgb], lt: &[f64], sz: &[f64], width: f64) {
    if x.is_empty() {
        return;
    }
    let (xx, yy, near, tp) = plane_waves(x, y, n3, l, lam, amp, 0.55 * c.e.w.t, None, 64);
    let s = c.s;
    let xs: Vec<f64> = xx.iter().map(|v| v * s).collect();
    let ys: Vec<f64> = yy.iter().map(|v| v * s).collect();
    let w: Vec<f64> = sz.iter().map(|z| width * c.ls.max(1.0) * z).collect();
    let cg: Vec<Rgb> = col.iter().map(|q| floor3(*q, 0.16)).collect();
    let w45: Vec<f64> = w.iter().map(|v| 4.5 * v).collect();
    draw_waves(add, &xs, &ys, &near, &tp, &cg, lt, &w45);
    draw_waves(add, &xs, &ys, &near, &tp, col, lt, &w);
}

fn draw_photons(add: &mut Layer, c: &Ctx) {
    let wd = &c.e.w;
    let m = wd.ph.n as usize;
    let hbar = k("HBAR");
    let (mut x, mut y, mut n3, mut l, mut lam, mut amp, mut lt, mut sz) = (vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    for i in 0..m {
        if !c.on_stage(c.f.phx[i] * c.s, c.f.phy[i] * c.s, 20.0 * c.s) {
            continue;
        }
        let [px, py, pz] = c.f.php[i];
        let pm = (px * px + py * py + pz * pz).sqrt() + 1e-12;
        let (lti, szi) = if c.d > 0.0 {
            let dp = c.dbin(c.f.phz[i]) as f64;
            (0.42 + 0.58 * ((dp + 0.5) / NDEPTH as f64).powf(0.8), 0.8 + 0.4 * (dp + 0.5) / NDEPTH as f64)
        } else {
            (1.0, 1.0)
        };
        x.push(c.f.phx[i]);
        y.push(c.f.phy[i]);
        n3.push([px / pm, py / pm, pz / pm]);
        l.push(16.0 * szi);
        lam.push((2.0 * PI * hbar / pm / 20.0).clamp(3.5, 10.0));
        amp.push(2.6 * szi);
        lt.push(lti);
        sz.push(szi);
    }
    photon_waves(add, c, &x, &y, &n3, &l, &lam, &amp, &[GAM], &lt, &sz, 1.0);
}

/// virtual photons: gray ghost plane waves between the charges
fn draw_virtual(add: &mut Layer, c: &Ctx) {
    let wd = &c.e.w;
    let n = wd.n;
    let pos: HashMap<i64, usize> = (0..n).map(|i| (wd.q.uid[i], i)).collect();
    let (mut hx, mut hy, mut n3, mut lam, mut amp) = (vec![], vec![], vec![], vec![], vec![]);
    for (gi, g) in wd.vg.iter().enumerate() {
        let mut ends = [(c.f.vg[gi][0], c.f.vg[gi][1]), (c.f.vg[gi][2], c.f.vg[gi][3])];
        for (q, e) in [&g.a, &g.b].into_iter().enumerate() {
            if !e.lepton {
                if let Some(&j) = pos.get(&e.id) {
                    ends[q] = (c.f.x[j], c.f.y[j]);
                }
            }
        }
        let ((xa, ya), (xb, yb)) = (ends[0], ends[1]);
        let dx = wrap_h(xb - xa, c.w);
        let dy = wrap_h(yb - ya, c.h);
        let dd = dx.hypot(dy) + 1e-9;
        let f = (g.age / g.life).min(1.0);
        hx.push(c.modx(xa + dx * f));
        hy.push(c.mody(ya + dy * f));
        n3.push([dx / dd, dy / dd, 0.0]);
        lam.push((dd / 4.0).clamp(3.0, 8.0));
        amp.push(0.55 * (0.3 * dd + 1.5).min(5.0));
    }
    let nv = hx.len();
    if nv == 0 {
        return;
    }
    let (xx, yy, near, tp) = plane_waves(&hx, &hy, &n3, &vec![6.0; nv], &lam, &amp, 0.55 * wd.t, None, 64);
    let xs: Vec<f64> = xx.iter().map(|v| v * c.s).collect();
    let ys: Vec<f64> = yy.iter().map(|v| v * c.s).collect();
    let w = 1.2 * c.ls.max(1.0);
    draw_waves(add, &xs, &ys, &near, &tp, &[tone(0.55)], &vec![1.0; nv], &vec![w; nv]);
}

fn draw_arrow(add: &mut Layer, c: &Ctx) {
    let wd = &c.e.w;
    let s = c.s;
    let arrow = if let Some(i) = c.v.kick.filter(|&i| i < wd.n) {
        Some((c.f.x[i], c.f.y[i], ACCENT))
    } else {
        c.v.aim.map(|(x, y, g)| {
            let (vx, vy) = c.to_view(x, y);
            (vx, vy, if g { GAM } else { ACCENT })
        })
    };
    let Some((ax, ay, col)) = arrow else { return };
    let (mut mx, mut my) = c.to_view(c.v.mouse_w.0, c.v.mouse_w.1);
    mx = ax + wrap_h(mx - ax, c.w);
    my = ay + wrap_h(my - ay, c.h);
    let c4 = [col[0], col[1], col[2], 255.0];
    let p0 = [(ax * s) as f32, (ay * s) as f32];
    let p1 = [(mx * s) as f32, (my * s) as f32];
    let w2 = pyround(2.0 * c.ls).max(1) as f32;
    add.line(c4, p0, p1, w2);
    add.circle(c4, p0, (10.0 * s) as f32, pyround(1.5 * c.ls).max(1) as f32);
    let (dx, dy) = ((p1[0] - p0[0]) as f64, (p1[1] - p0[1]) as f64);
    let dl = dx.hypot(dy);
    if dl > 8.0 {
        let (ux, uy) = (dx / dl, dy / dl);
        let hl = 9.0 * s.max(0.8);
        for sg in [1.0, -1.0] {
            add.line(c4, p1, [(p1[0] as f64 - hl * (ux - sg * 0.5 * uy)) as f32, (p1[1] as f64 - hl * (uy + sg * 0.5 * ux)) as f32], w2);
        }
    }
}

/// App.draw_depth: quark depths for the draw order, a meson's overlapping
/// pair sharing their mean depth (the quark just in front).
fn draw_depth(c: &Ctx) -> Vec<f64> {
    let wd = &c.e.w;
    let n = wd.n;
    let mut z: Vec<f64> = c.f.z.clone();
    if n < 2 || !c.strings {
        return z;
    }
    let lab = &wd.q.hg[..n];
    let mut o: Vec<usize> = (0..n).collect();
    o.sort_by_key(|&i| lab[i]);
    let r = 3.6 * icon_scale(c.s) / c.s;
    let mut pairs = Vec::new();
    for j in 0..n - 1 {
        let (i0, i1) = (o[j], o[j + 1]);
        if lab[i0] == lab[i1] && lab[i1] >= 0 {
            let dx = wrap_h(c.f.x[i1] - c.f.x[i0], c.w);
            let dy = wrap_h(c.f.y[i1] - c.f.y[i0], c.h);
            if dx.hypot(dy) < 2.0 * r {
                pairs.push((i0, i1));
            }
        }
    }
    let z0 = z.clone();
    let a = &wd.q.a;
    for (i0, i1) in pairs {
        let zm = 0.5 * (z0[i0] + z0[i1]);
        let eps = 1e-3;
        z[i0] = zm + if a[i0] > a[i1] { -eps } else if a[i0] < a[i1] { eps } else { 0.0 };
        z[i1] = zm + if a[i1] > a[i0] { -eps } else if a[i1] < a[i0] { eps } else { 0.0 };
    }
    z
}

/// Sim.lepton_bonds: negative lepton index -> the positive one it is bound to.
fn lepton_bonds(c: &Ctx) -> HashMap<usize, usize> {
    let wd = &c.e.w;
    let m = wd.lep.n as usize;
    let lq = table("LEPTON_Q");
    let lk = &wd.lep.k;
    let neg: Vec<usize> = (0..m).filter(|&i| lq[lk[i] as usize] < 0.0).collect();
    let pos: Vec<usize> = (0..m).filter(|&i| lq[lk[i] as usize] > 0.0).collect();
    let mut out = HashMap::new();
    if neg.is_empty() || pos.is_empty() {
        return out;
    }
    let me = c.p("mE");
    let ke = c.p("kEM");
    let (mmu, mtau, eps, ecore) = (k("M_MU"), k("M_TAU"), k("EPS_EM"), k("ECORE"));
    let mass = |kd: i64| if kd == 4 || kd == 5 { mmu } else if kd == 8 || kd == 9 { mtau } else { me };
    let dz = |d: f64| if c.d <= 0.0 { 0.0 } else { wrap_h(d, c.dw) };
    for &i in &neg {
        let mut best = (f64::INFINITY, 0);
        for &j in &pos {
            let dx = wrap_h(c.f.lx[j] - c.f.lx[i], c.w);
            let dy = wrap_h(c.f.ly[j] - c.f.ly[i], c.h);
            let dzz = dz(c.f.lz[j] - c.f.lz[i]);
            let d = (dx * dx + dy * dy + dzz * dzz).sqrt();
            if d < best.0 {
                best = (d, j);
            }
        }
        let (bd, j) = best;
        let (m1, m2) = (mass(lk[i]), mass(lk[j]));
        let v = -ke / (bd * bd + eps * eps).sqrt() + ecore * me * (1.0 / m1 + 1.0 / m2) / (bd * bd + 4.0);
        let (dvx, dvy, dvz) = (wd.lep.vx[j] - wd.lep.vx[i], wd.lep.vy[j] - wd.lep.vy[i], wd.lep.vz[j] - wd.lep.vz[i]);
        let en = v + 0.5 * (m1 * m2 / (m1 + m2)) * (dvx * dvx + dvy * dvy + dvz * dvz);
        if bd <= 50.0 && en < 0.0 {
            out.insert(i, j);
        }
    }
    out
}

/// App.sea_hadrons: ids, centers and radii of the visible hadrons.
fn sea_hadrons(c: &Ctx) -> Option<(Vec<i64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
    let wd = &c.e.w;
    let n = wd.n;
    let mut groups: std::collections::BTreeMap<i64, Vec<usize>> = Default::default();
    for i in 0..n {
        if wd.q.hg[i] >= 0 {
            groups.entry(wd.q.hg[i]).or_default().push(i);
        }
    }
    let (sw, sh) = (c.v.w as f64, c.v.h as f64);
    let (mut ids, mut cx, mut cy, mut rad) = (vec![], vec![], vec![], vec![]);
    for (id, mem) in groups {
        let f0 = mem[0];
        let cnt = mem.len() as f64;
        let rx: Vec<f64> = mem.iter().map(|&i| wrap_round(c.f.x[i] - c.f.x[f0], c.w)).collect();
        let ry: Vec<f64> = mem.iter().map(|&i| wrap_round(c.f.y[i] - c.f.y[f0], c.h)).collect();
        let mx = rx.iter().sum::<f64>() / cnt;
        let my = ry.iter().sum::<f64>() / cnt;
        let x = c.f.x[f0] + mx;
        let y = c.f.y[f0] + my;
        let m2 = rx.iter().zip(&ry).map(|(a, b)| a * a + b * b).sum::<f64>() / cnt;
        let r = ((m2 - mx * mx - my * my).max(0.0) + 1e-9).sqrt();
        let vis = x * c.s > -20.0 && x * c.s < sw + 20.0 && y * c.s > -20.0 && y * c.s < sh + 20.0 && mem.len() >= 2;
        if vis {
            ids.push(id);
            cx.push(x);
            cy.push(y);
            rad.push(r.clamp(2.0, 6.0));
        }
    }
    if ids.is_empty() { None } else { Some((ids, cx, cy, rad)) }
}

fn boson_col(name: &str) -> Rgb {
    match name {
        "Z" | "γ*/Z" => hexc(0x4fd1ff),
        "W⁺" | "W⁻" => hexc(0xff9f43),
        "H" => hexc(0xffd23f),
        _ if name.contains('ψ') => CHARM,
        _ if name.contains('Υ') => BOTTOM,
        _ => hexc(0xc8a0ff),
    }
}

/// App.draw_bosons
fn draw_bosons(st: &mut Layer, c: &Ctx, texts: &mut Vec<Text>) {
    let col = &c.e.col;
    let t = c.e.w.t;
    let s = c.s;
    for f in &col.forming {
        let pp = [f.x0[0] + f.v[0] * (t - f.t0), f.x0[1] + f.v[1] * (t - f.t0), f.x0[2] + f.v[2] * (t - f.t0)];
        let (vx, vy) = if c.pj.is_some() {
            let (a, b, _) = c.pt(pp[0], pp[1], pp[2]);
            (a, b)
        } else {
            c.to_view(pp[0].rem_euclid(c.w), pp[1].rem_euclid(c.h))
        };
        let had = matches!(f.it.kind, hepmation_physics::collider::Kind::Had { .. });
        let cc = scaled(if had { hexc(0x8a8fb0) } else { hexc(0xb0a070) }, 0.55);
        st.circle([cc[0], cc[1], cc[2], 255.0], [(vx * s) as f32, (vy * s) as f32],
                  (if f.nq == 2 { 1.6 } else { 2.2 } * s).max(1.5) as f32, 0.0);
    }
    for (name, p, t0) in &col.glows {
        let a = 1.0 - (t - t0) / hepmation_physics::collider::col::GLOW_T;
        if a <= 0.0 {
            continue;
        }
        let cc = scaled(boson_col(name), 0.6 * a);
        let (vx, vy, _) = c.pt(p[0], p[1], p[2]);
        st.circle([cc[0], cc[1], cc[2], 255.0], [(vx * s) as f32, (vy * s) as f32], ((2.0 + 6.0 * (1.0 - a)) * s).max(4.0) as f32, 2.0);
    }
    let waves: Vec<&hepmation_physics::collider::col::Boson> =
        col.flying.iter().filter(|b| ["Z", "γ*/Z", "W⁺", "W⁻"].contains(&b.name)).collect();
    if !waves.is_empty() {
        let nw = waves.len();
        let (mut vx, mut vy, mut n3, mut lt, mut sz, mut isw, mut saw) = (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
        for b in &waves {
            let nn = (b.p[0] * b.p[0] + b.p[1] * b.p[1] + b.p[2] * b.p[2]).sqrt() + 1e-12;
            n3.push(c.rv([b.p[0] / nn, b.p[1] / nn, b.p[2] / nn]));
            let (x, y, bz) = c.pt(b.x[0], b.x[1], b.x[2]);
            let (l, z) = if c.d > 0.0 {
                let f = (bz / c.d).clamp(0.0, 1.0);
                (0.42 + 0.58 * f.powf(0.8), 0.8 + 0.4 * f)
            } else {
                (1.0, 1.0)
            };
            lt.push(l);
            sz.push(z);
            let w = b.name.starts_with('W');
            isw.push(w);
            saw.push(if w { if b.name == "W⁺" { 1.0 } else { -1.0 } } else { 0.0 });
            vx.push(x);
            vy.push(y);
        }
        let l: Vec<f64> = sz.iter().map(|z| 26.0 * z).collect();
        let lam: Vec<f64> = isw.iter().map(|&w| if w { 7.0 } else { 9.0 }).collect();
        let amp: Vec<f64> = sz.iter().map(|z| 4.0 * z).collect();
        let k_ = 64;
        let (xx, yy, near, tp) = plane_waves(&vx, &vy, &n3, &l, &lam, &amp, 0.55 * t, Some(&saw), k_);
        for (want_w, cc) in [(false, boson_col("Z")), (true, boson_col("W⁺"))] {
            let sel: Vec<usize> = (0..nw).filter(|&i| isw[i] == want_w).collect();
            if sel.is_empty() {
                continue;
            }
            let pick = |a: &[f64]| -> Vec<f64> { sel.iter().flat_map(|&i| a[i * k_..(i + 1) * k_].iter().map(|v| v * s)).collect() };
            let pn = |a: &[f64]| -> Vec<f64> { sel.iter().flat_map(|&i| a[i * k_..(i + 1) * k_].to_vec()).collect() };
            let lts: Vec<f64> = sel.iter().map(|&i| lt[i]).collect();
            let ws: Vec<f64> = sel.iter().map(|&i| 1.5 * c.ls.max(1.0) * sz[i]).collect();
            draw_waves(st, &pick(&xx), &pick(&yy), &pn(&near), &tp, &[cc], &lts, &ws);
        }
        for (i, b) in waves.iter().enumerate() {
            let cc = scaled(boson_col(b.name), lt[i]);
            let (ex, ey) = (xx[i * k_ + k_ - 1] * s, yy[i * k_ + k_ - 1] * s);
            texts.push(Text { x: ex + 6.0, y: ey - 8.0, text: b.name.to_string(), col: cc, size: 13.0, center: false });
        }
    }
    for b in &col.flying {
        if ["Z", "γ*/Z", "W⁺", "W⁻"].contains(&b.name) {
            continue;
        }
        let cc = boson_col(b.name);
        let (vx, vy, _) = c.pt(b.x[0], b.x[1], b.x[2]);
        let q = [(vx * s) as f32, (vy * s) as f32];
        let r = (2.2 * s).max(6.0) as f32;
        for (a, rr) in [(0.25, 2.4 * r), (0.5, 1.6 * r)] {
            let k3 = scaled(cc, a);
            st.circle([k3[0], k3[1], k3[2], 255.0], q, rr, 0.0);
        }
        st.circle([cc[0], cc[1], cc[2], 255.0], q, r, 0.0);
        texts.push(Text { x: q[0] as f64, y: (q[1] - 2.4 * r - 18.0) as f64, text: b.name.to_string(), col: cc, size: 15.0,
                          center: true });
    }
}

/// incoming e+ e- beams (Collider.beam_dots)
fn draw_beams(st: &mut Layer, c: &Ctx) {
    let Some(p) = c.e.col.pending else { return };
    let cl = k("C_LIGHT");
    let dx = cl * (p - c.e.w.t).max(0.0);
    let zc = 0.5 * c.d;
    for (x, kd) in [(c.bw / 2.0 - dx, 0), (c.bw / 2.0 + dx, 1)] {
        let (vx, vy, _) = c.pt(x, c.bh / 2.0, zc);
        let cc = if kd == 0 { ELECTRON } else { POSITRON };
        let k3 = scaled(cc, 0.35);
        let q = [(vx * c.s) as f32, (vy * c.s) as f32];
        st.circle([k3[0], k3[1], k3[2], 255.0], q, (7.0 * c.s) as f32, 0.0);
        st.circle([cc[0], cc[1], cc[2], 255.0], q, (2.6 * c.s) as f32, 0.0);
    }
}

/// Sky grid: lines of latitude and longitude on a sphere far around the eye
/// (at infinity), so they turn with the camera but never pan or zoom. The poles
/// sit on the vertical (world y) axis. Drawn through a fixed 90-degree view.
const SKY_STEP: f64 = 15.0;
const SKY_FOV: f64 = 90.0;

fn draw_sky_grid(st: &mut Layer, c: &Ctx, texts: &mut Vec<Text>) {
    let Some(pj) = &c.pj else { return };
    let (sw, sh) = (c.v.w as f64, c.v.h as f64);
    let (cx, cy) = (0.5 * sw, 0.5 * sh);
    let f = cx / (0.5 * SKY_FOV).to_radians().tan();
    // a world direction -> stage px (None behind the eye or far off the stage)
    let to_px = |d: [f64; 3]| -> Option<[f32; 2]> {
        let q = pj.rot(d);
        let zf = -q[2];
        if zf < 0.05 {
            return None;
        }
        let (x, y) = (cx + f * q[0] / zf, cy + f * q[1] / zf);
        (x.abs() < 8.0 * sw && y.abs() < 8.0 * sh).then_some([x as f32, y as f32])
    };
    // world y points down; "up" on the sky is -y
    let dir = |lat: f64, lon: f64| {
        let (la, lo) = (lat.to_radians(), lon.to_radians());
        [la.cos() * lo.sin(), -la.sin(), la.cos() * lo.cos()]
    };
    let mut curve = |pts: &mut dyn Iterator<Item = [f64; 3]>, col: Rgb| {
        let c4 = [col[0], col[1], col[2], 255.0];
        let mut prev: Option<[f32; 2]> = None;
        for d in pts {
            let p = to_px(d);
            if let (Some(a), Some(b)) = (prev, p) {
                let inside = |q: [f32; 2]| q[0] >= -1.0 && q[0] <= sw as f32 + 1.0 && q[1] >= -1.0 && q[1] <= sh as f32 + 1.0;
                if inside(a) || inside(b) {
                    st.line(c4, a, b, 1.0);
                }
            }
            prev = p;
        }
    };
    let n_lat = (90.0 / SKY_STEP) as i64;
    // parallels (the equator is a major line); the poles are points
    for i in (1 - n_lat)..n_lat {
        let lat = i as f64 * SKY_STEP;
        let col = if i == 0 { GRID_MAJOR } else { GRID_COL };
        curve(&mut (0..=360).map(|k| dir(lat, k as f64)), col);
    }
    // meridians, a major line every 90 degrees
    let n_lon = (360.0 / SKY_STEP) as i64;
    for j in 0..n_lon {
        let lon = j as f64 * SKY_STEP;
        let col = if (lon % 90.0) == 0.0 { GRID_MAJOR } else { GRID_COL };
        let top = 90.0 - SKY_STEP;
        curve(&mut (0..=(2.0 * top) as i64).map(|k| dir(top - k as f64, lon)), col);
    }
    // where the world axes meet the sky
    for (d, name) in [([1.0, 0.0, 0.0], "+x"), ([-1.0, 0.0, 0.0], "-x"), ([0.0, -1.0, 0.0], "up"), ([0.0, 1.0, 0.0], "down"),
                      ([0.0, 0.0, 1.0], "+z"), ([0.0, 0.0, -1.0], "-z")] {
        if let Some(p) = to_px(d) {
            if p[0] > 4.0 && p[0] < sw as f32 - 30.0 && p[1] > 4.0 && p[1] < sh as f32 - 30.0 {
                texts.push(Text { x: p[0] as f64 + 4.0, y: p[1] as f64 + 2.0, text: name.into(), col: [96.0, 104.0, 140.0],
                                  size: 12.0, center: false });
            }
        }
    }
}

/// A small axis marker (x, y up, z) at the box center, drawn through the camera.
fn draw_origin(st: &mut Layer, c: &Ctx, texts: &mut Vec<Text>) {
    let (x0, y0, z0) = (0.5 * c.bw, 0.5 * c.bh, 0.5 * c.d);
    let arm = 36.0 / c.s;
    let (ox, oy, _) = c.pt(x0, y0, z0);
    let (ox, oy) = (ox * c.s, oy * c.s);
    if !c.on_stage(ox, oy, 50.0) {
        return;
    }
    let col = MUTE;
    let c4 = [col[0], col[1], col[2], 220.0];
    for (dv, name) in [([1.0, 0.0, 0.0], "x"), ([0.0, -1.0, 0.0], "y"), ([0.0, 0.0, 1.0], "z")] {
        let (ax, ay, _) = c.pt(x0 + arm * dv[0], y0 + arm * dv[1], z0 + arm * dv[2]);
        let (ax, ay) = (ax * c.s, ay * c.s);
        if (ax - ox).hypot(ay - oy) < 6.0 {
            continue;
        }
        st.line(c4, [ox as f32, oy as f32], [ax as f32, ay as f32], 1.5);
        let (ux, uy) = ((ax - ox) / (ax - ox).hypot(ay - oy), (ay - oy) / (ax - ox).hypot(ay - oy));
        texts.push(Text { x: ax + 7.0 * ux - 3.5, y: ay + 7.0 * uy - 7.0, text: name.into(), col, size: 12.0, center: false });
    }
    st.circle(c4, [ox as f32, oy as f32], 3.0, 0.0);
}

/// Everything the far look draws: hadrons (nucleon-level clusters), loose
/// quarks, leptons and photons, in view units.
fn far_items(c: &Ctx) -> Vec<crate::far::Item> {
    use crate::far::{Item, Kind};
    let wd = &c.e.w;
    let n = wd.n;
    let mut out = Vec::new();
    let (kb, ka, km) = (k("K_BARYON") as i64, k("K_ANTIBARYON") as i64, k("K_MESON") as i64);
    let mut done = vec![false; n];
    let (bw, bh, bd) = (c.bw, c.bh, c.d);
    let dw = if bd > 0.0 { bd } else { 1.0 };
    // the world image nearest the box center
    let near_c = |p: [f64; 3]| {
        [0.5 * bw + wrap_h(p[0] - 0.5 * bw, bw), 0.5 * bh + wrap_h(p[1] - 0.5 * bh, bh),
         if bd > 0.0 { 0.5 * bd + wrap_h(p[2] - 0.5 * bd, dw) } else { p[2] }]
    };
    // near a wall of the box, where the collider's detector takes products out
    let edge = |p: [f64; 3]| {
        let m = 45.0;
        p[0] < m || p[0] > bw - m || p[1] < m || p[1] > bh - m || (bd > 0.0 && (p[2] - 0.5 * bd).abs() > 0.5 * bd - 25.0)
    };
    if wd.class_n == n as i64 && wd.ncl_n.n > 0 {
        let nb = &wd.ncl_n;
        let (cx, cy, _) = halo_geometry(c, &nb.label, &nb.first, nb.n);
        let mut mem: Vec<Vec<usize>> = vec![vec![]; nb.n];
        for i in 0..n {
            mem[nb.label[i] as usize].push(i);
        }
        for l in 0..nb.n {
            let kd = nb.kinds[l];
            if kd != kb && kd != ka && kd != km {
                continue;
            }
            let ii = &mem[l];
            let cnt = ii.len().max(1) as f64;
            let f0 = nb.first[l] as usize;
            let (x0, y0, z0) = (wd.q.x[f0], wd.q.y[f0], wd.q.z[f0]);
            let (mut wx, mut wy, mut wz, mut vx, mut vy, mut vz) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            for &i in ii {
                wx += wrap_h(wd.q.x[i] - x0, bw);
                wy += wrap_h(wd.q.y[i] - y0, bh);
                wz += wrap_h(wd.q.z[i] - z0, dw);
                vx += wd.q.vx[i];
                vy += wd.q.vy[i];
                vz += wd.q.vz[i];
                done[i] = true;
            }
            let w = near_c([x0 + wx / cnt, y0 + wy / cnt, z0 + wz / cnt]);
            let mes = kd == km;
            out.push(Item { x: cx[l], y: cy[l], w, wv: [vx / cnt, vy / cnt, vz / cnt], edge: edge(w),
                            kind: if kd == kb { Kind::Baryon } else if kd == ka { Kind::AntiBaryon } else { Kind::Meson },
                            col: species_col(!mes, nb.sub[l]), uids: ii.iter().map(|&i| wd.q.uid[i]).collect(),
                            name: far_name(c, ii) });
        }
    }
    for i in 0..n {
        if done[i] {
            continue;
        }
        let (cc, a) = (wd.q.c[i].clamp(0, 2) as usize, wd.q.a[i]);
        let w = near_c([wd.q.x[i], wd.q.y[i], wd.q.z[i]]);
        out.push(Item { x: c.f.x[i], y: c.f.y[i], w, wv: [wd.q.vx[i], wd.q.vy[i], wd.q.vz[i]], edge: edge(w),
                        kind: Kind::Quark(a > 0), col: if a > 0 { ACOL[cc] } else { COL[cc] }, uids: vec![wd.q.uid[i]],
                        name: String::new() });
    }
    let lq = table("LEPTON_Q");
    for j in 0..wd.lep.n as usize {
        let kd = wd.lep.k[j];
        let neu = lq[kd as usize] == 0.0;
        if (neu && !c.v.show.neutrinos) || (!neu && !c.v.show.leptons) {
            continue;
        }
        let w = near_c([wd.lep.x[j], wd.lep.y[j], wd.lep.z[j]]);
        let name = if neu { "" } else { ["e⁻", "e⁺", "", "", "μ⁻", "μ⁺", "", "", "τ⁻", "τ⁺"].get(kd as usize).unwrap_or(&"") };
        out.push(Item { x: c.f.lx[j], y: c.f.ly[j], w, wv: [wd.lep.vx[j], wd.lep.vy[j], wd.lep.vz[j]], edge: edge(w),
                        kind: if neu { Kind::Neutrino } else { Kind::Lepton }, col: if neu { NEUTRINO } else { lep_col(kd) },
                        uids: vec![], name: name.to_string() });
    }
    if c.v.show.photons {
        let cl = k("C_LIGHT");
        for j in 0..wd.ph.n as usize {
            let (px, py, pz) = (wd.ph.px[j], wd.ph.py[j], wd.ph.pz[j]);
            let pm = (px * px + py * py + pz * pz).sqrt().max(1e-9);
            let w = near_c([wd.ph.x[j], wd.ph.y[j], wd.ph.z[j]]);
            out.push(Item { x: c.f.phx[j], y: c.f.phy[j], w, wv: [cl * px / pm, cl * py / pm, cl * pz / pm], edge: edge(w),
                            kind: Kind::Photon, col: GAM, uids: vec![], name: String::new() });
        }
    }
    out
}

/// A world point (not wrapped into the box) -> view units on the stage, for
/// the far look's flyers past the walls.
fn far_proj(c: &Ctx, p: [f64; 3]) -> Option<(f64, f64)> {
    let (a, b) = match &c.pj {
        None => (p[0], p[1]),
        Some(pj) => {
            let t = pj.target();
            let (a, b, _, m) = pj.point_off([p[0] - t[0], p[1] - t[1], p[2] - t[2]]);
            if !(a.is_finite() && b.is_finite()) || m >= 9.9 {
                return None;
            }
            (a, b)
        }
    };
    if c.v.zoom > 1.0 && c.pj.is_none() {
        // zoomed in head-on the box wraps; flyers are not drawn there anyway
        return Some(c.to_view(a, b));
    }
    let (ox, oy) = out_off(c.v, c.bw, c.bh);
    if c.v.zoom > 1.0 { Some((a - c.v.cam.0, b - c.v.cam.1)) } else { Some((a + ox, b + oy)) }
}

/// Species name of a hadron made of quarks ii (collider hadron_name), "" if unknown.
fn far_name(c: &Ctx, ii: &[usize]) -> String {
    use hepmation_physics::collider::col::anti_name;
    if ii.len() != 2 && ii.len() != 3 {
        return String::new();
    }
    let wd = &c.e.w;
    let (sp, lk) = hepmation_engine::engine::builtin();
    let m = [ii[0] as i64, ii[1] as i64, if ii.len() == 3 { ii[2] as i64 } else { -1 }];
    let kk = lk.species_id(m, &wd.q.a, &wd.q.fl, &wd.q.sp);
    if kk < 0 {
        return String::new();
    }
    if ii.len() == 2 {
        if let Some(d) = c.e.dec.as_ref() {
            let key = wd.q.uid[ii[0]].min(wd.q.uid[ii[1]]);
            if let Some(&lv) = d.t.tags.get(&key) {
                return hepmation_physics::weak::levels::LEVELS[lv].name.to_string();
            }
        }
        return sp.mesons[kk as usize].name.clone();
    }
    let nm = &sp.baryons[kk as usize].name;
    if wd.q.a[ii[0]] == 1 { anti_name(nm) } else { nm.clone() }
}

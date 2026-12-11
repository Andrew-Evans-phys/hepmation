//! The stage's text panels (app.py draw_ledger, draw_collider, event_tracker,
//! draw_lund_warning, draw_scan): drawn into the stage layer so that video
//! frames carry them too.

use crate::gpu::{Blend, Gpu, Layer};
use crate::look::*;
use crate::scene::Scene;
use hepmation_engine::consts::k;
use hepmation_engine::engine::builtin;
use hepmation_engine::Engine;
use hepmation_physics::collider::{hard, xsec};

/// app.py LUND_WARN_F: frames the Lund warning stays up after its last hadron.
pub const LUND_WARN_F: u32 = 300;
const T0_FMC: f64 = 0.4;
const LINE_C: Rgb = hexc(0x232637);
const TRK_ON: Rgb = hexc(0xc8a0ff);
const SMALL: f64 = 13.0;
const ROW: f32 = 17.0;
const PANEL_BG: [f32; 4] = [8.0, 9.0, 16.0, 170.0];
/// the user-supplied PDF set's label
const PDF_COL: Rgb = hexc(0xffd27a);

/// Which panels to draw and the Lund warning's age (App._lw_key/_lw_age).
#[derive(Clone, Debug)]
pub struct Hud {
    pub ledger: bool,
    pub decays: bool,
    lw_key: Option<(u64, i64)>,
    lw_age: u32,
    trk: Option<(u64, i64)>,
    /// this frame's collider panel already names the user's PDF set
    pdf_in_panel: bool,
}

impl Default for Hud {
    fn default() -> Self {
        Hud { ledger: true, decays: true, lw_key: None, lw_age: 0, trk: None, pdf_in_panel: false }
    }
}

/// The label of the user's PDF set when this collider scene uses parton
/// densities (pp and custom beams), None otherwise.
fn pdf_label(e: &Engine) -> Option<String> {
    if p_or(e, "collider", 0.0) <= 0.5 || p_or(e, "colMode", 0.0).round() == 0.0 {
        return None;
    }
    hepmation_physics::pdf::label()
}

/// Python f"{v:.{p}g}".
pub fn fmt_g(v: f64, p: usize) -> String {
    if v == 0.0 {
        return "0".into();
    }
    if !v.is_finite() {
        return format!("{v}");
    }
    let p = p.max(1);
    let s = format!("{:.*e}", p - 1, v);
    let (mant, exp) = s.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let trim = |t: &str| if t.contains('.') { t.trim_end_matches('0').trim_end_matches('.').to_string() } else { t.to_string() };
    if exp < -4 || exp >= p as i32 {
        format!("{}e{}{:02}", trim(mant), if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        trim(&format!("{:.*}", (p as i32 - 1 - exp).max(0) as usize, v))
    }
}

/// Counter.most_common: by count, ties in first-seen order.
fn most_common(items: &[(String, i64)]) -> Vec<(String, i64)> {
    let mut v = items.to_vec();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    v
}

fn counter(names: impl Iterator<Item = String>) -> Vec<(String, i64)> {
    let mut c: Vec<(String, i64)> = Vec::new();
    for n in names {
        match c.iter_mut().find(|(k, _)| *k == n) {
            Some(e) => e.1 += 1,
            None => c.push((n, 1)),
        }
    }
    c
}

fn stat(st: &[(String, i64)], key: &str) -> i64 {
    st.iter().find(|(k, _)| k == key).map_or(0, |e| e.1)
}

fn mean<T: Copy + Into<f64>>(v: &[T]) -> f64 {
    v.iter().map(|&x| x.into()).sum::<f64>() / v.len() as f64
}

fn tt(k: &str) -> &str {
    if k == "tt" { "tt\u{304}" } else { k }
}

fn p_or(e: &Engine, name: &str, d: f64) -> f64 {
    e.w.p.0.get(name).copied().unwrap_or(d)
}

/// Collider.mode / energy from the parameters alone.
fn col_mode(e: &Engine) -> (usize, f64) {
    let m = (p_or(e, "colMode", 0.0).round_ties_even() as i64).clamp(0, 2) as usize;
    let (lo, hi) = [xsec::EE_RANGE, xsec::PP_RANGE, xsec::CUSTOM_RANGE][m];
    (m, hi.min(lo.max(p_or(e, "colE", 91.19))))
}

impl Hud {
    /// Everything after the scale bar in App._draw_stage's text layer:
    /// ledger + decay list (top left), collider panel + event tracker (top
    /// right), the R scan, the Lund banner.
    pub fn draw(&mut self, sc: &mut Scene, gpu: &mut Gpu, st: &mut Layer, e: &Engine, w: u32, h: u32) {
        self.pdf_in_panel = false;
        let strings = p_or(e, "strings", 0.0) > 0.5;
        let collider = p_or(e, "collider", 0.0) > 0.5;
        if strings && e.w.p.at("flavor") > 0.5 && (self.ledger || self.decays) {
            self.draw_ledger(sc, gpu, st, e);
        }
        if collider {
            self.draw_collider(sc, gpu, st, e, w, h);
        }
        if strings {
            if let Some(t) = self.lund_warning(e) {
                self.lw_age += 1;
                if !collider {
                    let img = sc.text_img(&t, SMALL, LUND_WARN);
                    let (bw, bh) = (img.w as f32 + 16.0, img.h as f32 + 8.0);
                    let x0 = ((w as f32 - bw) / 2.0).floor();
                    st.rect([40.0, 24.0, 4.0, 215.0], [x0, 6.0, bw, bh], 0.0);
                    st.rect([LUND_WARN[0], LUND_WARN[1], LUND_WARN[2], 255.0], [x0, 6.0, bw, bh], 1.0);
                    st.sprites(gpu, &[&img], &[0], &[x0 + 8.0], &[10.0], Blend::Alpha, &[1.0]);
                }
            }
        }
    }

    /// The label every picture made with a user-supplied PDF set carries:
    /// the first row of the collider panel when that is drawn, else its own
    /// box at the top center. Call after `draw` on every frame, also when the
    /// other text is off.
    pub fn draw_pdf_credit(&mut self, sc: &mut Scene, gpu: &mut Gpu, st: &mut Layer, e: &Engine, w: u32) {
        let in_panel = std::mem::replace(&mut self.pdf_in_panel, false);
        if in_panel {
            return;
        }
        let Some(t) = pdf_label(e) else { return };
        let img = sc.text_img(&t, SMALL, PDF_COL);
        let (bw, bh) = (img.w as f32 + 16.0, img.h as f32 + 8.0);
        let x0 = ((w as f32 - bw) / 2.0).floor().max(0.0);
        st.rect(PANEL_BG, [x0, 6.0, bw, bh], 0.0);
        st.sprites(gpu, &[&img], &[0], &[x0 + 8.0], &[10.0], Blend::Alpha, &[1.0]);
    }

    /// Text rows in a translucent box.
    fn panel(sc: &mut Scene, gpu: &mut Gpu, st: &mut Layer, rows: &[(String, Rgb)], x: f32, y: f32, right: Option<f32>,
             first_gap: f32) {
        let imgs: Vec<_> = rows.iter().map(|(t, c)| if t.is_empty() { None } else { Some(sc.text_img(t, SMALL, *c)) }).collect();
        if imgs.iter().all(|i| i.is_none()) {
            return;
        }
        let wmax = imgs.iter().flatten().map(|i| i.w).max().unwrap_or(0) as f32;
        let (x0, bw, bh) = match right {
            Some(sw) => (sw - (wmax + 14.0) - 8.0, wmax + 14.0, ROW * rows.len() as f32 + 8.0),
            None => (x - 6.0, wmax + 12.0, first_gap + ROW * (rows.len() as f32 - 1.0) + 6.0),
        };
        let y0 = if right.is_some() { 6.0 } else { y - 3.0 };
        st.rect(PANEL_BG, [x0.floor(), y0, bw, bh], 0.0);
        let tx = if right.is_some() { x0.floor() + 7.0 } else { x };
        let mut ty = if right.is_some() { 10.0 } else { y };
        for (k, img) in imgs.iter().enumerate() {
            if let Some(img) = img {
                st.sprites(gpu, &[img], &[0], &[tx], &[ty], Blend::Alpha, &[1.0]);
            }
            ty += if k == 0 { first_gap } else { ROW };
        }
    }

    fn draw_ledger(&mut self, sc: &mut Scene, gpu: &mut Gpu, st: &mut Layer, e: &Engine) {
        let t_ev = if p_or(e, "collider", 0.0) > 0.5 { e.col.events.back().map(|ev| ev.t) } else { None };
        let mut rows: Vec<(String, Rgb)> = Vec::new();
        if self.decays {
            for (t, kind, text) in e.log.iter().rev() {
                let (lab, col) = match kind.as_str() {
                    "weak" => ("weak", TRK_ON),
                    "strong" => ("strong", PI_COL[0]),
                    "em" => ("EM", GAM),
                    o => (o, MUTE),
                };
                let when = match t_ev {
                    Some(te) if *t >= te => format!("{:5.1} fm/c  ", (t - te) * T0_FMC),
                    _ => String::new(),
                };
                rows.push((format!("{when}{lab:6} {text}"), col));
            }
        }
        if !self.ledger {
            if !rows.is_empty() {
                Self::panel(sc, gpu, st, &rows, 10.0, 8.0, None, ROW);
            }
            return;
        }
        let fmt = |v: f64| {
            let r = (3.0 * v).round_ties_even() as i64;
            if r == 0 {
                "0".to_string()
            } else if r % 3 == 0 {
                format!("{:+}", r.div_euclid(3))
            } else {
                format!("{r:+}/3")
            }
        };
        let labs = [("Q", "Q"), ("B", "B"), ("L_e", "Le"), ("L_mu", "Lμ"), ("L_tau", "Lτ"), ("S", "S"), ("C", "C"),
                    ("Bt", "B'")];
        let led = e.ledger();
        let parts: Vec<String> = labs.iter().zip(led.iter()).map(|((_, lab), (_, (bx, out)))| {
            let mut t = format!("{lab} {}", fmt(bx + out));
            if *out != 0.0 {
                t += &format!(" ({} here, {} left)", fmt(*bx), fmt(*out));
            }
            t
        }).collect();
        rows.insert(0, (parts.join("   "), MUTE));
        Self::panel(sc, gpu, st, &rows, 10.0, 8.0, None, 19.0);
    }

    /// App.lund_warning
    fn lund_warning(&mut self, e: &Engine) -> Option<String> {
        if p_or(e, "lundWarn", 1.0) <= 0.5 {
            return None;
        }
        let w = e.col.lund_warn.as_ref()?;
        let key = (w.t0.to_bits(), w.n);
        if self.lw_key != Some(key) {
            self.lw_key = Some(key);
            self.lw_age = 0;
        }
        if self.lw_age > LUND_WARN_F {
            return None;
        }
        let n = w.n;
        Some(format!("⚠ Lund fallback: {n} hadron{} made by Lund, not the sim ({})", if n > 1 { "s" } else { "" }, w.reason))
    }

    fn draw_collider(&mut self, sc: &mut Scene, gpu: &mut Gpu, st: &mut Layer, e: &Engine, w: u32, h: u32) {
        let col = &e.col;
        let (mode, en) = col_mode(e);
        let s = &col.stats;
        let mut lines: Vec<(String, Rgb)> = Vec::new();
        if let Some(t) = pdf_label(e) {
            lines.push((t, PDF_COL));
            self.pdf_in_panel = true;
        }
        match mode {
            0 => {
                let (had, mm, _) = xsec::ee_rates(en);
                lines.push((if en < 1.2 { format!("e⁺e⁻ at √s = {:.1} MeV", en * 1000.0) } else {
                    format!("e⁺e⁻ at √s = {} GeV", fmt_g(en, 4)) }, INK));
                let (nh, nm) = (stat(s, "had"), stat(s, "μμ"));
                if stat(s, "events") > 1 {
                    let mut txt = format!("{} events: hadrons {nh}, μ⁺μ⁻ {nm}", stat(s, "events"));
                    for kk in ["ττ", "νν", "WW", "ZZ", "ZH", "tt"] {
                        let v = stat(s, kk);
                        if v != 0 {
                            txt += &format!(", {} {v}", tt(kk));
                        }
                    }
                    if nm != 0 && mm != 0.0 {
                        let q = nh as f64 / nm as f64;
                        let dq = q * (1.0 / nh.max(1) as f64 + 1.0 / nm as f64).sqrt();
                        txt += &format!(";  ratio {q:.2} ± {dq:.2} (expected {})", fmt_g(had / mm, 3));
                    }
                    lines.push((txt, MUTE));
                }
                if col.nch.len() > 1 {
                    let nch: Vec<f64> = col.nch.iter().map(|&v| v as f64).collect();
                    lines.push((format!("mean charged per hadronic event {:.1} at the walls, {:.1} after the decays a real \
                                         detector sees ({} events)", mean(&nch), mean(&col.ntr), col.nch.len()), MUTE));
                }
            }
            2 => {
                use hepmation_physics::collider::beams::BEAMS;
                let nb = BEAMS.len() as i64;
                let ka = (p_or(e, "colA", 2.0) as i64).rem_euclid(nb) as usize;
                let kb = (p_or(e, "colB", 3.0) as i64).rem_euclid(nb) as usize;
                let (la, lb) = (BEAMS[ka].2, BEAMS[kb].2);
                lines.push((format!("{la} on {lb} at √s = {} GeV", fmt_g(en, 4)), INK));
                let mut t = format!("crossings {}", stat(s, "events") + stat(s, "miss"));
                for kk in ["had", "μμ", "ee", "ττ", "H", "WW", "ZZ", "ZH"] {
                    let v = stat(s, kk);
                    if v != 0 {
                        t += &format!(", {kk} {v}");
                    }
                }
                lines.push((t, MUTE));
                let pair = |n: &str| BEAMS[ka].0 == n && BEAMS[kb].0 == n && BEAMS[ka].1 != BEAMS[kb].1;
                let lep = [("e-", "e"), ("mu-", "μ"), ("tau-", "τ")].into_iter().find(|(n, _)| pair(n));
                if let Some((_, beam)) = lep {
                    let ch = xsec::ee_channels(en, beam);
                    let tot: f64 = ch.iter().map(|c| c.1).sum();
                    let mut t = format!("annihilation σ {} nb", fmt_g(tot, 3));
                    if beam != "e" {
                        let hh = ch.iter().find(|c| c.0 == "H").map_or(0.0, |c| c.1);
                        t += &format!(", of it s-channel H {} pb", fmt_g(hh * 1e3, 3));
                    }
                    lines.push((t, MUTE));
                } else if ["p", "n"].contains(&la) && ["p", "n"].contains(&lb) {
                    lines.push(("two nucleons: the pp generators (hard collisions only for p p)".into(), MUTE));
                } else {
                    lines.push(("no generator for this pair: the sim's own forces act".into(), MUTE));
                }
            }
            _ => {
                lines.push((format!("pp at √s = {} GeV", fmt_g(en, 3)), INK));
                let hard: Vec<String> = ["jets", "W", "Z", "H", "tt"].iter().filter(|kk| stat(s, kk) != 0)
                    .map(|kk| format!("{} {}", tt(kk), stat(s, kk))).collect();
                let mut t = format!("crossings {}: soft {}", stat(s, "events") + stat(s, "miss"), stat(s, "had"));
                if !hard.is_empty() {
                    t += &format!(", hard: {}", hard.join(", "));
                }
                if stat(s, "mpi") != 0 {
                    t += &format!(", extra parton scatters (MPI) {}", stat(s, "mpi"));
                }
                lines.push((t, MUTE));
                let pr = hard::processes(en);
                let xs: Vec<String> = pr.iter().filter(|p| p.1 > 1e-6).map(|p| {
                    let v = if p.1 >= 1.0 { format!("{} nb", fmt_g(p.1, 3)) } else { format!("{} pb", fmt_g(p.1 * 1e3, 3)) };
                    format!("{} {v}", tt(p.0))
                }).collect();
                let mut t = format!("σ inelastic {:.0} mb", hard::sigma_inel(en) / 1e6);
                let jpt = p_or(e, "jetPt", 5.0).max(1.0);
                if let Some(sj) = hepmation_physics::collider::jets::sigma_cached(en, jpt) {
                    if sj > 0.0 {
                        t += &format!(", jets p⊥ > {} GeV {} mb", fmt_g(jpt, 3), fmt_g(sj / 1e6, 3));
                    }
                }
                if !xs.is_empty() {
                    t += &format!(";  hard: {}", xs.join(", "));
                }
                lines.push((t, MUTE));
                if !col.nch.is_empty() {
                    let nch: Vec<f64> = col.nch.iter().map(|&v| v as f64).collect();
                    lines.push((format!("mean charged particles per event {:.1} ({} events)", mean(&nch), col.nch.len()), MUTE));
                }
            }
        }
        lines.extend(self.event_tracker(e));
        if !lines.is_empty() {
            Self::panel(sc, gpu, st, &lines, 0.0, 0.0, Some(w as f32), ROW);
        }
        if mode == 0 && col.scan.is_some() {
            draw_scan(sc, gpu, st, e, w, h, en);
        }
    }

    /// App.event_tracker
    fn event_tracker(&mut self, e: &Engine) -> Vec<(String, Rgb)> {
        let col = &e.col;
        let mut out: Vec<(String, Rgb)> = Vec::new();
        if col.pending.is_some() {
            out.push((String::new(), MUTE));
            out.push(("▸ beams closing in".into(), TRK_ON));
            return out;
        }
        let Some(ev) = col.events.back() else { return out };
        let key = ev.t.to_bits();
        if self.trk.map(|t| t.0) != Some(key) {
            self.trk = Some((key, e.w.counts.get("pair")));
        }
        let fmc = if p_or(e, "strings", 0.0) > 0.5 { T0_FMC } else { 1.0 };
        out.push((String::new(), MUTE));
        out.push((format!("Event tracker   t = {:.1} fm/c after the collision", (e.w.t - ev.t) * fmc), INK));
        out.push((format!("✓ {}", ev.text), TRK_ON));
        if !col.flying.is_empty() {
            let f: Vec<&str> = col.flying.iter().map(|b| b.name).collect();
            out.push((format!("▸ {}: made, not yet decayed", f.join(", ")), TRK_ON));
        }
        let pairs = e.w.counts.get("pair") - self.trk.unwrap().1;
        if pairs > 0 {
            out.push((format!("▸ strings breaking: {pairs} q q̄ pair{} made", if pairs > 1 { "s" } else { "" }), TRK_ON));
        }
        let w = &e.w;
        let ncl = if w.class_n == w.n as i64 { w.ncl_n.n } else { 0 };
        if ncl > 0 {
            let sp = &builtin().0;
            let (km, kb, kab, kc) = (k("K_MESON") as i64, k("K_BARYON") as i64, k("K_ANTIBARYON") as i64,
                                     k("K_COLORED") as i64);
            let kinds = &w.ncl_n.kinds[..ncl];
            let subs = &w.ncl_n.sub[..ncl];
            let names = counter(kinds.iter().zip(subs).filter_map(|(&kd, &sb)| {
                if kd == km {
                    Some(sp.mesons[sb as usize].name.clone())
                } else if kd == kb {
                    Some(sp.baryons[sb as usize].name.clone())
                } else if kd == kab {
                    Some(hepmation_physics::collider::col::anti_name(&sp.baryons[sb as usize].name))
                } else {
                    None
                }
            }));
            let nh: i64 = names.iter().map(|n| n.1).sum();
            let loose = kinds.iter().filter(|&&kd| kd == kc).count();
            if nh > 0 {
                let mc = most_common(&names);
                let top: Vec<String> = mc.iter().take(6).map(|(n, v)| if *v > 1 { format!("{n} {v}") } else { n.clone() }).collect();
                let more = if names.len() > 6 { " …" } else { "" };
                out.push((format!("▸ {nh} hadron{} now: {}{more}", if nh > 1 { "s" } else { "" }, top.join(", ")), TRK_ON));
            }
            if loose > 0 {
                out.push((format!("▸ {loose} colored piece{} still on strings", if loose > 1 { "s" } else { "" }), TRK_ON));
            }
        }
        if !ev.det.is_empty() {
            let d: Vec<String> = most_common(&ev.det).iter().take(8)
                .map(|(n, v)| if *v > 1 { format!("{n}×{v}") } else { n.clone() }).collect();
            out.push((format!("✓ at the walls: {}", d.join(", ")), MUTE));
        }
        if let Some(t) = self.lund_warning(e) {
            out.push((t, LUND_WARN));
        }
        out
    }
}

/// App.draw_scan: the R scan plot, bottom right.
fn draw_scan(sc: &mut Scene, gpu: &mut Gpu, st: &mut Layer, e: &Engine, w: u32, h: u32, cur: f64) {
    let Some((lo, hi, pts)) = e.col.scan.as_ref() else { return };
    let (lo, hi) = (*lo, *hi);
    let (wp, hp) = (420.0f32, 220.0f32);
    let (x0, y0) = (w as f32 - wp - 10.0, h as f32 - hp - 30.0);
    st.rect([8.0, 9.0, 16.0, 205.0], [x0, y0, wp, hp], 0.0);
    st.rect([LINE_C[0], LINE_C[1], LINE_C[2], 255.0], [x0, y0, wp, hp], 1.0);
    let (l, b, rr, t) = (x0 + 44.0, y0 + hp - 28.0, x0 + wp - 10.0, y0 + 22.0);
    let lmin = -1.0f64;
    let es: Vec<f64> = (0..600).map(|i| lo + (hi - lo) * i as f64 / 599.0).collect();
    let curve: Vec<f64> = es.iter().map(|&en| xsec::ee_r(en).max(10f64.powf(lmin)).log10()).collect();
    let top = curve.iter().copied().chain(pts.iter().filter(|p| p.1 > 0.0).map(|p| p.1.log10())).fold(f64::MIN, f64::max);
    let lmax = 1.0f64.max((top + 0.15).ceil());
    let xf = |en: f64| l + ((en - lo) / (hi - lo)) as f32 * (rr - l);
    let yf = |v: f64| b - ((v - lmin) / (lmax - lmin)) as f32 * (b - t);
    let mut texts: Vec<(String, f32, f32, bool)> = Vec::new();
    for d in (lmin as i64)..=(lmax as i64) {
        st.line([40.0, 44.0, 64.0, 255.0], [l, yf(d as f64)], [rr, yf(d as f64)], 1.0);
        texts.push((fmt_g(10f64.powi(d as i32), 6), x0 + 6.0, yf(d as f64) - 8.0, false));
    }
    let line: Vec<[f32; 2]> = es.iter().zip(&curve).map(|(&en, &v)| [xf(en), yf(v.clamp(lmin, lmax))]).collect();
    st.lines([120.0, 130.0, 200.0, 255.0], false, &line, 1.0);
    let g = [GAM[0], GAM[1], GAM[2], 255.0];
    for &(en, r, dr) in pts {
        if r <= 0.0 {
            continue;
        }
        let v = r.log10();
        let vlo = (r - dr).max(10f64.powf(lmin)).log10();
        let vhi = (r + dr).log10();
        let px = xf(en);
        st.line(g, [px, yf(vlo.max(lmin))], [px, yf(vhi.min(lmax))], 1.0);
        st.circle(g, [px, yf(v.min(lmax).max(lmin))], 2.0, 0.0);
    }
    if lo <= cur && cur <= hi {
        st.line([ACCENT[0], ACCENT[1], ACCENT[2], 255.0], [xf(cur), t], [xf(cur), b], 1.0);
    }
    texts.push(("R = σ(hadrons) / σ(μ⁺μ⁻, photon only)    points: scan, line: model".into(), x0 + 8.0, y0 + 3.0, false));
    let (unit, f) = if hi - lo < 0.2 { ("MeV", 1000.0) } else { ("GeV", 1.0) };
    for kk in 0..5 {
        let en = lo + (hi - lo) * kk as f64 / 4.0;
        texts.push((fmt_g(en * f, 4), xf(en), b + 3.0, true));
    }
    texts.push((format!("√s ({unit})"), rr - 50.0, b + 12.0, false));
    for (s, x, y, center) in texts {
        let img = sc.text_img(&s, SMALL, MUTE);
        let x = if center { x - img.w as f32 / 2.0 } else { x };
        st.sprites(gpu, &[&img], &[0], &[x.round()], &[y.round()], Blend::Alpha, &[1.0]);
    }
}

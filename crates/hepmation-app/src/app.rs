//! The window: stage (hepmation-render on eframe's wgpu device), the side
//! panel (scenes, display, add, collider, settings), live plots and the
//! controls of the old app (play, step, reset, zoom, pan, spawn, launch).

use crate::plots::Plots;
use eframe::egui::{self, Color32, Key, PointerButton, RichText, Sense, Vec2};
use hepmation_engine::consts::data;
use hepmation_engine::Engine;
use hepmation_render::camera::{Camera, PRESETS};
use hepmation_render::gpu::{Blend, Gpu, Layer};
use crate::settings::Settings;
use hepmation_render::hud::Hud;
use hepmation_render::scene::{Scene, Show, View};
use hepmation_render::wgpu;
use std::time::Instant;

const ZOOM_MAX: f64 = 12.0;
/// farthest zoom-out (about 0.4 px/fm on a 1280 px stage): past the
/// whole box the view stays centered, and below 1 px/fm hadrons become balls
const ZOOM_MIN: f64 = 0.04;
/// Speed 1 = a step of 0.3 × DT (the old "Time speed" 0.3)
pub const SPEED_UNIT: f64 = 0.3;
pub const SPEED_MIN: f64 = 0.01;
/// the old slider's top (time speed 1.0)
pub const SPEED_MAX: f64 = 1.0 / SPEED_UNIT;
/// temperature the Cool down button ramps to
const COOL_T: f64 = 0.04;
const MUTED: Color32 = Color32::from_rgb(154, 157, 179);

/// The three workspaces: the sandbox scenes, the collider, the scene Studio.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    Sandbox,
    Collider,
    Studio,
}

/// The world of the page not on screen (Sandbox or Collider), kept running
/// state and all, so switching back resumes it.
struct Stash {
    e: Engine,
    preset: String,
    cool: Option<f64>,
    zoom: f64,
    cam: (f64, f64),
    box_mult: f64,
}

/// What Reset keeps: every slider and rule switch, and the collider's setup.
fn kept_keys() -> Vec<String> {
    data().sliders.iter().map(|s| s.0.clone()).filter(|k| k != "D")
        .chain(["flavor", "strings", "thermo", "colMode", "colAuto", "ppProc", "colA", "colB", "colFixed", "ppTrig", "jetPt",
                "jets", "mpi", "isr", "kinks", "jetPlane"].into_iter().map(String::from))
        .collect()
}
const PANEL_W: f32 = 340.0;
const PLOTS_H: f32 = 176.0;

const SECTIONS: [(&str, &[&str]); 4] = [
    ("Strong force and rules", &["sigmaS", "alphaS", "flipRate", "vacRate", "alpha", "sigma", "rc", "pauli"]),
    ("Gluons and pair creation", &["swapRate", "pairRate", "rBreak", "annRate"]),
    ("Pions, spin and nuclear force", &["piRate", "gPi", "gamN", "rPi", "vPi", "hf", "m1Rate"]),
    ("Photons, electrons, weak decays",
     &["phxRate", "gamRate", "pGam", "gAbs", "kEM", "mE", "gammaE", "emRate", "weakN", "weakExp", "cpViol"]),
];

const SPAWN: [(&str, &str); 34] = [
    ("p", "p"), ("n", "n"), ("Delta++", "Δ⁺⁺"), ("Delta+", "Δ⁺"), ("Delta0", "Δ⁰"), ("Delta-", "Δ⁻"), ("pi+", "π⁺"),
    ("pi0", "π⁰"), ("rho+", "ρ⁺"), ("rho0", "ρ⁰"), ("K+", "K⁺"), ("K0", "K⁰"), ("Lambda", "Λ"), ("Sigma+", "Σ⁺"),
    ("Xi-", "Ξ⁻"), ("Omega-", "Ω⁻"), ("D0", "D⁰"), ("D+", "D⁺"), ("Ds+", "Ds⁺"), ("Lambdac+", "Λc⁺"), ("J/psi", "J/ψ"),
    ("B+", "B⁺"), ("B0", "B⁰"), ("Lambdab", "Λb"), ("Upsilon", "Υ"), ("e-", "e⁻"), ("mu-", "μ⁻"), ("tau-", "τ⁻"),
    ("nu", "νe"), ("numu", "νμ"), ("W+", "W⁺"), ("Z", "Z"), ("H", "H"), ("gamma", "γ"),
];

/// GPU targets of the stage at one size.
struct Targets {
    size: (u32, u32),
    stage: Layer,
    add: Layer,
    fin: wgpu::Texture,
    fin_view: wgpu::TextureView,
    tex: egui::TextureId,
}

pub struct HepApp {
    e: Engine,
    preset: String,
    scale: f64,
    cool: Option<f64>,
    running: bool,
    substeps: usize,
    /// sim speed; the step is SPEED_UNIT × speed × DT
    speed: f64,
    view: View,
    box_mult: f64,
    gpu: Option<Gpu>,
    tg: Option<Targets>,
    scene: Scene,
    hud: Hud,
    plots: Plots,
    frame: u64,
    step_ms: f64,
    draw_ms: f64,
    spawn: Option<&'static str>,
    anti: bool,
    press: Option<(egui::Pos2, (f64, f64))>,
    /// the press as a world point (x, y, z when the camera is turned)
    press3: Option<(f64, f64, Option<f64>)>,
    kick: Option<(usize, f64, f64)>,
    behind: bool,
    settings: Settings,
    settings_open: bool,
    preset_name: String,
    pan: Option<(egui::Pos2, (f64, f64))>,
    /// alt-drag orbit: where it started and the camera then
    orbit: Option<(egui::Pos2, Camera)>,
    stage_size: (u32, u32),
    last_fps: (Instant, u64, f64),
    studio: crate::studio::Studio,
    picker: crate::res_picker::Picker,
    col_panel: crate::collider_ui::PanelState,
    page: Page,
    /// the page Studio was opened from
    back: Page,
    was_running: bool,
    last_sandbox: String,
    stash: Option<Stash>,
    /// why the user's PDF set could not be used (shown in its panel)
    pdf_err: Option<String>,
}

impl HepApp {
    pub fn new(cc: &eframe::CreationContext, preset: &str, st: Settings) -> Self {
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = Color32::from_rgb(16, 18, 27);
        visuals.window_fill = Color32::from_rgb(16, 18, 27);
        visuals.extreme_bg_color = Color32::from_rgb(11, 12, 18);
        visuals.selection.bg_fill = Color32::from_rgb(90, 100, 160);
        cc.egui_ctx.set_visuals(visuals);
        let mut fonts = egui::FontDefinitions::default();
        fonts.font_data.insert(
            "dejavu".into(),
            std::sync::Arc::new(egui::FontData::from_static(include_bytes!("../../hepmation-render/data/DejaVuSans.ttf"))),
        );
        for fam in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
            fonts.families.entry(fam).or_default().push("dejavu".into());
        }
        cc.egui_ctx.set_fonts(fonts);
        let gpu = cc.wgpu_render_state.as_ref().map(|rs| Gpu::new(rs.device.clone(), rs.queue.clone()));
        let preset = if data().presets.iter().any(|p| p.0 == preset) { preset } else { "blank" };
        let page = if preset == "collider" { Page::Collider } else { Page::Sandbox };
        let (e, cool) = Engine::load(preset, 1.0, None);
        let mut studio = crate::studio::Studio::new(st.python_cmd(), &st.last_file);
        studio.media_dir = st.media_dir.clone();
        // the user's PDF set from the last session (the toy densities if it is gone)
        let mut pdf_err = None;
        if !st.pdf_set.is_empty() {
            match hepmation_physics::pdf::load_set(std::path::Path::new(&st.pdf_set)) {
                Ok(_) => studio.pdf_set = st.pdf_set.clone(),
                Err(e) => pdf_err = Some(format!("Could not load the saved PDF set; using the built-in toy. {e}")),
            }
        }
        let mut app = HepApp {
            pdf_err,
            studio,
            picker: Default::default(),
            col_panel: Default::default(),
            page,
            back: page,
            was_running: true,
            last_sandbox: if preset == "collider" { "blank".into() } else { preset.to_string() },
            stash: None,
            e,
            preset: preset.to_string(),
            scale: st.scale.clamp(0.25, 16.0),
            cool,
            running: true,
            substeps: st.substeps.clamp(1, 60),
            speed: st.speed.clamp(SPEED_MIN, SPEED_MAX),
            view: View::new(1100, 700),
            box_mult: 1.0,
            gpu,
            tg: None,
            scene: Scene::default(),
            hud: Hud::default(),
            plots: Plots::new(),
            frame: 0,
            step_ms: 0.0,
            draw_ms: 0.0,
            spawn: None,
            anti: false,
            press: None,
            kick: None,
            behind: false,
            pan: None,
            press3: None,
            orbit: None,
            stage_size: (1100, 700),
            last_fps: (Instant::now(), 0, 0.0),
            settings: st,
            settings_open: false,
            preset_name: String::new(),
        };
        let layers = app.settings.layers.clone();
        for (key, _, b) in toggles(&mut app.view.show, &mut app.hud) {
            if let Some(v) = layers.get(key) {
                *b = *v;
            }
        }
        app.load(preset);
        app
    }

    /// App.load: the scene in a box of its preset's size, shaped like the stage.
    fn load(&mut self, name: &str) {
        let same = name == self.preset;
        let b = data().box_scale.get(name).copied().unwrap_or(1.0);
        let s = self.scale.sqrt();
        let w = 800.0 * s * b;
        let (sw, sh) = self.stage_size;
        let h = (w * sh as f64 / sw as f64).round_ties_even();
        let set = [("W", w), ("H", h), ("D", data().sim.depth * b)];
        let (e, cool) = Engine::load_with(name, self.scale, None, &set);
        let old = (self.e.w.p.at("W"), self.e.w.p.at("H"));
        self.e = e;
        self.cool = cool;
        let keep = same && old == (w, h);
        self.preset = name.to_string();
        if name != "collider" {
            self.last_sandbox = name.to_string();
        }
        self.box_mult = b;
        if !keep {
            // every scene opens head-on; the View menu turns it
            if !same {
                self.view.camera = Camera::FRONT;
            }
            self.view.zoom = 1.0;
            self.view.cam = (0.0, 0.0);
            if b > 1.0 {
                self.view.zoom = b;
                self.view.cam = (0.5 * w * (1.0 - 1.0 / b), 0.5 * h * (1.0 - 1.0 / b));
            }
        }
        self.plots.clear();
    }

    /// Reset: the scene's particles start over; the settings stay (every
    /// slider, rule switch and collider setting). A scene that cools from a
    /// hot start (plasma) starts hot again.
    fn reset(&mut self) {
        let old = self.e.w.p.clone();
        let p = self.preset.clone();
        self.load(&p);
        let cools = self.cool.is_some();
        for k in kept_keys() {
            if cools && k == "T" {
                continue;
            }
            if let Some(v) = old.0.get(&k) {
                self.e.w.p.set(&k, *v);
            }
        }
    }

    fn timescale(&self) -> f64 {
        SPEED_UNIT * self.speed
    }

    /// Switch workspace. Sandbox and Collider each keep their own world, so
    /// going back resumes where it was.
    fn set_page(&mut self, to: Page) {
        if to == self.page {
            return;
        }
        if to == Page::Studio {
            self.back = self.page;
            self.page = to;
            self.was_running = self.running;
            self.running = false;
            self.studio.warm();
            return;
        }
        if self.page == Page::Studio {
            self.running = self.was_running;
            if to == self.back {
                self.page = to;
                return;
            }
        }
        self.page = to;
        let want = if to == Page::Collider { "collider".to_string() } else { self.last_sandbox.clone() };
        if self.preset == want {
            return;
        }
        let here = Stash {
            e: std::mem::replace(&mut self.e, Engine::load("blank", 0.0, Some(0)).0),
            preset: self.preset.clone(),
            cool: self.cool,
            zoom: self.view.zoom,
            cam: self.view.cam,
            box_mult: self.box_mult,
        };
        match self.stash.replace(here) {
            Some(s) if s.preset == want => {
                self.e = s.e;
                self.preset = s.preset;
                self.cool = s.cool;
                self.view.zoom = s.zoom;
                self.view.cam = s.cam;
                self.box_mult = s.box_mult;
                self.plots.clear();
                // the stage may have changed shape while it was away
                let (sw, sh) = self.stage_size;
                let nh = (self.e.w.p.at("W") * sh as f64 / sw as f64).round_ties_even();
                rescale_height(&mut self.e, nh);
            }
            _ => self.load(&want),
        }
    }

    fn world_scale(&self) -> f64 {
        self.view.w as f64 / self.e.w.p.at("W") * self.view.zoom
    }

    /// stage px (physical) -> plane point: the world point in the head-on
    /// view, the point on the camera's picture plane when it is turned
    fn to_world(&self, px: f64, py: f64) -> (f64, f64) {
        let s = self.world_scale();
        let (w, h) = (self.e.w.p.at("W"), self.e.w.p.at("H"));
        let (ox, oy) = hepmation_render::scene::out_off(&self.view, w, h);
        let cam = if self.view.zoom > 1.0 { self.view.cam } else { (-ox, -oy) };
        if !self.view.camera.is_front() {
            return (cam.0 + px / s, cam.1 + py / s);
        }
        ((cam.0 + px / s).rem_euclid(w), (cam.1 + py / s).rem_euclid(h))
    }

    fn proj(&self) -> Option<hepmation_render::camera::Proj> {
        let p = &self.e.w.p;
        (!self.view.camera.is_front()).then(|| self.view.camera.proj(p.at("W"), p.at("H"), p.get("D", 0.0)))
    }

    /// stage px -> (world x, y, z): z is None in the head-on view (the scene picks it)
    fn to_world3(&self, px: f64, py: f64) -> (f64, f64, Option<f64>) {
        let (x, y) = self.to_world(px, py);
        match self.proj() {
            None => (x, y, None),
            Some(pj) => {
                let w = pj.unproject(x, y);
                (w[0], w[1], (self.e.w.p.get("D", 0.0) > 0.0).then_some(w[2]))
            }
        }
    }

    /// the quark nearest a stage px, as seen through the camera
    fn pick(&self, px: f64, py: f64, maxd2: f64) -> Option<usize> {
        let (x, y) = self.to_world(px, py);
        let Some(pj) = self.proj() else { return nearest(&self.e, x, y, maxd2) };
        let q = &self.e.w.q;
        (0..self.e.w.n)
            .map(|i| {
                let (a, b, _, _) = pj.point(q.x[i], q.y[i], q.z[i]);
                (i, (a - x).powi(2) + (b - y).powi(2))
            })
            .filter(|b| b.1 < maxd2)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|b| b.0)
    }

    /// a drag on the picture plane -> a world direction
    fn plane_to_world(&self, dx: f64, dy: f64) -> [f64; 3] {
        match self.proj() {
            None => [dx, dy, 0.0],
            Some(pj) => pj.unrot([dx, dy, 0.0]),
        }
    }

    /// The View section: camera presets, perspective, free angles.
    fn camera_ui(&mut self, ui: &mut egui::Ui) {
        let cur = self.view.camera.preset_name();
        ui.horizontal_wrapped(|ui| {
            for (name, label) in PRESETS {
                if ui.selectable_label(cur == Some(name), label).clicked() {
                    self.view.camera = Camera::preset(name).unwrap();
                }
            }
        });
        let c = &mut self.view.camera;
        ui.horizontal(|ui| {
            ui.checkbox(&mut c.persp, "Perspective");
            if cur.is_none() {
                ui.label(RichText::new("custom angle").color(MUTED));
            }
        });
        ui.add(egui::Slider::new(&mut c.yaw, -180.0..=180.0).text("turn °").fixed_decimals(0));
        ui.add(egui::Slider::new(&mut c.pitch, -90.0..=90.0).text("tilt °").fixed_decimals(0));
        ui.label(RichText::new("Alt-drag on the stage to orbit").color(MUTED));
    }

    fn set_zoom(&mut self, z: f64, at: (f64, f64)) {
        let z = z.clamp(ZOOM_MIN, ZOOM_MAX * self.box_mult);
        let (wx, wy) = self.to_world(at.0, at.1);
        self.view.zoom = z;
        if z <= 1.0001 {
            // zoomed out past the whole box: centered, no pan
            self.view.zoom = if z > 0.9999 { 1.0 } else { z };
            self.view.cam = (0.0, 0.0);
            return;
        }
        let s = self.world_scale();
        let (w, h) = (self.e.w.p.at("W"), self.e.w.p.at("H"));
        if !self.view.camera.is_front() {
            self.view.cam = (wx - at.0 / s, wy - at.1 / s);
            return;
        }
        self.view.cam = ((wx - at.0 / s).rem_euclid(w), (wy - at.1 / s).rem_euclid(h));
    }

    fn tick(&mut self, n: usize) {
        let ts = self.timescale();
        let dt = data().sim.dt * ts;
        let t0 = Instant::now();
        let mut done = 0;
        for _ in 0..n {
            // keep the window responsive: past the frame budget the sim runs
            // slower instead of the UI stalling
            if done > 0 && t0.elapsed().as_secs_f64() > PHYS_BUDGET {
                break;
            }
            done += 1;
            if let Some(c) = self.cool {
                let t = self.e.w.p.at("T");
                let nt = c.max(t * 0.9985f64.powf(ts));
                self.e.w.p.set("T", nt);
                if nt <= c + 1e-4 {
                    self.cool = None;
                }
            }
            self.e.step(dt);
        }
        self.behind = done < n;
        if done > 0 {
            let ms = 1000.0 * t0.elapsed().as_secs_f64() / done as f64;
            self.step_ms = 0.9 * self.step_ms + 0.1 * ms;
        }
    }

    fn targets(&mut self, frame: &eframe::Frame, size: (u32, u32)) {
        if self.tg.as_ref().is_some_and(|t| t.size == size) {
            return;
        }
        let (Some(gpu), Some(rs)) = (self.gpu.as_ref(), frame.wgpu_render_state()) else { return };
        let stage = Layer::new(gpu, size.0, size.1, Blend::Alpha);
        let add = Layer::new(gpu, size.0, size.1, Blend::Max);
        let (fin, fin_view) = gpu.target(size.0, size.1, "final");
        let mut r = rs.renderer.write();
        let tex = match self.tg.take() {
            Some(old) => {
                r.update_egui_texture_from_wgpu_texture(&rs.device, &fin_view, wgpu::FilterMode::Linear, old.tex);
                old.tex
            }
            None => r.register_native_texture(&rs.device, &fin_view, wgpu::FilterMode::Linear),
        };
        self.tg = Some(Targets { size, stage, add, fin, fin_view, tex });
    }

    fn render(&mut self) {
        let (Some(gpu), Some(tg)) = (self.gpu.as_mut(), self.tg.as_mut()) else { return };
        let t0 = Instant::now();
        if self.e.w.class_n != self.e.w.n as i64 {
            self.e.classify();
        }
        let texts = self.scene.draw(gpu, &mut tg.stage, &mut tg.add, &self.e, &self.view);
        self.hud.draw(&mut self.scene, gpu, &mut tg.stage, &self.e, self.view.w, self.view.h);
        self.hud.draw_pdf_credit(&mut self.scene, gpu, &mut tg.stage, &self.e, self.view.w);
        self.scene.draw_texts(gpu, &mut tg.stage, &texts);
        tg.stage.flush(gpu);
        let (w, h) = tg.size;
        let r = [0.0, 0.0, w as f32, h as f32];
        gpu.clear(&tg.fin_view, [0.0, 0.0, 0.0, 1.0]);
        gpu.composite(&tg.fin_view, (w, h), &tg.stage.view, r, None, false);
        if self.view.show.bloom {
            gpu.bloom_onto(&tg.fin_view, (w, h), &tg.stage.view, (w, h), r);
        }
        let _ = &tg.fin;
        self.draw_ms = 0.9 * self.draw_ms + 0.1 * 1000.0 * t0.elapsed().as_secs_f64();
    }

    /// App.track_kick: follow the kicked quark (indices shift when others die).
    fn track_kick(&mut self) -> Option<usize> {
        let (i, kx, ky) = self.kick?;
        let q = &self.e.w.q;
        let i = if i < self.e.w.n && (q.x[i] - kx).powi(2) + (q.y[i] - ky).powi(2) < 100.0 { Some(i) } else {
            nearest(&self.e, kx, ky, 100.0) };
        self.kick = i.map(|i| (i, self.e.w.q.x[i], self.e.w.q.y[i]));
        i
    }

    fn keys(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        ctx.input(|i| {
            if i.key_pressed(Key::Space) {
                self.running = !self.running;
            }
            if i.key_pressed(Key::Z) {
                self.view.zoom = 1.0;
                self.view.cam = (0.0, 0.0);
            }
            if i.key_pressed(Key::OpenBracket) {
                self.speed = (self.speed / 1.25).max(SPEED_MIN);
            }
            if i.key_pressed(Key::CloseBracket) {
                self.speed = (self.speed * 1.25).min(SPEED_MAX);
            }
        });
        let mut toggles = Vec::new();
        ctx.input(|i| {
            for (key, name) in [(Key::F, "tubes"), (Key::G, "gluons"), (Key::H, "halos"), (Key::X, "grid"), (Key::Y, "photons"),
                                (Key::N, "letters"), (Key::V, "loops"), (Key::O, "origin")] {
                if i.key_pressed(key) {
                    toggles.push(name);
                }
            }
            if i.key_pressed(Key::R) {
                toggles.push("reset");
            }
            if i.key_pressed(Key::S) {
                toggles.push("step");
            }
            if i.key_pressed(Key::Enter) {
                toggles.push("fire");
            }
            if i.key_pressed(Key::P) && i.modifiers.is_none() {
                toggles.push("plots");
            }
        });
        for t in toggles {
            match t {
                "reset" => self.reset(),
                "fire" => crate::collider_ui::fire(&mut self.e),
                "plots" => self.toggle_plots(),
                "step" => {
                    self.running = false;
                    self.tick(1);
                }
                name => {
                    let sh = &mut self.view.show;
                    let b = match name {
                        "tubes" => &mut sh.tubes,
                        "gluons" => &mut sh.gluons,
                        "halos" => &mut sh.halos,
                        "grid" => &mut sh.grid,
                        "photons" => &mut sh.photons,
                        "letters" => &mut sh.letters,
                        "origin" => &mut sh.origin,
                        _ => &mut sh.loops,
                    };
                    *b = !*b;
                }
            }
        }
    }

    /// Show or hide the live plots; remembered for the next start.
    fn toggle_plots(&mut self) {
        self.settings.plots = !self.settings.plots;
        self.settings.save();
    }

    /// The Settings window (qt/settings.py SettingsDialog, the parts the
    /// native app has so far).
    fn settings_ui(&mut self, ctx: &egui::Context) {
        let mut open = self.settings_open;
        let mut changed = false;
        egui::Window::new("Settings").default_pos([320.0, 60.0]).open(&mut open).resizable(false).collapsible(false).show(ctx, |ui| {
            let st = &mut self.settings;
            egui::Grid::new("set_sim").num_columns(2).show(ui, |ui| {
                ui.label("Start scene");
                egui::ComboBox::from_id_salt("start")
                    .selected_text(data().presets.iter().find(|p| p.0 == st.start).map_or(st.start.as_str(), |p| p.1.as_str()))
                    .show_ui(ui, |ui| {
                        for (name, desc) in &data().presets {
                            changed |= ui.selectable_value(&mut st.start, name.clone(), desc).changed();
                        }
                    });
                ui.end_row();
                ui.label("Speed at start");
                changed |= ui.add(egui::Slider::new(&mut st.speed, SPEED_MIN..=SPEED_MAX).logarithmic(true).max_decimals(2)).changed();
                ui.end_row();
                ui.label("Particle scale").on_hover_text("Every scene's particle count (and box area) times this; applies on the next scene load.");
                changed |= ui.add(egui::Slider::new(&mut st.scale, 0.25..=16.0).logarithmic(true)).changed();
                ui.end_row();
            });
            egui::CollapsingHeader::new("Advanced").default_open(false).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Steps per frame").on_hover_text(
                        "Sim steps run each frame (default 1). Each step's size is set by Speed; more steps per frame \
                         make the sim run faster without making the steps coarser, if the computer keeps up.");
                    if ui.add(egui::Slider::new(&mut self.substeps, 1..=60)).changed() {
                        st.substeps = self.substeps;
                        changed = true;
                    }
                });
            });
            ui.separator();
            ui.horizontal(|ui| {
                if ui.button("Save display toggles as default").clicked() {
                    st.layers = toggles(&mut self.view.show, &mut self.hud).into_iter().map(|(k, _, b)| (k.to_string(), *b)).collect();
                    changed = true;
                }
                if ui.button("Forget them").clicked() {
                    st.layers.clear();
                    changed = true;
                }
            });
            ui.separator();
            ui.label(RichText::new("Physics presets").strong());
            ui.horizontal(|ui| {
                ui.text_edit_singleline(&mut self.preset_name);
                let name = self.preset_name.trim().to_string();
                if ui.add_enabled(!name.is_empty(), egui::Button::new("Save current physics")).clicked() {
                    let p = &self.e.w.p;
                    let vals = phys_keys().into_iter().filter_map(|k| p.0.get(&k).map(|v| (k, *v))).collect();
                    st.presets.insert(name, vals);
                    changed = true;
                }
            });
            let mut apply = None;
            let mut del = None;
            for name in st.presets.keys() {
                ui.horizontal(|ui| {
                    ui.label(name);
                    if ui.small_button("Apply").clicked() {
                        apply = Some(name.clone());
                    }
                    if ui.small_button("Delete").clicked() {
                        del = Some(name.clone());
                    }
                });
            }
            if let Some(n) = apply {
                for (k, v) in &st.presets[&n] {
                    self.e.w.p.set(k, *v);
                }
            }
            if let Some(n) = del {
                st.presets.remove(&n);
                changed = true;
            }
            ui.separator();
            ui.label(RichText::new(match crate::settings::path() {
                Some(p) => format!("Saved in {}", p.display()),
                None => "No config folder: settings are not saved".into(),
            }).small().color(Color32::from_rgb(154, 157, 179)));
        });
        self.settings_open = open;
        if changed {
            if self.scale != self.settings.scale {
                self.scale = self.settings.scale;
            }
            self.settings.save();
        }
    }

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("HEPmation").size(22.0).strong().color(Color32::WHITE));
            ui.add_space(16.0);
            self.page_switch(ui);
            ui.separator();
            if ui.button(if self.running { "Pause" } else { "Play" }).clicked() {
                self.running = !self.running;
            }
            if ui.button("Step").clicked() {
                self.running = false;
                self.tick(1);
            }
            if ui.button("Settings").on_hover_text("Ctrl+,").clicked() {
                self.settings_open = !self.settings_open;
            }
            if ui.selectable_label(self.settings.plots, "Plots").on_hover_text("Live plots under the stage (P)").clicked() {
                self.toggle_plots();
            }
            if ui.button("Reset").on_hover_text("Start the scene's particles over; your settings stay (R)").clicked() {
                self.reset();
            }
            ui.separator();
            ui.label("Speed").on_hover_text("Simulated time per frame ([ and ] keys). 1 is the old time speed 0.3.");
            ui.add(egui::Slider::new(&mut self.speed, SPEED_MIN..=SPEED_MAX).logarithmic(true).max_decimals(2).suffix("×"));
            ui.separator();
            let t_fm = self.e.w.t * 0.4;
            let fps = self.last_fps.2;
            ui.label(RichText::new(format!("t = {t_fm:.1} fm/c   {} quarks   {fps:.0} fps   step {:.2} ms   draw {:.1} ms",
                                           self.e.w.n, self.step_ms, self.draw_ms)).color(Color32::from_rgb(154, 157, 179)));
            if self.behind {
                ui.label(RichText::new("slowed: physics over the frame budget").color(Color32::from_rgb(255, 179, 71)))
                    .on_hover_text("Each frame runs at most 35 ms of physics so the window stays responsive; lower Steps per frame (Settings, Advanced) to run at the set speed.");
            }
        });
    }

    /// Sandbox / Collider / Studio tabs (Ctrl+1/2/3). Studio pauses the
    /// live sim and starts a Python worker in the background so the first
    /// Run is quick.
    fn page_switch(&mut self, ui: &mut egui::Ui) {
        let mut to = None;
        for (p, label) in [(Page::Sandbox, "Sandbox"), (Page::Collider, "Collider"), (Page::Studio, "Studio")] {
            if ui.selectable_label(self.page == p, RichText::new(label).size(16.0)).clicked() {
                to = Some(p);
            }
        }
        if let Some(p) = to {
            self.set_page(p);
        }
    }

    fn side(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            egui::CollapsingHeader::new("Scenes").default_open(true).show(ui, |ui| {
                let mut pick = None;
                for (name, desc) in data().presets.iter().filter(|p| p.0 != "collider") {
                    let on = *name == self.preset;
                    if ui.selectable_label(on, desc).clicked() {
                        pick = Some(name.clone());
                    }
                }
                if let Some(p) = pick {
                    self.load(&p);
                }
            });
            egui::CollapsingHeader::new("Temperature").default_open(true).show(ui, |ui| self.temperature_ui(ui));
            egui::CollapsingHeader::new("View").default_open(true).show(ui, |ui| self.camera_ui(ui));
            egui::CollapsingHeader::new("Display").default_open(false).show(ui, |ui| self.display_ui(ui));
            egui::CollapsingHeader::new("Add particles").default_open(true).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.checkbox(&mut self.anti, "Antimatter");
                    ui.label(RichText::new("click: add, drag: launch").color(Color32::from_rgb(154, 157, 179)));
                });
                ui.horizontal_wrapped(|ui| {
                    for (name, label) in SPAWN {
                        let on = self.spawn == Some(name);
                        if ui.selectable_label(on, label).clicked() {
                            self.spawn = if on { None } else { Some(name) };
                        }
                    }
                });
                let lo = 1.0;
                let mut v = self.e.w.p.get("launchE", 500.0);
                if ui.add(egui::Slider::new(&mut v, lo..=1.0e6).logarithmic(true).text("launch MeV")).changed() {
                    self.e.w.p.set("launchE", v);
                }
            });
            self.physics_sections(ui);
        });
    }

    /// The Collider tab's side panel.
    fn collider_side(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            let mut ask = None;
            egui::CollapsingHeader::new("Collider").default_open(true).show(ui, |ui| {
                ask = crate::collider_ui::panel(ui, &mut self.e, &mut self.picker, &mut self.col_panel,
                                                &mut |ui, e, k| slider(ui, e, k));
            });
            if let Some(crate::collider_ui::Ask::Studio(code)) = ask {
                self.studio.add_scene(&code);
                self.set_page(Page::Studio);
            }
            if self.e.w.p.get("collider", 0.0) > 0.5 && self.e.w.p.get("colMode", 0.0).round() != 0.0 {
                egui::CollapsingHeader::new("Parton densities (PDF)").default_open(false).show(ui, |ui| {
                    if crate::collider_ui::pdf_panel(ui, &mut self.settings.pdf_set, &mut self.pdf_err) {
                        self.studio.pdf_set = self.settings.pdf_set.clone();
                        self.settings.save();
                    }
                });
            }
            egui::CollapsingHeader::new("View").default_open(true).show(ui, |ui| self.camera_ui(ui));
            egui::CollapsingHeader::new("Display").default_open(false).show(ui, |ui| self.display_ui(ui));
            self.physics_sections(ui);
        });
    }

    fn display_ui(&mut self, ui: &mut egui::Ui) {
        egui::Grid::new("show").num_columns(3).show(ui, |ui| {
            let items = toggles(&mut self.view.show, &mut self.hud);
            for (i, (_, label, b)) in items.into_iter().enumerate() {
                ui.checkbox(b, label);
                if i % 3 == 2 {
                    ui.end_row();
                }
            }
        });
    }

    fn physics_sections(&mut self, ui: &mut egui::Ui) {
        for (title, keys) in SECTIONS {
            egui::CollapsingHeader::new(title).default_open(false).show(ui, |ui| {
                for key in keys {
                    slider(ui, &mut self.e, key);
                }
            });
        }
    }

    /// The Temperature section (qt/panels.py): the bath temperature, its
    /// friction and range, the thermostat, and Cool down.
    fn temperature_ui(&mut self, ui: &mut egui::Ui) {
        let t0 = self.e.w.p.get("T", 0.0);
        slider(ui, &mut self.e, "T");
        if self.e.w.p.get("T", 0.0) != t0 {
            // a hand on the dial stops the automatic cooling
            self.cool = None;
        }
        let th = self.e.w.p.get("thermo", 0.0) as i64;
        ui.horizontal(|ui| {
            ui.label("Thermostat");
            for (k, name) in ["Langevin", "Pairwise", "Off"].into_iter().enumerate() {
                if ui.selectable_label(th == k as i64, name).clicked() {
                    self.e.w.p.set("thermo", k as f64);
                }
            }
        });
        slider(ui, &mut self.e, "gamma");
        if th == 1 {
            slider(ui, &mut self.e, "rDPD");
        }
        ui.horizontal(|ui| {
            let mev = data().unit_of.get("T").map_or(1.0, |u| u.1);
            match self.cool {
                Some(c) => {
                    ui.label(RichText::new(format!("cooling to {:.0} MeV", c * mev)).color(MUTED));
                    if ui.small_button("Stop").clicked() {
                        self.cool = None;
                    }
                }
                None => {
                    if ui.button("Cool down").on_hover_text("Lower the temperature slowly to about 1 MeV").clicked() {
                        self.cool = Some(COOL_T);
                    }
                }
            }
        });
    }

    fn stage_ui(&mut self, ui: &mut egui::Ui, frame: &eframe::Frame) {
        let avail = ui.available_size();
        let ppp = ui.ctx().pixels_per_point();
        let size = ((avail.x * ppp).max(64.0) as u32, (avail.y * ppp).max(64.0) as u32);
        if size != self.stage_size {
            // the box keeps its height: App.sync_height reshapes it to the stage
            self.stage_size = size;
            let w = self.e.w.p.at("W");
            let nh = (w * size.1 as f64 / size.0 as f64).round_ties_even();
            rescale_height(&mut self.e, nh);
        }
        self.view.w = size.0;
        self.view.h = size.1;
        self.targets(frame, size);
        let (rect, resp) = ui.allocate_exact_size(Vec2::new(size.0 as f32 / ppp, size.1 as f32 / ppp), Sense::click_and_drag());
        // input
        let to_px = |p: egui::Pos2| (((p.x - rect.min.x) * ppp) as f64, ((p.y - rect.min.y) * ppp) as f64);
        if let Some(hp) = resp.hover_pos() {
            let (px, py) = to_px(hp);
            self.view.mouse_w = self.to_world(px, py);
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll != 0.0 {
                let z = self.view.zoom * (1.0015f64).powf(scroll as f64);
                self.set_zoom(z, (px, py));
            }
        }
        if resp.drag_started_by(PointerButton::Middle) {
            if let Some(p) = resp.interact_pointer_pos() {
                self.pan = Some((p, self.view.cam));
            }
        }
        if let (Some((p0, cam0)), Some(p)) = (self.pan, resp.interact_pointer_pos()) {
            if self.view.zoom > 1.0 {
                let s = self.world_scale();
                let (w, h) = (self.e.w.p.at("W"), self.e.w.p.at("H"));
                let d = p - p0;
                let c = (cam0.0 - (d.x * ppp) as f64 / s, cam0.1 - (d.y * ppp) as f64 / s);
                self.view.cam = if self.view.camera.is_front() { (c.0.rem_euclid(w), c.1.rem_euclid(h)) } else { c };
            }
        }
        if resp.drag_stopped_by(PointerButton::Middle) {
            self.pan = None;
        }
        // alt-drag: orbit the camera about the box center
        let alt = ui.input(|i| i.modifiers.alt);
        if alt && resp.drag_started_by(PointerButton::Primary) {
            if let Some(p) = resp.interact_pointer_pos() {
                self.orbit = Some((p, self.view.camera));
            }
        }
        if let (Some((p0, c0)), Some(p)) = (self.orbit, resp.interact_pointer_pos()) {
            let d = p - p0;
            let mut c = c0;
            c.yaw = (c0.yaw - 0.4 * d.x as f64 + 180.0).rem_euclid(360.0) - 180.0;
            c.pitch = (c0.pitch + 0.4 * d.y as f64).clamp(-90.0, 90.0);
            self.view.camera = c;
        }
        if self.orbit.is_some() && resp.drag_stopped_by(PointerButton::Primary) {
            self.orbit = None;
        }
        let orbiting = self.orbit.is_some() || alt;
        // ctrl-click: remove the nearest quark
        if resp.clicked_by(PointerButton::Primary) && ui.input(|i| i.modifiers.command) {
            if let Some(p) = resp.interact_pointer_pos() {
                let (px, py) = to_px(p);
                if let Some(i) = self.pick(px, py, 400.0) {
                    self.e.remove(i);
                    self.e.classify();
                }
            }
        }
        // kick: right-drag, or left-drag with no particle picked (App.start_kick / release)
        let kick_btn = if self.spawn.is_none() { [PointerButton::Secondary, PointerButton::Primary] } else {
            [PointerButton::Secondary, PointerButton::Secondary] };
        if !orbiting && kick_btn.iter().any(|&b| resp.drag_started_by(b)) {
            if let Some(p) = resp.interact_pointer_pos() {
                let (px, py) = to_px(p);
                self.kick = self.pick(px, py, 625.0).map(|i| (i, self.e.w.q.x[i], self.e.w.q.y[i]));
            }
        }
        let ki = self.track_kick();
        self.view.kick = ki;
        if kick_btn.iter().any(|&b| resp.drag_stopped_by(b)) {
            if let Some(i) = ki {
                let (mx, my) = self.view.mouse_w;
                // the drag on the picture plane, from the quark to the mouse
                let q = &self.e.w.q;
                let (qx, qy) = match self.proj() {
                    None => (q.x[i], q.y[i]),
                    Some(pj) => {
                        let (a, b, _, _) = pj.point(q.x[i], q.y[i], q.z[i]);
                        (a, b)
                    }
                };
                let mut dv = self.plane_to_world((mx - qx) * KICK_GAIN, (my - qy) * KICK_GAIN);
                let v = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt();
                let vmax = self.e.w.p.at("vmax");
                if v > vmax {
                    dv = dv.map(|a| a * vmax / v);
                }
                self.e.w.q.vx[i] += dv[0];
                self.e.w.q.vy[i] += dv[1];
                if self.e.w.p.get("D", 0.0) > 0.0 {
                    self.e.w.q.vz[i] += dv[2];
                }
            }
            self.kick = None;
            self.view.kick = None;
        }
        if let Some(name) = self.spawn {
            if !orbiting && resp.drag_started_by(PointerButton::Primary) {
                if let Some(p) = resp.interact_pointer_pos() {
                    let (px, py) = to_px(p);
                    self.press = Some((p, self.to_world(px, py)));
                    self.press3 = Some(self.to_world3(px, py));
                }
            }
            if let Some((p0, w0)) = self.press {
                self.view.aim = Some((w0.0, w0.1, name == "gamma"));
                if resp.drag_stopped_by(PointerButton::Primary) {
                    let p1 = resp.interact_pointer_pos().unwrap_or(p0);
                    let (w, h) = (self.e.w.p.at("W"), self.e.w.p.at("H"));
                    let s = self.world_scale();
                    let (dx, dy) = (((p1.x - p0.x) * ppp) as f64 / s, ((p1.y - p0.y) * ppp) as f64 / s);
                    let _ = (w, h);
                    let (x0, y0, z0) = self.press3.take().unwrap_or((w0.0, w0.1, None));
                    if dx.hypot(dy) * s > 8.0 {
                        let te = self.e.w.p.get("launchE", 500.0);
                        let d = self.plane_to_world(dx, dy);
                        self.e.launch(name, x0, y0, d[0], d[1], te, self.anti, z0, d[2]);
                    } else {
                        self.e.spawn(name, x0, y0, z0, self.anti);
                    }
                    self.press = None;
                    self.view.aim = None;
                }
            }
            if resp.clicked_by(PointerButton::Primary) && !ui.input(|i| i.modifiers.command) && !orbiting {
                if let Some(p) = resp.interact_pointer_pos() {
                    let (px, py) = to_px(p);
                    let (x, y, z) = self.to_world3(px, py);
                    self.e.spawn(name, x, y, z, self.anti);
                }
            }
        }
        self.render();
        if let Some(tg) = &self.tg {
            ui.painter().image(tg.tex, rect, egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)), Color32::WHITE);
        }
    }
}

const KICK_GAIN: f64 = 0.04;

/// One parameter slider (label, guess badge, value in physical units).
pub fn slider(ui: &mut egui::Ui, e: &mut Engine, key: &str) {
    let Some(sp) = data().sliders.iter().find(|s| s.0 == key) else { return };
    let (_, label, lo, hi, step, tip, guess) = sp;
    let mut v = e.w.p.get(key, *lo);
    let log = data().log_sliders.iter().any(|s| s == key);
    ui.horizontal(|ui| {
        ui.label(label.as_str()).on_hover_text(tip.as_str());
        if *guess {
            ui.label(RichText::new("guess").small().color(Color32::BLACK).background_color(Color32::from_rgb(255, 210, 63)));
        }
        if let Some((u, f)) = data().unit_of.get(key) {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(RichText::new(format!("{:.3} {u}", v * f)).color(Color32::from_rgb(154, 157, 179)));
            });
        }
    });
    let mut s = egui::Slider::new(&mut v, *lo..=*hi).show_value(true);
    if log {
        s = s.logarithmic(true);
    } else if *step > 0.0 {
        s = s.step_by(*step);
    }
    // egui snaps a value that sits between steps and calls that a change;
    // only a hand on the slider writes, so a cooling T is not frozen
    let r = ui.add(s);
    if r.changed() && (r.dragged() || r.clicked() || r.has_focus() || r.is_pointer_button_down_on()) {
        e.w.p.set(key, v);
    }
}


/// The display toggles: (settings key, label, value).
fn toggles<'a>(sh: &'a mut Show, hd: &'a mut Hud) -> [(&'static str, &'static str, &'a mut bool); 22] {
    [
        ("tubes", "Tubes", &mut sh.tubes), ("gluons", "Gluons", &mut sh.gluons), ("halos", "Halos", &mut sh.halos),
        ("grid", "Grid", &mut sh.grid), ("sea", "Sea", &mut sh.sea), ("bosons", "Bosons", &mut sh.bosons),
        ("quarks", "Quarks", &mut sh.quarks), ("photons", "Photons", &mut sh.photons), ("leptons", "e μ τ", &mut sh.leptons),
        ("neutrinos", "Neutrinos", &mut sh.neutrinos), ("virtual", "Virtual γ", &mut sh.virtual_),
        ("pions", "Pions", &mut sh.pions), ("atoms", "Atoms", &mut sh.atoms), ("flashes", "Flashes", &mut sh.flashes),
        ("bloom", "Glow", &mut sh.bloom), ("letters", "Letters", &mut sh.letters), ("loops", "Loops", &mut sh.loops),
        ("hud", "HUD", &mut sh.hud), ("origin", "Origin", &mut sh.origin), ("far", "Far balls", &mut sh.far), ("ledger", "Ledger", &mut hd.ledger), ("decays", "Decay list", &mut hd.decays),
    ]
}

/// The parameters a physics preset holds: every slider but the box depth and
/// the per-shot energies, plus the rule switches (qt/settings.py PHYS_KEYS).
fn phys_keys() -> Vec<String> {
    data().sliders.iter().map(|s| s.0.clone()).filter(|k| !["D", "launchE", "colE"].contains(&k.as_str()))
        .chain(["flavor", "strings", "thermo"].into_iter().map(String::from)).collect()
}
/// seconds of physics per frame before the sim slows down instead of the UI
const PHYS_BUDGET: f64 = 0.035;

/// Sim.nearest: the quark nearest (x, y) within sqrt(maxd2).
fn nearest(e: &Engine, x: f64, y: f64, maxd2: f64) -> Option<usize> {
    let q = &e.w.q;
    let mut best: Option<(usize, f64)> = None;
    for i in 0..e.w.n {
        let d2 = (q.x[i] - x).powi(2) + (q.y[i] - y).powi(2);
        if best.map_or(true, |b| d2 < b.1) {
            best = Some((i, d2));
        }
    }
    best.filter(|b| b.1 < maxd2).map(|b| b.0)
}

/// Sim.rescale_height on the native world.
fn rescale_height(e: &mut Engine, new_h: f64) {
    let w = &mut e.w;
    let old = w.p.at("H");
    if old <= 0.0 || new_h == old {
        return;
    }
    let f = new_h / old;
    for i in 0..w.n {
        w.q.y[i] = (w.q.y[i] * f).min(new_h - 1e-9);
    }
    for i in 0..w.fx.n as usize {
        w.fx.y[i] *= f;
    }
    for i in 0..w.pv.n as usize {
        w.pv.y0[i] *= f;
        w.pv.y1[i] *= f;
    }
    for i in 0..w.ph.n as usize {
        w.ph.y[i] = (w.ph.y[i] * f).min(new_h - 1e-9);
    }
    for i in 0..w.lep.n as usize {
        w.lep.y[i] = (w.lep.y[i] * f).min(new_h - 1e-9);
    }
    w.p.set("H", new_h);
}

/// The text over the stage that the old app drew itself: the decay log.
impl eframe::App for HepApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let tab = ctx.input(|i| {
            [(Key::Num1, Page::Sandbox), (Key::Num2, Page::Collider), (Key::Num3, Page::Studio)]
                .into_iter().find(|(k, _)| i.modifiers.command && i.key_pressed(*k)).map(|(_, p)| p)
        });
        if let Some(p) = tab {
            self.set_page(p);
        }
        if ctx.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, Key::Comma)) {
            self.settings_open = !self.settings_open;
        }
        if self.page != Page::Studio {
            self.keys(&ctx);
        }
        if self.running {
            self.tick(self.substeps);
        }
        self.frame += 1;
        if self.frame == 2 && std::env::var_os("HEP_TIMING").is_some() {
            let t = crate::START.get().map(|s| s.elapsed().as_secs_f64()).unwrap_or(0.0);
            eprintln!("first frame after {:.3} s", t);
        }
        if self.frame % 8 == 0 {
            self.e.classify();
            let t = self.e.w.t * 0.4;
            self.plots.sample(&self.e, t);
        }
        let now = Instant::now();
        let el = now.duration_since(self.last_fps.0).as_secs_f64();
        if el > 0.5 {
            self.last_fps = (now, self.frame, (self.frame - self.last_fps.1) as f64 / el);
        }
        if self.page == Page::Studio {
            egui::Panel::top("top").show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("HEPmation").size(22.0).strong().color(Color32::WHITE));
                    ui.add_space(16.0);
                    self.page_switch(ui);
                });
            });
            self.settings_ui(&ctx);
            egui::CentralPanel::default().show(ui, |ui| self.studio.ui(ui));
            let f = self.studio.file().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
            if f != self.settings.last_file {
                self.settings.last_file = f;
                self.settings.save();
            }
            ctx.request_repaint();
            return;
        }
        egui::Panel::top("top").show(ui, |ui| self.top_bar(ui));
        self.settings_ui(&ctx);
        egui::Panel::right("side").exact_size(PANEL_W).show(ui, |ui| {
            if self.page == Page::Collider {
                self.collider_side(ui)
            } else {
                self.side(ui)
            }
        });
        if self.settings.plots {
            egui::Panel::bottom("plots").exact_size(PLOTS_H).show(ui, |ui| self.plots.ui(ui));
        }
        egui::CentralPanel::default().frame(egui::Frame::NONE.fill(Color32::BLACK)).show(ui, |ui| self.stage_ui(ui, frame));
        ctx.request_repaint();
    }

    fn on_exit(&mut self) {
        self.studio.shutdown();
    }
}

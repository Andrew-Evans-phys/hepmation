//! The window: stage (hepmation-render on eframe's wgpu device), the side
//! panel (scenes, display, add, collider, settings), live plots and the
//! controls of the old app (play, step, reset, zoom, pan, spawn, launch).

use crate::plots::Plots;
use eframe::egui::{self, Color32, Key, PointerButton, RichText, Sense, Vec2};
use hepmation_engine::consts::data;
use hepmation_engine::Engine;
use hepmation_render::gpu::{Blend, Gpu, Layer};
use crate::settings::Settings;
use hepmation_render::hud::Hud;
use hepmation_render::scene::{Scene, Show, View};
use hepmation_render::wgpu;
use std::time::Instant;

const ZOOM_MAX: f64 = 12.0;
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
    timescale: f64,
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
    kick: Option<(usize, f64, f64)>,
    behind: bool,
    settings: Settings,
    settings_open: bool,
    preset_name: String,
    pan: Option<(egui::Pos2, (f64, f64))>,
    stage_size: (u32, u32),
    last_fps: (Instant, u64, f64),
    studio: crate::studio::Studio,
    page_studio: bool,
    was_running: bool,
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
        let preset = if data().presets.iter().any(|p| p.0 == preset) { preset } else { "soup" };
        let (e, cool) = Engine::load(preset, 1.0, None);
        let mut studio = crate::studio::Studio::new(st.python_cmd(), &st.last_file);
        studio.media_dir = st.media_dir.clone();
        let mut app = HepApp {
            studio,
            page_studio: false,
            was_running: true,
            e,
            preset: preset.to_string(),
            scale: st.scale.clamp(0.25, 16.0),
            cool,
            running: true,
            substeps: st.substeps.clamp(1, 60),
            timescale: st.speed.clamp(0.02, 1.0),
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
        self.box_mult = b;
        if !keep {
            self.view.zoom = 1.0;
            self.view.cam = (0.0, 0.0);
            if b > 1.0 {
                self.view.zoom = b;
                self.view.cam = (0.5 * w * (1.0 - 1.0 / b), 0.5 * h * (1.0 - 1.0 / b));
            }
        }
        self.plots.clear();
    }

    fn world_scale(&self) -> f64 {
        self.view.w as f64 / self.e.w.p.at("W") * self.view.zoom
    }

    /// stage px (physical) -> world point
    fn to_world(&self, px: f64, py: f64) -> (f64, f64) {
        let s = self.world_scale();
        let (w, h) = (self.e.w.p.at("W"), self.e.w.p.at("H"));
        ((self.view.cam.0 + px / s).rem_euclid(w), (self.view.cam.1 + py / s).rem_euclid(h))
    }

    fn set_zoom(&mut self, z: f64, at: (f64, f64)) {
        let z = z.clamp(1.0, ZOOM_MAX * self.box_mult);
        let (wx, wy) = self.to_world(at.0, at.1);
        self.view.zoom = z;
        if z <= 1.0001 {
            self.view.zoom = 1.0;
            self.view.cam = (0.0, 0.0);
            return;
        }
        let s = self.world_scale();
        let (w, h) = (self.e.w.p.at("W"), self.e.w.p.at("H"));
        self.view.cam = ((wx - at.0 / s).rem_euclid(w), (wy - at.1 / s).rem_euclid(h));
    }

    fn tick(&mut self, n: usize) {
        let dt = data().sim.dt * self.timescale;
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
                let nt = c.max(t * 0.9985f64.powf(self.timescale));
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
                self.timescale = (self.timescale / 1.25).max(0.02);
            }
            if i.key_pressed(Key::CloseBracket) {
                self.timescale = (self.timescale * 1.25).min(1.0);
            }
            if i.key_pressed(Key::Plus) || i.key_pressed(Key::Equals) {
                self.substeps = (self.substeps + 1).min(60);
            }
            if i.key_pressed(Key::Minus) {
                self.substeps = self.substeps.saturating_sub(1).max(1);
            }
        });
        let mut toggles = Vec::new();
        ctx.input(|i| {
            for (key, name) in [(Key::F, "tubes"), (Key::G, "gluons"), (Key::H, "halos"), (Key::X, "grid"), (Key::Y, "photons"),
                                (Key::N, "letters"), (Key::V, "loops")] {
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
        });
        for t in toggles {
            match t {
                "reset" => {
                    let p = self.preset.clone();
                    self.load(&p);
                }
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
                        _ => &mut sh.loops,
                    };
                    *b = !*b;
                }
            }
        }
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
                ui.label("Time speed at start");
                changed |= ui.add(egui::Slider::new(&mut st.speed, 0.02..=1.0).fixed_decimals(2)).changed();
                ui.end_row();
                ui.label("Steps per frame");
                changed |= ui.add(egui::Slider::new(&mut st.substeps, 1..=60)).changed();
                ui.end_row();
                ui.label("Particle scale").on_hover_text("Every scene's particle count (and box area) times this; applies on the next scene load.");
                changed |= ui.add(egui::Slider::new(&mut st.scale, 0.25..=16.0).logarithmic(true)).changed();
                ui.end_row();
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
            if ui.button("Settings").clicked() {
                self.settings_open = !self.settings_open;
            }
            if ui.button("Reset").clicked() {
                let p = self.preset.clone();
                self.load(&p);
            }
            ui.separator();
            ui.label("Time speed");
            ui.add(egui::Slider::new(&mut self.timescale, 0.02..=1.0).fixed_decimals(2));
            ui.label("Steps per frame");
            ui.add(egui::Slider::new(&mut self.substeps, 1..=60));
            ui.separator();
            let t_fm = self.e.w.t * 0.4;
            let fps = self.last_fps.2;
            ui.label(RichText::new(format!("t = {t_fm:.1} fm/c   {} quarks   {fps:.0} fps   step {:.2} ms   draw {:.1} ms",
                                           self.e.w.n, self.step_ms, self.draw_ms)).color(Color32::from_rgb(154, 157, 179)));
            if self.behind {
                ui.label(RichText::new("slowed: physics over the frame budget").color(Color32::from_rgb(255, 179, 71)))
                    .on_hover_text("Each frame runs at most 35 ms of physics so the window stays responsive; lower Steps per frame to run at the set time speed.");
            }
        });
    }

    /// Live / Studio tabs. Studio pauses the live sim and starts a Python
    /// worker in the background so the first Run is quick.
    fn page_switch(&mut self, ui: &mut egui::Ui) {
        let live = ui.selectable_label(!self.page_studio, RichText::new("Live").size(16.0));
        let studio = ui.selectable_label(self.page_studio, RichText::new("Studio").size(16.0));
        if studio.clicked() && !self.page_studio {
            self.page_studio = true;
            self.was_running = self.running;
            self.running = false;
            self.studio.warm();
        }
        if live.clicked() && self.page_studio {
            self.page_studio = false;
            self.running = self.was_running;
        }
    }

    fn side(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical().show(ui, |ui| {
            egui::CollapsingHeader::new("Scenes").default_open(true).show(ui, |ui| {
                let mut pick = None;
                for (name, desc) in &data().presets {
                    let on = *name == self.preset;
                    if ui.selectable_label(on, desc).clicked() {
                        pick = Some(name.clone());
                    }
                }
                if let Some(p) = pick {
                    self.load(&p);
                }
            });
            egui::CollapsingHeader::new("Display").default_open(false).show(ui, |ui| {
                egui::Grid::new("show").num_columns(3).show(ui, |ui| {
                    let items = toggles(&mut self.view.show, &mut self.hud);
                    for (i, (_, label, b)) in items.into_iter().enumerate() {
                        ui.checkbox(b, label);
                        if i % 3 == 2 {
                            ui.end_row();
                        }
                    }
                });
            });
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
            if self.e.w.p.get("collider", 0.0) > 0.5 {
                egui::CollapsingHeader::new("Collider").default_open(true).show(ui, |ui| self.collider_ui(ui));
            }
            for (title, keys) in SECTIONS {
                egui::CollapsingHeader::new(title).default_open(false).show(ui, |ui| {
                    for key in keys {
                        self.slider(ui, key);
                    }
                });
            }
        });
    }

    fn slider(&mut self, ui: &mut egui::Ui, key: &str) {
        let Some(sp) = data().sliders.iter().find(|s| s.0 == key) else { return };
        let (_, label, lo, hi, step, tip, guess) = sp;
        let mut v = self.e.w.p.get(key, *lo);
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
        if ui.add(s).changed() {
            self.e.w.p.set(key, v);
        }
    }

    fn collider_ui(&mut self, ui: &mut egui::Ui) {
        let p = &mut self.e.w.p;
        let mut mode = p.get("colMode", 0.0).round() as i64;
        ui.horizontal(|ui| {
            for (m, label) in [(0, "e⁺e⁻"), (1, "pp"), (2, "custom")] {
                if ui.selectable_label(mode == m, label).clicked() {
                    mode = m;
                }
            }
        });
        p.set("colMode", mode as f64);
        let mut e = p.get("colE", 91.19);
        let (lo, hi) = match mode {
            0 => (0.3, 3000.0),
            1 => (10.0, 14000.0),
            _ => (0.3, 14000.0),
        };
        if ui.add(egui::Slider::new(&mut e, lo..=hi).logarithmic(true).text("√s GeV")).changed() {
            p.set("colE", e);
        }
        let mut auto = p.get("colAuto", 0.0) > 0.5;
        ui.horizontal(|ui| {
            if ui.button("Fire").clicked() {
                self.e.col_op(|col, c| col.fire(c));
            }
            if ui.checkbox(&mut auto, "Auto").changed() {
                self.e.w.p.set("colAuto", if auto { 1.0 } else { 0.0 });
            }
        });
        let jumps: &[(&str, f64)] = if mode == 0 {
            &[("ρ", 0.7753), ("φ", 1.0195), ("J/ψ", 3.0969), ("ψ(2S)", 3.6861), ("Υ", 9.4603), ("Z", 91.19), ("WW", 200.0),
              ("ZH", 250.0), ("tt̄", 400.0)]
        } else if mode == 1 {
            &[("19 GeV", 19.4), ("62", 62.0), ("200", 200.0), ("630", 630.0), ("900", 900.0)]
        } else {
            &[("Z", 91.1876), ("H", 125.25)]
        };
        ui.horizontal_wrapped(|ui| {
            for (label, v) in jumps {
                if ui.button(*label).clicked() {
                    self.e.w.p.set("colE", *v);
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
                self.view.cam = ((cam0.0 - (d.x * ppp) as f64 / s).rem_euclid(w), (cam0.1 - (d.y * ppp) as f64 / s).rem_euclid(h));
            }
        }
        if resp.drag_stopped_by(PointerButton::Middle) {
            self.pan = None;
        }
        // ctrl-click: remove the nearest quark
        if resp.clicked_by(PointerButton::Primary) && ui.input(|i| i.modifiers.command) {
            if let Some(p) = resp.interact_pointer_pos() {
                let (px, py) = to_px(p);
                let (x, y) = self.to_world(px, py);
                if let Some(i) = nearest(&self.e, x, y, 400.0) {
                    self.e.remove(i);
                    self.e.classify();
                }
            }
        }
        // kick: right-drag, or left-drag with no particle picked (App.start_kick / release)
        let kick_btn = if self.spawn.is_none() { [PointerButton::Secondary, PointerButton::Primary] } else {
            [PointerButton::Secondary, PointerButton::Secondary] };
        if kick_btn.iter().any(|&b| resp.drag_started_by(b)) {
            if let Some(p) = resp.interact_pointer_pos() {
                let (px, py) = to_px(p);
                let (x, y) = self.to_world(px, py);
                self.kick = nearest(&self.e, x, y, 625.0).map(|i| (i, self.e.w.q.x[i], self.e.w.q.y[i]));
            }
        }
        let ki = self.track_kick();
        self.view.kick = ki;
        if kick_btn.iter().any(|&b| resp.drag_stopped_by(b)) {
            if let Some(i) = ki {
                let (mx, my) = self.view.mouse_w;
                let (mut dvx, mut dvy) = ((mx - self.e.w.q.x[i]) * KICK_GAIN, (my - self.e.w.q.y[i]) * KICK_GAIN);
                let v = dvx.hypot(dvy);
                let vmax = self.e.w.p.at("vmax");
                if v > vmax {
                    dvx *= vmax / v;
                    dvy *= vmax / v;
                }
                self.e.w.q.vx[i] += dvx;
                self.e.w.q.vy[i] += dvy;
            }
            self.kick = None;
            self.view.kick = None;
        }
        if let Some(name) = self.spawn {
            if resp.drag_started_by(PointerButton::Primary) {
                if let Some(p) = resp.interact_pointer_pos() {
                    let (px, py) = to_px(p);
                    self.press = Some((p, self.to_world(px, py)));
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
                    if dx.hypot(dy) * s > 8.0 {
                        let te = self.e.w.p.get("launchE", 500.0);
                        self.e.launch(name, w0.0, w0.1, dx, dy, te, self.anti, None, 0.0);
                    } else {
                        self.e.spawn(name, w0.0, w0.1, None, self.anti);
                    }
                    self.press = None;
                    self.view.aim = None;
                }
            }
            if resp.clicked_by(PointerButton::Primary) && !ui.input(|i| i.modifiers.command) {
                if let Some(p) = resp.interact_pointer_pos() {
                    let (px, py) = to_px(p);
                    let (x, y) = self.to_world(px, py);
                    self.e.spawn(name, x, y, None, self.anti);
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

/// The display toggles: (settings key, label, value).
fn toggles<'a>(sh: &'a mut Show, hd: &'a mut Hud) -> [(&'static str, &'static str, &'a mut bool); 20] {
    [
        ("tubes", "Tubes", &mut sh.tubes), ("gluons", "Gluons", &mut sh.gluons), ("halos", "Halos", &mut sh.halos),
        ("grid", "Grid", &mut sh.grid), ("sea", "Sea", &mut sh.sea), ("bosons", "Bosons", &mut sh.bosons),
        ("quarks", "Quarks", &mut sh.quarks), ("photons", "Photons", &mut sh.photons), ("leptons", "e μ τ", &mut sh.leptons),
        ("neutrinos", "Neutrinos", &mut sh.neutrinos), ("virtual", "Virtual γ", &mut sh.virtual_),
        ("pions", "Pions", &mut sh.pions), ("atoms", "Atoms", &mut sh.atoms), ("flashes", "Flashes", &mut sh.flashes),
        ("bloom", "Glow", &mut sh.bloom), ("letters", "Letters", &mut sh.letters), ("loops", "Loops", &mut sh.loops),
        ("hud", "HUD", &mut sh.hud), ("ledger", "Ledger", &mut hd.ledger), ("decays", "Decay list", &mut hd.decays),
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
        self.keys(&ctx);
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
        if self.page_studio {
            egui::Panel::top("top").show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("HEPmation").size(22.0).strong().color(Color32::WHITE));
                    ui.add_space(16.0);
                    self.page_switch(ui);
                });
            });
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
        egui::Panel::right("side").exact_size(PANEL_W).show(ui, |ui| self.side(ui));
        egui::Panel::bottom("plots").exact_size(PLOTS_H).show(ui, |ui| self.plots.ui(ui));
        egui::CentralPanel::default().frame(egui::Frame::NONE.fill(Color32::BLACK)).show(ui, |ui| self.stage_ui(ui, frame));
        ctx.request_repaint();
    }

    fn on_exit(&mut self) {
        self.studio.shutdown();
    }
}

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
//! HEPmation: the desktop app (egui + wgpu) on the native engine.

mod app;
mod collider_ui;
mod plots;
mod res_picker;
mod settings;
mod studio;

pub static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

fn main() -> eframe::Result<()> {
    START.get_or_init(std::time::Instant::now);
    let opts = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("HEPmation")
            .with_inner_size([1600.0, 1000.0])
            .with_min_inner_size([900.0, 600.0])
            .with_icon(std::sync::Arc::new(
                eframe::icon_data::from_png_bytes(include_bytes!("../../../docs/logo.png")).unwrap_or_default(),
            )),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    let st = settings::Settings::load();
    let preset = std::env::args().nth(1).unwrap_or_else(|| st.start.clone());
    eframe::run_native("HEPmation", opts, Box::new(move |cc| Ok(Box::new(app::HepApp::new(cc, &preset, st)))))
}

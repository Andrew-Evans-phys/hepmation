//! HEPmation: the desktop app (egui + wgpu) on the native engine.

mod app;
mod plots;

fn main() -> eframe::Result<()> {
    let opts = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("HEPmation")
            .with_inner_size([1600.0, 1000.0])
            .with_min_inner_size([900.0, 600.0]),
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };
    let preset = std::env::args().nth(1).unwrap_or_else(|| "soup".to_string());
    eframe::run_native("HEPmation", opts, Box::new(move |cc| Ok(Box::new(app::HepApp::new(cc, &preset)))))
}

//! The wgpu renderer from Python (phase 6 parity checks and the scene
//! director): draws a native Engine's state the way the app does and hands
//! back the frame's pixels.

use crate::native::Engine;
use hepmation_render::camera::Camera;
use hepmation_render::gpu::{Blend, Gpu, Layer};
use hepmation_render::hud::Hud;
use hepmation_render::overlay::{Item, Overlay};
use hepmation_render::scene::{Scene, View};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

#[pyclass(module = "hepmation", unsendable)]
pub struct Renderer {
    gpu: Gpu,
    stage: Layer,
    add: Layer,
    scene: Scene,
    hud: Hud,
    view: View,
    fin: (wgpu::Texture, wgpu::TextureView),
    ov: Layer,
    overlay: Overlay,
}

use hepmation_render::wgpu;

/// A camera from Python: None (head-on), a preset name, or a dict.
fn camera_from(val: &Bound<'_, PyAny>) -> PyResult<Camera> {
    if val.is_none() {
        return Ok(Camera::FRONT);
    }
    if let Ok(name) = val.extract::<String>() {
        return Camera::preset(&name).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!("unknown camera {name:?}; one of front, beam, top, side, orbit"))
        });
    }
    let d = val.cast::<PyDict>()?;
    let mut c = Camera::FRONT;
    for (k, v) in d.iter() {
        let k: String = k.extract()?;
        match k.as_str() {
            "yaw" => c.yaw = v.extract()?,
            "pitch" => c.pitch = v.extract()?,
            "persp" => c.persp = v.extract()?,
            "dist" => c.dist = v.extract()?,
            "target" => c.target = if v.is_none() { None } else { Some(v.extract::<[f64; 3]>()?) },
            _ => return Err(pyo3::exceptions::PyKeyError::new_err(k)),
        }
    }
    Ok(c)
}

#[pymethods]
impl Renderer {
    #[new]
    fn new(w: u32, h: u32) -> PyResult<Self> {
        let gpu = Gpu::headless().map_err(PyRuntimeError::new_err)?;
        let stage = Layer::new(&gpu, w, h, Blend::Alpha);
        let add = Layer::new(&gpu, w, h, Blend::Max);
        let fin = gpu.target(w, h, "final");
        let ov = Layer::new(&gpu, w, h, Blend::Alpha);
        Ok(Renderer { gpu, stage, add, scene: Scene::default(), hud: Hud::default(), view: View::new(w, h), fin, ov,
                      overlay: Overlay::default() })
    }

    /// Set view fields: zoom, cam (x, y), kick, aim (x, y, gamma), mouse_w,
    /// camera (a preset name: front, beam, top, side, orbit; or a dict with
    /// yaw, pitch, persp, dist, target), and any Show flag by name (tubes,
    /// gluons, halos, ...).
    fn set_view(&mut self, kw: &Bound<'_, PyDict>) -> PyResult<()> {
        let v = &mut self.view;
        for (k, val) in kw.iter() {
            let k: String = k.extract()?;
            match k.as_str() {
                "zoom" => v.zoom = val.extract()?,
                "cam" => v.cam = val.extract()?,
                "kick" => v.kick = val.extract()?,
                "aim" => v.aim = val.extract()?,
                "mouse_w" => v.mouse_w = val.extract()?,
                "camera" => v.camera = camera_from(&val)?,
                f => {
                    let b: bool = val.extract()?;
                    let sh = &mut v.show;
                    match f {
                        "tubes" => sh.tubes = b,
                        "gluons" => sh.gluons = b,
                        "halos" => sh.halos = b,
                        "grid" => sh.grid = b,
                        "origin" => sh.origin = b,
                        "sea" => sh.sea = b,
                        "bosons" => sh.bosons = b,
                        "quarks" => sh.quarks = b,
                        "photons" => sh.photons = b,
                        "leptons" => sh.leptons = b,
                        "neutrinos" => sh.neutrinos = b,
                        "virtual" => sh.virtual_ = b,
                        "pions" => sh.pions = b,
                        "atoms" => sh.atoms = b,
                        "flashes" => sh.flashes = b,
                        "bloom" => sh.bloom = b,
                        "letters" => sh.letters = b,
                        "far" => sh.far = b,
                        "loops" => sh.loops = b,
                        "hud" => sh.hud = b,
                        "ledger" => self.hud.ledger = b,
                        "decays" => self.hud.decays = b,
                        _ => return Err(pyo3::exceptions::PyKeyError::new_err(k)),
                    }
                }
            }
        }
        Ok(())
    }

    /// Draw the engine's state; returns (stage RGBA, final RGBA with bloom),
    /// rows top to bottom. text: draw the text overlays too.
    #[pyo3(signature = (engine, text = true))]
    fn draw<'py>(&mut self, py: Python<'py>, engine: &Engine, text: bool) -> (Bound<'py, PyBytes>, Bound<'py, PyBytes>) {
        self.render(engine, text);
        let st = self.gpu.read(&self.stage.tex);
        let fi = self.gpu.read(&self.fin.0);
        (PyBytes::new(py, &st), PyBytes::new(py, &fi))
    }

    /// One finished video frame (RGBA, rows top to bottom): the stage with
    /// bloom, then `overlay` drawn on top: a list of ("rect", x, y, w, h, r,
    /// g, b, a) and ("text", x, y, text, size, r, g, b, a, bold, center)
    /// tuples (colors 0-255, a straight alpha).
    #[pyo3(signature = (engine, text = true, overlay = None))]
    fn frame<'py>(&mut self, py: Python<'py>, engine: &Engine, text: bool, overlay: Option<Vec<Bound<'py, PyAny>>>)
                  -> PyResult<Bound<'py, PyBytes>> {
        let mut items = Vec::new();
        for it in overlay.unwrap_or_default() {
            let kind: String = it.get_item(0)?.extract()?;
            let f = |k: usize| -> PyResult<f32> { it.get_item(k)?.extract::<f32>() };
            match kind.as_str() {
                "rect" => items.push(Item::Rect { r: [f(1)?, f(2)?, f(3)?, f(4)?], col: [f(5)?, f(6)?, f(7)?, f(8)?] }),
                "text" => items.push(Item::Text {
                    x: f(1)?, y: f(2)?, text: it.get_item(3)?.extract()?, size: it.get_item(4)?.extract()?,
                    col: [f(5)?, f(6)?, f(7)?, f(8)?], bold: it.get_item(9)?.extract()?, center: it.get_item(10)?.extract()?,
                }),
                k => return Err(pyo3::exceptions::PyValueError::new_err(format!("unknown overlay item {k}"))),
            }
        }
        self.render(engine, text);
        let px = if items.is_empty() {
            self.gpu.read(&self.fin.0)
        } else {
            let (w, h) = (self.view.w, self.view.h);
            self.ov.fill(&self.gpu, [0.0, 0.0, 0.0]);
            self.gpu.composite(&self.ov.view, (w, h), &self.fin.1, [0.0, 0.0, w as f32, h as f32], None, false);
            self.overlay.draw(&mut self.gpu, &mut self.ov, &items);
            self.ov.flush(&self.gpu);
            self.gpu.read(&self.ov.tex)
        };
        Ok(PyBytes::new(py, &px))
    }

    /// (width, height) in px of a line of overlay text.
    #[pyo3(signature = (text, size, bold = false))]
    fn text_size(&self, text: &str, size: f64, bold: bool) -> (u32, u32) {
        self.overlay.text_size(text, size, bold)
    }
}

impl Renderer {
    fn render(&mut self, engine: &Engine, text: bool) {
        let texts = self.scene.draw(&mut self.gpu, &mut self.stage, &mut self.add, &engine.e, &self.view);
        if text {
            self.hud.draw(&mut self.scene, &mut self.gpu, &mut self.stage, &engine.e, self.view.w, self.view.h);
            self.scene.draw_texts(&mut self.gpu, &mut self.stage, &texts);
        }
        // a user-supplied PDF set is named on every frame, text or not
        self.hud.draw_pdf_credit(&mut self.scene, &mut self.gpu, &mut self.stage, &engine.e, self.view.w);
        self.stage.flush(&self.gpu);
        let (w, h) = (self.view.w, self.view.h);
        let r = [0.0, 0.0, w as f32, h as f32];
        self.gpu.clear(&self.fin.1, [0.0, 0.0, 0.0, 1.0]);
        self.gpu.composite(&self.fin.1, (w, h), &self.stage.view, r, None, false);
        if self.view.show.bloom {
            self.gpu.bloom_onto(&self.fin.1, (w, h), &self.stage.view, (w, h), r);
        }
    }
}

//! The wgpu renderer from Python (phase 6 parity checks and the scene
//! director): draws a native Engine's state the way the app does and hands
//! back the frame's pixels.

use crate::native::Engine;
use hepmation_render::gpu::{Blend, Gpu, Layer};
use hepmation_render::hud::Hud;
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
}

use hepmation_render::wgpu;

#[pymethods]
impl Renderer {
    #[new]
    fn new(w: u32, h: u32) -> PyResult<Self> {
        let gpu = Gpu::headless().map_err(PyRuntimeError::new_err)?;
        let stage = Layer::new(&gpu, w, h, Blend::Alpha);
        let add = Layer::new(&gpu, w, h, Blend::Max);
        let fin = gpu.target(w, h, "final");
        Ok(Renderer { gpu, stage, add, scene: Scene::default(), hud: Hud::default(), view: View::new(w, h), fin })
    }

    /// Set view fields: zoom, cam (x, y), kick, aim (x, y, gamma), mouse_w,
    /// and any Show flag by name (tubes, gluons, halos, ...).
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
                f => {
                    let b: bool = val.extract()?;
                    let sh = &mut v.show;
                    match f {
                        "tubes" => sh.tubes = b,
                        "gluons" => sh.gluons = b,
                        "halos" => sh.halos = b,
                        "grid" => sh.grid = b,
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
        let texts = self.scene.draw(&mut self.gpu, &mut self.stage, &mut self.add, &engine.e, &self.view);
        if text {
            self.hud.draw(&mut self.scene, &mut self.gpu, &mut self.stage, &engine.e, self.view.w, self.view.h);
            self.scene.draw_texts(&mut self.gpu, &mut self.stage, &texts);
        }
        self.stage.flush(&self.gpu);
        let st = self.gpu.read(&self.stage.tex);
        let (w, h) = (self.view.w, self.view.h);
        let r = [0.0, 0.0, w as f32, h as f32];
        self.gpu.clear(&self.fin.1, [0.0, 0.0, 0.0, 1.0]);
        self.gpu.composite(&self.fin.1, (w, h), &self.stage.view, r, None, false);
        if self.view.show.bloom {
            self.gpu.bloom_onto(&self.fin.1, (w, h), &self.stage.view, (w, h), r);
        }
        let fi = self.gpu.read(&self.fin.0);
        (PyBytes::new(py, &st), PyBytes::new(py, &fi))
    }
}

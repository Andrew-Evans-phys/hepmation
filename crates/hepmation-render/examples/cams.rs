//! Render one collider event through each camera preset (headless).
//!
//! cargo run --release --example cams -- <out dir> [mode 0 ee | 1 pp] [sqrt s GeV] [seed] [steps] [grid,origin]
//! Writes <preset>.png for every preset at 960 x 540, the app's collider box
//! and starting zoom.
use hepmation_engine::{consts::data, Engine};
use hepmation_render::camera::{Camera, PRESETS};
use hepmation_render::gpu::{Blend, Gpu, Layer};
use hepmation_render::scene::{Scene, View};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let out = a.get(1).cloned().unwrap_or_else(|| ".".into());
    let arg = |k: usize, d: f64| a.get(k).map(|s| s.parse().unwrap()).unwrap_or(d);
    let (mode, rs, seed, steps) = (arg(2, 0.0), arg(3, 91.2), arg(4, 4.0) as u64, arg(5, 160.0) as usize);
    let (sw, sh) = (960u32, 540u32);
    let b = data().box_scale.get("collider").copied().unwrap_or(1.0);
    let w = 800.0 * b;
    let h = (w * sh as f64 / sw as f64).round_ties_even();
    let mut set = vec![("W", w), ("H", h), ("D", data().sim.depth * b), ("colMode", mode), ("colE", rs), ("colAuto", 0.0)];
    if mode > 0.5 {
        set.extend([("ppHard", 1.0), ("ppProc", 5.0)]);
    }
    let (mut e, _) = Engine::load_with("collider", 1.0, Some(seed), &set);
    let mut fired = false;
    let mut seen = 0usize;
    for _ in 0..200_000 {
        if !fired {
            fired = e.col_op(|col, c| col.fire(c));
        }
        e.step(data().sim.dt);
        if e.w.n > 0 {
            seen += 1;
            if seen >= steps {
                break;
            }
        }
    }
    eprintln!("{} quarks, box {} x {} x {}", e.w.n, w, h, e.w.p.get("D", 0.0));
    let mut gpu = Gpu::headless().unwrap();
    let mut st = Layer::new(&gpu, sw, sh, Blend::Alpha);
    let mut add = Layer::new(&gpu, sw, sh, Blend::Max);
    let fin = gpu.target(sw, sh, "final");
    let mut scene = Scene::default();
    for (name, _) in PRESETS {
        let mut v = View::new(sw, sh);
        v.zoom = b;
        v.cam = (0.5 * w * (1.0 - 1.0 / b), 0.5 * h * (1.0 - 1.0 / b));
        v.camera = Camera::preset(name).unwrap();
        for t in a.get(6).map(|s| s.as_str()).unwrap_or("").split(',') {
            match t {
                "grid" => v.show.grid = true,
                "origin" => v.show.origin = true,
                _ => {}
            }
        }
        let texts = scene.draw(&mut gpu, &mut st, &mut add, &e, &v);
        scene.draw_texts(&mut gpu, &mut st, &texts);
        st.flush(&gpu);
        let r = [0.0, 0.0, sw as f32, sh as f32];
        gpu.clear(&fin.1, [0.0, 0.0, 0.0, 1.0]);
        gpu.composite(&fin.1, (sw, sh), &st.view, r, None, false);
        gpu.bloom_onto(&fin.1, (sw, sh), &st.view, (sw, sh), r);
        let px = gpu.read(&fin.0);
        let f = std::fs::File::create(format!("{out}/{name}.png")).unwrap();
        let mut enc = png::Encoder::new(std::io::BufWriter::new(f), sw, sh);
        enc.set_color(png::ColorType::Rgba);
        enc.write_header().unwrap().write_image_data(&px).unwrap();
    }
}

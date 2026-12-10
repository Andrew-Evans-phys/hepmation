//! Far-zoom mockups: run one collider event and render it at several zooms
//! and far-zoom styles, as numbered PNG frames per (style, zoom).
//!
//! cargo run --release -p hepmation-render --example farzoom -- <out dir> <mode 0 ee | 1 pp> <sqrt s GeV> <seed> <steps> <every>
use hepmation_engine::{consts::data, Engine};
use hepmation_render::far::Style;
use hepmation_render::gpu::{Blend, Gpu, Layer};
use hepmation_render::scene::{Scene, View};
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let out = a.get(1).cloned().unwrap_or("/tmp/farzoom".into());
    let arg = |k: usize, d: f64| a.get(k).map(|s| s.parse().unwrap()).unwrap_or(d);
    let (mode, rs, seed, steps, every) = (arg(2, 0.0), arg(3, 91.2), arg(4, 3.0) as u64, arg(5, 400.0) as usize, arg(6, 2.0) as usize);
    let (w, h) = (1280u32, 720u32);
    let (mut e, _) = Engine::load_with("collider", 3.0, Some(seed),
                                       &[("colMode", mode), ("colE", rs), ("colAuto", 0.0), ("ppHard", 0.0)]);
    let bw = e.w.p.at("W");
    eprintln!("box W {} H {} D {} units; px/fm at zoom 1: {:.2}", bw, e.w.p.at("H"), e.w.p.0.get("D").copied().unwrap_or(0.0),
              w as f64 / bw * 10.0);
    let mut gpu = Gpu::headless().unwrap();
    // (name, style, px per fm)
    let full = Style { trails: true, curl: true, detector: true };
    let combos: Vec<(String, Option<Style>, f64)> = vec![
        ("today_2".into(), None, 2.0),
        ("badges_2".into(), Some(Style::default()), 2.0),
        ("trails_2".into(), Some(Style { trails: true, ..Default::default() }), 2.0),
        ("detector_0.6".into(), Some(full), 0.6),
    ];

    let mut scenes: Vec<(Scene, View, Layer, Layer, (hepmation_render::wgpu::Texture, hepmation_render::wgpu::TextureView))> =
        combos.iter().map(|(_, sty, pxfm)| {
            let mut v = View::new(w, h);
            v.zoom = pxfm / (w as f64 / bw * 10.0);
            v.far = *sty;
            (Scene::default(), v, Layer::new(&gpu, w, h, Blend::Alpha), Layer::new(&gpu, w, h, Blend::Max), gpu.target(w, h, "fin"))
        }).collect();
    for (n, _, _) in &combos {
        std::fs::create_dir_all(format!("{out}/{n}")).unwrap();
    }
    let dt = data().sim.dt;
    e.col_op(|col, c| col.fire(c));
    let mut fr = 0;
    for st in 0..steps {
        e.step(dt);
        if st % every != 0 {
            continue;
        }
        e.classify();
        for (k, (sc, v, stage, add, fin)) in scenes.iter_mut().enumerate() {
            let texts = sc.draw(&mut gpu, stage, add, &e, v);
            sc.draw_texts(&mut gpu, stage, &texts);
            stage.flush(&gpu);
            let r = [0.0, 0.0, w as f32, h as f32];
            gpu.clear(&fin.1, [0.0, 0.0, 0.0, 1.0]);
            gpu.composite(&fin.1, (w, h), &stage.view, r, None, false);
            gpu.bloom_onto(&fin.1, (w, h), &stage.view, (w, h), r);
            let px = gpu.read(&fin.0);
            let f = std::fs::File::create(format!("{out}/{}/{:05}.png", combos[k].0, fr)).unwrap();
            let mut enc = png::Encoder::new(std::io::BufWriter::new(f), w, h);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header().unwrap().write_image_data(&px).unwrap();
        }
        fr += 1;
        if st % 50 == 0 {
            eprint!("step {st} t {:.0} quarks {} leptons {} photons {}\n", e.w.t, e.w.n, e.w.lep.n, e.w.ph.n);
            std::io::stderr().flush().ok();
        }
    }
}

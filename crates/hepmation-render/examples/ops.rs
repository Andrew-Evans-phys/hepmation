//! Render a JSON list of drawing ops (tools/parity/render_eq.py) headless and
//! write the raw RGBA of the stage and of the final frame (stage + bloom).
use hepmation_render::gpu::{Blend, Gpu, Image, Layer};
use serde_json::Value;

fn f(v: &Value) -> Vec<f32> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
}
fn c3(v: &Value) -> Vec<[f32; 3]> {
    let a = v.as_array().unwrap();
    if a[0].is_number() {
        let x = f(v);
        return vec![[x[0], x[1], x[2]]];
    }
    a.iter().map(|r| { let x = f(r); [x[0], x[1], x[2]] }).collect()
}
fn c4(v: &Value) -> [f32; 4] {
    let x = f(v);
    [x[0], x[1], x[2], if x.len() > 3 { x[3] } else { 255.0 }]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let ops: Value = serde_json::from_str(&std::fs::read_to_string(&args[1]).unwrap()).unwrap();
    let (w, h) = (ops["w"].as_u64().unwrap() as u32, ops["h"].as_u64().unwrap() as u32);
    let mut gpu = Gpu::headless().unwrap();
    let imgs: Vec<Image> = ops["images"].as_array().unwrap().iter().map(|im| {
        let px: Vec<u8> = im["rgba"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u8).collect();
        Image::new(im["w"].as_u64().unwrap() as u32, im["h"].as_u64().unwrap() as u32, px)
    }).collect();
    let mut stage = Layer::new(&gpu, w, h, Blend::Alpha);
    let mut add = Layer::new(&gpu, w, h, Blend::Max);
    for op in ops["ops"].as_array().unwrap() {
        let ly = if op["layer"] == "add" { &mut add } else { &mut stage };
        match op["op"].as_str().unwrap() {
            "fill" => { let c = f(&op["c"]); ly.fill(&gpu, [c[0], c[1], c[2]]) }
            "segments" => ly.segments(&f(&op["x0"]), &f(&op["y0"]), &f(&op["x1"]), &f(&op["y1"]), &c3(&op["cols"]),
                                      &f(&op["width"])),
            "rings" => ly.rings(&f(&op["cx"]), &f(&op["cy"]), &f(&op["r"]), &c3(&op["cols"]),
                                op["width"].as_f64().unwrap() as f32, op["dashes"].as_f64().unwrap() as f32,
                                op["centered"].as_bool().unwrap()),
            "halos" => { let c = f(&op["col"]); ly.halos(&f(&op["cx"]), &f(&op["cy"]), op["r0"].as_f64().unwrap() as f32,
                         op["r1"].as_f64().unwrap() as f32, [c[0], c[1], c[2]], op["alpha"].as_f64().unwrap() as f32) }
            "line" => { let a = f(&op["a"]); let b = f(&op["b"]);
                        ly.line(c4(&op["col"]), [a[0], a[1]], [b[0], b[1]], op["width"].as_f64().unwrap() as f32) }
            "lines" => { let p: Vec<[f32; 2]> = op["pts"].as_array().unwrap().iter().map(|q| { let q = f(q); [q[0], q[1]] }).collect();
                         ly.lines(c4(&op["col"]), op["closed"].as_bool().unwrap(), &p, op["width"].as_f64().unwrap() as f32) }
            "circle" => { let c = f(&op["c"]); ly.circle(c4(&op["col"]), [c[0], c[1]], op["r"].as_f64().unwrap() as f32,
                          op["width"].as_f64().unwrap() as f32) }
            "rect" => { let r = f(&op["r"]); ly.rect(c4(&op["col"]), [r[0], r[1], r[2], r[3]], op["width"].as_f64().unwrap() as f32) }
            "sprites" => {
                let k: Vec<usize> = op["k"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
                let refs: Vec<&Image> = imgs.iter().collect();
                let mode = if op["mode"] == "add" { Blend::Add } else { Blend::Alpha };
                ly.sprites(&mut gpu, &refs, &k, &f(&op["x"]), &f(&op["y"]), mode, &f(&op["scale"]))
            }
            o => panic!("op {o}"),
        }
    }
    stage.add_layer(&gpu, &mut add);
    stage.flush(&gpu);
    std::fs::write(format!("{}.stage", args[2]), gpu.read(&stage.tex)).unwrap();
    let (ft, fv) = gpu.target(w, h, "final");
    gpu.clear(&fv, [0.0, 0.0, 0.0, 1.0]);
    let r = [0.0, 0.0, w as f32, h as f32];
    gpu.composite(&fv, (w, h), &stage.view, r, None, false);
    gpu.bloom_onto(&fv, (w, h), &stage.view, (w, h), r);
    std::fs::write(format!("{}.final", args[2]), gpu.read(&ft)).unwrap();
}

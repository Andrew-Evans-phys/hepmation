//! GPU drawing of the stage (port of color_charge/gpu.py to wgpu): layers
//! collect primitives (sprites, round-capped segments, rings, rects, halos)
//! as instances of a unit quad and draw each run of one blending in one call;
//! sprites live in an atlas texture; the bloom adds the glow of the bright
//! parts. Works on a window's device or headless (video export, tests).

use std::collections::HashMap;
use std::sync::Arc;
use wgpu::util::DeviceExt;

pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub const ATLAS: u32 = 4096;

pub const M_SPRITE: f32 = 0.0;
pub const M_SEG: f32 = 1.0;
pub const M_CIRC: f32 = 2.0;
pub const M_RECT: f32 = 3.0;
pub const M_HALO: f32 = 4.0;

/// One primitive: 16 floats (see shaders.wgsl).
pub type Inst = [f32; 16];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Blend {
    /// straight alpha over (the stage)
    Alpha,
    /// premultiplied, added
    Add,
    /// premultiplied, per-channel max (the glow layer)
    Max,
}

/// An RGBA image (straight alpha) to draw as a sprite; `id` names it in the
/// atlas cache, so a sprite is uploaded once.
#[derive(Clone, Debug)]
pub struct Image {
    pub id: u64,
    pub w: u32,
    pub h: u32,
    pub rgba: Arc<Vec<u8>>,
}

static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

impl Image {
    pub fn new(w: u32, h: u32, rgba: Vec<u8>) -> Self {
        Image { id: NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed), w, h, rgba: Arc::new(rgba) }
    }
}

struct Atlas {
    tex: wgpu::Texture,
    view: wgpu::TextureView,
    map: HashMap<u64, [f32; 4]>,
    x: u32,
    y: u32,
    row: u32,
    gen: u64,
}

impl Atlas {
    fn reset(&mut self) {
        self.map.clear();
        self.x = 0;
        self.y = 0;
        self.row = 0;
        self.gen += 1;
    }

    fn place(&mut self, w: u32, h: u32) -> Option<(u32, u32)> {
        if self.x + w > ATLAS {
            self.x = 0;
            self.y += self.row + 2;
            self.row = 0;
        }
        if self.y + h > ATLAS {
            return None;
        }
        let p = (self.x, self.y);
        self.x += w + 2;
        self.row = self.row.max(h);
        Some(p)
    }
}

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    prim: HashMap<Blend, wgpu::RenderPipeline>,
    comp: HashMap<Blend, wgpu::RenderPipeline>,
    comp_copy: wgpu::RenderPipeline,
    bloom: wgpu::RenderPipeline,
    bgl: wgpu::BindGroupLayout,
    quad: wgpu::Buffer,
    lin: wgpu::Sampler,
    atlas: Atlas,
    /// bloom targets by size
    btex: HashMap<(u32, u32), [(wgpu::Texture, wgpu::TextureView); 2]>,
}

fn quad_layout() -> wgpu::VertexBufferLayout<'static> {
    const A: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0 => Float32x2];
    wgpu::VertexBufferLayout { array_stride: 8, step_mode: wgpu::VertexStepMode::Vertex, attributes: &A }
}

fn inst_layout() -> wgpu::VertexBufferLayout<'static> {
    const A: [wgpu::VertexAttribute; 4] =
        wgpu::vertex_attr_array![1 => Float32x4, 2 => Float32x4, 3 => Float32x4, 4 => Float32x4];
    wgpu::VertexBufferLayout { array_stride: 64, step_mode: wgpu::VertexStepMode::Instance, attributes: &A }
}

fn blend_state(b: Option<Blend>) -> Option<wgpu::BlendState> {
    use wgpu::{BlendComponent as C, BlendFactor as F, BlendOperation as O};
    match b {
        None => None,
        Some(Blend::Alpha) => Some(wgpu::BlendState {
            color: C { src_factor: F::SrcAlpha, dst_factor: F::OneMinusSrcAlpha, operation: O::Add },
            alpha: C { src_factor: F::Zero, dst_factor: F::One, operation: O::Add },
        }),
        Some(Blend::Add) => Some(wgpu::BlendState {
            color: C { src_factor: F::One, dst_factor: F::One, operation: O::Add },
            alpha: C { src_factor: F::One, dst_factor: F::One, operation: O::Add },
        }),
        Some(Blend::Max) => Some(wgpu::BlendState {
            color: C { src_factor: F::One, dst_factor: F::One, operation: O::Max },
            alpha: C { src_factor: F::One, dst_factor: F::One, operation: O::Max },
        }),
    }
}

impl Gpu {
    /// A headless device (any adapter, software rendering allowed).
    pub fn headless() -> Result<Gpu, String> {
        let inst = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .map_err(|e| format!("no GPU adapter: {e}"))?;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("hepmation"),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            ..Default::default()
        }))
        .map_err(|e| format!("no GPU device: {e}"))?;
        Ok(Gpu::new(device, queue))
    }

    /// On a device the app already has (egui's).
    pub fn new(device: wgpu::Device, queue: wgpu::Queue) -> Gpu {
        let sh = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("stage"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()),
        });
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let mk = |vs: &str, fs: &str, inst: bool, b: Option<Blend>| {
            let bufs = if inst { vec![quad_layout(), inst_layout()] } else { vec![quad_layout()] };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fs),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &sh,
                    entry_point: Some(vs),
                    buffers: &bufs.iter().cloned().map(Some).collect::<Vec<_>>(),
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &sh,
                    entry_point: Some(fs),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: FORMAT,
                        blend: blend_state(b),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleStrip, ..Default::default() },
                depth_stencil: None,
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let mut prim = HashMap::new();
        let mut comp = HashMap::new();
        for b in [Blend::Alpha, Blend::Add, Blend::Max] {
            prim.insert(b, mk("vs_prim", "fs_prim", true, Some(b)));
            comp.insert(b, mk("vs_comp", "fs_comp", false, Some(b)));
        }
        let comp_copy = mk("vs_comp", "fs_comp", false, None);
        let bloom = mk("vs_full", "fs_bloom", false, None);
        let quad = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("quad"),
            contents: bytemuck::cast_slice(&[0.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let lin = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("atlas"),
            size: wgpu::Extent3d { width: ATLAS, height: ATLAS, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = tex.create_view(&Default::default());
        let atlas = Atlas { tex, view, map: HashMap::new(), x: 0, y: 0, row: 0, gen: 0 };
        Gpu { device, queue, prim, comp, comp_copy, bloom, bgl, quad, lin, atlas, btex: HashMap::new() }
    }

    pub fn target(&self, w: u32, h: u32, label: &str) -> (wgpu::Texture, wgpu::TextureView) {
        let t = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let v = t.create_view(&Default::default());
        (t, v)
    }

    fn bind(&self, ubuf: &[u8], tex: &wgpu::TextureView) -> wgpu::BindGroup {
        let u = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: ubuf,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(tex) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.lin) },
            ],
        })
    }

    /// uv rect of an image in the atlas, packing it (and uploading) if new.
    /// None if the atlas had to start over (the caller flushes first, then
    /// asks again) or the image is too big.
    pub fn uv(&mut self, img: &Image) -> Option<[f32; 4]> {
        if let Some(uv) = self.atlas.map.get(&img.id) {
            return Some(*uv);
        }
        if img.w > ATLAS / 2 || img.h > ATLAS / 2 {
            return None;
        }
        let p = self.atlas.place(img.w, img.h)?;
        // a clear 1-texel border, then the image
        let (x0, y0) = (p.0.saturating_sub(1), p.1.saturating_sub(1));
        let (x1, y1) = ((p.0 + img.w + 1).min(ATLAS), (p.1 + img.h + 1).min(ATLAS));
        self.write_atlas(x0, y0, x1 - x0, y1 - y0, &vec![0u8; (4 * (x1 - x0) * (y1 - y0)) as usize]);
        self.write_atlas(p.0, p.1, img.w, img.h, &img.rgba);
        let a = ATLAS as f32;
        let uv = [p.0 as f32 / a, p.1 as f32 / a, (p.0 + img.w) as f32 / a, (p.1 + img.h) as f32 / a];
        self.atlas.map.insert(img.id, uv);
        Some(uv)
    }

    fn write_atlas(&self, x: u32, y: u32, w: u32, h: u32, data: &[u8]) {
        if w == 0 || h == 0 {
            return;
        }
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.atlas.tex,
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(4 * w), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
    }

    pub fn atlas_gen(&self) -> u64 {
        self.atlas.gen
    }

    pub fn atlas_reset(&mut self) {
        self.atlas.reset();
    }

    /// Clear a target to a color.
    pub fn clear(&self, view: &wgpu::TextureView, c: [f64; 4]) {
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let _p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color { r: c[0], g: c[1], b: c[2], a: c[3] }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
        }
        self.queue.submit([enc.finish()]);
    }

    /// Draw instances into a target of size (w, h).
    pub fn draw(&self, view: &wgpu::TextureView, size: (u32, u32), data: &[Inst], blend: Blend) {
        if data.is_empty() {
            return;
        }
        let premul = if blend == Blend::Alpha { 0.0f32 } else { 1.0 };
        let u: [f32; 4] = [size.0 as f32, size.1 as f32, premul, 0.0];
        let bg = self.bind(bytemuck::cast_slice(&u), &self.atlas.view);
        let ib = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("inst"),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            p.set_pipeline(&self.prim[&blend]);
            p.set_bind_group(0, &bg, &[]);
            p.set_vertex_buffer(0, self.quad.slice(..));
            p.set_vertex_buffer(1, ib.slice(..));
            p.draw(0..4, 0..data.len() as u32);
        }
        self.queue.submit([enc.finish()]);
    }

    /// Draw texture `src` into `rect` (x, y, w, h px) of a target of `size`.
    /// blend None = copy.
    pub fn composite(&self, dst: &wgpu::TextureView, size: (u32, u32), src: &wgpu::TextureView, rect: [f32; 4],
                     blend: Option<Blend>, opaque: bool) {
        let u: [f32; 8] = [rect[0], rect[1], rect[2], rect[3], size.0 as f32, size.1 as f32, opaque as u8 as f32, 0.0];
        let bg = self.bind(bytemuck::cast_slice(&u), src);
        let pipe = match blend {
            None => &self.comp_copy,
            Some(b) => &self.comp[&b],
        };
        self.pass(dst, pipe, &bg);
    }

    fn pass(&self, dst: &wgpu::TextureView, pipe: &wgpu::RenderPipeline, bg: &wgpu::BindGroup) {
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut p = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: dst,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            p.set_pipeline(pipe);
            p.set_bind_group(0, bg, &[]);
            p.set_vertex_buffer(0, self.quad.slice(..));
            p.draw(0..4, 0..1);
        }
        self.queue.submit([enc.finish()]);
    }

    fn bpass(&self, dst: &wgpu::TextureView, src: &wgpu::TextureView, src_size: (u32, u32), mode: f32, dir: [f32; 2],
             thresh: f32, gain: f32) {
        let u: [f32; 8] = [1.0 / src_size.0 as f32, 1.0 / src_size.1 as f32, dir[0], dir[1], thresh, gain, mode, 0.0];
        let bg = self.bind(bytemuck::cast_slice(&u), src);
        self.pass(dst, &self.bloom, &bg);
    }

    /// Add the glow of `src` (a stage of `src_size`) into `rect` of `dst`
    /// (gpu.py GL.bloom_onto: two levels, 1/4 and 1/16 size).
    pub fn bloom_onto(&mut self, dst: &wgpu::TextureView, size: (u32, u32), src: &wgpu::TextureView,
                      src_size: (u32, u32), rect: [f32; 4]) {
        const THRESH: f32 = 70.0 / 255.0;
        const LEVELS: [(u32, f32); 2] = [(4, 0.32), (16, 0.34)];
        let (w, h) = src_size;
        for &(f, _) in &LEVELS {
            let bs = ((w / f).max(1), (h / f).max(1));
            if !self.btex.contains_key(&bs) {
                let t = [self.target(bs.0, bs.1, "bloom a"), self.target(bs.0, bs.1, "bloom b")];
                if self.btex.len() > 8 {
                    self.btex.clear();
                }
                self.btex.insert(bs, t);
            }
        }
        let mut prev_src: Option<((u32, u32), (u32, u32))> = None; // (size of the source level, its key)
        let mut prev_gain = 1.0;
        let mut outs = Vec::new();
        for (li, &(f, gain)) in LEVELS.iter().enumerate() {
            let bs = ((w / f).max(1), (h / f).max(1));
            let t = &self.btex[&bs];
            let (ta, tb) = (&t[0].1, &t[1].1);
            match prev_src {
                None => self.bpass(ta, src, src_size, 0.0, [0.0, 0.0], THRESH, 1.0),
                Some((ss, key)) => {
                    let s = &self.btex[&key][0].1;
                    self.bpass(ta, s, ss, 0.0, [0.0, 0.0], 0.0, 1.0 / prev_gain)
                }
            }
            self.bpass(tb, ta, bs, 1.0, [1.0, 0.0], 0.0, 1.0);
            self.bpass(ta, tb, bs, 1.0, [0.0, 1.0], 0.0, gain);
            outs.push(bs);
            prev_src = Some((bs, bs));
            prev_gain = gain;
            let _ = li;
        }
        for bs in outs {
            let v = &self.btex[&bs][0].1;
            self.composite(dst, size, v, rect, Some(Blend::Add), true);
        }
    }

    /// Read a target back as RGBA rows (w x h x 4 bytes).
    pub fn read(&self, tex: &wgpu::Texture) -> Vec<u8> {
        let (w, h) = (tex.width(), tex.height());
        let row = (4 * w).div_ceil(256) * 256;
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: (row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo {
                buffer: &buf,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(h) },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.queue.submit([enc.finish()]);
        let sl = buf.slice(..);
        sl.map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        let data = sl.get_mapped_range().map_err(|e| format!("map: {e:?}")).unwrap();
        let mut out = Vec::with_capacity((4 * w * h) as usize);
        for y in 0..h {
            let s = (y * row) as usize;
            out.extend_from_slice(&data[s..s + (4 * w) as usize]);
        }
        drop(data);
        buf.unmap();
        out
    }
}

/// A stage-sized drawing target (gpu.py GLLayer): primitives collect in order
/// and go to the GPU in one draw per run of the same blending.
pub struct Layer {
    pub size: (u32, u32),
    pub tex: wgpu::Texture,
    pub view: wgpu::TextureView,
    /// how the layer's own primitives combine: Alpha (stage) or Max (glow layer)
    pub blend: Blend,
    runs: Vec<(Blend, Vec<Inst>)>,
}

fn rgba(c: [f32; 3], a: f32) -> [f32; 4] {
    [c[0] / 255.0, c[1] / 255.0, c[2] / 255.0, a]
}

impl Layer {
    pub fn new(gpu: &Gpu, w: u32, h: u32, blend: Blend) -> Layer {
        let (tex, view) = gpu.target(w, h, "layer");
        gpu.clear(&view, [0.0, 0.0, 0.0, 1.0]);
        Layer { size: (w, h), tex, view, blend, runs: Vec::new() }
    }

    fn push(&mut self, b: Blend, it: Inst) {
        match self.runs.last_mut() {
            Some((bb, v)) if *bb == b => v.push(it),
            _ => self.runs.push((b, vec![it])),
        }
    }

    fn push_all(&mut self, b: Blend, its: impl IntoIterator<Item = Inst>) {
        if !matches!(self.runs.last(), Some((bb, _)) if *bb == b) {
            self.runs.push((b, Vec::new()));
        }
        self.runs.last_mut().unwrap().1.extend(its);
    }

    /// Clear to a color (0..255), dropping what was queued.
    pub fn fill(&mut self, gpu: &Gpu, c: [f32; 3]) {
        self.runs.clear();
        gpu.clear(&self.view, [c[0] as f64 / 255.0, c[1] as f64 / 255.0, c[2] as f64 / 255.0, 1.0]);
    }

    pub fn flush(&mut self, gpu: &Gpu) {
        for (b, items) in std::mem::take(&mut self.runs) {
            gpu.draw(&self.view, self.size, &items, b);
        }
    }

    /// Add another layer onto this one (the glow layer onto the stage).
    pub fn add_layer(&mut self, gpu: &Gpu, src: &mut Layer) {
        src.flush(gpu);
        self.flush(gpu);
        gpu.composite(&self.view, self.size, &src.view, [0.0, 0.0, src.size.0 as f32, src.size.1 as f32],
                      Some(Blend::Add), false);
    }

    /// Images at (x, y) top-left (k indexes imgs), each enlarged by `scale`
    /// about its center. mode Alpha or Add.
    pub fn sprites(&mut self, gpu: &mut Gpu, imgs: &[&Image], k: &[usize], x: &[f32], y: &[f32], mode: Blend,
                   scale: &[f32]) {
        if k.is_empty() {
            return;
        }
        let mut uvs = Vec::with_capacity(imgs.len());
        for _ in 0..2 {
            let g0 = gpu.atlas_gen();
            uvs.clear();
            let mut miss = false;
            for im in imgs {
                let uv = gpu.uv(im);
                if uv.is_none() {
                    miss = true;
                }
                uvs.push(uv);
            }
            if !miss && gpu.atlas_gen() == g0 {
                break;
            }
            // full: draw what is queued, start the atlas over, pack again
            self.flush(gpu);
            gpu.atlas_reset();
        }
        let mut out = Vec::with_capacity(k.len());
        for (t, &kk) in k.iter().enumerate() {
            let Some(uv) = uvs[kk] else { continue };
            let im = imgs[kk];
            let sc = if scale.len() == 1 { scale[0] } else { scale[t] };
            let (w, h) = (im.w as f32 * sc, im.h as f32 * sc);
            let x0 = x[t] + 0.5 * (im.w as f32 - w);
            let y0 = y[t] + 0.5 * (im.h as f32 - h);
            out.push([x0, y0, w, h, 1.0, 1.0, 1.0, 1.0, uv[0], uv[1], uv[2], uv[3], 0.0, M_SPRITE, 0.0, 0.0]);
        }
        self.push_all(mode, out);
    }

    /// Soft glow discs: alpha inside r0 px, falling linearly to 0 at r1 px.
    pub fn halos(&mut self, cx: &[f32], cy: &[f32], r0: f32, r1: f32, col: [f32; 3], alpha: f32) {
        let c = rgba(col, alpha);
        let it = cx.iter().zip(cy).map(|(&x, &y)| {
            [x + 0.5, y + 0.5, 0.0, 0.0, c[0], c[1], c[2], c[3], r0, r1, 0.0, 0.0, 0.0, M_HALO, 0.0, 0.0]
        });
        self.push_all(Blend::Alpha, it.collect::<Vec<_>>());
    }

    /// Halos with per-disc radii and colors (alpha per disc in col[3]).
    pub fn halos_each(&mut self, cx: &[f32], cy: &[f32], r0: &[f32], r1: &[f32], col: &[[f32; 4]]) {
        let it = (0..cx.len()).map(|i| {
            let c = col[i];
            [cx[i] + 0.5, cy[i] + 0.5, 0.0, 0.0, c[0] / 255.0, c[1] / 255.0, c[2] / 255.0, c[3], r0[i], r1[i], 0.0, 0.0,
             0.0, M_HALO, 0.0, 0.0]
        });
        self.push_all(Blend::Alpha, it.collect::<Vec<_>>());
    }

    /// Lines (pixel coordinates), color per line (0..255), width per line or one.
    pub fn segments(&mut self, x0: &[f32], y0: &[f32], x1: &[f32], y1: &[f32], cols: &[[f32; 3]], width: &[f32]) {
        let b = self.blend;
        let it = (0..x0.len()).map(|i| {
            let c = rgba(if cols.len() == 1 { cols[0] } else { cols[i] }, 1.0);
            let w = if width.len() == 1 { width[0] } else { width[i] };
            [x0[i] + 0.5, y0[i] + 0.5, x1[i] + 0.5, y1[i] + 0.5, c[0], c[1], c[2], c[3], 0.0, 0.0, 0.0, 0.0, w, M_SEG,
             0.0, 0.0]
        });
        self.push_all(b, it.collect::<Vec<_>>());
    }

    /// Lines with an RGBA color each (0..255, alpha included), one width.
    pub fn segments4(&mut self, x0: &[f32], y0: &[f32], x1: &[f32], y1: &[f32], cols: &[[f32; 4]], width: f32) {
        let b = self.blend;
        let it = (0..x0.len()).map(|i| {
            let c = cols[i];
            [x0[i] + 0.5, y0[i] + 0.5, x1[i] + 0.5, y1[i] + 0.5, c[0] / 255.0, c[1] / 255.0, c[2] / 255.0, c[3] / 255.0,
             0.0, 0.0, 0.0, 0.0, width, M_SEG, 0.0, 0.0]
        });
        self.push_all(b, it.collect::<Vec<_>>());
    }

    /// Circles (width 0: filled), optionally dashed into `dashes` arcs.
    #[allow(clippy::too_many_arguments)]
    pub fn rings(&mut self, cx: &[f32], cy: &[f32], r: &[f32], cols: &[[f32; 3]], width: f32, dashes: f32,
                 centered: bool) {
        let b = self.blend;
        let it = (0..cx.len()).map(|i| {
            let c = rgba(if cols.len() == 1 { cols[0] } else { cols[i] }, 1.0);
            let rr = if r.len() == 1 { r[0] } else { r[i] };
            [cx[i] + 0.5, cy[i] + 0.5, 0.0, 0.0, c[0], c[1], c[2], c[3], rr, width, dashes, centered as u8 as f32, 0.0,
             M_CIRC, 0.0, 0.0]
        });
        self.push_all(b, it.collect::<Vec<_>>());
    }

    /// pygame.draw.line
    pub fn line(&mut self, col: [f32; 4], a: [f32; 2], b: [f32; 2], width: f32) {
        let c = [col[0] / 255.0, col[1] / 255.0, col[2] / 255.0, col[3] / 255.0];
        let bl = self.blend;
        self.push(bl, [a[0] + 0.5, a[1] + 0.5, b[0] + 0.5, b[1] + 0.5, c[0], c[1], c[2], c[3], 0.0, 0.0, 0.0, 0.0,
                       width.max(1.0), M_SEG, 0.0, 0.0]);
    }

    /// pygame.draw.lines
    pub fn lines(&mut self, col: [f32; 4], closed: bool, pts: &[[f32; 2]], width: f32) {
        let mut p = pts.to_vec();
        if closed && p.len() > 2 {
            p.push(p[0]);
        }
        for w in p.windows(2) {
            self.line(col, w[0], w[1], width);
        }
    }

    /// pygame.draw.circle
    pub fn circle(&mut self, col: [f32; 4], c: [f32; 2], r: f32, width: f32) {
        if r <= 0.0 {
            return;
        }
        let k = [col[0] / 255.0, col[1] / 255.0, col[2] / 255.0, col[3] / 255.0];
        let bl = self.blend;
        self.push(bl, [c[0] + 0.5, c[1] + 0.5, 0.0, 0.0, k[0], k[1], k[2], k[3], r, width, 0.0, 0.0, 1.0, M_CIRC, 0.0,
                       0.0]);
    }

    /// pygame.draw.rect (width 0: filled)
    pub fn rect(&mut self, col: [f32; 4], r: [f32; 4], width: f32) {
        let k = [col[0] / 255.0, col[1] / 255.0, col[2] / 255.0, col[3] / 255.0];
        let bl = self.blend;
        self.push(bl, [r[0], r[1], r[2], r[3], k[0], k[1], k[2], k[3], width, 0.0, 0.0, 0.0, 1.0, M_RECT, 0.0, 0.0]);
    }
}

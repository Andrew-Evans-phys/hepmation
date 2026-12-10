// The stage primitives (color_charge/gpu.py VERT/FRAG): every primitive is one
// instance of a unit quad, 16 floats:
//   a: (x0, y0, x1, y1)  segment ends / circle center / rect or sprite x, y, w, h
//   b: (r, g, b, a)      color, 0..1
//   c: (u0, v0, u1, v1)  atlas rect of a sprite / circle radius, width, dashes, centered
//   d: (width, mode, 0, 0)
// Modes: 0 sprite, 1 segment (round caps), 2 circle or ring (dashed), 3 rect,
// 4 halo (a disc fading linearly from c.x to c.y px, peak alpha in b.a).

struct Prim {
    size: vec2<f32>,
    premul: f32,
    pad: f32,
};

@group(0) @binding(0) var<uniform> prim: Prim;
@group(0) @binding(1) var atlas: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) vpos: vec2<f32>,
    @location(1) vuv: vec2<f32>,
    @location(2) @interpolate(flat) fa: vec4<f32>,
    @location(3) @interpolate(flat) fb: vec4<f32>,
    @location(4) @interpolate(flat) fc: vec4<f32>,
    @location(5) @interpolate(flat) fd: vec4<f32>,
};

@vertex
fn vs_prim(@location(0) corner: vec2<f32>, @location(1) ia: vec4<f32>, @location(2) ib: vec4<f32>,
           @location(3) ic: vec4<f32>, @location(4) id: vec4<f32>) -> VOut {
    var o: VOut;
    let mode = i32(id.y + 0.5);
    var p: vec2<f32>;
    o.vuv = vec2<f32>(0.0, 0.0);
    if (mode == 1) {
        let d = ia.zw - ia.xy;
        let L = length(d);
        var u = vec2<f32>(1.0, 0.0);
        if (L > 1e-6) { u = d / L; }
        let n = vec2<f32>(-u.y, u.x);
        let h = 0.5 * id.x + 1.0;
        let a = ia.xy - u * h;
        let b = ia.zw + u * h;
        p = mix(a, b, corner.x) + n * h * (2.0 * corner.y - 1.0);
    } else if (mode == 2) {
        var r = ic.x + 1.0;
        if (ic.w > 0.5) { r = r + 0.5 * ic.y; }
        p = ia.xy + r * (2.0 * corner - 1.0);
    } else if (mode == 4) {
        p = ia.xy + (ic.y + 1.0) * (2.0 * corner - 1.0);
    } else {
        p = ia.xy + ia.zw * corner;
        o.vuv = mix(ic.xy, ic.zw, corner);
    }
    o.vpos = p;
    o.fa = ia;
    o.fb = ib;
    o.fc = ic;
    o.fd = id;
    o.pos = vec4<f32>(p.x / prim.size.x * 2.0 - 1.0, 1.0 - p.y / prim.size.y * 2.0, 0.0, 1.0);
    return o;
}

const TAU: f32 = 6.28318530718;

@fragment
fn fs_prim(i: VOut) -> @location(0) vec4<f32> {
    let mode = i32(i.fd.y + 0.5);
    var c = i.fb;
    var cov = 1.0;
    let tex = textureSampleLevel(atlas, samp, i.vuv, 0.0);
    if (mode == 0) {
        c = tex * i.fb;
    } else if (mode == 1) {
        let pa = i.vpos - i.fa.xy;
        let ba = i.fa.zw - i.fa.xy;
        let h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-9), 0.0, 1.0);
        let d = length(pa - ba * h);
        cov = clamp(0.5 * i.fd.x + 0.5 - d, 0.0, 1.0);
    } else if (mode == 2) {
        let q = i.vpos - i.fa.xy;
        let d = length(q);
        let r = i.fc.x;
        let w = i.fc.y;
        var outer = r;
        if (i.fc.w > 0.5) { outer = r + 0.5 * w; }
        cov = clamp(outer + 0.5 - d, 0.0, 1.0);
        if (w > 0.0) {
            cov = cov * clamp(d - (outer - w) + 0.5, 0.0, 1.0);
        }
        if (i.fc.z > 0.5) {
            var ang = atan2(q.y, q.x);
            if (ang < 0.0) { ang = ang + TAU; }
            let k = floor(ang / TAU * i.fc.z);
            if (k - 2.0 * floor(k / 2.0) > 0.5) { discard; }
        }
    } else if (mode == 4) {
        let t = clamp((length(i.vpos - i.fa.xy) - i.fc.x) / max(i.fc.y - i.fc.x, 1e-3), 0.0, 1.0);
        cov = 1.0 - t;
    } else {
        if (i.fc.x > 0.0) {
            let lo = i.vpos - i.fa.xy;
            let hi = i.fa.xy + i.fa.zw - i.vpos;
            if (min(min(lo.x, lo.y), min(hi.x, hi.y)) > i.fc.x) { discard; }
        }
    }
    let a = c.a * cov;
    if (a <= 0.0) { discard; }
    if (prim.premul > 0.5) {
        return vec4<f32>(c.rgb * a, a);
    }
    return vec4<f32>(c.rgb, a);
}

// ---- compositing a texture into a rect (gpu.py COMP) ----
struct Comp {
    rect: vec4<f32>,
    size: vec2<f32>,
    opaque: f32,
    pad: f32,
};

@group(0) @binding(0) var<uniform> comp: Comp;
@group(0) @binding(1) var src: texture_2d<f32>;
@group(0) @binding(2) var csamp: sampler;

struct COut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_comp(@location(0) corner: vec2<f32>) -> COut {
    var o: COut;
    let p = comp.rect.xy + comp.rect.zw * corner;
    o.uv = corner;
    o.pos = vec4<f32>(p.x / comp.size.x * 2.0 - 1.0, 1.0 - p.y / comp.size.y * 2.0, 0.0, 1.0);
    return o;
}

@fragment
fn fs_comp(i: COut) -> @location(0) vec4<f32> {
    let c = textureSampleLevel(src, csamp, i.uv, 0.0);
    return vec4<f32>(c.rgb, max(c.a, comp.opaque));
}

// ---- bloom (gpu.py BLOOM_FRAG): mode 0 = 4 x 4 box down with threshold and
// gain, mode 1 = 9-tap Gaussian along dir ----
struct Bloom {
    texel: vec2<f32>,
    dir: vec2<f32>,
    thresh: f32,
    gain: f32,
    mode: f32,
    pad: f32,
};

@group(0) @binding(0) var<uniform> bl: Bloom;
@group(0) @binding(1) var btex: texture_2d<f32>;
@group(0) @binding(2) var bsamp: sampler;

@vertex
fn vs_full(@location(0) corner: vec2<f32>) -> COut {
    var o: COut;
    // the source is sampled top-down like the target, so uv.y = 1 - corner.y
    o.uv = vec2<f32>(corner.x, 1.0 - corner.y);
    o.pos = vec4<f32>(corner * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

@fragment
fn fs_bloom(i: COut) -> @location(0) vec4<f32> {
    var c = vec3<f32>(0.0);
    if (bl.mode < 0.5) {
        for (var a = 0; a < 4; a = a + 1) {
            for (var b = 0; b < 4; b = b + 1) {
                c = c + textureSampleLevel(btex, bsamp, i.uv + bl.texel * vec2<f32>(f32(a) - 1.5, f32(b) - 1.5), 0.0).rgb;
            }
        }
        c = max(c / 16.0 - vec3<f32>(bl.thresh), vec3<f32>(0.0)) * bl.gain;
    } else {
        var w = array<f32, 5>(0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
        c = textureSampleLevel(btex, bsamp, i.uv, 0.0).rgb * w[0];
        for (var k = 1; k < 5; k = k + 1) {
            c = c + textureSampleLevel(btex, bsamp, i.uv + bl.dir * bl.texel * f32(k) * 1.5, 0.0).rgb * w[k];
            c = c + textureSampleLevel(btex, bsamp, i.uv - bl.dir * bl.texel * f32(k) * 1.5, 0.0).rgb * w[k];
        }
        c = c * bl.gain;
    }
    return vec4<f32>(c, 1.0);
}

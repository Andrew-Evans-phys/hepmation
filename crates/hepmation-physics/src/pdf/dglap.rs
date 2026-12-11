//! Leading-order DGLAP evolution in x space (MODEL.md section 15.4).
//!
//! x f(x, Q²) of every flavor lives on a grid in u = ln(1/x) + A(1 − x)
//! (dense at small x and near x = 1). Each splitting function becomes a matrix
//! on that grid: the convolution x(P ⊗ f)(xᵢ) = ∫ₓᵢ¹ dz P(z) g(xᵢ/z), g = x f,
//! is done with Gauss–Legendre points between knots and cubic Lagrange
//! interpolation of g, so it is linear in the knot values. With
//! τ = ∫ αs/(2π) d ln Q², the equations
//!
//!   dqᵢ/dτ = P_qq ⊗ qᵢ + P_qg ⊗ g,   dg/dτ = P_gq ⊗ Σⱼ (qⱼ + q̄ⱼ) + P_gg ⊗ g
//!
//! (sums over the n_f active flavors) are stepped with Runge–Kutta. A heavy
//! quark starts at zero at its threshold (LO matching), where n_f grows by
//! one. The result is a `Grid` with one subgrid per n_f, the layout of an
//! LHAPDF set, so evolved and user-supplied densities are read the same way.

use super::grid::{Grid, SubGrid, NFL};
use std::f64::consts::PI;

const CF: f64 = 4.0 / 3.0;
const CA: f64 = 3.0;
const TR: f64 = 0.5;

/// One-loop running coupling with flavor thresholds (αs continuous at each).
#[derive(Clone, Copy, Debug)]
pub struct Coupling {
    /// αs at the reference scale q_ref (GeV)
    pub a_ref: f64,
    pub q_ref: f64,
    pub mc: f64,
    pub mb: f64,
    /// most active flavors (5: the top is never a parton)
    pub nf_max: usize,
}

fn b0(nf: usize) -> f64 {
    (33.0 - 2.0 * nf as f64) / (12.0 * PI)
}

impl Coupling {
    pub fn nf(&self, q2: f64) -> usize {
        let n = if q2 >= self.mb * self.mb { 5 } else if q2 >= self.mc * self.mc { 4 } else { 3 };
        n.min(self.nf_max)
    }

    fn thresholds(&self) -> Vec<(f64, usize)> {
        // (Q² where n_f becomes .., n_f)
        let mut t = vec![(0.0, 3)];
        if self.nf_max >= 4 {
            t.push((self.mc * self.mc, 4));
        }
        if self.nf_max >= 5 {
            t.push((self.mb * self.mb, 5));
        }
        t
    }

    /// 1/αs(Q²)
    fn inv(&self, q2: f64) -> f64 {
        let th = self.thresholds();
        let (mut q2c, mut ia) = (self.q_ref * self.q_ref, 1.0 / self.a_ref);
        let mut nf = self.nf(q2c);
        let target = self.nf(q2);
        // walk threshold by threshold from the reference scale to Q²
        while nf != target {
            let (edge, next) = if target > nf {
                (th.iter().find(|t| t.1 == nf + 1).unwrap().0, nf + 1)
            } else {
                (th.iter().find(|t| t.1 == nf).unwrap().0, nf - 1)
            };
            ia += b0(nf) * (edge / q2c).ln();
            q2c = edge;
            nf = next;
        }
        ia + b0(nf) * (q2 / q2c).ln()
    }

    pub fn alpha_s(&self, q2: f64) -> f64 {
        1.0 / self.inv(q2)
    }

    /// τ(Q₁² → Q₂²) = ∫ αs/(2π) d ln Q², both scales in one n_f range
    fn tau(&self, q2a: f64, q2b: f64, nf: usize) -> f64 {
        (self.inv(q2b) / self.inv(q2a)).ln() / (2.0 * PI * b0(nf))
    }
}

/// The x grid: n knots from x_min to 1 in u = ln(1/x) + A(1 − x).
pub struct XGrid {
    pub x: Vec<f64>,
    u: Vec<f64>,
}

const A_U: f64 = 20.0;

fn u_of(x: f64) -> f64 {
    (1.0 / x).ln() + A_U * (1.0 - x)
}

fn x_of(u: f64) -> f64 {
    // Newton on u(x) − u = 0, from the small-x guess
    let mut x = (-u).exp().min(1.0);
    for _ in 0..60 {
        let f = u_of(x) - u;
        let d = -1.0 / x - A_U;
        let nx = (x - f / d).clamp(x * 0.1, 1.0);
        if (nx - x).abs() < 1e-15 * x {
            x = nx;
            break;
        }
        x = nx;
    }
    x
}

impl XGrid {
    pub fn new(x_min: f64, n: usize) -> XGrid {
        let umax = u_of(x_min);
        let mut u: Vec<f64> = (0..n).map(|k| umax * (1.0 - k as f64 / (n - 1) as f64)).collect();
        u[n - 1] = 0.0;
        let mut x: Vec<f64> = u.iter().map(|&v| x_of(v)).collect();
        x[0] = x_min;
        x[n - 1] = 1.0;
        XGrid { x, u }
    }

    /// the 4 stencil knots and their Lagrange weights at u (u in [u_{k+1}, u_k])
    fn lagrange(&self, k: usize, u: f64) -> (usize, [f64; 4]) {
        let n = self.x.len();
        let s0 = k.saturating_sub(1).min(n - 4);
        let mut w = [1.0; 4];
        for a in 0..4 {
            for b in 0..4 {
                if a != b {
                    w[a] *= (u - self.u[s0 + b]) / (self.u[s0 + a] - self.u[s0 + b]);
                }
            }
        }
        (s0, w)
    }
}

// 8-point Gauss–Legendre on [−1, 1]
const GL_X: [f64; 8] = [
    -0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498,
    0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363,
];
const GL_W: [f64; 8] = [
    0.1012285362903763, 0.2223810344533745, 0.3137066855693427, 0.3626837833783620,
    0.3626837833783620, 0.3137066855693427, 0.2223810344533745, 0.1012285362903763,
];

/// A splitting kernel R(z) + a [1/(1 − z)]₊ + d δ(1 − z) as an n × n matrix
/// acting on g = x f.
fn kernel(xg: &XGrid, r: impl Fn(f64) -> f64, a: f64, d: f64) -> Vec<f64> {
    let n = xg.x.len();
    let mut m = vec![0.0; n * n];
    for i in 0..n - 1 {
        let xi = xg.x[i];
        let row = &mut m[i * n..(i + 1) * n];
        // x' = xi / z runs over knots i .. n − 1
        for k in i..n - 1 {
            let (ua, ub) = (xg.u[k], xg.u[k + 1]);
            let (mid, half) = (0.5 * (ua + ub), 0.5 * (ua - ub));
            for g in 0..8 {
                let u = mid + half * GL_X[g];
                let xp = x_of(u);
                // dz = (xi / x'²) dx', |dx'/du| = 1/(1/x' + A)
                let jac = GL_W[g] * half / (1.0 / xp + A_U) * xi / (xp * xp);
                let z = xi / xp;
                let (s0, w) = xg.lagrange(k, u);
                let rz = r(z);
                let pz = if a != 0.0 { a / (1.0 - z) } else { 0.0 };
                for b in 0..4 {
                    row[s0 + b] += jac * (rz + pz) * w[b];
                }
                if a != 0.0 {
                    row[i] -= jac * pz;
                }
            }
        }
        row[i] += a * (1.0 - xi).ln() + d;
    }
    m
}

pub struct Kernels {
    pub xg: XGrid,
    qq: Vec<f64>,
    qg: Vec<f64>,
    gq: Vec<f64>,
    /// P_gg without its n_f-dependent δ(1 − z) term
    gg: Vec<f64>,
}

impl Kernels {
    pub fn new(xg: XGrid) -> Kernels {
        let qq = kernel(&xg, |z| -CF * (1.0 + z), 2.0 * CF, 1.5 * CF);
        let qg = kernel(&xg, |z| TR * (z * z + (1.0 - z) * (1.0 - z)), 0.0, 0.0);
        let gq = kernel(&xg, |z| CF * (1.0 + (1.0 - z) * (1.0 - z)) / z, 0.0, 0.0);
        let gg = kernel(&xg, |z| 2.0 * CA * (1.0 / z - 2.0 + z - z * z), 2.0 * CA, 11.0 * CA / 6.0);
        Kernels { xg, qq, qg, gq, gg }
    }
}

fn matvec(m: &[f64], v: &[f64], out: &mut [f64], add: bool) {
    let n = v.len();
    for i in 0..n {
        let row = &m[i * n..(i + 1) * n];
        // rows reach from the knot below xᵢ (interpolation stencil) up
        let mut s = 0.0;
        for j in i.saturating_sub(1)..n {
            s += row[j] * v[j];
        }
        if add {
            out[i] += s;
        } else {
            out[i] = s;
        }
    }
}

/// state: x f on the grid for slots 0..13 (−6..6, gluon at 6)
type State = Vec<Vec<f64>>;

fn deriv(k: &Kernels, s: &State, nf: usize, out: &mut State) {
    let n = k.xg.x.len();
    let g = &s[6];
    let mut sigma = vec![0.0; n];
    for f in 1..=nf {
        for j in 0..n {
            sigma[j] += s[6 + f][j] + s[6 - f][j];
        }
    }
    let mut pg = vec![0.0; n];
    matvec(&k.qg, g, &mut pg, false);
    for slot in 0..NFL {
        let f = (slot as i64 - 6).unsigned_abs() as usize;
        if slot == 6 || f > nf {
            out[slot].iter_mut().for_each(|v| *v = 0.0);
            continue;
        }
        matvec(&k.qq, &s[slot], &mut out[slot], false);
        for j in 0..n {
            out[slot][j] += pg[j];
        }
    }
    let gl = &mut out[6];
    matvec(&k.gq, &sigma, gl, false);
    matvec(&k.gg, g, gl, true);
    let dgg = -2.0 * nf as f64 / 6.0;
    for j in 0..n {
        gl[j] += dgg * g[j];
    }
    // x = 1 is pinned at zero
    for o in out.iter_mut() {
        o[n - 1] = 0.0;
    }
}

fn rk4(k: &Kernels, s: &mut State, nf: usize, h: f64) {
    let n = k.xg.x.len();
    let z = || vec![vec![0.0; n]; NFL];
    let (mut k1, mut k2, mut k3, mut k4) = (z(), z(), z(), z());
    let comb = |a: &State, b: &State, c: f64| -> State {
        a.iter().zip(b).map(|(x, y)| x.iter().zip(y).map(|(p, q)| p + c * q).collect()).collect()
    };
    deriv(k, s, nf, &mut k1);
    deriv(k, &comb(s, &k1, 0.5 * h), nf, &mut k2);
    deriv(k, &comb(s, &k2, 0.5 * h), nf, &mut k3);
    deriv(k, &comb(s, &k3, h), nf, &mut k4);
    for f in 0..NFL {
        for j in 0..n {
            s[f][j] += h / 6.0 * (k1[f][j] + 2.0 * k2[f][j] + 2.0 * k3[f][j] + k4[f][j]);
        }
    }
}

/// Settings of one evolution.
pub struct Evolution {
    pub coupling: Coupling,
    pub q0: f64,
    pub q_max: f64,
    pub x_min: f64,
    pub nx: usize,
    /// largest Δ ln Q² between Q knots of the output
    pub dlq2: f64,
    /// largest RK4 step in τ
    pub dtau: f64,
}

impl Evolution {
    /// Evolve x f(x, Q0) (slot, x) → value from Q0 to q_max. Heavy quarks
    /// below their threshold must be zero at Q0.
    pub fn run(&self, start: impl Fn(usize, f64) -> f64) -> Grid {
        let k = Kernels::new(XGrid::new(self.x_min, self.nx));
        let n = k.xg.x.len();
        let mut s: State = (0..NFL).map(|f| k.xg.x.iter().map(|&x| if x >= 1.0 { 0.0 } else { start(f, x) }).collect()).collect();
        let c = &self.coupling;
        // subgrid edges: Q0, the thresholds above it, q_max
        let mut edges = vec![self.q0];
        for m in [c.mc, c.mb].iter().take(c.nf_max.saturating_sub(3)) {
            if *m > self.q0 * (1.0 + 1e-9) && *m < self.q_max {
                edges.push(*m);
            }
        }
        edges.push(self.q_max);
        let mut subs = Vec::new();
        for w in edges.windows(2) {
            let (qa, qb) = (w[0], w[1]);
            let nf = c.nf(qa * qa * (1.0 + 1e-9));
            let nk = (((qb * qb).ln() - (qa * qa).ln()) / self.dlq2).ceil().max(1.0) as usize;
            let qs: Vec<f64> = (0..=nk).map(|j| (qa.ln() + (qb.ln() - qa.ln()) * j as f64 / nk as f64).exp()).collect();
            let mut rows: Vec<Vec<[f64; NFL]>> = Vec::new();
            let snap = |s: &State| -> Vec<[f64; NFL]> {
                (0..n).map(|j| {
                    let mut r = [0.0; NFL];
                    for f in 0..NFL {
                        r[f] = s[f][j];
                    }
                    r
                }).collect()
            };
            rows.push(snap(&s));
            for j in 1..qs.len() {
                let t = c.tau(qs[j - 1] * qs[j - 1], qs[j] * qs[j], nf);
                let m = (t / self.dtau).ceil().max(1.0) as usize;
                for _ in 0..m {
                    rk4(&k, &mut s, nf, t / m as f64);
                }
                rows.push(snap(&s));
            }
            // reorder to ix-major, Q fastest
            let mut v = Vec::with_capacity(n * qs.len());
            for ix in 0..n {
                for r in &rows {
                    v.push(r[ix]);
                }
            }
            // lhagrid1 stores x < 1 knots; keep x = 1 (value 0) as the last knot
            subs.push(SubGrid::new(k.xg.x.clone(), qs, v).expect("evolved subgrid"));
        }
        Grid::new(subs).expect("evolved grid")
    }
}

/// ∫ x^(p−1) · x f dx over 10⁻⁷ < x < 1 of a slot at Q: p = 0 the number of
/// partons, p = 1 their momentum fraction (for tests and normalization).
pub fn moment(g: &Grid, slot: usize, q: f64, p: i32) -> f64 {
    let n = 6000;
    let (lo, hi) = (1e-7f64.ln(), 0.0);
    let mut s = 0.0;
    for k in 0..n {
        let l = lo + (hi - lo) * (k as f64 + 0.5) / n as f64;
        let x = l.exp();
        s += g.xfx_all(x, q * q)[slot] * x.powi(p) * (hi - lo) / n as f64;
    }
    s
}

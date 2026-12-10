//! Atoms.find_nuclei (fast.nuclei_kernel): nucleons (three quarks, or three
//! antiquarks, of one hadron) whose centers are within 30 units of each
//! other, through chains, form a nucleus.

use crate::pymath::{np_sum, pymod};

/// One nucleus: center, charge number Z (negative for an antinucleus), mass
/// number A, radius and anti flag.
#[derive(Clone, Debug, PartialEq)]
pub struct NucOut {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub zc: i64,
    pub a: i64,
    pub r: f64,
    pub anti: bool,
}

/// fast._wrap: (d + L/2) % L - L/2
fn wrap(d: f64, l: f64) -> f64 {
    pymod(d + l / 2.0, l) - l / 2.0
}

fn dz(d: f64, dd: f64) -> f64 {
    if dd <= 0.0 {
        return d * 0.0;
    }
    pymod(d + dd / 2.0, dd) - dd / 2.0
}

/// The nuclei, and per member quark (uid, nucleus, index) in the Python
/// order: nuclei by their lowest nucleon, nucleons ascending, quarks in
/// hadron order.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn find_nuclei(x: &[f64], y: &[f64], z: &[f64], a: &[i64], fl: &[i64], hg: &[i64], uid: &[i64], n: usize, w: f64,
                   h: f64, d: f64, qf3: &[f64]) -> (Vec<NucOut>, Vec<(i64, i64, i64)>) {
    let mut idx: Vec<usize> = (0..n).filter(|&i| hg[i] >= 0).collect();
    if idx.is_empty() {
        return (vec![], vec![]);
    }
    idx.sort_by_key(|&i| hg[i]); // stable, as mergesort
    let mut m3: Vec<[usize; 3]> = Vec::new();
    let mut s = 0;
    while s < idx.len() {
        let mut e = s + 1;
        while e < idx.len() && hg[idx[e]] == hg[idx[s]] {
            e += 1;
        }
        if e - s == 3 {
            let (i0, i1, i2) = (idx[s], idx[s + 1], idx[s + 2]);
            if (a[i0] != 0 && a[i1] != 0 && a[i2] != 0) || (a[i0] == 0 && a[i1] == 0 && a[i2] == 0) {
                m3.push([i0, i1, i2]);
            }
        }
        s = e;
    }
    let nn = m3.len();
    if nn == 0 {
        return (vec![], vec![]);
    }
    let (mut cx, mut cy, mut cz) = (vec![0.0; nn], vec![0.0; nn], vec![0.0; nn]);
    let mut q = vec![0i64; nn];
    let mut an = vec![false; nn];
    for t in 0..nn {
        let i0 = m3[t][0];
        let (mut sx, mut sy, mut sz, mut qs) = (0.0, 0.0, 0.0, 0i64);
        for &j in &m3[t] {
            sx += wrap(x[j] - x[i0], w);
            sy += wrap(y[j] - y[i0], h);
            sz += dz(z[j] - z[i0], d);
            qs += qf3[fl[j] as usize] as i64;
        }
        cx[t] = x[i0] + sx / 3.0;
        cy[t] = y[i0] + sy / 3.0;
        cz[t] = z[i0] + sz / 3.0;
        an[t] = a[i0] != 0;
        let qq = qs.div_euclid(3);
        q[t] = if an[t] { -qq } else { qq };
    }
    // connected components, numbered by their lowest member
    let mut comp = vec![-1i64; nn];
    let mut g = 0i64;
    let mut stack = Vec::new();
    for i in 0..nn {
        if comp[i] >= 0 {
            continue;
        }
        comp[i] = g;
        stack.push(i);
        while let Some(u) = stack.pop() {
            for v in 0..nn {
                if comp[v] < 0 && an[v] == an[u] {
                    let (lo, hi) = if u < v { (u, v) } else { (v, u) };
                    let ddx = wrap(cx[hi] - cx[lo], w);
                    let ddy = wrap(cy[hi] - cy[lo], h);
                    let ddz = dz(cz[hi] - cz[lo], d);
                    if ddx * ddx + ddy * ddy + ddz * ddz < 900.0 {
                        comp[v] = g;
                        stack.push(v);
                    }
                }
            }
        }
        g += 1;
    }
    let mut out = Vec::new();
    let mut mem = Vec::new();
    for gg in 0..g {
        let gm: Vec<usize> = (0..nn).filter(|&i| comp[i] == gg).collect();
        let l = gm.len();
        let nuc = if l == 1 {
            let i = gm[0];
            NucOut { x: pymod(cx[i], w), y: pymod(cy[i], h), z: if d > 0.0 { pymod(cz[i], d) } else { 0.0 }, zc: q[i], a: 1,
                     r: 9.0, anti: an[i] }
        } else {
            let i0 = gm[0];
            let (x0, y0, z0) = (cx[i0], cy[i0], cz[i0]);
            let gx = x0 + np_sum(&gm.iter().map(|&i| wrap(cx[i] - x0, w)).collect::<Vec<_>>()) / l as f64;
            let gy = y0 + np_sum(&gm.iter().map(|&i| wrap(cy[i] - y0, h)).collect::<Vec<_>>()) / l as f64;
            let gz = z0 + np_sum(&gm.iter().map(|&i| dz(cz[i] - z0, d)).collect::<Vec<_>>()) / l as f64;
            let mut zc = 0;
            let r2: Vec<f64> = gm
                .iter()
                .map(|&i| {
                    zc += q[i];
                    let (ox, oy, oz) = (wrap(cx[i] - gx, w), wrap(cy[i] - gy, h), dz(cz[i] - gz, d));
                    ox * ox + oy * oy + oz * oz
                })
                .collect();
            NucOut { x: pymod(gx, w), y: pymod(gy, h), z: if d > 0.0 { pymod(gz, d) } else { 0.0 }, zc, a: l as i64,
                     r: (np_sum(&r2) / l as f64).sqrt() + 9.0, anti: an[i0] }
        };
        out.push(nuc);
        for &i in &gm {
            for &j in &m3[i] {
                mem.push((uid[j], gg, j as i64));
            }
        }
    }
    (out, mem)
}

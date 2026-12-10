//! Ground states of the string-flip model's hadrons (kernels.ground_energy,
//! species_ground): the lowest internal energy over the quark distance, line
//! for line the Python engine's grid search.

use super::env::Fixed;

#[inline]
fn pair_e(k: &Fixed, d2: f64, coul: f64, zp: f64) -> f64 {
    -coul / (d2 + k.eps_q2).sqrt() + zp / (d2 + k.dmin2)
}

#[inline]
fn hf_g(k: &Fixed, r2: f64) -> f64 {
    let r = k.r_hfs;
    (-(r2 * r2 + k.rc_hf4).sqrt() / (r * r)).exp()
}

/// kernels.ground_energy: the meson, or the equilateral baryon, without spin.
pub fn ground_energy(k: &Fixed, sig: f64, ac: f64, zp: f64, baryon: bool) -> f64 {
    let mut best = 1e18;
    let cb = (if baryon { 2.0 / 3.0 } else { 4.0 / 3.0 }) * ac;
    for j in 1..801 {
        let d = 0.05 * j as f64;
        let e = if baryon {
            sig * 3f64.sqrt() * d + 3.0 * pair_e(k, d * d, cb, zp)
        } else {
            sig * d + pair_e(k, d * d, cb, zp)
        };
        if e < best {
            best = e;
        }
    }
    best
}

/// kernels.species_ground: every species' ground energy and size, written to
/// out at PEG_M, PEG_B, PGS_M, PGS_B. mes_hf / bar_hf: the hyperfine
/// coefficients.
pub fn species_ground(k: &Fixed, sig: f64, ac: f64, zp: f64, mes_hf: &[f64], bar_hf: &[f64], out: &mut [f64]) {
    let c = &k.all;
    let (peg_m, peg_b, pgs_m, pgs_b) =
        (c.get("PEG_M") as usize, c.get("PEG_B") as usize, c.get("PGS_M") as usize, c.get("PGS_B") as usize);
    let nm = mes_hf.len();
    for s in 0..nm + bar_hf.len() {
        let bar = s >= nm;
        let h = if bar { bar_hf[s - nm] } else { mes_hf[s] };
        let cb = (if bar { 2.0 / 3.0 } else { 4.0 / 3.0 }) * ac;
        let (mut best, mut dbest) = (1e18, 0.0);
        for j in 1..1601 {
            let d = 0.025 * j as f64;
            let mut e = if bar {
                sig * 3f64.sqrt() * d + 3.0 * pair_e(k, d * d, cb, zp)
            } else {
                sig * d + pair_e(k, d * d, cb, zp)
            };
            e += h * hf_g(k, d * d);
            if e < best {
                best = e;
                dbest = d;
            }
        }
        if bar {
            out[peg_b + s - nm] = best;
            out[pgs_b + s - nm] = dbest;
        } else {
            out[peg_m + s] = best;
            out[pgs_m + s] = dbest;
        }
    }
}

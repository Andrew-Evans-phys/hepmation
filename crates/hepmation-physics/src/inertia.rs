//! Hadron inertia, relativistic, Bakamjian-Thomas style (MODEL.md section 4,
//! kernels.inertia_kernel). Quarks are constituent quarks of mass 1 for the
//! forces inside a hadron, but a hadron responds to outside forces like a body
//! of its full rest-frame mass: its PDG mass plus its internal energy. A
//! hadron of k quarks is its quarks (invariant mass m_q) minus a fixed binding
//! deficit dm = k - M moving with their center of mass. For every hadron that
//! kept its members since the start state, the outside forces' impulse (the
//! change of its quarks' total proper velocity, the thermostat's share taken
//! out) sets its new velocity W' = (P_start + J) / (m_q - dm), and its quarks
//! are boosted from their center-of-mass frame to W'. The thermostat's
//! friction is left as it is and its noise is scaled by sqrt(k / (m_q - dm)).

use crate::sort::argsort_numba;
use hepmation_core::species::Lookup;
use hepmation_core::units::{C_LIGHT, MQ_E0};

/// Cap on the proper velocity (kernels.VMAX_REL).
pub const VMAX_REL: f64 = 20000.0;

#[inline]
fn gamq(ux: f64, uy: f64, uz: f64) -> f64 {
    (1.0 + (ux * ux + uy * uy + uz * uz) / MQ_E0).sqrt()
}

/// Proper velocity u seen from a frame moving with proper velocity b (Lorentz
/// factor bg) when sgn = 1, or taken from that frame to the lab when sgn = -1.
#[inline]
pub fn boost_u(ux: f64, uy: f64, uz: f64, bx: f64, by: f64, bz: f64, bg: f64, sgn: f64) -> (f64, f64, f64) {
    let c = C_LIGHT;
    let g = gamq(ux, uy, uz);
    let (wx, wy, wz) = (ux / c, uy / c, uz / c);
    let (bx, by, bz) = (sgn * bx / c, sgn * by / c, sgn * bz / c);
    let b2 = bx * bx + by * by + bz * bz;
    if b2 < 1e-30 {
        return (ux, uy, uz);
    }
    let bw = bx * wx + by * wy + bz * wz;
    let f = (bg - 1.0) * bw / b2 - g;
    ((wx + f * bx) * c, (wy + f * by) * c, (wz + f * bz) * c)
}

/// The start state of a step (after the hadron kernel), as the Python
/// engine's _hg0, _uid0, _vx0, _vy0, _vz0 (length n0).
pub struct Start<'a> {
    pub hg: &'a [i64],
    pub uid: &'a [i64],
    pub vx: &'a [f64],
    pub vy: &'a [f64],
    pub vz: &'a [f64],
}

#[derive(Default)]
pub struct Inertia {
    o1: Vec<usize>,
    o0: Vec<usize>,
}

impl Inertia {
    pub fn new() -> Self {
        Self::default()
    }

    /// Applies hadron inertia to the first n particles; returns the number of
    /// hadrons fixed. thf, thn: the thermostat's friction and noise share of
    /// each quark's change this step (3 per particle).
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &mut self,
        lk: &Lookup,
        vx: &mut [f64],
        vy: &mut [f64],
        vz: &mut [f64],
        hg: &[i64],
        uid: &[i64],
        a: &[i64],
        fl: &[i64],
        sp: &[i64],
        n: usize,
        st: &Start,
        thf: &[f64],
        thn: &[f64],
    ) -> usize {
        let n0 = st.hg.len();
        argsort_numba(&hg[..n], &mut self.o1);
        argsort_numba(st.hg, &mut self.o0);
        let (o1, o0) = (&self.o1, &self.o0);
        let (mut i0, mut i1, mut nfix) = (0usize, 0usize, 0usize);
        let vcap = VMAX_REL;
        while i1 < n {
            let h = hg[o1[i1]];
            let mut e1 = i1 + 1;
            while e1 < n && hg[o1[e1]] == h {
                e1 += 1;
            }
            if h < 0 {
                i1 = e1;
                continue;
            }
            while i0 < n0 && st.hg[o0[i0]] < h {
                i0 += 1;
            }
            let mut e0 = i0;
            while e0 < n0 && st.hg[o0[e0]] == h {
                e0 += 1;
            }
            let k = e1 - i1;
            if k == e0 - i0 && (k == 2 || k == 3) {
                let same = (i1..e1).all(|t| {
                    let u = uid[o1[t]];
                    (i0..e0).any(|t2| st.uid[o0[t2]] == u)
                });
                if same {
                    let m = [o1[i1] as i64, o1[i1 + 1] as i64, if k == 3 { o1[i1 + 2] as i64 } else { -1 }];
                    let kf = k as f64;
                    let dm = kf - lk.species_mass(m, a, fl, sp) / MQ_E0;
                    let (mut sg0, mut px0, mut py0, mut pz0) = (0.0, 0.0, 0.0, 0.0);
                    for t2 in i0..e0 {
                        let q = o0[t2];
                        sg0 += gamq(st.vx[q], st.vy[q], st.vz[q]);
                        px0 += st.vx[q];
                        py0 += st.vy[q];
                        pz0 += st.vz[q];
                    }
                    let mq0 = (sg0 * sg0 - (px0 * px0 + py0 * py0 + pz0 * pz0) / MQ_E0).max(1e-30).sqrt();
                    let fh = 1.0 - dm / mq0;
                    let (mut sg1, mut px1, mut py1, mut pz1) = (0.0, 0.0, 0.0, 0.0);
                    let (mut fmx, mut fmy, mut fmz, mut nmx, mut nmy, mut nmz) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                    for t in i1..e1 {
                        let q = o1[t];
                        sg1 += gamq(vx[q], vy[q], vz[q]);
                        px1 += vx[q];
                        py1 += vy[q];
                        pz1 += vz[q];
                        fmx += thf[3 * q];
                        fmy += thf[3 * q + 1];
                        fmz += thf[3 * q + 2];
                        nmx += thn[3 * q];
                        nmy += thn[3 * q + 1];
                        nmz += thn[3 * q + 2];
                    }
                    let mq1 = (sg1 * sg1 - (px1 * px1 + py1 * py1 + pz1 * pz1) / MQ_E0).max(1e-30).sqrt();
                    let meff = mq1 - dm;
                    let jx = px1 - px0 - fmx - nmx;
                    let jy = py1 - py0 - fmy - nmy;
                    let jz = pz1 - pz0 - fmz - nmz;
                    let sn = (kf / meff).sqrt() / kf;
                    let mut wx = (fh * px0 + jx) / meff + fmx / kf + sn * nmx;
                    let mut wy = (fh * py0 + jy) / meff + fmy / kf + sn * nmy;
                    let mut wz = (fh * pz0 + jz) / meff + fmz / kf + sn * nmz;
                    let um = (wx * wx + wy * wy + wz * wz).sqrt();
                    if um > vcap {
                        wx *= vcap / um;
                        wy *= vcap / um;
                        wz *= vcap / um;
                    }
                    let gw = gamq(wx, wy, wz);
                    let (cx, cy, cz, cg) = (px1 / mq1, py1 / mq1, pz1 / mq1, sg1 / mq1);
                    for t in i1..e1 {
                        let q = o1[t];
                        let (rx, ry, rz) = boost_u(vx[q], vy[q], vz[q], cx, cy, cz, cg, 1.0);
                        let (ux, uy, uz) = boost_u(rx, ry, rz, wx, wy, wz, gw, -1.0);
                        vx[q] = ux;
                        vy[q] = uy;
                        vz[q] = uz;
                    }
                    nfix += 1;
                }
            }
            i1 = e1;
        }
        nfix
    }
}

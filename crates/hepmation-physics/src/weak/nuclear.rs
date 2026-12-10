//! nuclear.py: decays of nuclei. Nuclei are nucleons linked closer than
//! R_NUC. A nucleus emits a neutron, proton or alpha by the channels its
//! measured binding energies open (Coulomb tunneling for charged clusters),
//! radiates gammas from its internal motion (Weisskopf E1 width, Fermi-gas
//! excitation), and a baryon annihilates with an antibaryon by rearranging
//! into three mesons. Energy stays exact through the sim's own motion.

use super::exec::World;
use super::tables::{Tables, SB_N, SB_P};
use crate::em::pions::{bb_couplings, sig_ome, yuk_fold_w, C};
use crate::pymath::{cpow, np_sum, py_sum, pymod};
use crate::sort::argsort_numba;
use crate::strong::energy::hadron_energy;
use crate::strong::kinematics::{motion_state, Kind as GKind};
use crate::strong::numba_rng::NumbaRng;
use crate::strong::strings::give_energy;
use hepmation_core::units::{E0_MEV, P0_MEV};

use super::runtime::hadron_list;

const R_NUC: f64 = 45.0;
const W_ANN: f64 = 1000.0;
const R_ANN: f64 = 6.0;
const GAM_MIN: f64 = 0.5;
const Q_UNBOUND: f64 = 1.0;
const E2: f64 = 1.43996;
const HBARC: f64 = 197.327;
const M_N: f64 = 939.565;
const M_P: f64 = 938.272;
const M_A: f64 = 3727.379;
const G_DELTA: f64 = 117.0;
const A_V: f64 = 15.75;
const A_S: f64 = 17.8;
const A_C: f64 = 0.711;
const A_SYM: f64 = 23.7;
const A_P: f64 = 11.18;
const A_TABLE: i64 = 20;

/// Measured total binding energies (MeV) of light nuclei by (A, Z).
const B_TABLE: &[((i64, i64), f64)] = &[
    ((1, 0), 0.0), ((1, 1), 0.0), ((2, 1), 2.2246), ((3, 1), 8.4818), ((3, 2), 7.7180), ((4, 2), 28.2957),
    ((5, 2), 27.560), ((5, 3), 26.330), ((6, 2), 29.268), ((6, 3), 31.994), ((6, 4), 26.924),
    ((7, 3), 39.245), ((7, 4), 37.600), ((8, 2), 31.408), ((8, 3), 41.277), ((8, 4), 56.500),
    ((8, 5), 37.737), ((9, 3), 45.341), ((9, 4), 58.165), ((9, 5), 56.314), ((10, 4), 64.977),
    ((10, 5), 64.751), ((10, 6), 60.320), ((11, 4), 65.481), ((11, 5), 76.205), ((11, 6), 73.440),
    ((12, 5), 79.575), ((12, 6), 92.162), ((12, 7), 74.041), ((13, 5), 84.453), ((13, 6), 97.108),
    ((13, 7), 94.105), ((14, 6), 105.285), ((14, 7), 104.659), ((14, 8), 98.733), ((15, 6), 106.503),
    ((15, 7), 115.492), ((15, 8), 111.955), ((16, 7), 117.981), ((16, 8), 127.619), ((17, 8), 131.763),
    ((17, 9), 128.220), ((18, 8), 139.807), ((18, 9), 137.369), ((18, 10), 132.143), ((19, 9), 147.801),
    ((19, 10), 143.781), ((20, 10), 160.645),
    ((9, 6), 39.04), ((11, 3), 45.64), ((12, 4), 68.65), ((13, 8), 75.56), ((14, 5), 85.42), ((15, 5), 88.19),
    ((16, 6), 110.75), ((17, 6), 111.49), ((17, 7), 123.87), ((17, 10), 112.90), ((18, 6), 115.67),
    ((18, 7), 126.53), ((19, 7), 132.02), ((19, 8), 143.76), ((20, 7), 134.18), ((20, 8), 151.37),
    ((20, 9), 154.40), ((20, 11), 145.97), ((20, 12), 134.47),
];

fn b_table(a: i64, z: i64) -> Option<f64> {
    B_TABLE.iter().find(|(k, _)| *k == (a, z)).map(|(_, v)| *v)
}

/// nuclear.binding: measured (light) or mass-formula binding, None if unbound.
pub fn binding(a: i64, z: i64) -> Option<f64> {
    if a <= A_TABLE {
        return b_table(a, z);
    }
    let n = a - z;
    if z < 0 || n < 0 {
        return None;
    }
    let af = a as f64;
    let mut b = A_V * af - A_S * cpow(af, 2.0 / 3.0) - A_C * z as f64 * (z - 1) as f64 / cpow(af, 1.0 / 3.0)
        - A_SYM * ((n - z) * (n - z)) as f64 / af;
    if z % 2 == 0 && n % 2 == 0 {
        b += A_P / af.sqrt();
    } else if z % 2 == 1 && n % 2 == 1 {
        b -= A_P / af.sqrt();
    }
    Some(b)
}

const NAMES: [&str; 21] = ["n", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S",
                           "Cl", "Ar", "K", "Ca"];

fn sup(n: i64) -> String {
    n.to_string().chars().map(|c| "⁰¹²³⁴⁵⁶⁷⁸⁹".chars().nth(c.to_digit(10).unwrap() as usize).unwrap()).collect()
}

/// nuclear.nuc_name
pub fn nuc_name(a: i64, z: i64, anti: bool) -> String {
    if a == 1 {
        let s = if z == 0 { "n" } else { "p" };
        return if anti { format!("{s}\u{304}") } else { s.to_string() };
    }
    if (a, z) == (4, 2) {
        return (if anti { "ᾱ" } else { "α" }).to_string();
    }
    let el = if (0..=20).contains(&z) { NAMES[z as usize].to_string() } else { format!("Z{z}") };
    format!("{}{}{}", if anti { "anti-" } else { "" }, sup(a), el)
}

/// nuclear.emit_width (MeV)
pub fn emit_width(q: f64, a: i64, z: i64, ax: i64, zx: i64) -> f64 {
    if q <= 0.0 {
        return 0.0;
    }
    let (ad, zd) = (a - ax, z - zx);
    let mx = if ax == 1 { if zx == 0 { M_N } else { M_P } } else { M_A };
    let md = ad as f64 * 931.5;
    let mu = mx * md / (mx + md);
    let r = 1.2 * (cpow(ad as f64, 1.0 / 3.0) + cpow(ax as f64, 1.0 / 3.0));
    let v = (2.0 * q / mu).sqrt();
    let nu = HBARC * v / (2.0 * r);
    if zx == 0 || zd <= 0 {
        return nu;
    }
    let b = (zx * zd) as f64 * E2 / q;
    if r >= b {
        return nu;
    }
    let x = r / b;
    let g = (2.0 * mu).sqrt() / HBARC * q.sqrt() * b * (x.sqrt().acos() - (x * (1.0 - x)).sqrt());
    nu * (-2.0 * g).exp()
}

/// nuclear.gamma_width: Weisskopf E1 (MeV)
pub fn gamma_width(e: f64, a: i64) -> f64 {
    0.068e-6 * cpow(a as f64, 2.0 / 3.0) * cpow(e, 3.0)
}

/// nuclear.channels: [(ax, zx, Q, width MeV)]
pub fn channels(a: i64, z: i64) -> Vec<(i64, i64, f64, f64)> {
    let mut out = Vec::new();
    let n = a - z;
    let Some(b) = binding(a, z) else {
        for (ax, zx) in [(1, 0), (1, 1)] {
            if (zx == 0 && n > 0 && n >= z) || (zx == 1 && z > 0 && z >= n) {
                out.push((ax, zx, Q_UNBOUND, emit_width(Q_UNBOUND, a, z, ax, zx)));
            }
        }
        return out;
    };
    for (ax, zx, bx) in [(1, 0, 0.0), (1, 1, 0.0), (4, 2, 28.2957)] {
        if a - ax < 1 || z - zx < 0 || a - z - (ax - zx) < 0 || (a, z) == (ax, zx) {
            continue;
        }
        if ax == 4 && a == 5 {
            continue;
        }
        let Some(bd) = binding(a - ax, z - zx) else { continue };
        let q = bd + bx - b;
        if q > 0.0 {
            out.push((ax, zx, q, emit_width(q, a, z, ax, zx)));
        }
    }
    out
}

/// Settings from the Sim's parameters.
pub struct NucParams {
    pub pi_rate: f64,
    pub m1_rate: f64,
    pub weak_exp: f64,
    pub r_pi: f64,
    pub g_pi: f64,
    pub bath: bool,
}

/// What happened: (kind, text, x, y, flash kind) to log and flash, and counts.
#[derive(Default)]
pub struct NucOut {
    pub marks: Vec<(&'static str, String, f64, f64, i64)>,
    pub alpha: i64,
    pub nuc_np: i64,
    pub nuc_gam: i64,
    pub nuc_bath: i64,
    pub nnbar_ann: i64,
}

struct Nuc<'a, 'b, 'c> {
    wd: &'a mut World<'b, 'c>,
    k: C,
    p: &'a NucParams,
    t: &'a Tables<'static>,
}

fn sq(x: f64) -> f64 {
    x * x
}

impl Nuc<'_, '_, '_> {
    fn c(&self, name: &str) -> f64 {
        self.wd.e.k.all.get(name)
    }

    fn dz(&self, d: f64) -> f64 {
        let dd = self.wd.e.d();
        if dd <= 0.0 { d * 0.0 } else { pymod(d + dd / 2.0, dd) - dd / 2.0 }
    }

    fn rel(&self, d: [f64; 3]) -> [f64; 3] {
        let (w, h) = (self.wd.e.w(), self.wd.e.h());
        [pymod(d[0] + w / 2.0, w) - w / 2.0, pymod(d[1] + h / 2.0, h) - h / 2.0, self.dz(d[2])]
    }

    /// NuclearDecays.rate
    fn rate(&self, width: f64, em: bool) -> f64 {
        if width <= 0.0 {
            return 0.0;
        }
        let x = self.p.weak_exp;
        let r = if em {
            self.p.m1_rate * cpow(width / self.c("M1_REF"), x)
        } else {
            self.p.pi_rate * cpow(width / G_DELTA, x)
        };
        r.min(self.p.pi_rate)
    }

    /// NuclearDecays.centers: (center, mean velocity) of each 3-quark group.
    fn centers(&self, nucs: &[[usize; 3]]) -> (Vec<[f64; 3]>, Vec<[f64; 3]>) {
        let s = &*self.wd.s;
        let (w, h) = (self.wd.e.w(), self.wd.e.h());
        let mut c = Vec::with_capacity(nucs.len());
        let mut u = Vec::with_capacity(nucs.len());
        for m in nucs {
            let (x0, y0, z0) = (s.x[m[0]], s.y[m[0]], s.z[m[0]]);
            let gx: Vec<f64> = m.iter().map(|&i| pymod(s.x[i] - x0 + w / 2.0, w) - w / 2.0).collect();
            let gy: Vec<f64> = m.iter().map(|&i| pymod(s.y[i] - y0 + h / 2.0, h) - h / 2.0).collect();
            let gz: Vec<f64> = m.iter().map(|&i| self.dz(s.z[i] - z0)).collect();
            c.push([x0 + np_sum(&gx) / 3.0, y0 + np_sum(&gy) / 3.0, z0 + np_sum(&gz) / 3.0]);
            let vx: Vec<f64> = m.iter().map(|&i| s.vx[i]).collect();
            let vy: Vec<f64> = m.iter().map(|&i| s.vy[i]).collect();
            let vz: Vec<f64> = m.iter().map(|&i| s.vz[i]).collect();
            u.push([np_sum(&vx) / 3.0, np_sum(&vy) / 3.0, np_sum(&vz) / 3.0]);
        }
        (c, u)
    }

    /// c[0] + mean(rel(c, c[0])) (axis-0 mean: rows added in order)
    fn cm_of(&self, c: &[[f64; 3]]) -> [f64; 3] {
        let mut acc = [0.0; 3];
        for (k, ck) in c.iter().enumerate() {
            let r = self.rel([ck[0] - c[0][0], ck[1] - c[0][1], ck[2] - c[0][2]]);
            for j in 0..3 {
                acc[j] = if k == 0 { r[j] } else { acc[j] + r[j] };
            }
        }
        let a = c.len() as f64;
        [c[0][0] + acc[0] / a, c[0][1] + acc[1] / a, c[0][2] + acc[2] / a]
    }

    /// NuclearDecays.rand_dir (numpy normals)
    fn rand_dir(&self, np: &mut NumbaRng) -> [f64; 3] {
        let d = self.wd.e.d();
        loop {
            let mut v = [np.normal(), np.normal(), np.normal()];
            if d <= 0.0 {
                v[2] = 0.0;
            }
            let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if n > 1e-6 {
                return [v[0] / n, v[1] / n, v[2] / n];
            }
        }
    }

    fn name(&self, idx: &[usize]) -> String {
        let s = &*self.wd.s;
        let m = [idx[0] as i64, idx[1] as i64, if idx.len() == 3 { idx[2] as i64 } else { -1 }];
        if self.wd.e.lk.species_id(m, s.a, s.fl, s.sp) < 0 {
            return "?".into();
        }
        let mut so = idx.to_vec();
        if idx.len() == 2 {
            so.sort_by_key(|&i| s.a[i]);
        }
        let qs: Vec<(i64, i64)> = so.iter().map(|&i| (s.fl[i], s.a[i])).collect();
        let sp: Vec<i64> = so.iter().map(|&i| s.sp[i]).collect();
        self.t.name_of(&qs, Some(&sp))
    }

    /// Sim.nucleon_energy: (U, Krel) in E0
    fn nucleon_energy(&self, nucs: &[[usize; 3]]) -> (f64, f64) {
        let e = self.wd.e;
        let s = &*self.wd.s;
        let k = &self.k;
        let a = nucs.len();
        let (c, u) = self.centers(nucs);
        let iso: Vec<i64> = nucs.iter().map(|m| e.lk.species_id([m[0] as i64, m[1] as i64, m[2] as i64], s.a, s.fl, s.sp) as i64).collect();
        let spn: Vec<i64> = nucs.iter().map(|m| s.sp[m[0]] + s.sp[m[1]] + s.sp[m[2]]).collect();
        let bar_q = e.k.table("BAR_Q");
        let bar_nl = e.k.table("BAR_NL");
        let (lam, lam2) = (self.c("LAM_PI"), self.c("LAM_2PI"));
        let w_ms = self.c("W_MS");
        let (rpi, gpi) = (self.p.r_pi, self.p.g_pi);
        let (aem, r_ch, m_nuc) = (self.c("AEM_HBARC"), self.c("R_CH"), self.c("M_NUC"));
        let (pauli_n, q_pn, p_pn) = (self.c("PAULI_N"), self.c("Q_PN"), self.c("P_PN"));
        let mut u_ = 0.0;
        let mut sa = vec![0.0; a];
        let mut dm = vec![vec![f64::INFINITY; a]; a];
        for i in 0..a {
            for j in i + 1..a {
                let r = self.rel([c[j][0] - c[i][0], c[j][1] - c[i][1], c[j][2] - c[i][2]]);
                let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                dm[i][j] = d;
                dm[j][i] = d;
                let (cpi, cso, c2) = bb_couplings(e, k, iso[i], iso[j], spn[i] * spn[j] > 0);
                let (va, vw) = if d >= rpi {
                    (0.0, 0.0)
                } else {
                    let (vs, _, vw, _) = sig_ome(k, d);
                    let yp = yuk_fold_w(w_ms, d, lam).0 - yuk_fold_w(w_ms, rpi, lam).0;
                    let v2 = if c2 != 0.0 { -c2 * self.c("G_2PI") * yuk_fold_w(w_ms, d, lam2).0 } else { 0.0 };
                    (-cpi * gpi * yp + cso * vs + v2, cso * vw)
                };
                sa[i] += 0.5 * va;
                sa[j] += 0.5 * va;
                u_ += vw;
                let qa = if iso[i] >= 0 { bar_q[iso[i] as usize] } else { 0.0 };
                let qb = if iso[j] >= 0 { bar_q[iso[j] as usize] } else { 0.0 };
                if qa != 0.0 && qb != 0.0 {
                    u_ += aem * qa * qb / (d * d + cpow(r_ch, 2.0)).sqrt();
                }
                if iso[i] == iso[j] && spn[i] * spn[j] > 0 {
                    let dp2 = cpow(m_nuc, 2.0) * (sq(u[j][0] - u[i][0]) + sq(u[j][1] - u[i][1]) + sq(u[j][2] - u[i][2]));
                    u_ += pauli_n * (-d * d / (2.0 * cpow(q_pn, 2.0)) - dp2 / (2.0 * cpow(p_pn, 2.0))).exp();
                }
            }
        }
        u_ += np_sum(&sa);
        let (r_rho, a_rho, rho0, c3) = (self.c("R_RHO"), self.c("A_RHO"), self.c("RHO0_N"), self.c("C3_N"));
        let isn: Vec<f64> = iso.iter().map(|&s_| if bar_nl[if s_ < 0 { bar_nl.len() - 1 } else { s_ as usize }] == 1.0 { 1.0 } else { 0.0 }).collect();
        let xs: Vec<f64> = (0..a)
            .map(|i| {
                let row: Vec<f64> = (0..a).map(|j| 1.0 / (1.0 + ((dm[i][j] - r_rho) / a_rho).exp()) * isn[i] * isn[j]).collect();
                (np_sum(&row) - rho0).max(0.0)
            })
            .collect();
        let sat: Vec<f64> = xs.iter().map(|&x| x * x / (1.0 + x)).collect();
        u_ += c3 * np_sum(&sat);
        let czp = self.c("ZP_N") * cpow(self.c("HBAR"), 2.0) / 6.0;
        let a_zpn = self.c("A_ZPN");
        for i in 0..a {
            let r = dm[i].iter().copied().fold(f64::INFINITY, f64::min);
            if r < rpi {
                u_ += czp / (r * r + cpow(a_zpn, 2.0));
            }
        }
        let af = a as f64;
        let col = |j: usize| -> Vec<f64> { u.iter().map(|v| v[j]).collect() };
        let (vcx, vcy, vcz) = (np_sum(&col(0)) / af, np_sum(&col(1)) / af, np_sum(&col(2)) / af);
        let kk: Vec<f64> = u.iter().map(|v| sq(v[0] - vcx) + sq(v[1] - vcy) + sq(v[2] - vcz)).collect();
        (u_, 0.5 * m_nuc * np_sum(&kk))
    }

    fn mark(&self, out: &mut NucOut, kind: &'static str, text: String, xy: [f64; 3], fx: &str) {
        out.marks.push((kind, text, xy[0], xy[1], self.c(fx) as i64));
    }

    /// Kinetic energy (E0, hadron inertia) of the groups.
    fn kin(&self, groups: &[[usize; 3]]) -> f64 {
        let s = &*self.wd.s;
        let kd = GKind { hg: &*s.hg, a: &*s.a, fl: &*s.fl, sp: &*s.sp };
        groups.iter().map(|g| motion_state(self.wd.e.lk, g, s.vx, s.vy, s.vz, &kd).0).sum()
    }

    /// Collider.group_energy (MeV)
    fn group_energy(&self, groups: &[Vec<usize>]) -> f64 {
        let s = &*self.wd.s;
        let kd = GKind { hg: &*s.hg, a: &*s.a, fl: &*s.fl, sp: &*s.sp };
        let mut e = 0.0;
        for g in groups {
            let m = [g[0] as i64, g[1] as i64, if g.len() == 3 { g[2] as i64 } else { -1 }];
            e += hadron_energy(self.wd.e, s, m);
            e += motion_state(self.wd.e.lk, g, s.vx, s.vy, s.vz, &kd).0;
        }
        e * E0_MEV
    }

    /// NuclearDecays.rearrange
    fn rearrange(&mut self, nb: &mut NumbaRng, out: &mut NucOut, qs: [usize; 3], aqs: [usize; 3]) -> bool {
        let d = self.wd.e.d();
        let name = format!("{} {}", self.name(&qs), self.name(&aqs));
        let e0 = self.group_energy(&[qs.to_vec(), aqs.to_vec()]);
        let all: Vec<usize> = qs.iter().chain(&aqs).copied().collect();
        let old_hg: Vec<i64> = all.iter().map(|&i| self.wd.s.hg[i]).collect();
        let sv: Vec<[f64; 3]> = all.iter().map(|&i| [self.wd.s.vx[i], self.wd.s.vy[i], self.wd.s.vz[i]]).collect();
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for &q in &qs {
            let m = aqs.iter().copied().find(|&a| self.wd.s.c[a] == self.wd.s.c[q] && !pairs.iter().any(|p| p.1 == a));
            match m {
                Some(a) => pairs.push((q, a)),
                None => return false,
            }
        }
        for &(q, a) in &pairs {
            self.wd.bind(&[q, a]);
        }
        let mut ok = false;
        let pg: Vec<Vec<usize>> = pairs.iter().map(|&(q, a)| vec![q, a]).collect();
        for _ in 0..6 {
            let de = e0 - self.group_energy(&pg);
            if de.abs() < 0.01 {
                ok = true;
                break;
            }
            let s = &mut *self.wd.s;
            if !give_energy(nb, &all, s.vx, s.vy, s.vz, de / E0_MEV, d) {
                break;
            }
        }
        if !ok {
            for (t, &i) in all.iter().enumerate() {
                self.wd.s.hg[i] = old_hg[t];
                self.wd.s.vx[i] = sv[t][0];
                self.wd.s.vy[i] = sv[t][1];
                self.wd.s.vz[i] = sv[t][2];
            }
            return false;
        }
        out.nnbar_ann += 1;
        let prods: Vec<String> = pairs.iter().map(|&(q, a)| self.name(&[q, a])).collect();
        let (c, _) = self.centers(&[qs, aqs]);
        self.mark(out, "strong", format!("{name} → {} (annihilation)", prods.join(" ")), c[0], "FX_PI_EMIT");
        true
    }

    /// NuclearDecays.annihilate
    fn annihilate(&mut self, np: &mut NumbaRng, nb: &mut NumbaRng, out: &mut NucOut, dt: f64) {
        let (hm, hk) = hadron_list(self.wd.e, self.wd.s);
        if hm.len() < 2 {
            return;
        }
        let as3 = |m: [i64; 3]| [m[0] as usize, m[1] as usize, m[2] as usize];
        let bar: Vec<[usize; 3]> = (0..hm.len()).filter(|&h| (100..200).contains(&hk[h])).map(|h| as3(hm[h])).collect();
        let abar: Vec<[usize; 3]> = (0..hm.len()).filter(|&h| hk[h] >= 200).map(|h| as3(hm[h])).collect();
        if bar.is_empty() || abar.is_empty() {
            return;
        }
        let (cb, _) = self.centers(&bar);
        let (ca, _) = self.centers(&abar);
        let mut used_b = vec![false; bar.len()];
        let mut used_a = vec![false; abar.len()];
        for i in 0..bar.len() {
            for j in 0..abar.len() {
                let r = self.rel([cb[i][0] - ca[j][0], cb[i][1] - ca[j][1], cb[i][2] - ca[j][2]]);
                let d = np_sum(&[r[0] * r[0], r[1] * r[1], r[2] * r[2]]).sqrt();
                if d >= 3.0 * R_ANN || used_b[i] || used_a[j] {
                    continue;
                }
                let w = W_ANN * (-sq(d / R_ANN)).exp();
                if np.random() < self.rate(2.0 * w, false) * dt && self.rearrange(nb, out, bar[i], abar[j]) {
                    used_b[i] = true;
                    used_a[j] = true;
                }
            }
        }
    }

    /// NuclearDecays.nuclei: (protons, neutrons, anti) of every nucleus
    fn nuclei(&self) -> Vec<(Vec<[usize; 3]>, Vec<[usize; 3]>, bool)> {
        let (hm, hk) = hadron_list(self.wd.e, self.wd.s);
        let mut out = Vec::new();
        if hm.len() < 2 {
            return out;
        }
        for kb in [100i64, 200] {
            let sel: Vec<usize> = (0..hm.len()).filter(|&h| hk[h] == kb + SB_P || hk[h] == kb + SB_N).collect();
            if sel.len() < 2 {
                continue;
            }
            let mm: Vec<[usize; 3]> = sel.iter().map(|&h| [hm[h][0] as usize, hm[h][1] as usize, hm[h][2] as usize]).collect();
            let (c, _) = self.centers(&mm);
            let n = sel.len();
            let mut comp = vec![-1i64; n];
            let mut g = 0i64;
            let mut stack = Vec::new();
            for k0 in 0..n {
                if comp[k0] >= 0 {
                    continue;
                }
                comp[k0] = g;
                stack.clear();
                stack.push(k0);
                while let Some(j) = stack.pop() {
                    for m in 0..n {
                        let r = self.rel([c[m][0] - c[j][0], c[m][1] - c[j][1], c[m][2] - c[j][2]]);
                        if r[0] * r[0] + r[1] * r[1] + r[2] * r[2] < R_NUC * R_NUC && comp[m] < 0 {
                            comp[m] = g;
                            stack.push(m);
                        }
                    }
                }
                g += 1;
            }
            for q in 0..g {
                let ks: Vec<usize> = (0..n).filter(|&k| comp[k] == q).collect();
                if ks.len() < 2 {
                    continue;
                }
                let prot = ks.iter().filter(|&&k| hk[sel[k]] == kb + SB_P).map(|&k| mm[k]).collect();
                let neut = ks.iter().filter(|&&k| hk[sel[k]] == kb + SB_N).map(|&k| mm[k]).collect();
                out.push((prot, neut, kb == 200));
            }
        }
        out
    }

    /// NuclearDecays.emit
    #[allow(clippy::too_many_arguments)]
    fn emit(&mut self, np: &mut NumbaRng, nb: &mut NumbaRng, out: &mut NucOut, prot: &[[usize; 3]], neut: &[[usize; 3]],
            anti: bool, ax: i64, zx: i64, q: f64) -> bool {
        let (w, h, d) = (self.wd.e.w(), self.wd.e.h(), self.wd.e.d());
        let nucs: Vec<[usize; 3]> = prot.iter().chain(neut).copied().collect();
        let (a, z) = (nucs.len(), prot.len());
        let (u0, k0) = self.nucleon_energy(&nucs);
        if u0 + k0 >= 0.0 {
            return false;
        }
        let (c, u) = self.centers(&nucs);
        let cm = self.cm_of(&c);
        let r: Vec<[f64; 3]> = c.iter().map(|ck| self.rel([ck[0] - cm[0], ck[1] - cm[1], ck[2] - cm[2]])).collect();
        let e = self.rand_dir(np);
        let proj: Vec<f64> = r.iter().map(|v| -(v[0] * e[0] + v[1] * e[1] + v[2] * e[2])).collect();
        let mut order = Vec::new();
        argsort_numba(&proj, &mut order);
        let mut pick = Vec::new();
        for (want, cnt) in [(true, zx as usize), (false, (ax - zx) as usize)] {
            let ks: Vec<usize> = order.iter().copied().filter(|&k| (k < z) == want).take(cnt).collect();
            if ks.len() < cnt {
                return false;
            }
            pick.extend(ks);
        }
        let rest: Vec<usize> = (0..a).filter(|k| !pick.contains(k)).collect();
        let gq: Vec<usize> = pick.iter().flat_map(|&k| nucs[k]).collect();
        let rq: Vec<usize> = rest.iter().flat_map(|&k| nucs[k]).collect();
        let allq: Vec<usize> = gq.iter().chain(&rq).copied().collect();
        let s = &*self.wd.s;
        let saved: Vec<[f64; 6]> = allq.iter().map(|&i| [s.x[i], s.y[i], s.z[i], s.vx[i], s.vy[i], s.vz[i]]).collect();
        let dist = |me: &Self, sh: f64, k: usize, j: usize| -> f64 {
            let g = [c[k][0] + e[0] * sh, c[k][1] + e[1] * sh, c[k][2] + e[2] * sh];
            let rr = me.rel([g[0] - c[j][0], g[1] - c[j][1], g[2] - c[j][2]]);
            np_sum(&[rr[0] * rr[0], rr[1] * rr[1], rr[2] * rr[2]]).sqrt()
        };
        let rmin = self.p.r_pi + 4.0;
        let mut shift = 0.0;
        for _ in 0..60 {
            let mn = pick.iter().flat_map(|&k| rest.iter().map(move |&j| (k, j)))
                .map(|(k, j)| dist(self, shift, k, j)).fold(f64::INFINITY, f64::min);
            if mn >= rmin {
                break;
            }
            shift += 2.0;
        }
        let (aem, r_ch) = (self.c("AEM_HBARC"), self.c("R_CH"));
        let coul = |me: &Self, sh: f64| -> f64 {
            let mut terms = Vec::new();
            for &k in &pick {
                for &j in &rest {
                    let dd = dist(me, sh, k, j);
                    let qq = ((k < z) as i64 * (j < z) as i64) as f64;
                    terms.push(aem * qq / (dd * dd + cpow(r_ch, 2.0)).sqrt());
                }
            }
            np_sum(&terms) * E0_MEV
        };
        for _ in 0..40 {
            if q - coul(self, shift) > 0.2 * q || shift > 0.25 * w.min(h) {
                break;
            }
            shift += 10.0;
        }
        let tk = (q - coul(self, shift)).max(0.0);
        for &i in &gq {
            let s = &mut *self.wd.s;
            s.x[i] = pymod(s.x[i] + e[0] * shift, w);
            s.y[i] = pymod(s.y[i] + e[1] * shift, h);
            if d > 0.0 {
                s.z[i] = pymod(s.z[i] + e[2] * shift, d);
            }
        }
        let m_nuc = self.c("M_NUC");
        let (mg, mr) = (m_nuc * pick.len() as f64, m_nuc * rest.len() as f64);
        let mean_u = |ks: &[usize]| {
            let mut acc = [0.0; 3];
            for (t, &k) in ks.iter().enumerate() {
                for j in 0..3 {
                    acc[j] = if t == 0 { u[k][j] } else { acc[j] + u[k][j] };
                }
            }
            let n = ks.len() as f64;
            [acc[0] / n, acc[1] / n, acc[2] / n]
        };
        let (vg, vr) = (mean_u(&pick), mean_u(&rest));
        let vcm: Vec<f64> = (0..3).map(|j| (mg * vg[j] + mr * vr[j]) / (mg + mr)).collect();
        let mu = mg * mr / (mg + mr);
        let vrel = (2.0 * tk / E0_MEV / mu).sqrt();
        let mut dg: Vec<f64> = (0..3).map(|j| vcm[j] + e[j] * vrel * mr / (mg + mr) - vg[j]).collect();
        let mut dr: Vec<f64> = (0..3).map(|j| vcm[j] - e[j] * vrel * mg / (mg + mr) - vr[j]).collect();
        if d <= 0.0 {
            dg[2] = 0.0;
            dr[2] = 0.0;
        }
        {
            let s = &mut *self.wd.s;
            for &i in &gq {
                s.vx[i] += dg[0];
                s.vy[i] += dg[1];
                s.vz[i] += dg[2];
            }
            for &i in &rq {
                s.vx[i] += dr[0];
                s.vy[i] += dr[1];
                s.vz[i] += dr[2];
            }
        }
        let pn: Vec<[usize; 3]> = pick.iter().map(|&k| nucs[k]).collect();
        let rn: Vec<[usize; 3]> = rest.iter().map(|&k| nucs[k]).collect();
        let (ug, kg) = if pn.len() > 1 { self.nucleon_energy(&pn) } else { (0.0, 0.0) };
        let (ur, kr) = if rn.len() > 1 { self.nucleon_energy(&rn) } else { (0.0, 0.0) };
        let after = ug + kg + ur + kr + (coul(self, shift) + tk) / E0_MEV;
        let extra = (u0 + k0) - after;
        let mut ok = false;
        for grp in [&rq, &gq] {
            if grp.len() >= 6 {
                let s = &mut *self.wd.s;
                if give_energy(nb, grp, s.vx, s.vy, s.vz, extra, d) {
                    ok = true;
                    break;
                }
            }
        }
        if !ok && self.p.bath {
            ok = true;
            out.nuc_bath += 1;
        }
        if !ok {
            let s = &mut *self.wd.s;
            for (t, &i) in allq.iter().enumerate() {
                let v = saved[t];
                s.x[i] = v[0];
                s.y[i] = v[1];
                s.z[i] = v[2];
                s.vx[i] = v[3];
                s.vy[i] = v[4];
                s.vz[i] = v[5];
            }
            return false;
        }
        let (da, dz) = (a as i64 - ax, z as i64 - zx);
        let text = format!("{} → {} {} (Q = {:.2} MeV{}", nuc_name(a as i64, z as i64, anti), nuc_name(da, dz, anti),
                           nuc_name(ax, zx, anti), q, if zx != 0 { ", tunneling)" } else { ")" });
        if ax == 4 {
            out.alpha += 1;
        } else {
            out.nuc_np += 1;
        }
        self.mark(out, "strong", text, cm, "FX_PI_EMIT");
        true
    }

    /// NuclearDecays.radiate
    #[allow(clippy::too_many_arguments)]
    fn radiate(&mut self, np: &mut NumbaRng, nb: &mut NumbaRng, out: &mut NucOut, prot: &[[usize; 3]], neut: &[[usize; 3]],
               anti: bool, cap: f64) -> bool {
        let d = self.wd.e.d();
        let nucs: Vec<[usize; 3]> = prot.iter().chain(neut).copied().collect();
        let (a, z) = (nucs.len() as i64, prot.len() as i64);
        let (u0, k0) = self.nucleon_energy(&nucs);
        if u0 + k0 >= 0.0 {
            return false;
        }
        let mut ex = 2.0 * k0 * E0_MEV;
        let dof = if d > 0.0 { 3.0 } else { 2.0 };
        let t_int = k0 * E0_MEV / (0.5 * dof * (a - 1).max(1) as f64);
        ex = ex.min(a as f64 / 8.0 * t_int * t_int);
        if ex < GAM_MIN {
            return false;
        }
        let eg = ex * (0.4 + 0.6 * np.random());
        if np.random() >= self.rate(gamma_width(eg, a), true) / cap {
            return false;
        }
        let qa: Vec<usize> = nucs.iter().flat_map(|m| m.iter().copied()).collect();
        let e = self.rand_dir(np);
        let kin0 = self.kin(&nucs);
        let sv: Vec<[f64; 3]> = qa.iter().map(|&i| [self.wd.s.vx[i], self.wd.s.vy[i], self.wd.s.vz[i]]).collect();
        let pq = eg / P0_MEV;
        let m_nuc = self.c("M_NUC");
        let dv: Vec<f64> = e.iter().map(|&x| -x * pq / (m_nuc * a as f64)).collect();
        {
            let s = &mut *self.wd.s;
            for &i in &qa {
                s.vx[i] += dv[0];
                s.vy[i] += dv[1];
                if d > 0.0 {
                    s.vz[i] += dv[2];
                }
            }
        }
        let dk = self.kin(&nucs) - kin0;
        let ok = {
            let s = &mut *self.wd.s;
            give_energy(nb, &qa, s.vx, s.vy, s.vz, -eg / E0_MEV - dk, d)
        };
        if !ok {
            let s = &mut *self.wd.s;
            for (t, &i) in qa.iter().enumerate() {
                s.vx[i] = sv[t][0];
                s.vy[i] = sv[t][1];
                s.vz[i] = sv[t][2];
            }
            return false;
        }
        let (c, _) = self.centers(&nucs);
        let cm = self.cm_of(&c);
        self.wd.add_photon(cm[0] + 6.0 * e[0], cm[1] + 6.0 * e[1], pq * e[0], pq * e[1], cm[2] + 6.0 * e[2], pq * e[2]);
        out.nuc_gam += 1;
        let nm = nuc_name(a, z, anti);
        self.mark(out, "em", format!("{nm}* → {nm} γ ({eg:.1} MeV)"), cm, "FX_GAM_EMIT");
        true
    }
}

/// NuclearDecays.step
pub fn nuclear_step(wd: &mut World, t: &Tables<'static>, p: &NucParams, np: &mut NumbaRng, nb: &mut NumbaRng, dt: f64)
                    -> NucOut {
    let mut out = NucOut::default();
    let cap = p.pi_rate;
    if cap <= 0.0 {
        return out;
    }
    let k = C::new(wd.e);
    let mut nu = Nuc { wd, k, p, t };
    nu.annihilate(np, nb, &mut out, dt);
    for (prot, neut, anti) in nu.nuclei() {
        let (z, a) = (prot.len() as i64, (prot.len() + neut.len()) as i64);
        let chs: Vec<(i64, i64, f64, f64)> =
            channels(a, z).into_iter().map(|(ax, zx, q, w)| (ax, zx, q, nu.rate(w, false))).collect();
        let rtot = py_sum(chs.iter().map(|c| c.3));
        if rtot > 0.0 && np.random() < rtot * dt {
            let w: Vec<f64> = chs.iter().map(|c| c.3).collect();
            let v = np.random() * np_sum(&w);
            let mut acc = 0.0;
            let mut kk = chs.len() - 1;
            for (j, x) in w.iter().enumerate() {
                acc += x;
                if acc >= v {
                    kk = j;
                    break;
                }
            }
            let (ax, zx, q, _) = chs[kk];
            if nu.emit(np, nb, &mut out, &prot, &neut, anti, ax, zx, q) {
                continue;
            }
        }
        if np.random() < cap * dt {
            nu.radiate(np, nb, &mut out, &prot, &neut, anti, cap);
        }
    }
    out
}

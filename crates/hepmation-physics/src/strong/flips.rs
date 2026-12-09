//! hadron_kernel sections A-C (kernels._hadron_ac): dissolve hadrons that are
//! no longer color singlets, string flips between neighboring hadrons (heat
//! bath on their rest energies, energy and momentum kept), and formation of
//! new hadrons from unassigned quarks, closest first.

use super::energy::{ground_sep, hadron_energy, local_energy, relax_pair};
use super::env::{Env, St};
use super::kinematics::{avail_energy, motion_state, set_motion, Kind};
use super::numba_rng::NumbaRng;
use crate::cells::Cells;
use crate::pymath::{modz, pymod, wrap, wrapz};
use crate::sort::argsort_numba;

const PERM3: [[i64; 3]; 6] = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];

/// Result of sections A-C.
pub struct Groups {
    /// members of each hadron (-1 for none), capacity n / 2 + 2 rows
    pub hm: Vec<[i64; 3]>,
    pub nh: usize,
    pub nflip: usize,
    pub nform: usize,
}

fn kind<'a>(s: &'a St) -> Kind<'a> {
    Kind { hg: s.hg, a: s.a, fl: s.fl, sp: s.sp }
}

/// kernels._holds_kink
fn holds_kink(e: &Env, h: usize, hm: &[[i64; 3]]) -> bool {
    if e.nbonds() == 0 {
        return false;
    }
    (0..3).any(|t| hm[h][t] >= 0 && e.bond_of(hm[h][t]) >= 0)
}

/// kernels._flying_apart
#[allow(clippy::too_many_arguments)]
fn flying_apart(e: &Env, s: &St, h: usize, h2: usize, hm: &[[i64; 3]], dx: f64, dy: f64, dz: f64) -> bool {
    let (mut u1, mut u2) = ([0.0f64; 3], [0.0f64; 3]);
    let (mut k1, mut k2) = (0.0f64, 0.0f64);
    for t in 0..3 {
        let m = hm[h][t];
        if m >= 0 {
            let m = m as usize;
            u1[0] += s.vx[m];
            u1[1] += s.vy[m];
            u1[2] += s.vz[m];
            k1 += 1.0;
        }
        let m = hm[h2][t];
        if m >= 0 {
            let m = m as usize;
            u2[0] += s.vx[m];
            u2[1] += s.vy[m];
            u2[2] += s.vz[m];
            k2 += 1.0;
        }
    }
    let c2 = e.k.c_light * e.k.c_light;
    for c in 0..3 {
        u1[c] /= k1;
    }
    for c in 0..3 {
        u2[c] /= k2;
    }
    let g1 = (1.0 + (u1[0] * u1[0] + u1[1] * u1[1] + u1[2] * u1[2]) / c2).sqrt();
    let g2 = (1.0 + (u2[0] * u2[0] + u2[1] * u2[1] + u2[2] * u2[2]) / c2).sqrt();
    if dx * (u2[0] / g2 - u1[0] / g1) + dy * (u2[1] / g2 - u1[1] / g1) + dz * (u2[2] / g2 - u1[2] / g1) <= 0.0 {
        return false;
    }
    let grel = g1 * g2 - (u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2]) / c2;
    let b = e.k.beta_flip;
    grel * grel * (1.0 - b * b) > 1.0
}

/// kernels._recolor: make a regrouped hadron a color singlet again.
fn recolor(s: &mut St, m: [i64; 3]) {
    let (m0, m1) = (m[0] as usize, m[1] as usize);
    if m[2] < 0 {
        if s.c[m0] != s.c[m1] {
            if s.a[m0] != 0 {
                s.c[m0] = s.c[m1];
            } else {
                s.c[m1] = s.c[m0];
            }
        }
        return;
    }
    let m2 = m[2] as usize;
    if s.c[m0] != s.c[m1] && s.c[m0] != s.c[m2] && s.c[m1] != s.c[m2] {
        return;
    }
    let (mut best, mut bp) = (-1i64, 0usize);
    for p in 0..6 {
        let sc = (s.c[m0] == PERM3[p][0]) as i64 + (s.c[m1] == PERM3[p][1]) as i64 + (s.c[m2] == PERM3[p][2]) as i64;
        if sc > best {
            best = sc;
            bp = p;
        }
    }
    s.c[m0] = PERM3[bp][0];
    s.c[m1] = PERM3[bp][1];
    s.c[m2] = PERM3[bp][2];
}

/// kernels._try_flip: heat-bath regrouping of hadrons ha, hb. Returns the
/// number of hadrons after the move (0: unchanged).
#[allow(clippy::too_many_arguments)]
fn try_flip(e: &Env, s: &mut St, rng: &mut NumbaRng, ha: usize, hb: usize, hm: &mut [[i64; 3]], nh: usize, hc: &mut i64, t_bath: f64, n: usize) -> usize {
    let (w, h, d) = (e.w(), e.h(), e.d());
    let mut pp = [0i64; 6];
    let mut og = vec![[[-1i64; 3]; 3]; 128];
    let mut ng = [0usize; 128];
    let mut osp = vec![[0i64; 6]; 128];
    let mut spin_free = false;
    let mut no: usize;
    let ma = if hm[ha][2] >= 0 { 3 } else { 2 };
    let mb = if hm[hb][2] >= 0 { 3 } else { 2 };
    if ma == 2 && mb == 2 {
        pp[0] = hm[ha][0];
        pp[1] = hm[ha][1];
        pp[2] = hm[hb][0];
        pp[3] = hm[hb][1];
        let r: i64 = if s.a[pp[0] as usize] == s.a[pp[2] as usize] { 3 } else { 2 };
        og[0][0][0] = 0;
        og[0][0][1] = 1;
        og[0][1][0] = 2;
        og[0][1][1] = 3;
        og[1][0][0] = 0;
        og[1][0][1] = r;
        og[1][1][0] = 1;
        og[1][1][1] = 5 - r;
        ng[0] = 2;
        ng[1] = 2;
        no = 2;
        spin_free = true;
    } else if ma + mb == 5 {
        let hbar = if ma == 3 { ha } else { hb };
        let hmz = if ma == 3 { hb } else { ha };
        pp[0] = hm[hbar][0];
        pp[1] = hm[hbar][1];
        pp[2] = hm[hbar][2];
        let (q0, q1) = (hm[hmz][0], hm[hmz][1]);
        if s.a[q0 as usize] == s.a[pp[0] as usize] {
            pp[3] = q0;
            pp[4] = q1;
        } else {
            pp[3] = q1;
            pp[4] = q0;
        }
        og[0][0] = [0, 1, 2];
        og[0][1][0] = 3;
        og[0][1][1] = 4;
        ng[0] = 2;
        for k in 0..3 {
            let o = k + 1;
            for t in 0..3 {
                og[o][0][t] = if t == k { 3 } else { t as i64 };
            }
            og[o][1][0] = k as i64;
            og[o][1][1] = 4;
            ng[o] = 2;
        }
        no = 4;
    } else {
        for t in 0..3 {
            pp[t] = hm[ha][t];
            pp[3 + t] = hm[hb][t];
        }
        og[0][0] = [0, 1, 2];
        og[0][1] = [3, 4, 5];
        ng[0] = 2;
        no = 1;
        if s.a[pp[0] as usize] == s.a[pp[3] as usize] {
            for j in 1..5i64 {
                for k in (j + 1)..6 {
                    if j == 1 && k == 2 {
                        continue;
                    }
                    og[no][0] = [0, j, k];
                    let mut ww = 0;
                    for t in 1..6 {
                        if t != j && t != k {
                            og[no][1][ww] = t;
                            ww += 1;
                        }
                    }
                    ng[no] = 2;
                    no += 1;
                }
            }
        } else {
            for p in 0..6 {
                for t in 0..3 {
                    og[no][t][0] = t as i64;
                    og[no][t][1] = 3 + PERM3[p][t];
                }
                ng[no] = 3;
                no += 1;
            }
            spin_free = true;
        }
    }
    let npart = ma + mb;
    let pu = |t: usize| pp[t] as usize;
    for o in 0..no {
        for t in 0..npart {
            osp[o][t] = s.sp[pu(t)];
        }
    }
    if spin_free {
        let nb = no;
        let mut ssum = 0;
        for t in 0..npart {
            ssum += s.sp[pu(t)];
        }
        for o in 1..nb {
            let mut first = true;
            for mask in 0..(1usize << npart) {
                let mut tot = 0;
                for t in 0..npart {
                    tot += if (mask >> t) & 1 != 0 { 1 } else { -1 };
                }
                if tot != ssum {
                    continue;
                }
                let oo;
                if first {
                    oo = o;
                    first = false;
                } else {
                    if no >= 128 {
                        break;
                    }
                    oo = no;
                    no += 1;
                    ng[oo] = ng[o];
                    og[oo] = og[o];
                }
                for t in 0..npart {
                    osp[oo][t] = if (mask >> t) & 1 != 0 { 1 } else { -1 };
                }
            }
        }
    }
    let mut relax = false;
    if ma == 2 && mb == 2 && no > 1 {
        let ax = s.x[pu(0)] + 0.5 * wrap(s.x[pu(1)] - s.x[pu(0)], w);
        let ay = s.y[pu(0)] + 0.5 * wrap(s.y[pu(1)] - s.y[pu(0)], h);
        let az = s.z[pu(0)] + 0.5 * wrapz(s.z[pu(1)] - s.z[pu(0)], d);
        let bx = s.x[pu(2)] + 0.5 * wrap(s.x[pu(3)] - s.x[pu(2)], w);
        let by = s.y[pu(2)] + 0.5 * wrap(s.y[pu(3)] - s.y[pu(2)], h);
        let bz = s.z[pu(2)] + 0.5 * wrapz(s.z[pu(3)] - s.z[pu(2)], d);
        let ddx = wrap(bx - ax, w);
        let ddy = wrap(by - ay, h);
        let ddz = wrapz(bz - az, d);
        let gsep = ground_sep(e, e.p(e.k.sigmas), e.ac(), e.zp());
        relax = ddx * ddx + ddy * ddy + ddz * ddz < gsep * gsep;
    }
    let mut movd = vec![false; no];
    let sid = |s: &St, i: i64, j: i64| e.lk.species_id([i, j, -1], s.a, s.fl, s.sp);
    let s00 = sid(s, pp[0], pp[1]);
    let s01 = sid(s, pp[2], pp[3]);
    let mut spos = [[0.0f64; 3]; 6];
    for t in 0..npart {
        spos[t] = [s.x[pu(t)], s.y[pu(t)], s.z[pu(t)]];
    }
    let mut en = vec![0.0f64; no];
    let gp = |o: usize, g: usize, t: usize, og: &Vec<[[i64; 3]; 3]>| -> i64 {
        let k = og[o][g][t];
        if k >= 0 { pp[k as usize] } else { -1 }
    };
    for o in 0..no {
        for t in 0..npart {
            s.sp[pu(t)] = osp[o][t];
        }
        if relax && o > 0 {
            let s10 = sid(s, gp(o, 0, 0, &og), gp(o, 0, 1, &og));
            let s11 = sid(s, gp(o, 1, 0, &og), gp(o, 1, 1, &og));
            if !((s10 == s00 && s11 == s01) || (s10 == s01 && s11 == s00)) {
                movd[o] = true;
                for g in 0..2 {
                    let (j0, j1) = (gp(o, g, 0, &og), gp(o, g, 1, &og));
                    let gs = e.p(e.k.pgs_m + sid(s, j0, j1) as usize);
                    relax_pair(e, s, j0 as usize, j1 as usize, gs);
                }
            }
        }
        let mut eo = 0.0;
        for g in 0..ng[o] {
            eo += hadron_energy(e, s, [gp(o, g, 0, &og), gp(o, g, 1, &og), gp(o, g, 2, &og)]);
        }
        en[o] = eo;
        if movd[o] {
            for t in 0..npart {
                s.x[pu(t)] = spos[t][0];
                s.y[pu(t)] = spos[t][1];
                s.z[pu(t)] = spos[t][2];
            }
        }
    }
    for t in 0..npart {
        s.sp[pu(t)] = osp[0][t];
    }
    let idx: Vec<usize> = (0..npart).map(pu).collect();
    let kav = avail_energy(&idx, s.vx, s.vy, s.vz);
    let mut emin = 1e18;
    for o in 0..no {
        if en[o] - en[0] <= kav && en[o] < emin {
            emin = en[o];
        }
    }
    let mut wgt = vec![0.0f64; no];
    let mut tot = 0.0;
    for o in 0..no {
        if en[o] - en[0] <= kav {
            wgt[o] = (-(en[o] - emin) / t_bath).exp();
            tot += wgt[o];
        }
    }
    let mut r = rng.random() * tot;
    let mut ch = 0;
    for o in 0..no {
        r -= wgt[o];
        if wgt[o] > 0.0 && r < 0.0 {
            ch = o;
            break;
        }
    }
    if ch == 0 {
        return 0;
    }
    let e_before = local_energy(e, s, &idx, n);
    let (ek0, px0, py0, pz0) = motion_state(e.lk, &idx, s.vx, s.vy, s.vz, &kind(s));
    let sv: Vec<[f64; 3]> = idx.iter().map(|&i| [s.vx[i], s.vy[i], s.vz[i]]).collect();
    let oc: Vec<i64> = idx.iter().map(|&i| s.c[i]).collect();
    let oh: Vec<i64> = idx.iter().map(|&i| s.hg[i]).collect();
    let rows = [ha, hb, nh];
    let orow = [hm[rows[0]], hm[rows[1]], hm[rows[2]]];
    let hc0 = *hc;
    for t in 0..npart {
        s.sp[pu(t)] = osp[ch][t];
    }
    if movd[ch] {
        for g in 0..2 {
            let (j0, j1) = (gp(ch, g, 0, &og), gp(ch, g, 1, &og));
            let gs = e.p(e.k.pgs_m + sid(s, j0, j1) as usize);
            relax_pair(e, s, j0 as usize, j1 as usize, gs);
        }
    }
    for g in 0..ng[ch] {
        let row = rows[g];
        let hid = *hc;
        *hc += 1;
        for t in 0..3 {
            let k = og[ch][g][t];
            hm[row][t] = if k >= 0 { pp[k as usize] } else { -1 };
            if k >= 0 {
                s.hg[pp[k as usize] as usize] = hid;
            }
        }
        recolor(s, hm[row]);
    }
    let e_after = local_energy(e, s, &idx, n);
    let ok = {
        let kd = Kind { hg: &*s.hg, a: &*s.a, fl: &*s.fl, sp: &*s.sp };
        set_motion(e.lk, &idx, ek0 + e_before - e_after, px0, py0, pz0, &mut *s.vx, &mut *s.vy, &mut *s.vz, &kd)
    };
    if !ok {
        for t in 0..npart {
            s.vx[idx[t]] = sv[t][0];
            s.vy[idx[t]] = sv[t][1];
            s.vz[idx[t]] = sv[t][2];
        }
        for t in 0..npart {
            let i = idx[t];
            s.c[i] = oc[t];
            s.hg[i] = oh[t];
            s.sp[i] = osp[0][t];
            s.x[i] = spos[t][0];
            s.y[i] = spos[t][1];
            s.z[i] = spos[t][2];
        }
        for g in 0..3 {
            hm[rows[g]] = orow[g];
        }
        *hc = hc0;
        return 0;
    }
    ng[ch]
}

/// kernels._hadron_ac (sections A-C) on the first n particles.
pub fn hadron_ac(e: &Env, s: &mut St, rng: &mut NumbaRng, hc: &mut i64, dt: f64) -> Groups {
    let n = s.n;
    let (w, h, d) = (e.w(), e.h(), e.d());
    let t_bath = e.p(e.k.temp).max(1e-3);
    let mut hm = vec![[-1i64; 3]; n / 2 + 2];
    let mut g = Groups { hm: Vec::new(), nh: 0, nflip: 0, nform: 0 };
    if n == 0 {
        g.hm = hm;
        return g;
    }
    // ---- A. validate ----
    let mut order = Vec::new();
    argsort_numba(&s.hg[..n], &mut order);
    let mut nh = 0usize;
    let mut q = 0;
    while q < n {
        let hh = s.hg[order[q]];
        let mut r = q + 1;
        while r < n && s.hg[order[r]] == hh {
            r += 1;
        }
        if hh >= 0 {
            let sz = r - q;
            let mut ok = false;
            if sz == 2 {
                let (i0, i1) = (order[q], order[q + 1]);
                ok = s.a[i0] != s.a[i1] && s.c[i0] == s.c[i1];
                if ok {
                    hm[nh][0] = i0 as i64;
                    hm[nh][1] = i1 as i64;
                }
            } else if sz == 3 {
                let (i0, i1, i2) = (order[q], order[q + 1], order[q + 2]);
                ok = s.a[i0] == s.a[i1] && s.a[i1] == s.a[i2] && s.c[i0] != s.c[i1] && s.c[i0] != s.c[i2] && s.c[i1] != s.c[i2];
                if ok {
                    hm[nh] = [i0 as i64, i1 as i64, i2 as i64];
                }
            }
            if ok {
                nh += 1;
            } else {
                for t in q..r {
                    s.hg[order[t]] = -1;
                }
            }
        }
        q = r;
    }
    // ---- B. string flips ----
    let mut nflip = 0;
    let p_flip = e.p(e.k.fliprate) * dt;
    if nh > 1 && p_flip > 0.0 {
        let (mut gx, mut gy, mut gz) = (vec![0.0; nh], vec![0.0; nh], vec![0.0; nh]);
        for hh in 0..nh {
            let m0 = hm[hh][0] as usize;
            let (mut sx, mut sy, mut sz) = (0.0, 0.0, 0.0);
            let mut cnt = 1.0;
            for t in 1..3 {
                let m = hm[hh][t];
                if m >= 0 {
                    let m = m as usize;
                    sx += wrap(s.x[m] - s.x[m0], w);
                    sy += wrap(s.y[m] - s.y[m0], h);
                    sz += wrapz(s.z[m] - s.z[m0], d);
                    cnt += 1.0;
                }
            }
            gx[hh] = pymod(s.x[m0] + sx / cnt, w);
            gy[hh] = pymod(s.y[m0] + sy / cnt, h);
            gz[hh] = modz(s.z[m0] + sz / cnt, d);
        }
        let mut cells = Cells::default();
        cells.build(&gx, &gy, w, h, e.k.r_flip);
        let mut busy = vec![false; n / 2 + 2];
        let nh0 = nh;
        let rf2 = e.k.r_flip * e.k.r_flip;
        let cl2 = e.k.c_light * e.k.c_light;
        for hh in 0..nh0 {
            if busy[hh] {
                continue;
            }
            // the 3x3 stencil, stopping when hh is taken
            let mut nbrs: Vec<usize> = Vec::new();
            cells.for_each_near(hh, |h2| nbrs.push(h2));
            // group by cell visit order is preserved in nbrs
            for &h2 in &nbrs {
                if busy[hh] {
                    break;
                }
                if h2 <= hh || busy[h2] {
                    continue;
                }
                let dx = wrap(gx[h2] - gx[hh], w);
                let dy = wrap(gy[h2] - gy[hh], h);
                let dz = wrapz(gz[h2] - gz[hh], d);
                if dx * dx + dy * dy + dz * dz > rf2 {
                    continue;
                }
                let (mut ux, mut uy, mut uz) = (0.0, 0.0, 0.0);
                let mut cq = 0.0f64;
                for hx in [hh, h2] {
                    for t in 0..3 {
                        let m = hm[hx][t];
                        if m >= 0 {
                            let m = m as usize;
                            ux += s.vx[m];
                            uy += s.vy[m];
                            uz += s.vz[m];
                            cq += 1.0;
                        }
                    }
                }
                let gpair = (1.0 + (ux * ux + uy * uy + uz * uz) / (cq * cq * cl2)).sqrt();
                if rng.random() >= p_flip / gpair {
                    continue;
                }
                if e.k.beta_flip < 1.0
                    && !holds_kink(e, hh, &hm)
                    && !holds_kink(e, h2, &hm)
                    && flying_apart(e, s, hh, h2, &hm, dx, dy, dz)
                {
                    continue;
                }
                let res = try_flip(e, s, rng, hh, h2, &mut hm, nh, hc, t_bath, n);
                if res > 0 {
                    nflip += 1;
                    busy[hh] = true;
                    busy[h2] = true;
                    if res == 3 {
                        busy[nh] = true;
                        nh += 1;
                    }
                    break;
                }
            }
        }
    }
    // ---- C. formation of new singlets from unassigned quarks ----
    let mut nform = 0;
    let u: Vec<usize> = (0..n).filter(|&i| s.hg[i] < 0).collect();
    let nfree = u.len();
    if nfree >= 2 {
        let ux: Vec<f64> = u.iter().map(|&i| s.x[i]).collect();
        let uy: Vec<f64> = u.iter().map(|&i| s.y[i]).collect();
        let mut cells = Cells::default();
        cells.build(&ux, &uy, w, h, e.k.r_form);
        const MAXNB: usize = 24;
        let cap = nfree * 16 + 16;
        let mut cc: Vec<f64> = Vec::new();
        let mut ci: Vec<[i64; 3]> = Vec::new();
        let rf2 = e.k.r_form * e.k.r_form;
        let mut nb = [0usize; MAXNB];
        let mut nbd = [0.0f64; MAXNB];
        for p in 0..nfree {
            let i = u[p];
            let mut m = 0;
            cells.for_each_near(p, |p2| {
                if p2 <= p || m >= MAXNB {
                    return;
                }
                let j = u[p2];
                let dx = wrap(s.x[j] - s.x[i], w);
                let dy = wrap(s.y[j] - s.y[i], h);
                let dz = wrapz(s.z[j] - s.z[i], d);
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < rf2 {
                    nb[m] = j;
                    nbd[m] = d2;
                    m += 1;
                }
            });
            for t in 0..m {
                let j = nb[t];
                if s.a[i] != s.a[j] && s.c[i] == s.c[j] && cc.len() < cap {
                    cc.push(nbd[t]);
                    ci.push([i as i64, j as i64, -1]);
                }
            }
            for t in 0..m {
                let j = nb[t];
                if s.a[j] != s.a[i] || s.c[j] == s.c[i] {
                    continue;
                }
                for t2 in (t + 1)..m {
                    let k = nb[t2];
                    if s.a[k] != s.a[i] || s.c[k] == s.c[i] || s.c[k] == s.c[j] {
                        continue;
                    }
                    let dx = wrap(s.x[k] - s.x[j], w);
                    let dy = wrap(s.y[k] - s.y[j], h);
                    let dz = wrapz(s.z[k] - s.z[j], d);
                    let d2 = dx * dx + dy * dy + dz * dz;
                    if d2 < rf2 && cc.len() < cap {
                        cc.push((nbd[t] + nbd[t2] + d2) / 3.0);
                        ci.push([i as i64, j as i64, k as i64]);
                    }
                }
            }
        }
        if !cc.is_empty() {
            let mut srt = Vec::new();
            argsort_numba(&cc, &mut srt);
            for &ee in &srt {
                let [i0, i1, i2] = ci[ee];
                if s.hg[i0 as usize] >= 0 || s.hg[i1 as usize] >= 0 || (i2 >= 0 && s.hg[i2 as usize] >= 0) {
                    continue;
                }
                let hid = *hc;
                *hc += 1;
                s.hg[i0 as usize] = hid;
                s.hg[i1 as usize] = hid;
                if i2 >= 0 {
                    s.hg[i2 as usize] = hid;
                }
                hm[nh] = [i0, i1, i2];
                nh += 1;
                nform += 1;
            }
        }
    }
    g.hm = hm;
    g.nh = nh;
    g.nflip = nflip;
    g.nform = nform;
    g
}

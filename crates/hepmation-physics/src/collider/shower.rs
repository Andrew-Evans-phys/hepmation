//! The parton shower (a color-dipole cascade, Ariadne style), quarkonium
//! three-gluon decays (Ore-Powell) and the cutting of showered strings and
//! gluon loops into pieces for the sim (collider.py).

use super::lund::two_meson_min;
use super::{add4, beta_of, cross, div4, dot3, mass, mul4, neg3, norm3, End, V4};
use crate::pymath::{cpow, py_sum};
use crate::strong::numba_rng::NumbaRng;
use crate::weak::exec::boost4;
use crate::weak::tables::{lowest, FL_D, FL_U};
use hepmation_core::species::Lookup;
use hepmation_core::units::MQ_MEV;
use std::f64::consts::PI;

pub const PT0: f64 = 0.5;
pub const LAMBDA5: f64 = 0.0877;
pub const SHOWER_MIN: f64 = 2.5 * PT0;

pub fn alpha_s(pt2: f64) -> f64 {
    12.0 * PI / (23.0 * (pt2.max(1.01 * cpow(LAMBDA5, 2.0)) / cpow(LAMBDA5, 2.0)).ln())
}

/// _frame: two unit vectors perpendicular to n (the second zero if flat).
pub fn frame(n: &[f64; 3], three_d: bool) -> ([f64; 3], [f64; 3]) {
    let mut e1 = if three_d {
        cross(n, if n[2].abs() < 0.9 { &[0.0, 0.0, 1.0] } else { &[1.0, 0.0, 0.0] })
    } else {
        [-n[1], n[0], 0.0]
    };
    let l = norm3(&e1);
    for v in e1.iter_mut() {
        *v /= l;
    }
    let e2 = if three_d { cross(n, &e1) } else { [0.0; 3] };
    (e1, e2)
}

fn r4(e: f64, v: [f64; 3]) -> V4 {
    [e, v[0], v[1], v[2]]
}

fn unit(v: &[f64]) -> [f64; 3] {
    let l = norm3(v).max(1e-12);
    [v[0] / l, v[1] / l, v[2] / l]
}

/// _emit
pub fn emit(np: &mut NumbaRng, pa: &V4, pb: &V4, pt: f64, y: f64, three_d: bool) -> Option<(V4, V4, V4)> {
    let p = add4(pa, pb);
    let s = p[0] * p[0] - dot3(&p[1..], &p[1..]);
    let rs = s.sqrt();
    let beta = beta_of(&p);
    let a = boost4(pa, &neg3(&beta));
    let (s1g, sg2) = (pt * rs * y.exp(), pt * rs * (-y).exp());
    let (x1, x3) = (1.0 - sg2 / s, 1.0 - s1g / s);
    let x2 = 2.0 - x1 - x3;
    if !(0.0 < x1 && x1 < 1.0 && 0.0 < x3 && x3 < 1.0 && 0.0 < x2 && x2 < 1.0) {
        return None;
    }
    let (e1_, e2_, e3_) = (x1 * rs / 2.0, x2 * rs / 2.0, x3 * rs / 2.0);
    let n = unit(&a[1..]);
    let (e1, e2) = frame(&n, three_d);
    let ph = if three_d {
        2.0 * PI * np.random()
    } else if np.random() < 0.5 {
        0.0
    } else {
        PI
    };
    let (c, sn) = (ph.cos(), ph.sin());
    let u = [c * e1[0] + sn * e2[0], c * e1[1] + sn * e2[1], c * e1[2] + sn * e2[2]];
    let c13 = (1.0 - s * (1.0 - x2) / (2.0 * e1_ * e3_)).clamp(-1.0, 1.0);
    let s13 = (1.0 - c13 * c13).max(0.0).sqrt();
    let (d1, d3);
    if x1 >= x3 {
        d1 = n;
        d3 = [c13 * n[0] + s13 * u[0], c13 * n[1] + s13 * u[1], c13 * n[2] + s13 * u[2]];
    } else {
        d3 = neg3(&n);
        d1 = [c13 * -n[0] + s13 * u[0], c13 * -n[1] + s13 * u[1], c13 * -n[2] + s13 * u[2]];
    }
    let q1 = r4(e1_, [e1_ * d1[0], e1_ * d1[1], e1_ * d1[2]]);
    let q3 = r4(e3_, [e3_ * d3[0], e3_ * d3[1], e3_ * d3[2]]);
    let qg = r4(e2_, [-(q1[1] + q3[1]), -(q1[2] + q3[2]), -(q1[3] + q3[3])]);
    Some((boost4(&q1, &beta), boost4(&qg, &beta), boost4(&q3, &beta)))
}

/// shower: the color chain q g g ... q-bar of a dipole (MeV in and out).
pub fn shower(np: &mut NumbaRng, pq: &V4, pa: &V4, three_d: bool) -> Vec<V4> {
    let p = div4(&add4(pq, pa), 1000.0);
    let s0 = p[0] * p[0] - dot3(&p[1..], &p[1..]);
    if s0 < SHOWER_MIN * SHOWER_MIN {
        return vec![*pq, *pa];
    }
    cascade(np, vec![div4(pq, 1000.0), div4(pa, 1000.0)], vec![b'q', b'q'], false, three_d)
        .iter()
        .map(|p| mul4(p, 1000.0))
        .collect()
}

/// shower_loop: a closed loop of gluons (MeV in and out).
pub fn shower_loop(np: &mut NumbaRng, gs: &[V4], three_d: bool) -> Vec<V4> {
    cascade(np, gs.iter().map(|g| div4(g, 1000.0)).collect(), vec![b'g'; gs.len()], true, three_d)
        .iter()
        .map(|p| mul4(p, 1000.0))
        .collect()
}

fn mass2(d: &V4) -> f64 {
    d[0] * d[0] - dot3(&d[1..], &d[1..])
}

/// cascade (GeV 4-vectors in and out)
pub fn cascade(np: &mut NumbaRng, mut chain: Vec<V4>, mut kinds: Vec<u8>, closed: bool, three_d: bool) -> Vec<V4> {
    let ahat = alpha_s(PT0 * PT0);
    let c = 3.0 * ahat / (2.0 * PI);
    let nd0 = if closed { chain.len() } else { chain.len() - 1 };
    let mut ptmax2 = (0..nd0)
        .map(|i| mass2(&add4(&chain[i], &chain[(i + 1) % chain.len()])))
        .fold(f64::NEG_INFINITY, |a, b| if b > a { b } else { a })
        / 4.0;
    for _ in 0..400 {
        let mut best: Option<(f64, usize, f64)> = None;
        let nd = if closed { chain.len() } else { chain.len() - 1 };
        for i in 0..nd {
            let j = (i + 1) % chain.len();
            let s = mass2(&add4(&chain[i], &chain[j]));
            if s <= 4.0 * PT0 * PT0 {
                continue;
            }
            let p2max = ptmax2.min(s / 4.0);
            let lmax = (s / p2max).ln();
            let l2 = lmax * lmax - 2.0 / c * np.random().ln();
            let pt2 = s * (-l2.sqrt()).exp();
            if pt2 > PT0 * PT0 && (best.is_none() || pt2 > best.unwrap().0) {
                best = Some((pt2, i, s));
            }
        }
        let Some((pt2, i, s)) = best else { break };
        let j = (i + 1) % chain.len();
        ptmax2 = pt2;
        if np.random() > alpha_s(pt2) / ahat {
            continue;
        }
        let pt = pt2.sqrt();
        let ymax = (s.sqrt() / pt).ln();
        let y = (2.0 * np.random() - 1.0) * ymax;
        let Some(new) = emit(np, &chain[i], &chain[j], pt, y, three_d) else { continue };
        let d = add4(&chain[i], &chain[j]);
        let x1 = 2.0 * (new.0[0] * d[0] - dot3(&new.0[1..], &d[1..])) / s;
        let x3 = 2.0 * (new.2[0] * d[0] - dot3(&new.2[1..], &d[1..])) / s;
        let n1 = if kinds[i] == b'q' { 2.0 } else { 3.0 };
        let n3 = if kinds[j] == b'q' { 2.0 } else { 3.0 };
        if np.random() > (cpow(x1, n1) + cpow(x3, n3)) / 2.0 {
            continue;
        }
        chain[i] = new.0;
        chain[j] = new.2;
        chain.insert(i + 1, new.1);
        kinds.insert(i + 1, b'g');
    }
    chain
}

/// ore_powell: three gluons from a 3S1 quarkonium of mass m (MeV) at rest.
pub fn ore_powell(np: &mut NumbaRng, m: f64, three_d: bool) -> Vec<V4> {
    let (mut x1, mut x2, mut x3);
    loop {
        x1 = np.random();
        x2 = np.random();
        x3 = 2.0 - x1 - x2;
        if !(0.0 < x3 && x3 < 1.0) {
            continue;
        }
        let w = cpow((1.0 - x1) / (x2 * x3), 2.0) + cpow((1.0 - x2) / (x1 * x3), 2.0) + cpow((1.0 - x3) / (x1 * x2), 2.0);
        if np.random() * 2.0 < w {
            break;
        }
    }
    let e = [x1 * m / 2.0, x2 * m / 2.0, x3 * m / 2.0];
    let c12 = (1.0 - 2.0 * (1.0 - x3) / (x1 * x2)).clamp(-1.0, 1.0);
    let s12 = (1.0 - c12 * c12).max(0.0).sqrt();
    let (ev, f);
    if three_d {
        let mut a = [np.normal(), np.normal(), np.normal()];
        let l = norm3(&a);
        for v in a.iter_mut() {
            *v /= l;
        }
        ev = a;
        let r = [np.normal(), np.normal(), np.normal()];
        let mut b = cross(&ev, &r);
        let l = norm3(&b);
        for v in b.iter_mut() {
            *v /= l;
        }
        f = b;
    } else {
        let a = 2.0 * PI * np.random();
        ev = [a.cos(), a.sin(), 0.0];
        let sg = if np.random() < 0.5 { 1.0 } else { -1.0 };
        f = [-ev[1] * sg, ev[0] * sg, 0.0 * sg];
    }
    let p1 = [e[0] * ev[0], e[0] * ev[1], e[0] * ev[2]];
    let p2: Vec<f64> = (0..3).map(|k| e[1] * (c12 * ev[k] + s12 * f[k])).collect();
    let p3 = [-(p1[0] + p2[0]), -(p1[1] + p2[1]), -(p1[2] + p2[2])];
    let out = [r4(e[0], p1), r4(e[1], [p2[0], p2[1], p2[2]]), r4(norm3(&p3), p3)];
    let k = np.permutation(3);
    k.iter().map(|&i| out[i]).collect()
}

/// A string piece: quark end, antiquark end flavors and 4-momenta (MeV).
pub type Piece = (i64, i64, V4, V4);

/// The ends of a chain get the sim's quark mass by scaling their 3-momenta in
/// the rest frame of total P (energy exact). None if even at rest they weigh
/// more than P's mass.
fn give_mass(ends: &[V4], p: &V4) -> Option<Vec<V4>> {
    let beta = beta_of(p);
    let e = (p[0] * p[0] - dot3(&p[1..], &p[1..])).max(0.0).sqrt();
    let ps: Vec<[f64; 3]> = ends
        .iter()
        .map(|q| {
            let b = boost4(q, &neg3(&beta));
            [b[1], b[2], b[3]]
        })
        .collect();
    let m = MQ_MEV;
    let total = |k: f64| py_sum(ps.iter().map(|p| (m * m + k * k * dot3(p, p)).sqrt()));
    if total(0.0) >= e {
        return None;
    }
    let (mut lo, mut hi) = (0.0, 1.0);
    while total(hi) < e {
        hi *= 2.0;
    }
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if total(mid) < e {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let k = 0.5 * (lo + hi);
    Some(
        ps.iter()
            .map(|p| boost4(&r4((m * m + k * k * dot3(p, p)).sqrt(), [k * p[0], k * p[1], k * p[2]]), &beta))
            .collect(),
    )
}

fn piece_mass(pc: &Piece) -> f64 {
    mass(&add4(&pc.2, &pc.3), 0.0)
}

fn piece_rest(lk: &Lookup, pc: &Piece, kinks: bool) -> f64 {
    if kinks {
        return lowest(lk, &[(pc.0, 0), (pc.1, 1)]).2 + 50.0;
    }
    two_meson_min(lk, pc.0, pc.1) + 50.0
}

/// Python's min(seq, key=...): the first of the smallest.
fn argmin_by(js: &[usize], key: impl Fn(usize) -> f64) -> usize {
    let mut best = js[0];
    let mut bk = key(best);
    for &j in &js[1..] {
        let k = key(j);
        if k < bk {
            best = j;
            bk = k;
        }
    }
    best
}

fn light(np: &mut NumbaRng) -> i64 {
    if np.random() < 0.5 {
        FL_U
    } else {
        FL_D
    }
}

/// loop_pieces: a closed gluon loop cut into string pieces. Returns
/// (pieces, closed) or None if even one piece is too light.
pub fn loop_pieces(np: &mut NumbaRng, lk: &Lookup, gs: &[V4], kinks: bool) -> Option<(Vec<Piece>, bool)> {
    let n = gs.len();
    let fls: Vec<i64> = (0..n).map(|_| light(np)).collect();
    let mut ends: Vec<(i64, V4)> = Vec::new();
    for k in 0..n {
        ends.push((fls[k], div4(&gs[k], 2.0)));
        ends.push((fls[(k + 1) % n], div4(&gs[(k + 1) % n], 2.0)));
    }
    let mut p = [0.0; 4];
    for g in gs {
        p = add4(&p, g);
    }
    let p4 = give_mass(&ends.iter().map(|e| e.1).collect::<Vec<_>>(), &p)?;
    let mut pieces: Vec<Piece> = (0..ends.len()).step_by(2).map(|j| (ends[j].0, ends[j + 1].0, p4[j], p4[j + 1])).collect();
    while pieces.len() > 1 {
        let bad: Vec<usize> =
            (0..pieces.len()).filter(|&j| piece_mass(&pieces[j]) < piece_rest(lk, &pieces[j], kinks)).collect();
        if bad.is_empty() {
            break;
        }
        let j = argmin_by(&bad, |j| piece_mass(&pieces[j]));
        let nn = pieces.len();
        let (a, b) = ((j + nn - 1) % nn, (j + 1) % nn);
        let nb = if piece_mass(&pieces[a]) < piece_mass(&pieces[b]) { a } else { b };
        if nn == 2 {
            let (l, r) = (pieces[0], pieces[1]);
            return Some((vec![(l.0, l.1, add4(&l.2, &r.3), add4(&l.3, &r.2))], false));
        }
        let (first, second) = if (nb + 1) % nn == j { (nb, j) } else { (j, nb) };
        let (l, r) = (pieces[first], pieces[second]);
        pieces[first] = (l.0, r.1, add4(&l.2, &l.3), add4(&r.2, &r.3));
        pieces.remove(second);
    }
    if piece_mass(&pieces[0]) < piece_rest(lk, &pieces[0], kinks) {
        return None;
    }
    let closed = pieces.len() > 1;
    Some((pieces, closed))
}

/// shower_pieces: shower the string and cut it at its gluons.
pub fn shower_pieces(np: &mut NumbaRng, lk: &Lookup, fq: i64, fa: i64, pq: &V4, pa: &V4, three_d: bool, kinks: bool) -> Vec<Piece> {
    let chain = shower(np, pq, pa, three_d);
    let whole = vec![(fq, fa, *pq, *pa)];
    if chain.len() == 2 {
        return whole;
    }
    let mut ends: Vec<(i64, V4)> = vec![(fq, chain[0])];
    for g in &chain[1..chain.len() - 1] {
        let f = light(np);
        ends.push((f, div4(g, 2.0)));
        ends.push((f, div4(g, 2.0)));
    }
    ends.push((fa, chain[chain.len() - 1]));
    let p = add4(pq, pa);
    let Some(p4) = give_mass(&ends.iter().map(|e| e.1).collect::<Vec<_>>(), &p) else { return whole };
    let mut pieces: Vec<Piece> = (0..ends.len()).step_by(2).map(|j| (ends[j].0, ends[j + 1].0, p4[j], p4[j + 1])).collect();
    while pieces.len() > 1 {
        let bad: Vec<usize> =
            (0..pieces.len()).filter(|&j| piece_mass(&pieces[j]) < piece_rest(lk, &pieces[j], kinks)).collect();
        if bad.is_empty() {
            break;
        }
        let j = argmin_by(&bad, |j| piece_mass(&pieces[j]));
        let nb = if j == 0 {
            1
        } else if j == pieces.len() - 1 {
            j - 1
        } else if piece_mass(&pieces[j - 1]) < piece_mass(&pieces[j + 1]) {
            j - 1
        } else {
            j + 1
        };
        let (a, b) = (j.min(nb), j.max(nb));
        let (l, r) = (pieces[a], pieces[b]);
        pieces.splice(a..b + 1, [(l.0, r.1, add4(&l.2, &l.3), add4(&r.2, &r.3))]);
    }
    if piece_mass(&pieces[0]) < piece_rest(lk, &pieces[0], kinks) {
        return whole;
    }
    pieces
}

/// rand_perp: a random unit vector perpendicular to unit d.
pub fn rand_perp(np: &mut NumbaRng, d: &[f64; 3], three_d: bool) -> [f64; 3] {
    if !three_d {
        let s = if np.random() < 0.5 { 1.0 } else { -1.0 };
        return [-d[1] * s, d[0] * s, 0.0 * s];
    }
    let mut v = [np.normal(), np.normal(), np.normal()];
    let k = dot3(&v, d);
    for i in 0..3 {
        v[i] -= k * d[i];
    }
    let l = norm3(&v).max(1e-12);
    [v[0] / l, v[1] / l, v[2] / l]
}

#[allow(dead_code)]
fn _end(_: End) {}

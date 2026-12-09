//! Periodic neighbor grid (cell list) for a box W x H x D (D = 0: a flat
//! world). Built in O(N) by counting sort; finds every pair closer than the
//! cell size with the minimum-image convention.

/// Shortest periodic displacement of d in a box of length l (l = 0: not periodic).
#[inline(always)]
pub fn wrap(d: f64, l: f64) -> f64 {
    if l > 0.0 {
        d - l * (d / l).round_ties_even()
    } else {
        d
    }
}

#[derive(Clone, Debug, Default)]
pub struct Grid {
    pub w: f64,
    pub h: f64,
    pub d: f64,
    pub cell: f64,
    pub nx: usize,
    pub ny: usize,
    pub nz: usize,
    /// start[c]..start[c + 1] index `order` for cell c
    pub start: Vec<u32>,
    /// particle slots sorted by cell
    pub order: Vec<u32>,
    cell_of: Vec<u32>,
}

impl Grid {
    /// Cells at least `cell` long along each axis (so neighbors within `cell`
    /// lie in the 27, or 9 in a flat world, surrounding cells).
    pub fn new(w: f64, h: f64, d: f64, cell: f64) -> Self {
        let n = |l: f64| if l > 0.0 { ((l / cell).floor() as usize).max(1) } else { 1 };
        Grid { w, h, d, cell, nx: n(w), ny: n(h), nz: n(d), ..Default::default() }
    }

    #[inline(always)]
    fn idx(&self, x: f64, y: f64, z: f64) -> u32 {
        let c = |v: f64, l: f64, k: usize| -> usize {
            if l <= 0.0 {
                return 0;
            }
            let f = (v.rem_euclid(l) / l * k as f64) as usize;
            f.min(k - 1)
        };
        let (i, j, k) = (c(x, self.w, self.nx), c(y, self.h, self.ny), c(z, self.d, self.nz));
        ((k * self.ny + j) * self.nx + i) as u32
    }

    /// Sort particles 0..n into cells.
    pub fn build(&mut self, x: &[f64], y: &[f64], z: &[f64], n: usize) {
        let nc = self.nx * self.ny * self.nz;
        self.start.clear();
        self.start.resize(nc + 1, 0);
        self.cell_of.clear();
        self.cell_of.reserve(n);
        for i in 0..n {
            let c = self.idx(x[i], y[i], z[i]);
            self.cell_of.push(c);
            self.start[c as usize + 1] += 1;
        }
        for c in 0..nc {
            self.start[c + 1] += self.start[c];
        }
        let mut fill = self.start.clone();
        self.order.clear();
        self.order.resize(n, 0);
        for i in 0..n {
            let c = self.cell_of[i] as usize;
            self.order[fill[c] as usize] = i as u32;
            fill[c] += 1;
        }
    }

    /// The distinct cells around cell (i, j, k), itself included.
    fn around(&self, i: usize, j: usize, k: usize, out: &mut Vec<u32>) {
        out.clear();
        let r = |c: usize, d: isize, n: usize| ((c as isize + d).rem_euclid(n as isize)) as usize;
        let dk: &[isize] = if self.nz > 1 { &[-1, 0, 1] } else { &[0] };
        for &a in dk {
            for b in -1..=1 {
                for c in -1..=1 {
                    let cell = ((r(k, a, self.nz) * self.ny + r(j, b, self.ny)) * self.nx + r(i, c, self.nx)) as u32;
                    if !out.contains(&cell) {
                        out.push(cell);
                    }
                }
            }
        }
    }

    /// Call f(i, j, dx, dy, dz, r2) for every pair i < j closer than `rmax`
    /// (rmax <= cell size), with (dx, dy, dz) = position j - position i.
    pub fn for_each_pair<F: FnMut(usize, usize, f64, f64, f64, f64)>(
        &self, x: &[f64], y: &[f64], z: &[f64], rmax: f64, mut f: F,
    ) {
        assert!(rmax <= self.cell + 1e-12, "search radius exceeds the cell size");
        let r2max = rmax * rmax;
        let mut cells = Vec::with_capacity(27);
        for k in 0..self.nz {
            for j in 0..self.ny {
                for i in 0..self.nx {
                    let c0 = ((k * self.ny + j) * self.nx + i) as usize;
                    self.around(i, j, k, &mut cells);
                    for &c1 in &cells {
                        let c1 = c1 as usize;
                        if c1 < c0 {
                            continue;
                        }
                        for a in self.start[c0]..self.start[c0 + 1] {
                            let p = self.order[a as usize] as usize;
                            let b0 = if c1 == c0 { a + 1 } else { self.start[c1] };
                            for b in b0..self.start[c1 + 1] {
                                let q = self.order[b as usize] as usize;
                                let dx = wrap(x[q] - x[p], self.w);
                                let dy = wrap(y[q] - y[p], self.h);
                                let dz = wrap(z[q] - z[p], self.d);
                                let r2 = dx * dx + dy * dy + dz * dz;
                                if r2 < r2max {
                                    if p < q {
                                        f(p, q, dx, dy, dz, r2);
                                    } else {
                                        f(q, p, -dx, -dy, -dz, r2);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Every pair (i < j) closer than rmax, sorted.
    pub fn pairs_within(&self, x: &[f64], y: &[f64], z: &[f64], rmax: f64) -> Vec<(u32, u32)> {
        let mut v = Vec::new();
        self.for_each_pair(x, y, z, rmax, |i, j, _, _, _, _| v.push((i as u32, j as u32)));
        v.sort_unstable();
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn brute(x: &[f64], y: &[f64], z: &[f64], w: f64, h: f64, d: f64, r: f64) -> Vec<(u32, u32)> {
        let mut v = Vec::new();
        for i in 0..x.len() {
            for j in i + 1..x.len() {
                let dx = wrap(x[j] - x[i], w);
                let dy = wrap(y[j] - y[i], h);
                let dz = wrap(z[j] - z[i], d);
                if dx * dx + dy * dy + dz * dz < r * r {
                    v.push((i as u32, j as u32));
                }
            }
        }
        v
    }

    fn check(w: f64, h: f64, d: f64, cell: f64, r: f64, n: usize) {
        let g0 = Rng::new(7);
        let x: Vec<f64> = (0..n).map(|i| g0.uniform(0, i as u64, 0, 0) * w).collect();
        let y: Vec<f64> = (0..n).map(|i| g0.uniform(0, i as u64, 0, 1) * h).collect();
        let z: Vec<f64> = (0..n).map(|i| if d > 0.0 { g0.uniform(0, i as u64, 0, 2) * d } else { 0.0 }).collect();
        let mut g = Grid::new(w, h, d, cell);
        g.build(&x, &y, &z, n);
        assert_eq!(g.pairs_within(&x, &y, &z, r), brute(&x, &y, &z, w, h, d, r));
    }

    #[test]
    fn matches_brute_force() {
        check(800.0, 520.0, 260.0, 30.0, 30.0, 1500);
        check(800.0, 520.0, 0.0, 30.0, 25.0, 1500); // flat world
        check(100.0, 70.0, 50.0, 40.0, 40.0, 300); // fewer than 3 cells per axis
        check(800.0, 520.0, 260.0, 300.0, 120.0, 400); // one or two cells
    }
}

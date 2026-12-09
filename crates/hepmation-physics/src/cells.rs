//! The neighbor cells of the Python engine's build_cells (kernels.py):
//! particles counting-sorted into a grid of cells at least rmin wide, an axis
//! with fewer than 3 cells using a single one so a 3x3 stencil never visits a
//! cell twice. Same cell sizes and the same order inside each cell, so forces
//! are summed in the Python engine's order.

use crate::pymath::pyfloordiv;

#[derive(Default, Clone, Debug)]
pub struct Cells {
    pub ncx: usize,
    pub ncy: usize,
    pub cid: Vec<usize>,
    pub start: Vec<usize>,
    pub lst: Vec<usize>,
    fill: Vec<usize>,
}

impl Cells {
    pub fn build(&mut self, x: &[f64], y: &[f64], w: f64, h: f64, rmin: f64) {
        let n = x.len();
        let mut ncx = pyfloordiv(w, rmin) as i64;
        let mut ncy = pyfloordiv(h, rmin) as i64;
        if ncx < 3 {
            ncx = 1;
        }
        if ncy < 3 {
            ncy = 1;
        }
        let (ncx, ncy) = (ncx as usize, ncy as usize);
        let cw = w / ncx as f64;
        let ch = h / ncy as f64;
        self.ncx = ncx;
        self.ncy = ncy;
        self.cid.resize(n, 0);
        self.start.clear();
        self.start.resize(ncx * ncy + 1, 0);
        for i in 0..n {
            let cx = ((x[i] / cw) as i64).clamp(0, ncx as i64 - 1) as usize;
            let cy = ((y[i] / ch) as i64).clamp(0, ncy as i64 - 1) as usize;
            let k = cy * ncx + cx;
            self.cid[i] = k;
            self.start[k + 1] += 1;
        }
        for k in 0..ncx * ncy {
            self.start[k + 1] += self.start[k];
        }
        self.fill.clear();
        self.fill.extend_from_slice(&self.start[..ncx * ncy]);
        self.lst.resize(n, 0);
        for i in 0..n {
            let k = self.cid[i];
            self.lst[self.fill[k]] = i;
            self.fill[k] += 1;
        }
    }

    /// Where particle j's cell comes in the stencil around particle i's (the
    /// order for_each_near visits it).
    #[inline]
    pub fn stencil_rank(&self, i: usize, j: usize) -> u64 {
        let off = |a: usize, b: usize, nc: usize| -> i64 {
            if nc < 3 {
                return 0;
            }
            let d = (b + nc - a) % nc;
            if d == 0 { 0 } else if d == 1 { 1 } else { -1 }
        };
        let (ki, kj) = (self.cid[i], self.cid[j]);
        let ox = off(ki % self.ncx, kj % self.ncx, self.ncx);
        let oy = off(ki / self.ncx, kj / self.ncx, self.ncy);
        let rx: i64 = if self.ncx >= 3 { 1 } else { 0 };
        let ry: i64 = if self.ncy >= 3 { 1 } else { 0 };
        ((oy + ry) * (2 * rx + 1) + (ox + rx)) as u64
    }

    /// Calls f(j) for every particle in the 3x3 cells around particle i's
    /// (fewer when an axis has a single cell), in the Python engine's order.
    #[inline]
    pub fn for_each_near<F: FnMut(usize)>(&self, i: usize, mut f: F) {
        let rx: i64 = if self.ncx >= 3 { 1 } else { 0 };
        let ry: i64 = if self.ncy >= 3 { 1 } else { 0 };
        let (ncx, ncy) = (self.ncx as i64, self.ncy as i64);
        let k0 = self.cid[i] as i64;
        let cx0 = k0 % ncx;
        let cy0 = k0 / ncx;
        for oyc in -ry..=ry {
            let cy = (cy0 + oyc).rem_euclid(ncy);
            for oxc in -rx..=rx {
                let cx = (cx0 + oxc).rem_euclid(ncx);
                let kk = (cy * ncx + cx) as usize;
                for q in self.start[kk]..self.start[kk + 1] {
                    f(self.lst[q]);
                }
            }
        }
    }
}

/// A 3-D periodic cell grid for the force passes (cells at least rmin wide;
/// an axis with fewer than 3 cells uses one; depth <= 0 is a flat world).
/// Inside a cell, particles keep index order.
#[derive(Default, Clone, Debug)]
pub struct Cells3 {
    pub nc: [usize; 3],
    pub cid: Vec<u32>,
    pub start: Vec<u32>,
    pub lst: Vec<u32>,
    fill: Vec<u32>,
    /// for each cell, its stencil's cells (27 or fewer), built once per shape
    nbr: Vec<u32>,
    nnbr: usize,
}

impl Cells3 {
    pub fn build(&mut self, x: &[f64], y: &[f64], z: &[f64], w: f64, h: f64, d: f64, rmin: f64) {
        let n = x.len();
        let count = |l: f64| {
            let k = if l > 0.0 { pyfloordiv(l, rmin) as i64 } else { 1 };
            if k < 3 { 1usize } else { k as usize }
        };
        let nc = [count(w), count(h), count(d)];
        let cw = [w / nc[0] as f64, h / nc[1] as f64, if d > 0.0 { d / nc[2] as f64 } else { 1.0 }];
        let ncell = nc[0] * nc[1] * nc[2];
        if nc != self.nc || self.nbr.is_empty() {
            self.nc = nc;
            let r = |k: usize| if k >= 3 { 1i64 } else { 0 };
            let (rx, ry, rz) = (r(nc[0]), r(nc[1]), r(nc[2]));
            self.nnbr = ((2 * rx + 1) * (2 * ry + 1) * (2 * rz + 1)) as usize;
            self.nbr.clear();
            for k in 0..ncell {
                let cx = (k % nc[0]) as i64;
                let cy = ((k / nc[0]) % nc[1]) as i64;
                let cz = (k / (nc[0] * nc[1])) as i64;
                for oz in -rz..=rz {
                    let zz = (cz + oz).rem_euclid(nc[2] as i64);
                    for oy in -ry..=ry {
                        let yy = (cy + oy).rem_euclid(nc[1] as i64);
                        for ox in -rx..=rx {
                            let xx = (cx + ox).rem_euclid(nc[0] as i64);
                            self.nbr.push(((zz * nc[1] as i64 + yy) * nc[0] as i64 + xx) as u32);
                        }
                    }
                }
            }
        }
        self.cid.resize(n, 0);
        self.start.clear();
        self.start.resize(ncell + 1, 0);
        let flat = d <= 0.0;
        for i in 0..n {
            let cx = ((x[i] / cw[0]) as i64).clamp(0, nc[0] as i64 - 1) as usize;
            let cy = ((y[i] / cw[1]) as i64).clamp(0, nc[1] as i64 - 1) as usize;
            let cz = if flat { 0 } else { ((z[i] / cw[2]) as i64).clamp(0, nc[2] as i64 - 1) as usize };
            let k = (cz * nc[1] + cy) * nc[0] + cx;
            self.cid[i] = k as u32;
            self.start[k + 1] += 1;
        }
        for k in 0..ncell {
            self.start[k + 1] += self.start[k];
        }
        self.fill.clear();
        self.fill.extend_from_slice(&self.start[..ncell]);
        self.lst.resize(n, 0);
        for i in 0..n {
            let k = self.cid[i] as usize;
            self.lst[self.fill[k] as usize] = i as u32;
            self.fill[k] += 1;
        }
    }

    /// Calls f(j) for every particle in the cells around particle i's.
    #[inline]
    pub fn for_each_near<F: FnMut(usize)>(&self, i: usize, mut f: F) {
        let k = self.cid[i] as usize;
        for &kk in &self.nbr[k * self.nnbr..(k + 1) * self.nnbr] {
            let kk = kk as usize;
            for q in self.start[kk]..self.start[kk + 1] {
                f(self.lst[q as usize] as usize);
            }
        }
    }
}

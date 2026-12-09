//! Particle state: structure of arrays with a fixed capacity.
//!
//! The operations work on borrowed slices (`QuarksMut`), so the same code runs
//! on Rust-owned vectors (`State`) and, during the port, on the arrays the
//! Python engine shares with Rust (hepmation-py). Slot order and removal follow the
//! Python engine exactly (removal shifts later particles down by one), so the
//! Numba kernels and the Rust code see the same layout.

use crate::ids::IdMap;

/// Mutable views of the quark arrays, slots 0..cap.
pub struct QuarksMut<'a> {
    pub x: &'a mut [f64],
    pub y: &'a mut [f64],
    pub z: &'a mut [f64],
    pub ux: &'a mut [f64],
    pub uy: &'a mut [f64],
    pub uz: &'a mut [f64],
    pub color: &'a mut [i64],
    pub anti: &'a mut [i64],
    pub flavor: &'a mut [i64],
    pub spin: &'a mut [i64],
    pub uid: &'a mut [i64],
    pub hadron: &'a mut [i64],
    pub age: &'a mut [f64],
}

/// A new quark's properties (position in the box, proper velocity).
#[derive(Clone, Copy, Debug, Default)]
pub struct NewQuark {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub ux: f64,
    pub uy: f64,
    pub uz: f64,
    pub color: i64,
    pub anti: bool,
    pub flavor: i64,
    pub spin: i64,
}

impl<'a> QuarksMut<'a> {
    pub fn cap(&self) -> usize {
        self.x.len()
    }

    /// Append at slot n; returns the new uid, or None at capacity.
    pub fn push(&mut self, n: &mut usize, next_uid: &mut i64, q: NewQuark) -> Option<i64> {
        let i = *n;
        if i >= self.cap() {
            return None;
        }
        self.x[i] = q.x;
        self.y[i] = q.y;
        self.z[i] = q.z;
        self.ux[i] = q.ux;
        self.uy[i] = q.uy;
        self.uz[i] = q.uz;
        self.color[i] = q.color;
        self.anti[i] = q.anti as i64;
        self.flavor[i] = q.flavor;
        self.spin[i] = q.spin;
        self.uid[i] = *next_uid;
        self.hadron[i] = -1;
        self.age[i] = 0.0;
        *next_uid += 1;
        *n += 1;
        Some(self.uid[i])
    }

    /// Remove slot i of n, shifting later quarks down (the Python order).
    pub fn remove(&mut self, n: &mut usize, i: usize) {
        let m = *n;
        assert!(i < m);
        macro_rules! shift {
            ($($a:ident),*) => { $( self.$a.copy_within(i + 1..m, i); )* };
        }
        shift!(x, y, z, ux, uy, uz, color, anti, flavor, spin, uid, hadron, age);
        *n -= 1;
    }

    /// Make slots one hadron with id `id`.
    pub fn bind(&mut self, slots: &[usize], id: i64) {
        for &i in slots {
            self.hadron[i] = id;
        }
    }

    /// Total charge x 3 and baryon number x 3 of slots 0..n.
    pub fn charge3_baryon3(&self, n: usize, charge3: &[i32]) -> (i64, i64) {
        let (mut q, mut b) = (0i64, 0i64);
        for i in 0..n {
            let s = if self.anti[i] != 0 { -1 } else { 1 };
            q += s * charge3[self.flavor[i] as usize] as i64;
            b += s;
        }
        (q, b)
    }
}

/// Rust-owned quark state (the engine's own storage from phase 2 on).
#[derive(Clone, Debug)]
pub struct State {
    pub n: usize,
    pub next_uid: i64,
    pub next_hadron: i64,
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub z: Vec<f64>,
    pub ux: Vec<f64>,
    pub uy: Vec<f64>,
    pub uz: Vec<f64>,
    pub color: Vec<i64>,
    pub anti: Vec<i64>,
    pub flavor: Vec<i64>,
    pub spin: Vec<i64>,
    pub uid: Vec<i64>,
    pub hadron: Vec<i64>,
    pub age: Vec<f64>,
    pub ids: IdMap,
}

impl State {
    pub fn with_capacity(cap: usize) -> Self {
        State {
            n: 0,
            next_uid: 0,
            next_hadron: 0,
            x: vec![0.0; cap],
            y: vec![0.0; cap],
            z: vec![0.0; cap],
            ux: vec![0.0; cap],
            uy: vec![0.0; cap],
            uz: vec![0.0; cap],
            color: vec![0; cap],
            anti: vec![0; cap],
            flavor: vec![0; cap],
            spin: vec![0; cap],
            uid: vec![0; cap],
            hadron: vec![-1; cap],
            age: vec![0.0; cap],
            ids: IdMap::new(),
        }
    }

    pub fn quarks(&mut self) -> QuarksMut<'_> {
        QuarksMut {
            x: &mut self.x,
            y: &mut self.y,
            z: &mut self.z,
            ux: &mut self.ux,
            uy: &mut self.uy,
            uz: &mut self.uz,
            color: &mut self.color,
            anti: &mut self.anti,
            flavor: &mut self.flavor,
            spin: &mut self.spin,
            uid: &mut self.uid,
            hadron: &mut self.hadron,
            age: &mut self.age,
        }
    }

    pub fn add(&mut self, q: NewQuark) -> Option<i64> {
        let (mut n, mut u) = (self.n, self.next_uid);
        let uid = self.quarks().push(&mut n, &mut u, q)?;
        self.n = n;
        self.next_uid = u;
        self.ids.insert(uid, n - 1);
        Some(uid)
    }

    /// Remove by uid; false if it does not exist.
    pub fn remove_uid(&mut self, uid: i64) -> bool {
        let Some(i) = self.ids.get(uid) else { return false };
        let mut n = self.n;
        self.quarks().remove(&mut n, i);
        self.n = n;
        self.ids.remove(uid);
        for j in i..n {
            self.ids.insert(self.uid[j], j);
        }
        true
    }

    /// Make the quarks `uids` one new hadron; returns its id.
    pub fn bind_uids(&mut self, uids: &[i64]) -> Option<i64> {
        let slots: Option<Vec<usize>> = uids.iter().map(|&u| self.ids.get(u)).collect();
        let slots = slots?;
        let id = self.next_hadron;
        self.next_hadron += 1;
        self.quarks().bind(&slots, id);
        Some(id)
    }

    pub fn slot_of(&self, uid: i64) -> Option<usize> {
        self.ids.get(uid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_remove_keeps_order_and_ids() {
        let mut s = State::with_capacity(8);
        let u: Vec<i64> = (0..5)
            .map(|k| s.add(NewQuark { x: k as f64, flavor: (k % 2) as i64, ..Default::default() }).unwrap())
            .collect();
        assert!(s.remove_uid(u[1]));
        assert_eq!(s.n, 4);
        assert_eq!(&s.x[..4], &[0.0, 2.0, 3.0, 4.0]);
        assert_eq!(s.slot_of(u[3]), Some(2));
        assert_eq!(s.slot_of(u[1]), None);
        let h = s.bind_uids(&[u[0], u[2], u[3]]).unwrap();
        assert_eq!(&s.hadron[..4], &[h, h, h, -1]);
        assert!(!s.remove_uid(u[1]));
    }

    #[test]
    fn capacity() {
        let mut s = State::with_capacity(2);
        assert!(s.add(NewQuark::default()).is_some());
        assert!(s.add(NewQuark::default()).is_some());
        assert!(s.add(NewQuark::default()).is_none());
    }

    #[test]
    fn proton_charge() {
        let mut s = State::with_capacity(3);
        for f in [0, 0, 1] {
            s.add(NewQuark { flavor: f, ..Default::default() });
        }
        let n = s.n;
        assert_eq!(s.quarks().charge3_baryon3(n, &[2, -1, -1, 2, -1]), (3, 3));
    }
}

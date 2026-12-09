//! Permanent particle ids. A particle keeps its uid for life; its array slot
//! changes whenever particles before it are removed. `IdMap` finds the slot
//! of a uid in O(1).

use std::collections::HashMap;

/// uid -> slot, kept in step with a slot-ordered uid array.
#[derive(Default, Clone, Debug)]
pub struct IdMap {
    slot: HashMap<i64, u32>,
}

impl IdMap {
    pub fn new() -> Self {
        Self::default()
    }

    /// Rebuild from the uids of slots 0..n.
    pub fn rebuild(&mut self, uids: &[i64]) {
        self.slot.clear();
        self.slot.reserve(uids.len());
        for (i, &u) in uids.iter().enumerate() {
            self.slot.insert(u, i as u32);
        }
    }

    pub fn insert(&mut self, uid: i64, slot: usize) {
        self.slot.insert(uid, slot as u32);
    }

    pub fn remove(&mut self, uid: i64) {
        self.slot.remove(&uid);
    }

    pub fn get(&self, uid: i64) -> Option<usize> {
        self.slot.get(&uid).map(|&s| s as usize)
    }

    pub fn len(&self) -> usize {
        self.slot.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slot.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup() {
        let mut m = IdMap::new();
        m.rebuild(&[7, 3, 11]);
        assert_eq!(m.get(3), Some(1));
        assert_eq!(m.get(5), None);
        m.remove(3);
        assert_eq!(m.get(3), None);
        assert_eq!(m.len(), 2);
    }
}

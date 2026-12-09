//! Counter-based random numbers (Philox4x64-10, Salmon et al., SC 2011, as in
//! Random123 and numpy's `Philox`).
//!
//! A draw is a pure function of (seed, counter): there is no generator state
//! to share between threads. Every process draws with a counter built from
//! what it is about (step, particle uid, process id, draw number), so a run
//! gives the same numbers whatever the thread count or the order threads
//! reach the particles in.

const M0: u64 = 0xD2E7_470E_E14C_6C93;
const M1: u64 = 0xCA5A_8263_9512_1157;
const W0: u64 = 0x9E37_79B9_7F4A_7C15;
const W1: u64 = 0xBB67_AE85_84CA_A73B;

#[inline(always)]
fn mulhilo(a: u64, b: u64) -> (u64, u64) {
    let p = (a as u128) * (b as u128);
    ((p >> 64) as u64, p as u64)
}

/// One Philox4x64-10 block: four 64-bit outputs for a counter and a key.
#[inline]
pub fn philox4x64(ctr: [u64; 4], key: [u64; 2]) -> [u64; 4] {
    let mut c = ctr;
    let mut k = key;
    for r in 0..10 {
        if r > 0 {
            k[0] = k[0].wrapping_add(W0);
            k[1] = k[1].wrapping_add(W1);
        }
        let (hi0, lo0) = mulhilo(M0, c[0]);
        let (hi1, lo1) = mulhilo(M1, c[2]);
        c = [hi1 ^ c[1] ^ k[0], lo1, hi0 ^ c[3] ^ k[1], lo0];
    }
    c
}

/// 53 random bits as a double in [0, 1).
#[inline(always)]
pub fn to_unit(x: u64) -> f64 {
    (x >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// Process ids: one per kind of random decision, so that two processes never
/// draw the same numbers for the same particle and step.
pub mod stream {
    pub const THERMOSTAT: u64 = 1;
    pub const SWAP: u64 = 2;
    pub const FLIP: u64 = 3;
    pub const BREAK: u64 = 4;
    pub const ANNIHILATE: u64 = 5;
    pub const DECAY: u64 = 6;
    pub const PION: u64 = 7;
    pub const PHOTON: u64 = 8;
    pub const LEPTON: u64 = 9;
    pub const ATOM: u64 = 10;
    pub const NUCLEAR: u64 = 11;
    pub const COLLIDER: u64 = 12;
    pub const SPAWN: u64 = 13;
}

/// The engine's random numbers for one seed.
#[derive(Clone, Copy, Debug)]
pub struct Rng {
    key: [u64; 2],
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng { key: [seed, 0x5143_4443_4F4C_4F52] } // second word: a fixed tag
    }

    /// Four independent uniforms in [0, 1) for (step, uid, process, draw).
    #[inline]
    pub fn uniform4(&self, step: u64, uid: u64, process: u64, draw: u64) -> [f64; 4] {
        let b = philox4x64([step, uid, process, draw], self.key);
        [to_unit(b[0]), to_unit(b[1]), to_unit(b[2]), to_unit(b[3])]
    }

    /// One uniform in [0, 1).
    #[inline]
    pub fn uniform(&self, step: u64, uid: u64, process: u64, draw: u64) -> f64 {
        to_unit(philox4x64([step, uid, process, draw], self.key)[0])
    }

    /// Two independent standard normals (Box-Muller on one block).
    #[inline]
    pub fn normal2(&self, step: u64, uid: u64, process: u64, draw: u64) -> [f64; 2] {
        let u = self.uniform4(step, uid, process, draw);
        let r = (-2.0 * (1.0 - u[0]).ln()).sqrt();
        let t = std::f64::consts::TAU * u[1];
        [r * t.cos(), r * t.sin()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Known answers of Random123 (kat_vectors, philox4x64 10 rounds).
    #[test]
    fn known_answers() {
        assert_eq!(
            philox4x64([0; 4], [0; 2]),
            [0x16554d9eca36314c, 0xdb20fe9d672d0fdc, 0xd7e772cee186176b, 0x7e68b68aec7ba23b]
        );
        assert_eq!(
            philox4x64([u64::MAX; 4], [u64::MAX; 2]),
            [0x87b092c3013fe90b, 0x438c3c67be8d0224, 0x9cc7d7c69cd777b6, 0xa09caebf594f0ba0]
        );
        assert_eq!(
            philox4x64(
                [0x243f6a8885a308d3, 0x13198a2e03707344, 0xa4093822299f31d0, 0x082efa98ec4e6c89],
                [0x452821e638d01377, 0xbe5466cf34e90c6c]
            ),
            [0xa528f45403e61d95, 0x38c72dbd566e9788, 0xa5a1610e72fd18b5, 0x57bd43b5e52b7fe6]
        );
    }

    #[test]
    fn uniform_moments() {
        let r = Rng::new(42);
        let n = 200_000u64;
        let (mut s, mut s2) = (0.0, 0.0);
        for k in 0..n {
            let u = r.uniform(0, k, stream::SWAP, 0);
            assert!((0.0..1.0).contains(&u));
            s += u;
            s2 += u * u;
        }
        let m = s / n as f64;
        let v = s2 / n as f64 - m * m;
        assert!((m - 0.5).abs() < 0.005, "{m}");
        assert!((v - 1.0 / 12.0).abs() < 0.002, "{v}");
    }

    #[test]
    fn streams_differ() {
        let r = Rng::new(1);
        assert_ne!(r.uniform(5, 9, stream::FLIP, 0), r.uniform(5, 9, stream::BREAK, 0));
        assert_eq!(r.uniform(5, 9, stream::FLIP, 0), Rng::new(1).uniform(5, 9, stream::FLIP, 0));
    }
}

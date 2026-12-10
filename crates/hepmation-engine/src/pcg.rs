//! numpy's np.random.default_rng(seed) (SeedSequence + PCG64 + Generator's
//! random() and permutation()), which the presets use to place things, so a
//! seed gives the native engine the same scene as the Python one.

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const XSHIFT: u32 = 16;
const MULT128: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

fn hashmix(value: u32, hc: &mut u32) -> u32 {
    let mut v = value ^ *hc;
    *hc = hc.wrapping_mul(MULT_A);
    v = v.wrapping_mul(*hc);
    v ^ (v >> XSHIFT)
}

fn mix(x: u32, y: u32) -> u32 {
    let r = MIX_MULT_L.wrapping_mul(x).wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    r ^ (r >> XSHIFT)
}

/// SeedSequence(seed).generate_state(n32 words) for a seed below 2^64.
pub fn seed_sequence(seed: u64, n32: usize) -> Vec<u32> {
    let ent: Vec<u32> = if seed >> 32 == 0 { vec![seed as u32] } else { vec![seed as u32, (seed >> 32) as u32] };
    let mut pool = [0u32; 4];
    let mut hc = INIT_A;
    for (i, p) in pool.iter_mut().enumerate() {
        *p = hashmix(if i < ent.len() { ent[i] } else { 0 }, &mut hc);
    }
    for s in 0..4 {
        for d in 0..4 {
            if s != d {
                let h = hashmix(pool[s], &mut hc);
                pool[d] = mix(pool[d], h);
            }
        }
    }
    for &e in ent.iter().skip(4) {
        for d in 0..4 {
            let h = hashmix(e, &mut hc);
            pool[d] = mix(pool[d], h);
        }
    }
    let mut hb = INIT_B;
    (0..n32)
        .map(|i| {
            let mut v = pool[i % 4] ^ hb;
            hb = hb.wrapping_mul(MULT_B);
            v = v.wrapping_mul(hb);
            v ^ (v >> XSHIFT)
        })
        .collect()
}

/// PCG64 (XSL-RR 128/64) with numpy's 32-bit buffering.
#[derive(Clone, Debug)]
pub struct Pcg64 {
    pub state: u128,
    pub inc: u128,
    has32: bool,
    u32buf: u32,
}

impl Pcg64 {
    /// np.random.default_rng(seed)
    pub fn new(seed: u64) -> Self {
        let w = seed_sequence(seed, 8);
        let v = |k: usize| (w[2 * k] as u64) | ((w[2 * k + 1] as u64) << 32);
        let s = ((v(0) as u128) << 64) | v(1) as u128;
        let i = ((v(2) as u128) << 64) | v(3) as u128;
        let mut r = Pcg64 { state: 0, inc: (i << 1) | 1, has32: false, u32buf: 0 };
        r.step();
        r.state = r.state.wrapping_add(s);
        r.step();
        r
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(MULT128).wrapping_add(self.inc);
    }

    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let s = self.state;
        let v = ((s >> 64) as u64) ^ (s as u64);
        v.rotate_right((s >> 122) as u32)
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.has32 {
            self.has32 = false;
            return self.u32buf;
        }
        let n = self.next_u64();
        self.has32 = true;
        self.u32buf = (n >> 32) as u32;
        n as u32
    }

    /// Generator.random()
    pub fn random(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }

    /// random_interval(max): uniform in [0, max] by masked rejection
    pub fn interval(&mut self, max: u64) -> u64 {
        if max == 0 {
            return 0;
        }
        let mut mask = max;
        for sh in [1, 2, 4, 8, 16, 32] {
            mask |= mask >> sh;
        }
        if max <= 0xffff_ffff {
            loop {
                let v = (self.next_u32() as u64) & mask;
                if v <= max {
                    return v;
                }
            }
        }
        loop {
            let v = self.next_u64() & mask;
            if v <= max {
                return v;
            }
        }
    }

    /// Generator.permutation(n) / shuffle of n items: the index order.
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut a: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = self.interval(i as u64) as usize;
            a.swap(i, j);
        }
        a
    }

    /// Generator.permutation(list): the items shuffled
    pub fn shuffled<T: Copy>(&mut self, v: &[T]) -> Vec<T> {
        self.permutation(v.len()).into_iter().map(|i| v[i]).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_numpy() {
        let mut r = Pcg64::new(7);
        assert_eq!(r.state, 208745520555909116978795849195383758904u128);
        assert_eq!(r.inc, 261136684632268670825940853076396136793u128);
        assert_eq!(r.random(), 0.625095466604667);
        assert_eq!(r.random(), 0.8972138009695755);
        assert_eq!(r.random(), 0.7756856902451935);
        assert_eq!(r.permutation(3), vec![0, 1, 2]);
        assert_eq!(r.shuffled(&[0, 0, 1]), vec![0, 1, 0]);
        assert_eq!(r.permutation(10), vec![3, 2, 8, 9, 1, 5, 6, 0, 7, 4]);
        assert_eq!(r.random(), 0.2784256121007733);
        let mut r = Pcg64::new(123456789);
        assert_eq!(r.state, 2635341935260947474261884508229398348u128);
        assert_eq!(r.permutation(70000)[..5], [38774, 47843, 59541, 30798, 10953]);
        assert_eq!(r.random(), 0.7165875122465726);
    }
}

//! Numba's np.random stream (Mersenne Twister, as numba/_random.c and
//! randomimpl.py): random(), standard_normal() with its cached second value,
//! randint(). Works directly on Numba's thread state (rnd_state_t, its
//! address from numba._helperlib.rnd_get_np_state_ptr), so Rust code draws
//! exactly the numbers the Numba kernels would have drawn, and Numba goes on
//! from where Rust stopped.

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908b0df;
const UPPER: u32 = 0x80000000;
const LOWER: u32 = 0x7fffffff;

/// numba/_random.c rnd_state_t.
#[repr(C)]
pub struct RndState {
    pub index: i32,
    pub mt: [u32; N],
    pub has_gauss: i32,
    pub gauss: f64,
    pub is_initialized: i32,
}

/// Random numbers drawn the Numba way, from a state it owns or borrows.
pub struct NumbaRng<'a> {
    pub st: &'a mut RndState,
}

impl RndState {
    /// A state seeded like np.random.seed(s) in Numba (numba_rnd_init).
    pub fn seeded(seed: u32) -> Box<Self> {
        let mut st = Box::new(RndState { index: N as i32, mt: [0; N], has_gauss: 0, gauss: 0.0, is_initialized: 1 });
        st.mt[0] = seed;
        for pos in 1..N {
            let prev = st.mt[pos - 1];
            st.mt[pos] = 1812433253u32.wrapping_mul(prev ^ (prev >> 30)).wrapping_add(pos as u32);
        }
        st
    }

    fn shuffle(&mut self) {
        let mt = &mut self.mt;
        let mag = |y: u32| if y & 1 != 0 { MATRIX_A } else { 0 };
        let mut i = 0;
        while i < N - M {
            let y = (mt[i] & UPPER) | (mt[i + 1] & LOWER);
            mt[i] = mt[i + M] ^ (y >> 1) ^ mag(y);
            i += 1;
        }
        while i < N - 1 {
            let y = (mt[i] & UPPER) | (mt[i + 1] & LOWER);
            mt[i] = mt[i + M - N] ^ (y >> 1) ^ mag(y);
            i += 1;
        }
        let y = (mt[N - 1] & UPPER) | (mt[0] & LOWER);
        mt[N - 1] = mt[M - 1] ^ (y >> 1) ^ mag(y);
    }
}

impl<'a> NumbaRng<'a> {
    /// # Safety
    /// `addr` must be the address of a live Numba rnd_state_t that nothing
    /// else uses while this borrow lives.
    pub unsafe fn from_addr(addr: usize) -> Self {
        NumbaRng { st: &mut *(addr as *mut RndState) }
    }

    #[inline]
    fn next_u32(&mut self) -> u32 {
        if self.st.index as u32 >= N as u32 {
            self.st.shuffle();
            self.st.index = 0;
        }
        let mut y = self.st.mt[self.st.index as usize];
        self.st.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^= y >> 18;
        y
    }

    /// np.random.random()
    #[inline]
    pub fn random(&mut self) -> f64 {
        let a = (self.next_u32() >> 5) as f64;
        let b = (self.next_u32() >> 6) as f64;
        (b + a * 67108864.0) / 9007199254740992.0
    }

    /// np.random.randint(n) for 0 < n < 2^32 (Numba's randrange: the low
    /// bits of one 32-bit draw, redrawn while too large).
    pub fn randint(&mut self, n: i64) -> i64 {
        if n == 1 {
            return 0;
        }
        let nbits = 64 - ((n - 1) as u64).leading_zeros();
        let mask: u32 = if nbits >= 32 { u32::MAX } else { (1u32 << nbits) - 1 };
        loop {
            let r = (self.next_u32() & mask) as i64;
            if r < n {
                return r;
            }
        }
    }

    /// np.random.standard_normal() / normal()
    pub fn normal(&mut self) -> f64 {
        if self.st.has_gauss != 0 {
            self.st.has_gauss = 0;
            return 0.0 + 1.0 * self.st.gauss;
        }
        let (mut x1, mut x2, mut r2);
        loop {
            x1 = 2.0 * self.random() - 1.0;
            x2 = 2.0 * self.random() - 1.0;
            r2 = x1 * x1 + x2 * x2;
            if r2 < 1.0 && r2 != 0.0 {
                break;
            }
        }
        let f = (-2.0 * r2.ln() / r2).sqrt();
        self.st.gauss = f * x1;
        self.st.has_gauss = 1;
        0.0 + 1.0 * (f * x2)
    }
}

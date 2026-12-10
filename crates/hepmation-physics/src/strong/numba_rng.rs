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
    /// numpy legacy random_interval(max): a uniform integer in [0, max]
    /// (RandomState.shuffle / permutation).
    pub fn interval(&mut self, max: u64) -> u64 {
        if max == 0 {
            return 0;
        }
        let mut mask = max;
        for sh in [1, 2, 4, 8, 16, 32] {
            mask |= mask >> sh;
        }
        assert!(max <= 0xffff_ffff);
        loop {
            let v = (self.next_u32() as u64) & mask;
            if v <= max {
                return v;
            }
        }
    }

    /// np.random.permutation(n) (legacy RandomState)
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut a: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = self.interval(i as u64) as usize;
            a.swap(i, j);
        }
        a
    }

    /// legacy_standard_exponential
    pub fn exponential(&mut self) -> f64 {
        -(1.0 - self.random()).ln()
    }

    /// legacy_standard_gamma
    pub fn gamma(&mut self, shape: f64) -> f64 {
        if shape == 1.0 {
            return self.exponential();
        }
        if shape == 0.0 {
            return 0.0;
        }
        if shape < 1.0 {
            loop {
                let u = self.random();
                let v = self.exponential();
                if u <= 1.0 - shape {
                    let x = crate::pymath::cpow(u, 1.0 / shape);
                    if x <= v {
                        return x;
                    }
                } else {
                    let y = -((1.0 - u) / shape).ln();
                    let x = crate::pymath::cpow(1.0 - shape + shape * y, 1.0 / shape);
                    if x <= v + y {
                        return x;
                    }
                }
            }
        }
        let b = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * b).sqrt();
        loop {
            let (mut x, mut v);
            loop {
                x = self.normal();
                v = 1.0 + c * x;
                if v > 0.0 {
                    break;
                }
            }
            v = v * v * v;
            let u = self.random();
            if u < 1.0 - 0.0331 * (x * x) * (x * x) {
                return b * v;
            }
            if u.ln() < 0.5 * x * x + b * (1.0 - v + v.ln()) {
                return b * v;
            }
        }
    }

    /// np.random.beta(a, b) (legacy)
    pub fn beta(&mut self, a: f64, b: f64) -> f64 {
        if a <= 1.0 && b <= 1.0 {
            loop {
                let u = self.random();
                let v = self.random();
                let x = crate::pymath::cpow(u, 1.0 / a);
                let y = crate::pymath::cpow(v, 1.0 / b);
                let xpy = x + y;
                if xpy <= 1.0 && u + v > 0.0 {
                    if xpy > 0.0 {
                        return x / xpy;
                    }
                    let mut logx = u.ln() / a;
                    let mut logy = v.ln() / b;
                    let logm = if logx > logy { logx } else { logy };
                    logx -= logm;
                    logy -= logm;
                    return (logx - (logx.exp() + logy.exp()).ln()).exp();
                }
            }
        }
        let ga = self.gamma(a);
        let gb = self.gamma(b);
        ga / (ga + gb)
    }

    /// np.random.poisson(lam) (legacy: PTRS above 10, multiplication below)
    pub fn poisson(&mut self, lam: f64) -> i64 {
        if lam >= 10.0 {
            let slam = lam.sqrt();
            let loglam = lam.ln();
            let b = 0.931 + 2.53 * slam;
            let a = -0.059 + 0.02483 * b;
            let invalpha = 1.1239 + 1.1328 / (b - 3.4);
            let vr = 0.9277 - 3.6224 / (b - 2.0);
            loop {
                let u = self.random() - 0.5;
                let v = self.random();
                let us = 0.5 - u.abs();
                let k = ((2.0 * a / us + b) * u + lam + 0.43).floor() as i64;
                if us >= 0.07 && v <= vr {
                    return k;
                }
                if k < 0 || (us < 0.013 && v > us) {
                    continue;
                }
                if v.ln() + invalpha.ln() - (a / (us * us) + b).ln() <= -lam + k as f64 * loglam - loggam(k as f64 + 1.0) {
                    return k;
                }
            }
        }
        if lam == 0.0 {
            return 0;
        }
        let enlam = (-lam).exp();
        let mut x = 0;
        let mut prod = 1.0;
        loop {
            prod *= self.random();
            if prod > enlam {
                x += 1;
            } else {
                return x;
            }
        }
    }
}

/// numpy's random_loggam
fn loggam(x: f64) -> f64 {
    const A: [f64; 10] = [
        8.333333333333333e-02, -2.777777777777778e-03, 7.936507936507937e-04, -5.952380952380952e-04,
        8.417508417508418e-04, -1.917526917526918e-03, 6.410256410256410e-03, -2.955065359477124e-02,
        1.796443723688307e-01, -1.39243221690590e+00,
    ];
    if x == 1.0 || x == 2.0 {
        return 0.0;
    }
    let n = if x < 7.0 { (7.0 - x) as i64 } else { 0 };
    let mut x0 = x + n as f64;
    let x2 = (1.0 / x0) * (1.0 / x0);
    let xp = 2.0 * std::f64::consts::PI;
    let mut gl0 = A[9];
    for k in (0..9).rev() {
        gl0 *= x2;
        gl0 += A[k];
    }
    let mut gl = gl0 / x0 + 0.5 * xp.ln() + (x0 - 0.5) * x0.ln() - x0;
    if x < 7.0 {
        for _ in 1..=n {
            gl -= (x0 - 1.0).ln();
            x0 -= 1.0;
        }
    }
    gl
}

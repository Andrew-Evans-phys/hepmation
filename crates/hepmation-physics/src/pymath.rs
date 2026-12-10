//! Python's float arithmetic where it differs from Rust's: `%` takes the
//! divisor's sign and `//` rounds toward minus infinity (CPython float_rem and
//! float_floor_div, which Numba follows), so grids and wrapping match the
//! Python engine exactly.

/// Python's `a % b` for floats.
#[inline]
pub fn pymod(a: f64, b: f64) -> f64 {
    let m = a % b;
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) {
            return m + b;
        }
        m
    } else {
        0.0f64.copysign(b)
    }
}

/// Python's `a // b` for floats.
#[inline]
pub fn pyfloordiv(a: f64, b: f64) -> f64 {
    let mut m = a % b;
    let mut div = (a - m) / b;
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) {
            m += b;
            div -= 1.0;
        }
    }
    let _ = m;
    if div != 0.0 {
        let mut fl = div.floor();
        if div - fl > 0.5 {
            fl += 1.0;
        }
        fl
    } else {
        0.0f64.copysign(a / b)
    }
}

/// Minimum-image difference in a periodic box of length l.
#[inline]
pub fn wrap(d: f64, l: f64) -> f64 {
    let h = 0.5 * l;
    if d > h {
        d - l
    } else if d < -h {
        d + l
    } else {
        d
    }
}

/// Minimum-image depth difference; the world is flat when depth <= 0.
#[inline]
pub fn wrapz(d: f64, depth: f64) -> f64 {
    if depth <= 0.0 {
        0.0
    } else {
        wrap(d, depth)
    }
}

/// Depth back into [0, depth) (0 in a flat world).
#[inline]
pub fn modz(z: f64, depth: f64) -> f64 {
    if depth <= 0.0 {
        return 0.0;
    }
    let z = pymod(z, depth);
    if z >= depth {
        z - depth
    } else {
        z
    }
}

/// CPython's built-in `sum()` of Python floats (3.12+: Neumaier's compensated
/// summation), so sums of Python floats match the Python engine exactly.
/// (A sum over numpy scalars is plain left-to-right addition instead.)
pub fn py_sum<I: IntoIterator<Item = f64>>(it: I) -> f64 {
    let mut f = 0.0f64;
    let mut c = 0.0f64;
    for x in it {
        let t = f + x;
        if f.abs() >= x.abs() {
            c += (f - t) + x;
        } else {
            c += (x - t) + f;
        }
        f = t;
    }
    if c != 0.0 && c.is_finite() {
        f += c;
    }
    f
}

/// numpy's sum of a contiguous float64 array (its pairwise summation: eight
/// running sums per block of at most 128, larger arrays split in halves at a
/// multiple of 8), so sums match `arr.sum()` to the last bit.
pub fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &v in a {
            res += v;
        }
        res
    } else if n <= 128 {
        let mut r = [0.0f64; 8];
        r.copy_from_slice(&a[..8]);
        let m = n - n % 8;
        let mut i = 8;
        while i < m {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        np_sum(&a[..n2]) + np_sum(&a[n2..])
    }
}

/// The C library's pow, kept opaque so the compiler cannot turn pow(x, 2)
/// into x * x (CPython's and numpy's scalar `**` call it).
pub fn cpow(x: f64, y: f64) -> f64 {
    extern "C" {
        fn pow(x: f64, y: f64) -> f64;
    }
    // SAFETY: a pure libm function
    unsafe { pow(x, std::hint::black_box(y)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_semantics() {
        assert_eq!(pymod(-1.0, 3.0), 2.0);
        assert_eq!(pymod(1.0, -3.0), -2.0);
        assert_eq!(pymod(-0.0, 3.0), 0.0);
        assert_eq!(pyfloordiv(7.0, 2.0), 3.0);
        assert_eq!(pyfloordiv(-7.0, 2.0), -4.0);
        assert_eq!(pyfloordiv(400.0, 16.0), 25.0);
        assert_eq!(pyfloordiv(0.3, 0.1), 2.0);
    }
}

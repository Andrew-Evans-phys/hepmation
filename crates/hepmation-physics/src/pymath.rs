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

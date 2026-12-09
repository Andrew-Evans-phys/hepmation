//! Numba's argsort (numba/misc/quicksort.py: quicksort with median-of-three
//! pivots, insertion sort below 15 items). It is not stable, so where the
//! Python engine sums a hadron's members in argsort order, the same order is
//! needed here to give the same sums.

const SMALL_QUICKSORT: isize = 15;

fn insertion_sort<T: PartialOrd + Copy>(a: &[T], r: &mut [usize], low: isize, high: isize) {
    if high <= low {
        return;
    }
    for i in (low + 1)..=high {
        let k = r[i as usize];
        let v = a[k];
        let mut j = i;
        while j > low && v < a[r[(j - 1) as usize]] {
            r[j as usize] = r[(j - 1) as usize];
            j -= 1;
        }
        r[j as usize] = k;
    }
}

fn partition<T: PartialOrd + Copy>(a: &[T], r: &mut [usize], low: isize, high: isize) -> isize {
    let (l, h) = (low as usize, high as usize);
    let mid = ((low + high) >> 1) as usize;
    if a[r[mid]] < a[r[l]] {
        r.swap(l, mid);
    }
    if a[r[h]] < a[r[mid]] {
        r.swap(h, mid);
    }
    if a[r[mid]] < a[r[l]] {
        r.swap(l, mid);
    }
    let pivot = a[r[mid]];
    r.swap(h, mid);
    let mut i = low;
    let mut j = high - 1;
    loop {
        while i < high && a[r[i as usize]] < pivot {
            i += 1;
        }
        while j >= low && pivot < a[r[j as usize]] {
            j -= 1;
        }
        if i >= j {
            break;
        }
        r.swap(i as usize, j as usize);
        i += 1;
        j -= 1;
    }
    r.swap(i as usize, h);
    i
}

/// Indices that sort `a`, in exactly the order Numba's np.argsort gives.
pub fn argsort_numba<T: PartialOrd + Copy>(a: &[T], r: &mut Vec<usize>) {
    r.clear();
    r.extend(0..a.len());
    if a.len() < 2 {
        return;
    }
    let mut stack: Vec<(isize, isize)> = Vec::with_capacity(100);
    stack.push((0, a.len() as isize - 1));
    while let Some((mut low, mut high)) = stack.pop() {
        while high - low >= SMALL_QUICKSORT {
            let i = partition(a, r, low, high);
            if high - i > i - low {
                if high > i {
                    stack.push((i + 1, high));
                }
                high = i - 1;
            } else {
                if i > low {
                    stack.push((low, i - 1));
                }
                low = i + 1;
            }
        }
        insertion_sort(a, r, low, high);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sorts() {
        let mut s = 12345u64;
        let a: Vec<i64> = (0..1000)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 33) % 40) as i64 - 5
            })
            .collect();
        let mut r = Vec::new();
        argsort_numba(&a, &mut r);
        for w in r.windows(2) {
            assert!(a[w[0]] <= a[w[1]]);
        }
    }
}

const Q: i64 = 17;
const W: i64 = 4;

fn pow(omega: i64) -> i64 {
    return (omega * omega).rem_euclid(Q);
}

fn pow_n(omega: i64, n: usize) -> i64 {
    let mut result = 1;
    for _ in 0..n {
        result = (result * omega).rem_euclid(Q);
    }
    result
}

/// Bit-reversal permutation, in place.
///
/// Rearranges `result` so that `result[i]` holds the value that was
/// originally at index `rev(i)`, where `rev` reverses the `log₂(n)` bits of
/// the index. This is the ordering the recursive decimation-in-time NTT
/// produces implicitly; applying it first lets the iterative version run
/// bottom-up.
///
/// The trick: `j` is a counter that increments in *bit-reversed* order, so
/// `j == rev(i)` holds when the loop reaches `i`. Plain binary addition
/// carries from the least significant bit upward; in reversed order the
/// carry propagates from the *most* significant bit downward. `bit` walks
/// those bits:
///   - `while j & bit != 0` clears every set bit it meets (the carry),
///   - the final `j ^= bit` sets the first 0 bit it reaches (the increment).
/// The `i < j` guard makes each pair swap exactly once.
fn bit_reverse_permute(result: &mut [i64]) {
    let n = result.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            result.swap(i, j);
        }
    }
}

/// Cooley-Tukey (decimation-in-time) NTT.
///
/// Computes `b[k] = Σᵢ a[i]·ω^(i·k) mod Q` in `O(n log n)`.
///
/// Steps:
/// 1. Base case: a length-1 list is its own transform.
/// 2. Split into the even-indexed (`a[0], a[2], …`) and odd-indexed
///    (`a[1], a[3], …`) subsequences.
/// 3. Recurse on each half with `ω²` as the root (a primitive n/2-th root).
/// 4. Butterfly combine for `i in 0..n/2` with twiddle factor `w = ω^i`:
///      result[i]     = even[i] + w·odd[i]
///      result[i+n/2] = even[i] − w·odd[i]
///    All arithmetic is reduced mod Q.
pub fn ntt(a: &[i64], omega: i64) -> Vec<i64> {
    let n = a.len();
    if n == 1 {
        return a.to_vec();
    }

    let mut even = a.iter().step_by(2).map(|x| x.clone()).collect::<Vec<_>>();
    even = ntt(&even, pow(omega));
    let mut odd = a
        .iter()
        .skip(1)
        .step_by(2)
        .map(|x| x.clone())
        .collect::<Vec<_>>();
    odd = ntt(&odd, pow(omega));

    let mut result = vec![0; n];
    let mut w = 1;

    for i in 0..n / 2 {
        result[i] = (even[i] + w * odd[i]).rem_euclid(Q);
        result[i + n / 2] = (even[i] - w * odd[i]).rem_euclid(Q);
        w = w * omega % Q;
    }
    result
}

/// Iterative NTT, equivalent to `ntt(a, W)`.
///
/// The iterative radix-2 Cooley-Tukey runs bottom-up instead of top-down:
///
/// 1. Bit-reversal permutation of the input indices, so the outputs of the
///    recursive splitting land in the right array slots.
/// 2. For each stage size `len = 2, 4, …, n`, process every block of `len`
///    elements. Each block needs the primitive `len`-th root of unity,
///    `wlen = W^(n/len)`, since `W` is a primitive `n`-th root.
/// 3. Inside a block, run the same butterfly as the recursive version, with
///    twiddle `w = wlen^j` stepping through the block.
///
/// After `log₂(n)` stages the result is the transform of `a`.
pub fn ntt_iterative(a: &[i64]) -> Vec<i64> {
    let n = a.len();
    let mut result = a.to_vec();
    bit_reverse_permute(&mut result);

    let mut len = 2;
    while len <= n {
        let wlen = pow_n(W, n / len);
        for i in (0..n).step_by(len) {
            let mut w = 1;
            for j in 0..len / 2 {
                let u = result[i + j];
                let v = (result[i + j + len / 2] * w).rem_euclid(Q);
                result[i + j] = (u + v).rem_euclid(Q);
                result[i + j + len / 2] = (u - v).rem_euclid(Q);
                w = (w * wlen).rem_euclid(Q);
            }
        }
        len *= 2;
    }
    result
}

fn mod_inv(x: i64) -> i64 {
    let mut b = x.rem_euclid(Q);
    let mut e = Q - 2;
    let mut r = 1;
    while e > 0 {
        if e & 1 == 1 {
            r = (r * b).rem_euclid(Q);
        }
        b = (b * b).rem_euclid(Q);
        e >>= 1;
    }
    r
}

/// Inverse NTT. Since `F(ω)·F(ω⁻¹) = n·I`, it is the forward transform
/// run with the inverse root `ω⁻¹`, followed by a scale of `1/n`:
///
/// 1. Bit-reversal permutation (same as the forward transform).
/// 2. Butterfly stages with root `W⁻¹` (the modular inverse of `W`).
///    Twiddles `w = (W⁻¹)^(n/len)^j` per stage/block, i.e. the conjugate
///    version of the forward pass.
/// 3. Multiply every entry by `n⁻¹ mod Q` to undo the `n` factor that both
///    the forward and inverse transforms introduce.
///
/// Yields `inverse_ntt(ntt(a, W)) == a`.
pub fn inverse_ntt(a: &[i64]) -> Vec<i64> {
    let n = a.len();
    let mut result = a.to_vec();
    bit_reverse_permute(&mut result);

    let w_inv = mod_inv(W);
    let mut len = 2;
    while len <= n {
        let wlen = pow_n(w_inv, n / len);
        for i in (0..n).step_by(len) {
            let mut w = 1;
            for j in 0..len / 2 {
                let u = result[i + j];
                let v = (result[i + j + len / 2] * w).rem_euclid(Q);
                result[i + j] = (u + v).rem_euclid(Q);
                result[i + j + len / 2] = (u - v).rem_euclid(Q);
                w = (w * wlen).rem_euclid(Q);
            }
        }
        len *= 2;
    }

    let n_inv = mod_inv(n as i64);
    for x in &mut result {
        *x = (*x * n_inv).rem_euclid(Q);
    }
    result
}

/// Polynomial multiplication `a·b mod Q`, `O(k log k)` via the convolution
/// theorem: pointwise products in the frequency domain equal convolution in
/// the time domain.
///
/// Steps:
/// 1. The product has degree `k = |a|+|b|−1`; pad to the next power of two
///    `n ≥ k` so NTT of size `n` can be used.
/// 2. Guard: NTT requires `W` to be a primitive `n`-th root (`W^n ≡ 1`).
///    If not (e.g. `k` too large for this field), fall back to naive
///    `O(k²)` convolution with accumulated sums.
/// 3. Forward NTT of both padded polynomials, pointwise-multiply, then
///    inverse NTT to get the full cyclic convolution.
/// 4. Truncate the length-`n` result to the first `k` coefficients.
pub fn fast_poly_mult(a: &[i64], b: &[i64]) -> Vec<i64> {
    let k = a.len() + b.len() - 1;
    let mut n = 1;
    while n < k {
        n *= 2;
    }

    if pow_n(W, n) != 1 {
        let mut result = vec![0; k];
        for (i, &x) in a.iter().enumerate() {
            for (j, &y) in b.iter().enumerate() {
                result[i + j] = (result[i + j] + x * y).rem_euclid(Q);
            }
        }
        return result;
    }

    let mut fa = a.to_vec();
    let mut fb = b.to_vec();
    fa.resize(n, 0);
    fb.resize(n, 0);

    let fa = ntt(&fa, W);
    let fb = ntt(&fb, W);

    let mut fc = vec![0; n];

    // Pointwise multiplication in the frequency domain.
    for i in 0..n {
        fc[i] = (fa[i] * fb[i]).rem_euclid(Q);
    }

    inverse_ntt(&fc)[..k].to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ntt() {
        let a = vec![1, 2, 3, 4];
        let b = ntt(&a, W);
        assert_eq!(b, vec![10, 7, 15, 6]);
    }

    #[test]
    fn test_ntt_iterative_matches_recursive() {
        let a = vec![1, 2, 3, 4];
        assert_eq!(ntt_iterative(&a), ntt(&a, W));
    }

    #[test]
    fn test_inverse_ntt_roundtrip() {
        let a = vec![1, 2, 3, 4];
        assert_eq!(inverse_ntt(&ntt(&a, W)), a);
    }

    #[test]
    fn test_fast_poly_mult() {
        let a = vec![1, 2];
        let b = vec![3, 4];
        assert_eq!(fast_poly_mult(&a, &b), vec![3, 10, 8]);
    }
}

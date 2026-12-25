//! FIPS 204 `ExpandA` implementation for ML-DSA.
//!
//! Expands a 32-byte public seed `rho` into the `k × l` NTT-domain matrix
//! `A_hat ∈ T_q^{k × l}` using SHAKE128 and rejection sampling, following
//! NIST FIPS 204 Algorithms 14 (`CoeffFromThreeBytes`), 30 (`RejNTTPoly`),
//! and 32 (`ExpandA`).

use sha3::Shake128;
use sha3::digest::{ExtendableOutput, Update, XofReader};

/// Polynomial degree `n` for ML-DSA (`R_q = Z_q[x] / (x^256 + 1)`).
pub const N: usize = 256;

/// Prime modulus `q = 2^23 - 2^13 + 1` for ML-DSA.
pub const Q: u32 = 8_380_417;

/// Byte length of the public matrix seed `rho`.
pub const RHO_BYTES: usize = 32;

/// A polynomial in the NTT domain `T_q`, with `N` coefficients in `[0, Q)`.
pub type NttPoly = [u32; N];

/// A `k × l` matrix of NTT-domain polynomials indexed as `mat[row][col]`.
pub type NttPolyMat = Vec<Vec<NttPoly>>;

/// Standardized FIPS 204 ML-DSA parameter sets and their `(k, l)` matrix dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlDsaParameterSet {
    /// ML-DSA-44: `k = 4`, `l = 4`.
    MlDsa44,
    /// ML-DSA-65: `k = 6`, `l = 5`.
    MlDsa65,
    /// ML-DSA-87: `k = 8`, `l = 7`.
    MlDsa87,
}

impl MlDsaParameterSet {
    /// Returns the `(k, l)` matrix dimensions `(rows, cols)` for this parameter set.
    pub const fn matrix_dims(self) -> (usize, usize) {
        match self {
            Self::MlDsa44 => (4, 4),
            Self::MlDsa65 => (6, 5),
            Self::MlDsa87 => (8, 7),
        }
    }
}

/// FIPS 204 Algorithm 14: `CoeffFromThreeBytes(b0, b1, b2)`.
///
/// Clears the most significant bit of `b2` to form a 23-bit little-endian integer
/// and accepts it if it is strictly less than `Q`.
pub fn coeff_from_three_bytes(b0: u8, b1: u8, b2: u8) -> Option<u32> {
    let b2_masked = b2 & 0x7f;
    let z = u32::from(b0) | (u32::from(b1) << 8) | (u32::from(b2_masked) << 16);
    // each item in matrix should be less than Q or the prime value, otherwise it will be rejected
    (z < Q).then_some(z)
}

/// FIPS 204 Algorithm 30: `RejNTTPoly(rho_prime)`.
///
/// Samples a uniform polynomial in `T_q` (coefficients in `[0, Q)`) by performing
/// rejection sampling on the SHAKE128 output stream of `rho_prime`.
pub fn rej_ntt_poly(rho_prime: &[u8]) -> NttPoly {
    // we choose the skake hash function because
    // 因为 SHAKE 属于 XOF（Extendable Output Function，可扩展输出函数），能够根据输入生成任意长度的伪随机输出
    // 还有确定性 和 效率高的特点
    let mut hasher = Shake128::default();
    hasher.update(rho_prime);
    let mut reader = hasher.finalize_xof();

    let mut coeffs = [0u32; N];
    let mut j = 0;
    let mut buf = [0u8; 3];

    while j < N {
        // read a new value from hash function
        reader.read(&mut buf);
        if let Some(c) = coeff_from_three_bytes(buf[0], buf[1], buf[2]) {
            coeffs[j] = c;
            j += 1;
        }
    }

    coeffs
}

/// FIPS 204 Algorithm 32: `ExpandA(rho)`.
///
/// Generates the `k × l` NTT-domain matrix `A_hat` from the 32-byte seed `rho`.
/// For entry `(r, s)` with `0 <= r < k` and `0 <= s < l`, the XOF seed is
/// `rho || IntegerToBytes(s, 1) || IntegerToBytes(r, 1)` (column index first).
pub fn expand_a(rho: &[u8; RHO_BYTES], k: usize, l: usize) -> NttPolyMat {
    // 256 bits seed to generate a matrix
    assert!(
        k <= 256 && l <= 256,
        "matrix dimensions ({k}, {l}) exceed 1-byte FIPS 204 domain-separation indices"
    );

    let mut matrix = Vec::with_capacity(k);
    let mut rho_prime = [0u8; RHO_BYTES + 2];
    // copy from the same value the seed
    rho_prime[..RHO_BYTES].copy_from_slice(rho);

    for r in 0..k {
        let mut row = Vec::with_capacity(l);
        for s in 0..l {
            // FIPS 204 Algorithm 32 appends column index `s` before row index `r`.
            rho_prime[RHO_BYTES] = s as u8;
            rho_prime[RHO_BYTES + 1] = r as u8;
            row.push(rej_ntt_poly(&rho_prime));
        }
        matrix.push(row);
    }

    matrix
}

/// Convenience wrapper around [`expand_a`] for a standardized [`MlDsaParameterSet`].
pub fn expand_a_for_param_set(rho: &[u8; RHO_BYTES], params: MlDsaParameterSet) -> NttPolyMat {
    let (k, l) = params.matrix_dims();
    expand_a(rho, k, l)
}

#[cfg(test)]
mod tests {
    use super::*;
    use pqcrypto_mldsa::mldsa44;
    use pqcrypto_traits::sign::{PublicKey as _, SecretKey as _};

    const Q_U64: u64 = Q as u64;
    const ZETA: u64 = 1753;
    /// `256^{-1} mod Q`: since `Q = 256 * 32736 + 1`, `-32736 ≡ 8_347_681 (mod Q)`.
    const INV_N: u64 = 8_347_681;

    fn mod_pow(mut base: u64, mut exp: u64) -> u64 {
        let mut acc = 1u64;
        while exp > 0 {
            if exp & 1 == 1 {
                acc = (acc * base) % Q_U64;
            }
            base = (base * base) % Q_U64;
            exp >>= 1;
        }
        acc
    }

    fn ntt_zetas() -> [u64; N] {
        let mut zetas = [0u64; N];
        for (i, slot) in zetas.iter_mut().enumerate() {
            let br = (i as u8).reverse_bits() as u64;
            *slot = mod_pow(ZETA, br);
        }
        zetas
    }

    fn ntt(a: &mut [u32; N], zetas: &[u64; N]) {
        let mut k = 0usize;
        let mut len = 128usize;
        while len > 0 {
            let mut start = 0usize;
            while start < N {
                k += 1;
                let zeta = zetas[k];
                for j in start..start + len {
                    let t = (zeta * u64::from(a[j + len])) % Q_U64;
                    let aj = u64::from(a[j]);
                    a[j + len] = ((aj + Q_U64 - t) % Q_U64) as u32;
                    a[j] = ((aj + t) % Q_U64) as u32;
                }
                start += 2 * len;
            }
            len >>= 1;
        }
    }

    fn inv_ntt(a: &mut [u32; N], zetas: &[u64; N]) {
        let mut k = N;
        let mut len = 1usize;
        while len < N {
            let mut start = 0usize;
            while start < N {
                k -= 1;
                let zeta = Q_U64 - zetas[k];
                for j in start..start + len {
                    let t = u64::from(a[j]);
                    let ajl = u64::from(a[j + len]);
                    a[j] = ((t + ajl) % Q_U64) as u32;
                    a[j + len] = (zeta * ((t + Q_U64 - ajl) % Q_U64) % Q_U64) as u32;
                }
                start += 2 * len;
            }
            len <<= 1;
        }
        for coeff in a.iter_mut() {
            *coeff = ((u64::from(*coeff) * INV_N) % Q_U64) as u32;
        }
    }

    fn unpack_eta2(bytes: &[u8]) -> [u32; N] {
        const ETA: i64 = 2;
        let mut out = [0u32; N];
        for i in 0..N / 8 {
            let b0 = bytes[3 * i] as u32;
            let b1 = bytes[3 * i + 1] as u32;
            let b2 = bytes[3 * i + 2] as u32;
            let vals = [
                b0 & 7,
                (b0 >> 3) & 7,
                ((b0 >> 6) | (b1 << 2)) & 7,
                (b1 >> 1) & 7,
                (b1 >> 4) & 7,
                ((b1 >> 7) | (b2 << 1)) & 7,
                (b2 >> 2) & 7,
                (b2 >> 5) & 7,
            ];
            for (k, v) in vals.into_iter().enumerate() {
                let signed = ETA - i64::from(v);
                out[8 * i + k] = signed.rem_euclid(i64::from(Q)) as u32;
            }
        }
        out
    }

    fn unpack_t1(bytes: &[u8]) -> [u32; N] {
        let mut out = [0u32; N];
        for i in 0..N / 4 {
            let b0 = bytes[5 * i] as u32;
            let b1 = bytes[5 * i + 1] as u32;
            let b2 = bytes[5 * i + 2] as u32;
            let b3 = bytes[5 * i + 3] as u32;
            let b4 = bytes[5 * i + 4] as u32;
            out[4 * i] = (b0 | (b1 << 8)) & 0x3ff;
            out[4 * i + 1] = ((b1 >> 2) | (b2 << 6)) & 0x3ff;
            out[4 * i + 2] = ((b2 >> 4) | (b3 << 4)) & 0x3ff;
            out[4 * i + 3] = ((b3 >> 6) | (b4 << 2)) & 0x3ff;
        }
        out
    }

    fn unpack_t0(bytes: &[u8]) -> [u32; N] {
        const HALF_D: i64 = 1 << 12;
        let mut out = [0u32; N];
        for i in 0..N / 8 {
            let a = &bytes[13 * i..13 * (i + 1)];
            let raw = [
                (a[0] as u32 | ((a[1] as u32) << 8)) & 0x1fff,
                (((a[1] as u32) >> 5) | ((a[2] as u32) << 3) | ((a[3] as u32) << 11)) & 0x1fff,
                (((a[3] as u32) >> 2) | ((a[4] as u32) << 6)) & 0x1fff,
                (((a[4] as u32) >> 7) | ((a[5] as u32) << 1) | ((a[6] as u32) << 9)) & 0x1fff,
                (((a[6] as u32) >> 4) | ((a[7] as u32) << 4) | ((a[8] as u32) << 12)) & 0x1fff,
                (((a[8] as u32) >> 1) | ((a[9] as u32) << 7)) & 0x1fff,
                (((a[9] as u32) >> 6) | ((a[10] as u32) << 2) | ((a[11] as u32) << 10)) & 0x1fff,
                (((a[11] as u32) >> 3) | ((a[12] as u32) << 5)) & 0x1fff,
            ];
            for (k, v) in raw.into_iter().enumerate() {
                let signed = HALF_D - i64::from(v);
                out[8 * i + k] = signed.rem_euclid(i64::from(Q)) as u32;
            }
        }
        out
    }

    #[test]
    fn test_coeff_from_three_bytes_boundaries() {
        // Zero and MSB masking.
        assert_eq!(coeff_from_three_bytes(0x00, 0x00, 0x00), Some(0));
        assert_eq!(coeff_from_three_bytes(0x00, 0x00, 0x80), Some(0));

        // Q - 1 = 8_380_416 = 0x7fe000 -> accepted, even with bit 7 of b2 set.
        assert_eq!(coeff_from_three_bytes(0x00, 0xe0, 0x7f), Some(Q - 1));
        assert_eq!(coeff_from_three_bytes(0x00, 0xe0, 0xff), Some(Q - 1));

        // Q = 8_380_417 = 0x7fe001 and larger -> rejected.
        assert_eq!(coeff_from_three_bytes(0x01, 0xe0, 0x7f), None);
        assert_eq!(coeff_from_three_bytes(0x01, 0xe0, 0xff), None);
        assert_eq!(coeff_from_three_bytes(0xff, 0xff, 0x7f), None);
        assert_eq!(coeff_from_three_bytes(0xff, 0xff, 0xff), None);
    }

    #[test]
    fn test_expand_a_dimensions_and_range() {
        let rho = [0x42u8; RHO_BYTES];
        for param_set in [
            MlDsaParameterSet::MlDsa44,
            MlDsaParameterSet::MlDsa65,
            MlDsaParameterSet::MlDsa87,
        ] {
            let (k, l) = param_set.matrix_dims();
            let a = expand_a_for_param_set(&rho, param_set);
            assert_eq!(a.len(), k);
            for row in &a {
                assert_eq!(row.len(), l);
                for poly in row {
                    assert!(poly.iter().all(|&c| c < Q));
                }
            }
        }
    }

    #[test]
    fn test_expand_a_deterministic_and_domain_separated() {
        let rho1 = [0x11u8; RHO_BYTES];
        let mut rho2 = rho1;
        rho2[31] ^= 0x01;

        let a1 = expand_a(&rho1, 4, 4);
        let a1_again = expand_a(&rho1, 4, 4);
        let a2 = expand_a(&rho2, 4, 4);

        assert_eq!(a1, a1_again);
        assert_ne!(a1, a2);
        // Ensures (s, r) order is preserved rather than symmetric or swapped.
        assert_ne!(a1[0][1], a1[1][0]);
    }

    #[test]
    fn test_expand_a_matches_pqcrypto_mldsa44_keygen() {
        // Cross-check ExpandA against a real FIPS 204 ML-DSA-44 keypair by
        // verifying the KeyGen identity: t1 * 2^13 + t0 == NTT^-1(A_hat * NTT(s1)) + s2 (mod Q).
        let (pk, sk) = mldsa44::keypair();
        let pk_bytes = pk.as_bytes();
        let sk_bytes = sk.as_bytes();

        let rho: [u8; RHO_BYTES] = pk_bytes[..RHO_BYTES].try_into().unwrap();
        assert_eq!(&sk_bytes[..RHO_BYTES], &rho);

        let a_hat = expand_a_for_param_set(&rho, MlDsaParameterSet::MlDsa44);
        let zetas = ntt_zetas();

        // sk layout for ML-DSA-44: rho(32) || K(32) || tr(64) || s1(4*96) || s2(4*96) || t0(4*416)
        let s1_offset = 32 + 32 + 64;
        let s2_offset = s1_offset + 4 * 96;
        let t0_offset = s2_offset + 4 * 96;

        let mut s1_hat = [[0u32; N]; 4];
        for j in 0..4 {
            let mut poly = unpack_eta2(&sk_bytes[s1_offset + j * 96..s1_offset + (j + 1) * 96]);
            ntt(&mut poly, &zetas);
            s1_hat[j] = poly;
        }

        for i in 0..4 {
            let mut acc = [0u32; N];
            for j in 0..4 {
                for coeff_idx in 0..N {
                    let prod = (u64::from(a_hat[i][j][coeff_idx])
                        * u64::from(s1_hat[j][coeff_idx]))
                        % Q_U64;
                    acc[coeff_idx] = ((u64::from(acc[coeff_idx]) + prod) % Q_U64) as u32;
                }
            }
            inv_ntt(&mut acc, &zetas);

            let s2_i = unpack_eta2(&sk_bytes[s2_offset + i * 96..s2_offset + (i + 1) * 96]);
            let t1_i = unpack_t1(&pk_bytes[32 + i * 320..32 + (i + 1) * 320]);
            let t0_i = unpack_t0(&sk_bytes[t0_offset + i * 416..t0_offset + (i + 1) * 416]);

            for coeff_idx in 0..N {
                let computed = (acc[coeff_idx] + s2_i[coeff_idx]) % Q;
                let expected = ((t1_i[coeff_idx] << 13) + t0_i[coeff_idx]) % Q;
                assert_eq!(computed, expected, "mismatch at row {i}, coeff {coeff_idx}");
            }
        }
    }

    #[test]
    fn test_zeta() {
        let result = mod_pow(ZETA, 256);
        assert_eq!(result, Q as u64 - 1);
    }
}

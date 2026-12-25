//! FIPS 204 `ExpandS` implementation for ML-DSA.
//!
//! Expands a 64-byte private seed `rho_prime` into the pair of short secret
//! polynomial vectors `(s1, s2) ∈ R_q^l × R_q^k` using SHAKE256 and nibble-wise
//! rejection sampling, following NIST FIPS 204 Algorithms 15
//! (`CoeffFromHalfByte`), 31 (`RejBoundedPoly`), and 33 (`ExpandS`).

use sha3::Shake256;
use sha3::digest::{ExtendableOutput, Update, XofReader};

use crate::dsa::expand_a::{MlDsaParameterSet, N};

/// Byte length of the private secret-expansion seed `rho_prime` (`ρ'` in FIPS 204).
pub const RHO_PRIME_BYTES: usize = 64;

/// A polynomial in `R_q = Z_q[x] / (x^256 + 1)` with small signed coefficients
/// bounded in `[-eta, eta]` (`eta ∈ {2, 4}`).
///
/// Using `i8` keeps storage compact while covering all standardized bounds.
pub type BoundedPoly = [i8; N];

/// A vector of short polynomials in `R_q^l` or `R_q^k`.
pub type BoundedPolyVec = Vec<BoundedPoly>;

/// Output of FIPS 204 `ExpandS`: the two secret polynomial vectors `(s1, s2)`
/// used in ML-DSA key generation (`t = A·s1 + s2`).
///
/// - `s1` has module dimension `l` (columns of `A`).
/// - `s2` has module dimension `k` (rows of `A`).
/// - Every coefficient of every polynomial in `s1` and `s2` lies in `[-eta, eta]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SecretVectors {
    /// Short secret vector `s1 ∈ R_q^l`.
    pub s1: BoundedPolyVec,
    /// Short secret vector `s2 ∈ R_q^k`.
    pub s2: BoundedPolyVec,
}

/// Standardized FIPS 204 secret-key coefficient bound `η` (`eta`).
///
/// ML-DSA restricts `η` to `{2, 4}` so that each 4-bit nibble from SHAKE256
/// can be mapped uniformly onto `[-η, η]` via rejection sampling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Eta {
    /// Coefficients in `[-2, 2]` (used by ML-DSA-44 and ML-DSA-87).
    Two = 2,
    /// Coefficients in `[-4, 4]` (used by ML-DSA-65).
    Four = 4,
}

impl Eta {
    /// Returns the numeric bound `η` as an `i8`.
    pub const fn as_i8(self) -> i8 {
        self as i8
    }

    /// Returns the standardized `η` for a given [`MlDsaParameterSet`].
    pub const fn from_param_set(params: MlDsaParameterSet) -> Self {
        match params {
            MlDsaParameterSet::MlDsa44 | MlDsaParameterSet::MlDsa87 => Self::Two,
            MlDsaParameterSet::MlDsa65 => Self::Four,
        }
    }
}

/// FIPS 204 Algorithm 15: `CoeffFromHalfByte(b)`.
///
/// Maps a 4-bit nibble `b ∈ [0, 15]` uniformly into `[-eta, eta]`, returning
/// `None` (`⊥`) when `b` falls in the rejection region:
/// - For `eta = 2`: accepts `b < 15` (15 values = `3 × 5`), returning `2 - (b mod 5)`.
/// - For `eta = 4`: accepts `b < 9` (9 values = `1 × 9`), returning `4 - b`.
pub fn coeff_from_half_byte(b: u8, eta: Eta) -> Option<i8> {
    match eta {
        Eta::Two if b < 15 => Some(2 - (b % 5) as i8),
        Eta::Four if b < 9 => Some(4 - b as i8),
        _ => None,
    }
}

/// FIPS 204 Algorithm 31: `RejBoundedPoly(rho_prime_indexed)`.
///
/// Samples a polynomial in `R_q` with coefficients uniformly distributed in
/// `[-eta, eta]` by reading bytes from `SHAKE256(rho_prime_indexed)` and
/// decoding each byte into two 4-bit nibbles (low nibble first, high nibble second).
pub fn rej_bounded_poly(seed_with_index: &[u8], eta: Eta) -> BoundedPoly {
    let mut hasher = Shake256::default();
    hasher.update(seed_with_index);
    let mut reader = hasher.finalize_xof();

    let mut coeffs = [0i8; N];
    let mut j = 0usize;
    let mut byte = [0u8; 1];

    while j < N {
        reader.read(&mut byte);
        let b = byte[0];

        // FIPS 204 processes the low 4-bit nibble before the high 4-bit nibble.
        if let Some(c0) = coeff_from_half_byte(b & 0x0f, eta) {
            coeffs[j] = c0;
            j += 1;
        }
        // Guard `j < N` in case the low nibble already filled the last slot.
        if j < N
            && let Some(c1) = coeff_from_half_byte(b >> 4, eta)
        {
            coeffs[j] = c1;
            j += 1;
        }
    }

    coeffs
}

/// FIPS 204 Algorithm 33: `ExpandS(rho_prime)`.
///
/// Deterministically expands the 64-byte seed `rho_prime` into `(s1, s2)`:
/// - `s1[r] = RejBoundedPoly(rho_prime || IntegerToBytes(r, 2))` for `0 <= r < l`
/// - `s2[r] = RejBoundedPoly(rho_prime || IntegerToBytes(r + l, 2))` for `0 <= r < k`
///
/// Each index is appended as a 2-byte little-endian unsigned integer (`u16`).
pub fn expand_s(rho_prime: &[u8; RHO_PRIME_BYTES], k: usize, l: usize, eta: Eta) -> SecretVectors {
    let total = l.checked_add(k).expect("module dimensions overflow usize");
    assert!(
        total <= usize::from(u16::MAX) + 1,
        "total polynomial count ({total}) exceeds 2-byte FIPS 204 domain-separation index"
    );

    // Reuse a single 66-byte buffer: 64-byte seed followed by 2-byte LE nonce.
    let mut seed_buf = [0u8; RHO_PRIME_BYTES + 2];
    seed_buf[..RHO_PRIME_BYTES].copy_from_slice(rho_prime);

    let mut sample_with_nonce = |nonce: usize| -> BoundedPoly {
        let le = (nonce as u16).to_le_bytes();
        seed_buf[RHO_PRIME_BYTES..].copy_from_slice(&le);
        rej_bounded_poly(&seed_buf, eta)
    };

    let s1 = (0..l).map(&mut sample_with_nonce).collect();
    let s2 = (l..l + k).map(&mut sample_with_nonce).collect();

    SecretVectors { s1, s2 }
}

/// Convenience wrapper around [`expand_s`] for a standardized [`MlDsaParameterSet`].
pub fn expand_s_for_param_set(
    rho_prime: &[u8; RHO_PRIME_BYTES],
    params: MlDsaParameterSet,
) -> SecretVectors {
    let (k, l) = params.matrix_dims();
    let eta = Eta::from_param_set(params);
    expand_s(rho_prime, k, l, eta)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_coeff_from_half_byte_eta2() {
        let expected = [
            Some(2),
            Some(1),
            Some(0),
            Some(-1),
            Some(-2),
            Some(2),
            Some(1),
            Some(0),
            Some(-1),
            Some(-2),
            Some(2),
            Some(1),
            Some(0),
            Some(-1),
            Some(-2),
            None,
        ];
        for (b, want) in expected.into_iter().enumerate() {
            assert_eq!(coeff_from_half_byte(b as u8, Eta::Two), want, "b={b}");
        }
        assert_eq!(coeff_from_half_byte(16, Eta::Two), None);
    }

    #[test]
    fn test_coeff_from_half_byte_eta4() {
        for b in 0u8..16 {
            let want = if b < 9 { Some(4 - b as i8) } else { None };
            assert_eq!(coeff_from_half_byte(b, Eta::Four), want, "b={b}");
        }
        assert_eq!(coeff_from_half_byte(16, Eta::Four), None);
    }

    #[test]
    fn test_expand_s_dimensions_and_bounds() {
        let rho_prime = [0x5au8; RHO_PRIME_BYTES];

        for param_set in [
            MlDsaParameterSet::MlDsa44,
            MlDsaParameterSet::MlDsa65,
            MlDsaParameterSet::MlDsa87,
        ] {
            let (k, l) = param_set.matrix_dims();
            let eta = Eta::from_param_set(param_set).as_i8();
            let secret = expand_s_for_param_set(&rho_prime, param_set);

            assert_eq!(secret.s1.len(), l);
            assert_eq!(secret.s2.len(), k);

            for poly in secret.s1.iter().chain(secret.s2.iter()) {
                for &c in poly {
                    assert!(
                        (-eta..=eta).contains(&c),
                        "coefficient {c} out of range [-{eta}, {eta}]"
                    );
                }
            }

            // Every value in [-eta, eta] should appear across all sampled polynomials.
            for target in -eta..=eta {
                assert!(
                    secret
                        .s1
                        .iter()
                        .chain(secret.s2.iter())
                        .flatten()
                        .any(|&c| c == target),
                    "expected coefficient {target} to appear for {param_set:?}"
                );
            }
        }
    }

    #[test]
    fn test_expand_s_deterministic_and_domain_separated() {
        let rho1 = [0x3cu8; RHO_PRIME_BYTES];
        let mut rho2 = rho1;
        rho2[RHO_PRIME_BYTES - 1] ^= 0x01;

        let out1 = expand_s_for_param_set(&rho1, MlDsaParameterSet::MlDsa44);
        let out1_again = expand_s_for_param_set(&rho1, MlDsaParameterSet::MlDsa44);
        let out2 = expand_s_for_param_set(&rho2, MlDsaParameterSet::MlDsa44);

        assert_eq!(out1, out1_again);
        assert_ne!(out1, out2);

        // All l + k polynomials (0..l+k) must be distinct, and s2 starts at nonce l.
        let all_polys: Vec<&BoundedPoly> = out1.s1.iter().chain(out1.s2.iter()).collect();
        for i in 0..all_polys.len() {
            for j in (i + 1)..all_polys.len() {
                assert_ne!(
                    all_polys[i], all_polys[j],
                    "polynomials at nonce {i} and {j} collided"
                );
            }
        }
    }

    #[test]
    fn test_expand_s_matches_reference_shake256_nibble_stream() {
        let mut rho_prime = [0u8; RHO_PRIME_BYTES];
        for (idx, byte) in rho_prime.iter_mut().enumerate() {
            *byte = (idx as u8).wrapping_mul(7).wrapping_add(3);
        }

        // Verify both Eta::Two (k=4, l=4) and Eta::Four (k=6, l=5), including
        // multi-byte nonce encoding beyond 255.
        for (k, l, eta) in [(4, 4, Eta::Two), (6, 5, Eta::Four), (1, 257, Eta::Two)] {
            let expanded = expand_s(&rho_prime, k, l, eta);

            // Check first and last polynomial of both s1 and s2 against an explicit
            // block-by-block SHAKE256 reader.
            let checks = [
                (0usize, &expanded.s1[0]),
                (l - 1, &expanded.s1[l - 1]),
                (l, &expanded.s2[0]),
                (l + k - 1, &expanded.s2[k - 1]),
            ];

            for (nonce, got) in checks {
                let mut xof = Shake256::default();
                xof.update(&rho_prime);
                xof.update(&(nonce as u16).to_le_bytes());
                let mut reader = xof.finalize_xof();

                let mut stream = [0u8; 1024];
                reader.read(&mut stream);

                let mut expected = [0i8; N];
                let mut pos = 0usize;
                for &b in &stream {
                    for nibble in [b & 0x0f, b >> 4] {
                        let accepted = match eta {
                            Eta::Two if nibble < 15 => Some(2 - (nibble % 5) as i8),
                            Eta::Four if nibble < 9 => Some(4 - nibble as i8),
                            _ => None,
                        };
                        if let Some(val) = accepted {
                            expected[pos] = val;
                            pos += 1;
                            if pos == N {
                                break;
                            }
                        }
                    }
                    if pos == N {
                        break;
                    }
                }
                assert_eq!(pos, N, "reference stream did not collect N coefficients");
                assert_eq!(got, &expected, "mismatch for nonce {nonce} with {eta:?}");
            }
        }
    }
}

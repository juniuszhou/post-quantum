//! Pure-Rust, specification-faithful implementation of **ML-KEM** (Module-Lattice-Based
//! Key-Encapsulation Mechanism), standardized in **NIST FIPS 203**.
//!
//! # Design Goals
//!
//! This implementation prioritizes **clarity, readability, and 100% conformance to FIPS 203**
//! over micro-optimizations:
//! - Uses straightforward modular arithmetic in `Z_q` (`q = 3329`) instead of Montgomery / Barrett
//!   reductions.
//! - Implements `BytesToBits` / `BitsToBytes` and `ByteEncode` / `ByteDecode` directly from the
//!   bit-level definitions in FIPS 203.
//! - Depends only on pure-Rust crates (`sha3` for SHA-3 / SHAKE and `rand` for OS randomness),
//!   with no C bindings.
//!
//! # Architecture (FIPS 203 Layers)
//!
//! ```text
//!   ML-KEM (IND-CCA2 KEM — Section 6 & 7)
//!     ├── KeyGen / KeyGen_internal      (Algorithms 16 & 19)
//!     ├── Encaps / Encaps_internal      (Algorithms 17 & 20)
//!     └── Decaps / Decaps_internal      (Algorithms 18 & 21, Fujisaki–Okamoto implicit rejection)
//!            │
//!            ▼
//!   K-PKE (IND-CPA Public-Key Encryption — Section 5)
//!     ├── k_pke_keygen                  (Algorithm 13)
//!     ├── k_pke_encrypt                 (Algorithm 14)
//!     └── k_pke_decrypt                 (Algorithm 15)
//!            │
//!            ▼
//!   Primitives & Ring Arithmetic (Section 4)
//!     ├── G (SHA3-512), H (SHA3-256), J / PRF (SHAKE256), XOF (SHAKE128)
//!     ├── ByteEncode / ByteDecode, Compress / Decompress
//!     ├── SampleNTT, SamplePolyCBD
//!     └── NTT, NTT^-1, MultiplyNTTs over R_q = Z_3329[x]/(x^256 + 1)
//! ```

use core::fmt;
use rand::RngCore;
use rand::rngs::OsRng;
use sha3::digest::{Digest, ExtendableOutput, Update, XofReader};
use sha3::{Sha3_256, Sha3_512, Shake128, Shake256};

// ============================================================================
// 1. Global Constants & Parameter Sets (FIPS 203 Section 8)
// ============================================================================

/// Degree of the cyclotomic ring `R_q = Z_q[x] / (x^N + 1)`.
pub const N: usize = 256;

/// Prime modulus `q = 3329 = 256 * 13 + 1`.
pub const Q: u16 = 3329;

/// Primitive 256th root of unity modulo `q`: `17^128 ≡ -1 (mod 3329)`.
const ZETA: u32 = 17;

/// Multiplicative inverse of `128` modulo `q`: `128 * 3303 ≡ 1 (mod 3329)`.
/// Used at the end of `NTT^-1` (FIPS 203 Algorithm 10).
const INV_128: u32 = 3303;

/// Size in bytes of seeds (`d`, `z`, `m`, `rho`, `sigma`, `r`) and shared secrets (`K`).
pub const SEED_BYTES: usize = 32;

/// A polynomial in `R_q` (or `T_q` in the NTT domain) with `N = 256` coefficients in `[0, Q)`.
pub type Poly = [u16; N];

/// A length-`k` vector of polynomials (`R_q^k` or `T_q^k`).
pub type PolyVec = Vec<Poly>;

/// A `k × k` matrix of polynomials (`T_q^{k × k}`), indexed as `mat[row][col]`.
pub type PolyMat = Vec<PolyVec>;

/// A 32-byte shared secret established by ML-KEM encapsulation and decapsulation.
pub type SharedSecret = [u8; SEED_BYTES];

/// The three standardized FIPS 203 ML-KEM parameter sets (Section 8, Table 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MlKemParamSet {
    /// Security Category 1 (~128-bit classical security): `k = 2, eta1 = 3, eta2 = 2, du = 10, dv = 4`.
    MlKem512,
    /// Security Category 3 (~192-bit classical security): `k = 3, eta1 = 2, eta2 = 2, du = 10, dv = 4`.
    MlKem768,
    /// Security Category 5 (~256-bit classical security): `k = 4, eta1 = 2, eta2 = 2, du = 11, dv = 5`.
    MlKem1024,
}

/// Numeric parameters characterizing a FIPS 203 [`MlKemParamSet`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    /// Module rank `k` (dimension of secret vectors and `k × k` matrix `A`).
    pub k: usize,
    /// Centered binomial noise parameter `η₁` for `s`, `e`, and `y`.
    pub eta1: usize,
    /// Centered binomial noise parameter `η₂` for encryption noise `e₁`, `e₂`.
    pub eta2: usize,
    /// Compression bit-width `d_u` for ciphertext vector `u`.
    pub du: usize,
    /// Compression bit-width `d_v` for ciphertext polynomial `v`.
    pub dv: usize,
}

impl MlKemParamSet {
    /// Returns the FIPS 203 parameters `(k, η₁, η₂, d_u, d_v)` for this set.
    pub const fn params(self) -> Params {
        match self {
            Self::MlKem512 => Params {
                k: 2,
                eta1: 3,
                eta2: 2,
                du: 10,
                dv: 4,
            },
            Self::MlKem768 => Params {
                k: 3,
                eta1: 2,
                eta2: 2,
                du: 10,
                dv: 4,
            },
            Self::MlKem1024 => Params {
                k: 4,
                eta1: 2,
                eta2: 2,
                du: 11,
                dv: 5,
            },
        }
    }

    /// Encoded encapsulation key size in bytes: `384 * k + 32`.
    pub const fn ek_bytes(self) -> usize {
        384 * self.params().k + 32
    }

    /// Encoded decapsulation key size in bytes: `768 * k + 96`.
    pub const fn dk_bytes(self) -> usize {
        768 * self.params().k + 96
    }

    /// Encoded ciphertext size in bytes: `32 * (d_u * k + d_v)`.
    pub const fn ct_bytes(self) -> usize {
        let p = self.params();
        32 * (p.du * p.k + p.dv)
    }
}

// ============================================================================
// 2. Public Key, Secret Key, Ciphertext, and Error Types
// ============================================================================

/// Errors returned when validating ML-KEM keys or ciphertexts (FIPS 203 Section 7).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MlKemError {
    /// Encapsulation key byte length does not match `384 * k + 32`.
    InvalidEncapsulationKeyLength { expected: usize, actual: usize },
    /// Encapsulation key contains an encoded 12-bit coefficient `>= q` (modulus check failed).
    InvalidEncapsulationKeyModulus,
    /// Decapsulation key byte length does not match `768 * k + 96`.
    InvalidDecapsulationKeyLength { expected: usize, actual: usize },
    /// Embedded `dk_pke` or `ek` inside decapsulation key fails the modulus check.
    InvalidDecapsulationKeyModulus,
    /// Embedded `H(ek)` inside decapsulation key does not match SHA3-256 of embedded `ek`.
    InvalidDecapsulationKeyHash,
    /// Ciphertext byte length does not match `32 * (d_u * k + d_v)`.
    InvalidCiphertextLength { expected: usize, actual: usize },
    /// Caller passed keys/ciphertext from different [`MlKemParamSet`] variants.
    ParameterSetMismatch,
}

impl fmt::Display for MlKemError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidEncapsulationKeyLength { expected, actual } => {
                write!(
                    f,
                    "invalid encapsulation key length: expected {expected}, got {actual}"
                )
            }
            Self::InvalidEncapsulationKeyModulus => {
                write!(
                    f,
                    "encapsulation key failed FIPS 203 modulus check (< 3329)"
                )
            }
            Self::InvalidDecapsulationKeyLength { expected, actual } => {
                write!(
                    f,
                    "invalid decapsulation key length: expected {expected}, got {actual}"
                )
            }
            Self::InvalidDecapsulationKeyModulus => {
                write!(
                    f,
                    "decapsulation key failed FIPS 203 modulus check (< 3329)"
                )
            }
            Self::InvalidDecapsulationKeyHash => {
                write!(f, "decapsulation key failed FIPS 203 H(ek) hash check")
            }
            Self::InvalidCiphertextLength { expected, actual } => {
                write!(
                    f,
                    "invalid ciphertext length: expected {expected}, got {actual}"
                )
            }
            Self::ParameterSetMismatch => {
                write!(
                    f,
                    "parameter set mismatch between decapsulation key and ciphertext"
                )
            }
        }
    }
}

impl std::error::Error for MlKemError {}

/// Validated ML-KEM encapsulation (public) key: `ek = ek_pke = ByteEncode_12(t_hat) || rho`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncapsulationKey {
    params: MlKemParamSet,
    bytes: Vec<u8>,
}

impl EncapsulationKey {
    /// Parses and validates an encapsulation key according to FIPS 203 Section 7.2:
    /// 1. Length check: `bytes.len() == 384 * k + 32`.
    /// 2. Modulus check: every 12-bit coefficient in `bytes[..384*k]` is strictly `< q`.
    pub fn from_bytes(params: MlKemParamSet, bytes: &[u8]) -> Result<Self, MlKemError> {
        let expected = params.ek_bytes();
        if bytes.len() != expected {
            return Err(MlKemError::InvalidEncapsulationKeyLength {
                expected,
                actual: bytes.len(),
            });
        }
        if !check_modulus_12(params.params().k, &bytes[..384 * params.params().k]) {
            return Err(MlKemError::InvalidEncapsulationKeyModulus);
        }
        Ok(Self {
            params,
            bytes: bytes.to_vec(),
        })
    }

    /// Returns the parameter set of this encapsulation key.
    pub const fn param_set(&self) -> MlKemParamSet {
        self.params
    }

    /// Returns the canonical byte representation of `ek`.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// Validated ML-KEM decapsulation (private) key: `dk = dk_pke || ek || H(ek) || z`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecapsulationKey {
    params: MlKemParamSet,
    bytes: Vec<u8>,
}

impl DecapsulationKey {
    /// Parses and validates a decapsulation key according to FIPS 203 Section 7.3:
    /// 1. Length check: `bytes.len() == 768 * k + 96`.
    /// 2. Modulus check on both `dk_pke` and embedded `ek`.
    /// 3. Hash check: `SHA3-256(ek) == bytes[768*k + 32 .. 768*k + 64]`.
    pub fn from_bytes(params: MlKemParamSet, bytes: &[u8]) -> Result<Self, MlKemError> {
        let expected = params.dk_bytes();
        if bytes.len() != expected {
            return Err(MlKemError::InvalidDecapsulationKeyLength {
                expected,
                actual: bytes.len(),
            });
        }
        let k = params.params().k;
        let dk_pke_end = 384 * k;
        let ek_end = 768 * k + 32;
        let h_end = ek_end + 32;

        if !check_modulus_12(k, &bytes[..dk_pke_end])
            || !check_modulus_12(k, &bytes[dk_pke_end..dk_pke_end + 384 * k])
        {
            return Err(MlKemError::InvalidDecapsulationKeyModulus);
        }

        let ek_slice = &bytes[dk_pke_end..ek_end];
        let expected_h = hash_h(ek_slice);
        if expected_h.as_slice() != &bytes[ek_end..h_end] {
            return Err(MlKemError::InvalidDecapsulationKeyHash);
        }

        Ok(Self {
            params,
            bytes: bytes.to_vec(),
        })
    }

    /// Returns the parameter set of this decapsulation key.
    pub const fn param_set(&self) -> MlKemParamSet {
        self.params
    }

    /// Returns the canonical byte representation of `dk`.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Extracts the embedded [`EncapsulationKey`] from `dk`.
    pub fn encapsulation_key(&self) -> EncapsulationKey {
        let k = self.params.params().k;
        let start = 384 * k;
        let end = start + self.params.ek_bytes();
        EncapsulationKey {
            params: self.params,
            bytes: self.bytes[start..end].to_vec(),
        }
    }
}

/// ML-KEM ciphertext: `c = c1 || c2` where `c1` encodes `u` and `c2` encodes `v`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ciphertext {
    params: MlKemParamSet,
    bytes: Vec<u8>,
}

impl Ciphertext {
    /// Parses and validates the ciphertext length for `params` (FIPS 203 Section 7.3).
    pub fn from_bytes(params: MlKemParamSet, bytes: &[u8]) -> Result<Self, MlKemError> {
        let expected = params.ct_bytes();
        if bytes.len() != expected {
            return Err(MlKemError::InvalidCiphertextLength {
                expected,
                actual: bytes.len(),
            });
        }
        Ok(Self {
            params,
            bytes: bytes.to_vec(),
        })
    }

    /// Returns the parameter set of this ciphertext.
    pub const fn param_set(&self) -> MlKemParamSet {
        self.params
    }

    /// Returns the canonical byte representation of `c`.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

// ============================================================================
// 3. Cryptographic Hash & XOF Primitives (FIPS 203 Section 4.1)
// ============================================================================

/// `H(s) = SHA3-256(s)` (FIPS 203 Section 4.1).
fn hash_h(s: &[u8]) -> [u8; 32] {
    Sha3_256::digest(s).into()
}

/// `G(c) = SHA3-512(c)`, split into two 32-byte halves `(a, b)` (FIPS 203 Section 4.1).
fn hash_g(parts: &[&[u8]]) -> ([u8; 32], [u8; 32]) {
    let mut hasher = Sha3_512::new();
    for part in parts {
        Digest::update(&mut hasher, part);
    }
    let digest: [u8; 64] = hasher.finalize().into();
    let mut first = [0u8; 32];
    let mut second = [0u8; 32];
    first.copy_from_slice(&digest[..32]);
    second.copy_from_slice(&digest[32..]);
    (first, second)
}

/// `J(s) = SHAKE256(s, 32)` used for implicit rejection `J(z || c)` (FIPS 203 Section 4.1).
fn hash_j(z: &[u8], c: &[u8]) -> [u8; 32] {
    let mut hasher = Shake256::default();
    Update::update(&mut hasher, z);
    Update::update(&mut hasher, c);
    let mut reader = hasher.finalize_xof();
    let mut out = [0u8; 32];
    reader.read(&mut out);
    out
}

/// `PRF_η(s, b) = SHAKE256(s || b, 64 * η)` (FIPS 203 Section 4.1).
fn prf(eta: usize, s: &[u8; 32], b: u8) -> Vec<u8> {
    let mut hasher = Shake256::default();
    Update::update(&mut hasher, s);
    Update::update(&mut hasher, &[b]);
    let mut reader = hasher.finalize_xof();
    let mut out = vec![0u8; 64 * eta];
    reader.read(&mut out);
    out
}

// ============================================================================
// 4. Bit/Byte Encoding and Compression (FIPS 203 Section 4.2.1, Algorithms 3–6)
// ============================================================================

/// FIPS 203 Algorithm 4: `BytesToBits(B)`.
///
/// Expands each byte into 8 bits in least-significant-bit-first order.
pub fn bytes_to_bits(bytes: &[u8]) -> Vec<u8> {
    let mut bits = Vec::with_capacity(bytes.len() * 8);
    for &byte in bytes {
        for j in 0..8 {
            bits.push((byte >> j) & 1);
        }
    }
    bits
}

/// FIPS 203 Algorithm 3: `BitsToBytes(b)`.
///
/// Packs every 8 LSB-first bits into one byte. Panics if `bits.len()` is not a multiple of 8.
pub fn bits_to_bytes(bits: &[u8]) -> Vec<u8> {
    assert_eq!(bits.len() % 8, 0, "bit length must be a multiple of 8");
    let mut bytes = vec![0u8; bits.len() / 8];
    for (i, chunk) in bits.chunks_exact(8).enumerate() {
        let mut acc = 0u8;
        for (j, &bit) in chunk.iter().enumerate() {
            acc |= (bit & 1) << j;
        }
        bytes[i] = acc;
    }
    bytes
}

/// FIPS 203 Algorithm 5: `ByteEncode_d(F)`.
///
/// Serializes `N = 256` integers (each `d` bits wide, `1 <= d <= 12`) into `32 * d` bytes.
pub fn byte_encode(d: usize, f: &Poly) -> Vec<u8> {
    assert!((1..=12).contains(&d), "d must be in 1..=12");
    let mut bits = Vec::with_capacity(N * d);
    for &coeff in f {
        let mut a = coeff;
        for _ in 0..d {
            bits.push((a & 1) as u8);
            a >>= 1;
        }
    }
    bits_to_bytes(&bits)
}

/// FIPS 203 Algorithm 6: `ByteDecode_d(B)`.
///
/// Deserializes `32 * d` bytes (`1 <= d <= 12`) into `N = 256` integers modulo `m`,
/// where `m = 2^d` for `d < 12` and `m = q = 3329` for `d = 12`.
pub fn byte_decode(d: usize, bytes: &[u8]) -> Poly {
    assert!((1..=12).contains(&d), "d must be in 1..=12");
    assert_eq!(bytes.len(), 32 * d, "expected {} bytes for d={d}", 32 * d);

    let bits = bytes_to_bits(bytes);
    let modulus = if d == 12 { u32::from(Q) } else { 1u32 << d };

    let mut f = [0u16; N];
    for (i, coeff) in f.iter_mut().enumerate() {
        let mut val = 0u32;
        for j in 0..d {
            val |= u32::from(bits[i * d + j]) << j;
        }
        *coeff = (val % modulus) as u16;
    }
    f
}

/// Validates FIPS 203 Section 7.2/7.3 modulus check: re-encoding `ByteDecode_12(chunk)`
/// matches `chunk` iff every 12-bit integer in `chunk` is strictly `< Q`.
fn check_modulus_12(k: usize, bytes: &[u8]) -> bool {
    if bytes.len() != 384 * k {
        return false;
    }
    for chunk in bytes.chunks_exact(384) {
        let decoded = byte_decode(12, chunk);
        if byte_encode(12, &decoded).as_slice() != chunk {
            return false;
        }
    }
    true
}

/// FIPS 203 Section 4.2.1: `Compress_d(x) = round((2^d / q) * x) mod 2^d`.
///
/// Because `q = 3329` is odd, rounding half-up `floor((2^d * x + floor(q/2)) / q)`
/// is exact for all `x ∈ [0, q)` and `1 <= d < 12`.
pub fn compress(d: usize, x: u16) -> u16 {
    assert!((1..12).contains(&d), "compress d must be in 1..12");
    let num = (u32::from(x) << d) + u32::from(Q / 2);
    let mask = (1u32 << d) - 1;
    ((num / u32::from(Q)) & mask) as u16
}

/// FIPS 203 Section 4.2.1: `Decompress_d(y) = round((q / 2^d) * y)`.
///
/// Uses FIPS 203 round-half-up `floor((q * y + 2^(d-1)) / 2^d)`.
pub fn decompress(d: usize, y: u16) -> u16 {
    assert!((1..12).contains(&d), "decompress d must be in 1..12");
    let num = u32::from(y) * u32::from(Q) + (1u32 << (d - 1));
    (num >> d) as u16
}

fn compress_poly(d: usize, p: &Poly) -> Poly {
    let mut out = [0u16; N];
    for (dst, &src) in out.iter_mut().zip(p.iter()) {
        *dst = compress(d, src);
    }
    out
}

fn decompress_poly(d: usize, p: &Poly) -> Poly {
    let mut out = [0u16; N];
    for (dst, &src) in out.iter_mut().zip(p.iter()) {
        *dst = decompress(d, src);
    }
    out
}

// ============================================================================
// 5. Sampling Algorithms (FIPS 203 Section 4.2.2, Algorithms 7 & 8)
// ============================================================================

/// FIPS 203 Algorithm 7: `SampleNTT(rho || j || i)`.
///
/// Streams bytes from `SHAKE128(rho || j || i)` 3 bytes at a time, parsing two
/// 12-bit candidates `(d1, d2)` per 3 bytes and accepting those strictly `< Q`.
pub fn sample_ntt(rho: &[u8; SEED_BYTES], j: u8, i: u8) -> Poly {
    let mut hasher = Shake128::default();
    Update::update(&mut hasher, rho);
    Update::update(&mut hasher, &[j, i]);
    let mut reader = hasher.finalize_xof();

    let mut a = [0u16; N];
    let mut idx = 0usize;
    let mut buf = [0u8; 3];

    while idx < N {
        reader.read(&mut buf);
        let d1 = u16::from(buf[0]) | ((u16::from(buf[1]) & 0x0f) << 8);
        let d2 = (u16::from(buf[1]) >> 4) | (u16::from(buf[2]) << 4);

        if d1 < Q {
            a[idx] = d1;
            idx += 1;
        }
        if d2 < Q && idx < N {
            a[idx] = d2;
            idx += 1;
        }
    }
    a
}

/// FIPS 203 Algorithm 8: `SamplePolyCBD_η(B)`.
///
/// Samples a polynomial whose coefficients follow the centered binomial distribution `CBD_η`
/// (`x - y mod q` where `x, y` are sums of `η` uniform bits), from `64 * η` input bytes.
pub fn sample_poly_cbd(eta: usize, bytes: &[u8]) -> Poly {
    assert_eq!(bytes.len(), 64 * eta, "CBD input must be 64 * eta bytes");
    let bits = bytes_to_bits(bytes);
    let mut f = [0u16; N];

    for (i, coeff) in f.iter_mut().enumerate() {
        let base = 2 * i * eta;
        let x: i32 = bits[base..base + eta].iter().map(|&b| i32::from(b)).sum();
        let y: i32 = bits[base + eta..base + 2 * eta]
            .iter()
            .map(|&b| i32::from(b))
            .sum();
        *coeff = (x - y).rem_euclid(i32::from(Q)) as u16;
    }
    f
}

// ============================================================================
// 6. Number Theoretic Transform & Ring Arithmetic (FIPS 203 Algorithms 9–12)
// ============================================================================

/// Reverses the lowest 7 bits of `x` (`BitRev_7(x)` in FIPS 203 Section 4.3).
const fn bit_rev_7(x: usize) -> u32 {
    ((x as u8).reverse_bits() >> 1) as u32
}

/// Computes `base^exp mod Q` by square-and-multiply.
const fn mod_pow(mut base: u32, mut exp: u32) -> u32 {
    let q = Q as u32;
    let mut acc = 1u32;
    base %= q;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = (acc * base) % q;
        }
        base = (base * base) % q;
        exp >>= 1;
    }
    acc
}

/// FIPS 203 Algorithm 9: `NTT(f)`.
///
/// Transforms a polynomial `f ∈ R_q` into its NTT representation `f_hat ∈ T_q`
/// (128 degree-1 factors modulo `X^2 - ζ^{2·BitRev_7(i) + 1}`).
pub fn ntt(f: &Poly) -> Poly {
    let q = u32::from(Q);
    let mut f_hat = *f;
    let mut i = 1usize;
    let mut len = 128usize;

    while len >= 2 {
        let mut start = 0usize;
        while start < N {
            let zeta = mod_pow(ZETA, bit_rev_7(i));
            i += 1;
            for j in start..start + len {
                let t = (zeta * u32::from(f_hat[j + len])) % q;
                let fj = u32::from(f_hat[j]);
                f_hat[j + len] = ((fj + q - t) % q) as u16;
                f_hat[j] = ((fj + t) % q) as u16;
            }
            start += 2 * len;
        }
        len >>= 1;
    }
    f_hat
}

/// FIPS 203 Algorithm 10: `NTT^-1(f_hat)`.
///
/// Transforms an NTT-domain polynomial `f_hat ∈ T_q` back into `f ∈ R_q`.
pub fn inv_ntt(f_hat: &Poly) -> Poly {
    let q = u32::from(Q);
    let mut f = *f_hat;
    let mut i = 127usize;
    let mut len = 2usize;

    while len <= 128 {
        let mut start = 0usize;
        while start < N {
            let zeta = mod_pow(ZETA, bit_rev_7(i));
            i = i.saturating_sub(1);
            for j in start..start + len {
                let t = u32::from(f[j]);
                let fjl = u32::from(f[j + len]);
                f[j] = ((t + fjl) % q) as u16;
                f[j + len] = ((zeta * ((fjl + q - t) % q)) % q) as u16;
            }
            start += 2 * len;
        }
        len <<= 1;
    }

    for coeff in f.iter_mut() {
        *coeff = ((u32::from(*coeff) * INV_128) % q) as u16;
    }
    f
}

/// FIPS 203 Algorithm 12: `BaseCaseMultiply(a0, a1, b0, b1, γ)`.
///
/// Computes `(a0 + a1·X)(b0 + b1·X) mod (X^2 - γ)` in `Z_q[X]`.
fn base_case_multiply(a0: u16, a1: u16, b0: u16, b1: u16, gamma: u32) -> (u16, u16) {
    let q = u32::from(Q);
    let (a0, a1, b0, b1) = (u32::from(a0), u32::from(a1), u32::from(b0), u32::from(b1));
    let a1_b1_gamma = (((a1 * b1) % q) * gamma) % q;
    let c0 = ((a0 * b0) % q + a1_b1_gamma) % q;
    let c1 = ((a0 * b1) % q + (a1 * b0) % q) % q;
    (c0 as u16, c1 as u16)
}

/// FIPS 203 Algorithm 11: `MultiplyNTTs(f_hat, g_hat)`.
///
/// Multiplies two polynomials in the NTT domain `T_q` pair-by-pair.
pub fn multiply_ntts(f_hat: &Poly, g_hat: &Poly) -> Poly {
    let mut h_hat = [0u16; N];
    for i in 0..128 {
        let gamma = mod_pow(ZETA, 2 * bit_rev_7(i) + 1);
        let (c0, c1) = base_case_multiply(
            f_hat[2 * i],
            f_hat[2 * i + 1],
            g_hat[2 * i],
            g_hat[2 * i + 1],
            gamma,
        );
        h_hat[2 * i] = c0;
        h_hat[2 * i + 1] = c1;
    }
    h_hat
}

fn poly_add(a: &Poly, b: &Poly) -> Poly {
    let mut out = [0u16; N];
    for idx in 0..N {
        out[idx] = (a[idx] + b[idx]) % Q;
    }
    out
}

fn poly_sub(a: &Poly, b: &Poly) -> Poly {
    let mut out = [0u16; N];
    for idx in 0..N {
        out[idx] = (a[idx] + Q - b[idx]) % Q;
    }
    out
}

fn vec_dot_ntt(a_hat: &[Poly], b_hat: &[Poly]) -> Poly {
    let mut acc = [0u16; N];
    for (ai, bi) in a_hat.iter().zip(b_hat.iter()) {
        let prod = multiply_ntts(ai, bi);
        acc = poly_add(&acc, &prod);
    }
    acc
}

/// Expands `rho` into the `k × k` NTT-domain matrix `A_hat` where `A_hat[i][j] = SampleNTT(rho || j || i)`.
fn generate_matrix_a(rho: &[u8; SEED_BYTES], k: usize) -> PolyMat {
    (0..k)
        .map(|i| (0..k).map(|j| sample_ntt(rho, j as u8, i as u8)).collect())
        .collect()
}

// ============================================================================
// 7. K-PKE Component Scheme (FIPS 203 Section 5, Algorithms 13–15)
// ============================================================================

/// FIPS 203 Algorithm 13: `K-PKE.KeyGen(d)`.
///
/// Generates an IND-CPA encryption key `ek_pke` and decryption key `dk_pke`
/// from a 32-byte seed `d`.
pub fn k_pke_keygen(params: MlKemParamSet, d: &[u8; SEED_BYTES]) -> (Vec<u8>, Vec<u8>) {
    let p = params.params();

    // FIPS 203 appends `k` as a domain separator to G(d || k).
    let (rho, sigma) = hash_g(&[d, &[p.k as u8]]);
    let a_hat = generate_matrix_a(&rho, p.k);

    let mut nonce = 0u8;
    let mut s = Vec::with_capacity(p.k);
    for _ in 0..p.k {
        s.push(sample_poly_cbd(p.eta1, &prf(p.eta1, &sigma, nonce)));
        nonce += 1;
    }

    let mut e = Vec::with_capacity(p.k);
    for _ in 0..p.k {
        e.push(sample_poly_cbd(p.eta1, &prf(p.eta1, &sigma, nonce)));
        nonce += 1;
    }

    let s_hat: PolyVec = s.iter().map(ntt).collect();
    let e_hat: PolyVec = e.iter().map(ntt).collect();

    // t_hat = A_hat ∘ s_hat + e_hat
    let mut t_hat = Vec::with_capacity(p.k);
    for i in 0..p.k {
        let dot = vec_dot_ntt(&a_hat[i], &s_hat);
        t_hat.push(poly_add(&dot, &e_hat[i]));
    }

    let mut ek_pke = Vec::with_capacity(384 * p.k + 32);
    for poly in &t_hat {
        ek_pke.extend_from_slice(&byte_encode(12, poly));
    }
    ek_pke.extend_from_slice(&rho);

    let mut dk_pke = Vec::with_capacity(384 * p.k);
    for poly in &s_hat {
        dk_pke.extend_from_slice(&byte_encode(12, poly));
    }

    (ek_pke, dk_pke)
}

/// FIPS 203 Algorithm 14: `K-PKE.Encrypt(ek_pke, m, r)`.
///
/// Encrypts a 32-byte message `m` under `ek_pke` using randomness `r`.
pub fn k_pke_encrypt(
    params: MlKemParamSet,
    ek_pke: &[u8],
    m: &[u8; SEED_BYTES],
    r: &[u8; SEED_BYTES],
) -> Vec<u8> {
    let p = params.params();
    assert_eq!(ek_pke.len(), params.ek_bytes());

    let mut t_hat = Vec::with_capacity(p.k);
    for i in 0..p.k {
        t_hat.push(byte_decode(12, &ek_pke[384 * i..384 * (i + 1)]));
    }
    let rho: [u8; SEED_BYTES] = ek_pke[384 * p.k..].try_into().unwrap();
    let a_hat = generate_matrix_a(&rho, p.k);

    let mut nonce = 0u8;
    let mut y = Vec::with_capacity(p.k);
    for _ in 0..p.k {
        y.push(sample_poly_cbd(p.eta1, &prf(p.eta1, r, nonce)));
        nonce += 1;
    }

    let mut e1 = Vec::with_capacity(p.k);
    for _ in 0..p.k {
        e1.push(sample_poly_cbd(p.eta2, &prf(p.eta2, r, nonce)));
        nonce += 1;
    }

    let e2 = sample_poly_cbd(p.eta2, &prf(p.eta2, r, nonce));
    let y_hat: PolyVec = y.iter().map(ntt).collect();

    // u = NTT^-1(A_hat^T ∘ y_hat) + e1
    let mut u = Vec::with_capacity(p.k);
    for i in 0..p.k {
        let col_i: PolyVec = (0..p.k).map(|j| a_hat[j][i]).collect();
        let prod = inv_ntt(&vec_dot_ntt(&col_i, &y_hat));
        u.push(poly_add(&prod, &e1[i]));
    }

    // mu = Decompress_1(ByteDecode_1(m))
    let mu = decompress_poly(1, &byte_decode(1, m));

    // v = NTT^-1(t_hat^T ∘ y_hat) + e2 + mu
    let ty = inv_ntt(&vec_dot_ntt(&t_hat, &y_hat));
    let v = poly_add(&poly_add(&ty, &e2), &mu);

    let mut c = Vec::with_capacity(params.ct_bytes());
    for ui in &u {
        c.extend_from_slice(&byte_encode(p.du, &compress_poly(p.du, ui)));
    }
    c.extend_from_slice(&byte_encode(p.dv, &compress_poly(p.dv, &v)));
    c
}

/// FIPS 203 Algorithm 15: `K-PKE.Decrypt(dk_pke, c)`.
///
/// Decrypts ciphertext `c` using `dk_pke` to recover the 32-byte plaintext `m`.
pub fn k_pke_decrypt(params: MlKemParamSet, dk_pke: &[u8], c: &[u8]) -> [u8; SEED_BYTES] {
    let p = params.params();
    assert_eq!(dk_pke.len(), 384 * p.k);
    assert_eq!(c.len(), params.ct_bytes());

    let c1_len = 32 * p.du * p.k;
    let (c1, c2) = c.split_at(c1_len);

    let mut u = Vec::with_capacity(p.k);
    for i in 0..p.k {
        let chunk = &c1[32 * p.du * i..32 * p.du * (i + 1)];
        u.push(decompress_poly(p.du, &byte_decode(p.du, chunk)));
    }
    let v = decompress_poly(p.dv, &byte_decode(p.dv, c2));

    let mut s_hat = Vec::with_capacity(p.k);
    for i in 0..p.k {
        s_hat.push(byte_decode(12, &dk_pke[384 * i..384 * (i + 1)]));
    }

    let u_hat: PolyVec = u.iter().map(ntt).collect();
    let su = inv_ntt(&vec_dot_ntt(&s_hat, &u_hat));
    let w = poly_sub(&v, &su);

    let m = byte_encode(1, &compress_poly(1, &w));
    m.try_into().unwrap()
}

// ============================================================================
// 8. ML-KEM Key-Encapsulation Mechanism (FIPS 203 Section 6 & 7, Alg. 16–21)
// ============================================================================

/// FIPS 203 Algorithm 16: `ML-KEM.KeyGen_internal(d, z)`.
///
/// Deterministically generates `(ek, dk)` from two 32-byte seeds `(d, z)`.
pub fn keygen_from_seed(
    params: MlKemParamSet,
    d: &[u8; SEED_BYTES],
    z: &[u8; SEED_BYTES],
) -> (EncapsulationKey, DecapsulationKey) {
    let (ek_pke, dk_pke) = k_pke_keygen(params, d);
    let h_ek = hash_h(&ek_pke);

    let mut dk_bytes = Vec::with_capacity(params.dk_bytes());
    dk_bytes.extend_from_slice(&dk_pke);
    dk_bytes.extend_from_slice(&ek_pke);
    dk_bytes.extend_from_slice(&h_ek);
    dk_bytes.extend_from_slice(z);

    (
        EncapsulationKey {
            params,
            bytes: ek_pke,
        },
        DecapsulationKey {
            params,
            bytes: dk_bytes,
        },
    )
}

/// FIPS 203 Algorithm 19: `ML-KEM.KeyGen()`.
///
/// Generates a fresh `(EncapsulationKey, DecapsulationKey)` pair using the OS CSPRNG.
pub fn keygen(params: MlKemParamSet) -> (EncapsulationKey, DecapsulationKey) {
    let mut d = [0u8; SEED_BYTES];
    let mut z = [0u8; SEED_BYTES];
    OsRng.fill_bytes(&mut d);
    OsRng.fill_bytes(&mut z);
    keygen_from_seed(params, &d, &z)
}

/// FIPS 203 Algorithm 17: `ML-KEM.Encaps_internal(ek, m)` (with Section 7.2 key validation).
///
/// Deterministically encapsulates a shared secret using caller-supplied 32-byte `m`.
pub fn encaps_deterministic(
    ek: &EncapsulationKey,
    m: &[u8; SEED_BYTES],
) -> Result<(Ciphertext, SharedSecret), MlKemError> {
    // Re-validate in case the key bytes were checked earlier; keeps internal helper sound.
    EncapsulationKey::from_bytes(ek.params, &ek.bytes)?;

    let h_ek = hash_h(&ek.bytes);
    let (k_shared, r) = hash_g(&[m, &h_ek]);
    let ct_bytes = k_pke_encrypt(ek.params, &ek.bytes, m, &r);

    Ok((
        Ciphertext {
            params: ek.params,
            bytes: ct_bytes,
        },
        k_shared,
    ))
}

/// FIPS 203 Algorithm 20: `ML-KEM.Encaps(ek)`.
///
/// Samples 32 random bytes from `OsRng` and encapsulates a fresh shared secret to `ek`.
pub fn encaps(ek: &EncapsulationKey) -> Result<(Ciphertext, SharedSecret), MlKemError> {
    let mut m = [0u8; SEED_BYTES];
    OsRng.fill_bytes(&mut m);
    encaps_deterministic(ek, &m)
}

/// FIPS 203 Algorithms 18 & 21: `ML-KEM.Decaps(dk, c)`.
///
/// Validates `dk` and `c`, decrypts `m'`, re-encrypts `c'`, and returns either the
/// derived shared secret `K'` (if `c == c'`) or the pseudorandom rejection key
/// `K_bar = J(z || c)` (if `c != c'`) using constant-time byte selection.
pub fn decaps(dk: &DecapsulationKey, ct: &Ciphertext) -> Result<SharedSecret, MlKemError> {
    if dk.params != ct.params {
        return Err(MlKemError::ParameterSetMismatch);
    }
    DecapsulationKey::from_bytes(dk.params, &dk.bytes)?;
    Ciphertext::from_bytes(ct.params, &ct.bytes)?;

    let k = dk.params.params().k;
    let dk_pke = &dk.bytes[..384 * k];
    let ek_pke = &dk.bytes[384 * k..768 * k + 32];
    let h = &dk.bytes[768 * k + 32..768 * k + 64];
    let z = &dk.bytes[768 * k + 64..768 * k + 96];

    let m_prime = k_pke_decrypt(dk.params, dk_pke, &ct.bytes);
    let (k_prime, r_prime) = hash_g(&[&m_prime, h]);
    let k_bar = hash_j(z, &ct.bytes);
    let c_prime = k_pke_encrypt(dk.params, ek_pke, &m_prime, &r_prime);

    // Constant-time equality check and selection between `k_prime` and `k_bar`.
    let mut diff = 0u8;
    for (&a, &b) in ct.bytes.iter().zip(c_prime.iter()) {
        diff |= a ^ b;
    }
    // `reject_mask` is 0x00 if `diff == 0` (c == c'), or 0xff if `diff != 0` (c != c').
    let is_nonzero = ((u16::from(diff).wrapping_neg()) >> 15) as u8;
    let reject_mask = 0u8.wrapping_sub(is_nonzero);

    let mut out = [0u8; SEED_BYTES];
    for i in 0..SEED_BYTES {
        out[i] = k_prime[i] ^ (reject_mask & (k_prime[i] ^ k_bar[i]));
    }
    Ok(out)
}

// ============================================================================
// 9. Unit & Cross-Implementation Verification Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use ml_kem::array::Array;
    use ml_kem::{
        Decapsulate as _, Encapsulate as _, FromSeed as _, KeyExport as _, MlKem512 as Ref512,
        MlKem768 as Ref768, MlKem1024 as Ref1024,
    };

    #[test]
    fn test_byte_encode_decode_roundtrip_all_widths() {
        for d in 1..=12 {
            let modulus = if d == 12 { Q } else { 1u16 << d };
            let mut poly = [0u16; N];
            for (i, slot) in poly.iter_mut().enumerate() {
                *slot = ((i as u32 * 97 + 13) % u32::from(modulus)) as u16;
            }
            let encoded = byte_encode(d, &poly);
            assert_eq!(encoded.len(), 32 * d);
            let decoded = byte_decode(d, &encoded);
            assert_eq!(decoded, poly, "roundtrip failed for d={d}");
        }
    }

    #[test]
    fn test_compress_decompress_accuracy() {
        for d in [1usize, 4, 5, 10, 11] {
            let max_err = ((Q as u32) + (1u32 << d)) / (1u32 << (d + 1));
            for x in 0..Q {
                let y = compress(d, x);
                assert!(y < (1u16 << d));
                let x_hat = decompress(d, y);
                assert!(x_hat < Q);

                // Cyclic distance modulo Q between x and x_hat must be <= ceil(q / 2^(d+1)).
                let diff = (i32::from(x) - i32::from(x_hat)).rem_euclid(i32::from(Q));
                let dist = diff.min(i32::from(Q) - diff) as u32;
                assert!(
                    dist <= max_err,
                    "d={d}, x={x}, x_hat={x_hat}, dist={dist} > max_err={max_err}"
                );
            }
        }
    }

    #[test]
    fn test_ntt_inverse_and_schoolbook_multiplication() {
        let mut f = [0u16; N];
        let mut g = [0u16; N];
        for i in 0..N {
            f[i] = ((i * 19 + 5) % usize::from(Q)) as u16;
            g[i] = ((i * 31 + 11) % usize::from(Q)) as u16;
        }

        // Round-trip NTT^-1(NTT(f)) == f
        let f_hat = ntt(&f);
        assert_eq!(inv_ntt(&f_hat), f);

        // Compare NTT multiplication against schoolbook multiplication in Z_q[x]/(x^256 + 1)
        let g_hat = ntt(&g);
        let ntt_prod = inv_ntt(&multiply_ntts(&f_hat, &g_hat));

        let mut schoolbook = [0i64; N];
        for i in 0..N {
            for j in 0..N {
                let idx = (i + j) % N;
                let sign = if i + j >= N { -1i64 } else { 1i64 };
                schoolbook[idx] += sign * i64::from(f[i]) * i64::from(g[j]);
            }
        }
        let expected: Poly = schoolbook
            .into_iter()
            .map(|c| c.rem_euclid(i64::from(Q)) as u16)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();

        assert_eq!(ntt_prod, expected);
    }

    #[test]
    fn test_all_param_sets_roundtrip_and_implicit_rejection() {
        for param_set in [
            MlKemParamSet::MlKem512,
            MlKemParamSet::MlKem768,
            MlKemParamSet::MlKem1024,
        ] {
            let (ek, dk) = keygen(param_set);
            assert_eq!(ek.as_bytes().len(), param_set.ek_bytes());
            assert_eq!(dk.as_bytes().len(), param_set.dk_bytes());
            assert_eq!(dk.encapsulation_key(), ek);

            let (ct, ss_enc) = encaps(&ek).unwrap();
            assert_eq!(ct.as_bytes().len(), param_set.ct_bytes());

            let ss_dec = decaps(&dk, &ct).unwrap();
            assert_eq!(ss_enc, ss_dec, "shared secret mismatch for {param_set:?}");

            // Tampering with any byte of ciphertext must trigger implicit rejection:
            // decaps succeeds and returns a different pseudorandom key equal to J(z || c_bad).
            let mut bad_ct_bytes = ct.as_bytes().to_vec();
            bad_ct_bytes[0] ^= 0x01;
            let bad_ct = Ciphertext::from_bytes(param_set, &bad_ct_bytes).unwrap();
            let ss_bad = decaps(&dk, &bad_ct).unwrap();
            assert_ne!(ss_bad, ss_enc);

            let z_offset = dk.as_bytes().len() - 32;
            let expected_k_bar = hash_j(&dk.as_bytes()[z_offset..], &bad_ct_bytes);
            assert_eq!(ss_bad, expected_k_bar);
        }
    }

    #[test]
    fn test_validation_checks_section_7() {
        let (ek, dk) = keygen(MlKemParamSet::MlKem512);

        // 1. Wrong lengths rejected.
        assert!(matches!(
            EncapsulationKey::from_bytes(MlKemParamSet::MlKem512, &ek.as_bytes()[..10]),
            Err(MlKemError::InvalidEncapsulationKeyLength { .. })
        ));
        assert!(matches!(
            DecapsulationKey::from_bytes(MlKemParamSet::MlKem512, &dk.as_bytes()[..10]),
            Err(MlKemError::InvalidDecapsulationKeyLength { .. })
        ));
        assert!(matches!(
            Ciphertext::from_bytes(MlKemParamSet::MlKem512, &[0u8; 10]),
            Err(MlKemError::InvalidCiphertextLength { .. })
        ));

        // 2. Modulus check: set first 12-bit coefficient of ek to 3329 (0xD01).
        let mut bad_ek = ek.as_bytes().to_vec();
        bad_ek[0] = 0x01;
        bad_ek[1] = (bad_ek[1] & 0xf0) | 0x0d;
        assert_eq!(
            EncapsulationKey::from_bytes(MlKemParamSet::MlKem512, &bad_ek),
            Err(MlKemError::InvalidEncapsulationKeyModulus)
        );

        // 3. Hash check in dk: flip a bit in embedded H(ek).
        let mut bad_dk = dk.as_bytes().to_vec();
        let h_idx = 768 * 2 + 32;
        bad_dk[h_idx] ^= 0x80;
        assert_eq!(
            DecapsulationKey::from_bytes(MlKemParamSet::MlKem512, &bad_dk),
            Err(MlKemError::InvalidDecapsulationKeyHash)
        );

        // 4. Parameter set mismatch between dk and ct.
        let (ek_768, _) = keygen(MlKemParamSet::MlKem768);
        let (ct_768, _) = encaps(&ek_768).unwrap();
        assert_eq!(decaps(&dk, &ct_768), Err(MlKemError::ParameterSetMismatch));
    }

    #[test]
    #[allow(deprecated)]
    fn test_cross_check_against_reference_ml_kem_crate() {
        use ml_kem::ExpandedKeyEncoding as _;

        let d = [0x24u8; 32];
        let z = [0x99u8; 32];
        let mut seed = [0u8; 64];
        seed[..32].copy_from_slice(&d);
        seed[32..].copy_from_slice(&z);

        // Cross-check KeyGen byte-for-byte on all three parameter sets.
        let (ek512, dk512) = keygen_from_seed(MlKemParamSet::MlKem512, &d, &z);
        let (ref_dk512, ref_ek512) = Ref512::from_seed(&Array::from(seed));
        assert_eq!(ek512.as_bytes(), ref_ek512.to_bytes().as_slice());
        assert_eq!(dk512.as_bytes(), ref_dk512.to_expanded_bytes().as_slice());

        let (ek768, dk768) = keygen_from_seed(MlKemParamSet::MlKem768, &d, &z);
        let (ref_dk768, ref_ek768) = Ref768::from_seed(&Array::from(seed));
        assert_eq!(ek768.as_bytes(), ref_ek768.to_bytes().as_slice());
        assert_eq!(dk768.as_bytes(), ref_dk768.to_expanded_bytes().as_slice());

        let (ek1024, dk1024) = keygen_from_seed(MlKemParamSet::MlKem1024, &d, &z);
        let (ref_dk1024, ref_ek1024) = Ref1024::from_seed(&Array::from(seed));
        assert_eq!(ek1024.as_bytes(), ref_ek1024.to_bytes().as_slice());
        assert_eq!(dk1024.as_bytes(), ref_dk1024.to_expanded_bytes().as_slice());

        // Cross-check Encaps -> Decaps interoperability in both directions:
        // 1) Our encaps -> reference crate decaps
        let (ct_ours, ss_ours) = encaps(&ek768).unwrap();
        let ref_ct = Array::try_from(ct_ours.as_bytes()).unwrap();
        let ref_ss = ref_dk768.decapsulate(&ref_ct);
        assert_eq!(ss_ours.as_slice(), ref_ss.as_slice());

        // 2) Reference crate encaps -> our decaps
        let (ref_ct2, ref_ss2) = ref_ek768.encapsulate();
        let ct_from_ref =
            Ciphertext::from_bytes(MlKemParamSet::MlKem768, ref_ct2.as_slice()).unwrap();
        let ss_from_ours = decaps(&dk768, &ct_from_ref).unwrap();
        assert_eq!(ss_from_ours.as_slice(), ref_ss2.as_slice());
    }
}

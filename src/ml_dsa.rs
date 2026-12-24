//! Pure-Rust, specification-faithful implementation of **ML-DSA** (Module-Lattice-Based
//! Digital Signature Algorithm), standardized in **NIST FIPS 204**:
//! <https://nvlpubs.nist.gov/nistpubs/FIPS/NIST.FIPS.204.pdf>
//!
//! # Design Goals
//!
//! This implementation follows FIPS 204 step-by-step using pure Rust (`sha3` for SHAKE128/256
//! and `rand` for OS randomness), prioritizing clarity and spec conformance over micro-optimizations:
//! - Reuses `ExpandA` ([`crate::dsa::expand_a`]) and `ExpandS` ([`crate::dsa::expand_s`]).
//! - Uses straightforward `i64` / `u32` modular arithmetic modulo `q = 8,380,417` rather than
//!   Montgomery or Barrett reductions.
//! - Exposes both the randomized external FIPS 204 API (`keygen`, `sign`, `verify` with context
//!   `ctx`) and deterministic internal primitives (`keygen_from_seed`, `sign_internal`,
//!   `verify_internal`) for reproducible testing and ACVP-style verification.
//!
//! # Architecture (FIPS 204 Algorithms)
//!
//! ```text
//!   ML-DSA External API (Algorithms 1–3)
//!     ├── keygen / keygen_from_seed         (Algorithms 1 & 6)
//!     ├── sign / sign_deterministic         (Algorithms 2 & 7, hedged / deterministic)
//!     └── verify / verify_internal          (Algorithms 3 & 8)
//!            │
//!            ▼
//!   Sampling & Expansion (Algorithms 29–34)
//!     ├── ExpandA                           (crate::dsa::expand_a, Algorithm 32)
//!     ├── ExpandS                           (crate::dsa::expand_s, Algorithm 33)
//!     ├── ExpandMask                        (Algorithm 34)
//!     └── SampleInBall                      (Algorithm 29)
//!            │
//!            ▼
//!   Encoding, Hints & NTT (Algorithms 9–28, 35–45)
//!     ├── SimpleBitPack/Unpack, BitPack/Unpack, HintBitPack/Unpack
//!     ├── pkEncode/Decode, skEncode/Decode, sigEncode/Decode, w1Encode
//!     ├── Power2Round, Decompose, HighBits, LowBits, MakeHint, UseHint
//!     └── NTT, NTT^-1 over R_q = Z_8380417[x]/(x^256 + 1) with ζ = 1753
//! ```

use core::fmt;
use rand::RngCore;
use rand::rngs::OsRng;
use sha3::Shake256;
use sha3::digest::{ExtendableOutput, Update, XofReader};

use crate::dsa::expand_a::{MlDsaParameterSet, N, NttPolyMat, Q as Q_U32, RHO_BYTES, expand_a};
use crate::dsa::expand_s::{Eta, RHO_PRIME_BYTES, expand_s};

// ============================================================================
// 1. Constants & Parameter Sets (FIPS 204 Section 4)
// ============================================================================

/// Prime modulus `q = 2^23 - 2^13 + 1 = 8,380,417`.
pub const Q: i64 = Q_U32 as i64;

/// Number of dropped low bits of `t` (`t = t1·2^d + t0`).
pub const D: u32 = 13;

/// Bit width of each packed `t1` coefficient: `t1 ∈ [0, 2^10 - 1]`.
pub const T1_BITS: usize = 10;

/// Maximum value of a `t1` coefficient (`2^T1_BITS - 1`).
pub const T1_MAX: u32 = (1 << T1_BITS) - 1;

/// Packed byte length of one `t1` polynomial: `N * T1_BITS / 8 = 320`.
pub const POLY_T1_BYTES: usize = N * T1_BITS / 8;

/// Primitive 512th root of unity modulo `q`: `1753^256 ≡ -1 (mod 8,380,417)`.
const ZETA: u64 = 1753;

/// Multiplicative inverse of `256` modulo `q`: `256 * 8,347,681 ≡ 1 (mod 8,380,417)`.
const INV_N: u64 = 8_347_681;

/// Byte length of seeds `ξ` (`xi`), `K`, and `rnd`.
pub const SEED_BYTES: usize = 32;

/// Byte length of `tr = H(pk, 64)` and `μ = H(tr || M', 64)`.
pub const TR_BYTES: usize = 64;

/// A polynomial in `R_q = Z_q[x] / (x^256 + 1)` (stored as centered or `[0, q)` values).
pub type Poly = [i64; N];

/// A vector of polynomials (`R_q^l` or `R_q^k`).
pub type PolyVec = Vec<Poly>;

/// Numeric parameters for a FIPS 204 ML-DSA parameter set (Section 4, Table 1 & 2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlDsaParams {
    /// Module rows (`k`: dimension of `t`, `s2`, `w`, `h`).
    pub k: usize,
    /// Module columns (`l`: dimension of `s1`, `y`, `z`).
    pub l: usize,
    /// Secret coefficient bound `η` (`s1`, `s2` coefficients lie in `[-η, η]`).
    pub eta: Eta,
    /// Challenge weight `τ` (number of `±1` coefficients in `c`).
    pub tau: usize,
    /// Security parameter `λ` in bits (`c_tilde` has `λ / 4` bytes).
    pub lambda: usize,
    /// Masking range `γ₁` (`y` coefficients lie in `[-(γ₁ - 1), γ₁]`).
    pub gamma1: i64,
    /// Bit-width of packed `z` / `y` coefficients (`18` for `γ₁ = 2^17`, `20` for `γ₁ = 2^19`).
    pub gamma1_bits: usize,
    /// High/low decomposition step (`α = 2·γ₂`, `(q - 1) % α == 0`).
    pub gamma2: i64,
    /// Maximum allowed Hamming weight `ω` of the hint vector `h`.
    pub omega: usize,
}

impl MlDsaParams {
    /// Returns the FIPS 204 parameters for the given [`MlDsaParameterSet`].
    pub const fn from_set(set: MlDsaParameterSet) -> Self {
        match set {
            MlDsaParameterSet::MlDsa44 => Self {
                k: 4,
                l: 4,
                eta: Eta::Two,
                tau: 39,
                lambda: 128,
                gamma1: 1 << 17,
                gamma1_bits: 18,
                gamma2: (Q - 1) / 88, // 95,232
                omega: 80,
            },
            MlDsaParameterSet::MlDsa65 => Self {
                k: 6,
                l: 5,
                eta: Eta::Four,
                tau: 49,
                lambda: 192,
                gamma1: 1 << 19,
                gamma1_bits: 20,
                gamma2: (Q - 1) / 32, // 261,888
                omega: 55,
            },
            MlDsaParameterSet::MlDsa87 => Self {
                k: 8,
                l: 7,
                eta: Eta::Two,
                tau: 60,
                lambda: 256,
                gamma1: 1 << 19,
                gamma1_bits: 20,
                gamma2: (Q - 1) / 32, // 261,888
                omega: 75,
            },
        }
    }

    /// Maximum norm contribution `β = τ · η` of `c · s1` and `c · s2`.
    pub const fn beta(self) -> i64 {
        (self.tau as i64) * (self.eta.as_i8() as i64)
    }

    /// Byte length of the challenge seed `c_tilde` (`λ / 4`).
    pub const fn c_tilde_bytes(self) -> usize {
        self.lambda / 4
    }

    /// Number of high-bits buckets `m = (q - 1) / (2 · γ₂)`.
    pub const fn w1_buckets(self) -> i64 {
        (Q - 1) / (2 * self.gamma2)
    }

    /// Bit-width per coefficient of `w1Encode` (`6` for ML-DSA-44, `4` for ML-DSA-65/87).
    pub const fn w1_bits(self) -> usize {
        bit_length((self.w1_buckets() - 1) as u32)
    }

    /// Bit-width per coefficient of `s1` / `s2` (`3` for `η = 2`, `4` for `η = 4`).
    pub const fn eta_bits(self) -> usize {
        match self.eta {
            Eta::Two => 3,
            Eta::Four => 4,
        }
    }

    /// Encoded public key size in bytes: `32 + POLY_T1_BYTES * k`.
    pub const fn pk_bytes(self) -> usize {
        RHO_BYTES + POLY_T1_BYTES * self.k
    }

    /// Encoded secret key size in bytes: `128 + 32 * ((l + k) * eta_bits + 13 * k)`.
    pub const fn sk_bytes(self) -> usize {
        128 + 32 * ((self.l + self.k) * self.eta_bits() + (D as usize) * self.k)
    }

    /// Encoded signature size in bytes: `c_tilde_bytes + 32 * l * gamma1_bits + omega + k`.
    pub const fn sig_bytes(self) -> usize {
        self.c_tilde_bytes() + 32 * self.l * self.gamma1_bits + self.omega + self.k
    }
}

/// Returns `ceil(log2(x + 1))` for `x > 0` (`bitlen(x)` in FIPS 204).
const fn bit_length(x: u32) -> usize {
    (u32::BITS - x.leading_zeros()) as usize
}

// ============================================================================
// 2. Public Types & Errors
// ============================================================================

/// Errors returned by ML-DSA parsing, signing, or verification helpers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MlDsaError {
    /// Context string `ctx` exceeded the FIPS 204 maximum of 255 bytes.
    ContextTooLong(usize),
    /// Public key byte length does not match `32 + 320 * k`.
    InvalidPublicKeyLength { expected: usize, actual: usize },
    /// Secret key byte length does not match the parameter set.
    InvalidSecretKeyLength { expected: usize, actual: usize },
    /// Secret key contains an out-of-range `s1`/`s2` coefficient during `BitUnpack`.
    InvalidSecretKeyEncoding,
    /// Signature byte length does not match the parameter set.
    InvalidSignatureLength { expected: usize, actual: usize },
    /// Parameter set mismatch between key and signature.
    ParameterSetMismatch,
}

impl fmt::Display for MlDsaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ContextTooLong(len) => {
                write!(
                    f,
                    "context string length {len} exceeds FIPS 204 limit of 255 bytes"
                )
            }
            Self::InvalidPublicKeyLength { expected, actual } => {
                write!(
                    f,
                    "invalid public key length: expected {expected}, got {actual}"
                )
            }
            Self::InvalidSecretKeyLength { expected, actual } => {
                write!(
                    f,
                    "invalid secret key length: expected {expected}, got {actual}"
                )
            }
            Self::InvalidSecretKeyEncoding => {
                write!(f, "secret key contains invalid s1/s2 coefficient encoding")
            }
            Self::InvalidSignatureLength { expected, actual } => {
                write!(
                    f,
                    "invalid signature length: expected {expected}, got {actual}"
                )
            }
            Self::ParameterSetMismatch => {
                write!(f, "parameter set mismatch between key and signature")
            }
        }
    }
}

impl std::error::Error for MlDsaError {}

/// Encoded ML-DSA public (verification) key: `pk = rho || SimpleBitPack(t1)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlDsaPublicKey {
    params: MlDsaParameterSet,
    bytes: Vec<u8>,
}

impl MlDsaPublicKey {
    /// Validates length and wraps an encoded public key.
    pub fn from_bytes(params: MlDsaParameterSet, bytes: &[u8]) -> Result<Self, MlDsaError> {
        let expected = MlDsaParams::from_set(params).pk_bytes();
        if bytes.len() != expected {
            return Err(MlDsaError::InvalidPublicKeyLength {
                expected,
                actual: bytes.len(),
            });
        }
        Ok(Self {
            params,
            bytes: bytes.to_vec(),
        })
    }

    /// Returns the parameter set of this public key.
    pub const fn param_set(&self) -> MlDsaParameterSet {
        self.params
    }

    /// Returns the canonical FIPS 204 byte encoding of `pk`.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// Encoded ML-DSA secret (signing) key: `sk = rho || K || tr || s1 || s2 || t0`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlDsaSecretKey {
    params: MlDsaParameterSet,
    bytes: Vec<u8>,
}

impl MlDsaSecretKey {
    /// Validates length and decodability of `s1`/`s2` and wraps an encoded secret key.
    pub fn from_bytes(params: MlDsaParameterSet, bytes: &[u8]) -> Result<Self, MlDsaError> {
        let p = MlDsaParams::from_set(params);
        if bytes.len() != p.sk_bytes() {
            return Err(MlDsaError::InvalidSecretKeyLength {
                expected: p.sk_bytes(),
                actual: bytes.len(),
            });
        }
        if sk_decode(p, bytes).is_none() {
            return Err(MlDsaError::InvalidSecretKeyEncoding);
        }
        Ok(Self {
            params,
            bytes: bytes.to_vec(),
        })
    }

    /// Returns the parameter set of this secret key.
    pub const fn param_set(&self) -> MlDsaParameterSet {
        self.params
    }

    /// Returns the canonical FIPS 204 byte encoding of `sk`.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// Encoded ML-DSA signature: `sigma = c_tilde || BitPack(z) || HintBitPack(h)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlDsaSignature {
    params: MlDsaParameterSet,
    bytes: Vec<u8>,
}

impl MlDsaSignature {
    /// Validates length and wraps an encoded signature (full hint decoding occurs in `verify`).
    pub fn from_bytes(params: MlDsaParameterSet, bytes: &[u8]) -> Result<Self, MlDsaError> {
        let expected = MlDsaParams::from_set(params).sig_bytes();
        if bytes.len() != expected {
            return Err(MlDsaError::InvalidSignatureLength {
                expected,
                actual: bytes.len(),
            });
        }
        Ok(Self {
            params,
            bytes: bytes.to_vec(),
        })
    }

    /// Returns the parameter set of this signature.
    pub const fn param_set(&self) -> MlDsaParameterSet {
        self.params
    }

    /// Returns the canonical FIPS 204 byte encoding of `σ`.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
}

// ============================================================================
// 3. SHAKE256 Helpers & Message Formatting (FIPS 204 Section 3.6 & Section 5)
// ============================================================================

/// Computes `H(input_parts, out_len)` using `SHAKE256`.
fn shake256_xof(parts: &[&[u8]], out_len: usize) -> Vec<u8> {
    let mut hasher = Shake256::default();
    for part in parts {
        hasher.update(part);
    }
    let mut reader = hasher.finalize_xof();
    let mut out = vec![0u8; out_len];
    reader.read(&mut out);
    out
}

/// Formats `M' = IntegerToBytes(0, 1) || IntegerToBytes(|ctx|, 1) || ctx || M`
/// for pure ML-DSA domain separation (FIPS 204 Algorithms 2 & 3).
fn format_message_prime(message: &[u8], ctx: &[u8]) -> Result<Vec<u8>, MlDsaError> {
    if ctx.len() > 255 {
        return Err(MlDsaError::ContextTooLong(ctx.len()));
    }
    let mut out = Vec::with_capacity(2 + ctx.len() + message.len());
    out.push(0x00);
    out.push(ctx.len() as u8);
    out.extend_from_slice(ctx);
    out.extend_from_slice(message);
    Ok(out)
}

// ============================================================================
// 4. Bit/Byte Packing & Encoding (FIPS 204 Algorithms 16–28)
// ============================================================================

fn bytes_to_bits(bytes: &[u8]) -> Vec<u8> {
    let mut bits = Vec::with_capacity(bytes.len() * 8);
    for &byte in bytes {
        for j in 0..8 {
            bits.push((byte >> j) & 1);
        }
    }
    bits
}

fn bits_to_bytes(bits: &[u8]) -> Vec<u8> {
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

/// FIPS 204 Algorithm 16: `SimpleBitPack(w, b)`.
///
/// Packs `N = 256` integers in `[0, b]` using `bitlen(b)` bits per coefficient.
fn simple_bit_pack(w: &Poly, b: u32) -> Vec<u8> {
    let bitlen = bit_length(b);
    let mut bits = Vec::with_capacity(N * bitlen);
    for &coeff in w {
        debug_assert!(coeff >= 0 && (coeff as u32) <= b);
        let mut val = coeff as u32;
        for _ in 0..bitlen {
            bits.push((val & 1) as u8);
            val >>= 1;
        }
    }
    bits_to_bytes(&bits)
}

/// FIPS 204 Algorithm 18: `SimpleBitUnpack(v, b)`.
fn simple_bit_unpack(v: &[u8], b: u32) -> Poly {
    let bitlen = bit_length(b);
    assert_eq!(v.len(), 32 * bitlen);
    let bits = bytes_to_bits(v);
    let mut w = [0i64; N];
    for (i, slot) in w.iter_mut().enumerate() {
        let mut val = 0i64;
        for j in 0..bitlen {
            val |= i64::from(bits[i * bitlen + j]) << j;
        }
        *slot = val;
    }
    w
}

/// FIPS 204 Algorithm 17: `BitPack(w, a, b)`.
///
/// Encodes signed integers `w[i] ∈ [-a, b]` as non-negative `b - w[i] ∈ [0, a + b]`.
fn bit_pack(w: &Poly, a: i64, b: i64) -> Vec<u8> {
    let bitlen = bit_length((a + b) as u32);
    let mut bits = Vec::with_capacity(N * bitlen);
    for &coeff in w {
        debug_assert!(
            (-a..=b).contains(&coeff),
            "coeff {coeff} out of [-{a}, {b}]"
        );
        let mut val = (b - coeff) as u32;
        for _ in 0..bitlen {
            bits.push((val & 1) as u8);
            val >>= 1;
        }
    }
    bits_to_bytes(&bits)
}

/// FIPS 204 Algorithm 19: `BitUnpack(v, a, b)`.
///
/// Returns `None` if any decoded value `b - val` falls below `-a` (i.e. `val > a + b`).
fn bit_unpack(v: &[u8], a: i64, b: i64) -> Option<Poly> {
    let bitlen = bit_length((a + b) as u32);
    if v.len() != 32 * bitlen {
        return None;
    }
    let bits = bytes_to_bits(v);
    let max_val = a + b;
    let mut w = [0i64; N];
    for (i, slot) in w.iter_mut().enumerate() {
        let mut val = 0i64;
        for j in 0..bitlen {
            val |= i64::from(bits[i * bitlen + j]) << j;
        }
        if val > max_val {
            return None;
        }
        *slot = b - val;
    }
    Some(w)
}

/// FIPS 204 Algorithm 20: `HintBitPack(h)`.
fn hint_bit_pack(h: &[[u8; N]], omega: usize) -> Vec<u8> {
    let k = h.len();
    let mut y = vec![0u8; omega + k];
    let mut index = 0usize;
    for (i, poly) in h.iter().enumerate() {
        for (j, &bit) in poly.iter().enumerate() {
            if bit != 0 {
                y[index] = j as u8;
                index += 1;
            }
        }
        y[omega + i] = index as u8;
    }
    y
}

/// FIPS 204 Algorithm 21: `HintBitUnpack(y)`.
///
/// Enforces all FIPS 204 canonical encoding rules: cumulative counts are
/// non-decreasing and `<= omega`, indices per polynomial are strictly increasing,
/// and all unused bytes in `y[Index..omega]` are zero.
fn hint_bit_unpack(y: &[u8], k: usize, omega: usize) -> Option<Vec<[u8; N]>> {
    if y.len() != omega + k {
        return None;
    }
    let mut h = vec![[0u8; N]; k];
    let mut index = 0usize;

    for i in 0..k {
        let limit = y[omega + i] as usize;
        if limit < index || limit > omega {
            return None;
        }
        let first = index;
        while index < limit {
            if index > first && y[index - 1] >= y[index] {
                return None;
            }
            h[i][y[index] as usize] = 1;
            index += 1;
        }
    }

    // Trailing unused hint slots must be zero-padded.
    if y[index..omega].iter().any(|&b| b != 0) {
        return None;
    }
    Some(h)
}

/// FIPS 204 Algorithm 22: `pkEncode(rho, t1)`.
fn pk_encode(rho: &[u8; RHO_BYTES], t1: &[Poly]) -> Vec<u8> {
    let mut pk = Vec::with_capacity(RHO_BYTES + POLY_T1_BYTES * t1.len());
    pk.extend_from_slice(rho);
    for poly in t1 {
        pk.extend_from_slice(&simple_bit_pack(poly, T1_MAX));
    }
    pk
}

/// FIPS 204 Algorithm 23: `pkDecode(pk)`.
fn pk_decode(p: MlDsaParams, pk: &[u8]) -> ([u8; RHO_BYTES], PolyVec) {
    let rho: [u8; RHO_BYTES] = pk[..RHO_BYTES].try_into().unwrap();
    let mut t1 = Vec::with_capacity(p.k);
    for i in 0..p.k {
        let start = RHO_BYTES + POLY_T1_BYTES * i;
        t1.push(simple_bit_unpack(&pk[start..start + POLY_T1_BYTES], T1_MAX));
    }
    (rho, t1)
}

/// FIPS 204 Algorithm 24: `skEncode(rho, K, tr, s1, s2, t0)`.
fn sk_encode(
    p: MlDsaParams,
    rho: &[u8; RHO_BYTES],
    key: &[u8; SEED_BYTES],
    tr: &[u8; TR_BYTES],
    s1: &[Poly],
    s2: &[Poly],
    t0: &[Poly],
) -> Vec<u8> {
    let eta = p.eta.as_i8() as i64;
    let half_d = 1i64 << (D - 1);
    let mut sk = Vec::with_capacity(p.sk_bytes());
    sk.extend_from_slice(rho);
    sk.extend_from_slice(key);
    sk.extend_from_slice(tr);
    for poly in s1 {
        sk.extend_from_slice(&bit_pack(poly, eta, eta));
    }
    for poly in s2 {
        sk.extend_from_slice(&bit_pack(poly, eta, eta));
    }
    for poly in t0 {
        sk.extend_from_slice(&bit_pack(poly, half_d - 1, half_d));
    }
    sk
}

struct DecodedSk {
    rho: [u8; RHO_BYTES],
    key: [u8; SEED_BYTES],
    tr: [u8; TR_BYTES],
    s1: PolyVec,
    s2: PolyVec,
    t0: PolyVec,
}

/// FIPS 204 Algorithm 25: `skDecode(sk)`.
fn sk_decode(p: MlDsaParams, sk: &[u8]) -> Option<DecodedSk> {
    if sk.len() != p.sk_bytes() {
        return None;
    }
    let rho: [u8; RHO_BYTES] = sk[..32].try_into().ok()?;
    let key: [u8; SEED_BYTES] = sk[32..64].try_into().ok()?;
    let tr: [u8; TR_BYTES] = sk[64..128].try_into().ok()?;

    let eta = p.eta.as_i8() as i64;
    let eta_poly_bytes = 32 * p.eta_bits();
    let t0_poly_bytes = 32 * (D as usize);
    let half_d = 1i64 << (D - 1);

    let mut offset = 128;
    let mut s1 = Vec::with_capacity(p.l);
    for _ in 0..p.l {
        s1.push(bit_unpack(&sk[offset..offset + eta_poly_bytes], eta, eta)?);
        offset += eta_poly_bytes;
    }

    let mut s2 = Vec::with_capacity(p.k);
    for _ in 0..p.k {
        s2.push(bit_unpack(&sk[offset..offset + eta_poly_bytes], eta, eta)?);
        offset += eta_poly_bytes;
    }

    let mut t0 = Vec::with_capacity(p.k);
    for _ in 0..p.k {
        t0.push(bit_unpack(
            &sk[offset..offset + t0_poly_bytes],
            half_d - 1,
            half_d,
        )?);
        offset += t0_poly_bytes;
    }

    Some(DecodedSk {
        rho,
        key,
        tr,
        s1,
        s2,
        t0,
    })
}

/// FIPS 204 Algorithm 26: `sigEncode(c_tilde, z, h)`.
fn sig_encode(p: MlDsaParams, c_tilde: &[u8], z: &[Poly], h: &[[u8; N]]) -> Vec<u8> {
    let mut sig = Vec::with_capacity(p.sig_bytes());
    sig.extend_from_slice(c_tilde);
    for poly in z {
        sig.extend_from_slice(&bit_pack(poly, p.gamma1 - 1, p.gamma1));
    }
    sig.extend_from_slice(&hint_bit_pack(h, p.omega));
    sig
}

/// FIPS 204 Algorithm 27: `sigDecode(sigma)`.
fn sig_decode(p: MlDsaParams, sig: &[u8]) -> Option<(Vec<u8>, PolyVec, Vec<[u8; N]>)> {
    if sig.len() != p.sig_bytes() {
        return None;
    }
    let c_len = p.c_tilde_bytes();
    let z_poly_bytes = 32 * p.gamma1_bits;
    let c_tilde = sig[..c_len].to_vec();

    let mut offset = c_len;
    let mut z = Vec::with_capacity(p.l);
    for _ in 0..p.l {
        z.push(bit_unpack(
            &sig[offset..offset + z_poly_bytes],
            p.gamma1 - 1,
            p.gamma1,
        )?);
        offset += z_poly_bytes;
    }

    let h = hint_bit_unpack(&sig[offset..], p.k, p.omega)?;
    Some((c_tilde, z, h))
}

/// FIPS 204 Algorithm 28: `w1Encode(w1)`.
fn w1_encode(p: MlDsaParams, w1: &[Poly]) -> Vec<u8> {
    let max_val = (p.w1_buckets() - 1) as u32;
    let mut out = Vec::with_capacity(p.k * 32 * p.w1_bits());
    for poly in w1 {
        out.extend_from_slice(&simple_bit_pack(poly, max_val));
    }
    out
}

// ============================================================================
// 5. Sampling Algorithms (FIPS 204 Algorithms 29 & 34)
// ============================================================================

/// FIPS 204 Algorithm 29: `SampleInBall(rho)`.
///
/// Deterministically expands the challenge seed `c_tilde` (`λ / 4` bytes) into a
/// polynomial `c ∈ R_q` with exactly `τ` coefficients in `{+1, -1}` (stored as
/// `{1, Q - 1}` or signed `{1, -1}` — here `{1, Q - 1}` in standard `[0, Q)`).
pub fn sample_in_ball(c_tilde: &[u8], tau: usize) -> Poly {
    let mut hasher = Shake256::default();
    hasher.update(c_tilde);
    let mut reader = hasher.finalize_xof();

    let mut s = [0u8; 8];
    reader.read(&mut s);
    let h_bits = bytes_to_bits(&s);

    let mut c = [0i64; N];
    let mut byte = [0u8; 1];

    for i in (N - tau)..N {
        let j = loop {
            reader.read(&mut byte);
            let cand = byte[0] as usize;
            if cand <= i {
                break cand;
            }
        };
        c[i] = c[j];
        let sign_bit = h_bits[i + tau - N];
        c[j] = if sign_bit == 0 { 1 } else { Q - 1 };
    }
    c
}

/// FIPS 204 Algorithm 34: `ExpandMask(rho_double_prime, mu)`.
///
/// Samples masking vector `y ∈ R_q^l` with coefficients in `[-(γ₁ - 1), γ₁]`.
fn expand_mask(p: MlDsaParams, rho_double_prime: &[u8; 64], mu: usize) -> PolyVec {
    let poly_bytes = 32 * p.gamma1_bits;
    let mut seed = [0u8; 66];
    seed[..64].copy_from_slice(rho_double_prime);

    let mut y = Vec::with_capacity(p.l);
    for r in 0..p.l {
        let nonce = ((mu + r) as u16).to_le_bytes();
        seed[64..].copy_from_slice(&nonce);
        let v = shake256_xof(&[&seed], poly_bytes);
        y.push(
            bit_unpack(&v, p.gamma1 - 1, p.gamma1).expect("bit_unpack matches exact gamma1 bits"),
        );
    }
    y
}

// ============================================================================
// 6. High/Low Bit Decomposition & Hints (FIPS 204 Algorithms 35–40)
// ============================================================================

/// FIPS 204 Algorithm 35: `Power2Round(r)`.
///
/// Splits `r mod q` into `(r1, r0)` with `r ≡ r1·2^d + r0 (mod q)` and `r0 ∈ (-2^{d-1}, 2^{d-1}]`.
pub fn power2round(r: i64) -> (i64, i64) {
    let r_plus = r.rem_euclid(Q);
    let two_d = 1i64 << D;
    let half_d = 1i64 << (D - 1);
    let mut r0 = r_plus % two_d;
    if r0 > half_d {
        r0 -= two_d;
    }
    let r1 = (r_plus - r0) / two_d;
    (r1, r0)
}

/// FIPS 204 Algorithm 36: `Decompose(r)`.
///
/// Splits `r mod q` into `(r1, r0)` with `r ≡ r1·(2γ₂) + r0 (mod q)` and `r0 ∈ [-γ₂, γ₂]`.
pub fn decompose(r: i64, gamma2: i64) -> (i64, i64) {
    let r_plus = r.rem_euclid(Q);
    let alpha = 2 * gamma2;
    let mut r0 = r_plus % alpha;
    if r0 > gamma2 {
        r0 -= alpha;
    }
    if r_plus - r0 == Q - 1 {
        (0, r0 - 1)
    } else {
        ((r_plus - r0) / alpha, r0)
    }
}

/// FIPS 204 Algorithm 37: `HighBits(r)`.
fn high_bits(r: i64, gamma2: i64) -> i64 {
    decompose(r, gamma2).0
}

/// FIPS 204 Algorithm 38: `LowBits(r)`.
fn low_bits(r: i64, gamma2: i64) -> i64 {
    decompose(r, gamma2).1
}

/// FIPS 204 Algorithm 39: `MakeHint(z, r)`.
fn make_hint(z: i64, r: i64, gamma2: i64) -> u8 {
    let r1 = high_bits(r, gamma2);
    let v1 = high_bits((r + z).rem_euclid(Q), gamma2);
    u8::from(r1 != v1)
}

/// FIPS 204 Algorithm 40: `UseHint(h, r)`.
fn use_hint(h: u8, r: i64, gamma2: i64) -> i64 {
    let m = (Q - 1) / (2 * gamma2);
    let (r1, r0) = decompose(r, gamma2);
    if h == 0 {
        r1
    } else if r0 > 0 {
        (r1 + 1).rem_euclid(m)
    } else {
        (r1 - 1).rem_euclid(m)
    }
}

// ============================================================================
// 7. Number Theoretic Transform & Ring Operations (FIPS 204 Algorithms 41–45)
// ============================================================================

const fn mod_pow_u64(mut base: u64, mut exp: u64) -> u64 {
    let q = Q as u64;
    let mut acc = 1u64;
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

// reverse_bits 的使用是为了使算法更加高效  Cooley-Tukey
// 256 次负循环卷积 所以要reverse_bits
fn ntt_zetas() -> [u64; N] {
    let mut zetas = [0u64; N];
    for (i, slot) in zetas.iter_mut().enumerate() {
        *slot = mod_pow_u64(ZETA, (i as u8).reverse_bits() as u64);
    }
    zetas
}

/// FIPS 204 Algorithm 41: `NTT(w)`.
pub fn ntt(w: &Poly, zetas: &[u64; N]) -> Poly {
    let q = Q as u64;
    let mut w_hat = [0u64; N];
    for (dst, &src) in w_hat.iter_mut().zip(w.iter()) {
        *dst = src.rem_euclid(Q) as u64;
    }

    let mut m = 0usize;
    let mut len = 128usize;
    while len >= 1 {
        let mut start = 0usize;
        while start < N {
            m += 1;
            let z = zetas[m];
            for j in start..start + len {
                let t = (z * w_hat[j + len]) % q;
                w_hat[j + len] = (w_hat[j] + q - t) % q;
                w_hat[j] = (w_hat[j] + t) % q;
            }
            start += 2 * len;
        }
        len >>= 1;
    }

    let mut out = [0i64; N];
    for (dst, src) in out.iter_mut().zip(w_hat) {
        *dst = src as i64;
    }
    out
}

/// FIPS 204 Algorithm 42: `NTT^-1(w_hat)`.
pub fn inv_ntt(w_hat: &Poly, zetas: &[u64; N]) -> Poly {
    let q = Q as u64;
    let mut w = [0u64; N];
    for (dst, &src) in w.iter_mut().zip(w_hat.iter()) {
        *dst = src.rem_euclid(Q) as u64;
    }

    let mut m = N;
    let mut len = 1usize;
    while len < N {
        let mut start = 0usize;
        while start < N {
            m -= 1;
            let z = q - zetas[m];
            for j in start..start + len {
                let t = w[j];
                w[j] = (t + w[j + len]) % q;
                w[j + len] = (z * ((t + q - w[j + len]) % q)) % q;
            }
            start += 2 * len;
        }
        len <<= 1;
    }

    let mut out = [0i64; N];
    for (dst, src) in out.iter_mut().zip(w) {
        *dst = ((src * INV_N) % q) as i64;
    }
    out
}

fn poly_add(a: &Poly, b: &Poly) -> Poly {
    let mut out = [0i64; N];
    for i in 0..N {
        out[i] = (a[i] + b[i]).rem_euclid(Q);
    }
    out
}

fn poly_sub(a: &Poly, b: &Poly) -> Poly {
    let mut out = [0i64; N];
    for i in 0..N {
        out[i] = (a[i] - b[i]).rem_euclid(Q);
    }
    out
}

fn poly_neg(a: &Poly) -> Poly {
    let mut out = [0i64; N];
    for i in 0..N {
        out[i] = (-a[i]).rem_euclid(Q);
    }
    out
}

fn poly_pointwise_ntt(a_hat: &Poly, b_hat: &Poly) -> Poly {
    let mut out = [0i64; N];
    for i in 0..N {
        out[i] = ((a_hat[i] * b_hat[i]) % Q) as i64;
    }
    out
}

fn mat_vec_ntt_mul(a_hat: &NttPolyMat, v_hat: &[Poly]) -> PolyVec {
    a_hat
        .iter()
        .map(|row| {
            let mut acc = [0i64; N];
            for (aij, vj) in row.iter().zip(v_hat.iter()) {
                for idx in 0..N {
                    acc[idx] = (acc[idx] + i64::from(aij[idx]) * vj[idx]) % Q;
                }
            }
            acc
        })
        .collect()
}

fn vec_add(a: &[Poly], b: &[Poly]) -> PolyVec {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| poly_add(x, y))
        .collect()
}

fn vec_sub(a: &[Poly], b: &[Poly]) -> PolyVec {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| poly_sub(x, y))
        .collect()
}

/// Converts a `[0, Q)` coefficient into its centered representative in `[-(Q-1)/2, (Q-1)/2]`.
fn center_mod_q(c: i64) -> i64 {
    let c = c.rem_euclid(Q);
    if c > (Q - 1) / 2 { c - Q } else { c }
}

/// Returns the centered infinity norm `||v||_∞` across all polynomials in `v`.
fn vec_norm_inf(v: &[Poly]) -> i64 {
    v.iter()
        .flat_map(|p| p.iter())
        .map(|&c| center_mod_q(c).abs())
        .max()
        .unwrap_or(0)
}

fn bounded_to_poly(bp: &[i8; N]) -> Poly {
    let mut out = [0i64; N];
    for (dst, &src) in out.iter_mut().zip(bp.iter()) {
        *dst = i64::from(src);
    }
    out
}

// ============================================================================
// 8. Core FIPS 204 Algorithms: KeyGen, Sign, Verify (Algorithms 1–3, 6–8)
// ============================================================================

/// FIPS 204 Algorithm 6: `ML-DSA.KeyGen_internal(ξ)`.
///
/// Deterministically generates `(pk, sk)` from a 32-byte seed `xi`.
pub fn keygen_from_seed(
    param_set: MlDsaParameterSet,
    xi: &[u8; SEED_BYTES],
) -> (MlDsaPublicKey, MlDsaSecretKey) {
    let p = MlDsaParams::from_set(param_set);
    let zetas = ntt_zetas();

    // H(ξ || IntegerToBytes(k, 1) || IntegerToBytes(l, 1), 128)
    let expanded = shake256_xof(&[xi, &[p.k as u8, p.l as u8]], 128);
    let rho: [u8; RHO_BYTES] = expanded[..32].try_into().unwrap();
    let rho_prime: [u8; RHO_PRIME_BYTES] = expanded[32..96].try_into().unwrap();
    let key: [u8; SEED_BYTES] = expanded[96..128].try_into().unwrap();

    // Matrix A_hat ∈ T_q^{k × l} and secret vectors s1 ∈ R_q^l, s2 ∈ R_q^k.
    let a_hat = expand_a(&rho, p.k, p.l);
    let secrets = expand_s(&rho_prime, p.k, p.l, p.eta);

    let s1: PolyVec = secrets.s1.iter().map(bounded_to_poly).collect();
    let s2: PolyVec = secrets.s2.iter().map(bounded_to_poly).collect();

    let s1_hat: PolyVec = s1.iter().map(|poly| ntt(poly, &zetas)).collect();
    let as1: PolyVec = mat_vec_ntt_mul(&a_hat, &s1_hat)
        .iter()
        .map(|poly| inv_ntt(poly, &zetas))
        .collect();
    let t = vec_add(&as1, &s2);

    // Split t = t1 · 2^d + t0 coefficient-wise.
    let mut t1 = Vec::with_capacity(p.k);
    let mut t0 = Vec::with_capacity(p.k);
    for poly in &t {
        let mut p1 = [0i64; N];
        let mut p0 = [0i64; N];
        for i in 0..N {
            let (hi, lo) = power2round(poly[i]);
            p1[i] = hi;
            p0[i] = lo;
        }
        t1.push(p1);
        t0.push(p0);
    }

    let pk_bytes = pk_encode(&rho, &t1);
    let tr: [u8; TR_BYTES] = shake256_xof(&[&pk_bytes], TR_BYTES).try_into().unwrap();
    let sk_bytes = sk_encode(p, &rho, &key, &tr, &s1, &s2, &t0);

    (
        MlDsaPublicKey {
            params: param_set,
            bytes: pk_bytes,
        },
        MlDsaSecretKey {
            params: param_set,
            bytes: sk_bytes,
        },
    )
}

/// FIPS 204 Algorithm 1: `ML-DSA.KeyGen()`.
///
/// Generates a fresh `(MlDsaPublicKey, MlDsaSecretKey)` pair using `OsRng`.
pub fn keygen(param_set: MlDsaParameterSet) -> (MlDsaPublicKey, MlDsaSecretKey) {
    let mut xi = [0u8; SEED_BYTES];
    OsRng.fill_bytes(&mut xi);
    keygen_from_seed(param_set, &xi)
}

/// FIPS 204 Algorithm 7: `ML-DSA.Sign_internal(sk, M', rnd)`.
///
/// Signs the formatted message `M'` using explicit 32-byte randomness `rnd`
/// (pass `[0u8; 32]` for FIPS 204 deterministic mode, or random bytes for hedged mode).
pub fn sign_internal(
    sk: &MlDsaSecretKey,
    m_prime: &[u8],
    rnd: &[u8; SEED_BYTES],
) -> Result<MlDsaSignature, MlDsaError> {
    let p = MlDsaParams::from_set(sk.params);
    let decoded = sk_decode(p, &sk.bytes).ok_or(MlDsaError::InvalidSecretKeyEncoding)?;
    let zetas = ntt_zetas();

    let s1_hat: PolyVec = decoded.s1.iter().map(|poly| ntt(poly, &zetas)).collect();
    let s2_hat: PolyVec = decoded.s2.iter().map(|poly| ntt(poly, &zetas)).collect();
    let t0_hat: PolyVec = decoded.t0.iter().map(|poly| ntt(poly, &zetas)).collect();

    let a_hat = expand_a(&decoded.rho, p.k, p.l);
    let mu = shake256_xof(&[&decoded.tr, m_prime], TR_BYTES);
    let rho_double_prime: [u8; 64] = shake256_xof(&[&decoded.key, rnd, &mu], 64)
        .try_into()
        .unwrap();

    let beta = p.beta();
    let mut kappa = 0usize;

    loop {
        let y = expand_mask(p, &rho_double_prime, kappa);
        let y_hat: PolyVec = y.iter().map(|poly| ntt(poly, &zetas)).collect();
        let w: PolyVec = mat_vec_ntt_mul(&a_hat, &y_hat)
            .iter()
            .map(|poly| inv_ntt(poly, &zetas))
            .collect();

        let w1: PolyVec = w
            .iter()
            .map(|poly| poly.map(|c| high_bits(c, p.gamma2)))
            .collect();
        let w1_bytes = w1_encode(p, &w1);
        let c_tilde = shake256_xof(&[&mu, &w1_bytes], p.c_tilde_bytes());
        let c = sample_in_ball(&c_tilde, p.tau);
        let c_hat = ntt(&c, &zetas);

        let cs1: PolyVec = s1_hat
            .iter()
            .map(|s| inv_ntt(&poly_pointwise_ntt(&c_hat, s), &zetas))
            .collect();
        let cs2: PolyVec = s2_hat
            .iter()
            .map(|s| inv_ntt(&poly_pointwise_ntt(&c_hat, s), &zetas))
            .collect();

        // z = y + c·s1, centered in (-q/2, q/2] so BitPack and ||z||_∞ work cleanly.
        let z: PolyVec = vec_add(&y, &cs1)
            .into_iter()
            .map(|poly| poly.map(center_mod_q))
            .collect();

        let w_minus_cs2 = vec_sub(&w, &cs2);
        let r0: PolyVec = w_minus_cs2
            .iter()
            .map(|poly| poly.map(|c_val| low_bits(c_val, p.gamma2)))
            .collect();

        if vec_norm_inf(&z) < p.gamma1 - beta && vec_norm_inf(&r0) < p.gamma2 - beta {
            let ct0: PolyVec = t0_hat
                .iter()
                .map(|t| inv_ntt(&poly_pointwise_ntt(&c_hat, t), &zetas))
                .collect();

            if vec_norm_inf(&ct0) < p.gamma2 {
                let mut h = Vec::with_capacity(p.k);
                let mut hint_weight = 0usize;
                for i in 0..p.k {
                    let neg_ct0 = poly_neg(&ct0[i]);
                    let r_vec = poly_add(&w_minus_cs2[i], &ct0[i]);
                    let mut h_poly = [0u8; N];
                    for j in 0..N {
                        let bit = make_hint(neg_ct0[j], r_vec[j], p.gamma2);
                        h_poly[j] = bit;
                        hint_weight += usize::from(bit);
                    }
                    h.push(h_poly);
                }

                if hint_weight <= p.omega {
                    return Ok(MlDsaSignature {
                        params: sk.params,
                        bytes: sig_encode(p, &c_tilde, &z, &h),
                    });
                }
            }
        }

        kappa += p.l;
    }
}

/// FIPS 204 Algorithm 2: `ML-DSA.Sign(sk, M, ctx)` (hedged mode using `OsRng`).
pub fn sign(sk: &MlDsaSecretKey, message: &[u8], ctx: &[u8]) -> Result<MlDsaSignature, MlDsaError> {
    let m_prime = format_message_prime(message, ctx)?;
    let mut rnd = [0u8; SEED_BYTES];
    OsRng.fill_bytes(&mut rnd);
    sign_internal(sk, &m_prime, &rnd)
}

/// FIPS 204 Algorithm 2: `ML-DSA.Sign(sk, M, ctx)` (deterministic mode with `rnd = 0^32`).
pub fn sign_deterministic(
    sk: &MlDsaSecretKey,
    message: &[u8],
    ctx: &[u8],
) -> Result<MlDsaSignature, MlDsaError> {
    let m_prime = format_message_prime(message, ctx)?;
    sign_internal(sk, &m_prime, &[0u8; SEED_BYTES])
}

/// FIPS 204 Algorithm 8: `ML-DSA.Verify_internal(pk, M', σ)`.
pub fn verify_internal(
    pk: &MlDsaPublicKey,
    m_prime: &[u8],
    sig: &MlDsaSignature,
) -> Result<bool, MlDsaError> {
    if pk.params != sig.params {
        return Err(MlDsaError::ParameterSetMismatch);
    }
    let p = MlDsaParams::from_set(pk.params);
    if pk.bytes.len() != p.pk_bytes() {
        return Err(MlDsaError::InvalidPublicKeyLength {
            expected: p.pk_bytes(),
            actual: pk.bytes.len(),
        });
    }
    let Some((c_tilde, z, h)) = sig_decode(p, &sig.bytes) else {
        return Ok(false);
    };

    if vec_norm_inf(&z) >= p.gamma1 - p.beta() {
        return Ok(false);
    }

    let zetas = ntt_zetas();
    let (rho, t1) = pk_decode(p, &pk.bytes);
    let a_hat = expand_a(&rho, p.k, p.l);
    let tr = shake256_xof(&[&pk.bytes], TR_BYTES);
    let mu = shake256_xof(&[&tr, m_prime], TR_BYTES);

    let c = sample_in_ball(&c_tilde, p.tau);
    let c_hat = ntt(&c, &zetas);
    let z_hat: PolyVec = z.iter().map(|poly| ntt(poly, &zetas)).collect();
    let az_hat = mat_vec_ntt_mul(&a_hat, &z_hat);

    // w'_approx = NTT^-1(A_hat ∘ NTT(z) - NTT(c) ∘ NTT(t1 · 2^d))
    let mut w1_prime = Vec::with_capacity(p.k);
    for i in 0..p.k {
        let mut t1_shifted = [0i64; N];
        for j in 0..N {
            t1_shifted[j] = (t1[i][j] << D) % Q;
        }
        let ct1_hat = poly_pointwise_ntt(&c_hat, &ntt(&t1_shifted, &zetas));
        let w_approx = inv_ntt(&poly_sub(&az_hat[i], &ct1_hat), &zetas);

        let mut w1_poly = [0i64; N];
        for j in 0..N {
            w1_poly[j] = use_hint(h[i][j], w_approx[j], p.gamma2);
        }
        w1_prime.push(w1_poly);
    }

    let w1_prime_bytes = w1_encode(p, &w1_prime);
    let c_tilde_prime = shake256_xof(&[&mu, &w1_prime_bytes], p.c_tilde_bytes());
    Ok(c_tilde == c_tilde_prime)
}

/// FIPS 204 Algorithm 3: `ML-DSA.Verify(pk, M, σ, ctx)`.
pub fn verify(
    pk: &MlDsaPublicKey,
    message: &[u8],
    sig: &MlDsaSignature,
    ctx: &[u8],
) -> Result<bool, MlDsaError> {
    let m_prime = format_message_prime(message, ctx)?;
    verify_internal(pk, &m_prime, sig)
}

// ============================================================================
// 9. Unit & Cross-Implementation Verification Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use pqcrypto_mldsa::{mldsa44, mldsa65, mldsa87};
    use pqcrypto_traits::sign::{DetachedSignature as _, PublicKey as _};

    #[test]
    fn test_power2round_and_decompose_identities() {
        let p44 = MlDsaParams::from_set(MlDsaParameterSet::MlDsa44);
        let p65 = MlDsaParams::from_set(MlDsaParameterSet::MlDsa65);

        for r in (0..Q).step_by(97) {
            let (r1, r0) = power2round(r);
            assert!((-(1 << (D - 1)) + 1..=(1 << (D - 1))).contains(&r0));
            assert_eq!((r1 * (1 << D) + r0).rem_euclid(Q), r);

            for gamma2 in [p44.gamma2, p65.gamma2] {
                let (hi, lo) = decompose(r, gamma2);
                assert!((-gamma2..=gamma2).contains(&lo));
                assert_eq!((hi * (2 * gamma2) + lo).rem_euclid(Q), r);
            }
        }
    }

    #[test]
    fn test_ntt_roundtrip_and_negacyclic_multiplication() {
        let zetas = ntt_zetas();
        let mut a = [0i64; N];
        let mut b = [0i64; N];
        for i in 0..N {
            a[i] = ((i as i64) * 1234 + 7) % Q;
            b[i] = ((i as i64) * 5678 + 19) % Q;
        }

        let a_hat = ntt(&a, &zetas);
        assert_eq!(inv_ntt(&a_hat, &zetas), a);

        let b_hat = ntt(&b, &zetas);
        let prod_ntt = inv_ntt(&poly_pointwise_ntt(&a_hat, &b_hat), &zetas);

        let mut schoolbook = [0i64; N];
        for i in 0..N {
            for j in 0..N {
                let idx = (i + j) % N;
                let sign = if i + j >= N { -1 } else { 1 };
                schoolbook[idx] += sign * a[i] * b[j];
            }
        }
        for c in &mut schoolbook {
            *c = c.rem_euclid(Q);
        }
        assert_eq!(prod_ntt, schoolbook);
    }

    #[test]
    fn test_hint_bit_pack_rejects_malformed_encodings() {
        let k = 4;
        let omega = 80;
        let mut h = vec![[0u8; N]; k];
        h[0][5] = 1;
        h[0][12] = 1;
        h[2][0] = 1;
        let packed = hint_bit_pack(&h, omega);
        assert_eq!(hint_bit_unpack(&packed, k, omega), Some(h.clone()));

        // Non-increasing index within polynomial 0.
        let mut non_increasing = packed.clone();
        non_increasing[0] = 12;
        non_increasing[1] = 5;
        assert_eq!(hint_bit_unpack(&non_increasing, k, omega), None);

        // Non-zero trailing unused byte.
        let mut nonzero_pad = packed.clone();
        nonzero_pad[3] = 1;
        assert_eq!(hint_bit_unpack(&nonzero_pad, k, omega), None);

        // Count exceeding omega.
        let mut over_omega = packed;
        over_omega[omega + k - 1] = (omega + 1) as u8;
        assert_eq!(hint_bit_unpack(&over_omega, k, omega), None);
    }

    #[test]
    fn test_pk_encode_packs_t1_at_10_bits_per_coefficient() {
        let rho: [u8; RHO_BYTES] =
            core::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(3));

        // Deterministic polynomials covering the full t1 domain [0, T1_MAX].
        let k = 4;
        let t1: Vec<Poly> = (0..k)
            .map(|poly_idx| {
                core::array::from_fn(|i| ((i * 37 + poly_idx * 113) % (1 << T1_BITS)) as i64)
            })
            .collect();

        let encoded = pk_encode(&rho, &t1);

        // pk = rho || SimpleBitPack(t1[0]) || ... with POLY_T1_BYTES per poly.
        assert_eq!(encoded.len(), RHO_BYTES + POLY_T1_BYTES * k);
        assert_eq!(&encoded[..RHO_BYTES], &rho);

        // Check every bit: coefficient i occupies bits [T1_BITS*i, T1_BITS*i + T1_BITS)
        // in little-endian bit order within its POLY_T1_BYTES polynomial block.
        for (poly_idx, poly) in t1.iter().enumerate() {
            let block = &encoded
                [RHO_BYTES + poly_idx * POLY_T1_BYTES..RHO_BYTES + (poly_idx + 1) * POLY_T1_BYTES];
            for (i, &coeff) in poly.iter().enumerate() {
                assert!((0..=T1_MAX as i64).contains(&coeff));
                for bit in 0..T1_BITS {
                    let bit_pos = i * T1_BITS + bit;
                    let expected = ((coeff as usize >> bit) & 1) as u8;
                    let actual = (block[bit_pos / 8] >> (bit_pos % 8)) & 1;
                    assert_eq!(actual, expected, "poly {poly_idx}, coeff {i}, bit {bit}");
                }
            }
        }

        // Explicit canonical first-byte check: poly 0 starts with coeffs 0 and 37,
        // so bits 0..T1_BITS are zero and 37 (0b100101) starts at bit offset T1_BITS.
        assert_eq!(&encoded[RHO_BYTES..RHO_BYTES + 2], &[0x00, 0x94]);

        // Decoding must recover rho and all t1 polynomials exactly.
        let (rho_decoded, t1_decoded) =
            pk_decode(MlDsaParams::from_set(MlDsaParameterSet::MlDsa44), &encoded);
        assert_eq!(rho_decoded, rho);
        assert_eq!(t1_decoded, t1);
    }

    #[test]
    fn test_all_parameter_sets_sign_verify_and_tamper_checks() {
        let msg = b"Post-quantum ML-DSA FIPS 204 test message";
        let ctx = b"example-context";

        for set in [
            MlDsaParameterSet::MlDsa44,
            MlDsaParameterSet::MlDsa65,
            MlDsaParameterSet::MlDsa87,
        ] {
            let p = MlDsaParams::from_set(set);
            let (pk, sk) = keygen(set);
            assert_eq!(pk.as_bytes().len(), p.pk_bytes());
            assert_eq!(sk.as_bytes().len(), p.sk_bytes());

            // Key roundtrips through validation constructors.
            assert_eq!(MlDsaPublicKey::from_bytes(set, pk.as_bytes()).unwrap(), pk);
            assert_eq!(MlDsaSecretKey::from_bytes(set, sk.as_bytes()).unwrap(), sk);

            // Deterministic signing is reproducible and verifies.
            let sig1 = sign_deterministic(&sk, msg, ctx).unwrap();
            let sig2 = sign_deterministic(&sk, msg, ctx).unwrap();
            assert_eq!(sig1, sig2);
            assert_eq!(sig1.as_bytes().len(), p.sig_bytes());
            assert!(verify(&pk, msg, &sig1, ctx).unwrap());

            // Hedged signing verifies too.
            let sig_rand = sign(&sk, msg, ctx).unwrap();
            assert!(verify(&pk, msg, &sig_rand, ctx).unwrap());

            // Wrong message, wrong context, wrong key, or tampered signature must fail.
            assert!(!verify(&pk, b"other message", &sig1, ctx).unwrap());
            assert!(!verify(&pk, msg, &sig1, b"wrong-ctx").unwrap());

            let (pk2, _) = keygen(set);
            assert!(!verify(&pk2, msg, &sig1, ctx).unwrap());

            let mut bad_sig_bytes = sig1.as_bytes().to_vec();
            bad_sig_bytes[0] ^= 0x01;
            let bad_sig = MlDsaSignature::from_bytes(set, &bad_sig_bytes).unwrap();
            assert!(!verify(&pk, msg, &bad_sig, ctx).unwrap());
        }

        // Context longer than 255 bytes must be rejected per FIPS 204.
        let (_, sk) = keygen(MlDsaParameterSet::MlDsa44);
        assert_eq!(
            sign(&sk, msg, &[0u8; 256]),
            Err(MlDsaError::ContextTooLong(256))
        );
    }

    #[test]
    fn test_cross_check_against_pqcrypto_mldsa() {
        let message = b"FIPS 204 interoperability test across ML-DSA-44/65/87";
        let ctx = b"";

        // 1. ML-DSA-44 bidirectional interoperability
        {
            let (pk, sk) = keygen(MlDsaParameterSet::MlDsa44);
            let sig = sign(&sk, message, ctx).unwrap();
            let ref_pk = mldsa44::PublicKey::from_bytes(pk.as_bytes()).unwrap();
            let ref_sig = mldsa44::DetachedSignature::from_bytes(sig.as_bytes()).unwrap();
            assert!(mldsa44::verify_detached_signature(&ref_sig, message, &ref_pk).is_ok());

            let (r_pk, r_sk) = mldsa44::keypair();
            let r_sig = mldsa44::detached_sign(message, &r_sk);
            let our_pk =
                MlDsaPublicKey::from_bytes(MlDsaParameterSet::MlDsa44, r_pk.as_bytes()).unwrap();
            let our_sig =
                MlDsaSignature::from_bytes(MlDsaParameterSet::MlDsa44, r_sig.as_bytes()).unwrap();
            assert!(verify(&our_pk, message, &our_sig, ctx).unwrap());
        }

        // 2. ML-DSA-65 bidirectional interoperability
        {
            let (pk, sk) = keygen(MlDsaParameterSet::MlDsa65);
            let sig = sign(&sk, message, ctx).unwrap();
            let ref_pk = mldsa65::PublicKey::from_bytes(pk.as_bytes()).unwrap();
            let ref_sig = mldsa65::DetachedSignature::from_bytes(sig.as_bytes()).unwrap();
            assert!(mldsa65::verify_detached_signature(&ref_sig, message, &ref_pk).is_ok());

            let (r_pk, r_sk) = mldsa65::keypair();
            let r_sig = mldsa65::detached_sign(message, &r_sk);
            let our_pk =
                MlDsaPublicKey::from_bytes(MlDsaParameterSet::MlDsa65, r_pk.as_bytes()).unwrap();
            let our_sig =
                MlDsaSignature::from_bytes(MlDsaParameterSet::MlDsa65, r_sig.as_bytes()).unwrap();
            assert!(verify(&our_pk, message, &our_sig, ctx).unwrap());
        }

        // 3. ML-DSA-87 bidirectional interoperability
        {
            let (pk, sk) = keygen(MlDsaParameterSet::MlDsa87);
            let sig = sign(&sk, message, ctx).unwrap();
            let ref_pk = mldsa87::PublicKey::from_bytes(pk.as_bytes()).unwrap();
            let ref_sig = mldsa87::DetachedSignature::from_bytes(sig.as_bytes()).unwrap();
            assert!(mldsa87::verify_detached_signature(&ref_sig, message, &ref_pk).is_ok());

            let (r_pk, r_sk) = mldsa87::keypair();
            let r_sig = mldsa87::detached_sign(message, &r_sk);
            let our_pk =
                MlDsaPublicKey::from_bytes(MlDsaParameterSet::MlDsa87, r_pk.as_bytes()).unwrap();
            let our_sig =
                MlDsaSignature::from_bytes(MlDsaParameterSet::MlDsa87, r_sig.as_bytes()).unwrap();
            assert!(verify(&our_pk, message, &our_sig, ctx).unwrap());
        }
    }
}

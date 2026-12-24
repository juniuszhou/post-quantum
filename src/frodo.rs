//! Pure-Rust implementation of **FrodoKEM** (Learning With Errors Key
//! Encapsulation), following the FrodoKEM specification dated June 1, 2021
//! (<https://frodokem.org/files/FrodoKEM-specification-20210601.pdf>).
//!
//! # What is implemented
//!
//! All six standardized parameter sets are supported:
//!
//! - `FrodoKEM-640-AES` and `FrodoKEM-640-SHAKE` (NIST Level 1)
//! - `FrodoKEM-976-AES` and `FrodoKEM-976-SHAKE` (NIST Level 3)
//! - `FrodoKEM-1344-AES` and `FrodoKEM-1344-SHAKE` (NIST Level 5)
//!
//! The implementation is self-contained: SHAKE128/SHAKE256 (Keccak) and
//! AES-128 are implemented in the sibling [`keccak`] and [`aes`] modules
//! instead of relying on third-party cryptographic libraries. Only OS entropy
//! comes from the small `getrandom` crate.
//!
//! # Specification layers
//!
//! ```text
//!  FrodoKEM (IND-CCA KEM, Algorithms 12-14)
//!    ├── KeyGen  / Encaps  / Decaps
//!    │      │
//!    │      ▼
//!  FrodoPKE (IND-CPA PKE, Algorithms 9-11)
//!    ├── KeyGen / Enc / Dec
//!    │      │
//!    │      ▼
//!  Building blocks (Sections 2.2.1-2.2.5)
//!    ├── Frodo.Encode / Frodo.Decode       (message bit strings <-> matrices)
//!    ├── Frodo.Pack / Frodo.Unpack         (matrices <-> byte arrays)
//!    ├── Frodo.Sample / SampleMatrix       (inversion sampling from chi)
//!    ├── Frodo.Gen (SHAKE128 or AES128)    (seedA -> public matrix A)
//!    └── FO6^⊥' transform with SHAKE128/SHAKE256
//! ```
//!
//! # Bit and byte conventions
//!
//! The specification describes algorithms in terms of bit strings. This
//! implementation uses the same conventions as the reference algorithms:
//!
//! - **Matrix packing** (`Frodo.Pack`/`Unpack`, Algorithms 3/4): each `D`-bit
//!   coefficient is written most-significant bit first into a bit stream, and
//!   bits of the stream fill each byte from the most-significant bit down.
//! - **Error sampling** (`Frodo.Sample`, Algorithm 5): each sample consumes a
//!   16-bit little-endian word. Bit 0 is the sign bit and bits `1..=15` encode
//!   the non-negative integer `t` used in the CDF lookup.
//! - **Message encoding** (`Frodo.Encode`, Algorithm 1): message bits are
//!   indexed least-significant bit first within each byte; each block of `B`
//!   bits forms an integer `k = sum_l bit_l * 2^l`, which is placed into the
//!   `B` most significant bits of a modulus-`q` entry.
//!
//! # Example
//!
//! ```
//! use post_quatum::frodo::{FrodoVariant, keygen, encaps, decaps};
//!
//! let (pk, sk) = keygen(FrodoVariant::Frodo640Shake).unwrap();
//! let (ct, ss_enc) = encaps(&pk).unwrap();
//! let ss_dec = decaps(&sk, &ct).unwrap();
//! assert_eq!(ss_enc, ss_dec);
//! ```

use core::fmt;

use crate::frodo::aes::aes128_encrypt_block;
use crate::frodo::keccak::{shake128, shake256};

pub mod aes;
pub mod keccak;

#[cfg(test)]
mod tests;

// ============================================================================
// 1. Parameters (FrodoKEM specification Section 2.4, Tables 1, 3, 4 and 5)
// ============================================================================

/// CDF table for `chi_Frodo-640` (`s = 12`).
///
/// The entries are `T_chi(0), ..., T_chi(12)` from the distribution in
/// Table 3, scaled by `2^16`. The sampling loop uses entries `0..12`; the
/// final entry `T_chi(s) = 2^(len_chi - 1) - 1 = 32767` is included for
/// completeness and matches the specification.
const CDF_FRODO640: [u16; 13] = [
    4643, 13363, 20579, 25843, 29227, 31145, 32103, 32525, 32689, 32745, 32762, 32766, 32767,
];

/// CDF table for `chi_Frodo-976` (`s = 10`).
///
/// The entries are `T_chi(0), ..., T_chi(10)` from Table 3, scaled by `2^16`.
const CDF_FRODO976: [u16; 11] = [
    5638, 15915, 23689, 28571, 31116, 32217, 32613, 32731, 32760, 32766, 32767,
];

/// CDF table for `chi_Frodo-1344` (`s = 6`).
///
/// The entries are `T_chi(0), ..., T_chi(6)` from Table 3, scaled by `2^16`.
const CDF_FRODO1344: [u16; 7] = [9142, 23462, 30338, 32361, 32725, 32765, 32767];

/// Which SHAKE function is used for the FO transform and seed expansion.
///
/// The public matrix `A` in the SHAKE variants always uses SHAKE128; this enum
/// selects the SHAKE function used for all other calls (Table 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShakeMode {
    /// 128-bit security capacity: used for FrodoKEM-640.
    Shake128,
    /// 256-bit security capacity: used for FrodoKEM-976 and FrodoKEM-1344.
    Shake256,
}

/// Selects one of the six standardized FrodoKEM parameter sets.
///
/// The three security levels are 640, 976, and 1344. Each has an AES variant
/// (expanding the public matrix with AES-128) and a SHAKE variant (expanding
/// it with SHAKE128).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrodoVariant {
    /// `FrodoKEM-640-AES`: NIST Level 1, `n = 640`, `D = 15`, `B = 2`, AES-128
    /// matrix generation.
    Frodo640Aes,
    /// `FrodoKEM-640-SHAKE`: NIST Level 1, `n = 640`, `D = 15`, `B = 2`,
    /// SHAKE128 matrix generation.
    Frodo640Shake,
    /// `FrodoKEM-976-AES`: NIST Level 3, `n = 976`, `D = 16`, `B = 3`, AES-128
    /// matrix generation.
    Frodo976Aes,
    /// `FrodoKEM-976-SHAKE`: NIST Level 3, `n = 976`, `D = 16`, `B = 3`,
    /// SHAKE128 matrix generation.
    Frodo976Shake,
    /// `FrodoKEM-1344-AES`: NIST Level 5, `n = 1344`, `D = 16`, `B = 4`,
    /// AES-128 matrix generation.
    Frodo1344Aes,
    /// `FrodoKEM-1344-SHAKE`: NIST Level 5, `n = 1344`, `D = 16`, `B = 4`,
    /// SHAKE128 matrix generation.
    Frodo1344Shake,
}

/// Complete numeric parameters of one FrodoKEM parameter set.
///
/// All length fields are measured in bytes unless the field name says
/// otherwise. The values come from Tables 1, 3, 4 and 5 of the specification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    /// The parameter set represented by this structure.
    pub variant: FrodoVariant,
    /// Main LWE dimension `n` (`640`, `976`, or `1344`).
    pub n: usize,
    /// Small matrix dimension `n_bar = 8` (rows of the public matrix `B` and
    /// columns of the secret matrix `S`).
    pub nbar: usize,
    /// Ciphertext small dimension `m_bar = 8` (equal to `n_bar` for all
    /// selected parameter sets, Table 4).
    pub mbar: usize,
    /// Exponent `D` of the modulus `q = 2^D` (`15` or `16`).
    pub log_q: usize,
    /// Modulus `q = 2^D` (`32768` or `65536`).
    pub q: u32,
    /// Number of message bits `B` carried by each matrix entry (`2`, `3`, or
    /// `4`).
    pub b: usize,
    /// Length of `seedA` in bytes (`16`, i.e. 128 bits).
    pub len_seed_a: usize,
    /// Length of the random seed `z` used to derive `seedA` in bytes (`16`).
    pub len_z: usize,
    /// Length of a plaintext/capsule message `mu` in bytes (`16`, `24`, or
    /// `32`; equal to `B * m_bar * n_bar / 8`).
    pub len_mu: usize,
    /// Length of `seedSE` in bytes (`16`, `24`, or `32`).
    pub len_seed_se: usize,
    /// Length of the implicit-rejection secret `s` in bytes (`16`, `24`, or
    /// `32`).
    pub len_s: usize,
    /// Length of the intermediate FO secret `k` in bytes (`16`, `24`, or
    /// `32`).
    pub len_k: usize,
    /// Length of the public-key hash `pkh` in bytes (`16`, `24`, or `32`).
    pub len_pkh: usize,
    /// Length of the shared secret `ss` in bytes (`16`, `24`, or `32`).
    pub len_ss: usize,
    /// Number of random bits consumed per error sample (`16`).
    pub len_chi: usize,
    /// CDF table `T_chi` for this parameter set (Table 3).
    pub cdf_table: &'static [u16],
    /// Whether `Frodo.Gen` uses AES-128 (`true`) or SHAKE128 (`false`).
    pub uses_aes: bool,
    /// SHAKE function used for all non-matrix-generation hashing.
    pub shake_mode: ShakeMode,
}

impl Params {
    /// Builds one parameter record from the per-parameter-set values that vary
    /// (`n`, `D`, `B`, the CDF table, and the hash/AES choices). The remaining
    /// parameters are shared by all six standardized sets.
    const fn common(
        variant: FrodoVariant,
        n: usize,
        log_q: usize,
        b: usize,
        cdf_table: &'static [u16],
        uses_aes: bool,
        shake_mode: ShakeMode,
    ) -> Self {
        // len_seedSE, len_s, len_mu, len_k, len_pkh, and len_ss are all 16,
        // 24, or 32 bytes at security levels 1, 3, and 5 respectively.
        let small_len = match n {
            640 => 16,
            976 => 24,
            _ => 32,
        };
        Self {
            variant,
            n,
            nbar: 8,
            mbar: 8,
            log_q,
            q: 1u32 << log_q,
            b,
            len_seed_a: 16,
            len_z: 16,
            len_mu: small_len,
            len_seed_se: small_len,
            len_s: small_len,
            len_k: small_len,
            len_pkh: small_len,
            len_ss: small_len,
            len_chi: 16,
            cdf_table,
            uses_aes,
            shake_mode,
        }
    }

    /// Number of bytes required to pack a `rows x cols` matrix with `D`-bit
    /// coefficients, rounding up to a whole number of bytes.
    pub fn packed_matrix_bytes(&self, rows: usize, cols: usize) -> usize {
        (rows * cols * self.log_q).div_ceil(8)
    }

    /// Encoded public key size in bytes:
    /// `len_seedA + D * n * n_bar / 8` (Table 5).
    pub fn pk_bytes(&self) -> usize {
        self.len_seed_a + self.packed_matrix_bytes(self.n, self.nbar)
    }

    /// Number of bytes storing the transposed secret matrix `S^T`.
    ///
    /// `S^T` has `n_bar * n` entries; each entry is serialized as a signed
    /// 16-bit little-endian integer, hence `2 * n_bar * n` bytes.
    pub fn secret_matrix_bytes(&self) -> usize {
        2 * self.nbar * self.n
    }

    /// Encoded secret key size in bytes (Table 5):
    /// `len_s + len(pk) + 2*n*n_bar + len_pkh`.
    pub fn sk_bytes(&self) -> usize {
        self.len_s + self.pk_bytes() + self.secret_matrix_bytes() + self.len_pkh
    }

    /// Encoded ciphertext size in bytes: packed `B'` plus packed `C`.
    pub fn ct_bytes(&self) -> usize {
        self.c1_bytes() + self.c2_bytes()
    }

    /// Size in bytes of the packed first ciphertext matrix `C1 = B'`
    /// (`m_bar x n`).
    pub fn c1_bytes(&self) -> usize {
        self.packed_matrix_bytes(self.mbar, self.n)
    }

    /// Size in bytes of the packed second ciphertext matrix `C2`
    /// (`m_bar x n_bar`).
    pub fn c2_bytes(&self) -> usize {
        self.packed_matrix_bytes(self.mbar, self.nbar)
    }

    /// Bit mask `q - 1`, used for reduction modulo `q = 2^D`.
    pub fn q_mask(&self) -> u32 {
        self.q - 1
    }
}

impl FrodoVariant {
    /// Returns the full parameter record for this variant.
    pub const fn params(self) -> Params {
        match self {
            Self::Frodo640Aes => {
                Params::common(self, 640, 15, 2, &CDF_FRODO640, true, ShakeMode::Shake128)
            }
            Self::Frodo640Shake => {
                Params::common(self, 640, 15, 2, &CDF_FRODO640, false, ShakeMode::Shake128)
            }
            Self::Frodo976Aes => {
                Params::common(self, 976, 16, 3, &CDF_FRODO976, true, ShakeMode::Shake256)
            }
            Self::Frodo976Shake => {
                Params::common(self, 976, 16, 3, &CDF_FRODO976, false, ShakeMode::Shake256)
            }
            Self::Frodo1344Aes => {
                Params::common(self, 1344, 16, 4, &CDF_FRODO1344, true, ShakeMode::Shake256)
            }
            Self::Frodo1344Shake => Params::common(
                self,
                1344,
                16,
                4,
                &CDF_FRODO1344,
                false,
                ShakeMode::Shake256,
            ),
        }
    }

    /// Human-readable algorithm name used by the specification.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Frodo640Aes => "FrodoKEM-640-AES",
            Self::Frodo640Shake => "FrodoKEM-640-SHAKE",
            Self::Frodo976Aes => "FrodoKEM-976-AES",
            Self::Frodo976Shake => "FrodoKEM-976-SHAKE",
            Self::Frodo1344Aes => "FrodoKEM-1344-AES",
            Self::Frodo1344Shake => "FrodoKEM-1344-SHAKE",
        }
    }

    /// Encoded public key size in bytes.
    pub fn pk_bytes(self) -> usize {
        self.params().pk_bytes()
    }

    /// Encoded secret key size in bytes.
    pub fn sk_bytes(self) -> usize {
        self.params().sk_bytes()
    }

    /// Encoded ciphertext size in bytes.
    pub fn ct_bytes(self) -> usize {
        self.params().ct_bytes()
    }

    /// Shared secret size in bytes.
    pub const fn ss_bytes(self) -> usize {
        match self {
            Self::Frodo640Aes | Self::Frodo640Shake => 16,
            Self::Frodo976Aes | Self::Frodo976Shake => 24,
            Self::Frodo1344Aes | Self::Frodo1344Shake => 32,
        }
    }
}

// ============================================================================
// 2. Errors and typed key/ciphertext wrappers
// ============================================================================

/// Errors returned while validating FrodoKEM inputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FrodoError {
    /// An input has a length different from the length mandated by the
    /// parameter set. `what` names the input (for example `"public key"`).
    InvalidLength {
        /// Description of the invalid input.
        what: &'static str,
        /// Expected length in bytes.
        expected: usize,
        /// Actual length in bytes.
        actual: usize,
    },
    /// The operating system random number generator failed.
    RandomnessFailure,
    /// A key or ciphertext was used with a different parameter set than the
    /// one it was created for.
    ParameterSetMismatch,
}

impl fmt::Display for FrodoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLength {
                what,
                expected,
                actual,
            } => write!(
                f,
                "invalid {what} length: expected {expected} bytes, got {actual}"
            ),
            Self::RandomnessFailure => write!(f, "operating system randomness failed"),
            Self::ParameterSetMismatch => write!(
                f,
                "key or ciphertext belongs to a different FrodoKEM parameter set"
            ),
        }
    }
}

impl std::error::Error for FrodoError {}

/// Checks that `actual` equals `expected`, returning a descriptive error
/// otherwise.
fn check_len(what: &'static str, expected: usize, actual: usize) -> Result<(), FrodoError> {
    if expected == actual {
        Ok(())
    } else {
        Err(FrodoError::InvalidLength {
            what,
            expected,
            actual,
        })
    }
}

/// Validated FrodoKEM public key (`pk = seedA || Pack(B)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncapsulationKey {
    variant: FrodoVariant,
    bytes: Vec<u8>,
}

impl EncapsulationKey {
    /// Wraps an encoded public key after checking its length for `variant`.
    pub fn from_bytes(variant: FrodoVariant, bytes: &[u8]) -> Result<Self, FrodoError> {
        let expected = variant.pk_bytes();
        check_len("public key", expected, bytes.len())?;
        Ok(Self {
            variant,
            bytes: bytes.to_vec(),
        })
    }

    /// Creates a key from bytes already validated by internal code.
    fn from_vec_unchecked(variant: FrodoVariant, bytes: Vec<u8>) -> Self {
        debug_assert_eq!(bytes.len(), variant.pk_bytes());
        Self { variant, bytes }
    }

    /// Returns the parameter set of this key.
    pub const fn variant(&self) -> FrodoVariant {
        self.variant
    }

    /// Returns the encoded public key bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Consumes the wrapper and returns the encoded public key bytes.
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

/// Validated FrodoKEM secret key (`s || pk || S^T || pkh`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecapsulationKey {
    variant: FrodoVariant,
    bytes: Vec<u8>,
}

impl DecapsulationKey {
    /// Wraps an encoded secret key after checking its length for `variant`.
    pub fn from_bytes(variant: FrodoVariant, bytes: &[u8]) -> Result<Self, FrodoError> {
        let expected = variant.sk_bytes();
        check_len("secret key", expected, bytes.len())?;
        Ok(Self {
            variant,
            bytes: bytes.to_vec(),
        })
    }

    /// Creates a key from bytes already validated by internal code.
    fn from_vec_unchecked(variant: FrodoVariant, bytes: Vec<u8>) -> Self {
        debug_assert_eq!(bytes.len(), variant.sk_bytes());
        Self { variant, bytes }
    }

    /// Returns the parameter set of this key.
    pub const fn variant(&self) -> FrodoVariant {
        self.variant
    }

    /// Returns the encoded secret key bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Consumes the wrapper and returns the encoded secret key bytes.
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

/// Validated FrodoKEM ciphertext (`c1 || c2`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ciphertext {
    variant: FrodoVariant,
    bytes: Vec<u8>,
}

impl Ciphertext {
    /// Wraps an encoded ciphertext after checking its length for `variant`.
    pub fn from_bytes(variant: FrodoVariant, bytes: &[u8]) -> Result<Self, FrodoError> {
        let expected = variant.ct_bytes();
        check_len("ciphertext", expected, bytes.len())?;
        Ok(Self {
            variant,
            bytes: bytes.to_vec(),
        })
    }

    /// Creates a ciphertext from bytes already validated by internal code.
    fn from_vec_unchecked(variant: FrodoVariant, bytes: Vec<u8>) -> Self {
        debug_assert_eq!(bytes.len(), variant.ct_bytes());
        Self { variant, bytes }
    }

    /// Returns the parameter set of this ciphertext.
    pub const fn variant(&self) -> FrodoVariant {
        self.variant
    }

    /// Returns the encoded ciphertext bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Consumes the wrapper and returns the encoded ciphertext bytes.
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

/// A FrodoKEM shared secret. Its length is `variant.ss_bytes()` (16, 24, or 32
/// bytes for the three security levels).
pub type SharedSecret = Vec<u8>;

// ============================================================================
// 3. SHAKE selection and Frodo.Sample / SampleMatrix (Section 2.2.4)
// ============================================================================

/// Runs the SHAKE function selected by a parameter set and returns `len`
/// output bytes.
fn variant_shake(variant: FrodoVariant, input: &[u8], len: usize) -> Vec<u8> {
    let mut output = vec![0u8; len];
    match variant.params().shake_mode {
        ShakeMode::Shake128 => shake128(input, &mut output),
        ShakeMode::Shake256 => shake256(input, &mut output),
    }
    output
}

/// Samples one error value from the distribution described by `cdf_table`
/// (specification Algorithm 5, `Frodo.Sample`).
///
/// `r` is the 16-bit little-endian word formed by the two random bytes for
/// this sample:
/// - bit 0 is the sign bit `r_0`;
/// - bits `1..=15` encode the integer `t = sum_{i=1}^{15} r_i * 2^(i-1)`,
///   i.e. `t = r >> 1`.
///
/// The algorithm counts how many table entries satisfy `t > T_chi(z)` for
/// `z = 0, ..., s - 1` and applies the sign. The complete table scan is done
/// without early exit to mirror the constant-time sampling recommendation in
/// Section 2.2.4.
pub fn frodo_sample(r: u16, cdf_table: &[u16]) -> i16 {
    let sign_bit = r & 1;
    let t = r >> 1;
    let mut magnitude: i16 = 0;
    // The final CDF entry T_chi(s) is not part of the comparison loop.
    for &threshold in &cdf_table[..cdf_table.len().saturating_sub(1)] {
        magnitude += i16::from(t > threshold);
    }
    // Branch-free signed result: sign bit 1 maps magnitude to -magnitude.
    let neg_mask = -(sign_bit as i16);
    (magnitude ^ neg_mask).wrapping_add(sign_bit as i16)
}

/// Samples a `rows x cols` matrix of error values from `prf_bytes`
/// (specification Algorithm 6, `Frodo.SampleMatrix`).
///
/// Each matrix entry consumes two bytes from `prf_bytes` (one 16-bit sample
/// string). Entries are produced in row-major order. The input must contain
/// exactly `2 * rows * cols` bytes.
pub fn frodo_sample_matrix(
    prf_bytes: &[u8],
    rows: usize,
    cols: usize,
    cdf_table: &[u16],
) -> Result<Vec<i16>, FrodoError> {
    let expected = 2 * rows * cols;
    check_len("error PRF output", expected, prf_bytes.len())?;
    let mut samples = Vec::with_capacity(rows * cols);
    for pair in prf_bytes.as_chunks::<2>().0 {
        let r = u16::from_le_bytes([pair[0], pair[1]]);
        samples.push(frodo_sample(r, cdf_table));
    }
    Ok(samples)
}

/// Converts signed error samples to residues modulo `q` (`q = 2^D`) by taking
/// the low `D` bits of their two's-complement representation.
fn signed_to_mod_q(samples: &[i16], mask: u32) -> Vec<u16> {
    samples
        .iter()
        .map(|&value| ((value as i32 as u32) & mask) as u16)
        .collect()
}

// ============================================================================
// 4. Matrix packing and message encoding (Sections 2.2.1 and 2.2.2)
// ============================================================================

/// Packs a `rows x cols` matrix of `D`-bit coefficients into a byte array
/// (specification Algorithm 3, `Frodo.Pack`).
///
/// Coefficients must lie in `[0, 2^D)` (all internal matrices are residues in
/// `Z_q` with `q = 2^D`). For each coefficient, bits `D-1` down to `0` are
/// appended to the bit stream; bits of the stream fill output bytes from the
/// most-significant bit to the least-significant bit. If the total bit length
/// is not a multiple of eight, the final byte is padded with zero bits.
pub fn frodo_pack(
    matrix: &[u16],
    rows: usize,
    cols: usize,
    log_q: usize,
) -> Result<Vec<u8>, FrodoError> {
    check_len("matrix entries", rows * cols, matrix.len())?;
    let out_len = (rows * cols * log_q).div_ceil(8);
    let mut output = vec![0u8; out_len];
    let mask = if log_q == 32 {
        u32::MAX
    } else {
        (1u32 << log_q) - 1
    };

    let mut bit_position = 0usize;
    for &coefficient in matrix {
        let value = (coefficient as u32) & mask;
        for shift in (0..log_q).rev() {
            let bit = (value >> shift) & 1;
            if bit != 0 {
                output[bit_position / 8] |= 1 << (7 - (bit_position % 8));
            }
            bit_position += 1;
        }
    }
    Ok(output)
}

/// Unpacks a byte array into a `rows x cols` matrix of `D`-bit coefficients
/// (specification Algorithm 4, `Frodo.Unpack`).
///
/// This is the inverse of [`frodo_pack`]: bits are read from each byte's most
/// significant bit to its least significant bit, and each `D`-bit group is
/// interpreted as a big-endian bit string. `bytes` must have exactly the
/// packed length `ceil(D * rows * cols / 8)`.
pub fn frodo_unpack(
    bytes: &[u8],
    rows: usize,
    cols: usize,
    log_q: usize,
) -> Result<Vec<u16>, FrodoError> {
    let expected = (rows * cols * log_q).div_ceil(8);
    check_len("packed matrix", expected, bytes.len())?;

    let mut matrix = Vec::with_capacity(rows * cols);
    let mut bit_position = 0usize;
    for _ in 0..rows * cols {
        let mut value = 0u32;
        for _ in 0..log_q {
            let byte = bytes[bit_position / 8];
            let bit = (byte >> (7 - (bit_position % 8))) & 1;
            value = (value << 1) | bit as u32;
            bit_position += 1;
        }
        matrix.push(value as u16);
    }
    Ok(matrix)
}

/// Encodes a message bit string as a `rows x cols` matrix over `Z_q`
/// (specification Algorithm 1, `Frodo.Encode`).
///
/// The message length must be `ceil(rows * cols * B / 8)` bytes. Message bits
/// are indexed least-significant bit first within each byte. Every `B`-bit
/// group forms an integer `0 <= k < 2^B` and is encoded as
/// `ec(k) = k * q / 2^B = k << (D - B)`, i.e. placed in the `B` most
/// significant bits of the modulus-`q` entry.
pub fn frodo_encode(
    message: &[u8],
    rows: usize,
    cols: usize,
    b: usize,
    log_q: usize,
) -> Result<Vec<u16>, FrodoError> {
    let total_bits = rows * cols * b;
    let expected_bytes = total_bits.div_ceil(8);
    check_len("message", expected_bytes, message.len())?;
    if b == 0 || b > log_q {
        return Err(FrodoError::InvalidLength {
            what: "message bits per entry",
            expected: log_q,
            actual: b,
        });
    }

    let mut matrix = Vec::with_capacity(rows * cols);
    for entry in 0..rows * cols {
        let mut symbol = 0u16;
        for bit_index in 0..b {
            let p = entry * b + bit_index;
            let bit = (message[p / 8] >> (p % 8)) & 1;
            symbol |= (bit as u16) << bit_index;
        }
        matrix.push(symbol << (log_q - b));
    }
    Ok(matrix)
}

/// Decodes a `rows x cols` matrix over `Z_q` back into a message bit string
/// (specification Algorithm 2, `Frodo.Decode`).
///
/// For every matrix entry `K[i,j]`, the algorithm computes
/// `dc(K[i,j]) = round(K[i,j] * 2^B / q) mod 2^B`, rounding half up. The
/// resulting `B`-bit groups are written least-significant bit first into the
/// output byte array.
pub fn frodo_decode(
    matrix: &[u16],
    rows: usize,
    cols: usize,
    b: usize,
    log_q: usize,
) -> Result<Vec<u8>, FrodoError> {
    check_len("matrix entries", rows * cols, matrix.len())?;
    if b == 0 || b > log_q {
        return Err(FrodoError::InvalidLength {
            what: "message bits per entry",
            expected: log_q,
            actual: b,
        });
    }

    let total_bits = rows * cols * b;
    let mut message = vec![0u8; total_bits.div_ceil(8)];
    let half_q = 1u32 << (log_q - 1);
    let symbol_mask = (1u32 << b) - 1;
    for (entry, &coefficient) in matrix.iter().enumerate() {
        let scaled = (((coefficient as u32) << b) + half_q) >> log_q;
        let symbol = scaled & symbol_mask;
        for bit_index in 0..b {
            let p = entry * b + bit_index;
            if ((symbol >> bit_index) & 1) != 0 {
                message[p / 8] |= 1 << (p % 8);
            }
        }
    }
    Ok(message)
}

// ============================================================================
// 5. Pseudorandom matrix generation, Frodo.Gen (Section 2.2.5)
// ============================================================================

/// Generates an `n x n` public matrix `A` over `Z_q` using SHAKE128
/// (specification Algorithm 8, `Frodo.Gen` using SHAKE128).
///
/// For each row `i = 0, ..., n - 1`:
/// 1. Form the byte string `LE16(i) || seedA`.
/// 2. Squeeze `2 * n` bytes from SHAKE128.
/// 3. Interpret each consecutive pair of bytes as a little-endian 16-bit
///    integer `c_ij` and set `A[i,j] = c_ij mod q`.
///
/// `seed_a` is the 16-byte seed `seedA`, `n` is the matrix dimension, and
/// `log_q` is `D` (`q = 2^D`).
pub fn frodo_gen_a_shake128(seed_a: &[u8; 16], n: usize, log_q: usize) -> Vec<u16> {
    let mask = (1u32 << log_q) - 1;
    let mut matrix = Vec::with_capacity(n * n);
    let mut input = [0u8; 18];
    input[2..].copy_from_slice(seed_a);
    let mut output = vec![0u8; 2 * n];

    for row in 0..n {
        input[..2].copy_from_slice(&(row as u16).to_le_bytes());
        shake128(&input, &mut output);
        for col in 0..n {
            let value = u16::from_le_bytes([output[2 * col], output[2 * col + 1]]);
            matrix.push(((value as u32) & mask) as u16);
        }
    }
    matrix
}

/// Generates an `n x n` public matrix `A` over `Z_q` using AES-128
/// (specification Algorithm 7, `Frodo.Gen` using AES128).
///
/// For each row index `i` and column block `j = 0, 8, ..., n - 8`:
/// 1. Form the 16-byte counter block
///    `LE16(i) || LE16(j) || 0^12`.
/// 2. Encrypt it with AES-128 using `seed_a` as the key.
/// 3. Split the 16-byte output into eight little-endian 16-bit integers
///    `c_0, ..., c_7` and set `A[i, j + k] = c_k mod q`.
///
/// `n` must be a multiple of 8; all FrodoKEM parameter sets use `n` divisible
/// by 16.
pub fn frodo_gen_a_aes128(seed_a: &[u8; 16], n: usize, log_q: usize) -> Vec<u16> {
    let mask = (1u32 << log_q) - 1;
    let mut matrix = Vec::with_capacity(n * n);
    let mut block = [0u8; 16];

    for row in 0..n {
        let mut col = 0;
        while col < n {
            block.fill(0);
            block[0..2].copy_from_slice(&(row as u16).to_le_bytes());
            block[2..4].copy_from_slice(&(col as u16).to_le_bytes());
            let ciphertext = aes128_encrypt_block(seed_a, &block);
            for k in 0..8 {
                let value = u16::from_le_bytes([ciphertext[2 * k], ciphertext[2 * k + 1]]);
                matrix.push(((value as u32) & mask) as u16);
            }
            col += 8;
        }
    }
    matrix
}

/// Generates the public matrix `A` for a parameter set, dispatching to
/// AES-128 or SHAKE128 according to the variant (Section 2.2.5).
pub fn frodo_gen_a(variant: FrodoVariant, seed_a: &[u8]) -> Result<Vec<u16>, FrodoError> {
    let params = variant.params();
    check_len("seedA", params.len_seed_a, seed_a.len())?;
    let seed: &[u8; 16] = seed_a.try_into().expect("checked 16-byte seedA");
    if params.uses_aes {
        Ok(frodo_gen_a_aes128(seed, params.n, params.log_q))
    } else {
        Ok(frodo_gen_a_shake128(seed, params.n, params.log_q))
    }
}

// ============================================================================
// 6. Matrix arithmetic helpers
// ============================================================================
//
// FrodoPKE only needs a handful of fixed-shape matrix products. The helpers
// below take row-major flat matrices and reduce modulo q = 2^D with a bit
// mask. Products are accumulated in u64: for n <= 1344, the largest possible
// sum is n * (q - 1)^2 < 6 * 10^12, well below 2^64.

/// Computes `B = A * S + E` (mod q), where:
/// - `A` is `n x n`,
/// - `S` is `n x n_bar`, stored transposed as `S^T` (`n_bar x n`),
/// - `E` is `n x n_bar`,
/// - `B` is `n x n_bar`.
///
/// All matrix entries are supplied as residues modulo `q`.
fn mul_add_as_plus_e(
    a: &[u16],
    s_transposed: &[u16],
    e: &[u16],
    n: usize,
    nbar: usize,
    mask: u64,
) -> Vec<u16> {
    let mut result = vec![0u16; n * nbar];
    for row in 0..n {
        for col in 0..nbar {
            let mut acc = 0u64;
            for k in 0..n {
                let a_value = a[row * n + k] as u64;
                // S[k, col] = S^T[col, k].
                let s_value = s_transposed[col * n + k] as u64;
                acc += a_value * s_value;
            }
            acc += e[row * nbar + col] as u64;
            result[row * nbar + col] = (acc & mask) as u16;
        }
    }
    result
}

/// Computes `B' = S' * A + E'` (mod q), where:
/// - `S'` is `m_bar x n`,
/// - `A` is `n x n`,
/// - `E'` is `m_bar x n`,
/// - `B'` is `m_bar x n`.
///
/// All matrix entries are supplied as residues modulo `q`.
fn mul_add_sa_plus_e(
    s_prime: &[u16],
    a: &[u16],
    e_prime: &[u16],
    mbar: usize,
    n: usize,
    mask: u64,
) -> Vec<u16> {
    let mut result = vec![0u16; mbar * n];
    for row in 0..mbar {
        for col in 0..n {
            let mut acc = 0u64;
            for k in 0..n {
                acc += (s_prime[row * n + k] as u64) * (a[k * n + col] as u64);
            }
            acc += e_prime[row * n + col] as u64;
            result[row * n + col] = (acc & mask) as u16;
        }
    }
    result
}

/// Computes `V = S' * B + E''` (mod q), where:
/// - `S'` is `m_bar x n`,
/// - `B` is `n x n_bar`,
/// - `E''` is `m_bar x n_bar`,
/// - `V` is `m_bar x n_bar`.
///
/// All matrix entries are supplied as residues modulo `q`.
fn mul_add_sb_plus_e(
    s_prime: &[u16],
    b: &[u16],
    e_double_prime: &[u16],
    mbar: usize,
    n: usize,
    nbar: usize,
    mask: u64,
) -> Vec<u16> {
    let mut result = vec![0u16; mbar * nbar];
    for row in 0..mbar {
        for col in 0..nbar {
            let mut acc = 0u64;
            for k in 0..n {
                acc += (s_prime[row * n + k] as u64) * (b[k * nbar + col] as u64);
            }
            acc += e_double_prime[row * nbar + col] as u64;
            result[row * nbar + col] = (acc & mask) as u16;
        }
    }
    result
}

/// Computes `M = C - B' * S` (mod q), where:
/// - `C` is `m_bar x n_bar`,
/// - `B'` is `m_bar x n`,
/// - `S` is `n x n_bar`, stored transposed as `S^T` (`n_bar x n`),
/// - `M` is `m_bar x n_bar`.
///
/// All matrix entries are supplied as residues modulo `q`.
fn sub_c_minus_bp_s(
    c: &[u16],
    b_prime: &[u16],
    s_transposed: &[u16],
    mbar: usize,
    n: usize,
    nbar: usize,
    mask: u64,
) -> Vec<u16> {
    let mut result = vec![0u16; mbar * nbar];
    for row in 0..mbar {
        for col in 0..nbar {
            let mut acc = 0u64;
            for k in 0..n {
                let bp_value = b_prime[row * n + k] as u64;
                // S[k, col] = S^T[col, k].
                let s_value = s_transposed[col * n + k] as u64;
                acc += bp_value * s_value;
            }
            result[row * nbar + col] =
                ((c[row * nbar + col] as u64).wrapping_sub(acc) & mask) as u16;
        }
    }
    result
}

// ============================================================================
// 7. Secret-matrix serialization and FrodoPKE (Algorithms 9, 10, 11)
// ============================================================================

/// Serializes `S^T` as signed 16-bit little-endian entries.
fn serialize_s_transposed(s_transposed: &[i16]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(s_transposed.len() * 2);
    for &value in s_transposed {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

/// Parses `S^T` from signed 16-bit little-endian entries.
fn deserialize_s_transposed(bytes: &[u8]) -> Vec<i16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| i16::from_le_bytes(*pair))
        .collect()
}

/// Internal FrodoPKE.KeyGen (Algorithm 9) using caller-provided seeds
/// `seedA` and `seedSE`.
///
/// Returns the encoded PKE public key `pk = seedA || Pack(B)` and the sampled
/// transposed secret matrix `S^T` (`n_bar x n`, row-major) kept as signed
/// 16-bit samples.
fn pke_keygen_internal(
    variant: FrodoVariant,
    seed_a: &[u8],
    seed_se: &[u8],
) -> Result<(Vec<u8>, Vec<i16>), FrodoError> {
    let params = variant.params();
    check_len("seedA", params.len_seed_a, seed_a.len())?;
    check_len("seedSE", params.len_seed_se, seed_se.len())?;

    let a = frodo_gen_a(variant, seed_a)?;

    // Domain-separated error PRF: SHAKE(0x5F || seedSE, 2 * n * n_bar * len_chi bits).
    let mut prf_input = Vec::with_capacity(1 + seed_se.len());
    prf_input.push(0x5F);
    prf_input.extend_from_slice(seed_se);
    let sample_count = 2 * params.n * params.nbar;
    let prf_bytes_len = sample_count * params.len_chi / 8;
    let prf = variant_shake(variant, &prf_input, prf_bytes_len);

    let half_bytes = params.nbar * params.n * 2;
    let s_transposed =
        frodo_sample_matrix(&prf[..half_bytes], params.nbar, params.n, params.cdf_table)?;
    let e = frodo_sample_matrix(&prf[half_bytes..], params.n, params.nbar, params.cdf_table)?;

    let mask = params.q_mask();
    let s_transposed_q = signed_to_mod_q(&s_transposed, mask);
    let e_q = signed_to_mod_q(&e, mask);
    let b = mul_add_as_plus_e(
        &a,
        &s_transposed_q,
        &e_q,
        params.n,
        params.nbar,
        mask as u64,
    );
    let b_packed = frodo_pack(&b, params.n, params.nbar, params.log_q)?;

    let mut public_key = Vec::with_capacity(params.pk_bytes());
    public_key.extend_from_slice(seed_a);
    public_key.extend_from_slice(&b_packed);
    Ok((public_key, s_transposed))
}

/// Internal FrodoPKE.Enc (Algorithm 10).
///
/// Encrypts `message` to `public_key` using the caller-provided `seedSE` to
/// derive the encryption errors. Returns `c = c1 || c2`.
fn pke_encrypt_internal(
    variant: FrodoVariant,
    public_key: &[u8],
    message: &[u8],
    seed_se: &[u8],
) -> Result<Vec<u8>, FrodoError> {
    let params = variant.params();
    check_len("public key", params.pk_bytes(), public_key.len())?;
    check_len("message", params.len_mu, message.len())?;
    check_len("seedSE", params.len_seed_se, seed_se.len())?;

    let a = frodo_gen_a(variant, &public_key[..params.len_seed_a])?;
    let b = frodo_unpack(
        &public_key[params.len_seed_a..],
        params.n,
        params.nbar,
        params.log_q,
    )?;

    // Domain-separated error PRF: SHAKE(0x96 || seedSE, (2*m_bar*n + m_bar*n_bar)*len_chi bits).
    let mut prf_input = Vec::with_capacity(1 + seed_se.len());
    prf_input.push(0x96);
    prf_input.extend_from_slice(seed_se);
    let sample_count = 2 * params.mbar * params.n + params.mbar * params.nbar;
    let prf_bytes_len = sample_count * params.len_chi / 8;
    let prf = variant_shake(variant, &prf_input, prf_bytes_len);

    let one_matrix_bytes = params.mbar * params.n * 2;
    let s_prime = frodo_sample_matrix(
        &prf[..one_matrix_bytes],
        params.mbar,
        params.n,
        params.cdf_table,
    )?;
    let e_prime = frodo_sample_matrix(
        &prf[one_matrix_bytes..2 * one_matrix_bytes],
        params.mbar,
        params.n,
        params.cdf_table,
    )?;
    let e_double_prime = frodo_sample_matrix(
        &prf[2 * one_matrix_bytes..],
        params.mbar,
        params.nbar,
        params.cdf_table,
    )?;

    let mask = params.q_mask();
    let s_prime_q = signed_to_mod_q(&s_prime, mask);
    let e_prime_q = signed_to_mod_q(&e_prime, mask);
    let e_double_prime_q = signed_to_mod_q(&e_double_prime, mask);

    let b_prime = mul_add_sa_plus_e(
        &s_prime_q,
        &a,
        &e_prime_q,
        params.mbar,
        params.n,
        mask as u64,
    );
    let c1 = frodo_pack(&b_prime, params.mbar, params.n, params.log_q)?;

    let v = mul_add_sb_plus_e(
        &s_prime_q,
        &b,
        &e_double_prime_q,
        params.mbar,
        params.n,
        params.nbar,
        mask as u64,
    );
    let encoded_message = frodo_encode(message, params.mbar, params.nbar, params.b, params.log_q)?;
    let c: Vec<u16> = v
        .iter()
        .zip(encoded_message.iter())
        .map(|(&v_entry, &m_entry)| (((v_entry as u32) + (m_entry as u32)) & mask) as u16)
        .collect();
    let c2 = frodo_pack(&c, params.mbar, params.nbar, params.log_q)?;

    let mut ciphertext = Vec::with_capacity(params.ct_bytes());
    ciphertext.extend_from_slice(&c1);
    ciphertext.extend_from_slice(&c2);
    Ok(ciphertext)
}

/// Internal FrodoPKE.Dec (Algorithm 11) given the parsed secret matrix `S^T`.
fn pke_decrypt_internal(
    variant: FrodoVariant,
    s_transposed: &[i16],
    ciphertext: &[u8],
) -> Result<Vec<u8>, FrodoError> {
    let params = variant.params();
    check_len("ciphertext", params.ct_bytes(), ciphertext.len())?;
    check_len(
        "PKE secret matrix",
        params.nbar * params.n,
        s_transposed.len(),
    )?;

    let c1_bytes = params.c1_bytes();
    let b_prime = frodo_unpack(&ciphertext[..c1_bytes], params.mbar, params.n, params.log_q)?;
    let c = frodo_unpack(
        &ciphertext[c1_bytes..],
        params.mbar,
        params.nbar,
        params.log_q,
    )?;

    let mask = params.q_mask();
    let s_transposed_q = signed_to_mod_q(s_transposed, mask);
    let m = sub_c_minus_bp_s(
        &c,
        &b_prime,
        &s_transposed_q,
        params.mbar,
        params.n,
        params.nbar,
        mask as u64,
    );
    frodo_decode(&m, params.mbar, params.nbar, params.b, params.log_q)
}

/// FrodoPKE.KeyGen (specification Algorithm 9) with explicit seeds.
///
/// - `seed_a` is the 16-byte public seed used by `Frodo.Gen` to generate `A`.
/// - `seed_se` has length `len_seedSE` (16, 24, or 32 bytes) and seeds the
///   error PRF.
///
/// Returns `(pk, sk)` where `pk = seedA || Pack(B)` and `sk` is the
/// little-endian signed 16-bit serialization of `S^T` (`n_bar x n`).
pub fn frodo_pke_keygen(
    variant: FrodoVariant,
    seed_a: &[u8],
    seed_se: &[u8],
) -> Result<(Vec<u8>, Vec<u8>), FrodoError> {
    let (pk, s_transposed) = pke_keygen_internal(variant, seed_a, seed_se)?;
    Ok((pk, serialize_s_transposed(&s_transposed)))
}

/// FrodoPKE.Enc (specification Algorithm 10).
///
/// Encrypts `message` (length `len_mu` bytes) under `public_key` using the
/// explicit `seed_se` (length `len_seedSE` bytes) for error sampling. The
/// returned ciphertext is `c1 || c2 = Pack(B') || Pack(V + Encode(mu))`.
pub fn frodo_pke_encrypt(
    variant: FrodoVariant,
    public_key: &[u8],
    message: &[u8],
    seed_se: &[u8],
) -> Result<Vec<u8>, FrodoError> {
    pke_encrypt_internal(variant, public_key, message, seed_se)
}

/// FrodoPKE.Dec (specification Algorithm 11).
///
/// Decrypts `ciphertext` using the serialized secret matrix `S^T` produced by
/// [`frodo_pke_keygen`] and returns the recovered `len_mu`-byte message.
pub fn frodo_pke_decrypt(
    variant: FrodoVariant,
    secret_key: &[u8],
    ciphertext: &[u8],
) -> Result<Vec<u8>, FrodoError> {
    let params = variant.params();
    check_len(
        "PKE secret key",
        params.secret_matrix_bytes(),
        secret_key.len(),
    )?;
    let s_transposed = deserialize_s_transposed(secret_key);
    pke_decrypt_internal(variant, &s_transposed, ciphertext)
}

// ============================================================================
// 8. Randomness and constant-time comparison
// ============================================================================

/// Fills `buffer` with OS-provided random bytes.
fn random_bytes(buffer: &mut [u8]) -> Result<(), FrodoError> {
    getrandom::getrandom(buffer).map_err(|_| FrodoError::RandomnessFailure)
}

/// Compares two equal-length byte slices in constant time.
///
/// Returns `1` if the slices are equal and `0` otherwise. The accumulator
/// visits every byte regardless of mismatches; the final zero test uses an
/// arithmetic bit mask instead of a branch.
fn constant_time_eq(a: &[u8], b: &[u8]) -> u8 {
    if a.len() != b.len() {
        return 0;
    }
    let mut difference = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        difference |= x ^ y;
    }
    // For difference in [0, 255], (difference - 1) >> 31 is 1 iff difference == 0.
    ((difference as u32).wrapping_sub(1) >> 31) as u8
}

// ============================================================================
// 9. FrodoKEM (Algorithms 12, 13, 14)
// ============================================================================

/// FrodoKEM.KeyGen (specification Algorithm 12) using caller-provided
/// randomness.
///
/// `randomness` has length `len_s + len_seedSE + len_z` and is parsed as
/// `s || seedSE || z`:
/// - `s` is the implicit-rejection secret of length `len_s`;
/// - `seedSE` has length `len_seedSE` and seeds the key-generation errors;
/// - `z` has length `len_z = 16` and is expanded to `seedA`.
///
/// The returned public key is `seedA || b`; the secret key layout is
/// `s || seedA || b || S^T || pkh`, where `S^T` uses signed 16-bit
/// little-endian entries and `pkh = SHAKE(seedA || b, len_pkh)`.
pub fn keygen_from_randomness(
    variant: FrodoVariant,
    randomness: &[u8],
) -> Result<(EncapsulationKey, DecapsulationKey), FrodoError> {
    let params = variant.params();
    let expected_randomness = params.len_s + params.len_seed_se + params.len_z;
    check_len("keygen randomness", expected_randomness, randomness.len())?;

    let s = &randomness[..params.len_s];
    let seed_se = &randomness[params.len_s..params.len_s + params.len_seed_se];
    let z = &randomness[params.len_s + params.len_seed_se..];

    let seed_a = variant_shake(variant, z, params.len_seed_a);
    let (public_key, s_transposed) = pke_keygen_internal(variant, &seed_a, seed_se)?;
    let pkh = variant_shake(variant, &public_key, params.len_pkh);

    let mut secret_key = Vec::with_capacity(params.sk_bytes());
    secret_key.extend_from_slice(s);
    secret_key.extend_from_slice(&public_key);
    secret_key.extend_from_slice(&serialize_s_transposed(&s_transposed));
    secret_key.extend_from_slice(&pkh);

    Ok((
        EncapsulationKey::from_vec_unchecked(variant, public_key),
        DecapsulationKey::from_vec_unchecked(variant, secret_key),
    ))
}

/// FrodoKEM.KeyGen (specification Algorithm 12) using OS randomness.
///
/// Returns `(pk, sk)` where `pk` is the public encapsulation key and `sk` is
/// the secret decapsulation key (which embeds a copy of `pk`, as required by
/// the NIST API described in Section 2.5).
pub fn keygen(variant: FrodoVariant) -> Result<(EncapsulationKey, DecapsulationKey), FrodoError> {
    let params = variant.params();
    let mut randomness = vec![0u8; params.len_s + params.len_seed_se + params.len_z];
    random_bytes(&mut randomness)?;
    keygen_from_randomness(variant, &randomness)
}

/// FrodoKEM.Encaps (specification Algorithm 13) using caller-provided message
/// randomness `mu`.
///
/// `mu` must have length `len_mu` (16, 24, or 32 bytes). The procedure:
/// 1. Computes `pkh = SHAKE(pk, len_pkh)`.
/// 2. Derives `seedSE || k = SHAKE(pkh || mu, len_seedSE + len_k)`.
/// 3. Encrypts `mu` with `seedSE` to obtain `c = c1 || c2`.
/// 4. Derives the shared secret `ss = SHAKE(c || k, len_ss)`.
pub fn encaps_from_randomness(
    encapsulation_key: &EncapsulationKey,
    mu: &[u8],
) -> Result<(Ciphertext, SharedSecret), FrodoError> {
    let variant = encapsulation_key.variant();
    let params = variant.params();
    check_len("message", params.len_mu, mu.len())?;

    let public_key = encapsulation_key.as_bytes();
    let pkh = variant_shake(variant, public_key, params.len_pkh);

    let mut hash_input = Vec::with_capacity(pkh.len() + mu.len());
    hash_input.extend_from_slice(&pkh);
    hash_input.extend_from_slice(mu);
    let seed_se_and_k = variant_shake(variant, &hash_input, params.len_seed_se + params.len_k);
    let seed_se = &seed_se_and_k[..params.len_seed_se];
    let k = &seed_se_and_k[params.len_seed_se..];

    let ciphertext = pke_encrypt_internal(variant, public_key, mu, seed_se)?;

    let mut ss_input = Vec::with_capacity(ciphertext.len() + k.len());
    ss_input.extend_from_slice(&ciphertext);
    ss_input.extend_from_slice(k);
    let shared_secret = variant_shake(variant, &ss_input, params.len_ss);

    Ok((
        Ciphertext::from_vec_unchecked(variant, ciphertext),
        shared_secret,
    ))
}

/// FrodoKEM.Encaps (specification Algorithm 13) using OS randomness for `mu`.
pub fn encaps(
    encapsulation_key: &EncapsulationKey,
) -> Result<(Ciphertext, SharedSecret), FrodoError> {
    let params = encapsulation_key.variant().params();
    let mut mu = vec![0u8; params.len_mu];
    random_bytes(&mut mu)?;
    encaps_from_randomness(encapsulation_key, &mu)
}

/// FrodoKEM.Decaps (specification Algorithm 14).
///
/// Decapsulation never returns a decryption-failure error: if the re-encrypted
/// ciphertext does not match the supplied ciphertext, the implicit-rejection
/// secret `s` is selected in constant time and hashed into the shared secret,
/// exactly as required by the FO6^⊥' transform.
pub fn decaps(
    decapsulation_key: &DecapsulationKey,
    ciphertext: &Ciphertext,
) -> Result<SharedSecret, FrodoError> {
    let variant = decapsulation_key.variant();
    if variant != ciphertext.variant() {
        return Err(FrodoError::ParameterSetMismatch);
    }
    let params = variant.params();

    let secret_key = decapsulation_key.as_bytes();
    let ct_bytes = ciphertext.as_bytes();

    let pk_start = params.len_s;
    let pk_end = pk_start + params.pk_bytes();
    let s_t_start = pk_end;
    let s_t_end = s_t_start + params.secret_matrix_bytes();
    let pkh_start = s_t_end;
    let pkh_end = pkh_start + params.len_pkh;

    let s = &secret_key[..params.len_s];
    let public_key = &secret_key[pk_start..pk_end];
    let s_transposed = deserialize_s_transposed(&secret_key[s_t_start..s_t_end]);
    let pkh = &secret_key[pkh_start..pkh_end];

    // Steps 1-4: decrypt to recover mu'.
    let mu_prime = pke_decrypt_internal(variant, &s_transposed, ct_bytes)?;

    // Steps 5-7: derive seedSE || k' from pkh || mu'.
    let mut hash_input = Vec::with_capacity(pkh.len() + mu_prime.len());
    hash_input.extend_from_slice(pkh);
    hash_input.extend_from_slice(&mu_prime);
    let seed_se_and_k_prime =
        variant_shake(variant, &hash_input, params.len_seed_se + params.len_k);
    let seed_se_prime = &seed_se_and_k_prime[..params.len_seed_se];
    let k_prime = &seed_se_and_k_prime[params.len_seed_se..];

    // Steps 7-15: deterministic re-encryption with seedSE'.
    let ct_prime = pke_encrypt_internal(variant, public_key, &mu_prime, seed_se_prime)?;

    // Step 16: constant-time selection between k' and s.
    // In all standardized parameter sets len_k == len_s.
    debug_assert_eq!(params.len_k, params.len_s);
    let equal = constant_time_eq(ct_bytes, &ct_prime);
    let select_k_prime = 0u8.wrapping_sub(equal); // 0xFF if equal, 0x00 otherwise
    let mut k = vec![0u8; params.len_k];
    for i in 0..params.len_k {
        k[i] = (k_prime[i] & select_k_prime) | (s[i] & !select_k_prime);
    }

    // Step 17: ss = SHAKE(c || k, len_ss).
    let mut ss_input = Vec::with_capacity(ct_bytes.len() + k.len());
    ss_input.extend_from_slice(ct_bytes);
    ss_input.extend_from_slice(&k);
    Ok(variant_shake(variant, &ss_input, params.len_ss))
}

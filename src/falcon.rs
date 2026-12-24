//! Pure-Rust, educational implementation of **FN-DSA** (Falcon),
//! standardized in **NIST FIPS 206**.
//!
//! FN-DSA (*Fast-Fourier Lattice-based Digital Signature Algorithm*) is the
//! NIST post-quantum digital signature scheme derived from Falcon. It is
//! based on the hardness of the short-vector problem in NTRU lattices over
//! the ring
//!
//! ```text
//!   R_q = Z_q[x] / (x^n + 1),    q = 12289,    n = 512 or 1024.
//! ```
//!
//! # Parameter sets
//!
//! | Parameter set | `logn` | degree `n` | signing key | verifying key | signature | security |
//! |---------------|--------|------------|-------------|---------------|-----------|----------|
//! | [`FnDsaParameterSet::FnDsa512`]  | 9  | 512  | 1345 B | 897 B  | 666 B  | NIST level I  (~128-bit) |
//! | [`FnDsaParameterSet::FnDsa1024`] | 10 | 1024 | 2369 B | 1793 B | 1280 B | NIST level V  (~256-bit) |
//!
//! All encodings have fixed, canonical lengths. Decoders reject keys with a
//! wrong length, unsupported degree, or a non-canonical encoding.
//!
//! # API overview
//!
//! The convenient API works on raw messages with the empty domain
//! separation context and fixed-size keys/signatures:
//!
//! ```
//! use post_quatum::falcon::{FnDsaParameterSet, keygen, sign, verify};
//!
//! let params = FnDsaParameterSet::FnDsa512;
//! let (pk, sk) = keygen(params);
//! let message = b"hello, post-quantum world";
//! let sig = sign(&sk, message).expect("signing must succeed");
//! assert_eq!(sig.len(), params.signature_size());
//! assert!(verify(&pk, message, &sig));
//! assert!(!verify(&pk, b"tampered message", &sig));
//! ```
//!
//! For FIPS 206's full interface — domain separation context and pre-hashing
//! — use [`FnDsaSecretKey::sign_with_context`] and
//! [`FnDsaPublicKey::verify_with_context`], or the free functions
//! [`sign_with_rng`] and [`verify_with_context`].
//!
//! # Implementation structure
//!
//! Every step is split into a small textbook-style module with plain
//! functions and no macros or SIMD intrinsics:
//!
//! * [`params`] — parameter sets, `q`, signature bounds.
//! * [`ntt`] — number-theoretic transform modulo `q` (key generation and
//!   verification).
//! * [`fft`] — floating-point FFT over the cyclotomic ring (key generation
//!   and trapdoor sampling).
//! * [`sampler`] — discrete Gaussian sampler (base half-Gaussian, Bernoulli
//!   exponential rejection, and `SampleZ`).
//! * [`ntru`] — NTRU key generation: Gaussian sampling of `(f, g)`,
//!   recursive norm-doubling solver for `f*G - g*F = q`, and Babai
//!   reduction.
//! * [`ffsampling`] — Gram matrix, recursive LDL tree, and fast Fourier
//!   sampling.
//! * [`hash`] — SHAKE256 message representative `μ`, HashToPoint, and FIPS
//!   206 hash/domain identifiers.
//! * [`encoding`] — canonical FIPS 206 encodings for keys and signatures.
//! * [`keys`] — decoding and validation of the secret key (including
//!   reconstructing `G` and `h`).
//! * [`keygen`], [`sign`], [`verify`] — the high-level FN-DSA operations.
//!
//! # FIPS 206 design notes
//!
//! * **Key generation** (`KeyGen`): samples short secret polynomials `f, g`,
//!   solves the NTRU equation `f·G - g·F = q` to obtain `(F, G)`, and
//!   computes the public key `h = g·f^{-1} mod q`. Following FIPS 206, the
//!   verifying key stores `h` directly as its `n` canonical NTT evaluations
//!   in 14-bit slots (see [`ntt`] for the exact bit-reversed ordering). The
//!   encoded signing key contains `f`, `g`, `F`, and the 64-byte hash `tr`
//!   of the verifying key.
//! * **Signing**: hashes the message representative and nonce into a point
//!   `c ∈ R_q`, samples a short lattice vector `(s1, s2)` close to `(c, 0)`
//!   using the Falcon trapdoor sampler (Gaussian sampling in the FFT
//!   domain), and encodes `s2` plus the 40-byte nonce into a fixed-size
//!   padded signature.
//! * **Verification**: re-hashes the message representative and nonce to
//!   `c`, reconstructs `s1 = c - s2·h mod q` (using the canonical NTT form of
//!   `h`) with centered coefficients, and checks the norm bound
//!   `‖(s1, s2)‖² ≤ ⌊β²⌉` together with the coefficient bound `B_∞ = 840`.
//! * **Message representative `μ`** is `SHAKE256(tr || 0x00 || len(ctx) ||
//!   ctx || message)` for raw messages, or uses the identifier of the
//!   pre-hash function when the message was pre-hashed by the caller.
//!   `HASH_ID_EXTMU` accepts an externally computed 64-byte `μ`.

use core::fmt;

pub mod encoding;
pub mod ffsampling;
pub mod fft;
pub mod hash;
mod keygen;
pub mod keys;
pub mod ntru;
pub mod ntt;
pub mod params;
pub mod sampler;
mod signing;
mod verification;

use encoding::{decode_verifying_key, encode_verifying_key};
use hash::{DomainContext, HashIdentifier, compute_mu, hashed_vrfykey_from_vrfykey};
use keys::decode_signing_key;
pub use params::FnDsaParameterSet;
use rand::rngs::OsRng;
use rand::{CryptoRng, RngCore};
use signing::sign_message;
use verification::verify_message;

// Re-export the FIPS 206 domain/hash identifiers and message-representative
// helpers so callers do not need to reach into submodules.
pub use hash::{
    DOMAIN_NONE, DomainContext as Context, HASH_ID_EXTMU, HASH_ID_RAW, HASH_ID_SHA3_256,
    HASH_ID_SHA3_384, HASH_ID_SHA3_512, HASH_ID_SHA256, HASH_ID_SHA384, HASH_ID_SHA512,
    HASH_ID_SHA512_256, HASH_ID_SHAKE128, HASH_ID_SHAKE256, HashIdentifier as PreHashIdentifier,
    Shake256Xof, compute_mu_start, hashed_vrfykey_from_signkey,
};
pub use params::{Params as FnDsaParams, Q};

/// Maximum length in bytes of a FIPS 206 domain-separation context.
pub const MAX_CONTEXT_LEN: usize = 255;

/// Number of bytes of the hash of the verifying key embedded in a signing key.
pub const HASHED_VERIFYING_KEY_BYTES: usize = 64;

/// Errors produced while decoding keys or producing signatures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FnDsaError {
    /// A public key had the wrong length or was not canonically encoded.
    InvalidPublicKey,
    /// A secret key had the wrong length or was not canonically encoded.
    InvalidSecretKey,
    /// A signature did not have the exact size required by the key's
    /// parameter set.
    InvalidSignatureSize {
        /// Required signature size in bytes.
        expected: usize,
        /// Supplied signature size in bytes.
        actual: usize,
    },
    /// The domain-separation context exceeded 255 bytes.
    ContextTooLong(usize),
    /// `HASH_ID_EXTMU` requires exactly 64 bytes of message representative.
    InvalidExternalMuLength(usize),
    /// The signing routine rejected the key or failed to find a valid
    /// signature (indicates a corrupted or invalid signing key).
    SigningFailed,
}

impl fmt::Display for FnDsaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPublicKey => f.write_str("invalid FN-DSA verifying key encoding"),
            Self::InvalidSecretKey => f.write_str("invalid FN-DSA signing key encoding"),
            Self::InvalidSignatureSize { expected, actual } => {
                write!(
                    f,
                    "invalid FN-DSA signature size: expected {expected} bytes, got {actual}"
                )
            }
            Self::ContextTooLong(len) => {
                write!(
                    f,
                    "FN-DSA domain context is {len} bytes, maximum is {MAX_CONTEXT_LEN}"
                )
            }
            Self::InvalidExternalMuLength(len) => write!(
                f,
                "HASH_ID_EXTMU requires a 64-byte message representative, got {len}"
            ),
            Self::SigningFailed => f.write_str("FN-DSA signature generation failed"),
        }
    }
}

impl std::error::Error for FnDsaError {}

/// An encoded FN-DSA verifying (public) key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FnDsaPublicKey {
    params: FnDsaParameterSet,
    bytes: Vec<u8>,
}

impl FnDsaPublicKey {
    /// Decode and validate a canonical verifying key for `params`.
    ///
    /// Returns [`FnDsaError::InvalidPublicKey`] if the length does not match
    /// the parameter set, or if the encoding is non-canonical or contains
    /// out-of-range coefficients.
    pub fn decode(params: FnDsaParameterSet, bytes: &[u8]) -> Result<Self, FnDsaError> {
        if bytes.len() != params.vrfy_key_size() {
            return Err(FnDsaError::InvalidPublicKey);
        }
        let numeric = params.params();
        decode_verifying_key(&numeric, bytes).ok_or(FnDsaError::InvalidPublicKey)?;
        Ok(Self {
            params,
            bytes: bytes.to_vec(),
        })
    }

    /// The parameter set associated with this key.
    pub const fn params(&self) -> FnDsaParameterSet {
        self.params
    }

    /// Borrow the canonical encoded key bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Consume the key and return its encoded bytes.
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    /// `tr = SHAKE256(encoded_verifying_key, 64)`, the hash of the verifying
    /// key used in the message representative computation.
    pub fn hashed_verifying_key(&self) -> [u8; HASHED_VERIFYING_KEY_BYTES] {
        hashed_vrfykey_from_vrfykey(&self.bytes)
    }

    /// Verify a signature over a raw message with an empty domain context
    /// (`DOMAIN_NONE`, `HASH_ID_RAW`).
    ///
    /// Returns `false` for invalid signatures, wrong signature sizes, or
    /// mismatched keys; never panics on untrusted input.
    pub fn verify(&self, message: &[u8], signature: &[u8]) -> bool {
        self.verify_with_context(signature, DOMAIN_NONE.0, &HASH_ID_RAW, message)
    }

    /// Verify a signature using FIPS 206 domain separation and optional
    /// pre-hashing.
    ///
    /// * `signature` must be exactly [`Self::encoded_signature_size`] bytes.
    /// * `ctx` is an arbitrary domain-separation string of at most 255 bytes.
    /// * `id` identifies the pre-hash function, or [`HASH_ID_RAW`] when `hv`
    ///   is the raw message.
    /// * `hv` is the raw message, the caller-computed digest, or (for
    ///   [`HASH_ID_EXTMU`]) an externally computed 64-byte message
    ///   representative `μ`.
    ///
    /// Returns `false` on any malformed or invalid input.
    pub fn verify_with_context(
        &self,
        signature: &[u8],
        ctx: &[u8],
        id: &HashIdentifier,
        hv: &[u8],
    ) -> bool {
        if ctx.len() > MAX_CONTEXT_LEN {
            return false;
        }
        if id.0 == HASH_ID_EXTMU.0 && hv.len() != HASHED_VERIFYING_KEY_BYTES {
            return false;
        }
        if signature.len() != self.params.signature_size() {
            return false;
        }
        let numeric = self.params.params();
        let Some(h) = decode_verifying_key(&numeric, &self.bytes) else {
            return false;
        };

        let mu = if id.0 == HASH_ID_EXTMU.0 {
            let mut mu = [0u8; 64];
            mu.copy_from_slice(hv);
            mu
        } else {
            compute_mu(&self.bytes_hash(), &DomainContext(ctx), id, hv)
        };

        verify_message(&numeric, &h, &mu, signature)
    }

    /// Expected signature size in bytes for this key's parameter set.
    pub const fn encoded_signature_size(&self) -> usize {
        self.params.signature_size()
    }

    fn bytes_hash(&self) -> [u8; 64] {
        hashed_vrfykey_from_vrfykey(&self.bytes)
    }
}

/// An encoded FN-DSA signing (secret) key.
///
/// The type intentionally derives `Clone`/`Debug` for ergonomic use in tests
/// and storage; production callers should treat the encoded bytes as secret
/// and avoid logging them via `Debug` (the `Debug` implementation redacts
/// the key material).
#[derive(Clone, PartialEq, Eq)]
pub struct FnDsaSecretKey {
    params: FnDsaParameterSet,
    bytes: Vec<u8>,
}

impl fmt::Debug for FnDsaSecretKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FnDsaSecretKey")
            .field("params", &self.params)
            .field(
                "bytes",
                &format_args!("[REDACTED; {} bytes]", self.bytes.len()),
            )
            .finish()
    }
}

impl FnDsaSecretKey {
    /// Decode and validate a canonical signing key for `params`.
    ///
    /// Returns [`FnDsaError::InvalidSecretKey`] if the length does not match
    /// the parameter set, the embedded degree disagrees, or the encoding is
    /// invalid/non-canonical.
    pub fn decode(params: FnDsaParameterSet, bytes: &[u8]) -> Result<Self, FnDsaError> {
        if bytes.len() != params.sign_key_size() {
            return Err(FnDsaError::InvalidSecretKey);
        }
        let numeric = params.params();
        decode_signing_key(&numeric, bytes).ok_or(FnDsaError::InvalidSecretKey)?;
        Ok(Self {
            params,
            bytes: bytes.to_vec(),
        })
    }

    /// The parameter set associated with this key.
    pub const fn params(&self) -> FnDsaParameterSet {
        self.params
    }

    /// Borrow the canonical encoded key bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Consume the key and return its encoded bytes.
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    /// Derive the matching encoded verifying (public) key.
    ///
    /// This recomputes the public polynomial `h = g / f mod q` from the
    /// signing key and returns [`FnDsaError::InvalidSecretKey`] if the key is
    /// corrupt.
    pub fn verifying_key(&self) -> Result<FnDsaPublicKey, FnDsaError> {
        let numeric = self.params.params();
        let decoded =
            decode_signing_key(&numeric, &self.bytes).ok_or(FnDsaError::InvalidSecretKey)?;
        let vk = encode_verifying_key(&numeric, &decoded.h);
        FnDsaPublicKey::decode(self.params, &vk)
    }

    /// Sign a raw message with an empty domain context using OS randomness.
    pub fn sign(&self, message: &[u8]) -> Result<Vec<u8>, FnDsaError> {
        self.sign_with_rng(&mut OsRng, &DOMAIN_NONE, &HASH_ID_RAW, message)
    }

    /// Sign with an explicit RNG, domain-separation context, and optional
    /// pre-hash identifier.
    ///
    /// For deterministic signing (for tests only, never in production) pass
    /// a fixed deterministic [`CryptoRng`].
    pub fn sign_with_rng<R: CryptoRng + RngCore>(
        &self,
        rng: &mut R,
        ctx: &DomainContext,
        id: &HashIdentifier,
        hv: &[u8],
    ) -> Result<Vec<u8>, FnDsaError> {
        if ctx.0.len() > MAX_CONTEXT_LEN {
            return Err(FnDsaError::ContextTooLong(ctx.0.len()));
        }
        if id.0 == HASH_ID_EXTMU.0 && hv.len() != HASHED_VERIFYING_KEY_BYTES {
            return Err(FnDsaError::InvalidExternalMuLength(hv.len()));
        }

        let numeric = self.params.params();
        let decoded =
            decode_signing_key(&numeric, &self.bytes).ok_or(FnDsaError::InvalidSecretKey)?;

        let mu = if id.0 == HASH_ID_EXTMU.0 {
            let mut mu = [0u8; 64];
            mu.copy_from_slice(hv);
            mu
        } else {
            compute_mu(&decoded.tr, &DomainContext(ctx.0), id, hv)
        };

        sign_message(&numeric, &decoded, &mu, rng).ok_or(FnDsaError::SigningFailed)
    }

    /// Expected signature size in bytes for this key's parameter set.
    pub const fn encoded_signature_size(&self) -> usize {
        self.params.signature_size()
    }
}

/// Generate a fresh FN-DSA key pair using OS randomness.
pub fn keygen(params: FnDsaParameterSet) -> (FnDsaPublicKey, FnDsaSecretKey) {
    keygen_with_rng(params, &mut OsRng)
}

/// Generate an FN-DSA key pair from the supplied cryptographically secure RNG.
///
/// The key generator draws randomness from `rng` to sample the secret
/// polynomials; identical RNG streams produce identical key pairs.
pub fn keygen_with_rng<R: CryptoRng + RngCore>(
    params: FnDsaParameterSet,
    rng: &mut R,
) -> (FnDsaPublicKey, FnDsaSecretKey) {
    let numeric = params.params();
    let (vk_bytes, sk_bytes) = keygen::generate_keypair(&numeric, rng);
    (
        FnDsaPublicKey {
            params,
            bytes: vk_bytes,
        },
        FnDsaSecretKey {
            params,
            bytes: sk_bytes,
        },
    )
}

/// Sign a raw message with an empty domain context using OS randomness.
pub fn sign(sk: &FnDsaSecretKey, message: &[u8]) -> Result<Vec<u8>, FnDsaError> {
    sk.sign(message)
}

/// Sign with explicit context/pre-hash parameters using OS randomness.
pub fn sign_with_context(
    sk: &FnDsaSecretKey,
    ctx: &[u8],
    id: &HashIdentifier,
    hv: &[u8],
) -> Result<Vec<u8>, FnDsaError> {
    if ctx.len() > MAX_CONTEXT_LEN {
        return Err(FnDsaError::ContextTooLong(ctx.len()));
    }
    if id.0 == HASH_ID_EXTMU.0 && hv.len() != HASHED_VERIFYING_KEY_BYTES {
        return Err(FnDsaError::InvalidExternalMuLength(hv.len()));
    }
    sk.sign_with_rng(&mut OsRng, &DomainContext(ctx), id, hv)
}

/// Verify a signature over a raw message with an empty domain context.
pub fn verify(pk: &FnDsaPublicKey, message: &[u8], signature: &[u8]) -> bool {
    pk.verify(message, signature)
}

/// Verify with explicit context/pre-hash parameters.
pub fn verify_with_context(
    pk: &FnDsaPublicKey,
    signature: &[u8],
    ctx: &[u8],
    id: &HashIdentifier,
    hv: &[u8],
) -> bool {
    pk.verify_with_context(signature, ctx, id, hv)
}

/// Compute the FIPS 206 message representative `μ` for a pre-hashed or raw
/// message.
///
/// `hashed_verifying_key` must be the 64-byte value returned by
/// [`FnDsaPublicKey::hashed_verifying_key`] or
/// [`hashed_vrfykey_from_signkey`]. The returned 64-byte `μ` can be passed
/// to [`sign_with_context`]/[`verify_with_context`] with [`HASH_ID_EXTMU`].
pub fn message_representative(
    hashed_verifying_key: &[u8],
    ctx: &[u8],
    id: &HashIdentifier,
    hv: &[u8],
) -> [u8; HASHED_VERIFYING_KEY_BYTES] {
    compute_mu(hashed_verifying_key, &DomainContext(ctx), id, hv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;
    use sha2::{Digest, Sha256};
    use std::collections::HashSet;

    #[test]
    fn fips_206_sizes_match_standard() {
        assert_eq!(FnDsaParameterSet::FnDsa512.logn(), 9);
        assert_eq!(FnDsaParameterSet::FnDsa512.degree(), 512);
        assert_eq!(FnDsaParameterSet::FnDsa512.sign_key_size(), 1345);
        assert_eq!(FnDsaParameterSet::FnDsa512.vrfy_key_size(), 897);
        assert_eq!(FnDsaParameterSet::FnDsa512.signature_size(), 666);

        assert_eq!(FnDsaParameterSet::FnDsa1024.logn(), 10);
        assert_eq!(FnDsaParameterSet::FnDsa1024.degree(), 1024);
        assert_eq!(FnDsaParameterSet::FnDsa1024.sign_key_size(), 2369);
        assert_eq!(FnDsaParameterSet::FnDsa1024.vrfy_key_size(), 1793);
        assert_eq!(FnDsaParameterSet::FnDsa1024.signature_size(), 1280);

        assert_eq!(
            FnDsaParameterSet::from_logn(9),
            Some(FnDsaParameterSet::FnDsa512)
        );
        assert_eq!(
            FnDsaParameterSet::from_logn(10),
            Some(FnDsaParameterSet::FnDsa1024)
        );
        assert_eq!(FnDsaParameterSet::from_logn(8), None);
        assert_eq!(FnDsaParameterSet::from_logn(11), None);
    }

    #[test]
    fn keygen_sign_verify_roundtrip_both_parameter_sets() {
        let mut rng = StdRng::seed_from_u64(0x5EED_0206);
        for params in FnDsaParameterSet::ALL {
            let (pk, sk) = keygen_with_rng(params, &mut rng);
            assert_eq!(pk.params(), params);
            assert_eq!(sk.params(), params);
            assert_eq!(pk.as_bytes().len(), params.vrfy_key_size());
            assert_eq!(sk.as_bytes().len(), params.sign_key_size());

            // The public key embedded in the secret key must match.
            let derived_pk = sk.verifying_key().expect("valid signing key");
            assert_eq!(derived_pk, pk);

            let message = b"FN-DSA FIPS 206 round-trip test message";
            let mut sig = sk
                .sign_with_rng(&mut rng, &DOMAIN_NONE, &HASH_ID_RAW, message)
                .expect("signing succeeds");
            assert_eq!(sig.len(), params.signature_size());

            // Re-decode all keys and the signature through the public API.
            let pk2 = FnDsaPublicKey::decode(params, pk.as_bytes()).unwrap();
            let sk2 = FnDsaSecretKey::decode(params, sk.as_bytes()).unwrap();
            assert_eq!(pk2, pk);
            assert_eq!(sk2, sk);
            assert!(pk2.verify(message, &sig));

            let sig_copy = sig.clone();
            let derived = derived_pk.verify(message, &sig_copy);
            assert!(derived);

            // Empty messages are valid inputs.
            let empty_sig = sk
                .sign_with_rng(&mut rng, &DOMAIN_NONE, &HASH_ID_RAW, b"")
                .unwrap();
            assert_eq!(empty_sig.len(), params.signature_size());
            assert!(pk.verify(b"", &empty_sig));

            // A few representative bit corruptions must be rejected.
            for idx in [0, 1, sig.len() / 2, sig.len() - 2, sig.len() - 1] {
                sig[idx] ^= 0x01;
                assert!(!pk.verify(message, &sig), "flip at byte {idx} accepted");
                sig[idx] ^= 0x01;
            }
            assert!(pk.verify(message, &sig));
        }
    }

    #[test]
    fn tampered_message_signature_and_context_are_rejected() {
        let params = FnDsaParameterSet::FnDsa512;
        let mut rng = StdRng::seed_from_u64(7);
        let (pk, sk) = keygen_with_rng(params, &mut rng);

        let message = b"original message";
        let ctx = b"example-context";
        let sig = sk
            .sign_with_rng(&mut rng, &DomainContext(ctx), &HASH_ID_RAW, message)
            .unwrap();

        assert!(pk.verify_with_context(&sig, ctx, &HASH_ID_RAW, message));
        // Wrong message.
        assert!(!pk.verify_with_context(&sig, ctx, &HASH_ID_RAW, b"other message"));
        // Wrong context.
        assert!(!pk.verify_with_context(&sig, b"other-context", &HASH_ID_RAW, message));
        assert!(!pk.verify_with_context(&sig, b"", &HASH_ID_RAW, message));
        // Wrong context length limit.
        assert!(
            sk.sign_with_rng(
                &mut rng,
                &DomainContext(&[0u8; MAX_CONTEXT_LEN + 1]),
                &HASH_ID_RAW,
                message,
            )
            .is_err()
        );
        assert!(!pk.verify_with_context(&sig, &[0u8; MAX_CONTEXT_LEN + 1], &HASH_ID_RAW, message));
        // Truncated / oversized signatures.
        assert!(!pk.verify(message, &sig[..sig.len() - 1]));
        let mut long = sig.clone();
        long.push(0);
        assert!(!pk.verify(message, &long));
    }

    #[test]
    fn prehashed_messages_and_external_mu() {
        let params = FnDsaParameterSet::FnDsa512;
        let mut rng = StdRng::seed_from_u64(11);
        let (pk, sk) = keygen_with_rng(params, &mut rng);
        let message = b"message to be pre-hashed";
        let digest = Sha256::digest(message);

        // Caller-prehashed path using HASH_ID_SHA256.
        let sig = sk
            .sign_with_rng(&mut rng, &DOMAIN_NONE, &HASH_ID_SHA256, &digest)
            .unwrap();
        assert!(pk.verify_with_context(&sig, b"", &HASH_ID_SHA256, &digest));
        assert!(!pk.verify_with_context(&sig, b"", &HASH_ID_SHA256, message));
        assert!(!pk.verify_with_context(&sig, b"", &HASH_ID_SHA512, &digest));

        // External-mu workflow: compute mu once, then sign/verify with HASH_ID_EXTMU.
        let tr_pk = pk.hashed_verifying_key();
        let tr_sk = hashed_vrfykey_from_signkey(sk.as_bytes());
        assert_eq!(tr_pk, tr_sk);
        let mu = message_representative(&tr_pk, b"ctx", &HASH_ID_SHA256, &digest);
        let sig_mu = sk
            .sign_with_rng(&mut rng, &DOMAIN_NONE, &HASH_ID_EXTMU, &mu)
            .unwrap();
        assert!(pk.verify_with_context(&sig_mu, b"ignored", &HASH_ID_EXTMU, &mu));

        // Also support streaming computation of external mu.
        let mut sh = compute_mu_start(&tr_pk, &DomainContext(b"ctx"));
        sh.inject(message);
        sh.flip();
        let mut mu2 = [0u8; 64];
        sh.extract(&mut mu2);
        let mu_raw = message_representative(&tr_pk, b"ctx", &HASH_ID_RAW, message);
        assert_eq!(mu2, mu_raw);
        let sig_raw = sk
            .sign_with_rng(&mut rng, &DomainContext(b"ctx"), &HASH_ID_RAW, message)
            .unwrap();
        assert!(pk.verify_with_context(&sig_raw, b"ignored", &HASH_ID_EXTMU, &mu_raw));

        // HASH_ID_EXTMU requires exactly 64 bytes.
        assert!(matches!(
            sk.sign_with_rng(&mut rng, &DOMAIN_NONE, &HASH_ID_EXTMU, b"short"),
            Err(FnDsaError::InvalidExternalMuLength(5))
        ));
        assert!(!pk.verify_with_context(&sig_mu, b"", &HASH_ID_EXTMU, b"short"));
    }

    #[test]
    fn decoding_rejects_malformed_and_mismatched_keys() {
        let mut rng = StdRng::seed_from_u64(13);
        let (pk512, sk512) = keygen_with_rng(FnDsaParameterSet::FnDsa512, &mut rng);
        let (pk1024, sk1024) = keygen_with_rng(FnDsaParameterSet::FnDsa1024, &mut rng);

        // Wrong parameter set / lengths.
        assert_eq!(
            FnDsaPublicKey::decode(FnDsaParameterSet::FnDsa1024, pk512.as_bytes()).err(),
            Some(FnDsaError::InvalidPublicKey)
        );
        assert_eq!(
            FnDsaSecretKey::decode(FnDsaParameterSet::FnDsa1024, sk512.as_bytes()).err(),
            Some(FnDsaError::InvalidSecretKey)
        );
        assert_eq!(
            FnDsaPublicKey::decode(FnDsaParameterSet::FnDsa512, &[]).err(),
            Some(FnDsaError::InvalidPublicKey)
        );
        assert_eq!(
            FnDsaSecretKey::decode(FnDsaParameterSet::FnDsa512, &[0u8; 10]).err(),
            Some(FnDsaError::InvalidSecretKey)
        );

        // Decoding the correctly sized keys succeeds.
        assert!(FnDsaPublicKey::decode(FnDsaParameterSet::FnDsa512, pk512.as_bytes()).is_ok());
        assert!(FnDsaPublicKey::decode(FnDsaParameterSet::FnDsa1024, pk1024.as_bytes()).is_ok());
        assert!(FnDsaSecretKey::decode(FnDsaParameterSet::FnDsa512, sk512.as_bytes()).is_ok());
        assert!(FnDsaSecretKey::decode(FnDsaParameterSet::FnDsa1024, sk1024.as_bytes()).is_ok());

        // Zeroed keys with the right length are rejected (invalid degree byte).
        assert_eq!(
            FnDsaPublicKey::decode(
                FnDsaParameterSet::FnDsa512,
                &vec![0u8; FnDsaParameterSet::FnDsa512.vrfy_key_size()]
            )
            .err(),
            Some(FnDsaError::InvalidPublicKey)
        );
        assert_eq!(
            FnDsaSecretKey::decode(
                FnDsaParameterSet::FnDsa512,
                &vec![0u8; FnDsaParameterSet::FnDsa512.sign_key_size()]
            )
            .err(),
            Some(FnDsaError::InvalidSecretKey)
        );

        // Secret key debug output redacts key material.
        let debug = format!("{sk512:?}");
        assert!(debug.contains("REDACTED"));
        assert!(!debug.contains(&format!("{:?}", &sk512.as_bytes()[..8])));
    }

    #[test]
    fn deterministic_keygen_and_signing_with_fixed_seed() {
        let params = FnDsaParameterSet::FnDsa512;
        let mut rng_a = StdRng::seed_from_u64(0xABCD);
        let mut rng_b = StdRng::seed_from_u64(0xABCD);
        let (pk_a, sk_a) = keygen_with_rng(params, &mut rng_a);
        let (pk_b, sk_b) = keygen_with_rng(params, &mut rng_b);
        assert_eq!(pk_a, pk_b);
        assert_eq!(sk_a, sk_b);

        // Same keygen RNG state yields identical signatures too.
        let msg = b"deterministic test";
        let sig_a = sk_a
            .sign_with_rng(&mut rng_a, &DOMAIN_NONE, &HASH_ID_RAW, msg)
            .unwrap();
        let sig_b = sk_b
            .sign_with_rng(&mut rng_b, &DOMAIN_NONE, &HASH_ID_RAW, msg)
            .unwrap();
        assert_eq!(sig_a, sig_b);
        assert!(pk_a.verify(msg, &sig_a));

        // Distinct seeds produce distinct keys and signatures.
        let mut rng_c = StdRng::seed_from_u64(0xABCE);
        let (pk_c, sk_c) = keygen_with_rng(params, &mut rng_c);
        assert_ne!(pk_a, pk_c);
        let sig_c = sk_c
            .sign_with_rng(&mut rng_c, &DOMAIN_NONE, &HASH_ID_RAW, msg)
            .unwrap();
        assert_ne!(sig_a, sig_c);
        assert!(!pk_a.verify(msg, &sig_c));
    }

    #[test]
    fn multiple_signatures_use_fresh_nonces() {
        let params = FnDsaParameterSet::FnDsa512;
        let mut rng = StdRng::seed_from_u64(0x1234);
        let (pk, sk) = keygen_with_rng(params, &mut rng);
        let msg = b"same message signed repeatedly";

        let mut saw_different = HashSet::new();
        for _ in 0..3 {
            let sig = sk
                .sign_with_rng(&mut rng, &DOMAIN_NONE, &HASH_ID_RAW, msg)
                .unwrap();
            assert!(pk.verify(msg, &sig));
            saw_different.insert(sig);
        }
        // Falcon is randomized, so repeated signatures should differ.
        assert!(saw_different.len() > 1);
    }

    #[test]
    fn free_function_api_and_error_display() {
        let params = FnDsaParameterSet::FnDsa512;
        let mut rng = StdRng::seed_from_u64(0x99);
        let (pk, sk) = keygen_with_rng(params, &mut rng);
        // Free functions use OS randomness; verify their wiring with a smoke test.
        let sig = sign(&sk, b"free function api").unwrap();
        assert!(verify(&pk, b"free function api", &sig));
        let sig_ctx = sign_with_context(&sk, b"ctx", &HASH_ID_RAW, b"msg").unwrap();
        assert!(verify_with_context(
            &pk,
            &sig_ctx,
            b"ctx",
            &HASH_ID_RAW,
            b"msg"
        ));

        let errors = [
            FnDsaError::InvalidPublicKey,
            FnDsaError::InvalidSecretKey,
            FnDsaError::InvalidSignatureSize {
                expected: 666,
                actual: 10,
            },
            FnDsaError::ContextTooLong(300),
            FnDsaError::InvalidExternalMuLength(5),
            FnDsaError::SigningFailed,
        ];
        for e in errors {
            assert!(!e.to_string().is_empty());
        }
    }
}

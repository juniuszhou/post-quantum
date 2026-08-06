//! Toy ML-DSA (Module Lattice-Based Digital Signature Algorithm)
//!
//! # What is ML-DSA?
//!
//! ML-DSA (formerly known as CRYSTALS-Dilithium) is a post-quantum digital
//! signature scheme standardized in FIPS 204. Its security rests on the
//! hardness of the Module-LWE and Module-SIS problems: recovering a short
//! secret vector from noisy linear equations is believed to be hard even for
//! quantum computers.
//!
//! This toy implementation keeps the *structure* of the real algorithm —
//! arithmetic in the polynomial ring R_q = Z_q[x]/(x^256 + 1), module
//! matrices, Fiat–Shamir with aborts, and hint-based reconciliation — but uses
//! tiny parameters so every step can be traced by hand. Correctness (and only
//! correctness) is the goal; there is no security.
//!
//! # How the scheme works
//!
//! The algorithm uses the ring `R_q = Z_q[x]/(x^n + 1)` and module dimensions
//! `(k, l)`. A vector of `l` (resp. `k`) ring elements is written
//! `R_q^l` (resp. `R_q^k`), and `A` is a `k × l` matrix over `R_q`.
//!
//! ## KeyGen
//! 1. Sample a uniform matrix `A ∈ R_q^{k×l}` and two short vectors
//!    `s1 ∈ R_q^l`, `s2 ∈ R_q^k` (coefficients in `[-η, η]`).
//! 2. Compute `t = A·s1 + s2` and split every coefficient as
//!    `t = t1·2^d + t0` with small `t0` ([`power2round`]).
//! 3. `pk = (A, t1)`, `sk = (s1, s2, t0, tr)` where
//!    `tr = H(pk)` binds the key to the message hash.
//!
//! ## Sign (Fiat–Shamir with aborts)
//! 1. Sample a random `y ∈ R_q^l` with coefficients uniform in `[-γ1, γ1]`.
//! 2. Compute `w = A·y` and split each coefficient into high/low parts
//!    `(w1, w0) = decompose(w)` with `w = w1·2γ2 + w0`, `|w0| ≤ γ2`.
//! 3. Derive the challenge seed `c̃ = H(μ ‖ w1)` and expand it into a
//!    polynomial `c` with exactly `τ` coefficients in `{+1, -1}`.
//! 4. Compute `z = y + c·s1`. If `‖z‖∞ ≥ γ1 - β`, **restart** (abort) so that
//!    `z` leaks nothing about `s1`.
//! 5. Reject if `‖w0 - c·s2‖∞ ≥ γ2 - β` or `‖c·t0‖∞ ≥ γ2`.
//! 6. Compute the *hint* `h = MakeHint(-c·s2 + c·t0, w, 2γ2)`: a bit per
//!    coefficient telling the verifier whether the low bits crossed a rounding
//!    boundary. Reject if the hint has more than `ω` one-bits.
//! 7. Signature = `(c̃, z, h)`.
//!
//! ## Verify
//! 1. Recompute `c = sample_in_ball(c̃)` and `μ = H(tr ‖ m)`.
//! 2. Reject if `‖z‖∞ ≥ γ1 - β`.
//! 3. Recompute `w' = A·z - c·(t1·2^d)` and reconstruct
//!    `w1 = UseHint(h, w')`.
//! 4. Accept iff `H(μ ‖ w1)` equals the challenge `c̃`.
//!
//! # Why verification succeeds
//!
//! Expanding `w'`:
//! ```text
//! w' = A·(y + c·s1) - c·t1·2^d
//!    = A·y + c·A·s1 - c·(t - t0)
//!    = w + c·A·s1 - c·(A·s1 + s2) + c·t0
//!    = w - c·s2 + c·t0
//! ```
//! so the verifier sees `w` perturbed by the small error `e = -c·s2 + c·t0`
//! with `‖e‖∞ ≤ β + τ·2^{d-1}`. As long as `‖e‖∞ < γ2`, the hint bit
//! `MakeHint(e, w, 2γ2)` tells the verifier exactly whether a coefficient of
//! `w'` crossed the rounding boundary, so `UseHint` recovers `w1` and the
//! recomputed challenge matches. The tests below verify this reconciliation
//! property by brute force as well as through full sign/verify round-trips.
//!
//! # Comparison with real FIPS 204 parameter sets
//!
//! | Metric            | Toy ML-DSA (this) | ML-DSA-44 | ML-DSA-65 | ML-DSA-87 |
//! |-------------------|-------------------|-----------|-----------|-----------|
//! | Ring degree (n)   | 8                 | 256       | 256       | 256       |
//! | Module dim (k,l)  | 2, 2              | 4, 4      | 6, 5      | 8, 7      |
//! | Modulus (q)       | 8,380,417         | 8,380,417 | 8,380,417 | 8,380,417 |
//! | Public key        | ~0.1 KB           | 1312 B    | 1952 B    | 2592 B    |
//! | Signature         | ~0.4 KB           | 2420 B    | 3309 B    | 4627 B    |
//! | Security          | NONE (toy)        | ~128 bit  | ~192 bit  | ~256 bit  |
//!
//! Real ML-DSA uses n = 256 with an NTT for fast polynomial multiplication;
//! the toy uses schoolbook arithmetic over a tiny ring for clarity.

use rand::Rng;
use sha2::{Digest, Sha256};

// ---------------------------------------------------------------------------
// Parameter sets
// ---------------------------------------------------------------------------

/* parameters for the real ML-DSA standard

#define SEEDBYTES 32
#define CRHBYTES 64
#define TRBYTES 64
#define RNDBYTES 32
#define N 256
#define Q 8380417
#define D 13
#define ROOT_OF_UNITY 1753

#define K 4
#define L 4
#define ETA 2
#define TAU 39
#define BETA 78
#define GAMMA1 (1 << 17)
#define GAMMA2 ((Q-1)/88)
#define OMEGA 80
#define CTILDEBYTES 32


#define POLYT1_PACKEDBYTES  320
#define POLYT0_PACKEDBYTES  416
#define POLYVECH_PACKEDBYTES (OMEGA + K)

#define POLYZ_PACKEDBYTES   576

#define POLYW1_PACKEDBYTES  192

#define POLYETA_PACKEDBYTES  96

#define PQCLEAN_MLDSA44_AVX2_CRYPTO_PUBLICKEYBYTES (SEEDBYTES + K*POLYT1_PACKEDBYTES)
#define PQCLEAN_MLDSA44_AVX2_CRYPTO_SECRETKEYBYTES (2*SEEDBYTES \
        + TRBYTES \
        + L*POLYETA_PACKEDBYTES \
        + K*POLYETA_PACKEDBYTES \
        + K*POLYT0_PACKEDBYTES)
#define PQCLEAN_MLDSA44_AVX2_CRYPTO_BYTES (CTILDEBYTES + L*POLYZ_PACKEDBYTES + POLYVECH_PACKEDBYTES)

*/

/// Parameters for the toy ML-DSA scheme.
///
/// Every real FIPS 204 parameter family has a counterpart here: `eta`, `tau`,
/// `gamma1`, `gamma2`, `d`, `omega` mirror the security parameter choices of
/// the standard. The one requirement linking them is that
/// `q - 1` is divisible by `2·gamma2`, which makes the [`decompose`] rounding
/// well-behaved at the wrap-around (exactly as in the standard).
#[derive(Clone, Debug)]
pub struct MlDsaParams {
    /// Ring degree: arithmetic lives in Z_q[x]/(x^n + 1).
    pub n: usize,
    /// Modulus.  A prime with `(q - 1) % (2 * gamma2) == 0`.
    pub q: i64,
    /// Module rows: dimension of `t`, `s2`, `w`.
    pub k: usize,
    /// Module columns: dimension of `s1`, `y`, `z`.
    pub l: usize,
    /// Secret coefficients are drawn uniformly from `[-eta, eta]`.
    pub eta: i64,
    /// The challenge polynomial has exactly `tau` coefficients in `{+1, -1}`.
    pub tau: usize,
    /// Number of low bits of `t` split off into `t0`.
    pub d: u32,
    /// Randomness `y` has coefficients uniform in `[-gamma1, gamma1]`.
    pub gamma1: i64,
    /// Rounding parameter: `w = w1·(2·gamma2) + w0` with `|w0| ≤ gamma2`.
    pub gamma2: i64,
    /// Maximum allowed weight (number of one-bits) of the hint vector.
    pub omega: usize,
}

impl MlDsaParams {
    /// The maximum contribution of the challenge times a secret vector:
    /// `β = τ · η`.
    pub fn beta(&self) -> i64 {
        (self.tau as i64) * self.eta
    }

    /// The rounding step of the high/low decomposition: `α = 2·gamma2`.
    pub fn alpha(&self) -> i64 {
        2 * self.gamma2
    }

    /// The number of high-bit "buckets": `q - 1 = m · α`.
    pub fn m(&self) -> i64 {
        (self.q - 1) / self.alpha()
    }
}

impl Default for MlDsaParams {
    fn default() -> Self {
        // Chosen so that the reconciliation error ‖-c·s2 + c·t0‖∞ ≤ 10 is
        // comfortably below gamma2 = 128, making the hint machinery exact.
        Self {
            n: 8,
            q: 8_380_417,
            k: 2,
            l: 2,
            eta: 1,
            tau: 2,
            d: 3,
            gamma1: 512,
            gamma2: 128,
            omega: 8,
        }
    }
}

// ---------------------------------------------------------------------------
// Polynomial ring arithmetic
// ---------------------------------------------------------------------------

/// A polynomial in `R_q = Z_q[x]/(x^n + 1)`, coefficients stored in standard
/// representative `[0, q)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Poly {
    pub coeffs: Vec<i64>,
}

/// Multiply two ring elements schoolbook-style.
///
/// Because `x^n ≡ -1 (mod x^n + 1)`, the term `x^{i+j}` lands in slot
/// `(i+j) % n` and flips sign when the index wraps an odd number of times.
pub fn poly_mul(a: &Poly, b: &Poly, n: usize, q: i64) -> Poly {
    debug_assert_eq!(a.coeffs.len(), n);
    debug_assert_eq!(b.coeffs.len(), n);
    let mut res = vec![0i64; n];
    for (i, &ai) in a.coeffs.iter().enumerate() {
        for (j, &bj) in b.coeffs.iter().enumerate() {
            let k = (i + j) % n;
            let sign = if ((i + j) / n) % 2 == 0 { 1 } else { -1 };

            // accumulate the result
            res[k] += sign * ai * bj;
        }
    }
    Poly {
        coeffs: res.into_iter().map(|x| x.rem_euclid(q)).collect(),
    }
}

/// Coefficient-wise addition in `R_q`.
pub fn poly_add(a: &Poly, b: &Poly, q: i64) -> Poly {
    Poly {
        coeffs: a
            .coeffs
            .iter()
            .zip(&b.coeffs)
            .map(|(x, y)| (x + y).rem_euclid(q))
            .collect(),
    }
}

/// Coefficient-wise subtraction in `R_q`.
pub fn poly_sub(a: &Poly, b: &Poly, q: i64) -> Poly {
    Poly {
        coeffs: a
            .coeffs
            .iter()
            .zip(&b.coeffs)
            .map(|(x, y)| (x - y).rem_euclid(q))
            .collect(),
    }
}

/// Multiply every coefficient by the scalar `2^d` (mod q).  Used to rebuild
/// `t1·2^d` during verification.
pub fn poly_shiftl(p: &Poly, d: u32, q: i64) -> Poly {
    Poly {
        coeffs: p.coeffs.iter().map(|x| (x << d).rem_euclid(q)).collect(),
    }
}

// ---------------------------------------------------------------------------
// Module helpers (vectors/matrices of ring elements)
// ---------------------------------------------------------------------------

/// A vector of ring elements; the module dimension is implicit.
pub type PolyVec = Vec<Poly>;
/// A matrix of ring elements; `PolyMat[i][j]` is the `(i, j)` entry.
pub type PolyMat = Vec<PolyVec>;

/// `A · x` for `A ∈ R_q^{k×l}`, `x ∈ R_q^l`, giving a vector in `R_q^k`.
pub fn mat_vec_mul(a: &PolyMat, x: &PolyVec, n: usize, q: i64) -> PolyVec {
    a.iter()
        .map(|row| {
            row.iter()
                .zip(x)
                .map(|(aij, xj)| poly_mul(aij, xj, n, q))
                .fold(Poly { coeffs: vec![0; n] }, |acc, p| poly_add(&acc, &p, q))
        })
        .collect()
}

/// Multiply a vector of ring elements by a single ring element (`c·v`).
pub fn vec_mul_poly(c: &Poly, v: &PolyVec, n: usize, q: i64) -> PolyVec {
    v.iter().map(|p| poly_mul(c, p, n, q)).collect()
}

/// Coefficient-wise vector addition in `R_q^k` (or `R_q^l`).
pub fn vec_add(a: &PolyVec, b: &PolyVec, q: i64) -> PolyVec {
    a.iter().zip(b).map(|(x, y)| poly_add(x, y, q)).collect()
}

/// Coefficient-wise vector subtraction.
pub fn vec_sub(a: &PolyVec, b: &PolyVec, q: i64) -> PolyVec {
    a.iter().zip(b).map(|(x, y)| poly_sub(x, y, q)).collect()
}

/// Centered representative of a coefficient stored in the standard range
/// `[0, q)`.  Ring arithmetic reduces mod `q`, so a small negative value like
/// `-1` is stored as `q - 1`; this maps it back to the signed signed value
/// whose magnitude the norm and hint checks actually measure.
fn centered(c: i64, q: i64) -> i64 {
    let c = c.rem_euclid(q);
    if c > q / 2 { c - q } else { c }
}

/// Infinity norm of a vector of polynomials, measuring the *centered*
/// magnitude (i.e. the value in `[-(q-1)/2, (q-1)/2]` that the stored residue
/// represents).
pub fn vec_norm_inf(v: &PolyVec, q: i64) -> i64 {
    v.iter()
        .flat_map(|p| p.coeffs.iter())
        .map(|c| centered(*c, q).abs())
        .max()
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Power2Round, decompose and the hint machinery (FIPS 204 §5)
// ---------------------------------------------------------------------------

/// Split `a` (standard representative, `0 ≤ a < q`) into
/// `a = a1·2^d + a0` with `-2^{d-1} ≤ a0 < 2^{d-1}`.
///
/// This is used in KeyGen to publish only the high bits `t1` of `t`, hiding
/// the low bits `t0` that a signer needs later.
pub fn power2round(a: i64, d: u32) -> (i64, i64) {
    // a1 is the high bits
    let a1 = (a + (1 << (d - 1)) - 1) >> d;
    // a0 is the low bits, could be negative or positive.
    let a0 = a - (a1 << d);
    (a1, a0)
}

/// Split `a` (standard representative) into high and low parts
/// `(a1, a0)` with `a ≡ a1·(2γ2) + a0 (mod q)`, `a1 ∈ [0, m-1]`,
/// `a0 ∈ [-γ2, γ2]`, where `m = (q - 1) / (2γ2)`.
///
/// `a1` is the rounded quotient and `a0` the centered remainder.  The special
/// wrap case `a ≥ q - γ2` (i.e. `a` represents a negative number) maps onto
/// `a1 = 0`, `a0 = a - q`; this is exactly the handling in the reference
/// implementation and is what keeps the reconciliation exact at the top of the
/// range.
pub fn decompose(a: i64, gamma2: i64, q: i64) -> (i64, i64) {
    let alpha = 2 * gamma2;
    let m = (q - 1) / alpha;
    // Round a/alpha to the nearest integer, with ties rounding down so that
    // the remainder a0 stays within (-gamma2, gamma2].
    let mut a1 = (a + gamma2 - 1) / alpha;
    // Wrap-around: a near q is congruent to a negative number.
    if a1 > m - 1 {
        a1 = 0;
    }
    let mut a0 = a - a1 * alpha;
    if a0 > (q - 1) / 2 {
        a0 -= q;
    }
    (a1, a0)
}

/// Compute the hint bit for one coefficient.
///
/// The signer passes the *perturbed* low bits `a0 = LowBits(w) - c·s2 + c·t0`
/// (which may lie outside `[-γ2, γ2]`); the returned bit is `1` exactly when
/// those low bits crossed the rounding boundary, telling the verifier it must
/// correct its high bits by one step.
pub fn make_hint(a0: i64, a1: i64, gamma2: i64) -> u8 {
    if a0 > gamma2 || a0 < -gamma2 || (a0 == -gamma2 && a1 != 0) {
        1
    } else {
        0
    }
}

/// Correct the high bits of `a` (the verifier's `w'` coefficient) using the
/// hint bit.  Wrapping at the top of the range (`a1 = m - 1 -> 0`) and the
/// bottom (`0 -> m - 1`) matches the reference [`decompose`] convention.
pub fn use_hint(a: i64, hint: u8, gamma2: i64, q: i64) -> i64 {
    let m = (q - 1) / (2 * gamma2);
    let (a1, a0) = decompose(a, gamma2, q);
    if hint == 0 {
        return a1;
    }
    if a0 > 0 {
        if a1 == m - 1 { 0 } else { a1 + 1 }
    } else if a1 == 0 {
        m - 1
    } else {
        a1 - 1
    }
}

/// Decompose every coefficient of a vector of polynomials into `(w1, w0)`.
fn decompose_vec(w: &PolyVec, gamma2: i64, q: i64) -> (PolyVec, PolyVec) {
    let mut w1 = Vec::with_capacity(w.len());
    let mut w0 = Vec::with_capacity(w.len());
    for p in w {
        let (mut p1, mut p0) = (
            Vec::with_capacity(p.coeffs.len()),
            Vec::with_capacity(p.coeffs.len()),
        );
        for &a in &p.coeffs {
            let (a1, a0) = decompose(a, gamma2, q);
            p1.push(a1);
            p0.push(a0);
        }
        w1.push(Poly { coeffs: p1 });
        w0.push(Poly { coeffs: p0 });
    }
    (w1, w0)
}

/// Per-coefficient hint bits for a whole vector; returned flat, one byte per
/// coefficient of `w0` (dimension `k·n`).
fn make_hint_vec(w0: &PolyVec, w1: &PolyVec, gamma2: i64, q: i64) -> Vec<u8> {
    w0.iter()
        .zip(w1)
        .flat_map(|(p0, p1)| p0.coeffs.iter().zip(&p1.coeffs))
        .map(|(&a0, &a1)| make_hint(centered(a0, q), a1, gamma2))
        .collect()
}

/// Reconstruct the signer's high bits `w1` from the verifier's `w'`, using
/// the flat hint vector (one bit per coefficient).
fn use_hint_vec(h: &[u8], wprime: &PolyVec, gamma2: i64, q: i64) -> PolyVec {
    let mut idx = 0;
    wprime
        .iter()
        .map(|p| Poly {
            coeffs: p
                .coeffs
                .iter()
                .map(|&a| {
                    let hint = h[idx];
                    idx += 1;
                    use_hint(a, hint, gamma2, q)
                })
                .collect(),
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Hashing and deterministic sampling
// ---------------------------------------------------------------------------

/// Hash a list of byte slices with SHA-256 into a 32-byte digest.
///
/// The real scheme uses SHAKE-256; a plain hash is enough to demonstrate the
/// structure (and both parties recompute it identically).
fn hash(parts: &[&[u8]]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for p in parts {
        hasher.update(p);
    }
    hasher.finalize().into()
}

/// Serialize a vector of polynomials to bytes (4 little-endian bytes per
/// coefficient).  Used only to feed deterministic hashing.
fn vec_to_bytes(v: &PolyVec) -> Vec<u8> {
    let mut out = Vec::new();
    for p in v {
        for &c in &p.coeffs {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    out
}

/// Expand a 32-byte challenge seed into a polynomial with exactly `tau`
/// coefficients equal to `±1` and all others zero.
///
/// This is deterministic: both the signer and the verifier derive the same
/// challenge from `c̃`.
pub fn sample_in_ball(seed: &[u8; 32], tau: usize, n: usize) -> Poly {
    let mut coeffs = vec![0i64; n];
    let mut chosen = vec![false; n];
    let mut count = 0usize;
    let mut ctr = 0u32;
    while count < tau {
        let mut hasher = Sha256::new();
        hasher.update(seed);
        hasher.update(ctr.to_le_bytes());
        let digest: [u8; 32] = hasher.finalize().into();
        ctr += 1;
        for b in digest {
            let idx = (b as usize) % n;
            if !chosen[idx] {
                chosen[idx] = true;
                coeffs[idx] = if b & 1 == 0 { 1 } else { -1 };
                count += 1;
                if count == tau {
                    break;
                }
            }
        }
    }
    Poly { coeffs }
}

// ---------------------------------------------------------------------------
// Random sampling
// ---------------------------------------------------------------------------

/// A random ring element with uniform coefficients in `[0, q)`.
fn rand_poly_mod_q(n: usize, q: i64) -> Poly {
    Poly {
        coeffs: (0..n).map(|_| rand::thread_rng().gen_range(0..q)).collect(),
    }
}

/// A vector of `len` ring elements with coefficients uniform in `[0, q)`.
fn rand_mat(k: usize, l: usize, n: usize, q: i64) -> PolyMat {
    (0..k)
        .map(|_| (0..l).map(|_| rand_poly_mod_q(n, q)).collect())
        .collect()
}

/// A vector of ring elements with coefficients uniform in `[-eta, eta]`.
fn rand_eta_vec(len: usize, n: usize, eta: i64) -> PolyVec {
    (0..len)
        .map(|_| Poly {
            coeffs: (0..n)
                .map(|_| rand::thread_rng().gen_range(-eta..=eta))
                .collect(),
        })
        .collect()
}

/// A vector of ring elements with coefficients uniform in `[-gamma1, gamma1]`.
fn rand_gamma1_vec(len: usize, n: usize, gamma1: i64) -> PolyVec {
    (0..len)
        .map(|_| Poly {
            coeffs: (0..n)
                .map(|_| rand::thread_rng().gen_range(-gamma1..=gamma1))
                .collect(),
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Key types
// ---------------------------------------------------------------------------

/// Secret key for toy ML-DSA.
#[derive(Clone, Debug)]
pub struct MlDsaSecretKey {
    /// Short secret vector `s1 ∈ R_q^l` (coefficients in `[-eta, eta]`).
    pub s1: PolyVec,
    /// Short secret vector `s2 ∈ R_q^k`.
    pub s2: PolyVec,
    /// Low bits of `t`: `t = t1·2^d + t0`.
    pub t0: PolyVec,
    /// `tr = H(pk)`, bound into the message hash `μ = H(tr ‖ m)`.
    pub tr: [u8; 32],
}

/// Public key for toy ML-DSA.
#[derive(Clone, Debug)]
pub struct MlDsaPublicKey {
    /// The public matrix `A ∈ R_q^{k×l}`.
    pub a: PolyMat,
    /// High bits of `t = A·s1 + s2`.
    pub t1: PolyVec,
}

/// Signature for toy ML-DSA: the challenge seed, the masked response, and the
/// hint vector.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlDsaSignature {
    /// Challenge seed `c̃ = H(μ ‖ w1)`.
    pub c_tilde: [u8; 32],
    /// Response `z = y + c·s1` (dimension `l`).
    pub z: PolyVec,
    /// Hint vector (one bit per coefficient of `w`, dimension `k·n`).
    pub h: Vec<u8>,
}

/// Deterministic byte encoding of a public key, used for `tr = H(pk)`.
fn pk_to_bytes(pk: &MlDsaPublicKey) -> Vec<u8> {
    let mut out = Vec::new();
    for row in &pk.a {
        for p in row {
            for &c in &p.coeffs {
                out.extend_from_slice(&c.to_le_bytes());
            }
        }
    }
    for p in &pk.t1 {
        for &c in &p.coeffs {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    out
}

// ---------------------------------------------------------------------------
// The three algorithms: KeyGen, Sign, Verify
// ---------------------------------------------------------------------------

/// Generate a fresh ML-DSA key pair.
///
/// The secret is `(s1, s2)`; the public key is the matrix `A` and the high
/// bits `t1` of the noisy value `t = A·s1 + s2`.  Security relies on the
/// hardness of recovering the short `s1` from `(A, t)` — the Module-LWE
/// problem.  With toy parameters this is trivially breakable.
pub fn ml_dsa_keygen(params: &MlDsaParams) -> (MlDsaSecretKey, MlDsaPublicKey) {
    // generate a random matrix A, k * l. each item is a polynomial of degree n-1. module q.
    let a = rand_mat(params.k, params.l, params.n, params.q);
    // generate a random vector s1, length l. each item is a polynomial of degree n-1. module q.
    let s1 = rand_eta_vec(params.l, params.n, params.eta);
    // generate a random vector s2, length k. each item is a polynomial of degree n-1. module q.
    let s2 = rand_eta_vec(params.k, params.n, params.eta);

    // t = A·s1 + s2  (mod q), then split into high and low bits.
    let mut t = vec_add(&mat_vec_mul(&a, &s1, params.n, params.q), &s2, params.q);

    // split t into high and low bits. t1 is the high bits, t0 is the low bits.
    let (mut t1, mut t0) = (Vec::new(), Vec::new());
    for p in &mut t {
        let (mut p1, mut p0) = (Vec::new(), Vec::new());
        for &c in &p.coeffs {
            let (a1, a0) = power2round(c, params.d);
            p1.push(a1);
            p0.push(a0);
        }
        t1.push(Poly { coeffs: p1 });
        t0.push(Poly { coeffs: p0 });
    }

    let pk = MlDsaPublicKey { a, t1 };
    let tr = hash(&[&pk_to_bytes(&pk)]);
    let sk = MlDsaSecretKey { s1, s2, t0, tr };
    (sk, pk)
}

/// Sign a message, retrying (aborting) until a signature passes all the
/// rejection conditions.  The secret key leaks only through the short `z` and
/// the hint, which the bounds keep information-theoretically masked.
pub fn ml_dsa_sign(
    params: &MlDsaParams,
    pk: &MlDsaPublicKey,
    sk: &MlDsaSecretKey,
    message: &[u8],
) -> MlDsaSignature {
    let beta = params.beta();
    let mu = hash(&[&sk.tr, message]);

    loop {
        // Commitment: w = A·y with y uniform in [-gamma1, gamma1]^l.
        let y = rand_gamma1_vec(params.l, params.n, params.gamma1);
        let w = mat_vec_mul(&pk.a, &y, params.n, params.q);

        // Split w into high and low bits.
        let (w1, w0) = decompose_vec(&w, params.gamma2, params.q);

        // Fiat–Shamir: the challenge is derived from the high bits of the
        // commitment and the message.
        let c_tilde = hash(&[&mu, &vec_to_bytes(&w1)]);
        let c = sample_in_ball(&c_tilde, params.tau, params.n);

        // z = y + c·s1; reject if any coefficient is too close to the edge,
        // otherwise z is (almost) independent of s1.
        let z = vec_add(&y, &vec_mul_poly(&c, &sk.s1, params.n, params.q), params.q);
        if vec_norm_inf(&z, params.q) >= params.gamma1 - beta {
            continue;
        }

        // Keep the low bits from leaking s2: reject when w0 - c·s2 is large.
        let mut w0 = vec_sub(&w0, &vec_mul_poly(&c, &sk.s2, params.n, params.q), params.q);
        if vec_norm_inf(&w0, params.q) >= params.gamma2 - beta {
            continue;
        }

        // Keep c·t0 small so the hint can still reconcile w'.
        let ct0 = vec_mul_poly(&c, &sk.t0, params.n, params.q);
        if vec_norm_inf(&ct0, params.q) >= params.gamma2 {
            continue;
        }

        // Re-add the t0 term: now w0 = LowBits(w) - c·s2 + c·t0, the error
        // the verifier's w' carries.  The hint marks every coefficient whose
        // low bits crossed a rounding boundary.
        w0 = vec_add(&w0, &ct0, params.q);
        let h = make_hint_vec(&w0, &w1, params.gamma2, params.q);
        if h.iter().filter(|&&b| b != 0).count() > params.omega {
            continue;
        }

        return MlDsaSignature { c_tilde, z, h };
    }
}

/// Verify a signature.  Returns `true` if and only if the signature is valid
/// for `pk` and `message`.
pub fn ml_dsa_verify(
    params: &MlDsaParams,
    pk: &MlDsaPublicKey,
    message: &[u8],
    sig: &MlDsaSignature,
) -> bool {
    let beta = params.beta();

    // Recompute mu = H(tr || m) with tr = H(pk).
    let tr = hash(&[&pk_to_bytes(pk)]);
    let mu = hash(&[&tr, message]);

    // The verifier sees only the challenge seed and re-expands c.
    let c = sample_in_ball(&sig.c_tilde, params.tau, params.n);

    // z must be short.
    if vec_norm_inf(&sig.z, params.q) >= params.gamma1 - beta {
        return false;
    }

    // w' = A·z - c·t1·2^d  (mod q).
    let az = mat_vec_mul(&pk.a, &sig.z, params.n, params.q);
    let ct1 = vec_mul_poly(&c, &pk.t1, params.n, params.q);
    let ct1 = ct1
        .iter()
        .map(|p| poly_shiftl(p, params.d, params.q))
        .collect::<PolyVec>();
    let wprime = vec_sub(&az, &ct1, params.q);

    // Recover the signer's high bits w1 with the hint.
    let w1 = use_hint_vec(&sig.h, &wprime, params.gamma2, params.q);

    // The recomputed challenge must match the one in the signature.
    let c_tilde2 = hash(&[&mu, &vec_to_bytes(&w1)]);
    c_tilde2 == sig.c_tilde
}

// ---------------------------------------------------------------------------
// Comparison table
// ---------------------------------------------------------------------------

/// Print a comparison table between the toy and the real FIPS 204 parameter
/// sets.
pub fn compare_with_ml_dsa_standard(params: &MlDsaParams) {
    let real = [
        ("ML-DSA-44 ", 1312, 2420, "~128 bit"),
        ("ML-DSA-65 ", 1952, 3309, "~192 bit"),
        ("ML-DSA-87 ", 2592, 4627, "~256 bit"),
    ];

    let bytes_per_elem = ((params.q as f64).log2().ceil() / 8.0).ceil() as usize;
    let pk_size = (params.k * params.l + params.k) * params.n * bytes_per_elem;
    let sig_size = params.n * bytes_per_elem * (params.l + 1) + params.k * params.n + 32;

    println!();
    println!("=== ML-DSA Parameter & Size Comparison ===");
    println!();
    println!(
        "{:<13} | {:<3} | {:<6} | {:<9} | {:<9} | {:<9}",
        "Scheme", "n", "(k,l)", "PK size", "Sig size", "Security"
    );
    println!(
        "{:-<13}-+-{:-<3}-+-{:-<6}-+-{:-<9}-+-{:-<9}-+-{:-<9}",
        "", "", "", "", "", ""
    );
    println!(
        "{:<13} | {:<3} | {:<6} | {:<9} | {:<9} | {:<9}",
        "Toy ML-DSA",
        params.n,
        format!("({},{})", params.k, params.l),
        format!("{} B", pk_size),
        format!("{} B", sig_size),
        "NONE"
    );
    for (name, pk, sig, security) in &real {
        println!(
            "{:<13} | {:<3} | {:<6} | {:<9} | {:<9} | {:<9}",
            name,
            256,
            "(4,4)",
            format!("{} B", pk),
            format!("{} B", sig),
            security
        );
    }
    println!();
    println!("NOTE: Real ML-DSA uses R_q = Z_q[x]/(x^256+1) with q = 8380417 and an NTT.");
    println!(
        "      The toy uses R_q = Z_q[x]/(x^{}+1) with the same q and schoolbook",
        params.n
    );
    println!("      multiplication.");
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// The hint reconciliation must recover the signer's high bits for any
    /// value `w` and any error `e` within the scheme's error budget.  This is
    /// the mathematical heart of ML-DSA's correctness, verified by brute
    /// force.
    #[test]
    fn test_hint_round_trip_property() {
        let params = MlDsaParams::default();
        let (gamma2, q) = (params.gamma2, params.q);
        let error_bound = params.beta() + (params.tau as i64) * (1 << (params.d - 1));
        let mut rng = rand::thread_rng();

        // The rejection conditions guarantee the signing error stays well
        // below gamma2, so sample errors inside that guaranteed budget.
        assert!(error_bound < gamma2, "params must keep the error < gamma2");

        for _ in 0..20_000 {
            let w = rng.gen_range(0..q);
            let (w1, w0) = decompose(w, gamma2, q);

            // Error e = -c·s2 + c·t0 is at most `error_bound` in magnitude.
            let e = rng.gen_range(-error_bound..=error_bound);

            let hint = make_hint(w0 + e, w1, gamma2);
            let wprime = (w + e).rem_euclid(q);
            let recovered = use_hint(wprime, hint, gamma2, q);

            assert_eq!(recovered, w1, "reconciliation failed for w={w}, e={e}");
        }
    }

    /// `decompose` must satisfy `a ≡ a1·α + a0 (mod q)` with the remainder in
    /// range, for every representative including the wrap-around region.
    #[test]
    fn test_decompose_invariants() {
        let params = MlDsaParams::default();
        let (gamma2, q) = (params.gamma2, params.q);
        let alpha = params.alpha();
        let m = params.m();
        let mut rng = rand::thread_rng();

        let check = |a: i64, ctx: &str| {
            let (a1, a0) = decompose(a, gamma2, q);
            assert_eq!(
                (a1 * alpha + a0).rem_euclid(q),
                a,
                "bad decomposition: {ctx}"
            );
            assert!((0..=m - 1).contains(&a1), "a1 out of range for {ctx}");
            assert!(
                (-gamma2..=gamma2).contains(&a0),
                "a0 out of range for {ctx}"
            );
        };

        // Boundary values around the rounding threshold and the wrap-around.
        // `decompose` expects a standard representative in `[0, q)`; the
        // wrap-around values are reduced mod `q` first.
        for a in 0..(2 * alpha) {
            check(a, "low range");
            check(q - 1 - a, "high range");
            check((q - gamma2 + a) % q, "wrap boundary");
        }
        for _ in 0..10_000 {
            check(rng.gen_range(0..q), "random");
        }
    }

    /// Full sign/verify round-trip for a handful of messages.
    #[test]
    fn test_ml_dsa_roundtrip() {
        let params = MlDsaParams::default();
        let (sk, pk) = ml_dsa_keygen(&params);

        for msg in [
            &b"Hello, world!"[..],
            &b""[..],
            &b"A slightly longer post-quantum message"[..],
            &b"\x00\x01\x02\xff"[..],
        ] {
            let sig = ml_dsa_sign(&params, &pk, &sk, msg);
            assert!(
                ml_dsa_verify(&params, &pk, msg, &sig),
                "roundtrip failed for message {:?}",
                String::from_utf8_lossy(msg)
            );
        }
    }

    /// Many repeated round-trips to shake out any intermittent failure.
    #[test]
    fn test_ml_dsa_many_trials() {
        let params = MlDsaParams::default();
        for trial in 0..50 {
            let (sk, pk) = ml_dsa_keygen(&params);
            let msg = format!("message number {trial}");
            let sig = ml_dsa_sign(&params, &pk, &sk, msg.as_bytes());
            assert!(
                ml_dsa_verify(&params, &pk, msg.as_bytes(), &sig),
                "roundtrip failed on trial {trial}"
            );
        }
    }

    /// Signing is probabilistic: two signatures of the same message differ.
    #[test]
    fn test_ml_dsa_signature_probabilistic() {
        let params = MlDsaParams::default();
        let (sk, pk) = ml_dsa_keygen(&params);
        let sig1 = ml_dsa_sign(&params, &pk, &sk, b"same message");
        let sig2 = ml_dsa_sign(&params, &pk, &sk, b"same message");
        assert_ne!(sig1, sig2, "two signatures should differ");
    }

    /// A signature must not verify for a different message.
    #[test]
    fn test_ml_dsa_wrong_message_rejected() {
        let params = MlDsaParams::default();
        let (sk, pk) = ml_dsa_keygen(&params);
        let sig = ml_dsa_sign(&params, &pk, &sk, b"message A");
        assert!(
            !ml_dsa_verify(&params, &pk, b"message B", &sig),
            "signature accepted for a different message"
        );
    }

    /// A signature must not verify under a different public key.
    #[test]
    fn test_ml_dsa_wrong_key_rejected() {
        let params = MlDsaParams::default();
        let (sk, pk) = ml_dsa_keygen(&params);
        let (_sk2, pk2) = ml_dsa_keygen(&params);
        let sig = ml_dsa_sign(&params, &pk, &sk, b"test");
        assert!(
            !ml_dsa_verify(&params, &pk2, b"test", &sig),
            "signature accepted under a wrong public key"
        );
    }

    /// Flipping a bit of the response `z`, the challenge, or the hint must
    /// invalidate the signature.
    #[test]
    fn test_ml_dsa_tampered_signature_rejected() {
        let params = MlDsaParams::default();
        let (sk, pk) = ml_dsa_keygen(&params);
        let sig = ml_dsa_sign(&params, &pk, &sk, b"tamper test");
        assert!(ml_dsa_verify(&params, &pk, b"tamper test", &sig));

        // Tamper with a coefficient of z.
        let mut bad = sig.clone();
        let last = bad.z.last_mut().unwrap();
        last.coeffs[0] = (last.coeffs[0] + 1).rem_euclid(params.q);
        assert!(
            !ml_dsa_verify(&params, &pk, b"tamper test", &bad),
            "tampered z accepted"
        );

        // Tamper with the challenge seed.
        bad = sig.clone();
        bad.c_tilde[0] ^= 0x01;
        assert!(
            !ml_dsa_verify(&params, &pk, b"tamper test", &bad),
            "tampered challenge accepted"
        );

        // Flip one hint bit.
        bad = sig.clone();
        bad.h[0] ^= 1;
        assert!(
            !ml_dsa_verify(&params, &pk, b"tamper test", &bad),
            "tampered hint accepted"
        );
    }

    /// The comparison table should print without panicking.
    #[test]
    fn test_ml_dsa_comparison_runs() {
        compare_with_ml_dsa_standard(&MlDsaParams::default());
    }
}

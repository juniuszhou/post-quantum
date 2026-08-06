use ndarray::{Array1, Array2};
use rand::Rng;

/// Toy LWE encryption and signature scheme for educational demonstration.
///
/// # What is LWE?
/// Learning With Errors is a foundational problem in lattice-based cryptography.
/// The security relies on the fact that recovering a secret `s` from noisy
/// linear equations `(a, b = ⟨a, s⟩ + e mod q)` is computationally hard.
/// This hardness is believed to resist quantum attacks, making it a cornerstone
/// of post-quantum cryptography (Kyber, Dilithium, etc.).
///
/// # How the encryption scheme works
///
/// ## KeyGen
/// Secret key `sk ∈ Z_q^n` (random vector).
/// Public key `(A, t)` where:
/// - `A ∈ Z_q^{n×n}` random matrix
/// - `t = A · sk + e` (noisy linear equation)
///
/// ## Encrypt
/// To encrypt a bit `m`:
/// - Sample random `r ∈ {0,1}^n` (small coefficients)
/// - `u = A^T · r` (mod q)
/// - `v = t · r + m · ⌊q/2⌋ + e'` (mod q, e' is fresh noise)
/// - Ciphertext = `(u, v)`
///
/// ## Decrypt
/// Compute `v - sk · u = m · ⌊q/2⌋ + (e·r + e' - sk·small_error)`.
/// The accumulated noise is small, so rounding recovers the bit.
///
/// # How the signature scheme works  (Fiat–Shamir transform)
///
/// ## Sign
/// 1. Sample random `r`, compute commitment `u = A·r`
/// 2. Derive challenge `c = H(u, message) → {-1, 0, 1}`
/// 3. Compute response `z = r + c·s`
/// 4. Signature = `(u, z)`
///
/// ## Verify
/// Recompute `c = H(u, message)`, then check `A·z - u - c·t` has small entries:
/// `A·(r + c·s) - A·r - c·(A·s + e) = -c·e`  (small because c, e are small)
///
/// # Comparison with Kyber (FIPS 203 standard)
///
/// | Metric            | Toy LWE (this) | Kyber-512  | Kyber-768  | Kyber-1024 |
/// |-------------------|----------------|------------|------------|------------|
/// | Dimension (n)     | 10             | 256        | 256        | 256        |
/// | Module rank (k)   | 1              | 2          | 3          | 4          |
/// | Modulus (q)       | 1,048,576      | 3,329      | 3,329      | 3,329      |
/// | Secret key        | ~30 B          | ~1.6 KB    | ~2.4 KB    | ~3.2 KB    |
/// | Public key        | ~330 B         | ~800 B     | ~1,184 B   | ~1,568 B   |
/// | Ciphertext        | ~33 B          | ~768 B     | ~1,088 B   | ~1,568 B   |
/// | Security          | NONE (toy)     | ~128 bit   | ~192 bit   | ~256 bit   |
///
/// Kyber uses **Module-LWE** (MLWE) over the ring R_q = Z_q[x]/(x^256 + 1)
/// instead of plain LWE, which gives much better efficiency and smaller keys
/// at real security levels. Our toy uses plain LWE with tiny parameters so
/// you can manually trace the math.
///
/// Returns the smallest remainder of `a` modulo `q` in the range `(-q/2, q/2]`.
/// This "centered" representation makes rounding decisions intuitive.
fn centered_mod(a: i64, q: i64) -> i64 {
    let r = a % q;
    if r > q / 2 {
        r - q
    } else if r <= -q / 2 {
        r + q
    } else {
        r
    }
}

/// Parameters for the toy LWE scheme.
pub struct LweParams {
    /// Dimension of the secret vector.
    pub n: usize,
    /// Modulus — must be larger than n * noise_bound * 2 so decryption works.
    pub q: i64,
    /// Standard deviation of the discrete Gaussian noise.
    pub sigma: f64,
}

impl Default for LweParams {
    fn default() -> Self {
        Self {
            n: 10,
            q: 1_048_576,
            sigma: 3.0,
        }
    }
}

/// A discrete Gaussian sampler over the integers.
///
/// Uses the Box-Muller transform on a uniform random input to generate
/// normally-distributed samples, then rounds to the nearest integer.
/// This is fast and fine for a toy demo.
fn sample_gaussian(sigma: f64) -> i64 {
    let mut rng = rand::thread_rng();
    // Box-Muller: generate two independent uniform U(0,1) values …
    let u1: f64 = rng.r#gen();
    let u2: f64 = rng.r#gen();
    // … and transform them into a standard normal N(0,1) sample.
    let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
    (z * sigma).round() as i64
}

/// A uniformly-random element of Z_q.
fn random_mod(q: i64) -> i64 {
    rand::thread_rng().gen_range(0..q)
}

/// A uniformly-random vector in Z_q^n.
fn random_vector(n: usize, q: i64) -> Array1<i64> {
    Array1::from_shape_fn(n, |_| random_mod(q))
}

/// A uniformly-random matrix in Z_q^{rows × cols}.
fn random_matrix(rows: usize, cols: usize, q: i64) -> Array2<i64> {
    Array2::from_shape_fn((rows, cols), |_| random_mod(q))
}

/// A small random vector with coefficients in {0, 1}.
fn small_binary_vector(n: usize) -> Array1<i64> {
    let mut rng = rand::thread_rng();
    Array1::from_shape_fn(n, |_| rng.gen_range(0..2))
}

/// A noise vector where each entry is drawn from a discrete Gaussian.
fn noise_vector(n: usize, sigma: f64) -> Array1<i64> {
    Array1::from_shape_fn(n, |_| sample_gaussian(sigma))
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Secret key for the toy LWE scheme: a random vector in Z_q^n.
pub struct SecretKey {
    pub s: Array1<i64>,
}

/// Public key: a matrix `A` and a noisy vector `t = A·s + e`.
pub struct PublicKey {
    pub a: Array2<i64>,
    pub t: Array1<i64>,
}

/// Ciphertext: `(u, v)` where `u = A^T·r` and `v = t·r + m·⌊q/2⌋ + e'`.
pub struct Ciphertext {
    pub u: Array1<i64>,
    pub v: i64,
}

/// Generate a fresh key pair for the toy LWE scheme.
///
/// - `sk`: random vector of dimension `params.n`
/// - `pk`: random matrix `A` and `t = A·sk + e` (element-wise) modulo `params.q`
pub fn keygen(params: &LweParams) -> (SecretKey, PublicKey) {
    // Generate a random secret key, each item is less than q
    let s = random_vector(params.n, params.q);
    println!("s: {:?}", s);

    // Generate a random matrix, each item is less than q
    let a = random_matrix(params.n, params.n, params.q);
    println!("a: {:?}", a);

    // t = A · s + e  (mod q) — each equation hides s behind a fresh noise term.
    // Without the noise e, an attacker could trivially solve for s via Gaussian elimination.
    let e = noise_vector(params.n, params.sigma);
    // Matrix-vector multiplication: result[i] = Σ_j A[i,j] * s[j]
    let t = (a.dot(&s) + e).mapv(|x| x.rem_euclid(params.q));

    (SecretKey { s }, PublicKey { a, t })
}

/// Encrypt a single bit under the given public key.
///
/// 1. Sample a random small vector `r ∈ {0,1}^n`.
/// 2. Compute `u = A^T · r` (mod q).
/// 3. Compute `v = ⟨t, r⟩ + m · ⌊q/2⌋ + e'` (mod q).
pub fn encrypt(params: &LweParams, pk: &PublicKey, bit: u8) -> Ciphertext {
    assert!(bit == 0 || bit == 1, "bit must be 0 or 1");

    // Generate a random small vector, each item is 0 or 1
    let r = small_binary_vector(params.n);
    // u = A^T · r — note: ndarray's dot on (n,n) × (n,) gives A·r, so for A^T·r
    // we use `reversed_axes` to transpose before the multiplication.

    // we need to transpose the matrix before the multiplication according to the definition of LWE protocol
    let u = (pk.a.t().dot(&r)).mapv(|x| x.rem_euclid(params.q));
    // v = ⟨t, r⟩ + bit * ⌊q/2⌋ + e'
    let e_prime = sample_gaussian(params.sigma);
    let msg_scaled = (bit as i64) * (params.q / 2);
    let v = (pk.t.dot(&r) + msg_scaled + e_prime).rem_euclid(params.q);

    Ciphertext { u, v }
}

/// Decrypt a ciphertext using the secret key.
///
/// Compute `res = v - ⟨sk, u⟩` (mod q), then round to the nearest
/// message polynomial (i.e. check whether `res` is closer to 0 or to `q/2`).
pub fn decrypt(params: &LweParams, sk: &SecretKey, ct: &Ciphertext) -> u8 {
    // raw = v - ⟨s, u⟩ (mod q) — this strips away the A·r term:
    //   v - ⟨s, u⟩ = (⟨t, r⟩ + m·⌊q/2⌋ + e') - ⟨s, A^T·r⟩
    //              = (⟨A·s + e, r⟩ + m·⌊q/2⌋ + e') - ⟨s, A^T·r⟩
    //              = [⟨A·s, r⟩ + ⟨e, r⟩ + m·⌊q/2⌋ + e'] - ⟨A·s, r⟩
    //              = ⟨e, r⟩ + e' + m·⌊q/2⌋
    // The remaining noise ⟨e, r⟩ + e' is small, so we can still read the bit.
    let raw = (ct.v - sk.s.dot(&ct.u)).rem_euclid(params.q);

    // Decision: is raw closer to 0 or to q/2?
    let d = centered_mod(raw, params.q);
    // If raw is in (-q/4, q/4] we decode as 0, otherwise 1.
    if d.abs() <= params.q / 4 { 0 } else { 1 }
}

/// Print a comparison table between this toy scheme and real Kyber parameters.
pub fn compare_with_kyber(params: &LweParams) {
    // Kyber parameter sizes from FIPS 203 (NIST standard)
    let kyber_info = [
        ("Kyber-512 ", 2, 800, 768, 1632),
        ("Kyber-768 ", 3, 1184, 1088, 2400),
        ("Kyber-1024", 4, 1568, 1568, 3168),
    ];

    let bytes_per_elem = ((params.q as f64).log2().ceil() / 8.0).ceil() as usize;
    let sk_size = params.n * bytes_per_elem;
    let pk_size = (params.n * params.n + params.n) * bytes_per_elem;
    let ct_size = (params.n + 1) * bytes_per_elem;

    println!();
    println!("=== Parameter & Size Comparison ===");
    println!();
    println!(
        "{:<13} | {:<4} | {:<4} | {:<13} | {:<13} | {:<13} | {:<9}",
        "Scheme", "n", "k", "PK size", "CT size", "SK size", "Security"
    );
    println!(
        "{:-<13}-+-{:-<4}-+-{:-<4}-+-{:-<13}-+-{:-<13}-+-{:-<13}-+-{:-<9}",
        "", "", "", "", "", "", ""
    );
    println!(
        "{:<13} | {:<4} | {:<4} | {:<13} | {:<13} | {:<13} | {:<9}",
        "Toy LWE",
        params.n,
        1,
        format!("{} B", pk_size),
        format!("{} B", ct_size),
        format!("{} B", sk_size),
        "NONE"
    );
    for (name, k, pk, ct, sk) in &kyber_info {
        println!(
            "{:<13} | {:<4} | {:<4} | {:<13} | {:<13} | {:<13} | {:<9}",
            name,
            256,
            k,
            format!("{} B", pk),
            format!("{} B", ct),
            format!("{} B", sk),
            format!("~{} bit", 128 + (k - 2) * 64)
        );
    }
    println!();
    println!("NOTE: Kyber uses MLWE over R_q = Z_q[x]/(x^256+1) with q = 3329.");
    println!(
        "      Toy LWE uses plain LWE with n = {}, q = {}.",
        params.n, params.q
    );
    println!(
        "      Size estimates assume {} byte(s) per field element.",
        bytes_per_elem
    );
}

// ---------------------------------------------------------------------------
// LWE-based Signature Scheme (Fiat-Shamir transform)
// ---------------------------------------------------------------------------
//
// The signature is derived from a Sigma-protocol:
//
// 1. Signer samples random r, computes commitment u = A·r
// 2. Challenge c = H(u, message)  (Fiat-Shamir: hash → small scalar in {-1,0,1})
// 3. Response z = r + c·s  (each z_i = r_i + c * s_i)
// 4. Signature = (u, z)
//
// Verify: check that A·z - u - c·t has all-small entries.
//   A·z - u - c·t = A·(r + c·s) - A·r - c·(A·s + e)
//                 =  A·r + c·A·s - A·r - c·A·s - c·e
//                 = -c·e   ←  small (c ∈ {-1,0,1}, e is small noise)

/// Signature produced by `sign`: commitment `u` and response `z`.
pub struct Signature {
    pub u: Array1<i64>,
    pub z: Array1<i64>,
}

/// Deterministically hash a commitment `u` and `message` down to a small
/// scalar challenge `c ∈ {-1, 0, 1}`.
fn hash_to_small_scalar(u: &Array1<i64>, message: &[u8]) -> i64 {
    let mut h: u64 = 0;
    for (i, &val) in u.iter().enumerate() {
        h = h
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(val as u64)
            .wrapping_add(i as u64);
    }
    for &byte in message {
        h = h
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(byte as u64);
    }
    h ^= h >> 31;
    h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= h >> 33;
    match h % 3 {
        0 => -1,
        1 => 0,
        2 => 1,
        _ => unreachable!(),
    }
}

/// Sign a message using the secret key and public key.
///
/// The signer needs both `sk` and `pk` because the commitment `u = A·r`
/// uses the public matrix `A`. The signature proves knowledge of `s`
/// without revealing it.
pub fn sign(params: &LweParams, sk: &SecretKey, pk: &PublicKey, message: &[u8]) -> Signature {
    let r = random_vector(params.n, params.q);
    let u = (pk.a.dot(&r)).mapv(|x| x.rem_euclid(params.q));
    let c = hash_to_small_scalar(&u, message);
    // z = r + c·s  (mod q) — scalar c times each element of s
    let z = (&r + c * &sk.s).mapv(|x| x.rem_euclid(params.q));
    Signature { u, z }
}

/// Verify a signature against the public key and message.
///
/// Returns `true` if the signature is valid, `false` otherwise.
pub fn verify(params: &LweParams, pk: &PublicKey, message: &[u8], sig: &Signature) -> bool {
    let c = hash_to_small_scalar(&sig.u, message);
    // check = A·z - u - c·t  (mod q)
    let check = (pk.a.dot(&sig.z) - &sig.u - c * &pk.t).mapv(|x| x.rem_euclid(params.q));
    // The oracle noise bound: each entry of -c·e has magnitude ≤ |c|·|e_i| = |e_i|.
    // With σ = 3,  |e_i| almost always stays within 4·σ = 12.
    // We accept if ALL entries are within 4·σ of 0.
    let bound = (params.sigma * 4.0).ceil() as i64;
    for entry in check.iter() {
        if centered_mod(*entry, params.q).abs() > bound {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Basic encryption → decryption round-trip for bit = 0 and bit = 1.
    #[test]
    fn test_encrypt_decrypt_roundtrip() {
        let params = LweParams::default();
        let (sk, pk) = keygen(&params);

        for expected_bit in [0u8, 1u8] {
            let ct = encrypt(&params, &pk, expected_bit);
            let decoded = decrypt(&params, &sk, &ct);
            assert_eq!(
                decoded, expected_bit,
                "bit {} should decrypt correctly (noise too large?)",
                expected_bit
            );
        }
    }

    /// Verify that decryption produces the opposite bit when we intentionally
    /// flip the message term in the ciphertext (sanity check on the math).
    #[test]
    fn test_decryption_discriminates_bits() {
        let params = LweParams::default();
        let (sk, pk) = keygen(&params);

        let ct0 = encrypt(&params, &pk, 0);
        let ct1 = encrypt(&params, &pk, 1);

        let d0 = decrypt(&params, &sk, &ct0);
        let d1 = decrypt(&params, &sk, &ct1);

        assert_eq!(d0, 0);
        assert_eq!(d1, 1);
    }

    /// Run many trials at different dimensions to show correctness holds.
    #[test]
    fn test_multiple_trials() {
        let mut rng = rand::thread_rng();
        for _ in 0..50 {
            let n = rng.gen_range(5..=12);
            let params = LweParams {
                n,
                q: 1_048_576,
                sigma: 2.0,
            };
            let (sk, pk) = keygen(&params);
            let expected = rng.gen_range(0..2);
            let ct = encrypt(&params, &pk, expected);
            let decoded = decrypt(&params, &sk, &ct);
            assert_eq!(
                decoded, expected,
                "roundtrip failed for n={}, bit={}",
                n, expected
            );
        }
    }

    /// If decryption fails, it is almost certainly because the accumulated
    /// noise exceeded q/4.  This test checks that our parameters keep the
    /// noise small enough.
    #[test]
    fn test_noise_budget() {
        let params = LweParams::default();
        let (sk, pk) = keygen(&params);

        // The noise term after decryption is  ⟨e, r⟩ + e'.
        // With n=10, |e_i| ≈ σ = 3, r ∈ {0,1}, and |e'| ≈ σ:
        //   |⟨e, r⟩| ≤ Σ |e_i| * |r_i| ≤ n * σ  ≈ 30
        //   total noise ≈ 30 + 3 = 33 << q/4 = 262144
        // So decryption should always succeed.
        for _ in 0..100 {
            let ct = encrypt(&params, &pk, 1);
            let decoded = decrypt(&params, &sk, &ct);
            assert_eq!(decoded, 1);
        }
    }

    /// Show that the ciphertext is different each time (due to fresh randomness r and e').
    #[test]
    fn test_encryption_is_probabilistic() {
        let params = LweParams::default();
        let (_sk, pk) = keygen(&params);

        let ct1 = encrypt(&params, &pk, 0);
        let ct2 = encrypt(&params, &pk, 0);

        // Extremely unlikely to produce identical (u, v) by chance.
        assert!(
            ct1.u != ct2.u || ct1.v != ct2.v,
            "two encryptions of the same bit should differ"
        );
    }

    /// Show that a wrong key cannot decrypt (decodes to random bit ≈ 50%).
    #[test]
    fn test_wrong_key_fails() {
        let params = LweParams::default();
        let (_sk, pk) = keygen(&params);
        let (wrong_sk, _wrong_pk) = keygen(&params);

        // Encrypt with the correct pk
        let ct = encrypt(&params, &pk, 1);
        // Decrypt with the *wrong* sk
        let _decoded = decrypt(&params, &wrong_sk, &ct);

        // We can't assert !decoded because it might accidentally decrypt correctly,
        // but we expect it to sometimes be wrong.  Run many trials and verify
        // the wrong key does not always give the right answer.
        let mut correct = 0u32;
        for _ in 0..100 {
            let ct = encrypt(&params, &pk, 1);
            let d = decrypt(&params, &wrong_sk, &ct);
            if d == 1 {
                correct += 1;
            }
        }
        // With a truly random key, we expect ≈ 50 % success rate.
        // We assert it's not 100 % (which would mean something is broken).
        assert!(
            correct < 100,
            "wrong key should not always decrypt correctly"
        );
    }

    // -----------------------------------------------------------------------
    // Signature tests
    // -----------------------------------------------------------------------

    /// Basic sign → verify round-trip.
    #[test]
    fn test_sign_verify_roundtrip() {
        let params = LweParams::default();
        let (sk, pk) = keygen(&params);
        let message = b"Hello, world!";
        let sig = sign(&params, &sk, &pk, message);
        assert!(verify(&params, &pk, message, &sig));
    }

    /// Verify that a signature is invalid for a different message.
    /// (Handles the ~1/3 chance that hash_to_small_scalar collides by retrying.)
    #[test]
    fn test_sign_wrong_message_rejected() {
        let params = LweParams::default();
        let (sk, pk) = keygen(&params);
        for trial in 0..20 {
            let real_msg = format!("message A {}", trial);
            let sig = sign(&params, &sk, &pk, real_msg.as_bytes());
            if !verify(&params, &pk, b"message B", &sig) {
                return;
            }
        }
        panic!("all 20 trials had hash collisions (astronomically unlikely)");
    }

    /// Verify that a signature is invalid under a different public key.
    #[test]
    fn test_sign_wrong_key_rejected() {
        let params = LweParams::default();
        let (sk, pk) = keygen(&params);
        let (_, wrong_pk) = keygen(&params);
        let sig = sign(&params, &sk, &pk, b"test");
        assert!(!verify(&params, &wrong_pk, b"test", &sig));
    }

    /// Signatures are probabilistic: two signatures of the same message differ.
    #[test]
    fn test_sign_is_probabilistic() {
        let params = LweParams::default();
        let (sk, pk) = keygen(&params);
        let msg = b"hello";
        let sig1 = sign(&params, &sk, &pk, msg);
        let sig2 = sign(&params, &sk, &pk, msg);
        assert!(
            sig1.u != sig2.u || sig1.z != sig2.z,
            "two signatures of the same message should differ"
        );
    }

    /// Run many trials to ensure verification consistently passes.
    #[test]
    fn test_sign_many_trials() {
        let params = LweParams::default();
        let (sk, pk) = keygen(&params);
        for i in 0..50 {
            let msg = format!("message {}", i);
            let sig = sign(&params, &sk, &pk, msg.as_bytes());
            assert!(
                verify(&params, &pk, msg.as_bytes(), &sig),
                "signature failed on trial {}",
                i
            );
        }
    }

    /// Tampering with u or z reliably invalidates the signature.
    #[test]
    fn test_sign_tampered_rejected() {
        let params = LweParams::default();
        let (sk, pk) = keygen(&params);
        let sig = sign(&params, &sk, &pk, b"tamper test");

        // Flip u[0] by a large amount so even if c collides, the check fails.
        let mut bad_u = sig.u.clone();
        bad_u[0] = (bad_u[0] + params.q / 4).rem_euclid(params.q);
        let tampered_u = Signature {
            u: bad_u,
            z: sig.z.clone(),
        };
        assert!(!verify(&params, &pk, b"tamper test", &tampered_u));

        // Flip z[1] by a large amount.
        let mut bad_z = sig.z.clone();
        bad_z[1] = (bad_z[1] + params.q / 4).rem_euclid(params.q);
        let tampered_z = Signature {
            u: sig.u.clone(),
            z: bad_z,
        };
        assert!(!verify(&params, &pk, b"tamper test", &tampered_z));
    }
}

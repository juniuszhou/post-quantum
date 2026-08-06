use ndarray::{Array1, Array2};
use rand::Rng;

/// Toy ML-KEM (Module Learning With Errors Key Encapsulation Mechanism)
///
/// # What is ML-KEM?
///
/// ML-KEM (Module Learning With Errors Key Encapsulation Mechanism), formerly
/// known as CRYSTALS-Kyber, is a post-quantum KEM standardized in FIPS 203.
/// It is based on the hardness of the Module-LWE (MLWE) problem.
///
/// A KEM provides three algorithms:
///   - KeyGen:  produces a public/secret key pair
///   - Encaps:  takes a public key, outputs a ciphertext and a shared secret
///   - Decaps:  takes the ciphertext and secret key, recovers the shared secret
///
/// This toy implementation uses plain LWE (not module-LWE) with tiny parameters
/// for educational purposes. Real ML-KEM uses ring-LWE over
/// R_q = Z_q[x]/(x^256 + 1) with q = 3329 and varying dimensions.
///
/// # Comparison with real Kyber/ML-KEM
///
/// | Metric            | Toy ML-KEM (this) | ML-KEM-512 | ML-KEM-768 | ML-KEM-1024 |
/// |-------------------|-------------------|------------|------------|-------------|
/// | Dimension (n)     | 4                 | 2          | 3          | 4           |
/// | Module rank (k)   | 1                 | 2          | 3          | 4           |
/// | Modulus (q)       | 3329              | 3329       | 3329       | 3329        |
/// | Security level    | NONE (toy)        | ~128 bit   | ~192 bit   | ~256 bit    |
/// | PK size           | ~60 B             | 800 B      | 1184 B     | 1568 B      |
/// | Ciphertext size   | ~24 B             | 768 B      | 1088 B     | 1568 B      |
/// | Shared secret     | 1 byte            | 32 bytes   | 32 bytes   | 32 bytes    |
///
/// Real ML-KEM uses polynomial compression, deterministic sampling from
/// seeds, and a Fujisaki-Okamoto (FO) transform for chosen-ciphertext
/// security (IND-CCA2). This toy skips those for clarity.
///
/// # How encryption/key encapsulation works
///
/// ## KeyGen
/// - Secret key `sk = (s1, s2)` where s1, s2 ∈ Z_q^n (random vectors)
/// - Public key: generate random matrix A ∈ Z_q^{k×n}, compute
///   `t = A·s1 + e` (mod q) where e is small noise
/// - pk = (A, t)
///
/// ## Encaps (generate shared secret + ciphertext)
/// - Sample a random bit `m ∈ {0, 1}` (this IS the shared secret)
/// - Sample random small vectors `r`, `e1`, `e2`
/// - Ciphertext components:
///   - u = A^T·r + e1          (mod q)   — hides the randomness
///   - v = t^T·r + e2 + ⌊q/2⌋·m  (mod q)  — encodes the bit
/// - Shared secret is the bit m
///
/// ## Decaps (recover shared secret)
/// - Compute `v - s1^T·u = ⌊q/2⌋·m + noise`
/// - Round to recover m (0 if closer to 0, 1 if closer to q/2)

// ---------------------------------------------------------------------------
// Parameter sets
// ---------------------------------------------------------------------------

/// Parameters for the toy ML-KEM scheme.
///
/// `n` is the dimension of vectors.
/// `q` is the modulus.  Must be odd so that `⌊q/2⌋` is well-defined.
/// `sigma` controls the Gaussian noise scale.
#[derive(Clone, Debug)]
pub struct MlKemParams {
    /// Dimension of vectors (secret, noise, randomness).
    pub n: usize,
    /// Modulus.  Should be odd for clean bit encoding.
    pub q: i64,
    /// Standard deviation of the discrete Gaussian noise.
    pub sigma: f64,
}

impl Default for MlKemParams {
    fn default() -> Self {
        Self {
            n: 4,
            q: 3329,
            sigma: 1.5,
        }
    }
}

// ---------------------------------------------------------------------------
// Helper utilities
// ---------------------------------------------------------------------------

/// Sample from a discrete Gaussian N(0, σ²), rounded to the nearest integer.
fn sample_gaussian(sigma: f64) -> i64 {
    let mut rng = rand::thread_rng();
    let u1: f64 = rng.r#gen();
    let u2: f64 = rng.r#gen();
    let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
    (z * sigma).round() as i64
}

/// Return a uniformly random element of Z_q.
fn rand_mod(q: i64) -> i64 {
    rand::thread_rng().gen_range(0..q)
}

/// Return a uniformly random matrix in Z_q^{rows × cols}.
fn rand_matrix(rows: usize, cols: usize, q: i64) -> Array2<i64> {
    Array2::from_shape_fn((rows, cols), |_| rand_mod(q))
}

/// Return a small random vector with entries in {-1, 0, 1}.
fn small_vector(n: usize) -> Array1<i64> {
    let mut rng = rand::thread_rng();
    Array1::from_shape_fn(n, |_| match rng.gen_range(0..3) {
        0 => -1,
        1 => 0,
        _ => 1,
    })
}

/// Return a noise vector with Gaussian-distributed entries.
fn noise_vector(n: usize, sigma: f64) -> Array1<i64> {
    Array1::from_shape_fn(n, |_| sample_gaussian(sigma))
}

/// Centered modulo: return x mod q in the range (-q/2, q/2].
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

// ---------------------------------------------------------------------------
// Key types
// ---------------------------------------------------------------------------

/// Secret key for toy ML-KEM: two small vectors (s1, s2) with entries in {-1, 0, 1}.
/// The secret must be short so that decryption noise stays within the decoding radius.
#[derive(Clone, Debug)]
pub struct MlKemSecretKey {
    /// First secret vector used to compute the public key.
    pub s1: Array1<i64>,
    /// Second secret vector (auxiliary, not used in this toy decapsulation).
    pub s2: Array1<i64>,
}

/// Public key for toy ML-KEM: a random matrix A and a noisy vector t = A·s1 + e.
#[derive(Clone, Debug)]
pub struct MlKemPublicKey {
    /// Public random matrix A ∈ Z_q^{n×n}.
    pub a: Array2<i64>,
    /// Noisy vector t = A·s1 + e (mod q).
    pub t: Array1<i64>,
}

/// Ciphertext for toy ML-KEM: (u, v) where u hides randomness and v encodes the bit.
#[derive(Clone, Debug)]
pub struct MlKemCiphertext {
    /// u = A^T·r + e1 (mod q), an n-vector.
    pub u: Array1<i64>,
    /// v = t^T·r + e2 + ⌊q/2⌋·m (mod q), a scalar encoding the message bit.
    pub v: i64,
}

/// Shared secret: a single byte (0 or 1) produced during encapsulation
/// and recovered during decapsulation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedSecret(pub u8);

// ---------------------------------------------------------------------------
// KEM algorithms
// ---------------------------------------------------------------------------

/// Generate a fresh ML-KEM key pair.
///
/// 1. Sample two random secret vectors `s1`, `s2` in Z_q^n.
/// 2. Sample a random matrix `A` in Z_q^{n×n}.
/// 3. Sample noise `e` and compute the public vector `t = A·s1 + e` (mod q).
///
/// The secret key is `(s1, s2)` and the public key is `(A, t)`.
/// Security relies on the hardness of recovering `s1` from `(A, t)` — the
/// Module-LWE problem.  With toy parameters this is trivially breakable;
/// real ML-KEM uses n=256 and a ring structure for practical security.
pub fn ml_kem_keygen(params: &MlKemParams) -> (MlKemSecretKey, MlKemPublicKey) {
    // Sample two independent SMALL secret vectors with entries in {-1, 0, 1}.
    // The secret must be small so that the noise term s1^T·e1 stays bounded.
    // In real ML-KEM the secret is drawn from a discrete Gaussian with small σ.
    let s1 = small_vector(params.n);
    let s2 = small_vector(params.n);

    // Sample a public random matrix A.
    let a = rand_matrix(params.n, params.n, params.q);

    // Compute the public vector t = A·s1 + e (mod q).
    // The noise e makes it hard to recover s1 from (A, t).
    let e = noise_vector(params.n, params.sigma);
    let t = (a.dot(&s1) + e).mapv(|x| x.rem_euclid(params.q));

    let sk = MlKemSecretKey { s1, s2 };
    let pk = MlKemPublicKey { a, t };
    (sk, pk)
}

/// Encapsulate: generate a shared secret (a single random bit) and its ciphertext.
///
/// 1. Pick a random bit `m ∈ {0, 1}` — this is the shared secret.
/// 2. Sample random small vectors `r`, `e1`, and noise `e2`.
/// 3. Compute `u = A^T·r + e1` (mod q).
/// 4. Compute `v = t^T·r + e2 + ⌊q/2⌋·m` (mod q).
///
/// The ciphertext `(u, v)` can be sent over an insecure channel.
/// The shared secret is the random bit `m`.
pub fn ml_kem_encaps(
    params: &MlKemParams,
    pk: &MlKemPublicKey,
) -> (MlKemCiphertext, SharedSecret) {
    // The shared secret is a single random bit.
    let m_bit: u8 = rand::thread_rng().gen_range(0..2);

    // Sample randomness and noise vectors.
    let r = small_vector(params.n);
    let e1 = noise_vector(params.n, params.sigma);
    let e2 = sample_gaussian(params.sigma);

    // u = A^T·r + e1  (mod q).
    // Transposing A is the standard LWE convention for the challenge vector.
    let u = (pk.a.t().dot(&r) + &e1).mapv(|x| x.rem_euclid(params.q));

    // v = t^T·r + e2 + ⌊q/2⌋·m  (mod q).
    // Encoding the bit as 0 or ⌊q/2⌋ lets the decryptor distinguish them
    // by checking whether the result is closer to 0 or to q/2.
    let msg_scaled = (m_bit as i64) * (params.q / 2);
    let v = (pk.t.dot(&r) + msg_scaled + e2).rem_euclid(params.q);

    let ciphertext = MlKemCiphertext { u, v };
    let shared_secret = SharedSecret(m_bit);
    (ciphertext, shared_secret)
}

/// Decapsulate: recover the shared secret bit from the ciphertext and secret key.
///
/// 1. Compute `raw = v - s1^T·u` (mod q).
///    Expanding:
///      v - s1^T·u = (t^T·r + e2 + ⌊q/2⌋·m) - s1^T·(A^T·r + e1)
///                 = ((A·s1 + e)^T·r + e2 + ⌊q/2⌋·m) - s1^T·A^T·r - s1^T·e1
///                 = s1^T·A^T·r + e^T·r + e2 + ⌊q/2⌋·m - s1^T·A^T·r - s1^T·e1
///                 = e^T·r + e2 - s1^T·e1 + ⌊q/2⌋·m
///
///    The noise term `e^T·r + e2 - s1^T·e1` is small (bounded by roughly n·σ),
///    so `raw` is close to either 0 (if m=0) or ⌊q/2⌋ (if m=1).
///
/// 2. Use centered modulo to get `d ∈ (-q/2, q/2]`, then:
///    - If |d| ≤ q/4, decode as bit 0.
///    - Otherwise, decode as bit 1.
pub fn ml_kem_decaps(
    params: &MlKemParams,
    sk: &MlKemSecretKey,
    ct: &MlKemCiphertext,
) -> SharedSecret {
    // Compute v - s1^T·u (mod q), which isolates the encoded message bit
    // buried under a small amount of noise.
    let raw = (ct.v - sk.s1.dot(&ct.u)).rem_euclid(params.q);

    // Center the result into (-q/2, q/2] for intuitive rounding.
    let d = centered_mod(raw, params.q);

    // Decision: is d closer to 0 or to q/2 (i.e. -q/2)?
    // Threshold is q/4: within [-q/4, q/4] → bit 0, otherwise → bit 1.
    let m_bit = if d.abs() <= params.q / 4 { 0u8 } else { 1u8 };

    SharedSecret(m_bit)
}

/// Print a comparison table between toy ML-KEM and real FIPS 203 parameter sets.
pub fn compare_with_ml_kem_standard(params: &MlKemParams) {
    // Real ML-KEM parameter sets from FIPS 203 (NIST standard).
    let kyber_info = [
        ("ML-KEM-512 ", 2, 800, 768, "~128 bit"),
        ("ML-KEM-768 ", 3, 1184, 1088, "~192 bit"),
        ("ML-KEM-1024", 4, 1568, 1568, "~256 bit"),
    ];

    let bytes_per_elem = ((params.q as f64).log2().ceil() / 8.0).ceil() as usize;
    let sk_size = 2 * params.n * bytes_per_elem;
    let pk_size = (params.n * params.n + params.n) * bytes_per_elem;
    let ct_size = (params.n + 1) * bytes_per_elem;

    println!();
    println!("=== ML-KEM Parameter & Size Comparison ===");
    println!();
    println!(
        "{:<13} | {:<4} | {:<4} | {:<10} | {:<10} | {:<10} | {:<10}",
        "Scheme", "n", "k", "PK size", "CT size", "SK size", "Security"
    );
    println!(
        "{:-<13}-+-{:-<4}-+-{:-<4}-+-{:-<10}-+-{:-<10}-+-{:-<10}-+-{:-<10}",
        "", "", "", "", "", "", ""
    );
    println!(
        "{:<13} | {:<4} | {:<4} | {:<10} | {:<10} | {:<10} | {:<10}",
        "Toy ML-KEM",
        params.n,
        1,
        format!("{} B", pk_size),
        format!("{} B", ct_size),
        format!("{} B", sk_size),
        "NONE"
    );
    for (name, k, pk, ct, security) in &kyber_info {
        println!(
            "{:<13} | {:<4} | {:<4} | {:<10} | {:<10} | {:<10} | {:<10}",
            name,
            params.n,
            k,
            format!("{} B", pk),
            format!("{} B", ct),
            format!("{} B", sk_size),
            security
        );
    }
    println!();
    println!(
        "NOTE: Real ML-KEM uses Module-LWE over R_q = Z_q[x]/(x^256+1) with q = 3329."
    );
    println!(
        "      Toy ML-KEM uses plain LWE with n = {}, q = {}.",
        params.n, params.q
    );
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Basic KEM roundtrip: keygen → encaps → decaps should recover the shared secret.
    #[test]
    fn test_ml_kem_roundtrip() {
        let params = MlKemParams::default();
        let (sk, pk) = ml_kem_keygen(&params);
        let (ct, ss_enc) = ml_kem_encaps(&params, &pk);
        let ss_dec = ml_kem_decaps(&params, &sk, &ct);
        assert_eq!(ss_enc, ss_dec, "shared secrets must match");
    }

    /// Encapsulation should be probabilistic: two encryptions of the same key
    /// produce different ciphertexts (different randomness each time).
    #[test]
    fn test_ml_kem_encaps_probabilistic() {
        let params = MlKemParams::default();
        let (_sk, pk) = ml_kem_keygen(&params);
        let (ct1, _) = ml_kem_encaps(&params, &pk);
        let (ct2, _) = ml_kem_encaps(&params, &pk);
        assert!(
            ct1.u != ct2.u || ct1.v != ct2.v,
            "two encapsulations should produce different ciphertexts"
        );
    }

    /// Decapsulation with a wrong secret key should (almost certainly) fail.
    #[test]
    fn test_ml_kem_wrong_key_fails() {
        let params = MlKemParams::default();
        let (_sk1, pk) = ml_kem_keygen(&params);
        let (sk2, _) = ml_kem_keygen(&params);
        let (ct, ss_correct) = ml_kem_encaps(&params, &pk);
        let ss_wrong = ml_kem_decaps(&params, &sk2, &ct);
        // With a genuinely different secret key, the recovered bit should
        // differ from the correct one with high probability (> 50%).
        // Run multiple trials to be confident.
        let mut mismatch_count = 0u32;
        for _ in 0..20 {
            let (ct2, _ss2) = ml_kem_encaps(&params, &pk);
            let ss_w = ml_kem_decaps(&params, &sk2, &ct2);
            if _ss2 != ss_w {
                mismatch_count += 1;
            }
        }
        // A wrong key should fail at least some of the time.
        assert!(
            mismatch_count > 0,
            "wrong key should usually produce a different shared secret; mismatches: {}",
            mismatch_count
        );
    }

    /// Run many roundtrip trials to verify correctness under repeated use.
    #[test]
    fn test_ml_kem_many_trials() {
        let params = MlKemParams::default();
        for i in 0..100 {
            let (sk, pk) = ml_kem_keygen(&params);
            let (ct, ss_enc) = ml_kem_encaps(&params, &pk);
            let ss_dec = ml_kem_decaps(&params, &sk, &ct);
            assert_eq!(
                ss_enc, ss_dec,
                "roundtrip failed on trial {}",
                i
            );
        }
    }

    /// The comparison table should print without panicking.
    #[test]
    fn test_ml_kem_comparison_runs() {
        let params = MlKemParams::default();
        compare_with_ml_kem_standard(&params);
    }
}

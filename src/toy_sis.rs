use ndarray::{Array1, Array2};
use rand::Rng;

// ---------------------------------------------------------------------------
// Toy SIS (Short Integer Solution) Scheme — for educational demonstration
// ---------------------------------------------------------------------------
//
// # What is SIS?
//
// Given a random matrix A ∈ Z_q^{n×m}, the Short Integer Solution problem asks
// to find a SHORT non-zero vector x ∈ Z^m such that A·x ≡ 0 (mod q).
//
// The "inhomogeneous" variant (ISIS) asks: given (A, t), find short x with
// A·x ≡ t (mod q).  This is the foundation for hash-and-sign signatures.
//
// # Relationship to LWE
//
// SIS and LWE are dual problems:
//   LWE:  given (a, b = ⟨a,s⟩ + e), distinguish from random.
//   SIS:  given A, find short x with A·x ≡ 0.
//
// LWE naturally yields encryption (noisy inner product hides the message).
// SIS naturally yields signatures (exact preimage verification).
// Together they cover the main primitives in lattice-based post-quantum crypto.
//
// # How this toy scheme works
//
// We use the "hash-and-sign" paradigm (Gentry–Peikert–Vaikuntanathan style):
//
// KeyGen:  Pick SHORT secret s, random A, set public t = A·s (mod q).
//   - pk = (A, t)   — finding short s from (A, t) is the ISIS problem
//   - sk = s        — a SHORT solution to A·s ≡ t  (the "trapdoor")
//
// Sign:  Hash message to get target, find short preimage using secret s.
//   1. Pick random short y
//   2. Commitment u = A·y (mod q)
//   3. Challenge c = H(u, msg) → {-1, 0, 1}   (Fiat–Shamir)
//   4. Response z = y + c·s                    (signed, stays short)
//   5. Signature = (u, z)
//
// Verify:  Recompute c = H(u, msg), check:
//   - A·z - c·t ≡ u (mod q)  ← EXACT, no noise
//   - z is short (||z||∞ ≤ bound)
//
// Encrypt:  Use the GPV dual-encryption framework.
//   1. Pick random short r ∈ {0, 1}^n
//   2. u = A^T·r (mod q)
//   3. v = ⟨t, r⟩ + m·⌊q/2⌋ (mod q)
//   4. Ciphertext = (u, v)
//
// Decrypt:  raw = v - ⟨s, u⟩ (mod q) = m·⌊q/2⌋  ← EXACT, no noise
//   The s^T·A^T·r term cancels perfectly because t = A·s.
//
// # Comparison: SIS vs LWE
//
// | Property         | LWE (toy_lwe)              | SIS (this module)        |
// |------------------|----------------------------|------------------------|
// | Public key       | A, t = A·s + e             | A, t = A·s              |
// | Secret key       | s (any vector)              | s (SHORT vector)        |
// | Decryption       | approximate (noisy)         | EXACT (no noise)        |
// | Signature verify | A·z - u - c·t has small ∥·∥ | A·z - c·t ≡ u mod q     |
// | Hard problem     | Search-LWE / Decision-LWE   | ISIS / SIS              |
// | Post-quantum use | Kyber (KEM)                 | Dilithium (signatures)  |
//
// # Parameter set (toy)
//
//   n = 8    (row dimension of A — the "hardness" parameter)
//   m = 20   (column dimension — must exceed n for SIS to be hard)
//   q = 2²⁰ ≈ 1_048_576
//   σ = 3.0  (Gaussian width for random short vectors)

/// SIS toy scheme parameters.
pub struct SisParams {
    /// Row dimension of A (also dimension of t and u).
    pub n: usize,
    /// Column dimension of A (also dimension of s, y, z).  Must be > n.
    pub m: usize,
    /// Modulus.
    pub q: i64,
    /// Gaussian width for sampling short vectors.
    pub sigma: f64,
}

impl Default for SisParams {
    fn default() -> Self {
        Self {
            n: 8,
            m: 20,
            q: 1_048_576,
            sigma: 3.0,
        }
    }
}

// ---------------------------------------------------------------------------
// Helper: small-scoped random-number utilities (no rand re-export needed)
// ---------------------------------------------------------------------------

/// Uniform random element in [0, q).
fn rand_mod(q: i64) -> i64 {
    rand::thread_rng().gen_range(0..q)
}

/// Uniform random entry in {-1, 0, 1} with bias toward 0.
fn rand_small() -> i64 {
    match rand::thread_rng().gen_range(0..6) {
        0 | 1 => -1,
        2 | 3 => 1,
        _ => 0,
    }
}

/// Discrete Gaussian sample N(0, σ²), rounded to int.
fn sample_gaussian(sigma: f64) -> i64 {
    use rand::Rng;
    let mut rng = rand::thread_rng();
    let u1: f64 = rng.r#gen();
    let u2: f64 = rng.r#gen();
    let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
    (z * sigma).round() as i64
}

/// Return x mod q in the CENTERED range (-q/2, q/2].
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

/// A SHORT random vector of length m with entries in {-1, 0, 1}.
fn short_vector(m: usize) -> Array1<i64> {
    Array1::from_shape_fn(m, |_| rand_small())
}

/// A Gaussian random vector of length len with entries ≈ N(0, σ²).
fn gaussian_vector(len: usize, sigma: f64) -> Array1<i64> {
    Array1::from_shape_fn(len, |_| sample_gaussian(sigma))
}

/// A binary random vector of length len with entries in {0, 1}.
fn binary_vector(len: usize) -> Array1<i64> {
    let mut rng = rand::thread_rng();
    Array1::from_shape_fn(len, |_| rng.gen_range(0..2))
}

/// Uniform random matrix Z_q^{rows × cols}.
fn random_matrix(rows: usize, cols: usize, q: i64) -> Array2<i64> {
    Array2::from_shape_fn((rows, cols), |_| rand_mod(q))
}

// ---------------------------------------------------------------------------
// Key types — all entries are SIGNED small integers (NOT reduced mod q)
// ---------------------------------------------------------------------------

/// secp256k1 private key with 256 bits, 32 bytes. the SIS should be much safer.

/// Secret key for SIS: a SHORT vector s ∈ {-1, 0, 1}^m satisfying A·s ≡ t.
///
/// The shortness of s is the "trapdoor": it lets the signer compute
/// short preimages, while an attacker must solve the hard ISIS problem.
pub struct SisSecretKey {
    pub s: Array1<i64>,
}

/// Public key: matrix A ∈ Z_q^{n×m} and target t = A·s (mod q).
pub struct SisPublicKey {
    pub a: Array2<i64>,
    pub t: Array1<i64>,
}

/// Ciphertext for SIS encryption: (u, v) where u = A^T·r and v hides the bit.
pub struct SisCiphertext {
    pub u: Array1<i64>,
    pub v: i64,
}

/// Signature for SIS: commitment u = A·y and response z = y + c·s.
pub struct SisSignature {
    pub u: Array1<i64>,
    pub z: Array1<i64>,
}

// ---------------------------------------------------------------------------
// Key generation
// ---------------------------------------------------------------------------

/// Generate a fresh SIS key pair.
///
/// 1. Sample a SHORT secret vector s ∈ {-1, 0, 1}^m.
/// 2. Sample a uniform random matrix A ∈ Z_q^{n×m}.
/// 3. Compute t = A·s (mod q).
///
/// The pair (A, t) is a public ISIS instance whose solution s is known only
/// to the key holder.  Finding any short s' with A·s' ≡ t is the hard problem.
pub fn sis_keygen(params: &SisParams) -> (SisSecretKey, SisPublicKey) {
    let s = short_vector(params.m);
    let a = random_matrix(params.n, params.m, params.q);
    let t = (a.dot(&s)).mapv(|x| x.rem_euclid(params.q));
    (SisSecretKey { s }, SisPublicKey { a, t })
}

// ---------------------------------------------------------------------------
// Encryption / Decryption  (exact, no noise)
// ---------------------------------------------------------------------------

/// Encrypt a single bit under the SIS public key.
///
/// 1. Pick random short r ∈ {0, 1}^n.
/// 2. Compute u = A^T·r (mod q)   — this is an m-vector.
/// 3. Compute v = ⟨t, r⟩ + m·⌊q/2⌋ (mod q).
///
/// Decryption will recover m exactly because s^T·A^T·r = ⟨t, r⟩ cancels.
pub fn sis_encrypt(params: &SisParams, pk: &SisPublicKey, bit: u8) -> SisCiphertext {
    assert!(bit == 0 || bit == 1, "bit must be 0 or 1");
    let r = binary_vector(params.n);
    // u = A^T·r  (m×1)
    let u = (pk.a.t().dot(&r)).mapv(|x| x.rem_euclid(params.q));
    // v = ⟨t, r⟩ + bit·⌊q/2⌋
    let msg_scaled = (bit as i64) * (params.q / 2);
    let v = (pk.t.dot(&r) + msg_scaled).rem_euclid(params.q);
    SisCiphertext { u, v }
}

/// Decrypt a ciphertext using the SIS secret key.
///
/// raw = v - ⟨s, u⟩ (mod q) = m·⌊q/2⌋   (EXACT — no noise!)
///
/// Since decryption is exact, we can use a tight threshold.
pub fn sis_decrypt(params: &SisParams, sk: &SisSecretKey, ct: &SisCiphertext) -> u8 {
    // raw = v - s·u (mod q)
    let raw = (ct.v - sk.s.dot(&ct.u)).rem_euclid(params.q);
    // raw is exactly 0 or q/2 (with no error). Use centered_mod to decide.
    let d = centered_mod(raw, params.q);
    if d.abs() <= params.q / 4 { 0 } else { 1 }
}

// ---------------------------------------------------------------------------
// Signature  (exact, no noise — Fiat–Shamir transform)
// ---------------------------------------------------------------------------

/// It is a simple hash function, not a secure hash function.
/// Should be replaced with a secure hash function like SHA-256.
/// Deterministic hash from (u, message) → {-1, 0, 1}.
fn hash_challenge(u: &Array1<i64>, message: &[u8]) -> i64 {
    let mut h: u64 = 0;
    for (i, &v) in u.iter().enumerate() {
        h = h
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(v as u64)
            .wrapping_add(i as u64);
    }
    for &b in message {
        h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(b as u64);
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

/// The ∞-norm bound for accepting a signature response z.
///
/// z = y + c·s where y_i ∼ N(0, σ²) and s_i ∈ {-1, 0, 1}.
/// With σ = 3, |y_i| ≤ 12 with high prob (4σ).  Adding c·s ∈ {-1, 0, 1}
/// gives |z_i| ≤ 13.  We use a safety margin of 4σ + 2.
fn response_bound(params: &SisParams) -> i64 {
    (params.sigma * 4.0).ceil() as i64 + 2
}

/// Sign a message using the SIS secret key.
///
/// 1. Sample random SHORT y ∈ Z^m (Gaussian).
/// 2. Compute commitment u = A·y (mod q).
/// 3. Compute challenge c = H(u, message) ∈ {-1, 0, 1}.
/// 4. Compute response z = y + c·s  (each entry: z_i = y_i + c·s_i).
/// 5. Verify z is short; if not, restart (rejection sampling).
///
/// The response z = y + c·s stays SHORT because both y and s are short.
/// Verification is EXACT: A·z = A·(y + c·s) = A·y + c·A·s = u + c·t.
pub fn sis_sign(
    params: &SisParams,
    sk: &SisSecretKey,
    pk: &SisPublicKey,
    message: &[u8],
) -> SisSignature {
    let bound = response_bound(params);
    loop {
        // need a random vector each time, should be small enough to fit in the bound
        let y = gaussian_vector(params.m, params.sigma);
        // commitment u = A·y
        let u = (pk.a.dot(&y)).mapv(|x| x.rem_euclid(params.q));
        let c = hash_challenge(&u, message);
        // z = y + c·s   (entries stay small — no mod q needed)
        // secrect key is included in the z
        let z = &y + c * &sk.s;
        // Rejection sampling: if any entry of z is too large, restart.
        // This bounds the signature size and prevents statistical leakage.
        if z.iter().all(|&zi| zi.abs() <= bound) {
            return SisSignature { u, z };
        }
    }
}

/// Verify a SIS signature.
///
/// 1. Recompute c = H(u, message).
/// 2. Check that A·z - c·t ≡ u (mod q)   ← EXACT!
/// 3. Check that z is short.
pub fn sis_verify(
    params: &SisParams,
    pk: &SisPublicKey,
    message: &[u8],
    sig: &SisSignature,
) -> bool {
    let c = hash_challenge(&sig.u, message);
    let bound = response_bound(params);

    // 1. Check that z is short.
    if sig.z.iter().any(|&zi| zi.abs() > bound) {
        return false;
    }

    // 2. Check A·z - c·t ≡ u (mod q).
    //    A·z is computed with signed z entries, then reduced.
    let az = (pk.a.dot(&sig.z)).mapv(|x| x.rem_euclid(params.q));
    let ct = (c * &pk.t).mapv(|x| x.rem_euclid(params.q));

    // az - ct should equal u exactly (mod q).
    for i in 0..params.n {
        let diff = (az[i] - ct[i]).rem_euclid(params.q);
        if diff != sig.u[i] {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Comparison with Dilithium (FIPS 204) — the standard SIS-based signature
// ---------------------------------------------------------------------------

/// Print a comparison table between this toy SIS scheme and NIST-standard
/// Dilithium (now ML-DSA in FIPS 204).
pub fn compare_with_dilithium(params: &SisParams) {
    // Dilithium/ML-DSA parameter sizes from FIPS 204.
    let info = [
        ("ML-DSA-44 (sec. 2)", 1312, 2420, 2560),
        ("ML-DSA-65 (sec. 3)", 1952, 3309, 4032),
        ("ML-DSA-87 (sec. 5)", 2592, 4627, 4896),
    ];

    // Our toy sizes  (each field element ≈ log₂(q)/8 bytes = 3 bytes).
    let elem_bytes = ((params.q as f64).log2().ceil() / 8.0).ceil() as usize;
    let sk_size = params.m * elem_bytes;
    let pk_size = (params.n * params.m + params.n) * elem_bytes;
    let sig_size = params.n * elem_bytes + params.m * elem_bytes;

    println!();
    println!("=== Parameter & Size Comparison: SIS (toy) vs ML-DSA / Dilithium ===");
    println!();
    println!(
        "{:<25} | {:<4} | {:<4} | {:<10} | {:<10} | {:<10}",
        "Scheme", "n", "m", "PK size", "SK size", "Sig size"
    );
    println!(
        "{:-<25}-+-{:-<4}-+-{:-<4}-+-{:-<10}-+-{:-<10}-+-{:-<10}",
        "", "", "", "", "", ""
    );
    println!(
        "{:<25} | {:<4} | {:<4} | {:<10} | {:<10} | {:<10}",
        "Toy SIS",
        params.n,
        params.m,
        format!("{} B", pk_size),
        format!("{} B", sk_size),
        format!("{} B", sig_size)
    );
    for (name, pk, sk, sig) in &info {
        println!(
            "{:<25} | {:<4} | {:<4} | {:<10} | {:<10} | {:<10}",
            name,
            256,
            "(var)",
            format!("{} B", pk),
            format!("{} B", sk),
            format!("{} B", sig)
        );
    }
    println!();
    println!("NOTE: ML-DSA uses Module-SIS over R_q = Z_q[x]/(x^256+1) with q = 8380417.");
    println!(
        "      Toy SIS uses plain SIS with n = {}, m = {}, q = {}.",
        params.n, params.m, params.q
    );
    println!(
        "      Size estimates assume {} byte(s) per field element.",
        elem_bytes
    );
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // ---- Key generation ----

    #[test]
    fn test_sis_keygen_consistency() {
        let params = SisParams::default();
        let (sk, pk) = sis_keygen(&params);
        // Check that t = A·s (mod q).
        let recomputed_t = pk.a.dot(&sk.s).mapv(|x| x.rem_euclid(params.q));
        for i in 0..params.n {
            assert_eq!(
                recomputed_t[i], pk.t[i],
                "t = A·s must hold at position {}",
                i
            );
        }
    }

    #[test]
    fn test_sis_secret_key_is_short() {
        let params = SisParams::default();
        let (sk, _pk) = sis_keygen(&params);
        for &entry in sk.s.iter() {
            assert!(
                entry == -1 || entry == 0 || entry == 1,
                "secret key entry {} must be in {{-1, 0, 1}}",
                entry
            );
        }
    }

    // ---- Encryption / Decryption ----

    #[test]
    fn test_sis_encrypt_decrypt_roundtrip() {
        let params = SisParams::default();
        let (sk, pk) = sis_keygen(&params);
        for bit in [0u8, 1u8] {
            let ct = sis_encrypt(&params, &pk, bit);
            let decoded = sis_decrypt(&params, &sk, &ct);
            assert_eq!(
                decoded, bit,
                "SIS encryption roundtrip failed for bit={}",
                bit
            );
        }
    }

    #[test]
    fn test_sis_encrypt_probabilistic() {
        let params = SisParams::default();
        let (_sk, pk) = sis_keygen(&params);
        let ct1 = sis_encrypt(&params, &pk, 0);
        let ct2 = sis_encrypt(&params, &pk, 0);
        assert!(
            ct1.u != ct2.u || ct1.v != ct2.v,
            "two SIS encryptions of the same bit should differ"
        );
    }

    #[test]
    fn test_sis_decrypt_exact() {
        // SIS decryption is EXACT (no noise), so 1000 trials should all pass.
        let params = SisParams::default();
        let (sk, pk) = sis_keygen(&params);
        for _ in 0..1000 {
            let ct = sis_encrypt(&params, &pk, 1);
            assert_eq!(sis_decrypt(&params, &sk, &ct), 1);
        }
    }

    #[test]
    fn test_sis_wrong_key_fails() {
        let params = SisParams::default();
        let (_sk, pk) = sis_keygen(&params);
        let (wrong_sk, _) = sis_keygen(&params);
        // Encrypt a bit, then decrypt with a WRONG key.
        let ct = sis_encrypt(&params, &pk, 1);
        let decoded = sis_decrypt(&params, &wrong_sk, &ct);
        // A wrong key almost certainly gives a random result (0 or 1).
        // We just check it's not guaranteed to be correct.
        if decoded != 1 {
            return; // wrong key failed — expected behaviour
        }
        // It might accidentally be 1 by chance.  Run 20 more trials.
        let mut correct = 0u32;
        for _ in 0..20 {
            let ct = sis_encrypt(&params, &pk, 1);
            if sis_decrypt(&params, &wrong_sk, &ct) == 1 {
                correct += 1;
            }
        }
        // With a random key, ≈ 50% success expected.  Assert it's not 100%.
        assert!(
            correct < 20,
            "wrong key should not always decrypt correctly"
        );
    }

    // ---- Signature ----

    #[test]
    fn test_sis_sign_verify_roundtrip() {
        let params = SisParams::default();
        let (sk, pk) = sis_keygen(&params);
        let msg = b"Hello, SIS!";
        let sig = sis_sign(&params, &sk, &pk, msg);
        println!("sig: u len {:?}, z len {:?}", sig.u.len(), sig.z.len());
        assert!(sis_verify(&params, &pk, msg, &sig));
    }

    #[test]
    fn test_sis_sign_wrong_message_rejected() {
        let params = SisParams::default();
        let (sk, pk) = sis_keygen(&params);
        for trial in 0..20 {
            let real_msg = format!("message {}", trial);
            let sig = sis_sign(&params, &sk, &pk, real_msg.as_bytes());
            if !sis_verify(&params, &pk, b"wrong message", &sig) {
                return;
            }
        }
        panic!("all 20 trials had hash collisions (astronomically unlikely)");
    }

    #[test]
    fn test_sis_sign_wrong_key_rejected() {
        let params = SisParams::default();
        let (sk, pk) = sis_keygen(&params);
        let (_, wrong_pk) = sis_keygen(&params);
        let sig = sis_sign(&params, &sk, &pk, b"test");
        assert!(!sis_verify(&params, &wrong_pk, b"test", &sig));
    }

    #[test]
    fn test_sis_sign_probabilistic() {
        let params = SisParams::default();
        let (sk, pk) = sis_keygen(&params);
        let msg = b"hello";
        let sig1 = sis_sign(&params, &sk, &pk, msg);
        let sig2 = sis_sign(&params, &sk, &pk, msg);
        assert!(
            sig1.u != sig2.u || sig1.z != sig2.z,
            "two SIS signatures of the same message should differ"
        );
    }

    /// The response z must be short after signature.
    #[test]
    fn test_sis_sign_response_is_short() {
        let params = SisParams::default();
        let (sk, pk) = sis_keygen(&params);
        let sig = sis_sign(&params, &sk, &pk, b"length check");
        let bound = response_bound(&params);
        for (i, &entry) in sig.z.iter().enumerate() {
            assert!(
                entry.abs() <= bound,
                "z[{}] = {} exceeds bound {}",
                i,
                entry,
                bound
            );
        }
    }

    /// Tampering with u or z is always detected.
    #[test]
    fn test_sis_sign_tampered_rejected() {
        let params = SisParams::default();
        let (sk, pk) = sis_keygen(&params);
        let sig = sis_sign(&params, &sk, &pk, b"tamper");

        // Large tamper to overcome any hash-collision edge case.
        let mut bad_u = sig.u.clone();
        bad_u[0] = (bad_u[0] + params.q / 4).rem_euclid(params.q);
        let tampered_u = SisSignature {
            u: bad_u,
            z: sig.z.clone(),
        };
        assert!(!sis_verify(&params, &pk, b"tamper", &tampered_u));

        let mut bad_z = sig.z.clone();
        bad_z[1] += params.q / 4;
        let tampered_z = SisSignature {
            u: sig.u.clone(),
            z: bad_z,
        };
        assert!(!sis_verify(&params, &pk, b"tamper", &tampered_z));
    }

    #[test]
    fn test_sis_sign_many_trials() {
        let params = SisParams::default();
        let (sk, pk) = sis_keygen(&params);
        for i in 0..500 {
            let msg = format!("trial {}", i);
            let sig = sis_sign(&params, &sk, &pk, msg.as_bytes());
            assert!(
                sis_verify(&params, &pk, msg.as_bytes(), &sig),
                "SIS signature failed on trial {}",
                i
            );
        }
    }

    // ---- Comparison ----

    #[test]
    fn test_sis_comparison_runs() {
        let params = SisParams::default();
        compare_with_dilithium(&params);
    }
}

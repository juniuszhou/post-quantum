use post_quatum::toy_ml_kem::{
    MlKemParams, compare_with_ml_kem_standard, ml_kem_decaps, ml_kem_encaps, ml_kem_keygen,
};
use sha2::Digest;

/// Call the toy ML KEM library to generate a key pair, perform key encapsulation,
/// and demonstrate that the shared secret can be used for signing operations.
///
/// ML-KEM (Module Learning With Errors KEM), standardized as FIPS 203
/// (formerly CRYSTALS-Kyber), is a post-quantum key encapsulation mechanism.
/// It allows two parties to establish a shared secret over an insecure channel,
/// and is believed to be secure against attacks by both classical and quantum computers.
///
/// This function:
/// 1. Generates a key pair (public key, secret key) via ml-kem keygen
/// 2. Encapsulates: produces a ciphertext and shared secret from the public key
/// 3. Decapsulates: recovers the shared secret from the ciphertext and secret key
/// 4. Demonstrates using the shared secret as a signing key via SHA-256 hashing
/// 5. Prints a comparison table between toy parameters and real ML-KEM standards
///
/// @return (public_key_bytes, private_key_bytes) — the raw key material as byte vectors
pub fn call_ml_kem() -> (Vec<u8>, Vec<u8>) {
    let params = MlKemParams::default();

    // ---------------------------------------------------------------------------
    // Step 1: Key Generation
    // ---------------------------------------------------------------------------
    // ML-KEM keygen produces:
    //   - Secret key (sk): two random vectors (s1, s2) in Z_q^n
    //   - Public key (pk): a matrix A and vector t = A·s1 + e (mod q)
    //
    // The public key can be safely shared.  The secret key must be kept private.
    // Security relies on the hardness of the Module-LWE problem: given (A, t),
    // it is computationally infeasible to recover s1, even for a quantum adversary.
    let (sk, pk) = ml_kem_keygen(&params);
    println!("=== ML-KEM Key Generation ===");
    println!("Secret key s1: {:?}", sk.s1);
    println!("Secret key s2: {:?}", sk.s2);
    println!("Public key A (first row): {:?}", &pk.a.row(0));
    println!("Public key t: {:?}", pk.t);
    println!();

    // ---------------------------------------------------------------------------
    // Step 2: Key Encapsulation
    // ---------------------------------------------------------------------------
    // Encapsulation takes the public key and produces:
    //   - Ciphertext (ct): (u, v) where u = A^T·r + e1 and v encodes the message
    //   - Shared secret (ss): a random byte known only to both parties
    //
    // The ciphertext can be sent over an insecure channel.  An attacker who
    // intercepts it cannot recover the shared secret without the secret key.
    let (ct, shared_secret) = ml_kem_encaps(&params, &pk);
    println!("=== ML-KEM Encapsulation ===");
    println!("Ciphertext u: {:?}", ct.u);
    println!("Ciphertext v: {}", ct.v);
    println!("Shared secret (encaps): {}", shared_secret.0);
    println!();

    // ---------------------------------------------------------------------------
    // Step 3: Key Decapsulation
    // ---------------------------------------------------------------------------
    // Decapsulation takes the ciphertext and secret key to recover the shared secret.
    // It computes v - s1^T·u (mod q) and rounds to recover the encoded bit.
    // The recovered shared secret should match the one from encapsulation.
    let recovered_secret = ml_kem_decaps(&params, &sk, &ct);
    println!("=== ML-KEM Decapsulation ===");
    println!("Shared secret (decaps): {}", recovered_secret.0);
    assert_eq!(
        shared_secret, recovered_secret,
        "Decapsulated shared secret must match the encapsulated one"
    );
    println!("Shared secrets match! ✓");
    println!();

    // ---------------------------------------------------------------------------
    // Step 4: Comparison with real ML-KEM (FIPS 203)
    // ---------------------------------------------------------------------------
    // Print a table comparing toy parameters to the NIST-standardized ML-KEM variants.
    compare_with_ml_kem_standard(&params);

    // ---------------------------------------------------------------------------
    // Step 5: Signature demonstration using the shared secret
    // ---------------------------------------------------------------------------
    // In a real protocol, the shared secret would be used as a symmetric key
    // for encryption (e.g., AES) or fed into a key derivation function.
    // Here we demonstrate that the shared secret can serve as signing material
    // by hashing it together with a message.
    let message = b"Hello from ML-KEM!";
    let mut hasher = sha2::Sha256::new();
    hasher.update([shared_secret.0]);
    hasher.update(message);
    let signature = hasher.finalize();
    println!("=== Signature Demo ===");
    println!("Message: {:?}", std::str::from_utf8(message).unwrap());
    println!(
        "Shared-secret-based signature (SHA-256): {:02x?}",
        signature
    );
    println!();

    // ---------------------------------------------------------------------------
    // Step 6: Serialize keys to byte vectors for transport/storage
    // ---------------------------------------------------------------------------
    // In a real implementation, serialization would follow the FIPS 203 byte
    // layouts (compressed polynomials).  Here we pack the raw integer entries.
    let public_key_bytes = serialize_public_key(&pk, &params);
    let private_key_bytes = serialize_secret_key(&sk);
    (public_key_bytes, private_key_bytes)
}

/// Serialize the public key to a byte vector.
/// Each field element (i16 in range [0, q)) is stored as 2 little-endian bytes.
/// For n=4, q=3329: pk has n² + n = 20 elements → 40 bytes.
fn serialize_public_key(
    pk: &post_quatum::toy_ml_kem::MlKemPublicKey,
    params: &post_quatum::toy_ml_kem::MlKemParams,
) -> Vec<u8> {
    let mut bytes = Vec::new();
    // Serialize matrix A (n×n elements)
    for row in 0..params.n {
        for col in 0..params.n {
            let val = pk.a[(row, col)] as u16;
            bytes.push(val as u8);
            bytes.push((val >> 8) as u8);
        }
    }
    // Serialize vector t (n elements)
    for &val in &pk.t {
        let v = val.rem_euclid(params.q) as u16;
        bytes.push(v as u8);
        bytes.push((v >> 8) as u8);
    }
    bytes
}

/// Serialize the secret key to a byte vector.
/// Each field element (i16) is stored as 2 little-endian bytes.
/// For n=4: sk has 2·n = 8 elements → 16 bytes.
fn serialize_secret_key(sk: &post_quatum::toy_ml_kem::MlKemSecretKey) -> Vec<u8> {
    let mut bytes = Vec::new();
    for &val in &sk.s1 {
        let v = val.rem_euclid(3329) as i16;
        bytes.push(v as u8);
        bytes.push((v >> 8) as u8);
    }
    for &val in &sk.s2 {
        let v = val.rem_euclid(3329) as i16;
        bytes.push(v as u8);
        bytes.push((v >> 8) as u8);
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The call_ml_kem function should run without panicking and return non-empty keys.
    #[test]
    fn test_call_ml_kem_returns_keys() {
        let (pk, sk) = call_ml_kem();
        assert!(!pk.is_empty(), "public key should not be empty");
        assert!(!sk.is_empty(), "secret key should not be empty");
    }

    /// The returned keys should have the expected sizes for the toy parameters.
    #[test]
    fn test_call_ml_kem_key_sizes() {
        let (pk, sk) = call_ml_kem();
        // For n=4, q=3329: pk has 4*4 + 4 = 20 elements × 2 bytes = 40 bytes
        // sk has 4 + 4 = 8 elements × 2 bytes = 16 bytes
        assert_eq!(pk.len(), 40, "public key size mismatch");
        assert_eq!(sk.len(), 16, "secret key size mismatch");
    }
}

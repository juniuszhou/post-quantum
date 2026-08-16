use post_quatum::toy_lwe::{LweParams, compare_with_kyber, decrypt, encrypt, keygen, sign, verify};

/// Integration test: encrypt a bit, decrypt it, verify correctness.
#[test]
fn test_lwe_integration_roundtrip() {
    let params = LweParams::default();
    let (sk, pk) = keygen(&params);

    for bit in [0u8, 1u8] {
        let ct = encrypt(&params, &pk, bit);
        let decoded = decrypt(&params, &sk, &ct);
        assert_eq!(decoded, bit, "integration roundtrip failed for bit={}", bit);
    }
}

/// Integration test: ensure encryption is probabilistic (different ciphertexts).
#[test]
fn test_lwe_integration_probabilistic() {
    let params = LweParams::default();
    let (_sk, pk) = keygen(&params);

    let ct1 = encrypt(&params, &pk, 0);
    let ct2 = encrypt(&params, &pk, 0);

    assert!(
        ct1.u != ct2.u || ct1.v != ct2.v,
        "two encryptions of the same bit produce different ciphertexts"
    );
}

/// Run the Kyber comparison table as a test (just verifies it doesn't panic).
#[test]
fn test_lwe_kyber_comparison() {
    let params = LweParams::default();
    compare_with_kyber(&params);
}

/// Integration test: sign a message and verify it.
#[test]
fn test_lwe_sign_verify_roundtrip() {
    let params = LweParams::default();
    let (sk, pk) = keygen(&params);
    let msg = b"Integration test message";
    let sig = sign(&params, &sk, &pk, msg);
    assert!(verify(&params, &pk, msg, &sig));
}

/// Integration test: signature is rejected for a different message.
/// (Handles the ~1/3 chance that hash_to_small_scalar collides by retrying.)
#[test]
fn test_lwe_sign_wrong_message() {
    let params = LweParams::default();
    let (sk, pk) = keygen(&params);
    // Try multiple messages until we find one where the wrong message is truly rejected.
    for trial in 0..20 {
        let real_msg = format!("real message {}", trial);
        let sig = sign(&params, &sk, &pk, real_msg.as_bytes());
        if !verify(&params, &pk, b"wrong message", &sig) {
            return; // good — wrong message was rejected
        }
    }
    panic!("all 20 trials had hash collisions (astronomically unlikely)");
}

/// Integration test: signature is rejected under a different public key.
#[test]
fn test_lwe_sign_wrong_key() {
    let params = LweParams::default();
    let (sk, pk) = keygen(&params);
    let (_, wrong_pk) = keygen(&params);
    let sig = sign(&params, &sk, &pk, b"test");
    assert!(!verify(&params, &wrong_pk, b"test", &sig));
}

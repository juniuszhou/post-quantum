use post_quatum::toy_sis::{
    compare_with_dilithium, sis_decrypt, sis_encrypt, sis_keygen, sis_sign, sis_verify, SisParams,
};

#[test]
fn test_sis_integration_encrypt_roundtrip() {
    let params = SisParams::default();
    let (sk, pk) = sis_keygen(&params);
    for bit in [0u8, 1u8] {
        let ct = sis_encrypt(&params, &pk, bit);
        assert_eq!(
            sis_decrypt(&params, &sk, &ct),
            bit,
            "SIS integration encrypt/decrypt failed for bit={}",
            bit
        );
    }
}

#[test]
fn test_sis_integration_sign_roundtrip() {
    let params = SisParams::default();
    let (sk, pk) = sis_keygen(&params);
    let msg = b"Integration test for SIS signature";
    let sig = sis_sign(&params, &sk, &pk, msg);
    assert!(sis_verify(&params, &pk, msg, &sig));
}

#[test]
fn test_sis_integration_sign_wrong_message() {
    let params = SisParams::default();
    let (sk, pk) = sis_keygen(&params);
    for trial in 0..20 {
        let msg = format!("real msg {}", trial);
        let sig = sis_sign(&params, &sk, &pk, msg.as_bytes());
        if !sis_verify(&params, &pk, b"wrong msg", &sig) {
            return;
        }
    }
    panic!("all 20 SIS integration trials had hash collisions");
}

#[test]
fn test_sis_integration_sign_wrong_key() {
    let params = SisParams::default();
    let (sk, pk) = sis_keygen(&params);
    let (_, wrong_pk) = sis_keygen(&params);
    let sig = sis_sign(&params, &sk, &pk, b"test");
    assert!(!sis_verify(&params, &wrong_pk, b"test", &sig));
}

#[test]
fn test_sis_integration_encrypt_probabilistic() {
    let params = SisParams::default();
    let (_sk, pk) = sis_keygen(&params);
    let ct1 = sis_encrypt(&params, &pk, 0);
    let ct2 = sis_encrypt(&params, &pk, 0);
    assert!(
        ct1.u != ct2.u || ct1.v != ct2.v,
        "SIS encryption should be probabilistic"
    );
}

#[test]
fn test_sis_integration_comparison() {
    let params = SisParams::default();
    compare_with_dilithium(&params);
}

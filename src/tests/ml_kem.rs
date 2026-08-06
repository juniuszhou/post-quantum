use post_quatum::toy_ml_kem::{ml_kem_decaps, ml_kem_encaps, ml_kem_keygen, MlKemParams};

/// Integration test: basic KEM roundtrip — keygen, encaps, decaps.
#[test]
fn test_ml_kem_integration_roundtrip() {
    let params = MlKemParams::default();
    let (sk, pk) = ml_kem_keygen(&params);
    let (ct, ss_enc) = ml_kem_encaps(&params, &pk);
    let ss_dec = ml_kem_decaps(&params, &sk, &ct);
    assert_eq!(ss_enc, ss_dec, "shared secrets must match");
}

/// Integration test: encapsulation is probabilistic.
#[test]
fn test_ml_kem_integration_probabilistic() {
    let params = MlKemParams::default();
    let (_sk, pk) = ml_kem_keygen(&params);
    let (ct1, _) = ml_kem_encaps(&params, &pk);
    let (ct2, _) = ml_kem_encaps(&params, &pk);
    assert!(
        ct1.u != ct2.u || ct1.v != ct2.v,
        "two encapsulations should differ"
    );
}

/// Integration test: wrong secret key should not recover the shared secret.
#[test]
fn test_ml_kem_integration_wrong_key() {
    let params = MlKemParams::default();
    let (_sk1, pk) = ml_kem_keygen(&params);
    let (sk2, _) = ml_kem_keygen(&params);
    let mut mismatch = false;
    for _ in 0..20 {
        let (ct, _ss) = ml_kem_encaps(&params, &pk);
        let ss_wrong = ml_kem_decaps(&params, &sk2, &ct);
        if _ss != ss_wrong {
            mismatch = true;
            break;
        }
    }
    assert!(
        mismatch,
        "wrong key should usually produce a different shared secret"
    );
}

/// Integration test: many roundtrip trials.
#[test]
fn test_ml_kem_integration_many_trials() {
    let params = MlKemParams::default();
    for i in 0..50 {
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

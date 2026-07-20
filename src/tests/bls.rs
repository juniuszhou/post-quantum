use blst::BLST_ERROR;
use blst::min_pk::{SecretKey, Signature};

#[test]
fn test_bls() {
    let ikm: [u8; 32] = [0x42u8; 32];
    let secret_key = SecretKey::key_gen(&ikm, &[]).unwrap();
    let public_key = secret_key.sk_to_pk();

    let message = b"Hello, world!";
    let dst = b"BLS_SIG_BLS12381G2_XMD:SHA-256_SSWU_RO_NUL_";
    let signature: Signature = secret_key.sign(message, dst, &[]);
    let verified =
        signature.verify(true, message, dst, &[], &public_key, true) == BLST_ERROR::BLST_SUCCESS;

    assert!(verified);
}

use k256::ecdsa::signature::{Signer, Verifier};
use k256::ecdsa::{Signature, SigningKey, VerifyingKey};

#[test]
fn test_ecdsa() {
    let mut rng = rand::thread_rng();

    let private_key = SigningKey::random(&mut rng);
    let public_key = VerifyingKey::from(&private_key);

    let message = b"Hello, world!";
    let signature: Signature = private_key.sign(message);
    let verified = public_key.verify(message, &signature).is_ok();

    assert!(verified);
}

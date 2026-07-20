use ed25519_dalek::{Signer, SigningKey, Verifier};
use rand::rngs::OsRng;

#[test]
fn test_ed25519() {
    let mut csprng = OsRng;

    let private_key = SigningKey::generate(&mut csprng);
    let public_key = private_key.verifying_key();

    let message = b"Hello, world!";
    let signature = private_key.sign(message);
    let verified = public_key.verify(message, &signature).is_ok();

    assert!(verified);
}

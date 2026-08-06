//! ML-DSA signature verification tests against ACVP (FIPS 204) vectors.

#![allow(clippy::unwrap_used, reason = "tests")]

use pqcrypto_mldsa::{mldsa44, mldsa65, mldsa87};
use pqcrypto_traits::sign::DetachedSignature as _;
use pqcrypto_traits::sign::PublicKey as _;
use std::{fs::read_to_string, path::PathBuf};

/// Generic interface over the three ML-DSA parameter sets exposed by
/// `pqcrypto_mldsa`.
trait Mldsa {
    type PublicKey: pqcrypto_traits::sign::PublicKey;
    type SecretKey: pqcrypto_traits::sign::SecretKey;
    type Signature: pqcrypto_traits::sign::DetachedSignature;

    fn keypair() -> (Self::PublicKey, Self::SecretKey);
    fn sign(msg: &[u8], sk: &Self::SecretKey) -> Self::Signature;
    fn verify(
        sig: &Self::Signature,
        msg: &[u8],
        pk: &Self::PublicKey,
    ) -> core::result::Result<(), pqcrypto_traits::sign::VerificationError>;
}

struct Mldsa44;
struct Mldsa65;
struct Mldsa87;

impl Mldsa for Mldsa44 {
    type PublicKey = mldsa44::PublicKey;
    type SecretKey = mldsa44::SecretKey;
    type Signature = mldsa44::DetachedSignature;

    fn keypair() -> (Self::PublicKey, Self::SecretKey) {
        mldsa44::keypair()
    }

    fn sign(msg: &[u8], sk: &Self::SecretKey) -> Self::Signature {
        mldsa44::detached_sign(msg, sk)
    }

    fn verify(
        sig: &Self::Signature,
        msg: &[u8],
        pk: &Self::PublicKey,
    ) -> core::result::Result<(), pqcrypto_traits::sign::VerificationError> {
        mldsa44::verify_detached_signature(sig, msg, pk)
    }
}

impl Mldsa for Mldsa65 {
    type PublicKey = mldsa65::PublicKey;
    type SecretKey = mldsa65::SecretKey;
    type Signature = mldsa65::DetachedSignature;

    fn keypair() -> (Self::PublicKey, Self::SecretKey) {
        mldsa65::keypair()
    }

    fn sign(msg: &[u8], sk: &Self::SecretKey) -> Self::Signature {
        mldsa65::detached_sign(msg, sk)
    }

    fn verify(
        sig: &Self::Signature,
        msg: &[u8],
        pk: &Self::PublicKey,
    ) -> core::result::Result<(), pqcrypto_traits::sign::VerificationError> {
        mldsa65::verify_detached_signature(sig, msg, pk)
    }
}

impl Mldsa for Mldsa87 {
    type PublicKey = mldsa87::PublicKey;
    type SecretKey = mldsa87::SecretKey;
    type Signature = mldsa87::DetachedSignature;

    fn keypair() -> (Self::PublicKey, Self::SecretKey) {
        mldsa87::keypair()
    }

    fn sign(msg: &[u8], sk: &Self::SecretKey) -> Self::Signature {
        mldsa87::detached_sign(msg, sk)
    }

    fn verify(
        sig: &Self::Signature,
        msg: &[u8],
        pk: &Self::PublicKey,
    ) -> core::result::Result<(), pqcrypto_traits::sign::VerificationError> {
        mldsa87::verify_detached_signature(sig, msg, pk)
    }
}

#[test]
fn new_sig_ver() {
    // Generate a random signing key pair using the OS RNG.
    let (pk, sk) = <Mldsa44 as Mldsa>::keypair();

    // Sign a message and confirm the verifier accepts it.
    let message = b"Hello, world!";
    let signature = <Mldsa44 as Mldsa>::sign(message, &sk);
    println!(
        "signature ({} bytes): {:02x?}...",
        signature.as_bytes().len(),
        &signature.as_bytes()[..8]
    );
    assert!(<Mldsa44 as Mldsa>::verify(&signature, message, &pk).is_ok());
    assert!(<Mldsa44 as Mldsa>::verify(&signature, b"Goodbye", &pk).is_err());
}

#[test]
fn acvp_sig_ver() {
    // Load the JSON test file
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests/sig-ver.json");
    let tv_json = read_to_string(p.as_path()).unwrap();

    // Parse the test vectors
    let tv: acvp::TestVectorFile = serde_json::from_str(&tv_json).unwrap();

    // Verify the test vectors
    for tg in tv.test_groups {
        for tc in tg.tests.iter() {
            match tg.parameter_set {
                acvp::ParameterSet::MlDsa44 => verify::<Mldsa44>(&tg, tc),
                acvp::ParameterSet::MlDsa65 => verify::<Mldsa65>(&tg, tc),
                acvp::ParameterSet::MlDsa87 => verify::<Mldsa87>(&tg, tc),
            }
        }
    }
}

fn verify<P: Mldsa>(tg: &acvp::TestGroup, tc: &acvp::TestCase) {
    // Import the verification key
    let vk = P::PublicKey::from_bytes(tg.pk.as_slice()).unwrap();
    assert_eq!(vk.as_bytes(), tg.pk.as_slice());

    // Import the signature. A signature that fails to decode is invalid: the
    // vectors must then carry `testPassed == false`.
    let Ok(sig) = P::Signature::from_bytes(tc.signature.as_slice()) else {
        assert!(!tc.test_passed, "undecodable signature marked as passing");
        return;
    };

    let test_passed = P::verify(&sig, &tc.message, &vk).is_ok();
    assert_eq!(test_passed, tc.test_passed);
}

mod acvp {
    use serde::{Deserialize, Serialize};

    #[derive(Deserialize, Serialize)]
    pub(crate) struct TestVectorFile {
        #[serde(rename = "testGroups")]
        pub(crate) test_groups: Vec<TestGroup>,
    }

    #[derive(Deserialize, Serialize)]
    pub(crate) struct TestGroup {
        #[serde(rename = "tgId")]
        pub(crate) id: usize,

        #[serde(rename = "parameterSet")]
        pub(crate) parameter_set: ParameterSet,

        #[serde(with = "hex::serde")]
        pub(crate) pk: Vec<u8>,

        pub(crate) tests: Vec<TestCase>,
    }

    #[derive(Deserialize, Serialize)]
    pub(crate) enum ParameterSet {
        #[serde(rename = "ML-DSA-44")]
        MlDsa44,

        #[serde(rename = "ML-DSA-65")]
        MlDsa65,

        #[serde(rename = "ML-DSA-87")]
        MlDsa87,
    }

    #[derive(Deserialize, Serialize)]
    pub(crate) struct TestCase {
        #[serde(rename = "tcId")]
        pub(crate) id: usize,

        #[serde(rename = "testPassed")]
        pub(crate) test_passed: bool,

        pub(crate) reason: String,

        #[serde(with = "hex::serde")]
        pub(crate) message: Vec<u8>,

        #[serde(with = "hex::serde")]
        pub(crate) signature: Vec<u8>,
    }
}

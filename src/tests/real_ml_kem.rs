use array::{ArrayN, sizes::U64};
use core::fmt::Debug;
use ml_kem::*;
use std::{fs::read_to_string, path::PathBuf};

#[test]
fn acvp_key_gen() {
    // Load the JSON test file
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("tests/key-gen.json");
    let tv_json = read_to_string(p.as_path()).unwrap();

    // Parse the test vectors
    let tv: acvp::TestVectorFile = serde_json::from_str(&tv_json).unwrap();

    // Verify the test vectors
    for tg in tv.test_groups {
        for tc in tg.tests {
            match tg.parameter_set {
                acvp::ParameterSet::MlKem512 => verify::<MlKem512>(&tc),
                acvp::ParameterSet::MlKem768 => verify::<MlKem768>(&tc),
                acvp::ParameterSet::MlKem1024 => verify::<MlKem1024>(&tc),
            }
        }
    }
}

#[allow(deprecated)]
fn verify<K>(tc: &acvp::TestCase)
where
    K: Kem + FromSeed<SeedSize = U64>,
    K::DecapsulationKey: ExpandedKeyEncoding + Debug + PartialEq,
    K::EncapsulationKey: KeySizeUser,
{
    // Import test data into the relevant array structures
    let d = ArrayN::<u8, 32>::try_from(tc.d.as_slice()).unwrap();
    let z = ArrayN::<u8, 32>::try_from(tc.z.as_slice()).unwrap();
    let (dk, ek) = K::from_seed(&d.concat(z));

    // Verify correctness via serialization
    assert_eq!(dk.to_expanded_bytes().as_slice(), tc.dk.as_slice());
    assert_eq!(ek.to_bytes().as_slice(), tc.ek.as_slice());

    // Verify correctness via deserialization
    assert_eq!(
        dk,
        K::DecapsulationKey::from_expanded_bytes(tc.dk.as_slice().try_into().unwrap()).unwrap()
    );
    assert_eq!(ek, K::EncapsulationKey::new_from_slice(&tc.ek).unwrap());
}

#[test]
fn nwe_key_gen() {
    let (dk, ek) = MlKem512::generate_keypair();

    // A freshly generated decapsulation key round-trips through its expanded
    // serialization and carries the matching encapsulation key.
    #[allow(deprecated)]
    {
        let dk_enc = dk.to_expanded_bytes();
        let dk2 = <MlKem512 as Kem>::DecapsulationKey::from_expanded_bytes(&dk_enc).unwrap();
        assert_eq!(dk, dk2);
    }
    assert_eq!(dk.encapsulation_key(), &ek);

    // A freshly generated encapsulation key round-trips through its byte
    // serialization.
    let ek_enc = ek.to_bytes();
    let ek2 = <MlKem512 as Kem>::EncapsulationKey::new_from_slice(&ek_enc).unwrap();
    assert_eq!(ek, ek2);
}

// ML-KEM is a Key Encapsulation Mechanism (KEM): it does not "sign" messages.
// Instead, it lets a sender establish a shared secret with the holder of a
// decapsulation key. This is the KEM analogue of an authenticated key exchange.
#[test]
fn ml_kem_512_kem_demo() {
    // Key pair generation (uses the OS RNG).
    let (dk, ek) = MlKem512::generate_keypair();

    // Encapsulator "encrypts" a fresh random shared secret to the public key,
    // yielding a ciphertext and the shared secret on the sender's side.
    let (ct, secret_sender) = ek.encapsulate();

    // Decapsulator recovers the exact same shared secret from the ciphertext.
    let secret_receiver = dk.decapsulate(&ct);
    assert_eq!(secret_sender, secret_receiver);
}

mod acvp {
    use serde::{Deserialize, Serialize};

    #[derive(Deserialize, Serialize)]
    pub struct TestVectorFile {
        #[serde(rename = "testGroups")]
        pub test_groups: Vec<TestGroup>,
    }

    #[derive(Deserialize, Serialize)]
    pub struct TestGroup {
        #[serde(rename = "tgId")]
        pub id: usize,

        #[serde(rename = "parameterSet")]
        pub parameter_set: ParameterSet,

        pub tests: Vec<TestCase>,
    }

    #[derive(Deserialize, Serialize)]
    pub enum ParameterSet {
        #[serde(rename = "ML-KEM-512")]
        MlKem512,

        #[serde(rename = "ML-KEM-768")]
        MlKem768,

        #[serde(rename = "ML-KEM-1024")]
        MlKem1024,
    }

    #[derive(Deserialize, Serialize)]
    pub struct TestCase {
        #[serde(rename = "tcId")]
        pub id: usize,

        #[serde(with = "hex::serde")]
        pub z: Vec<u8>,

        #[serde(with = "hex::serde")]
        pub d: Vec<u8>,

        #[serde(with = "hex::serde")]
        pub ek: Vec<u8>,

        #[serde(with = "hex::serde")]
        pub dk: Vec<u8>,
    }
}

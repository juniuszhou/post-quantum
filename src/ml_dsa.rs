/*
implement the ML-DSA scheme from the paper:
"ML-DSA: A Multi-Level Digital Signature Algorithm"
by P. O'Malley, S. Goldwasser, and M. Bellare
https://eprint.iacr.org/2000/071.pdf

all implementations should be in Rust.
*/

pub struct MLDSAParams {
    pub q: i64,
    pub g: i64,
    pub h: i64,
    pub k: i64,
}

pub struct MLDSAPublicKey {
    pub y: i64,
}

#[cfg(test)]
mod tests;

mod call_ml_kem;

fn main() {
    println!("=== Post-Quantum ML-KEM Demo ===\n");
    let (pk, sk) = call_ml_kem::call_ml_kem();
    println!("=== Key Serialization ===");
    println!("Public key ({} bytes): {:02x?}", pk.len(), pk);
    println!("Secret key ({} bytes): {:02x?}", sk.len(), sk);
}

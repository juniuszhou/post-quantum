use k256::ecdsa::hazmat;
use k256::ecdsa::signature::{Signer, Verifier};
use k256::ecdsa::{Signature, SigningKey, VerifyingKey};
use k256::elliptic_curve::ops::Reduce;
use k256::{FieldBytes, NonZeroScalar, Scalar, Secp256k1, U256};
use sha2::{Digest, Sha256};

#[test]
fn test_ecdsa() {
    let mut rng = rand::thread_rng();
    // private key is a random number
    let private_key = SigningKey::random(&mut rng);
    // public key is the point on the curve, from the private key by multiplying the generator point
    let public_key = VerifyingKey::from(&private_key);

    let message = b"Hello, world!";
    /*
        1. 预处理
    - 计算消息哈希 e = H(message)，截断为 n 的 bit 长度（n 是曲线阶）。
    n 是一个接近于 2^256 的数，256 是椭圆曲线的比特长度。
    2. 核心签名步骤
    1. 选择一个随机临时密钥 k ∈ [1, n-1]   ← 关键！必须每次不同且保密
    2. 计算椭圆曲线点 R = k * G
    3. r = R.x mod n      R.x is the x coordinate of the point R    （若 r == 0，重新选 k）
    4. s = k⁻¹ * (e + r·d) mod n   （d 是私钥） 这些都是普通的数学运算，没有椭圆曲线的特殊性。
    5. 若 s == 0，重新选 k
    签名结果为 (r, s)，即 Signature 类型的两个部分。
    3. 安全要点
    - k 保密：若 k 泄露，任何人都能从 s = k⁻¹(e + r·d) 解出私钥 d。
    - k 不可复用：两个不同消息用同一 k，同样能解出私钥（索尼 PS3 私钥即因此泄露）。
    - 随机性要求高：现代实现会用 RFC 6979 确定性 k（由私钥 + 消息哈希派生），避免 RNG 弱点。

    4. 验证端（验签）
    1. 计算 e = H(message)
    2. w = s⁻¹ mod n
    3. u₁ = e·w mod n,  u₂ = r·w mod n
    4. P = u₁·G + u₂·Q     （Q = d·G 是公钥）
    5. 若 P.x mod n == r，则签名有效
     */

    let signature: Signature = private_key.sign(message);
    let verified = public_key.verify(message, &signature).is_ok();

    assert!(verified);
}

#[test]
fn test_recover_private_key_from_duplicated_r() {
    /*
    If the random number k is the same for two different messages, the signature will be the same.
    This means that the attacker can recover the private key from the duplicated signature.
    The test is to simulate this scenario and recover the private key.

    ECDSA signature:  s = k⁻¹(z + r·d) mod n
        k = nonce (must be secret & never reused)
        z = SHA-256(message) mod n
        r = x-coordinate of k·G
        d = private key

    If the same k (hence same r) is used for two messages z1, z2:
        k·s1 = z1 + r·d
        k·s2 = z2 + r·d
    Subtract the two equations to eliminate d:
        k(s1 - s2) = z1 - z2   ⇒   k = (z1 - z2)·(s1 - s2)⁻¹
    Then plug k back in to recover the private key:
        d = (k·s1 - z1)·r⁻¹
    */
    let mut rng = rand::thread_rng();
    // private key is a random number
    let private_key = SigningKey::random(&mut rng);
    // public key is the point on the curve, from the private key by multiplying the generator point
    let public_key = VerifyingKey::from(&private_key);

    let msg1 = b"Hello, world!";
    let msg2 = b"Hello, world! (again)";

    // message hashes reduced into the scalar field (what ECDSA calls z)
    let h1: FieldBytes = Sha256::digest(msg1);
    let h2: FieldBytes = Sha256::digest(msg2);
    let z1 = Scalar::reduce(U256::from_be_slice(&h1));
    let z2 = Scalar::reduce(U256::from_be_slice(&h2));

    // BUG: the same nonce k is reused for two different messages.
    let k = *NonZeroScalar::random(&mut rng);

    // d is the private key as a scalar
    let d = private_key.as_nonzero_scalar();

    // sign both messages with the same k -> identical r
    let (sig1, _) = hazmat::sign_prehashed::<Secp256k1, Scalar>(d, k, &h1).unwrap();
    let (sig2, _) = hazmat::sign_prehashed::<Secp256k1, Scalar>(d, k, &h2).unwrap();

    // the duplicated r is exactly what leaks the key
    let (r1, s1_nz) = sig1.split_scalars();
    let (r2, s2_nz) = sig2.split_scalars();
    assert_eq!(*r1, *r2, "same k must yield the same r");
    let r: Scalar = *r1;
    let s1: Scalar = *s1_nz;
    let s2: Scalar = *s2_nz;

    // 1. recover the nonce: k = (z1 - z2)·(s1 - s2)⁻¹ mod n
    let recovered_k = (z1 - z2) * (s1 - s2).invert().unwrap();
    assert_eq!(recovered_k, k);

    // 2. recover the private key: d = (k·s1 - z1)·r⁻¹ mod n
    let recovered_d = (recovered_k * s1 - z1) * r.invert().unwrap();
    assert_eq!(recovered_d.to_bytes(), private_key.to_bytes());

    // the recovered key is a fully functional signing key
    let recovered_key = SigningKey::from_bytes(&recovered_d.to_bytes()).unwrap();
    assert_eq!(recovered_key.to_bytes(), private_key.to_bytes());

    let signature: Signature = recovered_key.sign(msg1);
    assert!(public_key.verify(msg1, &signature).is_ok());
}

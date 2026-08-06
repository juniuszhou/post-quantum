use k256::ecdsa::signature::{Signer, Verifier};
use k256::ecdsa::{Signature, SigningKey, VerifyingKey};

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

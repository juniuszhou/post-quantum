// use getrandom to generate random value
fn main() {
    let mut buf = [0u8; 32];
    getrandom::getrandom(&mut buf).expect("failed to get random bytes");
    // println!("{:?}", buf);

    let convert =
        |a: &[i32]| -> Option<Vec<i32>> { a.iter().copied().filter(|&item| item > 10).collect() };

    let a = [1, 11, 21, 454, 32, 100];
    let b = convert(&a);
    println!("{:?}", b);
}

//! `smmla` (FEAT_I8MM): the words of the system assembler (Apple clang, `-arch arm64`,
//! `-march=armv8.6-a+i8mm`).
use a64::*;

fn words(f: impl FnOnce(&mut Asm)) -> Vec<u32> {
    let mut a = Asm::new();
    f(&mut a);
    a.finish()
        .unwrap()
        .bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

#[test]
fn smmla_vector() {
    let w = words(|a| {
        a.smmla(v(0).s4(), v(1).b16(), v(2).b16());
        a.smmla(v(31).s4(), v(17).b16(), v(9).b16());
    });
    assert_eq!(w, [0x4e82_a420, 0x4e89_a63f]);
}

#[test]
fn smmla_decodes() {
    assert_eq!(
        decode(0x4e89_a63f).map(|i| i.text).as_deref(),
        Some("smmla v31.4s, v17.16b, v9.16b")
    );
    assert_eq!(
        decode(0x4e82_a420).map(|i| i.text).as_deref(),
        Some("smmla v0.4s, v1.16b, v2.16b")
    );
}

pub fn audit_native_w24_fixture(dir: &std::path::Path) -> bool {
    let schedules = akita::SCHEDULES.iter().find(|s| s.key_vars == 30).unwrap();
    let verifier =
        akita::verifier::Verifier::new_fresh(schedules, 24, schedules.fresh_prefixes).unwrap();
    let read = |n: &str| std::fs::read(dir.join(n)).unwrap();
    let mut xs = Vec::new();
    for v in read("point-value.bin").chunks_exact(16) {
        let w = |s: &[u8]| {
            pgl_arith::Fq::from_canonical(u64::from_le_bytes(s.try_into().unwrap())).unwrap()
        };
        xs.push(pgl_arith::E {
            re: w(&v[..8]),
            im: w(&v[8..]),
        });
    }
    let c = read("commitment.bin");
    let opening = akita::verifier::Opening {
        commitment: &c,
        point: &xs[..24],
        value: xs[24],
    };
    match verifier.verify_fresh(opening, &read("proof.bin"), &read("session.bin")) {
        Ok(()) => true,
        Err(CompressError::Rejected("the Akita opening fails")) => false,
        Err(err) => panic!("unexpected verifier error: {err:?}"),
    }
}

pub fn audit_prove_w24(dir: &std::path::Path) {
    use pgl_arith::{E, Fq};
    let schedules = akita::SCHEDULES.iter().find(|s| s.key_vars == 30).unwrap();
    let p = akita::prover::Prover::new(schedules).unwrap();
    let mut digits = alloc::vec![0_i8; 1 << 24];
    digits[0] = 1;
    let committed = p.commit_fresh_signed_witness(24, digits).unwrap();
    let mut raw = std::fs::read(dir.join("point-value.bin")).unwrap();
    let point: Vec<E> = raw[..384]
        .chunks_exact(16)
        .map(|b| {
            let f = |i| {
                Fq::from_canonical(u64::from_le_bytes(b[i..i + 8].try_into().unwrap())).unwrap()
            };
            E { re: f(0), im: f(8) }
        })
        .collect();
    let value = point.iter().fold(E::ONE, |v, x| v * (E::ONE - *x));
    raw.truncate(384);
    raw.extend(value.re.get().to_le_bytes());
    raw.extend(value.im.get().to_le_bytes());
    std::fs::write(dir.join("point-value.bin"), raw).unwrap();
    std::fs::write(dir.join("commitment.bin"), &committed.bytes).unwrap();
    let session = std::fs::read(dir.join("session.bin")).unwrap();
    let proof = p.open_fresh(committed, &point, value, &session).unwrap();
    std::fs::write(dir.join("proof.bin"), proof).unwrap();
}

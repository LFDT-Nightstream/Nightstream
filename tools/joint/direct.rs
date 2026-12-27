#[test]
fn verify_lean_fresh_opening() {
    let path = std::env::var_os("JOINT_REQUEST").unwrap();
    let read = |name| std::fs::read(std::path::Path::new(&path).join(name)).unwrap();
    let coords = read("coordinates.bin");
    assert_eq!(coords.len(), 23 * 16);
    let field = |s: &[u8]| Fq::from_canonical(u64::from_le_bytes(s.try_into().unwrap())).unwrap();
    let values: Vec<_> = coords
        .chunks_exact(16)
        .map(|s| E {
            re: field(&s[..8]),
            im: field(&s[8..]),
        })
        .collect();
    let (point, claimed) = values.split_at(22);
    let mut session = read("session.bin");
    let commitment = read("commitment.bin");
    let mut proof = read("opening.bin");
    let key = VerificationKey::new(&SEED, V1_BLOCKS).unwrap();
    let verifier = key.akita_fresh(22).unwrap();
    let check = |value, proof: &[u8], session: &[u8]| {
        verifier.verify_fresh(
            Opening {
                commitment: &commitment,
                point,
                value,
            },
            proof,
            session,
        )
    };
    check(claimed[0], &proof, &session).unwrap();
    assert!(check(claimed[0] + E::ONE, &proof, &session).is_err());
    session[0] ^= 1;
    assert!(check(claimed[0], &proof, &session).is_err());
    session[0] ^= 1;
    *proof.last_mut().unwrap() ^= 1;
    assert!(check(claimed[0], &proof, &session).is_err());
}

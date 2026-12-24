use super::*;

#[test]
fn lean_direct_split_samples() {
    let data = pgl_testvec::load_json("kernels.json");
    let case = pgl_testvec::Case(data["direct"].clone());
    let field = |word| E::from_base(Fq::from_canonical(word).unwrap());
    let weights: Vec<_> = case.words("weights").into_iter().map(field).collect();
    let powers = case.words("s");
    let chunk = extension::ExtChunk {
        len: 2 * weights.len(),
        all_bool: false,
        has_s: true,
        has_s_rows: Some(powers.iter().map(|&s| s != 0).collect()),
        mats: ["a", "b", "c", "s"]
            .map(|name| {
                Some(
                    case.words(name)
                        .into_iter()
                        .map(field)
                        .map(Secret::new)
                        .collect(),
                )
            })
            .into(),
    };
    let mut sums = SecretVec::zeros(11);
    let (moments, low) = sums.split_at_mut(8);
    extension::eval_ext_chunk_sparse(true, &[], &chunk, &weights, 0, moments, low);
    let shape = RoundShape {
        range3_pts: 0,
        range4_pts: 0,
        gate_pts: 8,
        low_pts: 3,
        points: 8,
        power_moments: true,
    };
    let actual = finish_round_sums(&sums, shape, E::ONE, E::ONE).declassify(Reason::RoundMessage);
    assert_eq!(
        actual,
        case.words("samples")
            .into_iter()
            .map(field)
            .collect::<Vec<_>>()
    );
    let quotient = Interp::new(7).coeffs(&actual);
    let tail = case
        .words("tail")
        .into_iter()
        .map(field)
        .collect::<Vec<_>>();
    assert_eq!(&quotient[1..], tail);
    let alpha = field(case.words("alpha")[0]);
    let claim = (E::ONE - alpha) * actual[0] + alpha * actual[1];
    let round = crate::compress::factored::unpack(&tail, alpha, claim);
    assert_eq!(
        round,
        case.words("message")
            .into_iter()
            .map(field)
            .collect::<Vec<_>>()
    );
}

#[test]
fn lean_direct_batch_rounds_and_values() {
    use crate::circuit::ccs::{Cell, shape::Profile};
    use crate::compress::key::{SEED, coordinates};
    use crate::folding::{Layout, Span};
    use crate::support::commitment::KeySpec;
    use crate::tests::{e, es, fq, row_ccs};
    use pgl_hash::{Duplex, Tag};

    fn draw(sponge: &mut Duplex) -> E {
        let mut pair = [Fq::ZERO; 2];
        sponge.squeeze(&mut pair);
        E {
            re: pair[0],
            im: pair[1],
        }
    }

    let data = pgl_testvec::load_json("kernels.json");
    let case = pgl_testvec::Case(data["direct_batch"].clone());
    let cell = |row, col| Cell {
        row,
        col,
        val: Fq::ONE,
    };
    let a = (0..8).map(|i| cell(i, i)).collect();
    let b = (0..8)
        .map(|i| cell(i, if i == 1 { 2 } else { 0 }))
        .collect();
    let c = (0..8)
        .map(|i| Cell {
            row: i,
            col: if i == 1 { 3 } else { i },
            val: if matches!(i, 5 | 7) {
                Fq::reduce(2)
            } else {
                Fq::ONE
            },
        })
        .collect();
    let s = vec![cell(5, 5), cell(7, 7)];
    let layout = Layout::from_spans(8, 4, 41, 5, &[Span::Lane; 3]).unwrap();
    let setup = LaneSetup::new(
        row_ccs(8, [a, b, c, s], 1),
        layout,
        Profile::V1,
        KeySpec::Seed(SEED),
    )
    .unwrap();
    let instances: Vec<_> = case
        .word_lists("assignments")
        .into_iter()
        .map(|cells| {
            let z = cells.into_iter().map(fq).map(Secret::new).collect();
            DirectFresh::new(&setup, z).unwrap()
        })
        .collect();
    let batch: Vec<_> = instances.iter().collect();
    assert_eq!(batch.len(), 3);
    let mut sponge = Duplex::new(Tag(case.e("tag").map(fq)));
    let alpha: Vec<_> = (0..setup.direct_fresh_rounds())
        .map(|_| draw(&mut sponge))
        .collect();
    let gamma = draw(&mut sponge);
    let beta = draw(&mut sponge);
    assert_eq!(alpha, es(&case, "alpha"));
    assert_eq!(gamma, e(&case, "gamma"));
    assert_eq!(beta, e(&case, "beta"));

    let words = |v: &[E]| v.iter().copied().map(coordinates).collect::<Vec<_>>();
    let mut messages = Vec::new();
    let mut wire = Vec::new();
    let (point, values) =
        DirectFresh::batched_sumcheck(&batch, &alpha, gamma, beta, &mut |full, tail| {
            messages.push(full.to_vec());
            wire.push(words(tail));
            for c in full {
                sponge.absorb(&[c.re, c.im]);
            }
            draw(&mut sponge)
        })
        .unwrap();
    assert_eq!(wire, case.e_lists("wire"));
    assert_eq!(
        messages.iter().map(|m| words(m)).collect::<Vec<_>>(),
        case.e_lists("messages")
    );
    assert_eq!(point, es(&case, "point"));
    let terminal: Vec<_> = values
        .into_iter()
        .map(|v| words(&v.declassify(Reason::Claims)))
        .collect();
    assert_eq!(terminal, case.e_lists("values"));
    assert_eq!(
        crate::compress::sumcheck::check(&messages, &point, E::ZERO).unwrap(),
        e(&case, "final")
    );
}

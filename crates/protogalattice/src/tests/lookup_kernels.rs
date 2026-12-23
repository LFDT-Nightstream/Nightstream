use super::*;
use pgl_testvec::Case;

fn field(word: u64) -> E {
    E::from_base(Fq::from_canonical(word).unwrap())
}

fn column(case: &Case, name: &str) -> Vec<E> {
    case.words(name).into_iter().map(field).collect()
}

#[test]
fn lean_scaled_rounds_across_split() {
    let data = pgl_testvec::load_json("kernels.json");
    let case = Case(data["scaled"].clone());
    let beta = column(&case, "beta");
    let point = column(&case, "point");
    let scaled = column(&case, "column");
    let codes: Vec<_> = (0..scaled.len())
        .map(|i| u16::try_from(i).unwrap())
        .collect();
    let lookup = LookupSlice {
        slice: Slice {
            offset: 0,
            vars: beta.len(),
        },
        beta: &beta,
        xi: field(case.u64("xi")),
        lambda: E::ZERO,
        inverse: vec![],
        scaled,
    };
    let mut tracker = ScaledTracker::new(&lookup, &codes, beta.len(), vec![]);
    assert_eq!(tracker.split as u64, case.u64("split"));
    let expected = case.word_lists("rounds");
    assert_eq!(expected.len(), beta.len());
    for (r, samples) in expected.iter().enumerate() {
        assert_eq!(
            tracker.eval_round(r, &beta).as_slice(),
            samples.iter().copied().map(field).collect::<Vec<_>>()
        );
        if r + 1 < beta.len() {
            let x = point[r];
            tracker.bind(r, x, &beta, &point[..=r], &codes, &lookup.scaled);
        }
    }
}

#[test]
fn lean_lookup_tail_rounds_and_restore() {
    let data = pgl_testvec::load_json("kernels.json");
    let case = Case(data["tail"].clone());
    let checks = column(&case, "checks");
    let point = column(&case, "point");
    let [lambda, inverse, scaled]: [E; 3] = column(&case, "constants").try_into().unwrap();
    let tail = LookupTail {
        offset: 1,
        beta_low: column(&case, "beta").try_into().unwrap(),
        check_sum: checks.iter().copied().fold(E::ZERO, |a, b| a + b),
        chunk_check: checks,
        lambda,
        inverse,
        scaled,
    };
    let expected = case.word_lists("rounds");
    assert_eq!(expected.len(), tail.beta_low.len());
    for (r, samples) in expected.iter().enumerate() {
        assert_eq!(
            tail.round(&point[..r]).as_slice(),
            samples.iter().copied().map(field).collect::<Vec<_>>()
        );
    }
    let mut output = vec![[E::ZERO; 4]; 2 * (tail.offset + tail.chunk_check.len())];
    tail.restore(&point, &mut output);
    assert_eq!(output[..2], [[E::ZERO; 4]; 2]);
    let restored: Vec<[E; 4]> = case
        .word_lists("restored")
        .into_iter()
        .map(|row| {
            let values: [u64; 4] = row.try_into().unwrap();
            values.map(field)
        })
        .collect();
    assert_eq!(&output[2..], restored);
}

#[test]
fn lean_main_messages() {
    struct Draws<'a>(core::slice::Iter<'a, E>);
    impl Rounds<4> for Draws<'_> {
        fn round(&mut self, _: &[E; 4]) -> E {
            *self.0.next().unwrap()
        }
    }

    let data = pgl_testvec::load_json("kernels.json");
    let case = Case(data["scaled"].clone());
    let beta = column(&case, "beta");
    let point = column(&case, "point");
    let claim = field(case.u64("claim"));
    let witness: Vec<_> = case
        .words("witness")
        .into_iter()
        .map(|x| Fq::from_canonical(x).unwrap())
        .collect();
    let codes: Vec<_> = case
        .words("codes")
        .into_iter()
        .map(|x| u16::try_from(x).unwrap())
        .collect();
    let lookup = || StructuredLookup {
        codes: &codes,
        slices: vec![LookupSlice {
            slice: Slice {
                offset: 0,
                vars: beta.len(),
            },
            beta: &beta,
            xi: field(case.u64("xi")),
            lambda: field(case.u64("lambda")),
            inverse: column(&case, "inverse"),
            scaled: column(&case, "scaled"),
        }],
    };
    let weights = vec![column(&case, "weights")];
    assert!(fast_path_block_vars(&witness, &weights, &lookup(), beta.len(), false).is_some());
    let fallback = prove_fallback(
        &mut Draws(point.iter()),
        &witness,
        weights.clone(),
        lookup(),
        claim,
        beta.len(),
        false,
        |_, _| {},
        &[],
    );
    let structured = prove_structured(
        &mut Draws(point.iter()),
        &witness,
        weights,
        lookup(),
        claim,
        beta.len(),
        false,
        |_, _| {},
        &[],
    );
    assert_eq!(fallback, structured);
    let (messages, draws, _) = structured;
    assert_eq!(draws, point);
    let expected: Vec<[E; 4]> = case
        .word_lists("messages")
        .into_iter()
        .map(|row| {
            let words: [u64; 4] = row.try_into().unwrap();
            words.map(field)
        })
        .collect();
    assert_eq!(messages, expected);
    super::super::check(&messages, &draws, claim).unwrap();
}

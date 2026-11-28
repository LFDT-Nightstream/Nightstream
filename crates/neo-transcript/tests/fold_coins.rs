use neo_math::F;
use neo_transcript::{fold_domain_chunk_v1_2, Poseidon2Transcript};
use p3_field::{PrimeCharacteristicRing, PrimeField64};

const RATE: usize = 12;

fn pair(state: &[F; 16], pair: usize) -> [F; 2] {
    [state[2 * pair], state[2 * pair + 1]]
}

#[test]
fn coins_walk_the_rate_pairs_and_refresh_after_the_sixth() {
    let mut transcript = Poseidon2Transcript::new_v1_2();
    transcript.absorb_v1_2(&fold_domain_chunk_v1_2());
    let first = transcript.state();

    for index in 0..RATE / 2 {
        let coin = transcript.read_coin_v1_2();
        assert_eq!(coin.value, pair(&first, index), "coin {index} reads pair {index}");
        assert_eq!(
            coin.absorbed_zero_chunk,
            index == RATE / 2 - 1,
            "only the sixth coin refreshes"
        );
    }

    let mut expected = Poseidon2Transcript::from_state_and_absorbed(first, 0);
    expected.absorb_v1_2(&[F::ZERO; RATE]);
    let second = transcript.state();
    assert_eq!(second, expected.state(), "the refresh absorbs one zero chunk");
    assert_ne!(second, first, "the seventh coin comes from a new state");

    let coin = transcript.read_coin_v1_2();
    assert_eq!(coin.value, pair(&second, 0));
    assert!(!coin.absorbed_zero_chunk);
}

#[test]
fn an_absorb_restarts_the_coins_at_pair_zero() {
    let mut transcript = Poseidon2Transcript::new_v1_2();
    transcript.absorb_v1_2(&fold_domain_chunk_v1_2());
    transcript.read_coin_v1_2();
    transcript.read_coin_v1_2();

    transcript.absorb_v1_2(&[F::ONE]);
    let state = transcript.state();
    let coin = transcript.read_coin_v1_2();
    assert_eq!(
        coin.value,
        pair(&state, 0),
        "the first coin after an absorb reads pair 0"
    );
    assert!(!coin.absorbed_zero_chunk);
}

#[test]
fn an_absorb_adds_rate_blocks_and_preserves_the_cursor_for_empty_input() {
    use neo_ccs::crypto::poseidon2::permute_state;

    let words: [F; 25] = std::array::from_fn(|i| F::new(F::ORDER_U64 - 1 - i as u64));
    for len in [0, 1, 11, 12, 13, 24, 25] {
        let mut transcript = Poseidon2Transcript::new_v1_2();
        transcript.absorb_v1_2(&fold_domain_chunk_v1_2());
        transcript.read_coin_v1_2();
        let mut expected = transcript.state();
        for chunk in words[..len].chunks(RATE) {
            for (lane, &word) in expected.iter_mut().zip(chunk) {
                *lane += word;
            }
            expected = permute_state(expected);
        }
        transcript.absorb_v1_2(&words[..len]);
        assert_eq!(transcript.state(), expected);
        assert_eq!(
            transcript.read_coin_v1_2().value,
            pair(&expected, usize::from(len == 0))
        );
    }
}

//! Lean `Lifecycle.RandomOracle.Schedule.pieces`, `Schedule.pieces_alike`.

use std::fs;
use std::path::PathBuf;

use neo_math::Fq;
use nightstream_fprime::{derive_light_transcript, derive_refresh_transcript, COMMITMENT_WORDS, PUBLIC_WORDS};
use p3_field::{PrimeCharacteristicRing, PrimeField64};
use serde_json::Value;

struct Transcript {
    commitment: Vec<u64>,
    public_input: Vec<u64>,
    children: Vec<u64>,
    rounds: Vec<Vec<[u64; 2]>>,
    output: Vec<u64>,
    challenges: Vec<Vec<u64>>,
    state: Vec<u64>,
}

fn words(value: &Value) -> Vec<u64> {
    let words = value.as_array().expect("words").iter();
    words.map(|word| word.as_u64().expect("u64")).collect()
}

fn lean(index: usize, domain: &[u8]) -> Transcript {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../formal/nightstream-fprime/artifacts/nightstream-fprime-encoding-parity-v1.json");
    let file: Value = serde_json::from_slice(&fs::read(path).expect("Lean encoding file")).expect("JSON");
    assert_eq!(file[0].as_u64(), Some(1), "Lean encoding schema");
    let transcript = &file[2][index];
    let pieces = transcript[0].as_array().expect("pieces");
    let absorb = |piece: &Value| {
        assert_eq!(piece[0].as_u64(), Some(0), "an absorb");
        words(&piece[1])
    };
    let reads = |piece: &Value| {
        assert_eq!(piece[0].as_u64(), Some(1), "reads");
        piece[1].as_u64().expect("count") as usize
    };
    let domain_chunk = neo_transcript::domain_chunk_v1_2(domain).map(|word| word.as_canonical_u64());
    assert_eq!(absorb(&pieces[0]), domain_chunk);
    let mut light_coins = Vec::new();
    if domain == nightstream_fprime::LIGHT_DOMAIN {
        let mut sponge = neo_transcript::Poseidon2Transcript::new_v1_2();
        let mut addresses = Vec::new();
        let mut prefix = 0;
        for piece in pieces {
            match piece[0].as_u64().unwrap() {
                0 => {
                    let fields: Vec<_> = absorb(piece).into_iter().map(Fq::from_u64).collect();
                    sponge.absorb_v1_2(&fields);
                    prefix += fields.len().div_ceil(neo_ccs::crypto::poseidon2::RATE);
                }
                1 => {
                    for _ in 0..reads(piece) {
                        addresses.push(prefix);
                        let coin = sponge.read_coin_v1_2();
                        light_coins.push(coin.value.map(|word| word.as_canonical_u64()));
                        prefix += usize::from(coin.absorbed_zero_chunk);
                    }
                }
                kind => panic!("unknown transcript piece {kind}"),
            }
        }
        addresses.push(prefix);
        assert_eq!(addresses.len(), 58);
        addresses.dedup();
        assert_eq!(addresses.len(), 34);
        assert_eq!(
            sponge
                .state()
                .map(|word| word.as_canonical_u64())
                .as_slice(),
            words(&transcript[2])
        );
    }
    let statement = absorb(&pieces[1]);
    let round_count = reads(&pieces[2]) - 1;
    assert_eq!(pieces.len(), 3 + 2 * round_count + 1);
    let rounds = (0..round_count)
        .map(|round| {
            assert_eq!(reads(&pieces[4 + 2 * round]), 1);
            let coefficients = absorb(&pieces[3 + 2 * round]);
            coefficients
                .chunks(2)
                .map(|pair| [pair[0], pair[1]])
                .collect()
        })
        .collect();
    let public_input = statement[4 + COMMITMENT_WORDS..4 + COMMITMENT_WORDS + PUBLIC_WORDS].to_vec();
    let fields: Vec<Fq> = public_input
        .iter()
        .map(|&word| Fq::from_u64(word))
        .collect();
    let prior = neo_transcript::prior_digest_v1_2(&fields).map(|word| word.as_canonical_u64());
    assert_eq!(statement[..4], prior, "the prior digest of the public input");
    let transcript = Transcript {
        commitment: statement[4..4 + COMMITMENT_WORDS].to_vec(),
        public_input,
        children: statement[4 + COMMITMENT_WORDS + PUBLIC_WORDS..].to_vec(),
        rounds,
        output: absorb(pieces.last().expect("the output")),
        challenges: transcript[1]
            .as_array()
            .expect("challenges")
            .iter()
            .map(words)
            .collect(),
        state: words(&transcript[2]),
    };
    if domain == nightstream_fprime::LIGHT_DOMAIN {
        let derive = |rounds: &[Vec<[u64; 2]>]| {
            derive_light_transcript(
                &transcript.commitment,
                &transcript.public_input,
                rounds,
                &transcript.output,
            )
            .unwrap()
        };
        let original = derive(&transcript.rounds);
        assert_eq!(original.round_point(), &light_coins[round_count + 1..]);
        assert_eq!(original, derive(&transcript.rounds));
        let mut changed = transcript.rounds.clone();
        let middle = changed.len() / 2;
        changed[middle][0][0] ^= 1;
        let other = derive(&changed);
        assert_eq!(original.round_point()[..middle], other.round_point()[..middle]);
        assert_ne!(original.round_point()[middle], other.round_point()[middle]);
        assert_ne!(original.outgoing_state(), other.outgoing_state());
    }
    transcript
}

fn other_lengths(words: &[u64]) -> [Vec<u64>; 2] {
    [words[..words.len() - 1].to_vec(), [words, &[0]].concat()]
}

fn check(
    transcript: &Transcript,
    derive: impl Fn(&[u64], &[u64], &[u64], &[Vec<[u64; 2]>], &[u64]) -> Option<Derived>,
) {
    let Transcript {
        commitment,
        public_input,
        children,
        rounds,
        output,
        ..
    } = transcript;
    let (round_point, state) = derive(commitment, public_input, children, rounds, output).expect("the Lean lengths");
    assert_eq!(state.to_vec(), transcript.state);
    assert_eq!(transcript.challenges.len(), 2);
    assert_eq!(round_point[0].to_vec(), transcript.challenges[0]);
    assert_eq!(round_point[rounds.len() - 1].to_vec(), transcript.challenges[1]);

    for other in other_lengths(commitment) {
        assert!(derive(&other, public_input, children, rounds, output).is_none());
    }
    for other in other_lengths(public_input) {
        assert!(derive(commitment, &other, children, rounds, output).is_none());
    }
    for other in other_lengths(output) {
        assert!(derive(commitment, public_input, children, rounds, &other).is_none());
    }
    let mut fewer = rounds.clone();
    fewer.pop();
    let mut more = rounds.clone();
    more.push(rounds[0].clone());
    let mut shorter = rounds.clone();
    shorter[0].pop();
    let mut longer = rounds.clone();
    longer[0].push([0, 0]);
    for other in [fewer, more, shorter, longer] {
        assert!(derive(commitment, public_input, children, &other, output).is_none());
    }
}

type Derived = (Vec<[u64; 2]>, [u64; 16]);

#[test]
fn the_light_transcript_absorbs_the_lean_pieces() {
    let transcript = lean(0, nightstream_fprime::LIGHT_DOMAIN);
    assert!(transcript.children.is_empty());
    check(&transcript, |commitment, public_input, _, rounds, output| {
        let derived = derive_light_transcript(commitment, public_input, rounds, output).ok()?;
        Some((derived.round_point().to_vec(), derived.outgoing_state()))
    });
}

#[test]
fn the_refresh_transcript_absorbs_the_lean_pieces() {
    let transcript = lean(1, nightstream_fprime::REFRESH_DOMAIN);
    check(&transcript, |commitment, public_input, children, rounds, output| {
        let derived = derive_refresh_transcript(commitment, public_input, children, rounds, output).ok()?;
        Some((derived.round_point().to_vec(), derived.outgoing_state()))
    });
    for other in other_lengths(&transcript.children) {
        let Transcript {
            commitment,
            public_input,
            rounds,
            output,
            ..
        } = &transcript;
        assert!(derive_refresh_transcript(commitment, public_input, &other, rounds, output).is_err());
    }
}

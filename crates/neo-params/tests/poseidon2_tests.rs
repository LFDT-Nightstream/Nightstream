use neo_params::nightstream_p64_k14::Q;
use neo_params::poseidon2::{CAPACITY, DIGEST_LEN, RATE, WIDTH};
use num_bigint::BigUint;

#[test]
fn sponge_shape_is_consistent() {
    assert_eq!(WIDTH, 16);
    assert_eq!(CAPACITY, 4);
    assert_eq!(RATE + CAPACITY, WIDTH);
    assert_eq!(DIGEST_LEN, CAPACITY);
}

#[test]
fn classical_duplex_transfer_budget() {
    let q = BigUint::from(Q);
    let deployed = q.pow(CAPACITY as u32);
    let numerator = |log_calls: u32| BigUint::from(25u32) << (2 * log_calls);
    assert!((numerator(61) << 128u32) < deployed);
    assert!((numerator(62) << 128u32) > deployed);
    assert!(numerator(126) > deployed);

    let five_lanes = q.pow(5);
    assert!(((30u32 * numerator(128)) << 54u32) < five_lanes);
}

#[test]
fn one_shared_digest_table_can_keep_four_output_lanes() {
    let range = BigUint::from(Q).pow(DIGEST_LEN as u32);
    let work = BigUint::from(1u32) << 128usize;
    let calls = work + (BigUint::from(1u32) << 64usize);
    let draws = &calls + 2u32;
    let half = &draws / 2u32;
    assert_eq!(2u32 * &half, draws);
    assert!(draws <= range);
    assert!(&calls * (&calls - 1u32) > range);

    let batch_denominator = 2u32 * &range;
    let first = &half * &half;
    let second = 3u32 * &first;
    assert!(second < batch_denominator);
    let distinct = (&batch_denominator - first) * (&batch_denominator - second);
    let denominator = &batch_denominator * &batch_denominator;
    assert!(1_000_000u32 * (&denominator - distinct) < 453_126u32 * denominator);
}

#[test]
fn separate_collision_finders_require_the_wider_hash_and_a_replay_limit() {
    let q = BigUint::from(Q);
    let work = BigUint::from(1u32) << 128usize;
    let calls = work + (BigUint::from(1u32) << 64usize);
    let charge = |n: &BigUint, capacity: u32, outputs: u32| {
        let capacity_space = q.pow(capacity);
        let output_space = q.pow(outputs);
        let denominator = 2u32 * &output_space * &capacity_space;
        let square = n * n;
        let birthday_numerator = (n + 2u32).pow(2) * capacity_space;
        let sponge_numerator = 2u32 * &square * output_space;
        let finders = 3u32 * 30 + 2 + 1;
        let transfer_weight = 25u32 * (30 + 1) + 1;
        let numerator = finders * (birthday_numerator + &sponge_numerator) + transfer_weight * sponge_numerator;
        (numerator, denominator)
    };
    let candidate = CAPACITY as u32 + 1;
    let (n, d) = charge(&calls, candidate, DIGEST_LEN as u32 + 1);
    assert!((n << 54usize) < d);
    for (capacity, outputs) in [(candidate, DIGEST_LEN as u32), (CAPACITY as u32, candidate)] {
        let (n, d) = charge(&calls, capacity, outputs);
        assert!(2u32 * n > d);
    }
    let (n, d) = charge(&(BigUint::from(1u32) << 154usize), candidate, candidate);
    assert!(4u32 * n < d);
    let (n, d) = charge(&(BigUint::from(1u32) << 155usize), candidate, candidate);
    assert!(2u32 * n > d);

    let full_cost = (BigUint::from(2u32) << 128usize) + (BigUint::from(1u32) << 64usize);
    let (n, d) = charge(&(35_487_115u32 * &full_cost), candidate, candidate);
    assert!(4u32 * n < d);
    let (n, d) = charge(&(35_487_116u32 * full_cost), candidate, candidate);
    assert!(4u32 * n >= d);

    let half_budget = BigUint::from(1u32) << 127usize;
    let cutoff = 2u32 * (7u32 * &half_budget + 124u32);
    let full_replay_calls = cutoff * half_budget;
    let quadratic_calls = BigUint::from(1u32) << 256usize;
    assert!(full_replay_calls > quadratic_calls);
    let eight_lanes = q.pow(8);
    assert!(quadratic_calls.pow(2) > eight_lanes);
    assert!((&quadratic_calls + 2u32).pow(2) > eight_lanes);
    const { assert!(9 + 9 > WIDTH) };
    let (n, d) = charge(&(BigUint::from(1u32) << 269usize), 9, 9);
    assert!((n << 28usize) < d);
}

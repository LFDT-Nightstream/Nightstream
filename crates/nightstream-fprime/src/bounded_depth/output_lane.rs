use crate::package::{Entries, PackageError};
use neo_math::Fq;

const WIDTH: usize = neo_ccs::crypto::poseidon2::WIDTH;

fn coefficient(lane: usize, input: usize) -> u64 {
    let local = lane % 4;
    let column = input % 4;
    let weight = if column == local {
        2
    } else if column == (local + 1) % 4 {
        3
    } else {
        1
    };
    if lane / 4 == input / 4 {
        weight + weight
    } else {
        weight
    }
}

pub(super) fn output_lane(first: usize, lane: usize, width: usize) -> Result<Entries, PackageError> {
    if lane >= WIDTH || width < WIDTH || first > width - WIDTH {
        return Err(PackageError::Malformed("matrix sparse column"));
    }
    let mut entries = Vec::with_capacity(WIDTH);
    let mut input = 0;
    while input < WIDTH {
        entries.push((first + input, Fq::new(coefficient(lane, input))));
        input += 1;
    }
    Ok(entries)
}

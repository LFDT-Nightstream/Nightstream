#[cfg(feature = "prover")]
use alloc::vec;
use alloc::vec::Vec;

pub(super) fn switch_count(wires: usize) -> u64 {
    if wires < 2 {
        return 0;
    }
    let wires = wires as u64;
    let depth = (wires - 1).ilog2() + 1;
    wires * u64::from(depth) - (1 << depth) + 1
}

// A. Waksman, A Permutation Network, JACM 15(1), 1968.
pub(super) fn network<T: Clone>(wires: &[T], switch: &mut impl FnMut(T, T) -> (T, T)) -> Vec<T> {
    if wires.len() < 2 {
        return wires.to_vec();
    }
    let (pairs, remaining) = wires.as_chunks::<2>();
    let (mut top, bottom): (Vec<_>, Vec<_>) = pairs
        .iter()
        .map(|[a, b]| switch(a.clone(), b.clone()))
        .unzip();
    top.extend_from_slice(remaining);
    let mut top = network(&top, switch).into_iter();
    let mut bottom = network(&bottom, switch).into_iter();
    let mut output = Vec::with_capacity(wires.len());
    for (a, b) in top
        .by_ref()
        .zip(bottom.by_ref())
        .take((wires.len() - 1) / 2)
    {
        let (left, right) = switch(a, b);
        output.extend([left, right]);
    }
    output.extend(top);
    output.extend(bottom);
    output
}

#[cfg(feature = "prover")]
pub(super) fn controls(destination: &[usize], route: &mut Vec<usize>) {
    let n = destination.len();
    if n < 2 {
        return;
    }
    let mut source = vec![0; n];
    for (i, &j) in destination.iter().enumerate() {
        source[j] = i;
    }
    let mut side = vec![None; n];
    let fixed_top = source[(n - 1) & !1];
    for start in core::iter::once(fixed_top).chain(0..n) {
        if side[start].is_some() {
            continue;
        }
        let mut stack = vec![(start, 0)];
        while let Some((input, bank)) = stack.pop() {
            if let Some(previous) = side[input] {
                debug_assert_eq!(previous, bank);
                continue;
            }
            side[input] = Some(bank);
            let paired_input = input ^ 1;
            if paired_input < n {
                stack.push((paired_input, bank ^ 1));
            }
            let paired_output = destination[input] ^ 1;
            if paired_output < n {
                stack.push((source[paired_output], bank ^ 1));
            }
        }
    }
    route.extend((0..n / 2).map(|i| side[2 * i].expect("every input is assigned a side")));
    for bank in 0..2 {
        let sub: Vec<_> = destination
            .iter()
            .zip(&side)
            .filter(|(_, side)| **side == Some(bank))
            .map(|(j, _)| j / 2)
            .collect();
        controls(&sub, route);
    }
    route.extend(
        (0..(n - 1) / 2).map(|i| side[source[2 * i]].expect("every output is assigned a side")),
    );
}

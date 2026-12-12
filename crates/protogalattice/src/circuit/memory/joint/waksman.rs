#[cfg(feature = "prover")]
use alloc::vec;
use alloc::vec::Vec;

fn full_count(wires: usize) -> u64 {
    if wires < 2 {
        return 0;
    }
    let wires = wires as u64;
    let depth = (wires - 1).ilog2() + 1;
    wires * u64::from(depth) - (1 << depth) + 1
}

// DR-038, JointMask.lean: Waksman.outside and Waksman.child.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct OutputMask {
    wires: usize,
    first_omitted: usize,
    past_omitted: usize,
}

impl OutputMask {
    pub(super) fn new(slots: usize, rom: usize, ram: usize) -> Self {
        Self {
            wires: slots + rom + ram,
            first_omitted: slots,
            past_omitted: slots + rom,
        }
    }

    fn required(self, i: usize) -> bool {
        i < self.first_omitted || self.past_omitted <= i
    }

    fn has_required(self) -> bool {
        self.past_omitted - self.first_omitted < self.wires
    }

    fn active(self) -> bool {
        self.wires >= 2 && self.has_required()
    }

    fn merges(self) -> usize {
        (self.wires - 1) / 2
    }

    fn paired_gap(self) -> core::ops::Range<usize> {
        let pairs = self.merges();
        self.first_omitted.div_ceil(2).min(pairs)..(self.past_omitted / 2).min(pairs)
    }

    fn child(self, bank: usize) -> Self {
        let bypass = 2 * self.merges() + bank;
        let gap = self.paired_gap();
        let start = gap.start + usize::from(bypass < self.first_omitted);
        let end = gap.end + usize::from(bypass < self.past_omitted);
        Self {
            wires: (self.wires + 1 - bank) / 2,
            first_omitted: start.min(end),
            past_omitted: end,
        }
    }

    pub(super) fn switch_count(self) -> u64 {
        if !self.active() {
            return 0;
        }
        if self.first_omitted == self.past_omitted {
            return full_count(self.wires);
        }
        let stages = self.wires / 2 + self.merges() - self.paired_gap().len();
        stages as u64 + self.child(0).switch_count() + self.child(1).switch_count()
    }

    pub(super) fn retain<T>(self, wires: &[T]) -> impl Iterator<Item = &T> {
        wires[..self.first_omitted]
            .iter()
            .chain(&wires[self.past_omitted..])
    }
}

// A. Waksman, A Permutation Network, JACM 15(1), 1968. JointPrune.lean: Waksman.select.
pub(super) fn network<T: Clone>(
    wires: &[T],
    outputs: OutputMask,
    switch: &mut impl FnMut(T, T, bool) -> (T, T),
) -> Vec<T> {
    debug_assert_eq!(wires.len(), outputs.wires);
    if !outputs.active() {
        return wires.to_vec();
    }
    let (pairs, remaining) = wires.as_chunks::<2>();
    let lower = outputs.child(1);
    let (mut top, bottom): (Vec<_>, Vec<_>) = pairs
        .iter()
        .map(|[a, b]| switch(a.clone(), b.clone(), lower.has_required()))
        .unzip();
    top.extend_from_slice(remaining);
    let mut top = network(&top, outputs.child(0), switch).into_iter();
    let mut bottom = network(&bottom, lower, switch).into_iter();
    let mut output = Vec::with_capacity(wires.len());
    let gap = outputs.paired_gap();
    for (j, (a, b)) in top
        .by_ref()
        .zip(bottom.by_ref())
        .take(outputs.merges())
        .enumerate()
    {
        let (left, right) = if gap.contains(&j) {
            (a, b)
        } else {
            switch(a, b, outputs.required(2 * j + 1))
        };
        output.extend([left, right]);
    }
    output.extend(top);
    output.extend(bottom);
    output
}

#[cfg(feature = "prover")]
pub(super) fn controls(destination: &[usize], outputs: OutputMask, route: &mut Vec<usize>) {
    let n = destination.len();
    if !outputs.active() {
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
        controls(&sub, outputs.child(bank), route);
    }
    let gap = outputs.paired_gap();
    route.extend(
        (0..outputs.merges())
            .filter(|j| !gap.contains(j))
            .map(|i| side[source[2 * i]].expect("every output is assigned a side")),
    );
}

//! Experimental frame-relative operands; see decisions/wasm-explicit-add-operands.md.
use crate::layout::*;
use crate::tagged_r1cs_builder::WasmTaggedR1csBuilder;
use crate::{WasmMemoryId, WasmOpcode};
use neo_application::{MemoryPortActivation, MemorySpec};
use neo_math::F;
use p3_field::PrimeCharacteristicRing;
use std::collections::{BTreeMap, BTreeSet};

/// Experimental encoding: source B holds a frame offset or 12-bit two's-complement bits.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BinaryOperands {
    pub source_a: u16,
    pub source_b: u16,
    pub destination: u16,
    pub immediate: bool,
    pub stack_delta: i8,
}

impl BinaryOperands {
    pub fn packed(self) -> Result<u32, String> {
        if self.source_a >= 1024
            || self.source_b >= 4096
            || self.destination >= 1024
            || !(-2..=1).contains(&self.stack_delta)
        {
            return Err("binary operands exceed 10/12/10-bit fields or stack delta -2..=1".into());
        }
        Ok(u32::from(self.source_a) | (u32::from(self.source_b) << 10) | (u32::from(self.destination) << 22))
    }
    pub fn immediate_value(self) -> Option<u32> {
        self.immediate
            .then(|| (((self.source_b as i32) << 20) >> 20) as u32)
    }
    pub fn header_bits(self) -> Result<u32, String> {
        self.packed()?;
        Ok((1 << 18) | (u32::from(self.immediate) << 19) | (((self.stack_delta + 2) as u32) << 20))
    }
}

pub(crate) const OPCODES: &[WasmOpcode] = &[
    WasmOpcode::I32Add,
    WasmOpcode::I32And,
    WasmOpcode::I32Or,
    WasmOpcode::I32Xor,
];

pub(crate) fn supports(opcode: WasmOpcode) -> bool {
    OPCODES.contains(&opcode)
}

fn selectors() -> impl Iterator<Item = usize> {
    OPCODES.iter().map(|&opcode| selector_col(opcode).unwrap())
}

pub(crate) fn ordinary_selectors(ops: impl IntoIterator<Item = WasmOpcode>) -> Vec<usize> {
    let ops: BTreeSet<_> = ops
        .into_iter()
        .map(|op| selector_col(op).unwrap())
        .collect();
    let registered: BTreeSet<_> = selectors().collect();
    let overlap = ops.intersection(&registered).count();
    assert!(
        overlap == 0 || overlap == registered.len(),
        "binary routing requires a complete opcode group"
    );
    let mut ordinary: Vec<_> = ops.difference(&registered).copied().collect();
    if overlap != 0 {
        ordinary.push(COL_BINARY_NORMAL);
    }
    ordinary
}

fn f(value: u64) -> F {
    F::from_u64(value)
}
fn weighted(bits: &[usize]) -> Vec<(usize, F)> {
    bits.iter()
        .enumerate()
        .map(|(i, &c)| (c, f(1 << i)))
        .collect()
}

pub(crate) fn constrain(b: &mut WasmTaggedR1csBuilder<'_>) {
    let bits: Vec<_> = crate::range_check::range_checked_bit_columns(COL_BINARY_PACKED)
        .unwrap()
        .collect();
    b.push_row(
        [(COL_BINARY_EXPLICIT, F::ONE)],
        std::iter::once((COL_ONE, F::ONE)).chain(selectors().map(|selector| (selector, -F::ONE))),
        [],
    );
    for col in [
        COL_BINARY_IMMEDIATE,
        COL_BINARY_DELTA_BITS[0],
        COL_BINARY_DELTA_BITS[1],
        COL_BINARY_PACKED,
    ] {
        b.push_row([(col, F::ONE)], [(COL_ONE, F::ONE), (COL_BINARY_EXPLICIT, -F::ONE)], []);
    }
    b.push_linear_zero(
        [(COL_BINARY_NORMAL, F::ONE), (COL_BINARY_EXPLICIT, F::ONE)]
            .into_iter()
            .chain(selectors().map(|selector| (selector, -F::ONE))),
    );
    b.push_linear_zero([
        (COL_BINARY_MEMORY_B, F::ONE),
        (COL_BINARY_IMMEDIATE, F::ONE),
        (COL_BINARY_EXPLICIT, -F::ONE),
    ]);
    b.push_linear_zero([
        (COL_BINARY_READ_B, F::ONE),
        (COL_BINARY_IMMEDIATE, F::ONE),
        (COL_STACK_READ_ACTIVE[1], -F::ONE),
    ]);
    b.push_row(
        [(COL_BINARY_EXPLICIT, F::ONE)],
        [
            (COL_BINARY_DELTA_BITS[0], F::ONE),
            (COL_BINARY_DELTA_BITS[1], f(2)),
            (COL_ONE, -F::ONE),
        ],
        [(COL_BINARY_STACK_CORRECTION, F::ONE)],
    );
    for (gate, address, bits) in [
        (COL_BINARY_EXPLICIT, COL_STACK_READ_ADDR_LO[0], &bits[..10]),
        (COL_BINARY_MEMORY_B, COL_STACK_READ_ADDR_LO[1], &bits[10..22]),
        (COL_BINARY_EXPLICIT, COL_STACK_WRITE0_ADDR_LO, &bits[22..]),
    ] {
        b.push_gated_linear_zero(
            gate,
            [(address, F::ONE), (COL_LOCALS_FBP_BEFORE, -f(2))]
                .into_iter()
                .chain(weighted(bits).into_iter().map(|(c, v)| (c, -f(2) * v))),
        );
    }
    b.push_gated_linear_zero(
        COL_BINARY_IMMEDIATE,
        [
            (COL_STACK_READ_VALUE_LO[1], F::ONE),
            (bits[21], -f((1_u64 << 32) - 4096)),
        ]
        .into_iter()
        .chain(weighted(&bits[10..22]).into_iter().map(|(c, v)| (c, -v))),
    );
    for ((original, explicit), ordinary) in route_gates().into_iter().zip(COL_BINARY_ORDINARY_ROUTES) {
        b.push_linear_zero([(ordinary, F::ONE), (explicit, F::ONE), (original, -F::ONE)]);
    }
}

pub(crate) fn assign(witness: &mut [F], descriptor: Option<BinaryOperands>) -> Result<(), String> {
    witness[COL_BINARY_NORMAL] = selectors().map(|selector| witness[selector]).sum();
    witness[COL_BINARY_READ_B] = witness[COL_STACK_READ_ACTIVE[1]];
    if let Some(d) = descriptor {
        let packed = d.packed()?;
        if witness[COL_BINARY_NORMAL] != F::ONE {
            return Err("explicit operands require a registered binary i32 row".into());
        }
        witness[COL_BINARY_EXPLICIT] = F::ONE;
        witness[COL_BINARY_NORMAL] = F::ZERO;
        witness[COL_BINARY_IMMEDIATE] = f(u64::from(d.immediate));
        witness[COL_BINARY_MEMORY_B] = F::ONE - witness[COL_BINARY_IMMEDIATE];
        witness[COL_BINARY_READ_B] = F::ONE - witness[COL_BINARY_IMMEDIATE];
        let delta = (d.stack_delta + 2) as u64;
        witness[COL_BINARY_DELTA_BITS[0]] = f(delta & 1);
        witness[COL_BINARY_DELTA_BITS[1]] = f(delta >> 1);
        witness[COL_BINARY_STACK_CORRECTION] = f(delta) - F::ONE;
        witness[COL_BINARY_PACKED] = f(u64::from(packed));
        witness[COL_PROGRAM_HEADER] += f(u64::from(d.header_bits()?));
        witness[COL_STACK_RMW] = F::ZERO;
        for gate in COL_STACK_SEPARATE {
            witness[gate] = F::ONE;
        }
        witness[COL_STACK_READ0_HI_ACTIVE] = F::ONE;
    }
    for ((original, explicit), ordinary) in route_gates().into_iter().zip(COL_BINARY_ORDINARY_ROUTES) {
        witness[ordinary] = witness[original] - witness[explicit];
    }
    Ok(())
}

pub(crate) fn extend_supports(supports: &mut BTreeMap<usize, BTreeSet<usize>>) {
    let registered: BTreeSet<_> = selectors().collect();
    for atoms in supports.values_mut() {
        let overlap = atoms.intersection(&registered).count();
        if overlap != 0 {
            atoms.retain(|atom| !registered.contains(atom));
            atoms.extend([COL_BINARY_NORMAL, COL_BINARY_MEMORY_B, COL_BINARY_IMMEDIATE]);
        }
    }
    for atom in [COL_BINARY_NORMAL, COL_BINARY_MEMORY_B, COL_BINARY_IMMEDIATE] {
        supports.insert(atom, BTreeSet::from([atom]));
    }
    supports.insert(
        COL_BINARY_EXPLICIT,
        BTreeSet::from([COL_BINARY_MEMORY_B, COL_BINARY_IMMEDIATE]),
    );
    supports
        .get_mut(&COL_STACK_RMW)
        .unwrap()
        .remove(&COL_BINARY_MEMORY_B);
    supports
        .get_mut(&COL_STACK_RMW)
        .unwrap()
        .remove(&COL_BINARY_IMMEDIATE);
    for gate in COL_STACK_SEPARATE
        .into_iter()
        .chain([COL_STACK_READ0_HI_ACTIVE])
    {
        supports
            .get_mut(&gate)
            .unwrap()
            .extend([COL_BINARY_MEMORY_B, COL_BINARY_IMMEDIATE]);
    }
    let mut read_b = supports[&COL_STACK_READ_ACTIVE[1]].clone();
    read_b.remove(&COL_BINARY_IMMEDIATE);
    supports.insert(COL_BINARY_READ_B, read_b);
    for ((original, _), ordinary) in route_gates().into_iter().zip(COL_BINARY_ORDINARY_ROUTES) {
        let mut atoms = supports[&original].clone();
        atoms.remove(&COL_BINARY_MEMORY_B);
        atoms.remove(&COL_BINARY_IMMEDIATE);
        supports.insert(ordinary, atoms);
    }
}

pub(crate) fn split_memory_ports(memories: &mut [MemorySpec<WasmMemoryId>]) {
    let stack = memories
        .iter_mut()
        .find(|m| m.id == WasmMemoryId::Stack)
        .unwrap();
    for port in &mut stack.ports {
        if port.activation == MemoryPortActivation::When(COL_STACK_READ_ACTIVE[1]) {
            port.activation = MemoryPortActivation::When(COL_BINARY_READ_B);
        }
    }
    stack.ports = stack
        .ports
        .iter()
        .flat_map(|port| {
            for ((original, explicit), ordinary) in route_gates().into_iter().zip(COL_BINARY_ORDINARY_ROUTES) {
                if port.activation == MemoryPortActivation::When(original) {
                    let mut old = port.clone();
                    old.activation = MemoryPortActivation::When(ordinary);
                    let mut new = port.clone();
                    new.activation = MemoryPortActivation::When(explicit);
                    return vec![old, new];
                }
            }
            vec![port.clone()]
        })
        .collect();
}

pub(crate) fn extend_exclusions(exclusions: &mut Vec<(usize, usize)>) {
    for ((original, _), ordinary) in route_gates().into_iter().zip(COL_BINARY_ORDINARY_ROUTES) {
        let inherited: Vec<_> = exclusions
            .iter()
            .filter_map(|&(a, b)| {
                if a == original {
                    Some((ordinary, b))
                } else if b == original {
                    Some((a, ordinary))
                } else {
                    None
                }
            })
            .collect();
        exclusions.extend(inherited);
    }
}

fn route_gates() -> [(usize, usize); 5] {
    [
        (COL_STACK_SEPARATE[0], COL_BINARY_EXPLICIT),
        (COL_STACK_SEPARATE[1], COL_BINARY_EXPLICIT),
        (COL_STACK_SEPARATE[2], COL_BINARY_EXPLICIT),
        (COL_STACK_READ0_HI_ACTIVE, COL_BINARY_EXPLICIT),
        (COL_BINARY_READ_B, COL_BINARY_MEMORY_B),
    ]
}

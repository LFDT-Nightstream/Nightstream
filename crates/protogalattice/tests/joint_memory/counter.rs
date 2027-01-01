use std::vec;
use std::vec::Vec;

use super::{Affine, Fq, JointMemoryShape, MemoryOperation, MemoryPort, MemoryWitness, Row, Secret, StepBuilder, Var};

pub(super) const ROM: [u32; 2] = [1, 0];
pub(super) const INITIAL: [u32; 2] = [10, 20];

pub(super) fn counter_step(
    b: &mut StepBuilder<Row>,
    state: &[Affine],
    _: &[Var],
    ports: &[MemoryPort],
) -> Vec<Affine> {
    let [lookup, inc, pad, current, other] = ports else {
        unreachable!()
    };
    for port in [lookup, inc, current, other] {
        b.assert_eq(port.active, Fq::ONE);
    }
    b.assert_eq(pad.active, Fq::ZERO);
    b.assert_eq(lookup.is_ram, Fq::ZERO);
    b.assert_eq(lookup.local_address.clone(), state[0].clone());
    b.assert_eq(inc.store, Fq::ONE);
    b.assert_eq(inc.local_address.clone(), lookup.read.clone());
    b.assert_eq(inc.write.clone(), inc.read.clone() + Fq::ONE);
    for load in [current, other] {
        b.assert_eq(load.is_ram, Fq::ONE);
        b.assert_eq(load.store, Fq::ZERO);
    }
    b.assert_eq(current.local_address.clone(), lookup.read.clone());
    b.assert_eq(other.local_address.clone() + lookup.read.clone(), Fq::ONE);
    vec![
        Affine::from(Fq::ONE) - state[0].clone(),
        state[1].clone() + current.read.clone() + other.read.clone(),
    ]
}

pub(super) fn app(n: u32) -> [Fq; 2] {
    [n % 2, 30 * n + n * (n + 1) / 2].map(|x| Fq::reduce(u64::from(x)))
}

pub(super) fn witness(shape: &JointMemoryShape, n: u32, ram: &[u32]) -> MemoryWitness {
    let base = shape.rom().len();
    let selector = (n % 2) as usize;
    let i = shape.rom()[selector] as usize;
    let operations = [
        MemoryOperation::Read { address: selector },
        MemoryOperation::Store {
            address: base + i,
            value: ram[i] + 1,
        },
        MemoryOperation::Pad,
        MemoryOperation::Read { address: base + i },
        MemoryOperation::Read {
            address: base + 1 - i,
        },
    ];
    shape
        .public_witness(ram, &app(n), &[], &operations)
        .unwrap()
}

pub(super) fn step_inputs(
    shape: &JointMemoryShape,
    n: u32,
    ram: &[u32],
    prior: [Fq; 4],
    initial: [Fq; 4],
) -> MemoryWitness {
    let mut w = witness(shape, n, ram);
    w.private_inputs
        .extend(prior.into_iter().chain(initial).map(Secret::new));
    w.private_inputs
        .extend((0..6).map(|j| Secret::new(Fq::reduce(u64::from((n >> j) & 1)))));
    w
}

pub(super) fn reference(file: &str) -> Vec<[Fq; 4]> {
    let data = pgl_testvec::load_json(file);
    let roots = data.as_array().unwrap();
    assert_eq!(roots.len(), 65);
    roots
        .iter()
        .map(|values| {
            assert_eq!(values.as_array().unwrap().len(), 4);
            core::array::from_fn(|i| Fq::from_canonical(values[i].as_u64().unwrap()).unwrap())
        })
        .collect()
}

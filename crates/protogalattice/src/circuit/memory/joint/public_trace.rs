use alloc::vec;
use alloc::vec::Vec;

use crate::{Fq, Secret};

use super::{
    JointMemoryError, JointMemoryShape, SLOT_FLAGS, WORD_BITS, WORD_STRIDE, check_length, waksman,
};

/// A public operation in the joint step's ordered trace. Addresses are global, with ROM first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryOperation {
    /// Read the current value, including any earlier store in the step.
    Read { address: usize },
    /// Store a value to RAM after consuming the previous value at the address.
    Store { address: usize, value: u32 },
    /// A canonical unused slot.
    Pad,
}

/// Witness and next RAM image calculated from a public trace.
pub struct MemoryWitness {
    /// Append the two roots and six index bits specified by [`JointMemoryShape::circuit`] before stepping.
    pub private_inputs: Vec<Secret<Fq>>,
    /// The final RAM image. Use it with the next application state for the next step.
    pub ram: Vec<u32>,
}

impl JointMemoryShape {
    /// Prepares assignments for a public trace with exactly the configured number of slots.
    /// All inputs must be public because memory accesses and sorting depend on their values.
    /// Rejects incorrect lengths, out-of-bounds accesses and stores to the fixed ROM.
    /// The joint circuit checks the application's rules.
    pub fn public_witness(
        &self,
        ram: &[u32],
        app: &[Fq],
        input: &[Fq],
        operations: &[MemoryOperation],
    ) -> Result<MemoryWitness, JointMemoryError> {
        self.check_boundary_lengths(ram, app)?;
        check_length("application input", self.app_input_width, input.len())?;
        check_length("operations", self.slots, operations.len())?;
        let mut ram = ram.to_vec();
        let mut private = Vec::with_capacity(self.private_inputs);
        let mut sources = Vec::with_capacity(self.wires());
        let mut targets = Vec::with_capacity(self.wires());
        let mut stamps = vec![0; self.cells()];
        for &value in &ram {
            push_bits(&mut private, u64::from(value), WORD_BITS);
        }
        for (address, &value) in self.rom.iter().chain(&ram).enumerate() {
            sources.push(self.record(address, 0, value));
        }
        let mut prior = 0;
        for (slot, &operation) in operations.iter().enumerate() {
            let (address, write) = match operation {
                MemoryOperation::Read { address } => (address, None),
                MemoryOperation::Store { address, value } => (address, Some(value)),
                MemoryOperation::Pad => {
                    let width =
                        SLOT_FLAGS + self.local_bits() + 2 * WORD_BITS + 2 * self.stamp_bits;
                    private.extend(core::iter::repeat_n(Secret::new(Fq::ZERO), width));
                    sources.push(0);
                    targets.push(0);
                    continue;
                }
            };
            let is_ram = address >= self.rom.len();
            if address >= self.cells() || (write.is_some() && !is_ram) {
                return Err(JointMemoryError::InvalidOperation { slot });
            }
            let local_address = if is_ram {
                address - self.rom.len()
            } else {
                address
            };
            let read = if is_ram {
                ram[local_address]
            } else {
                self.rom[local_address]
            };
            let stamp = stamps[address];
            push_bits(&mut private, 1, 1);
            push_bits(&mut private, u64::from(write.is_some()), 1);
            push_bits(&mut private, u64::from(is_ram), 1);
            push_bits(&mut private, local_address as u64, self.local_bits());
            push_bits(&mut private, u64::from(read), WORD_BITS);
            push_bits(&mut private, u64::from(write.unwrap_or(read)), WORD_BITS);
            push_bits(&mut private, stamp, self.stamp_bits);
            push_bits(&mut private, prior - stamp, self.stamp_bits);
            targets.push(self.record(address, stamp, read));
            prior += 1;
            stamps[address] = prior;
            if let Some(value) = write {
                ram[local_address] = value;
            }
            sources.push(self.record(address, prior, write.unwrap_or(read)));
        }
        for &value in &ram {
            push_bits(&mut private, u64::from(value), WORD_BITS);
        }
        for (address, (&value, stamp)) in self.rom.iter().chain(&ram).zip(stamps).enumerate() {
            if address >= self.rom.len() {
                push_bits(&mut private, stamp, self.stamp_bits);
            }
            targets.push(self.record(address, stamp, value));
        }
        debug_assert_eq!(private.len(), self.bit_inputs());
        private.extend(app.iter().chain(input).copied().map(Secret::new));
        self.route_words(&sources, &targets, &mut private);
        debug_assert_eq!(private.len(), self.private_inputs);
        Ok(MemoryWitness {
            private_inputs: private,
            ram,
        })
    }

    fn record(&self, address: usize, stamp: u64, value: u32) -> u64 {
        address as u64 * self.address_stride + stamp * WORD_STRIDE + u64::from(value)
    }

    pub(super) fn route_words(
        &self,
        sources: &[u64],
        targets: &[u64],
        private: &mut Vec<Secret<Fq>>,
    ) {
        let mut source_order: Vec<_> = (0..sources.len()).collect();
        let mut target_order: Vec<_> = (0..targets.len()).collect();
        source_order.sort_by_key(|&i| sources[i]);
        target_order.sort_by_key(|&i| targets[i]);
        let mut destination = vec![0; sources.len()];
        for (source, target) in source_order.into_iter().zip(target_order) {
            debug_assert_eq!(sources[source], targets[target]);
            destination[source] = target;
        }
        let mut route = Vec::with_capacity(self.switches);
        let outputs = self.outputs();
        waksman::controls(&destination, outputs, &mut route);
        let mut route = route.into_iter();
        let routed = waksman::network(sources, outputs, &mut |a, b, _| {
            let words = [a, b];
            let side = route.next().expect("each switch has a route");
            private.push(Secret::new(Fq::reduce(words[side])));
            (words[side], words[1 - side])
        });
        debug_assert!(outputs.retain(&routed).eq(outputs.retain(targets)));
        debug_assert!(route.next().is_none());
    }
}

fn push_bits(output: &mut Vec<Secret<Fq>>, value: u64, width: usize) {
    output.extend((0..width).map(|bit| Secret::new(Fq::reduce((value >> bit) & 1))));
}

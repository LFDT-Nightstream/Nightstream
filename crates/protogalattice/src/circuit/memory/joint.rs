use alloc::boxed::Box;
use alloc::vec::Vec;

use pgl_arith::{Fq, Q};
use pgl_hash::duplex::RATE;
use pgl_hash::poseidon2::{self, Lane, WIDTH};

use crate::{Affine, BuildError, MAX_LOG_SIZE, Row, StepBuilder, StepCircuit, Var};

#[cfg(feature = "prover")]
mod public_trace;
#[cfg(all(test, feature = "prover"))]
mod tests;
mod waksman;

#[cfg(feature = "prover")]
pub use public_trace::{MemoryOperation, MemoryWitness};

const WORD_BITS: usize = 32;
const WORD_STRIDE: u64 = 1 << WORD_BITS;
const ROOT_WIDTH: usize = 4;
const ROM_DOMAIN: u64 = 0x50474c52414d02;
const BOUNDARY_DOMAIN: u64 = 0x50474c52414d03;
const HISTORY_DOMAIN: u64 = 0x50474c52414d04;
const RAM_DOMAIN: u64 = 0x50474c52414d05;
const COMMITTED_DOMAIN: u64 = 0x50474c52414d06;
const TX_WORDS: usize = 8;
const ROUTE_TERM_CAP: usize = 9;
const SLOT_FLAGS: usize = 3;

/// Why a joint application and memory step could not be built or supplied with inputs.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum JointMemoryError {
    /// The geometry exceeds the packed field or circuit limits, or has an invalid bank or slot count.
    InvalidGeometry,
    /// The named input has a length different from the configured width.
    InputLength {
        input: &'static str,
        expected: usize,
        found: usize,
    },
    /// The public trace tried to access an absent cell or store to ROM.
    InvalidOperation { slot: usize },
    /// The application returned a different number of coordinates from the configured state width.
    AppOutputLength { expected: usize, found: usize },
    /// The combined step could not be represented as a v1 circuit.
    Build(BuildError),
}

/// The four public coordinates carried between joint steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JointTransition {
    /// Carry the memory and application boundary into the next step.
    Boundary,
    /// Carry a boundary that can be opened with an application state and a RAM commitment.
    CommittedBoundary,
    /// Carry the ordered transaction history. Each step opens its own starting boundary.
    History,
}

/// Trusted ROM and fixed geometry of a joint application and memory step for `LaneIvc`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JointMemoryShape {
    rom: Box<[u32]>,
    rom_root: [Fq; ROOT_WIDTH],
    ram_words: usize,
    slots: usize,
    app_state_width: usize,
    app_input_width: usize,
    stamp_bits: usize,
    address_stride: u64,
    bit_inputs: usize,
    switches: usize,
    private_inputs: usize,
}

/// One ordered operation slot shared by the application and the memory constraints.
/// Flags are bits. Addresses and values are unsigned integers in their configured ranges.
/// Padding has zero in every port. Reads copy `read` to `write`. Stores replace `read` with `write`.
#[derive(Clone, Debug)]
pub struct MemoryPort {
    /// One for a read or store, zero for padding.
    pub active: Var,
    /// One for a RAM store, zero for a read or padding.
    pub store: Var,
    /// One for a RAM address, zero for a ROM address or padding.
    pub is_ram: Var,
    /// Global address, with ROM at zero and RAM immediately after it.
    pub address: Affine,
    /// Address within the selected bank.
    pub local_address: Affine,
    /// Little-endian bits of the local address, at the maximum bank width.
    pub local_address_bits: Vec<Var>,
    /// The 32-bit value at this address immediately before the operation.
    pub read: Affine,
    /// Little-endian bits of `read`.
    pub read_bits: [Var; WORD_BITS],
    /// The 32-bit value after the operation.
    pub write: Affine,
    /// Little-endian bits of `write`.
    pub write_bits: [Var; WORD_BITS],
}

impl JointMemoryShape {
    /// Copies the trusted public ROM and computes its digest. Both are circuit constants.
    /// Build a new circuit and key for each distinct image.
    /// Both bank sizes must be nonzero powers of two, and there must be at least one slot.
    /// Rejects shapes whose packed records cannot fit injectively in `Fq` or whose memory
    /// constraints exceed a conservative bound on the v1 circuit dimensions. Assembly can
    /// impose tighter profile limits.
    pub fn new(
        rom: &[u32],
        ram_words: usize,
        slots: usize,
        app_state_width: usize,
        app_input_width: usize,
    ) -> Result<Self, JointMemoryError> {
        let rom_words = rom.len();
        let limit = 1usize << MAX_LOG_SIZE;
        if !rom_words.is_power_of_two()
            || !ram_words.is_power_of_two()
            || slots == 0
            || [
                rom_words,
                ram_words,
                slots,
                app_state_width,
                app_input_width,
            ]
            .into_iter()
            .any(|n| n > limit)
        {
            return Err(JointMemoryError::InvalidGeometry);
        }
        let stamp_bits = slots.ilog2() as usize + 1;
        let address_stride = WORD_STRIDE << stamp_bits;
        let cells = rom_words + ram_words;
        // `Tuple.word_lt` and `Tuple.word_injective` apply to `Tuple.Small` records.
        if cells as u128 * u128::from(address_stride) > u128::from(Q) {
            return Err(JointMemoryError::InvalidGeometry);
        }
        let wires = cells + slots;
        let switches = waksman::OutputMask::new(slots, rom_words, ram_words).switch_count();
        let local_bits = rom_words.max(ram_words).ilog2() as usize;
        let bits_per_slot = SLOT_FLAGS + local_bits + 2 * WORD_BITS + 2 * stamp_bits;
        let bit_inputs = 2 * ram_words as u64 * WORD_BITS as u64
            + slots as u64 * bits_per_slot as u64
            + ram_words as u64 * stamp_bits as u64;
        let private_inputs =
            bit_inputs + app_state_width as u64 + app_input_width as u64 + switches;
        let hash_chunks = 2 * (5 + ROOT_WIDTH + ram_words + app_state_width).div_ceil(RATE);
        let hash_rows = hash_chunks as u64 * poseidon2::CONSTANT_COUNT as u64;
        let rows = bit_inputs
            + 2 * switches
            + hash_rows
            + wires as u64
            + (ram_words + slots) as u64
            + 7 * slots as u64
            + 2 * ROOT_WIDTH as u64
            - 1;
        let columns = 2 * ROOT_WIDTH as u64
            + private_inputs
            + hash_rows
            + wires as u64
            + switches
            + slots as u64;
        if rows.max(columns) > limit as u64 {
            return Err(JointMemoryError::InvalidGeometry);
        }
        let words: Vec<_> = rom.iter().copied().map(word).collect();
        Ok(Self {
            rom: rom.into(),
            rom_root: digest(ROM_DOMAIN, &words, poseidon2::permute),
            ram_words,
            slots,
            app_state_width,
            app_input_width,
            stamp_bits,
            address_stride,
            bit_inputs: bit_inputs as usize,
            switches: switches as usize,
            private_inputs: private_inputs as usize,
        })
    }

    /// The public ROM embedded in every circuit built with this shape, in address order.
    pub fn rom(&self) -> &[u32] {
        &self.rom
    }

    /// Application input width bound into both boundary digests (DR-038).
    pub fn application_input_width(&self) -> usize {
        self.app_input_width
    }

    /// Number of leading private input columns checked as bits, eligible for `Span::Lane`.
    /// In order, they encode the initial RAM words, each operation slot, the final RAM
    /// words, and the terminal stamp of each RAM cell. Each integer is little-endian.
    /// A slot encodes `active`, `store`, `is_ram`, the local address (using the larger bank's
    /// address width), the two 32-bit values, the predecessor stamp, and the gap from that stamp
    /// to the number of preceding active slots. Stamps and gaps have the width of the slot count.
    pub fn bit_inputs(&self) -> usize {
        self.bit_inputs
    }

    /// Number of private inputs before any transaction ID. `bit_inputs()` bits come first, then
    /// the input application state, application inputs, and the chosen first output of each
    /// retained Waksman switch in circuit order.
    pub fn private_inputs(&self) -> usize {
        self.private_inputs
    }

    /// Computes the boundary digest using the fixed ROM. Rejects RAM or application state
    /// of the wrong length. Use trusted boundary inputs for the verification statement.
    pub fn root(&self, ram: &[u32], app: &[Fq]) -> Result<[Fq; ROOT_WIDTH], JointMemoryError> {
        self.check_boundary_lengths(ram, app)?;
        let ram_words: Vec<_> = ram.iter().copied().map(word).collect();
        Ok(digest(
            BOUNDARY_DOMAIN,
            &self.boundary_words(&ram_words, app),
            poseidon2::permute,
        ))
    }

    /// Commits to an exact-width RAM image. This digest is deterministic and does not hide guesses.
    pub fn ram_commitment(&self, ram: &[u32]) -> Result<[Fq; ROOT_WIDTH], JointMemoryError> {
        check_length("RAM", self.ram_words, ram.len())?;
        let words: Vec<_> = ram.iter().copied().map(word).collect();
        Ok(digest(RAM_DOMAIN, &words, poseidon2::permute))
    }

    /// Computes the initial committed boundary from trusted RAM and application words.
    /// Rejects either input if it has the wrong length.
    pub fn committed_root(
        &self,
        ram: &[u32],
        app: &[Fq],
    ) -> Result<[Fq; ROOT_WIDTH], JointMemoryError> {
        self.root_from_commitment(self.ram_commitment(ram)?, app)
    }

    /// Opens a committed boundary without RAM. Rejects a wrong application width.
    /// Authenticate the result as the terminal state of the verified lane before trusting either input.
    pub fn root_from_commitment(
        &self,
        commitment: [Fq; ROOT_WIDTH],
        app: &[Fq],
    ) -> Result<[Fq; ROOT_WIDTH], JointMemoryError> {
        check_length("application state", self.app_state_width, app.len())?;
        Ok(digest(
            COMMITTED_DOMAIN,
            &self.boundary_words(&commitment, app),
            poseidon2::permute,
        ))
    }

    fn circuit_boundary(
        &self,
        builder: &mut StepBuilder<Row>,
        transition: JointTransition,
        ram: &[Affine],
        app: &[Affine],
    ) -> [Affine; ROOT_WIDTH] {
        match transition {
            JointTransition::CommittedBoundary => {
                let commitment = circuit_digest(builder, RAM_DOMAIN, ram);
                circuit_digest(
                    builder,
                    COMMITTED_DOMAIN,
                    &self.boundary_words(&commitment, app),
                )
            }
            JointTransition::Boundary | JointTransition::History => {
                circuit_digest(builder, BOUNDARY_DOMAIN, &self.boundary_words(ram, app))
            }
        }
    }

    /// Builds one joint IVC step. The callback reads the authenticated input application state,
    /// the configured private application inputs, and the ordered operation ports, then returns
    /// the next application state. The callback must enforce the application's rules on those
    /// ports, including which slots are active and how each operation affects the application.
    /// The memory rows use the fixed ROM and the RAM at each boundary. Returns an error
    /// if the output state has the wrong width or the combined circuit fails to build.
    pub fn circuit(
        &self,
        application: impl FnOnce(&mut StepBuilder<Row>, &[Affine], &[Var], &[MemoryPort]) -> Vec<Affine>,
    ) -> Result<StepCircuit, JointMemoryError> {
        self.circuit_with_transition(JointTransition::Boundary, application)
    }

    /// Builds the same joint relation as [`Self::circuit`] with the selected state transition.
    /// For history, append the transaction digest as eight little-endian u32 fields to the
    /// private inputs. Verify from zero against [`Self::advance_history`] folded over trusted
    /// transaction IDs and both boundary roots in order, with the same count.
    pub fn circuit_with_transition(
        &self,
        transition: JointTransition,
        application: impl FnOnce(&mut StepBuilder<Row>, &[Affine], &[Var], &[MemoryPort]) -> Vec<Affine>,
    ) -> Result<StepCircuit, JointMemoryError> {
        let extra = match transition {
            JointTransition::Boundary | JointTransition::CommittedBoundary => 0,
            JointTransition::History => TX_WORDS,
        };
        let mut builder = StepBuilder::new(Row, ROOT_WIDTH, self.private_inputs + extra);
        let private = builder.private_inputs();
        let (private, tx) = private.split_at(self.private_inputs);
        let (bit_inputs, fields) = private.split_at(self.bit_inputs);
        let (app_input_state, fields) = fields.split_at(self.app_state_width);
        let (app_input, route_inputs) = fields.split_at(self.app_input_width);
        let app_input_state: Vec<_> = app_input_state.iter().copied().map(Affine::from).collect();
        let mut bits = bit_inputs.iter().copied();

        let rom = self.rom.iter().map(|&value| Affine::from(word(value)));
        let initial_ram: Vec<_> = (0..self.ram_words)
            .map(|_| take_word(&mut builder, &mut bits).0)
            .collect();
        let initial =
            self.circuit_boundary(&mut builder, transition, &initial_ram, &app_input_state);
        if transition != JointTransition::History {
            for (public, computed) in builder.input_state().into_iter().zip(&initial) {
                builder.assert_eq(public, computed.clone());
            }
        }

        let mut sources = Vec::with_capacity(self.wires());
        let mut targets = Vec::with_capacity(self.slots + self.ram_words);
        sources.extend(
            rom.chain(initial_ram)
                .enumerate()
                .map(|(address, value)| value + self.cell_prefix(address)),
        );
        let mut ports = Vec::with_capacity(self.slots);
        let mut prior = Affine::default();
        for slot in 0..self.slots {
            let (port, source, target) = self.operation(&mut builder, &mut bits, &prior);
            if slot + 1 < self.slots {
                prior = builder.mul(prior + port.active, Fq::ONE).into();
            }
            ports.push(port);
            sources.push(source);
            targets.push(target);
        }
        let final_ram: Vec<_> = (0..self.ram_words)
            .map(|_| take_word(&mut builder, &mut bits).0)
            .collect();
        for (index, value) in final_ram.iter().cloned().enumerate() {
            let address = self.rom.len() + index;
            let stamp = take_packed(&mut builder, &mut bits, self.stamp_bits);
            targets.push(value + stamp * Fq::reduce(WORD_STRIDE) + self.cell_prefix(address));
        }
        assert!(bits.next().is_none(), "every declared bit input is checked");
        assert_routing(
            &mut builder,
            self.outputs(),
            &sources,
            targets,
            route_inputs,
        );

        let app_output = application(&mut builder, &app_input_state, app_input, &ports);
        if app_output.len() != self.app_state_width {
            return Err(JointMemoryError::AppOutputLength {
                expected: self.app_state_width,
                found: app_output.len(),
            });
        }
        let terminal = self.circuit_boundary(&mut builder, transition, &final_ram, &app_output);
        let output = match transition {
            JointTransition::Boundary | JointTransition::CommittedBoundary => terminal,
            JointTransition::History => {
                let words = builder
                    .input_state()
                    .into_iter()
                    .chain(tx.iter().copied())
                    .map(Affine::from)
                    .chain(initial)
                    .chain(terminal)
                    .collect::<Vec<_>>();
                circuit_digest(&mut builder, HISTORY_DOMAIN, &words)
            }
        };
        builder.finish(&output).map_err(JointMemoryError::Build)
    }

    /// Computes Lean `ProtogaLattice.Tests.ExecChange.advance` on the previous history,
    /// the eight transaction words, and the two roots from [`Self::root`].
    pub fn advance_history(
        prior: [Fq; ROOT_WIDTH],
        tx: [Fq; TX_WORDS],
        initial: [Fq; ROOT_WIDTH],
        terminal: [Fq; ROOT_WIDTH],
    ) -> [Fq; ROOT_WIDTH] {
        let words = prior
            .into_iter()
            .chain(tx)
            .chain(initial)
            .chain(terminal)
            .collect::<Vec<_>>();
        digest(HISTORY_DOMAIN, &words, poseidon2::permute)
    }

    fn operation(
        &self,
        builder: &mut StepBuilder<Row>,
        bits: &mut impl Iterator<Item = Var>,
        prior: &Affine,
    ) -> (MemoryPort, Affine, Affine) {
        let [active, store, is_ram]: [Var; SLOT_FLAGS] =
            core::array::from_fn(|_| take_bit(builder, bits));
        let local_address_bits: Vec<_> = (0..self.local_bits())
            .map(|_| take_bit(builder, bits))
            .collect();
        let local_address = pack(&local_address_bits);
        let (read, read_bits) = take_word(builder, bits);
        let (write, write_bits) = take_word(builder, bits);
        let stamp = take_packed(builder, bits, self.stamp_bits);
        let gap = take_packed(builder, bits, self.stamp_bits);
        let inactive = Affine::from(Fq::ONE) - active;
        let is_rom = Affine::from(Fq::ONE) - is_ram;
        let is_read_or_padding = Affine::from(Fq::ONE) - store;
        builder.assert_mul(
            inactive,
            is_ram + store + local_address.clone() + read.clone() + stamp.clone() + gap.clone(),
            Fq::ZERO,
        );
        builder.assert_mul(is_read_or_padding, write.clone() - read.clone(), Fq::ZERO);
        builder.assert_mul(store, is_rom.clone(), Fq::ZERO);
        builder.assert_mul(
            is_rom,
            pack(&local_address_bits[self.rom.len().ilog2() as usize..]),
            Fq::ZERO,
        );
        builder.assert_mul(
            is_ram,
            pack(&local_address_bits[self.ram_words.ilog2() as usize..]),
            Fq::ZERO,
        );
        builder.assert_mul(active, prior.clone(), stamp.clone() + gap.clone());
        let address = local_address.clone() + is_ram * Fq::reduce(self.rom.len() as u64);
        let prefix = address.clone() * Fq::reduce(self.address_stride);
        let target = prefix.clone() + stamp.clone() * Fq::reduce(WORD_STRIDE) + read.clone();
        let source = prefix + (stamp + gap + active) * Fq::reduce(WORD_STRIDE) + write.clone();
        (
            MemoryPort {
                active,
                store,
                is_ram,
                address,
                local_address,
                local_address_bits,
                read,
                read_bits,
                write,
                write_bits,
            },
            source,
            target,
        )
    }

    fn cells(&self) -> usize {
        self.rom.len() + self.ram_words
    }

    fn outputs(&self) -> waksman::OutputMask {
        waksman::OutputMask::new(self.slots, self.rom.len(), self.ram_words)
    }

    fn wires(&self) -> usize {
        self.cells() + self.slots
    }

    fn local_bits(&self) -> usize {
        self.rom.len().max(self.ram_words).ilog2() as usize
    }

    fn cell_prefix(&self, address: usize) -> Fq {
        Fq::reduce(address as u64 * self.address_stride)
    }

    fn check_boundary_lengths(&self, ram: &[u32], app: &[Fq]) -> Result<(), JointMemoryError> {
        check_length("RAM", self.ram_words, ram.len())?;
        check_length("application state", self.app_state_width, app.len())
    }

    fn boundary_words<T: Lane>(&self, ram: &[T], app: &[T]) -> Vec<T> {
        [
            self.rom.len(),
            self.ram_words,
            self.slots,
            self.app_state_width,
            self.app_input_width,
        ]
        .into_iter()
        .map(|width| T::from(Fq::reduce(width as u64)))
        .chain(self.rom_root.map(T::from))
        .chain(ram.iter().chain(app).cloned())
        .collect()
    }
}

fn check_length(
    input: &'static str,
    expected: usize,
    found: usize,
) -> Result<(), JointMemoryError> {
    if expected != found {
        return Err(JointMemoryError::InputLength {
            input,
            expected,
            found,
        });
    }
    Ok(())
}

fn word(value: u32) -> Fq {
    Fq::reduce(u64::from(value))
}

fn take_bit(builder: &mut StepBuilder<Row>, bits: &mut impl Iterator<Item = Var>) -> Var {
    let bit = bits.next().expect("shape counts each bit input");
    builder.assert_mul(bit, bit, bit);
    bit
}

fn take_word(
    builder: &mut StepBuilder<Row>,
    bits: &mut impl Iterator<Item = Var>,
) -> (Affine, [Var; WORD_BITS]) {
    let word_bits = core::array::from_fn(|_| take_bit(builder, bits));
    (pack(&word_bits), word_bits)
}

fn take_packed(
    builder: &mut StepBuilder<Row>,
    bits: &mut impl Iterator<Item = Var>,
    width: usize,
) -> Affine {
    (0..width)
        .map(|bit| (take_bit(builder, bits), Fq::reduce(1 << bit)))
        .collect()
}

fn pack(bits: &[Var]) -> Affine {
    bits.iter()
        .copied()
        .enumerate()
        .map(|(i, bit)| (bit, Fq::reduce(1 << i)))
        .collect()
}

fn digest<T: Lane>(
    domain: u64,
    input: &[T],
    mut permute: impl FnMut(&mut [T; WIDTH]),
) -> [T; ROOT_WIDTH] {
    let mut state = core::array::from_fn(|_| T::from(Fq::ZERO));
    state[RATE] = T::from(Fq::reduce(domain));
    state[RATE + 1] = T::from(Fq::reduce(input.len() as u64));
    for chunk in input.chunks(RATE) {
        for (lane, element) in state.iter_mut().zip(chunk) {
            *lane = lane.clone() + element.clone();
        }
        permute(&mut state);
    }
    core::array::from_fn(|i| state[i].clone())
}

fn circuit_digest(
    builder: &mut StepBuilder<Row>,
    domain: u64,
    input: &[Affine],
) -> [Affine; ROOT_WIDTH] {
    digest(domain, input, |state| {
        poseidon2::permute_with(state, &mut |lane| builder.pow7(lane).into())
    })
}

fn assert_routing(
    builder: &mut StepBuilder<Row>,
    outputs: waksman::OutputMask,
    sources: &[Affine],
    targets: Vec<Affine>,
    inputs: &[Var],
) {
    let wires: Vec<_> = sources
        .iter()
        .map(|source| (builder.mul(source.clone(), Fq::ONE).into(), 1))
        .collect();
    let mut inputs = inputs.iter().copied();
    let routed = waksman::network(
        &wires,
        outputs,
        &mut |(a, a_terms): (Affine, usize), (b, b_terms), right_live| {
            let left = inputs.next().expect("shape counts each routing switch");
            builder.assert_mul(left - a.clone(), left - b.clone(), Fq::ZERO);
            let right = a + b - left;
            let right_terms = a_terms + b_terms + 1;
            let right = if right_live && right_terms > ROUTE_TERM_CAP {
                (builder.mul(right, Fq::ONE).into(), 1)
            } else {
                (right, right_terms)
            };
            ((left.into(), 1), right)
        },
    );
    assert!(
        inputs.next().is_none(),
        "every declared routing input is checked"
    );
    assert_eq!(
        outputs.retain(&routed).count(),
        targets.len(),
        "every target has a routing output"
    );
    for ((wire, _), target) in outputs.retain(&routed).zip(targets) {
        builder.assert_eq(wire.clone(), target);
    }
}

//! What one full step of v1 costs (DR-029, "Size and cost"): a run of 3 steps over Lean's `F'` on
//! the lane cube, `2^19` ring elements and `2^17` columns, with a block on v1's layout that fills
//! the room `F'` leaves, against the toy circuit.
//!
//! The fill is the one argument:
//!
//! | fill | block |
//! |---|---|
//! | `toy` | `circuits::counter`, the transaction example's, 4 rows and no own column |
//! | `bits` | 64 private bits to a word, each with its square and the row `b² = b`, then the word packed into one of 4 running sums, `s' = s + Σ 2^t b_t` |
//! | `field` | 64 private field elements, then 4 running products, `s_j' = s_j · (s_{j+1} + p_k)`, each a builder `mul` of values that look random |
//!
//! `bits` and `field` take as many words or products as fit Lean's `v1LaneFits_room` at `2^17`
//! columns, 20,241 own columns and 134,110,706 rows, and their output state is the 4 sums or
//! products, which start from the input state. On v1's layout every column takes a ring element of
//! its own, so the columns bound the block. Each step's private inputs are SHAKE256 of a fixed seed and the step's index,
//! so every run proves the same states. The commitment's blinding is fresh, so the proofs differ.
//!
//! It prints the block's rows and own columns, then each phase's time: loading `F'`, building the
//! block, the run's setup (its assembly, `LaneIvcKey` and prover setup), step 1, which only fills
//! the assignment, steps 2 and 3, which each also fold the step before, `finish`, the last fold,
//! and the final proof's verification, which must accept. It has no compression phase; the
//! transaction example compresses (`examples/transaction/`).
//!
//! ```text
//! cargo run --release -p protogalattice --example full_step -- toy|bits|field
//! ```

use std::process::ExitCode;
use std::time::Instant;

use pgl_hash::shake::shake256;
use pgl_testvec::{circuit_files, lane_package_meta};
use protogalattice::circuits::counter;
use protogalattice::{Affine, Application, Cpu, Fq, LaneAssembly, LaneIvc, LaneIvcKey, Package, Row, Secret, StepBuilder, StepCircuit, verify_lane_ivc};

const USAGE: &str = "usage: full_step toy|bits|field";
/// Lean's `v1LaneFits_room` at `2^17` columns: the most own columns and rows a block takes.
const ROOM_COLUMNS: usize = 20_241;
const ROOM_ROWS: usize = 134_110_706;
/// A block's local columns before its own: the constant and the two states.
const LOCAL: usize = 1 + 2 * 4;
const STEPS: u32 = 3;
const SEED: &[u8] = b"full_step";
/// The bits in a word of the `bits` fill. A word takes its bits, their squares and its sum.
const WORD: usize = 64;
const WORDS: usize = ROOM_COLUMNS / (2 * WORD + 1);
/// The `field` fill's private inputs. A product takes two columns.
const PRIVATE: usize = 64;
const PRODUCTS: usize = (ROOM_COLUMNS - PRIVATE) / 2;

#[derive(Clone, Copy)]
enum Fill {
    Toy,
    Bits,
    Field,
}

impl Fill {
    fn parse(name: &str) -> Option<Fill> {
        match name {
            "toy" => Some(Fill::Toy),
            "bits" => Some(Fill::Bits),
            "field" => Some(Fill::Field),
            _ => None,
        }
    }

    fn block(self) -> StepCircuit {
        match self {
            Fill::Toy => counter::circuit(),
            Fill::Bits => {
                let mut b = StepBuilder::new(Row, 4, WORDS * WORD);
                let (z, p) = (b.input_state(), b.private_inputs());
                let mut sums: Vec<Affine> = z.into_iter().map(Affine::from).collect();
                for (k, word) in p.chunks(WORD).enumerate() {
                    let mut packed = sums[k % 4].clone();
                    for (t, &bit) in word.iter().enumerate() {
                        let square = b.square(bit);
                        b.assert_eq(square, bit);
                        packed = packed + bit * Fq::reduce(1 << t);
                    }
                    sums[k % 4] = b.mul(packed, Fq::ONE).into();
                }
                b.finish(&sums).expect("a well-formed step")
            }
            Fill::Field => {
                let mut b = StepBuilder::new(Row, 4, PRIVATE);
                let (z, p) = (b.input_state(), b.private_inputs());
                let mut products: Vec<Affine> = z.into_iter().map(Affine::from).collect();
                for k in 0..PRODUCTS {
                    let j = k % 4;
                    products[j] = b.mul(products[j].clone(), products[(j + 1) % 4].clone() + p[k % PRIVATE]).into();
                }
                b.finish(&products).expect("a well-formed step")
            }
        }
    }

    /// Step `step`'s private inputs, from SHAKE256 of the seed and `step`.
    fn inputs(self, step: u32) -> Vec<Secret<Fq>> {
        let words = |n: usize| {
            let mut bytes = vec![0u8; 8 * n];
            shake256(&[SEED, &step.to_le_bytes()].concat(), &mut bytes);
            bytes.chunks(8).map(|c| u64::from_le_bytes(c.try_into().expect("8 bytes"))).collect::<Vec<_>>()
        };
        match self {
            Fill::Toy => Vec::new(),
            Fill::Bits => words(WORDS).into_iter().flat_map(|w| (0..WORD).map(move |t| Secret::new(Fq::reduce(w >> t & 1)))).collect(),
            Fill::Field => words(PRIVATE).into_iter().map(|w| Secret::new(Fq::reduce(w))).collect(),
        }
    }
}

/// The block's rows and own columns, read from its cells.
fn size(block: &StepCircuit) -> (usize, usize) {
    let cells = || block.ccs().matrices().iter().flatten();
    let rows = cells().map(|c| c.row as usize + 1).max().unwrap_or(0);
    let columns = cells().map(|c| c.col as usize + 1).max().unwrap_or(0).saturating_sub(LOCAL);
    (rows, columns)
}

fn timed<T>(f: impl FnOnce() -> T) -> (T, f64) {
    let start = Instant::now();
    let out = f();
    (out, start.elapsed().as_secs_f64())
}

fn phase(name: &str, seconds: f64) {
    println!("{name:>20}: {seconds:7.3} s");
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(fill) = args.first().filter(|_| args.len() == 1).and_then(|name| Fill::parse(name)) else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let meta = lane_package_meta();
    let hex = meta["golden"]["seed"].as_str().expect("the golden seed");
    let seed: [u8; 32] = (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex")).collect::<Vec<_>>().try_into().expect("a 32-byte seed");
    let (fprime, load) = timed(|| {
        let (ccs, witness, inputs) = circuit_files(&meta);
        Package::from_bytes(&ccs, &witness, inputs).expect("the package loads")
    });
    let (block, build) = timed(|| fill.block());
    let (rows, columns) = size(&block);
    let cells: usize = block.ccs().matrices().iter().map(Vec::len).sum();
    assert!(rows <= ROOM_ROWS && columns <= ROOM_COLUMNS, "the block fits Lean's room");
    println!("{} block: {rows} rows of {ROOM_ROWS} ({:.2}%), {columns} own columns of {ROOM_COLUMNS} ({:.2}%), {cells} cells", args[0], 100.0 * rows as f64 / ROOM_ROWS as f64, 100.0 * columns as f64 / ROOM_COLUMNS as f64);
    phase("load F'", load);
    phase("build block", build);

    let ((assembly, key, setup), setup_time) = timed(|| {
        let block = Application::from(block);
        let spans = block.fields();
        let assembly = LaneAssembly::new(fprime, block, &spans).expect("the block fits");
        let key = LaneIvcKey::new(assembly.clone(), seed);
        let setup = key.prover_setup();
        (assembly, key, setup)
    });
    let shape = setup.verifier_key().shape();
    println!("assignment: {} columns of {}, on {} ring elements of {}", setup.assignment_len(), 1usize << shape.ellz(), setup.live_elements(), shape.m());
    phase("setup", setup_time);
    let cpu = Cpu::default();
    let z0 = [1, 2, 3, 4].map(Fq::reduce);
    let mut ivc = LaneIvc::start(&assembly, &setup, &cpu, &z0).expect("the run starts");
    for step in 0..STEPS {
        let inputs = fill.inputs(step);
        let ((), time) = timed(|| ivc.step(&inputs).expect("an honest step"));
        phase(&if step == 0 { "step 1, no fold".to_owned() } else { format!("step {}, fold {step}", step + 1) }, time);
    }
    let zn = ivc.state().to_vec();
    let (proof, finish) = timed(|| ivc.finish().expect("the final fold").expect("a proof after a step"));
    phase(&format!("finish, fold {STEPS}"), finish);
    drop(setup);

    let bytes = proof.to_bytes();
    let (verdict, verify) = timed(|| verify_lane_ivc(&key, STEPS, &z0, &zn, Some(&bytes)));
    verdict.expect("the final proof verifies");
    phase("verification", verify);
    println!("final proof: {} B, accepted", bytes.len());
    ExitCode::SUCCESS
}

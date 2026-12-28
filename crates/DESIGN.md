# ProtogaLattice v1 Rust workspace: the design

This document describes how the Rust code works today and why it has this shape. Edit the section that a change makes wrong. Four other places hold what it leaves out:

- [SPEC.md](../SPEC.md) gives the protocol: parameters, encodings, transcript and algorithms.
- [paper/decisions/](../paper/decisions/README.md) gives the reasons for each protocol decision.
- The module table at the top of [protogalattice/src/lib.rs](protogalattice/src/lib.rs) maps each module to its Lean source.
- [DESIGN-HISTORY.md](DESIGN-HISTORY.md) keeps the dated log, the measurements and the design sections that this document replaced on 2026-12-21.

| To find out about | Read |
|---|---|
| Calling the library | [Usage](#usage-callers-view) |
| Which crate holds what | [Crate map](#crate-map-downward-only) |
| The folding step, its transcript, proof, accumulator and witness layout | [The step and its fold](#the-step-and-its-fold) |
| `F'`, attaching an application, the IVC run and its final proof | [The step circuit and the IVC](#the-step-circuit-and-the-ivc) |
| Compressed final proofs and the Akita key | [Compression](#compression) |
| The joint memory circuits and the live adapter | [Joint application and memory circuits](#joint-application-and-memory-circuits-dr-038) |
| Version 2 of the lane formats | [Compact lane packages](#compact-lane-packages-dr-035) |
| `frontend/` | [The Starstream front end](#the-starstream-front-end-without-the-old-nightstream-crates) |
| What is secret and how the prover protects it | [Secrets and constant time](#secrets-and-constant-time) |
| GPU backends and the backend interface | [Compute backends](#compute-backends) |
| Threads, memory budgets and the key | [Size limits, threads and the key](#size-limits-threads-and-the-key) |
| Versioning, dependencies and wasm | [Stability, dependencies and wasm](#stability-dependencies-and-wasm) |
| What is not settled | [Open questions and risks](#open-questions-and-risks) |
| The Rust counterpart of a Lean definition | [Lean implementations and their Rust counterparts](#lean-implementations-and-their-rust-counterparts) |
| The test that reads a vector file | [Mapping: vector file to Rust test](#mapping-vector-file-to-rust-test) |

## Usage (caller's view)

**Call site 1: a node that proves its application's steps recursively (prover side).** This is
compiled as `crates/protogalattice/tests/usage.rs`.
- The application's step is a `StepBuilder<Row>` circuit on a state of 4 elements, built in
  Rust. The node never runs Lean.
- Lean's package for the one step circuit, `F'` on the lane cube (DR-018, DR-027, DR-030), is
  loaded once, at node start: its CCS, the witness program that fills it and the width of its
  input slot, as `lake exe pgl-lane-package` writes them. It is the same for every application,
  and `LaneAssembly::new` attaches the application to it, on v1's layout.
- Each recursive step takes the step's private inputs. The application's `execute` gives the next
  state and its own columns, and the step proves `F'`, which checks the previous fold, with the
  application attached.
- A run of `n` steps from `z0` ends in one final proof, or in none when `n = 0`. A run has at
  most `L = 64` steps (DR-027, "Dropping the refresh"): a run of `n` steps takes `n` folds into
  one accumulator, the last in `finish`, and an accumulator takes at most 64.

```rust
use protogalattice::{BuildError, Cpu, Fq, KeySpec, LaneAssembly, LaneIvc, LaneIvcKey, LaneSetup, Package, Row, Secret, StepBuilder, StepCircuit, verify_lane_ivc};

fn application() -> Result<StepCircuit, BuildError> {
    let mut b = StepBuilder::new(Row, 4, 2);
    let (z, amount) = (b.input_state(), b.private_inputs());
    let one = b.mul(amount[0], amount[1]);                           // the amount times its inverse, 1 row
    b.assert_eq(one, Fq::ONE);                                       // so the amount is not 0
    b.finish(&[z[0] + amount[0], z[1].into(), z[2].into(), z[3] + Fq::ONE])
}

struct Prover { assembly: LaneAssembly, setup: LaneSetup, cpu: Cpu }

impl Prover {
    fn new(fprime: &Published, seed: [u8; 32]) -> Result<Prover, NodeError> {
        let app = application()?;                                        // every own column a field value on 41 lanes
        let assembly = LaneAssembly::new(fprime.load()?, app.clone(), &app.fields())?; // F' with the application attached, in Rust
        let setup = LaneSetup::new(assembly.to_ccs(), assembly.layout().clone(), assembly.profile(), KeySpec::Seed(seed))?;
        Ok(Prover { assembly, setup, cpu: Cpu::default() })
    }

    fn prove_trace(&self, z0: &[Fq], steps: &[[Secret<Fq>; 2]]) -> Result<(Vec<Fq>, Option<Vec<u8>>), NodeError> {
        let mut ivc = LaneIvc::start(&self.assembly, &self.setup, &self.cpu, z0)?; // StateWidth unless z0 has 4 elements
        for inputs in steps {
            ivc.step(inputs)?;                                          // Execute(Unsatisfied) for an amount of 0, Full after 64 steps
        }
        let zn = ivc.state().to_vec();
        Ok((zn, ivc.finish()?.map(|proof| proof.to_bytes())))               // U_n ‖ the last input state ‖ the bundle ‖ U_{n+1}'s witness
    }
}
```

Every library error converts into the node's own `NodeError`: `PackageError`, `BuildError`,
`AssemblyError`, `SetupError`, `IvcError`, `BackendError` and `IvcReject` are all
`#[non_exhaustive]` and typed.

`prove_lane`, the step prover that `LaneIvc::step` and `LaneIvc::finish` call, is
transactional and deterministic:
- The state advances only after the finished proof passes the verifier.
- On any error the state is unchanged.
- A retry gives the same bytes.

A run of `n` steps folds `n` times, the last in `finish`, each fold into the one accumulator at
fold index `i − 1` for step `i`. So a run takes at most `L = 64` steps, and `LaneIvc::step`
refuses the 65th before the application runs (`IvcError::Full`). The run is then as it was,
and `finish` proves its 64 steps. `LaneIvc::step` runs the application first, and only then
proves. On an error the run is as it was, so a node may try other inputs, or `finish`. The
exception is `IvcError::Package`, where `F'`'s witness program gave values its own rows
reject, so the package is broken and the run cannot go on. `LaneIvc::finish` consumes the run.

**Call site 2: the IVC verifier.** It holds public data only, and it builds with
`--no-default-features` for `wasm32-unknown-unknown` and `wasm32v1-none` (checked 2026-11-22 with
`cargo check`, after DR-030's unit H6e, `lifecycle`, the assembler and `LaneIvcKey` included). It
attaches its own copy of the application to Lean's package, so the key derives
`pgl/pp`, the tags and the public cells from a CCS the verifier built itself. It reads the
witness program only for `F'`'s column count, where the application's own columns begin. The key
is a `LaneIvcKey`, which only `LaneIvcKey::new` builds, from a `LaneAssembly`, and
`verify_lane_ivc` takes no other type. `F'` alone is a complete CCS in which `z_{i+1}` is free,
so a key on it would accept state chains that follow no application. `Package` gives out no CCS.
The key takes its profile from the package, v1's for every package Lean emits, since `F'` checks
folds of that profile alone and Lean's theorems cover no other. `LaneIvcKey::new` takes no
profile, and `LaneIvc::start` refuses a setup under another (`IvcError::Profile`).
`LaneIvcKey::new` consumes the assembly, so a verifier that builds its key before it reads the
proof does not hold the two together.

```rust
fn check_trace(fprime: &Published, seed: [u8; 32], n: u32, z0: &[Fq], zn: &[Fq], proof: Option<&[u8]>) -> Result<(), NodeError> {
    let app = application()?;
    let key = LaneIvcKey::new(LaneAssembly::new(fprime.load()?, app.clone(), &app.fields())?, seed);
    verify_lane_ivc(&key, n, z0, zn, proof)?;   // Err(IvcReject::OutputHash), Err(IvcReject::Step(Reject::IndexAtCap)) past 64 steps, …
    Ok(())
}
```

`proof` is `None` exactly when `n = 0`. The verifier checks the output hash, runs the step
verifier once, on the last fold, from `U_n` at fold index `n − 1`, and runs the final check on its
output with the proof's witness. `F'` ran the fold verifier on every fold before that one
(`SPEC.md`, Algorithm 5). Past 64 steps the last fold's index is 64 or more, which the
step verifier refuses (`Reject::IndexAtCap`), so the verifier needs no check of the cap of its
own.

**Call site 3: a GPU crate, plugged in at run time and held to the vectors.**

```rust
let gpu: Box<dyn protogalattice::backend::Backend> = pgl_cuda::open(device)?;  // SPI_VERSION = 1
let mut state = LaneRunState::initial(&setup, gpu.as_ref())?;    // the witness lives on the device
let bundle = prove_lane(&setup, gpu.as_ref(), &mut state, z)?;   // same bytes as Cpu
pgl_conformance::all(gpu.as_ref());                              // the lane run and golden families, byte for byte
```

**Call site 4: a contributor changing the transcript.** There is one place to edit,
`crates/protogalattice/src/folding/transcript/schedule.rs`, and `folding/transcript/rounds.rs` for the statement and the rounds.
Each line there names its label and its count from the shape. The tag, the proof layout, the
proof length, the prover and the verifier all follow from that line:

```rust
self.tr.f = self.r.send::<Rq>("fold/F", T, f);
self.tr.alpha_f = self.r.squeeze_one::<Challenge>("fold/alpha");
```

## Problem

The goal is to port Lean's executable reference in `formal/ProtogaLattice/` to a Rust prover,
verifier and final check that reproduce every v1 vector byte for byte. These things make the shape
non-obvious:

- **Sizes are runtime data.** `ℓ₁`, `ℓz`, `s`, the CCS degree and the state width come from the
  application's assembly. The readings `s + 2`, `ℓ₂`, the proof's length and both tags follow from
  them. Starstream picks its batch size at run time.
- **Lean writes the step's order several times:** `stackStepPattern`, `laneChallenges`,
  `laneFsProof`, `encodeStackProof`/`decodeStackProof` and `stackProofLen`.
- **Shared arithmetic, one-sided secrecy.** The same ring arithmetic touches public and secret
  data, and only the prover's side must be constant-time. The prover runs on the user's machine
  over private data.
- **A GPU backend chosen at run time.** The heavy loops sit behind an interface, and the host checks
  every result.
- **Large objects.** At v1's `2^19` ring elements the explicit key would take 4.25 GiB, one witness
  takes 256 MiB, and one sum-check table of `E` over the `2^25` lanes would take 512 MiB (computed).
- **Constraints:**
  - no `unsafe` in the main workspace;
  - a `no_std` verifier for wasm32;
  - only well-known dependencies.

## Crate map (downward-only)

| Crate | Holds | Depends on |
|---|---|---|
| `pgl-arith` | `Fq`, `E` (with its conjugate), `Rq`, `Challenge`, the codec, `Wire` and the generic `Ring`. `Rq` is a newtype. Its products go through the two factors of `X^64 + 1`, with Karatsuba on each half (`Products`), Toom-8 by Toom-4 (`rq/toom.rs`) or evaluation form (`rq/evaluations.rs`) for long sums, then the CRT join | none |
| `pgl-hash` | SHAKE (our sponge on `keccak`'s permutation), Poseidon2 (generic over `Lane`, its constants once), `Duplex`, frames and tags, `Sample`, and the roles `Record`, `Hash` and `Check` | `pgl-arith`, `keccak` |
| `protogalattice` | the public API, the schedules, the protocol modules, the compression and the backend interface with `Secret` | `pgl-hash`, and by feature the crates under [Dependencies](#dependencies) |
| `pgl-metal` | Metal kernels for masked commitment batches, and for a product sum-check that only tests run, on Apple Silicon macOS only | `pgl-arith`, `wgpu`, `bytemuck`, `pollster`, `zeroize` |
| `pgl-starstream` | the live Starstream adapter, the converter of its application rows, and Starstream's checks across a transaction's runs | `protogalattice`, `pgl-application`, `lzma-rs`, `serde_json` |
| `pgl-testvec` (test-only) | the vector files as raw words, checked against `MANIFEST.sha256` on every load, and the lane package's files | `serde_json`, `sha2`, `lzma-rs` |
| `pgl-conformance` (test-only) | the lane run and golden families' runs and decide rejects, and `lane_fs/`'s verifier cases, for any `&dyn Backend`, through the public API only | `protogalattice`, `pgl-testvec` |

`protogalattice` has four private module trees, `circuit`, `folding`, `lifecycle` and `support`, and
the public `compress`. The crate root exports the entry points, `circuits` and `backend`.

Four folders are outside this workspace. `frontend/` is a second workspace with the crates that build
Starstream's circuits ([below](#the-starstream-front-end-without-the-old-nightstream-crates)).
`arm64/` isolates the inline assembly for the direct prover's main sum-check.
`timing/` holds the timing probes of open question 8, which set Apple's DIT bit with inline assembly.
`fuzz/` holds eight fuzz targets, for decoders, the package loader and the assembler.

## The step and its fold

The step on the lane cube (DR-030) is v1's only step. It folds one fresh instance into an
accumulator. Its code is in `folding/`, and Lean's definitions are in
`Implementation/Folding/Lane/Computation/`.

### Sizes come from one record

`StepShape` is the one validated size record. From the CCS it takes `ℓ₁`, `ℓz`, `s`, the degree and the
state width `w` (DR-014). From the `Profile` it takes `κ`, `b` and `L`.

- The CCS has one row for each lane, `2^(6 + ℓ₁)` rows, and `2^ℓz` columns. The witness has
  `m = 2^ℓ₁` ring elements of 64 lanes, so `ℓ₀ = 6`.
- Every derived size is a method. Each sum-check round sends `kh = max(2b, deg + 1)` elements of
  `E`, in every round (`StepShape::kh`). `folding/transcript/schedule.rs` derives the `J = s + 2`
  readings each instance sends (`reading_count`), the `ℓ₂ = ⌈log₂ J⌉` coordinates of `λ⃗` (`ell2`), the
  fold's 2 rows (`ROWS`) and `t = ⌈log₂ 2⌉ = 1` (`T`). At v1, `J = 6` and `ℓ₂ = 3`.
- `param_words` gives the 12 parameter words the tags bind, `Params.words` in Lean. `n = 2s` counts
  the matrices' claim rows and `d = 1` is their degree (DR-015, section 4).
- `StepShape::new` is crate-private. It refuses a rank above 17, a `b` above 2, an `L` above `2^16`
  and a CCS with `ℓ₁ = 0` (`ShapeError`).
- `Profile::V1` is `κ = 17`, `b = 2` and `L = 64`. `L` caps the folds of one accumulator, and so the
  steps of one run, at 64. v1 has no refresh (DR-027).

### One schedule, three roles

`folding/transcript/schedule.rs` is a chain of phases, on the statement and rounds of
`folding/transcript/rounds.rs`:

```text
start ─────────► Rounds ─► Values ─► Claims ─► FoldF ─► StackTrace
  α, β_lo, γ        ρ         λ⃗        σ, δ     α_F, c
```

The values come after `ρ` and before `λ⃗`, which weighs them. The claims come before `σ` (DR-027's
review, risk 1). Each phase consumes the one before it, so skipping or reordering a phase is a type
error. Each operation names its label and its count from the shape. The chain is walked three ways:

- **`Record`** reads no data. It records the I/O pattern, which gives the tag, and the tape's
  length, which gives the proof's length.
- **`Hash`** is the prover. Each sent message is appended to the tape, and the tape is the proof.
- **`Check`** is the verifier. It reads each message from the decoded proof.

`Hash` and `Check` compare every operation with its named count. A mismatch never desynchronizes the
tape. Short messages are padded, long ones are cut, and `finish()` reports it.

The accumulator's digest (`digest_schedule` in `folding/accumulator.rs`) and the public parameters'
digest (`pp_schedule` in `support/commitment.rs`) are schedules too, so every pattern has one source.
`StackTags` holds the step's tag, the proof's word count and the accumulator's tag, recorded once per
key. `StackTrace` holds every challenge and message from α on. Only the last phase hands one out, and
then it is complete. `tests/lane.rs::lane_tags_json` checks the recorded schedules against
`vectors/lane_fs/tags.json`.

`pp_schedule` absorbs the layout after the CCS, as `pp/layout`: its head, then one word an own column,
0 for a lane span and 1 for a field span (Lean's `spanWords`). So the digest `pgl/pp` fixes the layout
as well as the CCS. A layout given lane by lane has no words.

### The proof, the key and the accumulator

- **The proof is the `Hash` role's tape**, the sent words in order as 8-byte little-endian integers.
  It takes 5,952 bytes at v1. Decoding checks the length and that each word is below `q`, and then
  the `Check` role reads the tape. There is no proof struct and no proof codec.
- **`LaneKey`** is the step verifier's key: the shape, the `CcsSummary`, `pgl/pp`, the tags and the
  lane protocol, all from public data.
- **`LaneAccumulator`** is an accumulator with its fold index and its digest, computed once. It is
  immutable. Its instance `LaneAccInstance` is `(cm, r, λ⃗, μ_0, K, Ŷ, β, e, u)`, 1,978 words at v1.
  `LaneGenerators` holds `λ⃗`, `μ_0` and `K`. From these and the first 6 coordinates of `r`, every
  verifier rebuilds the multipliers. No verifier takes the multipliers from a prover (DR-027's review, risk 1).
- **`LaneBundle`** is one step's output: the output state, the fresh commitment and the proof.
  `verify_lane` takes the input state from its caller, never from the same bundle.
- **`verify_lane`** checks `IndexAtCap` first. Then it checks what its caller passed
  (`AccumulatorShape`, `CommitmentShape`, `StateShape`, `ForeignAccumulator`). Then it gives Lean's
  other reasons in Lean's order: `ProofLength`, `NonCanonicalWord` and `FinalCheck` (`laneFsCheck`).
- **`Commitment`** and the types above have canonical bytes in `support/wire.rs`, whose table gives
  each kind and its fields.

### Public state

A CCS declares its state width `w`, and `Ccs::new` refuses `2w ≥ cols`. Columns `1..=w` hold the input
state and `w+1..=2w` the output state. The cells in those columns are the public cells.

- `CcsSummary` keeps `w` and each matrix's public cells, so the step verifier computes the public
  part of the final check itself.
- The setup keeps the other cells, `M^priv` (Lean's `privCCS`). The claims and the final check's
  rows read those. The sum-check reads both halves.
- The statement absorbs `pgl/state`, `s_in` then `s_out`, after `fresh/cm`, only when `w > 0`. So the
  tag binds `w`. `Ccs::words` ends with `w` when `w > 0`.

### The span layout

The witness of a column is its balanced ternary digits, one digit a lane. `folding/claims/layout.rs`
holds the layout (DR-030, DR-033's item 4). An own column takes a `Span`, `Field` on 41 lanes or `Lane`
on one lane, for a value that is −1, 0 or 1. Every column of `F'` but the constant is a field
value. The lanes follow in column order, 64 to a ring element, so a field value may straddle two
elements (`Layout::from_spans`, Lean's `spanLayoutC`).

- **A wrong layout breaks completeness, never soundness.** The range check covers every lane, so
  soundness needs nothing of the spans. Completeness needs every lane column to hold −1, 0 or 1
  (Lean's `Block.FitsSpans`). The prover adds 1 to round 0's value at 0 when a column does not fit
  its span, so the step then fails with `RoundSum`.
- **The prover reads an element by its pieces**, one a column with lanes on it, when the element has at
  most 8 pieces and their patterns are among the first 256 (`PIECES`, `PATTERNS`). It reads any other
  element by its block (`Owners`). Lean proves the rewriting for any choice of pieces
  (`blockC_eq_sum_pieceC`, `sum_blocks_pieces`).

### The prover

`prove_lane` in `folding/prove.rs` pads the assignment, commits it, proves the step, runs the verifier
on its own bundle and then computes the next witness. The verifier's output is the next accumulator.

- **The run's state** is `LaneRunState`: the accumulator, its witness and its claims. The backend owns
  the witness between steps. The claims are the witness's claims at the accumulator's point. Each step
  carries them to the next as `x₀ + c·x₁`, so no step reads the running witness for them
  (`accClaimsC_fold`).
- **The honest `F` is zero.** Both folded rows of an honest input vanish at the sum-check's point.
  `prove_on` takes `F` as a parameter, so the tests can send the `F` of each `lane_fs/step.json` case.
- **The compression's fresh sum-check** runs the same kernels from the empty accumulator `u_⊥`
  (`LaneFresh`, Lean's `freshGame`).

### The merged sum-check

`folding/sumcheck/tables/` holds the prover's tables, `LaneTables`. Each kind of round sums the
polynomial in its own form.

- **The coefficient rounds** (`coefficients.rs`), the first six, work by ring element. Round 0 binds no
  coefficient bit, so the fresh witness's entries are its digits, and the range term is a sum of
  small integers (`Secret::range_round0`). Rounds 1 to 5 sum integer products of the digits
  (`Secret::range_bound`). The accumulator's term comes from its claims at its point
  (`LaneInputs::claims`).
- **The position rounds** (`positions.rs`) step each line from point to point by its slope. They read
  each matrix's line once a point and take a repeated matrix by squaring (`Power`).
- **The bind at the sixth round** takes each ring element to one element of `E` a position. It is
  linear, so each matrix's table comes from the bound witness entries.

Each form has a Lean lemma that it equals the plain sums (`RoundZero.lean`, `RangeBound.lean`,
`PositionRound.lean`, `BindLinear.lean`) and a test that compares them. The host checks every round's
sum (`support::sumcheck::ProverRounds`).

`folding/sumcheck/direct/` holds the sum-check of the
[direct proofs](#direct-proofs-for-one-step-runs), which runs over the packed assignments (DR-034).

The witnesses are zero from a public element on, and every kernel stops there. The bounds are lengths:
the assignment's live elements, the last row with a cell and a count of what was folded into the
running witness. None of them reads a value.

### One generic ring for secrets, public data and the permutation

`Ring` in `pgl-arith` is `Clone`, by-value operators, `zero`, `one`, `from_fq` and `times`. It gives one
implementation of each of these:

- **The table fold.** `support::sumcheck::fold_table` binds the public `eq` tables and the secret tables.
- **The permutation.** `pgl_hash::poseidon2::permute_with` takes its S-box as a parameter and runs on any
  `Lane`. On the builder's `Affine` with the `pow7` gate it is DR-009's circuit. The transcript runs a
  separate native permutation on `Fq` words (`poseidon2/native.rs`), from the same constants.
- **The final check's equation.** `folding/decide.rs::equation_of` gives the folded rows under the
  multipliers rebuilt from the generators, for the prover on `Secret<Rq>` and for the verifier on
  `Rq`.

### The final check

`decide_lane` runs on the prover's secret witness, through a backend, in constant time, and declassifies one
bit. `lane_decide` runs on the final proof's public witness, with no backend and without the `prover`
feature, in variable time. Both open the commitment, compute the claims at the carried point, check
the equation and check the norm. The verifier computes the norm itself. The prover compares each coefficient
with the bound (`Secret<Rq>::inf_norm_le`) and never produces the norm.

## The step circuit and the IVC

`F'` is the circuit that checks the previous fold and links the states (DR-018). It exists once, in
Lean. Rust reads its CCS and runs its witness program, and builds no row of it. An application
exists once, in Rust. Lean never sees a user's block.

### The step builder

A caller describes one step of its application once and gets the `Ccs` and an `execute` that fills the
assignment (`circuit/ccs/builder.rs`; DR-014, decision 10).

```rust
let mut b = StepBuilder::new(Row, 1, 0);                // w = 1, no private input
let x = b.input_state()[0];                             // column 1
let t = b.square(x);                                    // row 0, column 3: t = x²
let u = b.mul(t, x + t);                                // row 1, column 4: u = x³ + x⁴
let step = b.finish(&[u + x])?;                         // row 2 defines column 2, the output
let z: Assignment = step.execute(&s_in, &[])?;          // private inputs: &[Secret<Fq>]
```

- **The data.** `Var` is a column the builder handed out (input state, private input, gate
  output). Output state columns are never handed out, so no form reads one. `Affine` is a sparse
  form `Σ v·z_col`, the constant on column 0, sorted by column with no zero coefficient (Lean's
  `Form`), so a row's cells come out in `formCells`' order without a sort. Rows are appended as
  the caller calls, so each matrix is sorted by row. That is Lean's `formRows` order, which the pp
  digest hashes.
- **Columns and rows.** Column 0 is the constant, `1..=w` the input state, `w+1..=2w` the output
  state, then the private inputs, then one column per gate. There is one row per gate or assertion,
  then one per output coordinate. `finish` pads both to one power of two, the larger, so golden's 166
  rows and 183 columns become 256 and 256.
- **Two row kinds.** `StepBuilder<K: RowKind>` is generic over a sealed kind. `Row` is SuperNeo's gate
  `a·b − c + s^7 = 0` (DR-032), the row of `F'` and of every IVC application. Its gates are
  `mul(a, b)`, `square(a)` and `pow7(a)`, Poseidon2's S-box, one row and one column each, with the
  assertions `assert_mul(a, b, c)` and `assert_pow7(a, c)`. `Pow7` is the row `v = a^7` with the gate
  `pow7(a)`. A gate the kind cannot express is not a method of its builder.
- **`execute` reads the cells.** Every row defines at most one column, linearly, and reads no later
  column. `execute` computes each column from its row's own cells and then checks every row on the
  finished assignment. It reveals one bit, `Reason::Satisfied`. So it computes and checks the
  matrices the prover proves, with no second copy of the forms.
- **Refusals.** `finish` refuses a wrong number of outputs and a form that reads a column outside the
  ones handed out so far. It accepts a state column that no cell reads, since `F'`'s state hash binds
  `z_i` whatever the block reads (DR-018, Phase 9). `execute` refuses inputs of the wrong length and
  an assignment that misses a row. A `Var` from another builder that lands inside this builder's
  range is not caught. It aliases that column, and `execute` still computes and checks a consistent
  assignment.
- **Verifier-only build.** Everything but `execute` and `ExecuteError` compiles without `prover`.
- **Adapted from SuperNeo** (`crates/nightstream/src/application/{mod.rs,builder.rs}`,
  Apache-2.0; `NOTICE`): the handed-out variables, the sorted affine forms with their merge, the
  gates that each define a column, `finish(outputs)`, and `execute` then `check`. Its fixed state
  width of 4, its recipe expressions and its per-call `Result`s are not adapted.

[DESIGN-HISTORY.md](DESIGN-HISTORY.md#the-step-builder-dr-014-decision-10) gives the alternatives
considered for the builder.

### Lean's package

`Package::from_bytes(ccs, witness, inputs)` reads `F'`'s CCS, its witness program and the width of its
input slot from `vectors/lane_package/` (DR-018, Phase 7a).

- The loader checks once what running the program relies on: the batches, the traces, the nesting
  bound and that every cell reads the circuit's own columns.
- `Package::assignment` runs the program on the input slot's values and checks every row of the CCS
  before it returns.
- The package gives out no CCS. `F'` alone is a complete CCS in which `z_{i+1}` is free, so a key on
  it would accept state chains that follow no application.
- `Package::state_width` gives the width of every application's state. `Package::profile` gives the
  profile Lean emitted the circuit for, v1's for every package.
- Copies of a package share its CCS and its program.
- At v1 `F'` takes 93,783 columns and 93,854 rows (`laneFprimeOn_v1_sized`), and its input slot takes
  3,843 columns (`laneInSlot_width_v1`).

### The assembly

`LaneAssembly::new(package, block, &spans)` attaches one application to `F'`, as Lean's `assemble`
does. `LaneAssembly::batch` attaches several, each on the largest column exponent any of them needs.

- An application is a `StepCircuit`, built with `StepBuilder<Row>`. `StepCircuit::fields()` gives v1's
  reference spans, one field span an own column.
- The assembly derives the interface from the package. It checks the row kind, the state width, every
  invariant of the block's cells and the fit (`AssemblyError`, `CellRule`).
- A block's first row is 93,862 and its first own column 97,635 (`v1LaneFirstRow`,
  `v1LaneFirstColumn`). `F'` and the block together take at most `2^25` rows, the `2^ℓz` columns and
  `2^19` ring elements (`v1LaneFits_room` in `formal/ProtogaLattice/Proofs/FPrime/V1.lean`).
- `LaneAssembly::to_ccs` builds the assembled CCS, an application's only public CCS.
- It builds without `prover`.

**One package serves every `ℓz`.** Lean emits `F'` at `2^17` columns. The assembly widens it to the
least `2^ℓz` that holds the block's columns and keeps every cell. Lean defines that widening once
(`FqCCS.padCols`) and proves that `F'` alone at any `ℓz ≥ 17` is the package widened
(`v1LaneAlone_eq_padCols`). `pgl/pp` is the digest of the assembled CCS and its layout, and `Ccs::words`
holds `2^ℓz`, so the digest fixes the width.

### The IVC run

`LaneIvc` is the prover's run in one slot (Lean's `LaneIVC`). Its running instance is the accumulator
itself, and its fold index is the step's `i − 1`.

- **`start(assembly, setup, backend, z0)`** checks that the setup's profile and lane protocol are the
  package's, that its CCS and layout are the assembly's, that the input slot holds its fields, and that `z0` has the
  application's width (`IvcError::{Profile, ForeignSetup, Slot, StateWidth}`).
- **`step(private_inputs)`** refuses step `L + 1` first (`IvcError::Full`). It runs the application's
  `execute` on `z_i` and the private inputs. From the second step on it folds the last assignment into
  the accumulator with `prove_lane`. The first step folds nothing, since `F'` turns its verifier off at
  `i = 0`. Then it fills the input slot in `laneInputVals`' order, runs the witness program, and keeps
  the columns for the next fold, `F'`'s as public values and the block's own as secrets.
- **`finish()`** folds the last assignment at index `n − 1` and returns the final proof, or `None`
  after no step. The backend hands over its witness buffer, so the run never holds the witness twice.
- **On an error** `step` leaves the run as it was, except for `IvcError::Package`. `finish` consumes
  the run.

### The IVC key and the final proof

- **`LaneIvcKey`** is the IVC verifier's key. Only `LaneIvcKey::new(assembly, seed)` builds one. It takes
  the assembly by value and derives `pgl/pp`, the tags, the public and private cells and the commitment
  key. `verify_lane_ivc` and `LaneFinalProof::from_bytes` take no other key type, so a key on a CCS that is not an
  assembly does not compile there. `prover_setup()` gives the same setup to the prover.
- **`LaneFinalProof`** holds `U_n`, the last fresh instance's input state, the last fold's bundle and
  `U_{n+1}`'s witness, which stops at the assembly's live elements. It is wire kind 14, and `SPEC.md`
  section 4.6 gives its bytes. The step count is not stored. After 64 steps of the reference
  application it takes 32,103,765 bytes (`final_bytes` in `vectors/ivc/ivc_v1.json`), the same after
  any number of steps.
- **`verify_lane_ivc(key, n, z0, zn, proof)`** gives the first reason that applies: `StateWidth`,
  `Steps`, `Encoding`, `OutputHash`, `Step(Reject)` or `FinalCheck` (Lean's `IVCReject` and the
  decoding). Past 64 steps the last fold's index is 64 or more, so the reason is
  `Step(IndexAtCap)`. The final check opens `U_{n+1}` at the norm bound of `n` folds.
- **`LaneIvcKey::state_hash`** is Lean's `LaneIVC.stateHash`, one sponge pass under its own tag over
  `pp`'s 4 words, `i`, `z0`, `zi` and the accumulator's digest, 17 elements at v1.

## Compression

`compress/` ports SuperNeo's `ns-compress` to our key and claims (DR-028, DR-033's item 6). It builds
only with the `compress` feature. Its module table names what each file ports and from which SuperNeo
revision.

### The compressed final proof

One `CompressedFinalProof` covers all the runs of a transaction. It has no last fold. For each run it
carries `U_n` and the last fresh instance `u_n`, and it has one argument for all of them (Lean's
`CompressSetup.game`). The direct proofs of one-step runs omit `u_n`'s commitment.

- **`compress_lane_ivc(prover_key, runs)`** takes each run before its last fold and leaves it as it was.
  `compress_finished_runs` does the same and consumes the runs.
- **`verify_lane_ivc_compressed(verification_key, runs, bytes)`** takes each run's `RunStatement`: its
  key, steps, `z0` and `zn`. It checks each run's widths and steps, decodes, recomputes the state
  hashes and then checks the argument (`CompressedReject::{Run, Encoding, Argument}`). The run count,
  the steps and the matrices are not stored in the proof. They come from the statements.
- **All the runs of one proof share one lane protocol.** The proof takes at most 64 runs
  (`MAX_RUNS`).
- **Wire kinds.** Kind 15 is the general proof, and kind 17 the direct proof of
  [one-step runs](#direct-proofs-for-one-step-runs). The decoder still reads kind 16. `SPEC.md`
  section 4.7 gives the bytes.

### The claims and the argument

A run of two or more steps has a running claim, `U_n`'s final check at the bound of its `n − 1` folds,
with a lookup table for its norm. Every run has a fresh claim, `u_n`'s witness at the end point of its
own fresh sum-check. The prover commits `W`, all the witnesses, before that sum-check draws, so the
fresh claim needs no table. It then commits `V`, the lookup's inverses, runs the main sum-check and
the key's sum-check, and opens everything with Akita.

- `W` and `V` are each committed once, and the opening reuses the commitments.
- The transcript's tag takes the lengths of the commitments from Akita's profiles, so it does not
  depend on the proof.
- With ideal openings, the argument's error is at most `2^−120` for up to 64 runs and 128 claims (Lean's
  `error_le_v1` and `v1_error_128`; `layout::error_bits` computes it for a given set of runs). Akita's
  own error and the errors of the fresh sum-checks are separate terms.
- Compression runs on rayon's threads.

### The key and the schedules

- **The key polynomial** holds the Ajtai key's coefficients. At v1's `2^19` blocks it has 30 variables,
  and its `17 · 2^25` cells take 4.6 GB (computed, `compress/key.rs`).
- **The verification key** is a pin. `VerificationKey::new(seed, blocks)` accepts only the pinned seed,
  with `key30.vk` for v1 and `key20.vk` for the tests. So a verifier never commits the key.
- **The schedules** are Akita planner files in `protogalattice/artifacts/`, compiled in. A row names the
  variable counts of the key, `W` and `V`, and the layout takes the first row that holds the runs. The
  table in `compress/akita.rs` gives the row for each number of runs.
- **Capacity.** The general rows hold 32 fresh claims alone, or 31 claims with at most 8 running ones.
  The layout refuses more with `CompressError::Layout`. Lean's theorem covers 64 runs, so the rows set
  this limit. `ProverKey::check_lane_layout` checks it before any witness exists, and the live prover
  calls it before it folds.
- **The boundary to Akita** is `compress/akita.rs`. Another Akita revision or schedule changes that
  file and the artifacts.

For the registered seed and schedule, the live prover loads the pinned verification key and checks the Akita setup prefixes for general openings. A direct argument binds the pinned key bytes in its statement and opens only `W`. The prover retains the seed until an operation needs the Ajtai key words. Before a general opening, it commits the derived words under the registered schedule and checks that commitment against the pin. Lane provers share those words and can request an NTT prefix up to a byte budget. Eager preparation remains available to applications that prewarm their general prover.

### Direct proofs for one-step runs

When every run has one step, each running accumulator is the public initial one, and the prover opens
the packed assignments directly. At most 64 such runs fit, if their packed width fits a pinned row.

**Direct-assignment final proofs (DR-034).** The prover emits wire kind 17 for a single-group proof over the packed private assignments. Kind 16 reads previously issued direct proofs with full round coefficients. The decoder dispatches on the kind before reading the run parts, checks one-step eligibility for every direct run and derives the Akita row from the registered layouts. Kind 15 still requires a full fresh commitment for every run, including previously issued one-step proofs.

The direct prover declassifies the evaluations of the scaled quotient at `batched_sumcheck`. The prior public claim and the transmitted tail recover its constant term. Multiplication by the public equality polynomial is injective over the field, including when its slope vanishes. The quotient evaluations therefore reveal the same round polynomial that the verifier absorbs. [DR-034](../paper/decisions/DR-034-direct-fresh-compression.md)

When `StepCircuit::execute` solves a witness, it reads matrix cells only for rows that
define a column. The cursor skips short runs of assertion rows in order and uses the
builder's sorted row numbers to seek past runs of 64 or more. The subsequent satisfaction
check still evaluates every row, including assertions.

### ARM64 sum-check

For [`DirectFresh.scalarMainGame`](../formal/ProtogaLattice/Proofs/Compression/Fresh/Direct/Assignment.lean#L385),
`prove_fresh_only` binds pairs of witness and weight rows in place. After the first two messages,
each remaining round within a chunk takes four rows at a time. It writes the two interpolated
rows `(w₀, g₀)` and `(w₁, g₁)` into the consumed prefix and sums `w₀g₀` and
`(w₁ − w₀)(g₁ − g₀)` for the constant and quadratic coefficients. Rust reconstructs the linear
coefficient from the claim and draws the next challenge.

On little-endian AArch64 with 64-bit pointers and NEON, [`pgl-arm64`](../arm64/src/lib.rs)
does both operations in one pass. The unpublished crate checks the field layout at compile
time and the slice length before entering [assembly](../arm64/src/bind.s). A chunk starts with
at most 2¹⁵ cells, so the first bind leaves at most 2¹⁴ rows. Each of the four coordinate sums
then accumulates at most 4,096 pairs of 128-bit products. A third word counts carries until
`Fq::from_u160` reduces the sum. Other targets use the Rust loop. The ARM64 differential test
compares both coefficients and the entire buffer with that loop.

The [affine assembly macros](../arm64/src/affine.s) also handle two contiguous operations.
`scale` fills a row of the equality table from the low-bit factors and one high-bit factor.
`bind_pairs` interpolates adjacent entries of the direct prover's public lane masks. Both
write two results per iteration after a possible single leading result. Witness tables stay
in their existing secret buffers. Copying those tables to make contiguous inputs cost more
than the assembly saved on the M5 Ultra.

For a large equality prefix in a Rayon worker, the prover divides the output among workers
in that pool. Each piece can start or end inside a low-bit row. For the direct matrix weights
the prover now uses the same [column patterns](protogalattice/src/circuit/ccs/mod.rs) as the
folding claims. The setup holds only the indices and public coefficients. The prover computes
the pattern values afresh at the current point and reads the original cells for groups without
a pattern.

### Metal and concurrent final checks

Keys and verifiers use one shared pool for Akita and the direct one-step batch. The pool has at most 16 workers.

Compression uses the CPU by default. On Apple Silicon with the `metal` feature, a key tries to open both the masked commitment device and Akita's kernels before setup. If either is unavailable, the key uses the CPU. Otherwise it uses Metal for supported sizes of masked commitments, key folds and openings. Once a GPU operation starts, a failure returns `CompressError::Metal`. The prover never retries a failed operation on the CPU.

The sum-checks run on the CPU. `pgl_metal::ProductSumcheck` gives the same messages, is slower and does not detect a failed command buffer. On a 30-core M5 Ultra that other work shared, the direct batch's sum-check took 20 ms on the CPU and 2,232 ms on the GPU at `2^25` cells, and the key's took 3.8 ms and 13.3 ms at `2^19` (medians of nine).

**Concurrent final checks in the compression verifier.** After replaying the transcript, the verifier evaluates the matrices' part and checks the Akita opening at the same time. The direct-fresh verifier checks each fresh round while it replays the transcript, since a factored round is expanded from the running claim, and evaluates the batched fresh values alongside them. Each result is then examined in the original order, so a rejected proof reports the same reason as before. On the live Small create this takes first verification from 21 ms to 15 ms on a 30-core M5 Ultra (two warm samples each).

## Joint application and memory circuits (DR-038)

`JointMemoryShape` owns the padded ROM and derives its digest at construction.
The constructor accepts 32-bit words. The circuit uses these constants in the
record expressions and both state hashes. Neither `root` nor `public_witness`
takes a second ROM. A changed image requires a newly assembled circuit.

`JointMemoryShape::circuit` compiles the application callback and the memory constraints
into one `StepCircuit`. The callback receives the authenticated application state, its
private inputs and the same ordered `MemoryPort` variables the memory rows constrain.
It must constrain the operation pattern, addresses, data and next application state.
Callers choose the circuit and key before proving. Assembly rejects layouts that do
not fit. The circuit adds no proof format, verifier mode or fallback.

### Generating the joint step

The [Lean reference](../formal/scripts/Create/Joint.lean) builds a concrete
registration from the geometry, transition, application fragment and padded
ROM. It separates circuit construction from execution. Routing topology comes
from the dimensions. Only the assignments depend on the captured accesses.
`registerTemplate_eq` proves that substituting the ROM and its recomputed
digest before lowering gives the same Lean result as direct registration,
including errors, spans, row order and assignment instructions. Substitution
precedes sparse normalization because a zero constant can remove a cell.

[JointProgram](../formal/scripts/Create/JointProgram.lean) supplies the slot
equations, record expressions, switch equations, digest tags and history order.
[The generator](../formal/scripts/joint_rust.lean) renders these into a private
[native module](protogalattice/src/circuit/memory/joint/generated.rs).
Run `python3 tools/joint/generate.py` after changing it. The module uses the
existing Rust builder, Waksman traversal and hash gadgets. It calls the
application once between memory routing and the final digest. The closure may
allocate intermediates or return affine forms. The Rust package needs no Lean
installation, new artifact or runtime dispatch. Geometry selection, setup
reuse, F′ and the verifier's registration rules are unchanged.

The [source proof](../formal/scripts/Create/JointRust.lean) checks the
formatted Rust file against the reference for each geometry and transition.
It interprets the generated subset using builder and hash operations as
primitives. The callback receives the same state, auxiliary variables and port
fields on both paths. The registration theorem specializes this comparison to
application fragments with assertion rows and affine outputs. See the
[host contracts](../TRUST.md#generated-rust-and-native-registrations).

[Local comparisons](../tools/joint/README.md) export both native registrations.
Rust checks the number of private inputs, the column defined by each row,
the assignment and zero padding. Lean decodes the generated matrices, checks
the wiring and compares the registration with the specialized Lean template.
[Native.certify_iff](../formal/scripts/Create/JointAssignment.lean) includes a
separate pass over the sparse equations. See [TRUST.md](../TRUST.md) for the
application and registration assumptions behind the refinement theorem.

### Routing

The joint circuit orders targets by slot, terminal ROM cell, then terminal RAM
cell. `waksman::OutputMask` tracks one omitted interval. A merge needs both
inputs if either output matters. The child intervals omit pairs entirely inside
the gap and account for unpaired bypass wires (`Waksman.pair_interval` and
`Waksman.child_interval` in Lean). The same mask determines the circuit size,
switch order and public witness. The host computes a complete matching to find
switch settings, then emits only retained choices and RAM terminal stamps.
The verifier never takes a full matching as input.

Use `bit_inputs()` for the leading bit columns eligible for `Span::Lane`. The first
output of each Waksman switch needs a field span. Application inputs use the spans
justified by the application's own constraints.
`public_witness` routes public traces using data-dependent indexing and sorting. It
returns one step's inputs and updated RAM. Keep the same `LaneIvc` after compression.
The verifier builds the statement from trusted values with `root` and checks the
expected step count. The counter example and negative cases are in
`crates/protogalattice/src/tests/lane_ivc/ivc_joint_memory.rs`.

**Runs are linked only through one value.** Each WASM run's final `comm_chain` enters the ledger's
transaction commitment, which the interleaving's final words must equal. No state, memory root or
timestamp passes between runs. These checks are the application's and stay in Rust.

### Live Starstream adapter

This section describes the adapter in
[`starstream-live.patch`](pgl-starstream/live/starstream-live.patch), which the live benchmark builds.
[Joint transactions](#joint-transactions) describes the API that Starstream uses without the patch.

`TransactionRun::push` builds one joint lane per WASM instance and one for
the interleaving. Each step uses the application rows of its trusted template.
`JointBlock` substitutes the input state and the ordered port variables directly
into these rows. It maps the captured pad bit to `1 - active` and rejects references
to the capture's global timestamps. Every step computes local stamps from zero.
Application output words enter both the rows and the outgoing digest.

For creates, one interleaving batch occupies one joint step. At eight multi-step WASM
lanes, the adapter selects 64 interleaving rows per step. Below that limit
it uses 16. The prover counts traces longer than one step and the verifier
counts registered multi-step WASM lanes, excluding interleaving itself. The cache key
includes the selected width because the same ROM can occur at both widths.
[ExecJointBlock.v1RunningWasmCount](../formal/tests/Exec/ExecJointBlock.lean)
proves these counts agree for positive widths and minimal final padding.
The capture geometry allows 64 steps, the lane limit from DR-002.

For the one-step base case every running accumulator is the public initial
accumulator. The existing DR-034 prover opens the packed assignments directly.
A longer lane requires the general opening for the entire transaction.
The live verifier enforces kind 17 for all-one counts and kind 15 otherwise.
It rejects kind 16 and mismatched encodings. The generic library decoder still reads historical proofs.

`LaneAssembly::batch` takes the maximum column exponent required by the trusted
templates. Each lane uses that exponent. Padding leaves the cells and occupied
lanes unchanged (`v1LaneAlone_eq_padCols`). Cache entries require an exact match
on the set of templates because a larger template can change this exponent.
Register each distinct pair of WASM geometry and padded ROM once. The live
adapter also compares the complete interleaving ROM. A change to either set
rebuilds the batch, including prover key preparation. The ledger installs a
replacement verifier only after the new submission verifies.

The ledger resolves each WASM image and entry state from `PreparedVerification`.
For interleaving, the ledger registers a strictly increasing list of method
hashes. The table can include internal calls and effects absent from the public
transaction (Starstream's `step.rs::method_table`). Both verification entry points
compare the submitted table to the registration. Only registered words feed
Starstream's `memory.rs::preload_tables`.
[ExecJointLive.v1LiveMethodROM](../formal/tests/Exec/ExecJointLive.lean)
proves that after schedule admission, the modeled preload contains exactly
eight words per method and address `8 * i + j` holds registered limb `j` of
method `i` for all valid indices.

A claim carries the step count, final RAM and final application state.
`TransactionVerifier` recomputes the initial and terminal digests with the same trusted
ROM and checks the transaction commitment and terminal conditions before verifying
the compressed argument. The trusted lane package is `vectors/lane_package`.
The verifier reads no caller-provided endpoint digest. This adapter requires public
traces and images. It publishes the entire final RAM, including unchanged cells.

**Live create registration.** The ledger supplies one trusted schedule per
transaction. The adapter checks the ordered coroutine and source profiles,
automatic shape, lane counts, method dictionary and joint header before
preparing the programs.
[ExecJointLive.v1LiveRegistration](../formal/tests/Exec/ExecJointLive.lean)
gives one admissible schedule and kind for fixed registered descriptors and
counts. Selecting the registration and mapping the Rust fields to those
descriptors remain ledger and adapter obligations. The theorem leaves the
bytes of a valid proof unconstrained beyond its kind.

**Automatic WASM sizing.** The live adapter builds one joint WASM circuit for
all coroutines in the transaction. It sizes the circuit from their preloads and
active accesses. The verifier checks the dimensions against the trusted limits
and requires the automatic step limit to equal the longest submitted WASM run.
Only preload widths determine the source profile used to authenticate a WASM
program. The automatic trace uses its own row and fold counts, up to 512
normalized rows in each of 64 folds. The fixed Medium and Large profiles
authenticate the original source and use 498 rows per joint step. Their 32
steps cover the same 15,936 rows as the source's 24 batches of 664. Both
sides derive that schedule from the source tag and keep each named
application separate from the active automatic application. No proof selects a second layout
after a failed attempt.

The live prover measures each trace in parallel chunks and takes the maximum
of each width across all chunks and the preload. Once it has selected the
geometry, it prepares the WASM runs and interleaving concurrently. The WASM
runs retain their transaction order.

When a run uses a separate batched program, the prover keeps the fixed source
program and its preload for the next capture. Reuse requires the same source
profile and equal preload maps, including every memory ID, address and value.
Each capture builds the batched program and witnesses from the current inputs.
The verifier constructs its own programs from the supplied sources.

The capture geometry describes the source columns, including run-wide stamps.
The joint circuit reads the operations and computes its own step-local stamps.
`Unified.automaticWasmBounds` proves the local geometry and field packing bounds
for positive slot counts through 4,096, ROM address widths through 14 and RAM
address widths through 12, independently of the run length. Key fit and lane
length are separate checks. The verifier supplies the capture geometry, ROM,
RAM and initial application state in `RunStart`. Registration checks the
geometry and ROM against the compiled circuit and hashes the initial RAM and
application state with the registered ROM digest.

Interleaving has its own geometry. The [live adapter](#live-starstream-adapter)
uses the same memory constraints for automatic and fixed profiles.

### Joint transactions

[`TransactionProver::start`](pgl-starstream/src/live/prove.rs) creates an empty run.
The first `push` establishes the ordered WASM roles and programs, followed by
interleaving. Every append checks all lane capacities, layouts and memory
operations before advancing any lane. Rejected input leaves the prefix usable.
An error during folding invalidates the run because some lanes may have advanced.
`compress` borrows a complete prefix. The run keeps its witnesses in memory
during compression so the caller can push more steps afterward.

The [scheduler](pgl-starstream/src/live/prove.rs) counts the folds due on
each push. The first step of an empty lane leaves a pending assignment.
Every later step folds the previous assignment, including after a resume.
The prover runs lanes with no folds first, in concurrent batches bounded
by the available CPU threads. These lanes do not use the folding backend.

Each folding lane gets one thread, then the lanes divide the remaining
threads in proportion to their fold counts. Each batch fits the host's CPU
budget. A lone lane and compression can use the whole CPU. Scheduling
changes execution order only. The proof keeps the original lane order.

The verifier chooses the transition when registering trusted templates.
Native executions carry memory and application state between segments. Each
segment supplies its starting images and must continue the previous boundary.
The proof opens the terminal application words and a RAM commitment (DR-040).
Starstream checks its own ledger, token and transaction rules. Public exports
open the entire RAM (DR-038). Histories (DR-039) start fresh memory for each
transaction and bind both boundaries and its digest. For both public formats,
[`TransactionVerifier::verify`](pgl-starstream/src/live/verify.rs) checks the
[transaction rules](pgl-starstream/src/transaction.rs) against the supplied
statements before verifying one joint proof.

When migrating from `load_sizes`, choose the loader by RAM disclosure.
`TransactionProver::load` and `TransactionVerifier::load` commit to RAM.
To preserve the old full-RAM opening, use
`TransactionCircuits::load_public(...).into_prover()` and
`TransactionVerifier::load_public`. For histories use `load_history` on
both the circuits and verifier.

The batch pads every circuit to the widest one, so both sides must load the same
set of circuits. The prover holds the witnesses of all runs in memory. One
argument admits at most eight lanes with more than one step, including interleaving.

### Explicit checkpoints

Only [`TransactionRun::checkpoint`](pgl-starstream/src/live/checkpoint.rs) exports
the run. The caller decides whether and where to save the returned bytes.
Each [lane](protogalattice/src/lifecycle/run/checkpoint.rs) stores its running
accumulator, live witness columns and pending fresh assignment. The transaction
also stores the lane order, claims and history inputs. Neither the setup nor
worker scheduling is serialized. `TransactionProver::resume` restores the prefix
with the same registered circuits and setup without replaying prior transactions.
Lane timings measure only work since the latest resume. Native callers still
supply the next segment's initial state and RAM.

The bytes contain private witnesses. The caller must protect confidentiality
and authenticate storage. The version and checksum catch incompatible formats
and accidental corruption. A checkpoint cannot replace proof verification.

## Fold three Starstream change spends (DR-039)

`JointTransition::Boundary` carries the state of an unfinished application
into its next step. `JointTransition::History` commits to the transaction ID
and both application and memory boundaries when the whole invocation fits
one step. Selection happens when compiling the joint block. Both use the
same application constraints, permutation, lane prover and compression key.

[ExecChange.v1ChangeGeometry](../formal/tests/Exec/ExecChange.lean) specializes
the batch capacity and divisibility checks to one invocation. The adapter
requires a batch of one and positive capacity before setup, on both WASM
and interleaving runs.

The [history verifier](pgl-starstream/src/live/verify.rs) separates prover
captures from verification. The prover emits one step count, terminal state
and RAM per invocation. The verifier registers one static WASM template
and one interleaving template and rejects templates containing trace rows
or operation logs. It uses the same boundary and transaction checks as
the live create verifier. Each of four histories receives the same three
transaction IDs, in order.

The Starstream adapter resolves the coordinator and payment constructor
from the original program. It applies the consumed Coin snapshot before
resolving the storage setter. Each WASM role uses the registered 181-row
geometry. The 20 active interleaving rows fit one 32-row batch. The original
create benchmark keeps its 16-row batch.

The [create history test](pgl-starstream/tests/unit/create_history.rs) uses
the same history transition for three independent calls to the benchmark.
Each call resets application memory. The test finishes the one- and two-step
prefixes to obtain the fold messages, then checks the three-step run against
[Lean’s trace and joint proof](../vectors/README.md#three-starstream-creates-with-two-folds).
Lean generates the parameters, commitments, fold proofs, running witnesses
and complete compressed proof from Starstream's proofless transaction,
witness and application rows. The Rust test hashes each running witness
and compares the proof bytes. The [checkpoint example](pgl-starstream/examples/create_checkpoint.rs)
resumes the two-create prefix in a fresh process and compares the complete
three-create proof with the same Lean output.

Joint memory routes equal words in original index order on both sides of
the permutation. Padding and a real zero record can have the same value.
A stable order gives both provers the same routing bits and commitments.
Earlier proofs still verify because the circuit checks the permutation
without prescribing the tie order.

## Compact lane packages (DR-035)

Use `Package::from_protocol_bytes` with `LaneProtocol::CompactV2` and the trusted v2 CCS and witness program. The ordinary constructor selects v1. The prover, verifier, state hash and wire decoder derive their protocol from the package or verifier key. Version 2 encodes c₀ once and recovers the canonical representative for Akita. Each package's public-parameter digest binds the regenerated circuit and layout.

The compact witness recipe and sparse CCS use the Karatsuba basis emitted by Lean. Applications verifying an earlier compact proof load its original trusted package.

## The Starstream front end without the old Nightstream crates

Status: accepted by the owner, 2026-12-09.

The adapter at `f7743762` built the WASM and interleaving circuits and their witnesses with crates from `LFDT-Nightstream/SuperNeo-deprecated` at `730c07e9`. The port retains the application rows and witness generation. The application circuits remain outside the Lean specification (see the `pgl-starstream` crate documentation).

### What moves and what replaces it

| Old item | Replacement |
|---|---|
| `neo_math::{F, Fq}` | `pgl_arith::Fq`, the same field `q = 2^64 − 59` |
| `neo_math::K` | `pgl_arith::E`, the same field `F_q[u]/(u² − 2)` |
| p3's `PrimeCharacteristicRing`, `PrimeField64` and `Field` methods (`from_u64`, `from_bool`, `as_canonical_u64`, `try_inverse`, `NEG_ONE`, `ORDER_U64`) | one trait, `pgl_application::FieldOps`, implemented for `pgl_arith::Fq` |
| `neo-params` (`Q`) | `pgl_arith::Q` |
| `neo_ccs`: sparse R1CS, `check_ccs_rowwise_zero`, `CcsError` | ported to `pgl_application::ccs` |
| `neo_ccs::crypto::poseidon2`, width 12 | ported for the frontend. Starstream's `transaction_commitment` hashes with it, and Starstream's tests check that commitment against the create and spend commitments exported at Nightstream `e57744b`. |
| `neo_application`: `R1csBuilder`, `TaggedR1csBuilder`, the column registry, memory catalog, memory check, continuity, range checks, `event_commitment`, `MemoryPreload`, `MemoryPortActivation` | ported to `pgl_application` |
| `nightstream::nebula` without its prover: `Geometry`, `Program`, `Layout`, `Application`, `R1csApplication`, `Run`, `live::{circuit, Run, Step}`, `batched_slots`, `RangeCheck`, `SharedColumns` | ported to `pgl_application::nebula` |
| `nightstream::application::{Affine, private_variables}` | ported to `pgl_application`, without the F′ recipe writer that only the old prover reads |
| `neo_wasm`, all of it except the Rocq exporter `bin/export_wasm_rocq.rs` | ported to `pgl_wasm` |
| `nightstream::{Engine, CpuProverPool, CompressionSetup, CompressionKey}`, `nebula::proving`, folding, lifecycle, `ns-compress`, `neo-ajtai`, `neo-reductions`, `neo-transcript`, `nightstream-fprime` | deleted with the old prover backend |

The frontend supplies the WASM circuit, R1CS builder and application witnesses. `Run::steps` executes the application and captures operation slots. The DR-038 circuit checks those operations in the same step as the application. The trusted application layout selects the state, auxiliary and memory port columns consumed by the joint circuit.

### Where the code lives

The two crates form a second Cargo workspace in `frontend/`, beside `crates/`.

- `frontend/pgl-application` depends on `pgl-arith`, `thiserror` and `rayon`.
- `frontend/pgl-wasm` depends on `pgl-application`, `wasmtime` 51 and `wasmparser`.

They stay out of the main workspace because `wasmtime` brings hundreds of crates, proc macros and licenses that `deny.toml` rejects. The main workspace's dependency policy does not change. `frontend/` has its own `Cargo.lock`. The ported code keeps `#![forbid(unsafe_code)]`. Using `pgl_arith::Fq` avoids p3's `QuotientMap`, whose `from_canonical_unchecked` is an `unsafe fn`. Where the old code needs a trait that `pgl_arith::Fq` lacks, such as `Ord`, `Display` or `Div`, the port changes the call site and leaves `pgl-arith` unchanged.

`crates/pgl-starstream` depends on `frontend/pgl-application` by path. The main workspace excludes `frontend/`, so `wasmtime` stays out of its lock file and `deny.toml`. `pgl-application` does not depend on the prover.

[`live::application`](pgl-starstream/src/live/application.rs) is the only conversion between the two. `template` builds the trusted relation that `TransactionProver::load` and `TransactionVerifier::load` take. `run_start` builds the public start. Both read the memory geometry from the `Program`, so a circuit and its images cannot disagree. State words at or above `q`, columns above 32 bits and operation flags other than 0 and 1 are errors.

Each ported file names its source file and revision in its module docstring, and `NOTICE` lists the two crates.

## Secrets and constant time

v1 is not zero-knowledge (DR-002). In the step prover and the prover's final check, this boundary keeps
side channels from revealing more than the proof does. Compression is outside it. Compression
declassifies the witnesses it proves under `Reason::Export` into plain buffers, which are not wiped, and
Akita's commitment and opening are not constant time.

### Where a secret can become public

- **`Secret<T>`** is defined in `support/backend/secret.rs`, with arithmetic between secrets and
  public values that delegates to `pgl-arith`. It has no `PartialEq`, `Ord`, `Hash` or value-printing
  `Debug`. A comparison is `ct_eq`, which returns `Secret<Choice>`.
- **`expose`** is visible only inside `support::backend`. Its only callers are the two device-upload
  staging points, `Upload::stage` and `LaneInputs::stage_assignment`.
- **`declassify(Reason)`** is crate-private. The `Reason` enum is the complete list of what v1 reveals.
  Its comments say what each crossing sends and why.
- **The prover's math takes secret slices**, a function of an index that returns secret entries, or a
  generic ring. It lives outside `support::backend`, so it cannot call `expose`. The step's commitment
  reads each column as a `Secret<Rq>`, which has no comparison. So a shortcut that skips zero columns
  needs an `expose` or a `declassify`, and the boundary test flags a new one of either. Compression's
  signed-digit paths do read raw digits, after `Reason::Export`.
- **`crates/protogalattice/tests/ct_boundary.rs` reads the sources.** It fails on any `declassify`,
  `.expose()` or `bool::from(` that is not in its list of reasons, files and functions. It also
  fails when a `Reason` has no reviewed site. A new crossing needs an edit there, in review.
- **Secret on entry.** `Assignment::new(Vec<Fq>)` takes the caller's buffer by value and classifies it
  in place. `Witness::from_bytes` decodes straight into a `SecretVec` of its final size, so a
  malformed input's partial witness is wiped too. `StepCircuit::execute` takes the private inputs
  already secret.
- **Zeroization.** `SecretVec` is wiped on drop, spare capacity included. Secret buffers are allocated at
  their final size. Register and stack temporaries are not wiped.

### The value-shaped operations are branchless

Each operation whose result depends on the shape of a secret value is written once, in
`pgl-arith` or `support/backend/secret.rs`:

- `lane_digits` and `single_lane_digit` (the encoding), and `outside_span`, which tells whether a
  column fits its span;
- `inf_norm_le`, which compares each coefficient's `|centre|` by `subtle`, and `ct_eq`;
- the range kernels `range_round0`, `range_one_bound` and `range_bound`, which sum in integers and
  reduce once a coordinate;
- `mul_challenge`, the next witness's product on small integers over all 64 digits;
- `dot`, `Scaled` and `TernaryScaled`, the claims' sums;
- the ring products `Products`, `Toom8Products` and `EvaluationProducts`.

These rules keep them so:

- **Loops run over public counts, and reads are at public indices.** The digits multiply the public
  words. They do not select them by masks, because LLVM turned those selects into branches on the digit's
  sign.
- **Sums stay unreduced and reduce once.** A piece of a commitment's sum takes at most `2^49` columns
  (`slot_wraps_lt_v1`).
- **Conditional selections of the field** use `core::hint::select_unpredictable`, which Rust documents as a
  hint. So the release assembly has to be read (open question 8).
- **The key's stream and the blinding mask's** reject a word of `q` or more by a jump. `key_elements`
  overwrites all 64 coefficients of an element. When one of the first 64 words is rejected, it zeroes the
  element first.

[DESIGN-HISTORY.md](DESIGN-HISTORY.md#load-bearing-decision-2-secrecy-typed-down-into-the-kernels-as-secret-bs-rules)
gives the reading of each kernel's jumps, by target and date.

### The encoding

A column's value `z` becomes the balanced ternary digits of `centre(z)`, so `Σ_t d_t 3^t = z`, and digit
`t` goes on the `t`-th lane of the column's span. `|centre| ≤ (q − 1)/2 ≤ (3^41 − 1)/2`, so 41 lanes
hold any field value. Balanced ternary is unique there, so any correct algorithm gives Lean's digits
(DR-010, DR-030). Below 41 digits, each round finds which of `c`, `c − 1`, `c + 1` is a multiple of 3 by
multiplying with 3's inverse modulo `2^64`, and divides the rest exactly by the same multiplication. v1
gives a field column 41 digits. From there `lane_digits` takes the ordinary base-3 digits of
`|c| + (3^40 − 1)/2` in five chunks of 8 and subtracts 1 from each. The quotient is the top digit, and
all digits take the sign of `c`.
`src/tests/encoding.rs` checks the digits at 0, ±1, ±(q − 1)/2 and every carry `(3^k ± 1)/2`.

### DIT and blinding

- **Data-independent timing.** The step prover and the prover's final check run under `with_dit`, on
  aarch64 CPUs that have it. DIT is per thread, so the CPU backend sets it on each thread it starts.
  On x86_64 the kernels assume that `mul` and `adc` take the same time for any operands.
  On Intel processors that expose DOITM, [Intel's timing guarantee](https://www.intel.com/content/www/us/en/developer/articles/technical/software-security-guidance/best-practices/data-operand-independent-timing-isa-guidance.html)
  covers listed instructions with DOITM enabled. The prover neither enables nor checks that mode.
  The assembly review checked branches. It did not establish operand-independent timing on Intel or AMD.
- **Blinded commitments.** `commit_blinded` computes `A(w + r) − A·r` for an `r` derived from a fresh seed of
  the operating system. Each key element is derived once for both sums. The encoding cannot be blinded
  this way, since balanced ternary digits do not add.

Open question 8 gives their cost, their effect and what remains.

### Constant-time verification

`src/tests/ct_timing.rs` is an ignored dudect test on the lane prover's kernels at `κ = 17`, all-zero
against random inputs, in release: the commitment, the encoding, the digits at one lane, the scaled
sums, `dot` and the twisted reads. It fails at `|t| ≥ 4.5`. Its header gives the method and the counts.
CI's `ct-timing` job runs it nightly and by manual dispatch, not on
a push, when the self-hosted runner is busiest. `timing/` holds the probes that locate a gap.

Reading the release assembly for jumps that depend on a secret stays a manual step, on x86_64 and
aarch64.

## Compute backends

`backend` is a versioned public interface (`support/backend/mod.rs`, `SPI_VERSION`) that a GPU crate can
implement. `Cpu` is the reference, and every backend must reproduce its bytes.
`pgl_conformance::all(&dyn Backend)` checks that against the vectors.

- **A session a step.** `Backend::open_lane_step` takes a `LaneJob` and returns `Box<dyn StepKernels>`. Its
  methods are `commit`, `sumcheck`, `claims`, `claims_retaining_column_weights` and `next_witness`,
  with `fresh_witness` and `fresh_encoding` for the compression. `sumcheck` returns a
  `Box<dyn RoundOracle>` with `evals(degree)` and `bind`. The oracle may borrow the session, and it is
  dropped before `claims`.
- **A session a final check.** `Backend::open_lane_decide` returns `Box<dyn DecideKernels>` with `opening`,
  `claims` and `norm_within`.
- **The witness stays on the device.** The run holds it as `Box<dyn ResidentWitness>`. The backend downcasts it to its
  own type and refuses a foreign one (`BackendError::ForeignWitness`). `next_witness(c)` updates it in
  place to `w₀ + c·w₁`. `into_host` ends the run and takes the buffer. `download`, a whole copy, serves
  the conformance tests and the default `read` and `into_host`. The assignment is the one upload a step.
- **The inputs** (`LaneInputs`, `LaneDecideInputs`) give the private cells, the public cells, the layout, the key,
  the accumulator's linear equation (its point, slack and weights) and its claims. `live_elements`
  says where the fresh witness ends. A device counts its own running witness's live part, as the
  CPU does.
- **The host checks everything**: every round's sum, every part's length and the whole finished proof,
  which goes through `verify_lane` like any received proof.
- **The fold's algebra stays in the protocol.** The honest `F` is zero, so no kernel computes it, and
  the verifier's fold is public ring arithmetic.
- **No silent fallback.** A backend that cannot run a job returns `BackendError`. The Metal kernels below follow
  the same rule with `CompressError::Metal`.
- **`SPI_VERSION` is 1.** It has stayed 1 through breaking changes, because no backend outside this
  crate exists yet. Once one does, a breaking change bumps it and the major version.

The Metal kernels do not implement `Backend`. The compression's prover calls `pgl-metal` directly for masked
commitment batches, behind the `metal` feature.

## Size limits, threads and the key

- **The key** is derived from a seed as it is read. `KeySource::Seed` is the only derived form, and explicit
  keys exist only for the vectors. A `SharedCommitmentKey` can hold key words for several provers, and
  the CPU then uses a prepared prefix up to a byte budget and derives the rest.
- **The CPU's memory budget.** `Cpu::with_memory_limit` takes it, 8 GiB by default
  (`Cpu::DEFAULT_MEMORY_LIMIT`). `Cpu` refuses a job above it with `BackendError::TooLarge` before
  allocating. `pgl-conformance/tests/cpu.rs::refuses_sizes_it_cannot_run` checks the refusal.
- **The profile.** `StepShape::new` refuses a `κ` or `b` above `Profile::V1`'s. Before this bound an 85-byte
  key with `κ = 2^32 − 1` made the key's decoder request 1,443,109,011,120 bytes and abort (measured
  2026-10-31). A key with a larger `κ` is a new profile, and raising the bound is part of choosing it.
  `pgl-conformance/tests/wire.rs::a_key_beyond_v1s_kappa_or_b_is_refused` checks it.
- **Threads.** `support::par::split` runs a sum over scoped threads and `par::chunks` writes a table in
  pieces on them, with the `std` feature, on every core by default. Without `std` both run on the
  calling thread. The bytes are the same for any number of threads. `Cpu::with_threads(1)` runs on
  the calling thread. Akita and the direct one-step batch run on the shared pool in `support::par`.
  Each worker has a 64 MiB stack for Akita's NTT loops under fat LTO.
  Compression runs the general path's sum-checks, fold and weights on the caller's rayon pool. A
  proof may start on any thread, a rayon worker included. The threads a proof starts itself use the
  shared pool, because the thread that waits for them can be the last free worker of the global one.
  A rayon worker that waits takes other tasks, and one of them can need the lock the worker holds. So a
  plain thread fills the key's lazy values and holds the GPU when the caller is a rayon worker.
  `pgl-starstream/tests/only_global_worker.rs`, `proofs_that_share_a_fresh_key_finish` and
  `one_rayon_worker_finishes_two_metal_commitments` check these rules.
- **State across calls.** No result depends on state kept between calls. The setup, the package and the
  compression key cache derived public data in `OnceLock`s. The pinned Akita fork reads environment
  variables in the caller's process. The live runner starts each worker and fresh verifier with
  only `LC_ALL=C` and sends benchmark inputs and sample order over standard input.

## What callers see

The crate root's `pub use` lines are the list. Behind them stay hidden the shape algebra, the tags and
the schedules, the codec and the transcript, the sum-check and its tables, the key's derivation, `F'`'s
input slot and its witness program's interpreter, and where the assembly puts a block. A caller never
handles a transcript, a label, a challenge, a proof part, a table or a matrix cell it did not choose to
write.

The design deliberately has:

- no const generics in public types;
- no `Statement` in the public API, since the verifier composes the statement from its own `pp` and
  accumulator;
- no `serde` in `protogalattice`.

Each decision has one owner. The transcript order is in `folding/transcript/schedule.rs`, the claims' order
in `folding/decide.rs::claims`, the readings and the multipliers in `folding/claims/reads.rs`, the parameter
words in `StepShape::param_words`, the Poseidon2 constants in `pgl_hash::poseidon2`, the leakage list in
`Reason` and the byte formats in `support/wire.rs`. The tag, the proof length, the prover and the verifier
are derived from the schedule. One duplicate remains, the vector-to-`Ccs` conversion, once in the crate and
once in `pgl-conformance`, because a dev-dependency cycle forbids sharing it.

## Stability, dependencies and wasm

### Stability

- Most public enums and errors are `#[non_exhaustive]`. `LaneProtocol`, `Span`, `CellRule`,
  `MemoryOperation`, `JointTransition`, and `pgl-starstream`'s `LiveError` and `Coroutine`
  are not. `Profile` is, and is built with `Profile::V1.with_*`.
- A kind byte and a version byte name each wire format (`support/wire.rs`). Version 1 is the default
  lane protocol, and version 2 the [compact one](#compact-lane-packages-dr-035).
- Each decision that can still change (open question 9) lives in one place:
  - DR-008's and DR-026's constants: `pgl-hash/src/poseidon2.rs`;
  - DR-009's circuit: `circuit/apps/poseidon2.rs`;
  - the layout of DR-030 and DR-033: `folding/claims/layout.rs`;
  - DR-027's transcript: `folding/transcript/schedule.rs`;
  - DR-011's key and DR-014's digest of the setup: `support/commitment.rs`;
  - the final proof's layout, a Rust wire format (`SPEC.md` section 4.6): `lifecycle/final_proof.rs`;
  - the canonical bytes, which no accepted record covers: `support/wire.rs`;
  - DR-028's schedules: `compress/akita.rs`, and the key polynomial, the verification key's bytes and
    the seed of its pins: `compress/key.rs`;
  - DR-028's transcript: `compress/transcript.rs`, and the runs' slices of `W` and `V` and the 120-bit
    target: `compress/layout.rs`.

### Dependencies

- The workspace lints forbid `unsafe_code` in every crate of this workspace. It is a local guarantee
  only. Outside the workspace, `timing/` uses `unsafe` for its DIT probes and `arm64/` uses it
  for the [ARM64 sum-check](#arm64-sum-check).
- **The verifier alone** (`--no-default-features`) depends on RustCrypto's `keccak` 0.2.4 for
  Keccak-f[1600], and builds 6 crates outside the workspace.
- **The `prover` feature** adds `subtle`, `zeroize`, `getrandom` for the blinding seed and, on AArch64,
  `aarch64-dit`. It also includes `pgl-arm64` on supported targets. Only the compression prover calls it.
- **One Keccak.** `pgl-hash` writes the sponge once, Lean's `Keccak.shake`, and runs every SHAKE on
  `keccak`'s permutation. That permutation uses the ARMv8 SHA3 instructions or x86_64 AVX2 and
  AVX-512 when the CPU has them, checked at run time, and software elsewhere, wasm32 included. Its
  `parallel` feature permutes several states in one pass. All its backends are data-independent,
  and the prover keeps DIT on around them, so the blinding mask's secret seed may go through them.
- **The `compress` feature** uses upstream Akita at `d50f700` for verification and `nicarq/akita` at `48339f9e` for
  proving. The prover fork batches the recursive openings and uses signed witness digits. Both use
  Jolt's field at `25d87ba`, and Akita runs on `rayon`.
- **The `metal` feature** builds `pgl-metal` with wgpu 30.0.2 on Apple Silicon macOS. A key
  that opens Metal uses it for batched commitments. The prover sends each masked operand and its
  mask to the same local device, subtracts the products on the host, and clears the device buffers
  after each batch. wgpu-hal reports a Metal command buffer that failed as finished. So a tile's kernels
  share one compute pass, whose last dispatch counts the tile, and the host refuses a batch with a missing
  tile or an uncleared count.
- **The test-only dependencies** are `serde_json`, `sha2` and `lzma-rs`. `pgl-starstream` also reads its
  JSON and xz inputs with `serde_json` and `lzma-rs`.
- **Proc macros.** The verifier and the prover build none. The compression builds four,
  `serde_derive`, `thiserror-impl`, `tracing-attributes` and `zeroize_derive`, with `syn` 2 and 3,
  `quote`, `proc-macro2` and `unicode-ident`. Jolt's field also assembles its kernels in a build script,
  through `cc`.
- **`deny.toml` pins every built crate** outside the workspace to its locked version, so a new crate fails
  it. It allows crates.io and three pinned git repositories as sources, and Apache-2.0, MIT and
  BSD-3-Clause as licenses, with exceptions for `unicode-ident`, `foldhash` and `libloading`. It names the
  crates that may have two versions, and why. It fails on a RustSec advisory or a yanked version.
  cargo-deny matches a git source by its URL alone, so the workspace's `Cargo.toml` pins the
  revisions and `Cargo.lock` holds them (`--locked`).
- **CI's `dependencies` job** runs `cargo deny check` (cargo-deny 0.20.2), then `cargo geiger` (0.13.0) as a
  report whose status it ignores.
- **The list is not a limit.** The owner allowed more outside crates on 2026-11-18 ("we definitely can do
  more than 5 outside lib"). `deny.toml` has to list each one.

### WASM threat model

Only the verifier runs on wasm, and only on public data, so `u128` lowering to `__multi3` there is
irrelevant to secrecy. The verifier-only build passes for `wasm32-unknown-unknown` and for
`wasm32v1-none`, which has no `std` at all, and CI checks both. The compression needs std and rayon, so a wasm
build verifies uncompressed final proofs only.

## Tradeoffs accepted

- **A newtype `Rq` for a generic ring.** We accept copying ring parts out of the proof, a few KB a step. In
  exchange `Rq` carries the operators that `Ring` and `Secret` need, and one generic implementation
  serves public values and secrets.
- **Counts checked at run time.** The schedule names its counts from the shape, so the `Hash` and `Check`
  roles check them at run time instead of the compiler. In exchange there is one binary for every
  application, and the tag, the proof length and both sides come from one function.
- **A partly built trace inside the chain.** The phase chain fills a `Default` trace as it goes. In
  exchange there are no `Option` fields anywhere, and only a complete trace leaves the chain.
- **A transactional `&mut LaneRunState`** in place of a pure `(state) → next`. One resident witness buffer
  then suffices. Errors leave the state unchanged.
- **The prover re-runs the whole verifier on every step.** That costs the `Check` walk's permutations, the
  decode and the final check. In exchange the prover's next state is the verifier's output by
  construction.
- **A boundary only a test enforces.** `support/backend/cpu.rs` and `metal_probe.rs` sit inside
  `support::backend`, where `expose` is visible, so there `ct_boundary.rs` enforces the boundary and the
  type system does not. Elsewhere, reading a raw word takes a `declassify`, whose call sites the same
  test lists.
- **Zeroization of owned buffers only.** Register and stack temporaries are not covered.
- **The verifier-only build is a feature, not a crate.** Cargo unifies features across a build graph, so a
  dependency that enables `prover` brings prover code into a browser build (open question 7).
- **The sum-check in forms of its own.** The coefficient and position rounds are not one loop over the
  polynomial. Each form needs its own Lean lemma and test. In exchange a step takes fewer products in
  `E`.
- **Stricter than Lean.** We require `ℓ₁ ≥ 1` and `L ≤ 2^16`. No vector uses anything else.
- **The IVC verifier's final check is variable time.** Its witness is the final proof's, which v1
  reveals (DR-002).
- **The key types compile without `prover`.** An IVC key opens the witness, so `CommitKey` and
  `KeySource` are in the verifier-only build.

## Alternatives considered

The workspace came out of three competing sketches in October 2026.
[DESIGN-HISTORY.md](DESIGN-HISTORY.md#synthesis-decision) records their scores, what was taken from
each and what was rejected. These alternatives still explain the design:

- **A step table with a shared walk and `Parts` callbacks.** It is a single source too, but the prover's
  state becomes `Option` fields filled out of order. The phase chain keeps the prover linear and makes
  skipping a phase a type error.
- **The pattern as data, with a cursor that checks each operation at run time.** The order is still
  written by the prover, the verifier and the codec, so drift is found only when a test runs.
- **Compile-time shapes.** They force a compiled shape registry on Starstream, whose batch sizes are
  chosen at run time.
- **Separate prover and verifier crates.** It is a stronger browser boundary, but a module-scoped `expose`
  requires `Secret` to be defined next to the backend. A split would push `Secret` into a shared
  lower crate, where cross-crate visibility cannot restrict `expose`.
- **Stateless per-kernel calls.** A simpler interface, but a GPU would upload the witness again for every
  kernel.
- **A library field in place of ours.** On 2026-10-27, over Goldilocks, the owner kept our field after a
  comparison with Plonky3's. Its products branch on values, which brings back a secret-dependent jump
  (the measurements are in [DESIGN-HISTORY.md](DESIGN-HISTORY.md#alternatives-considered)).

## Extraction readiness

DR-002 keeps verifying the Rust verifier in Lean as an option, with a Rust-to-Lean translator such as
Aeneas. This repository holds no extraction. The prover is out of scope, because trait objects are what an extractor
handles worst. If extraction starts, its roots are `Fq`'s word arithmetic, `Rq::mul_acc`, `poseidon2::permute`,
`Duplex` and `verify_lane`. [DESIGN-HISTORY.md](DESIGN-HISTORY.md#extraction-readiness) lists the
constructs on that path which the extractors could not translate as of 2026-10-23.

## Open questions and risks

The numbers are stable, because the code and other documents cite them. A settled question keeps its
number and its answer. [DESIGN-HISTORY.md](DESIGN-HISTORY.md#open-questions-and-risks) has the full text
and every measurement behind them.

1. **Parameter words `n` and `d`.** Settled by DR-015, section 4: `n = 2s` counts the matrices' claim
   rows, 8 at v1's four matrices, and `d = 1` is their degree, as `StepShape::param_words` computes them.
2. **A record for the canonical bytes.** Should one pin `support/wire.rs`'s formats (header, field order,
   versioning), the final proof's layout and the framing around the IVC key, before Starstream
   persists any of them? DR-017, proposed, sets out earlier formats and the choices the owner has to
   make. It does not cover the kinds v1 writes today, 11 to 17, or version 2.
3. **The field.** Settled by DR-022, which moved v1 from Goldilocks to `2^64 − 59`, and by the
   [front end](#the-starstream-front-end-without-the-old-nightstream-crates), which builds Starstream's
   rows over the same field.
4. **Column 0.** `Ccs::from_r1cs` requires column 0 to be the constant 1, as Lean does. A caller with its own
   matrices has to put it there. Starstream's rows come through the converter and `JointBlock`,
   which place their own columns.
5. **Privacy.** v1 is not zero-knowledge (DR-002). The readings `v_k` and the stacked claims are linear
   functions of the witnesses, the round messages are functions of them, and the final proof reveals
   `U_{n+1}`'s witness. The compressed final proof makes no zero-knowledge claim either (DR-040).
   Constant-time code stops side channels, but not this leakage through the proof itself. Is that
   acceptable for Starstream's private-data claims at v1?
6. **Full size.** The question was whether a witness of `2^23` ring elements is a CPU target. v1 has one size,
   `2^19` (DR-033, item 5), so nothing depends on it now. The history has the time and memory figures
   from `2^18` to `2^23`, the refresh's, and the reasons for each change to the step's kernels. The
   [live guide](pgl-starstream/live/README.md) has the figures of the live adapter.
7. **Feature unification.** Should CI also run `cargo tree -e features` for the browser target, to catch
   a crate that turns `prover` on? It does not today.
8. **Constant time after compilation.** The kernels are branchless in the source. What the compiler and the CPU
   make of them needs evidence.
   - **The field's selections.** On x86_64 LLVM turned the field's mask selects into data-dependent jumps
     in October 2026. Two changes removed them. `Rq::mul_acc` sums each slot's exact products and
     reduces once. The field's conditional selections use `core::hint::select_unpredictable`, which
     replaced `black_box`. Rust documents it as best effort, so a compiler update can bring the jumps
     back.
   - **The last reading.** On `rustc 1.99.1`, `objdump -d` shows 0 data-dependent branches on
     `x86_64-unknown-linux-gnu` in the field, the ring and nine prover kernels: `commit_blinded`,
     `lane::encode`, `Secret::lane_digits`, `Secret::<Scaled>`, `Secret::dot`, `lane::twisted_reads`,
     `next_witness`, `DirectFresh` and `range_bound`. On `aarch64-unknown-linux-gnu` it shows 0 in the
     field's reductions, `prepare_half` and `Toom8Products::value`. The other kernels were not read. The
     workspace's release profile turns on fat LTO, which inlines the field's operations into the kernels.
     A crate that depends on these crates builds them under its own profile.
   - **The dudect test.** In a 10,000-round run every kernel passed on x86_64 (max `|t|` 3.285). On an
     Apple M4 Pro under DIT, `Secret::<Scaled>::add` fails (`t = 5.256`, and 5.956 on `main` before the
     change), and the others pass. No full run on a quiet machine has been verified since the test times
     the lane kernels.
   - **DIT, decided 2026-11-01.** The step prover and the prover's final check run under `with_dit`. It cost
     4.8% of a proving step (measured then). Inputs that are almost all zero, a real one-hot assignment
     among them, take a different time from random ones without it. DIT shrinks the gap but
     does not remove it reliably. The mechanism is not known.
   - **Blinding, decided 2026-11-01.** The step's commitment and the final check's opening go through
     `commit_blinded`. Compression's batched commitments apply the same mask in `Cpu::commit_batch`.
     Akita's commitments are not blinded. Blinding cost 12.6% of a proving run (measured then), and the
     commitment's max `|t|` fell from between 17.9 and 34.6
     to between 1.3 and 5.8.
   - **Open.** Should the dudect test get a quiet machine of its own, and one on x86_64? Should CI list
     every jump of the release assembly on each push?
9. **Decisions that can still change.** Each lives in one file, listed under [Stability](#stability). The
   records say why each is not settled:
   - DR-008's constants: a cryptanalyst's view of the round margin is open (DR-008, Open).
   - DR-009 is Proposed.
   - DR-010's layout: DR-030 and DR-033 replaced it, and both are accepted.
   - DR-011: how a deployment chooses the seed is open (DR-011, Open).
   - DR-014: the framing of the verifier key and the decider key is open (DR-014, Open; question 2).
   - DR-027 is Proposed, though v1 implements it. It supersedes DR-020, so v1 has no refresh, and v1's
     largest Module-SIS bound is the chain's 16,777,216. `paper/checks/v1_security.py` checks `κ = 17`
     against that bound.
10. **The builder's unsatisfied row.** `execute` reveals one bit, not which row failed. Naming the first
    failing row would help a circuit author debug an assertion, at the cost of a row index revealed
    on failure. Should it?
11. **A linear gate.** The builder has no `affine(e) -> Var` (SuperNeo's `affine`). Linear values stay
    forms, which can grow. Golden's S-box inputs reach 39 cells (measured on `circuit.json`). Does
    Starstream need a column for a linear value?

## Lean implementations and their Rust counterparts

| Lean (`formal/ProtogaLattice/…`) | Definitions | Rust home (`crates/…`) |
|---|---|---|
| `Foundations/Ring/Rq/Native.lean` | `mulWide`, `mulmod`, `addmod`, `submod`, `negaCoeffW` | `pgl-arith/src/fq.rs` (`mul_words`, `add_words`, `sub_words`, branchless) |
| `Foundations/Ring/Rq/Crt.lean` | `halveN`, `convN`, `foldBack`, `crtJoin`, `karaPart`, `karaLeaf`, `karaJoin`, `karaUp`, `crtR`, `crtHalf`, `crtHalfOverR`, `leafWords`, `convNat`; the slots' `lazyStep` (`Proofs/Folding/Merged/Computation/RangeBound.lean`) | `pgl-arith/src/rq.rs` (`Rq::pieces`, `Pieces`, `parts`, `Products::{add, value}`, `join`, `R`, `HALF`, `HALF_OVER_R`; `Rq::mul_acc` is one pair), `protogalattice/src/support/backend/cpu.rs::commit_blinded`, `support/commitment.rs::commit` |
| `Foundations/Ring/Rq/Basic.lean` | `RqC` ops, `centre`, `ofInt`, `infNorm`, `oneNorm`, `isChallenge` | `pgl-arith/src/{fq,rq}.rs`; secret forms `Secret<Rq>::inf_norm_le`, `ct_eq` (`protogalattice/src/support/backend/secret.rs`) |
| `Foundations/Ring/Rq/Digits.lean` | `balDigits 3 1` (DR-010's encoding) | `Secret<Fq>::lane_digits`, a column's digits on its lanes |
| `Foundations/Ring/Rq/Basic.lean`, `Foundations/Ring/Rq/Ajtai.lean` | `commit`, `ofRowMajor` | `protogalattice/src/support/commitment.rs::commit`, `KeySource::Explicit` |
| `Foundations/Ring/Rq/Setup.lean` | `setupId`, `keyInput`, `keyStream`, `keyElement`, `deriveKey`, `seedWords`, `ppPattern`, `ppDigest` | `support/commitment.rs` (`SETUP_ID`, `key_elements` and `key_element`, which squeeze `keyStream`'s words with `shake128` into `u64`, `KeySource::Seed`, `setup_words`, `pp_schedule` with `pp/layout`, `pp_tag`, `pp_digest`, `PpDigest::derive_lane` on a layout); `ccsWords` (ending with `w` when `w > 0`) → `circuit/ccs/mod.rs::Ccs::words` |
| `Implementation/Transcript/Encoding/Bytes.lean` | `wordBytes`, `decodeCoeff`, `encode`/`decode`, `encodeVec`/`decodeVec`, `challengeOfDraw` | `pgl-arith/src/codec.rs`; `challengeOfDraw` → `rq.rs::Challenge::from_draw` |
| `Foundations/Field/Fq2/Basic.lean`, `Foundations/Field/Fq2/Field.lean` | `Fq2` ops, `ofBase`, `conj` | `pgl-arith/src/e.rs` (`E::conj`) |
| `Foundations/Polynomials/Computation/UPoly.lean` | `UPoly`, `eval` | `support/sumcheck.rs`: a round polynomial is a `Vec<E>`, constant first (`eval`) |
| `Implementation/Transcript/Hash/Keccak.lean` | `shake128`, `shake256`, `Keccak.shake`; `keccakF` | `pgl-hash/src/shake.rs` (`shake128` on `N` inputs at once, into bytes or little-endian words (`Output`), `shake256`, the sponge `Shake`, checked on `tests/Exec/ExecHash.lean`'s known answers by `pgl-hash/tests/shake.rs`); `keccakF` → RustCrypto `keccak`'s Keccak-f[1600], which no Lean theorem relates to `keccakF` |
| `Implementation/Transcript/Hash/Poseidon2.lean` | `permute`, `external`, `internal`, `v1RoundConstants`, `v1Diagonal`, `grainConstants` | `pgl-hash/src/poseidon2.rs` (`permute`, `permute_with` over any `Lane` with its S-box supplied, as `externalG`/`internalG` over a scalar action; constants once); `grainConstants` → none in Rust, `paper/checks/poseidon2_params.py` regenerates the constants |
| `Spec/Transcript/FiatShamir/Transcript.lean` | `Op`, `frame`, `frames`, `kindC/E/F`, `sampleE`, `sampleChallenge` | `pgl-hash/src/pattern.rs`, `sample.rs` (`Sample` for `E`, `Challenge`, `Fq`) |
| `Spec/Transcript/Duplex/Model.lean`, `Implementation/Transcript/FiatShamir/Duplex.lean` | `absorb`, `squeeze` (the first); `init`, `tag`, `hash`, `oracle`, `run` | `pgl-hash/src/duplex.rs`, `pattern.rs::tag`; `oracle`/`run` → `role.rs` (`Hash`, `Check`: one running sponge, `sSqueeze_track`) |
| `Implementation/Folding/Stack/Computation/Step.lean`: the order | `stackStepPattern`, `encodeStackProof`/`decodeStackProof`, `stackProofLen`, `StackChallenges`, `StackProof`; `scRounds(S)` (`Implementation/Transcript/FiatShamir/Rounds.lean`), `mergedKh` (`Implementation/Transcript/FiatShamir/StepParts.lean`) | `protogalattice/src/folding/transcript/schedule.rs` (the phase chain after `folding/transcript/rounds.rs`'s statement and rounds, `replay`, `replay_proof`, `StackTags`, `StackTrace`, `record_step`) under `pgl-hash/src/role.rs` (`Record`: pattern and tape length; `Hash`: the tape is the proof; `Check`: reads it), at `kl = kh` (`StepShape::kh`) |
| `Implementation/Folding/Merged/Computation/Verifier.lean`, `Implementation/Transcript/FiatShamir/Rounds.lean`, `Implementation/Transcript/FiatShamir/StepParts.lean`: rounds | `roundPoly`, `roundClaim`, `compress`, `scRoundsProve` | `support/sumcheck.rs` (`round_poly`, `compress`, `replay` from the claimed sum, `ProverRounds` with a degree per round and the host round-sum check) |
| `Implementation/Folding/Lane/Computation/Step.lean`, `Implementation/Transcript/FiatShamir/StepParts.lean`: step | `LaneStatement` (with `state`), `RejectReason` | `LaneStatement` → `folding/transcript/rounds.rs::StatementInput`; `RejectReason` → `folding/transcript/bundle.rs::Reject`; `pgl/state` → `folding/transcript/rounds.rs::statement` |
| `Implementation/Folding/Stack/Computation/Reads.lean`: the readings | `readCfC`, `stackCfC`, `stackClaimC` | `folding/claims/reads.rs` (`Readings::read_secret` and, in the tests, `Readings::read` for `readCfC`, `Readings::multipliers` for `stackCfC`, `stack` for `stackClaimC`) |
| `Implementation/Folding/Stack/Computation/Twist.lean` | `negaTwRC`, `twRC`, `mulCoordC`, `ctRC` | `folding/claims/twist.rs` (`twist`, `Multiplier::{of, act, coeff}`) |
| `Implementation/Folding/Stack/Computation/Acc.lean`, `Implementation/Folding/Merged/Computation/Verifier.lean`: the accumulator | `mulCoordCoeffC`, `vAccLC`, `eqLoEltC`, `eTildeC` | `folding/claims/twist.rs::Multiplier::coeff` for `mulCoordCoeffC`, read by `folding/claims/reads.rs::linear`; `folding/claims/reads.rs::v_acc`; `folding/claims/merged.rs` (`eq_lo_elements`, `e_tilde`); `ctAtC` → `folding::claims::range::derived_claim` with a zero second part |
| `Implementation/Folding/Merged/Computation/Prover.lean` | `kVecP` | `folding/claims/merged.rs::prover::k_table`, which `folding/sumcheck/tables/mod.rs` reads; DR-030's tables are `laneTabs` (below) |
| `Implementation/Folding/Merged/Computation/Columns.lean` | `colWeightC`, `toZ_foldr_col` | `circuit/ccs/mod.rs::Columns`, the private cells by column, built with the setup (`LaneSetup::columns`), which `folding/decide.rs::claims` and `folding/claims/prover.rs::secret_claims` read |
| `Implementation/Folding/Merged/Computation/CoeffRounds.lean` | `accClaimsC`, `accClaimsC_fold` | the run's carried claims at the accumulator's point, `LaneInputs::claims`, which `folding/sumcheck/tables/coefficients.rs` reads with `folding::claims::merged::prover::entry`; `accClaimsC_fold` → `folding/prove.rs::prove_step`'s `x₀ + c·x₁` |
| `Implementation/Folding/Merged/Computation/RoundZero.lean` | `ncInt`, `ofInt_centre`, `coord_roundZero`, `ofInt_split` | `support/backend/secret.rs::Secret::range_round0` (round 0's range term on `w₁`'s digits in `i64` and `i128`, one reduction a coordinate), called by `folding/claims/merged.rs::prover::range_front` with `eq(·, α_lo)`'s lines, centred, from `folding/sumcheck/tables/coefficients.rs`'s coefficient rounds |
| `Proofs/Folding/Merged/Computation/RangeBound.lean` | `coord_entry_int`, `nc_square`, `coord_sum_mul_words`, `lazyStep`, `lazyStep_wrap`, `lazy_sum`, `two_pow_128_v1`, `lazy_residue`, `sum_add_mul_factor` | `support/backend/secret.rs::Secret::range_bound` (rounds 1 to 5's range term: the entries in `i128`, `NC` through a square, the products with the lines in 128 bits and a wrap count, one reduction a coordinate through `reduce_i128`, which `range_round0` shares), called by `folding/claims/merged.rs::prover::range_front` with `eq(ρ, ·)` centred and the lines' words, from `folding/sumcheck/tables/coefficients.rs`'s coefficient rounds |
| `Implementation/Folding/Merged/Computation/PositionRound.lean` | `lineStep`, `lineStep_eq`, `powSq`, `powSq_foldl`, `powSq_eq`, `foldl_mul_eq_prod_powSq`, `sum_mul_lines`, `sum_position_factor` | `folding/claims/merged.rs::prover::position_evals` (each line stepped by its slope; claim `i`'s term from three sums a pair; `eq_lo`, `K_i` and `γ²` applied once a round), which `folding/sumcheck/tables/positions.rs`'s position rounds call; `powSq` → `pow`, `foldl_mul_eq_prod_powSq` → `Power` and `f_at` |
| `Implementation/Folding/Merged/Computation/BindLinear.lean` | `entryC`, `ofBase_mul` | `entryC` → `folding/claims/merged.rs::prover::entry`; `ofBase_mul` → `Secret<E>::scale` and `E::scale` |
| `Implementation/Folding/Merged/Computation/NextWitness.lean` | `negaConv`, `negaRows`, `rowAt`, `coeff_mul_negaConv`, `negaConv_eq_rows`, `abs_sum_rows_le`, `mul_rows_v1` | `support/backend/secret.rs::Secret::mul_challenge` (the next witness's `c · d` on a digit element in `i16`, one reduction a coefficient); `negaRows` → `ChallengeRows`; called by `support/backend/cpu.rs::CpuLane::next_witness` |
| `Foundations/Sumcheck/Computation/SumCheck.lean`, `Foundations/Sumcheck/Computation/SumCheckTab.lean`, `Proofs/Folding/Range/NC.lean` | `binEquiv`, `eqVec`, `foldVec`, `eqVal`, `roundChecksC`, `TExpr.prover` | `support/sumcheck.rs` (`eq_table`, `cubeGet_eqVec`'s product from the two halves' tables, over the threads; generic `fold_table`, `eq_val`, `eval`); `TExpr.prover` on `laneTExpr` → `folding/sumcheck/tables/mod.rs::LaneTables::{evals, bind}`; `roundChecksC`, Π_NC alone's uncompressed rounds (`Implementation/Folding/Range/Computation/NC.lean`), has none, since v1 sends compressed rounds |
| `Foundations/Polynomials/Computation/Tabulate.lean` | `withTab*` | none needed (Rust is strict) |
| `Implementation/Folding/Range/Computation/NC.lean`, `Implementation/Folding/Range/Computation/Rq.lean` | `ncTheta`, `cfTabVec`, `derivedClaim`, `scale` | `folding/claims/range.rs` (`range_poly`, `derived_claim`); `cfTabVec` → `folding::claims::merged::prover::entry`, read from the ring elements; `Rq::scale` |
| `Implementation/CCS/Computation/Field.lean` | `FqCell`, `FqCCS` (with `w`), `degree`, `thetaC`, `isPub`, `pubOf`, `privCCS` | `circuit/ccs/mod.rs` (`Cell`, `Term`, `Ccs`, `CcsSummary::new`, `Ccs::from_r1cs`, `is_public`, `Ccs::into_parts` for `privCCS`); `thetaC` → `Rq::theta`; `pubOf` → `support::prover::padded`; DR-030's encoding is `encodeLaneC` (below) |
| `Implementation/CCS/Computation/Prover.lean` | `mulVecVec`, `combineC`, `claimValC`, `pubValC` | `mulVecVec` → `folding/sumcheck/tables/mod.rs`, a row at a time from `Rows`, the prover's setup's; `circuit/ccs/mod.rs` (`combine`, `public_term`); `claimValC` → `Rq::theta_pair` |
| `Implementation/CCS/Computation/Poseidon2.lean` | `Form`, `symRun`, `formCells`, `formRows`, `lhsForms`, `circuit`, `honest` | `circuit/ccs/builder.rs` (`Affine` for `Form`; `StepBuilder<Pow7>`'s rows for `formRows`/`lhsForms`; `StepCircuit::execute` for `honest`); `circuit/apps/poseidon2.rs::circuit` (`symRun`: `permute_with` on `Affine` with `pow7` as its S-box: the input state at 1–16, the output state at 17–32, the S-boxes from 33) |
| `Implementation/CCS/Computation/Field.lean` | `satC`, `rowValC` | `circuit/ccs/builder.rs` (`StepCircuit::execute`'s row check, `circuit::ccs::combine` on `Secret<Fq>`) |
| `Proofs/Folding/Merged/Fold.lean`, `Implementation/Folding/SlackFold/Computation/Basic.lean` | `pointFoldInput`, `sigmaVec`, `execVerifier` at `d = 1` and `t = 1`, `pow` | `folding/verify.rs::fold`; `pow` → `folding/claims/merged.rs` (`row_powers`, `weighted_sum`) |
| `Implementation/Folding/Lane/Computation/Decide.lean` | `laneRowsC` | `folding/decide.rs::equation_of`, which the final check and the compression's `ClaimCheck` run at their multipliers |
| `Implementation/IVC/Verifier/Key/DeciderKey.lean` | `DeciderKey`, `DeciderKey.{pp, key}` | a seeded `LaneSetup` (`folding/setup.rs`), held by `LaneIvcKey` |
| `Spec/Parameters/Profile.lean` | `stackReads`, `stackLam`, `stackT` | `folding/transcript/schedule.rs` (`reading_count`, `ell2`, `T`) |
| `Spec/Parameters/V1.lean` | `words`, the 12 parameter words | `StepShape::param_words` (one derived function) |
| `Implementation/Circuits/Rows/Basic.lean`, `Implementation/Export/Circuits/LanePackageVectors.lean` | `Recipe`, `Recipe.values`, `fill`, the package's files | `circuit/fprime/package/mod.rs` (`Package::from_bytes`, which checks the batches once, its profile v1's; `Package::assignment`, which runs them and checks every row); `ccsWords` read back → `circuit/ccs/mod.rs::Ccs::from_bytes`, with the rows and the columns apart |
| `Spec/IVC/Scheme/StackV1.lean` | `StackIVC.IVCReject` | `lifecycle/final_proof.rs::IvcReject`, which `LaneIVC.verify` returns |
| `Implementation/Circuits/Assembly/Block.lean`, `Proofs/Circuits/Assembly/ChainApp.lean` | `assemble`, `blockColumn`, `chainApp` | `circuit/fprime/assembly.rs` (`Interface::place`, `LaneAssembly::{new, to_ccs}`); `circuit/apps/chain.rs` (the reference block, built with `StepBuilder`) |
| `Implementation/Folding/Lane/Computation/Compress.lean` | `params`, `keyOf`, `colWeight`, `laneForm`, `honestValues`, `namedClaims`, `namedMult`, `ClaimCheck`, `laneScale` | `compress/` (units C7b and H6d): `Run` and `layout` for `params`, `weights::table` and `matrix_part` for `laneForm` and `colWeight`, `claim::named` for `honestValues`, `claim::check` for `namedClaims`, `namedMult` and `ClaimCheck`, `Run::scale` for `laneScale`, `key::fold` for `folded` on `keyOf` |
| `Implementation/Folding/Lane/Computation/CompressError.lean` | `error_params`, `error_le_v1`, `v1_error_128`, `error_gt_v1` | `compress/layout.rs` (`error_bits`, `TARGET_BITS`, which `compress::layout` checks) |
| `Implementation/Folding/Lane/Computation/Fresh.lean` | `freshGame`, `freshTables`, `freshComb`, `FreshCheck` | `folding/prove.rs` (`LaneFresh`, the step's kernels from `u_⊥`, its rounds as `ProverRounds::coefficients`); `compress/claim.rs` (`fresh_value` for `FreshCheck`); `compress/verifier.rs` (each fresh sum-check from `0`); `compress/layout.rs` (`fresh_bits`) |
| `Implementation/IVC/Verifier/Final.lean` | `RunProof`, `RunProof.Pre`, `claimList`, `Checks`, `CompressSetup.game` | `lifecycle/compressed/` (`RunPart`, whose decoding gives `Pre`, `RunStatement`, `CompressedFinalProof`, `compress_lane_ivc`, `verify_lane_ivc_compressed` in the game's order, `CompressedReject`); `compress::claims` for `claimList`; `compress/verifier.rs` for `Checks` |
| `Proofs/Compression/Verifier/*.lean`, `Proofs/Compression/Algebra/*.lean` | `Params`, `Statement`, `Challenges`, `claimWeights`, `claimedSum`, `Accepts`, `game`, `laneForm`, `uses`, `closedPart`, `keyPart`, `weightTable`, `weightAt`, `rowPoint`, `rowScale` | `compress/` as SuperNeo's `ns-compress` ports them: `weights.rs`, `key.rs`, `sumcheck.rs`, `ring.rs`, `prover.rs`, `verifier.rs` (`checks` for `Accepts`), `transcript.rs` for `game`'s order |
| `Implementation/Export/*.lean` | the emitters | not ported: `pgl-testvec` reads their output |
| `Implementation/Folding/Lane/Computation/Layout.lean` | `LaneLayoutC`, `decodeLaneC`, `colDigC`, `colDigC_eq`, `encodeLaneC`, `Span`, `spanLayoutC`, `spanPlace`, `spanWords`, `FqCCS.padRows` | `folding/claims/layout.rs` (`Layout`, `LayoutError`, `Layout::decode`; `Span` → `Span`; `spanLayoutC` → `Layout::from_spans`; `spanWords` → `Layout::words`; `LaneLayoutC.owner` → `Owners`); `colDigC` → `folding/decide.rs::column_value`; `encodeLaneC` → `folding/claims/prover.rs::encode` on `Secret<Fq>::lane_digits`, Lean's on every column that fits; `FqCCS.padRows` → `CcsSummary::pad_rows` in `LaneSetup::new` |
| `Implementation/Folding/Lane/Computation/Verifier.lean` | `LaneAccC`, `laneCfOfC`, `laneToLinC`, `kCoeffLC`, `twReadC`, `kCoeffLC_eq_twRead`, `laneWt0C`, `laneWtKC`, `laneFinalVC`, `laneHolds` | `folding/accumulator.rs` (`LaneAccInstance`, `LaneGenerators`, `LaneAccInstance::multipliers`); `folding/claims/reads.rs` (`Readings`, `linear`, `weight0`, `weights_k`; `twReadC` → `folding/claims/twist.rs::twist`); `laneFinalVC` and `laneHolds` → `folding/verify.rs::checks`, the public term at `ρ` |
| `Implementation/Folding/Lane/Computation/Step.lean` | `LaneHash`, `LaneStatement`, `laneChallenges`, `laneOut`, `laneFsCheck`, `laneFsVerify`, `laneAccBytes`, `laneAccPattern`, `laneHash` | `folding/verify.rs` (`verify_lane`, `verify_traced`, `output`, `fold`); the transcript → `folding/transcript/schedule.rs::replay_proof`; `folding/accumulator.rs` (`digest_schedule`, `record_acc`); `folding/mod.rs` (`LaneKey`, whose tags are `StackTags::record`) |
| `Implementation/Folding/Lane/Computation/Prover.lean`, `Implementation/Folding/Lane/Computation/Decide.lean` | `laneValC`, `laneRowsC`, `laneDecide`, `laneInitAcc` | `folding/decide.rs` (`claims`, `equation` on `equation_of`, `lane_decide`); `folding/setup.rs` (`LaneSetup`); `LaneAccInstance::zero`; `laneDecide` through a backend → `folding/prove.rs::decide_lane` |
| `Implementation/Folding/Lane/Computation/Prover.lean` | `pubZC`, `laneVPoly`, `laneVK`, `laneVTab`, `laneTabs`, `laneTExpr`, `laneScC`, `laneCfC`, `laneHonestC` | `folding/sumcheck/tables/` (`LaneTables`: the coefficient rounds by ring element, the position rounds on `folding::claims::merged::prover::position_evals`; `laneVTab` summed over `l` as `U_a`); `pubZC` → `folding/claims/prover.rs::pub_z`; `laneVK` and `laneVTab` → `folding/claims/prover.rs::twisted_reads`, `row_reads`; `laneValC` on secret witnesses → `folding/claims/prover.rs::secret_claims`; `laneCfC` → `folding/claims/reads.rs::Readings` at the output's generators, in `folding/prove.rs::prove_on` |
| `Implementation/Folding/Lane/Computation/Step.lean`, `Implementation/Folding/Lane/Computation/Run.lean` | `StackClaimsProverC.toLaneC`, `laneHonestClaimsC`, `laneFsProof`, `laneFsProve`, `LaneRunState`, `laneHonestStep`, `laneInitState` | `folding/prove.rs` (`prove_on`, DR-027's prover body, `prove_lane`, `LaneRunState`); the kernels → `support/backend/cpu.rs` (`CpuLane`, `CpuLaneDecide`) |
| `Implementation/Circuits/Lane/Package.lean` | `pp_laneFprimeIVC`, `laneFprimeAlone`, `v1LaneAlone`, `assembleCells_laneFprimeCCS`, `v1_laneAssembleCells` | `LaneSetup::new` with `KeySpec::Seed` and `PpDigest::derive_lane`, both `support::commitment::pp_digest` at the lane shape on the unpadded CCS (`folding::lane_shape`) with the layout's words; `v1LaneAlone` → `circuit/fprime/package/mod.rs::Package` loaded from `vectors/lane_package/`, whose profile is `Profile::V1`; `assembleCells` with `M = 2^ℓz` → `circuit/fprime/assembly.rs::LaneAssembly::to_ccs`, on `Attached` |
| `Implementation/Circuits/Assembly/Assembly.lean` | `assembleCells` (the CCS's rows and its `M` columns apart), `CellBlock.WellFormed` | `circuit/fprime/assembly.rs` (`Attached::{new, to_ccs, is_split_into}`, `Interface::place`, `broken_rule`), which `LaneAssembly` holds |
| `Implementation/FPrime/CCS.lean`, `Proofs/FPrime/V1.lean` | `laneAccSlot`, `laneInSlot`, `laneInputVals`, `laneZiColumn`, `laneFprimeEnd`, `laneFprimeCCS`, `laneFprimeIVC`, `laneFprimeLayout`, `v1LaneBase`, `laneInSlot_width_v1`, `v1LaneFirstRow`, `v1LaneFirstColumn`, `V1LaneFits`, `spanLayout_laneEncodes` | `circuit/fprime/assembly.rs` (`LaneAssembly::new`: the interface from the package as `Interface::of`, the fit as `V1LaneFits`, v1's layout `Layout::from_spans`); `laneInputVals` → `lifecycle/run.rs::input_slot` with `LaneAccInstance::words`, `laneAccBytes`'s order; `laneInSlot`'s width → `lifecycle/run.rs::slot_width` |
| `Spec/IVC/Scheme/V1.lean`, `Proofs/IVC/Scheme/Complete.lean`, `Proofs/IVC/Scheme/Knowledge.lean` | `LaneIVC`, `LaneIVC.stateElems`, `LaneIVC.stateHash`, `LaneIVC.finalCheck`, `LaneIVC.verify`, `LaneIVC.fold`, `LaneIVC.proveStep`, `LaneIVC.prove`, `verifyAccepts`, `v1Lane_complete`, `v1Lane_knowledgeSound` | `lifecycle/setup.rs` and `lifecycle/final_proof.rs` (`LaneIvcKey`, `LaneLastFold`, `LaneFinalProof`, `verify_lane_ivc`, whose reasons are `IvcReject`, `StackIVC.IVCReject`, `state_hash`, `slot_head`); `lifecycle/run.rs` (`LaneIvc::{start, step, finish}`, `IvcError`, `run_block`, `input_slot`, `Pending`, `slot_width`); `finalCheck`'s `laneDecide` → `folding/decide.rs::lane_decide` |
| `Implementation/Folding/Merged/Computation/Verifier.lean` (`mergedHolds`) | DR-015's step's final check, whose step, refresh and two-slot IVC DR-027's unit F4 deleted from Lean's executable layer | none since F1 and F2 |
| `Implementation/Folding/SlackFold/Computation/CCS.lean`, `Implementation/Folding/SlackFold/Computation/Transcript.lean`, `Foundations/Polynomials/Computation/MPoly.lean`, `Implementation/Folding/Boot/Computation/` | not on the v1 path | none: DR-020 superseded DR-004's boot, and DR-027 dropped the refresh |

## Mapping: vector file to Rust test

Status is measured with `cargo test --offline --workspace` (2026-10-28 for the `rq/` rows; the
lane rows on 2026-11-22, after DR-030's unit H6e, with the ignored IVC tests in release). Every
load first checks the file against `MANIFEST.sha256`. The step's families are read through
`pgl_testvec`'s `LANE_FS`, `LANE_RUN` and `LANE_GOLDEN`, one line each, and its package through
`lane_package_meta`. DR-027's unit F4 deleted DR-015's step's, its refresh's and the two-slot IVC's
families, which no Rust test read since F2, and DR-030's unit H6e the stacked step's, `stack_fs/`,
`stack_run/`, `stack_golden/poseidon2/` and `stack_package/`, with their Rust tests.

| Vector | Cases | Rust test | Status |
|---|---|---|---|
| `lane_fs/tags.json` | 8 | `src/tests/lane.rs::lane_tags_json` (each tag recorded from the schedules at its lane shape, its frames and its op count; at v1, `2^19` and κ = 17, 65 ops, 25 rounds of 8, a proof of 5,952 bytes and a digest of 1,978 elements); `pgl-hash/tests/transcript_vectors.rs::tag_frames_and_value` | passes |
| `lane_fs/transcript.json` | 4 | `src/tests/lane.rs::lane_transcript_json` | passes |
| `lane_fs/step.json` | 10 | `src/tests/lane.rs::lane_step_json_verifies` (Lean's sizes, tags, digest, challenges and outputs, `F_changed` and `Y_coefficient_changed` accepted, each witness decoded through the layout, and the equations at `acc_w` and `acc_w + c w`); `…::lane_step_json_proves_byte_exact` (each case's `w` is `encodeLaneC z`, and its statement, `z`, `acc_w` and `F` give its proof byte for byte on 1 and 3 threads, but for `Y_coefficient_changed`'s one changed byte); `pgl-conformance/tests/cpu.rs::lane_fs_step_json` (each case through `verify_lane` from public data, with Lean's digest, proof length, output index and accumulator) | passes |
| `lane_fs/step_reject.json` | 23 | `src/tests/lane.rs::lane_step_reject_json_rejects_for_the_stated_reason`; `pgl-conformance/tests/cpu.rs::lane_fs_step_reject_json` (each reason through `verify_lane` from public data) | passes |
| `lane_run/run.json`, `lane_golden/poseidon2/run.json` | 3, 1 | `src/tests/lane.rs::lane_run_json` (11 steps proved through `prove_lane` from the starting state, each bundle Lean's byte for byte, verified, the prover's state the verifier's output and its witness `w + c w′`, each fresh witness decoded and committed, the golden run's seeded setup giving its pp, also through `PpDigest::derive_lane`, and the final check through the backend and on the public witness); `…::lane_bytes_round_trip_and_are_exact` (on `lane_run/`); `pgl-conformance/tests/cpu.rs::{lane_run_json, lane_golden_run_json, one_thread}` (every step byte for byte through the public API's `prove_lane`, `verify_lane` under the light client's `LaneKey`, the export, a resumed state and `decide_lane`, on every core and on one thread) | passes |
| `lane_run/decide_reject.json`, `lane_golden/poseidon2/decide_reject.json` | 11, 11 | `src/tests/lane.rs::lane_decide_reject_json` (each clause, on a public witness, and `decide_lane` on a state resumed from the case); `pgl-conformance/tests/cpu.rs::{lane_run_decide_reject_json, lane_golden_decide_reject_json}` | passes |
| `lane_package/fprime_v1.json`, `ccs.bin.xz`, `witness.bin.xz`, `app.bin.xz`, `assignment.bin.xz`, `region.bin.xz` | 1 | `src/tests/lane_ivc.rs::ivc_lane_package_is_leans` (`F'` alone against its metadata at `2^25` rows and `2^17` columns, its CCS read back to its file, the program's assignment of its golden step word for word, every row holding, its profile `Profile::V1`, and `app.bin` the reference block that `circuits::chain` builds, cell for cell); `…::ivc_lane_base_case_is_leans` (the interface derived from the package, v1's reference layout span for span against the metadata's rule, head and spans, the assembly's `ccsWords`, used rows and columns, its words read back, its block cells against `region.bin` cell for cell, `pp` and the key, through the setup and `PpDigest::derive_lane`, `u_⊥`'s digest, `h_in` and `x` from `state_hash`, and the base step's assembled assignment from the seed and `z0` alone, word for word); `…::ivc_lane_mixed_layout_is_leans` (the mixed layout's spans, each own column's lanes cell for cell, its elements, words and `pp`) | passes |
| `rq/ring.json` | 200 | `pgl-arith/tests/rq_vectors.rs::ring_json` | passes |
| `rq/norms.json` | 153 | `…::norms_json` | passes |
| `rq/encode.json` | 63 | `pgl-arith/tests/rq_vectors.rs::encode_json` | passes |
| `rq/encode_vec.json` | 21 | `…::encode_vec_json` | passes |
| `rq/decode_reject.json` | 57 | `…::decode_reject_json` (raw words ≥ q) | passes |
| `rq/challenge.json` | 162 | `…::challenge_json` | passes |
| `rq/ajtai.json` | 20 | `protogalattice/src/tests/ajtai.rs::ajtai_json` (m = 3; `Secret` witness) | passes |
| `golden/poseidon2/circuit.json` | 1 | `src/tests/golden.rs::circuit_json` (the CCS cell for cell through the builder, 10684 words, `execute` on `example_inputs`); `…::setup_json` (`ccs_words`). `lane_golden/poseidon2/` runs on this circuit | passes |
| `golden/poseidon2/setup.json` | 7 | `src/tests/golden.rs::{setup_json, setup_json_pp_digest}` (the key elements, and the pp tag and digest under the parameter words at the golden run's lane shape, which DR-027 and DR-030 keep, with the layout's words `pp_layout`). `lane_golden/poseidon2/` runs on this setup | passes |
| `ivc/ivc_v1.json` | 27 | written by `protogalattice/examples/ivc_vectors.rs` after `verify_lane_ivc` gives every case its reason, with the final proof's length and SHA-256: a run of 64 steps of the reference application on `F'` on the lane cube in one slot, a 65th refused by the prover (`IvcError::Full`), its final proof of 32,103,765 bytes, and the IVC verifier on edits of the proof or of `(n, z_0, z_n)`. The proof itself goes to `ivc/final_v1.bin`, which git ignores. CI regenerates them unchanged, and `vectors/ivc_check.py` checks the proof's length and digest, then checks every case against a second IVC verifier | passes |
| `compressed/compressed_v1.json`, `final_v1.bin` | 51 | written by `protogalattice/examples/compressed_vectors.rs`: the reference run of 64 steps compressed alone before its last fold (`final_v1.bin`, pinned by its length and SHA-256) and 51 edits with their reasons; `src/tests/compress_final.rs::the_compressed_vectors_have_their_reasons` (the verifier on every case of the committed files, each with its reason and the argument's message); `vectors/compressed_check.py` decodes the framing strictly and checks the 30 reasons that need no transcript, treating Akita's commitments and opening as opaque; CI runs the test and the checker, not the writer, whose peak `vectors/README.md` gives | passes |
| (no vector) | none | `src/tests/lane_ivc.rs::{ivc_lane_run_takes_at_most_l_steps, ivc_lane_every_malformed_final_proof_has_its_reason, ivc_lane_start_refuses_a_foreign_setup, an_application_may_ignore_a_state_value, the_lane_final_proof_takes_the_runs_own_witness}` (on a circuit of one row on the lane cube, `2^17` rows and `2^11` columns on `2^11` elements under κ = 2: 64 honest steps verified, the 65th refused with `Full`, one step and no steps; every malformed final proof with its reason in `IVCReject`'s order; a setup under another profile, of `F'` alone, of another circuit or application or on a layout of 40 digits refused, a wider slot, a slot without `z_{i+1}`, and a square CCS refused with `Cube`; an application that ignores `z_3`, whose proof does not verify from another `z_3`; the final proof takes the run's own buffer), `…::{ivc_lane_three_steps_at_v1, ivc_lane_cap_at_v1, ivc_lane_small_application, ivc_start_refuses_another_profile_at_v1, lane_recursive_step_time_at_v1}` (ignored, run in release), `src/tests/lane.rs::layout_and_lane_shape_rules` (`Layout::from_spans` against `Layout::new` on its rule's spans), `src/tests/padding.rs` (an uploaded witness nonzero past the assignment's elements opened and folded, rows past them read by the sum-check, and a final proof one entry longer refused, on the lane cube), `src/tests/assembly.rs` (each assembler rule against `F'` and on small lane circuits), `src/tests/package.rs::{loader_rules, of_nat_follows_lean, cells_read_the_circuits_columns, row_check_reads_only_rows_with_cells, row_check_sums_a_rows_cells_out_of_order}` (a value reading its own batch, a batch that starts elsewhere, a tag, a trace's size, the nesting bound, a cut or non-canonical word, too many columns; Lean's `n / 0` and `n % 0`; a cell past the circuit's columns; a row check at `2^30` rows whose memory follows the cells; a matrix out of row order checked row by row), `protogalattice/tests/ct_boundary.rs` (4 tests), `pgl-conformance/tests/wire.rs` (on the lane bytes), `pgl-conformance/tests/cpu.rs::refuses_sizes_it_cannot_run`, `src/tests/state.rs` (`2w ≥ cols` refused, the summary's public cells, a non-square CCS padded to a square, and golden's step on the lane cube with a changed state), `src/tests/encoding.rs` (a column's digits at 0, ±1, ±(q − 1)/2, every carry `(3^k ± 1)/2` and 1000 spread values, the range and challenge kernels on them, and the row index), `protogalattice/tests/builder.rs` (4 refusal tests: an output that would cancel its column, the output count, wrong lengths, an unsatisfied row), `protogalattice/tests/usage.rs` (compiles; ignored), `src/tests/ct_timing.rs` (ignored) | pass, or ignored as noted |

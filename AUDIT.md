# Audit scope and threat model

The later DR-037 references in this snapshot are reproducible through [DR-056](paper/decisions/DR-056-local-proof-replay.md).

**This document is a dated snapshot. It does not describe the current tree.** It scopes an audit of v1
at DR-030's unit H6e, 2026-11-22. Its line counts are of revision `2161e56` in the former repository,
`dcSpark/ProtogaLattice`, and DR-033's changes of 2026-11-23 were worked in afterwards. This
repository starts at the import `98bcf7b` of 2026-12-06. It does not hold `2161e56` or the other
project revisions that the sections below cite, and their pull request numbers are the former
repository's. After the import, `fcd700b` of 2026-12-10 updated two passages for DR-037, and no
later commit changed the scope. Read each "now", "today", path, count and statement about CI as of
those dates. Sentences that begin "Since the snapshot" were added on 2026-12-21 and state the tree
at `923b4cd`.

Since the snapshot, these parts were added or moved, and the scope below does not cover them:

- `crates/` holds seven crates, with `pgl-metal`, in 168 Rust files of 50,513 lines
  (`git ls-files crates | grep '\.rs$' | xargs cat | wc -l`), and `frontend/` is a second workspace.
- `lane::` and `lane_ivc::` are no longer module paths. The crate root exports the entry points
  (`crates/protogalattice/src/lib.rs`).
- The direct one-step proofs, wire kinds 16 and 17 (DR-034), and the compact lane, version 2 of the
  lane formats (DR-035).
- The whole-run memory check (DR-037), the joint memory circuits (DR-038), the change chain (DR-039),
  the committed boundary (DR-040) and the live Starstream adapter.

For the current tree read [SPEC.md](SPEC.md), [TRUST.md](TRUST.md), [formal/STATUS.md](formal/STATUS.md)
and [crates/DESIGN.md](crates/DESIGN.md).

This document covers ProtogaLattice v1: DR-030's step on the lane cube, DR-027's stacked light step
with its rows on the `2^25` lanes of `2^19` ring elements, with DR-018's IVC in one slot, at most
64 steps a run. It describes the protocol, the Lean development and the Rust at DR-030's unit H6e
of 2026-11-22, which made v1 the lane cube and deleted DR-027's stacked step on the position cube,
its `F'`, its IVC and its compression, with their targets, their vectors and their checkers, in
Lean and in Rust. Before DR-030 the baseline was DR-027's flip of 2026-11-18, units F1 to F3,
which switched Rust's IVC to the stacked one and deleted Rust's refresh and the step before it,
and units F4 and F5, which deleted DR-015's step with 5 claims per instance, DR-020's refresh and
the two-slot IVC, with their specification, their targets, their vectors and their checkers.
Before DR-027 the baseline was `af59fa1`, DR-020's unit 8 of 2026-11-10, with the
refresh and two slots, and unit 9 deleted `crates/protogalattice/src/boot.rs`, which held no code.
Before DR-020 it was `d6e7a7c`, DR-018's Phase 9 of 2026-11-08, whose IVC had one accumulator and
at most 64 steps. Before DR-018 the baselines were `96b57a1` for the protocol and Lean and
`9b3b4cd` for the Rust, and neither had the IVC. `af59fa1` still had what the Rust baseline named: the verifier-key κ and b bounds and updated
`ShapeError` variants from `8e03f64`, and `codec::decode_rq_vec` decoding straight into ring
elements (known issues 1 and 6). This document says what to audit, what an attacker controls,
what v1 claims and on what grounds, and what is known to be missing. The last section lists the
decisions that the owner has to make before an audit starts, including the final freeze point.

DR-022, of 2026-11-13, moves v1 to `q = 2^64 − 59`, the ring `F_q[X]/(X^64 + 1)`, κ = 18,
and challenges in `[−2, 2]^64`. DR-026, of 2026-11-14, takes SuperNeo's Poseidon2 instance,
`x^7` at 8 + 22 rounds, adds the seventh power to the row and lowers v1's largest size to `2^22`.
DR-027, of 2026-11-17, stacks the claims after the sum-check and drops the refresh. DR-028, of
2026-11-18, makes `2^20` v1's one size, so that Akita can compress the final proof. DR-031, of
2026-11-20, lowers κ from 18 to 16. DR-030, accepted on 2026-11-21, puts the CCS's rows on the
lanes, one row a coefficient of the witness, reads the claims through `ct`, and makes `2^21` v1's
one size and κ = 17. DR-033, accepted on 2026-11-23, makes `2^19` v1's one size, SuperNeo's
compression key, at κ = 17 (item 5). The protocol, the Lean development, the vectors, the Rust and this
document's computed numbers are DR-030's, on DR-026's parameters at κ = 17. Each Rust time and
memory figure below names the commit or the tree it was measured on. The lane IVC's figures are
from DR-030's units H6c and H6d, measured on 2026-11-22 (`crates/DESIGN-HISTORY.md`). The stacked IVC's
are DR-027's unit A7's, measured at `c061bb5`, and the flip's, measured on the flip's tree, both on 2026-11-18.
The others are of the two-slot IVC at `fe93152` (DR-026), which the flip deleted. No figure below
measures the lane IVC's verifier's memory alone. A figure marked "before DR-022" was measured on
the Goldilocks profile.

## What to audit

| Part | Code and build | Entry points |
|---|---|---|
| Verifier | `crates/protogalattice` built with `--no-default-features`, `crates/pgl-arith`, `crates/pgl-hash`, and `keccak` with the crates it pulls in (`cfg-if`, `hybrid-array`, `typenum`, and `cpufeatures` and `libc` on aarch64; `cargo tree -p protogalattice --no-default-features -e normal,build`). `pgl-hash/src/shake.rs` writes the SHAKE sponge on `keccak`'s permutation | `lane_ivc::verify_lane_ivc`, `LaneFinalProof::from_bytes`, `LaneIvcKey::new`, `Package::from_bytes` (Lean's package for `F'` on the lane cube), `LaneAssembly::new` and `LaneAssembly::to_ccs` (the application attached to `F'` on v1's layout), `StepBuilder` or `LeanBlock::from_bytes` (the verifier's own copy of the application), `lane::verify_lane`, `LaneKey::new`, `LaneKey::from_bytes`, `LaneSetup::new`, `Ccs::new`, `Ccs::from_bytes`, `CcsSummary::new`, `LaneAccumulator::from_bytes`, `Commitment::from_bytes`, `LaneBundle::from_bytes` |
| Prover | The same crates with the `prover` feature, plus the `subtle`, `zeroize` and `getrandom` crates, and `aarch64-dit` on aarch64 | `Package::assignment` (Lean's witness program, which also builds without `prover`), `LaneIvc::start`, `LaneIvc::step`, `LaneIvc::finish`, `StepCircuit::execute`, `lane::prove_lane`, `lane::decide_lane`, `Witness::from_bytes`, the `backend` module |
| Compression (DR-028) | The `compress` feature, on by default, with `crates/protogalattice/src/compress/`, `crates/protogalattice/src/lifecycle/compressed/`, the worker threads in `crates/protogalattice/src/support/par/workers.rs`, the pinned schedules and verification keys in `crates/protogalattice/artifacts/`, and Akita's and Jolt's crates at the revisions in the workspace's `Cargo.toml`, with the crates `deny.toml` lists | `verify_lane_ivc_compressed`, `CompressedFinalProof::from_bytes`, `compress_lane_ivc`, `compress::key::VerificationKey::from_bytes`, which accepts the pinned bytes alone, `compress::key::ProverKey::new`, `compress::akita::Schedules::catalog` |
| Lean statements | The targets in `formal/tests/`, which `formal/STATUS.md` lists with their axioms and fingerprints | The kernel checks every proof. A person has to check that each statement says what it claims to say (`TRUST.md` section 3). |
| Numbers outside Lean | `paper/checks/msis_cost.py`, `paper/checks/v1_security.py`, `paper/checks/poseidon2_params.py` | `TRUST.md` section 5 |

`fuzz/` is a libFuzzer harness with one target for each decoder in the verifier's row
(`fuzz/README.md`). `crates/protogalattice/src/tests/ct_timing.rs` is a dudect timing test of the
lane prover's kernels that read secret words, the commitment and the encoding among them, and
`timing/` holds the probes that located the finding of its earlier form (known issue 4).

The Rust in `crates/` is 22,113 lines in 105 files across six crates. The product crates' sources
are 1,013 lines in `pgl-arith`, 776 in `pgl-hash` and 16,190 in `protogalattice`, of which 4,578
are unit tests under `crates/protogalattice/src/tests/`. The Rust in `fuzz/` adds 456 lines and
`timing/` 513 (measured as `wc -l` counts of the tracked files on 2026-11-22, at `2161e56`).

These parts are out of scope:

- `crates/pgl-testvec` and `crates/pgl-conformance`, which only tests use (`publish = false`).
- `crates/pgl-starstream`, DR-030's converter of Starstream's segments (units H7b1 and H7b2). It
  joins a segment's rows to Lean's whole-run step block (`JoinedBlock::new`, Lean's
  `RunBlock.joinCells`) and attaches the joined block with `LaneAssembly::new` on its spans, which
  `V1LaneRunMemoryJoined` covers. No theorem states that its rewritten rows mean SuperNeo's
  (`98bcf7b:crates/DESIGN.md`), and the joined Small block is at `ℓz = 22`, where `F'` alone is the package
  widened (`v1LaneAlone_eq_padCols`).
- The paper's protocol as printed. v1 differs from it in the places that `SPEC.md` section 7
  lists, and `paper/errata.md` records 18 errata.
- The paper's boot and DR-004's repair of it, which DR-020's refresh superseded. Their Lean
  results stay at the boot's profile `Params.v1Boot`, and v1 does not use them.
- DR-015's step and DR-020's refresh, which DR-027 replaced and dropped. Units F4 and F5 deleted
  them on 2026-11-18, so no code or theorem of either is left to audit. DR-015's front end, its
  accumulator with a carried point and its fold at degree `1` stay, and they are in scope as parts
  of v1's step.
- DR-027's stacked step on the position cube, which DR-030 replaced. Unit H6e deleted it, its
  `F'`, its IVC and its compression on 2026-11-22. Its stacked claims, transcript and fold stay,
  and they are in scope as parts of v1's step.
- Zero knowledge, which v1 does not provide (DR-002).
- Side channels in the verifier, which handles public data only (`crates/DESIGN.md`, "WASM threat
  model").

## Threat model

### Who holds what

- **The prover** holds the witnesses. The verifier does not trust it. The prover chooses every
  byte of the final proof: the running instance `U_n`, the accumulator that the last fold starts
  from, the last step's input state, the last step's bundle (its output state, the fresh
  commitment and the step's proof), and the witness of the last fold's output.
- **The verifier** calls `verify_lane_ivc(key, n, z0, zn, proof)`. The caller supplies and trusts
  the key, the step count `n`, the initial state `z0` and the expected final state `zn`. A run has
  at most 64 steps: for `n > 64` the last fold's index is 64 or more, and the step verifier rejects
  it (`SPEC.md`, Algorithm 5).
- **The setup.** `LaneIvcKey::new(assembly, seed)` builds the key from an assembly, Lean's
  package for `F'` on the lane cube (`vectors/lane_package/`) with the application's block
  attached in Rust on v1's layout (`LaneAssembly::new`), and derives the commitment key from a
  32-byte seed with SHAKE128 (DR-011). The package, the application and the seed are trusted
  inputs. The profile is not an input. The key takes the package's, v1's for every package Lean
  emits (`Package::profile`), and `LaneIvc::start` refuses a setup under another
  (`IvcError::Profile`) or on another CCS (`IvcError::ForeignSetup`). The prover sends no part of
  the key. The verifier builds the assembly itself, from Lean's package and its own copy of the
  application (DR-018, the owner's decision 5). `lane_ivc::verify_lane_ivc` and `LaneFinalProof::from_bytes`
  take no other key type, and `LaneIvcKey::new` takes only an assembly, `F'` with a block, so the
  verifier has no key on `F'` alone, whose `z_{i+1}` is free. The assembly takes one span an own
  column (`Span`), and the layout's words enter `pgl/pp`, so the key fixes the layout
  (`crates/DESIGN-HISTORY.md`, DR-030's unit H7b2). How a deployment chooses the seed is open (DR-011,
  Open).
- **A light client** can check single bundles with `lane::verify_lane` and a lane step key (`lane::LaneKey`).
  It trusts its key's public cells and `pgl/pp` (DR-014, Open). Step verification alone gives no
  knowledge guarantee. That needs the final check, which opens the witness. The IVC prover
  publishes no bundle per step, only the final proof (`LaneIvc::step` returns no bundle, read).

The claims below hold only for v1's profile (κ = 17, b = 2, at most 64 folds per accumulator, so
at most 64 steps a run) and for CCS shapes on the lane cube with `ℓ₁ ≤ 19`, at most 4 matrices
and at most 255 units (`V1LaneBindShape`). v1's one size is `2^19` ring elements, `2^25` lanes,
the owner's acceptance of DR-033 on 2026-11-23 (item 5): the step meets 120 bits at v1's CCS of
degree 7 at `2^19` with 236 units (`V1LaneKnowledgeErrors`, `V1LaneBindShapes`). The IVC's key
and run are under v1's profile, the package's, and take no other. `LaneSetup::new` and
`LaneKey::new` take a profile, and `StepShape::new` refuses a κ or b above v1's but accepts up to
`2^16` folds, more than v1's 64 (`crates/protogalattice/src/circuit/ccs/shape.rs`). A CCS takes up to `2^30`
rows and columns (`ccs::MAX_LOG_SIZE`, `crates/protogalattice/src/circuit/ccs/mod.rs`), and `LaneAssembly::new`
refuses a lane cube above v1's `2^19` ring elements (`AssemblyError::Cube`). The caller who
builds a key has to stay inside the rest of the envelope.

### What the verifier must do with attacker bytes

- Accept a final proof only when `SPEC.md` Algorithm 5 accepts it. Lean proves that its
  executable verifier, which takes the proof's parts, accepts exactly what HyperNova's
  Construction 2 accepts over v1's step (`V1LaneVerifyAccepts`, in `LaneIVCTargets`). The byte decoding and the check
  that `z0` and `zn` have one width are the Rust's alone (`SPEC.md`, Algorithm 5). Lean does not run its verifier on the IVC
  vectors (DR-018, Phase 6). Rust writes `vectors/ivc/`, and `vectors/ivc_check.py`, a second IVC
  verifier in Python, checks them (DR-018, Phase 7c). Rust reproduces Lean's golden assignment of
  `F'`'s base step word for word (`vectors/lane_package/`).
- Accept only under the key of the assembly the verifier built. What Lean proves of it, at v1's
  `2^19`, is the assembly's specification on cells. For every block of cells that meets
  `StepBuilder`'s invariants on a state of 4 and fits, its rows from 93,862 ending within `2^25`
  and its own columns from 97,635 within `2^ℓz` for any `ℓz`, on spans, one an own column, that
  take at most `2^19` elements, the assembly on cells
  (`assembleCells`) of `F'` alone is the decider key's CCS of v1's IVC with the block the cells
  define (`V1LaneAssembly`, from `v1_laneAssembleCells`), and a witness is valid for that IVC
  exactly when the block's cells hold at `(1, z_i, ω)` (`Block.valid_ofCells`). `ccs.bin` holds
  `F'` alone (`xc_alone_v1`), and the IVC is knowledge sound from (A1) for every block that fits
  (`V1LaneKnowledge`). These v1 targets hold at the one size Lean emits, `2^19`, on the span
  layout, `F'`'s columns each a field value on 41 lanes and the block's by their spans, the lanes
  in column order (DR-033, item 4), with its
  interface proved (`v1_laneFirstRow`, `v1_laneFirstColumn`), and `pgl-lane-package` emits no other
  size. Rust widens the package's `2^17` columns to the least `2^ℓz` that holds the block's, and `F'`
  alone on those columns is the package widened, with the same rows, cells and terms
  (`v1LaneAlone_eq_padCols`).
  Rust's assembler itself is tested, not proved. Its assembly of the reference block on `F'` is
  Lean's golden assembly at `2^19` in the interface, v1's layout, the word count, the used rows and
  columns, the block's cells against `region.bin` cell for cell, and `pp`
  (`crates/protogalattice/src/tests/lane_ivc.rs`). At `2^20` to `2^23`, before DR-019, its interface was
  Lean's metadata's and its `pp` was the one Lean's emitter printed (measured once on the R1CS
  packages, in DR-018's Phase 9e, and not a test). A rejection test covers each of `StepBuilder`'s invariants, the row kind, the
  state width and the fit, and the `assembly` fuzz target attaches a block to arbitrary package
  bytes (`fuzz/README.md`). Nothing proves the Rust matches Lean.
- Accept a compressed final proof only when `SPEC.md` Algorithm 6 accepts it. It has no last
  fold (DR-033, item 6): each run's `U_n` and last fresh instance, a fresh sum-check on that
  instance after `W`'s commitment, and one argument for each run's running claim, with its table,
  and its fresh claim, without one. Lean states that verifier as one game over the runs and proves
  it sound with ideal Akita openings (`LaneFinalSound`), with Akita's under the named assumption
  `AkitaKnowledge` (`LaneFinalRealSound`), and complete (`LaneFinalComplete`). The byte decoding
  (kind 15, `SPEC.md` section 4.7), the checks of widths and steps, the fresh sum-check's check
  and the argument's verifier (`crates/protogalattice/src/compress/verifier.rs`) are the Rust's
  alone, tested, not proved. Rust writes `vectors/compressed/`, and `vectors/compressed_check.py`
  decodes it again and reruns every check that needs no transcript, the fresh sum-check's first
  round and `ClaimCheck` among them. Nothing outside Rust runs the transcript, the argument or
  Akita.
- Reject any other final proof with a reason, and without a panic or an abort. Its memory use
  should be a stated multiple of the proof's length plus what the decider key's shape fixes. The
  lane IVC's verifier took 0.212 to 0.213 s on a 3-step final proof of 56,853,109 bytes, inside a
  test process that also proved the run (measured 2026-11-22, DR-030's unit H6c;
  `crates/DESIGN-HISTORY.md`). Its memory has not been measured, nor was the stacked IVC verifier's. At `fe93152`, DR-026, on v1's then `2^20`, the
  verifying process of the two-slot IVC, which DR-027's unit F1 deleted, peaked at 4,407.2 MiB in
  its key's constructor (`IvcKey::new`), which built both circuits' decider keys, and its verifier
  (`ivc::verify_ivc`) ran on the 66-step proof of 370,891,925 bytes at a 1,988.9 MiB footprint
  (measured 2026-11-15, 3 runs; `crates/DESIGN-HISTORY.md`, open question 6). So the keys, not
  the proof, set the peak there. The figures in the rest of this item are from before DR-022, at
  sizes that v1 no longer has. With the reference application at `04a1b04`, the IVC verifier's process peaked at 689 MiB on a final
  proof of 168 MiB at `2^19` and at 5,996 MiB on one of 2,688 MiB at `2^23`, so its multiple was
  about 2.1 plus 335 MiB (inferred from the measurements in `crates/DESIGN-HISTORY.md`, open question 6).
  At `d6e7a7c` the `2^19` peak is 532.7 MiB on the same raw package, against 688.8 MiB at
  `7bd7264` (maximum resident set size under `/usr/bin/time -l`, three runs each, on a proof that
  `d6e7a7c`'s memory example wrote, measured by the review of Phase 9). `2^23` was not measured
  again, so the multiple at `d6e7a7c` is not known. An
  application adds about 32 bytes per cell of its own, which the verifier held twice at once when
  Phase 9d measured it. Since `d6e7a7c` it holds both copies only while the key's constructor
  builds the key, before it reads the proof (DR-018, Phase 9c), `LaneIvcKey::new` since DR-030.
  The deleted run verifier's multiple was about 3.

### What leaks

- **Before the final proof leaves the prover.** The prover's kernels are written to run in
  constant time. The evidence is readings of the release assembly. On 2026-10-27 the encoder
  `ccs::encode_c` was read on three targets, with the ring product and the challenge decoder of
  that date, which have since been replaced. On aarch64, the speed changes of 2026-11-19 and
  2026-11-20 read their kernels: the ring product (`Rq::pieces`, `Products::add`), the next
  witness with `ccs::encode_entry`, the coefficient and position rounds and the bind to E
  (`crates/DESIGN-HISTORY.md`, "The value-shaped operations are branchless"). On 2026-11-20 the same
  kernels, with `Secret<Rq>::inf_norm_le` and the field's masks, were read in the x86_64 release
  assembly of a cross build. No conditional jump there compares a witness word, a digit, a mask or
  a sum, beyond the rejection of the blinding stream's words of `q` or more that
  `setup::key_elements` documents, as on aarch64. x86_64 has no DIT, so there the kernels depend
  on `mul` and `adc` taking the same time for any operands, and they also apply `imul`, `sbb`,
  `setg`, `cmovs`, `pmullw` and `pmuludq` to secrets. Intel guarantees data-independent timing for
  the instructions it lists only while its DOITM control bit is set, on cores from Ice Lake and
  Gracemont, and the prover does not set it. The reading did not check those lists or AMD's
  documentation, so it says nothing about these instructions' timing. On x86_64
  the field also leans on `core::hint::black_box`, which Rust provides on a best-effort basis
  (`crates/DESIGN-HISTORY.md`, open question 8). Those readings are of the kernels before DR-030. Nobody
  has read the lane prover's new kernels in the release assembly. They are the lane encoding
  (`Secret::lane_digits`, `lane::encode`), the claims' scaled sums (`Secret::<Scaled>::add`),
  `Secret::dot` and the twisted reads (`lane::twisted_reads`). Nobody has read the readings and
  stacked claims jump by jump either, which the prover computes from its secret claims (`crates/DESIGN-HISTORY.md`,
  DR-030's units H6b, H6c and H6f). Before DR-030 the dudect test found that the commitment and the
  encoding took a different time on some inputs that are almost all zero, an all-zero input among
  them, than on random inputs. The prover runs its kernels under DIT and blinds its commitments,
  which shrank the difference but did not remove it reliably. Since DR-030's unit H6f the test
  times the lane kernels, and it has not run in full on them (known issue 4).
- **After.** The final proof reveals the witness of the last fold's output, which combines every
  step's witness (DR-002). The proof's values and stacked claims are linear functions of the
  witnesses, and the round messages are functions of them (`crates/DESIGN.md`, open question 5).

## What v1 claims, and on what grounds

| Claim | Status | Where |
|---|---|---|
| One step is complete | Proved in Lean | `LaneFSHonest`, `LaneScheduleComplete` |
| One step is special sound on trees. Its knowledge error at v1's `2^19` is between `235/2^128` and `237/2^128`, about `2^−120.12`, and at most `236/q² + 4/5^64`, for v1's CCS of degree 7. | Proved in Lean | `V1LaneStepTreeSS`, `V1LaneKnowledgeErrors` |
| One interactive step is knowledge sound by the binding route. If a prover succeeds with probability above the threshold τ, the extractor gets valid witnesses or a Module-SIS solution. At v1's 236 units, which its CCS of degree 7 at `2^19` ring elements takes, 233 for the front end on the lane cube and 3 for `λ⃗`, `τ < 3/2^121`, about `2^−119.49` (computed), and the extractor makes fewer than 365 expected prover calls, 363.11 (computed). For every shape within the 255-unit budget, `τ < 3/2^121` with fewer than 365 calls. | Proved in Lean, for every key and every CCS within the budget. The accumulator instance and the fresh commitment are fixed before the challenges, and the prover is deterministic. "Succeeds" means the verifier accepts and the prover opens the output accumulator within its bound. | `V1LaneBindKnowledge`, `V1LaneBindArithmetic` |
| Extraction runs backwards over a run of up to 64 folds from the zero accumulator. A node with `j` folds below it needs Module-SIS at `6T(8,192 + 128j)`, at most 12,484,608, and every bound is within 16,777,216. | Proved in Lean, deterministically | `V1LaneFoldChain`, `LaneChainExtraction` |
| IVC knowledge soundness over a run of at most 64 steps, in Lemma 17's shape. For every admitted adversary whose claims take at most `n` steps, `n` stages of efficient extractors leave at most an `n ε` share of its tapes and coins with an accepted claim and no valid extraction: the application's witnesses of the run, a collision of the state hash, or a Module-SIS solution at 16,777,216. | Proved in Lean at v1 for every seed and every application block that fits, at the one size Lean emits, `2^19`, from two hypotheses: DR-018's Assumption 1 with one error `ε` for the non-interactive fold verifier, the stacked light fold on the lane cube below the cap, and Lemma 17's composition premise `Closed`. Admission and efficiency are abstract predicates, and Lean has no model of running time. No number bounds `ε`, and Lemma 17's rewinding gives no concrete level at 64 steps, so the claim there rests on (A1) as a heuristic (DR-018, item 5). | `V1LaneKnowledge`, `IVCLemma17`; `TRUST.md` section 4 |
| A security level for the non-interactive step | **None claimed.** DR-013 names the Fiat–Shamir assumption. Lean proves the first steps toward it (`OracleEscapeBound`, `PermEscapeBound`, `CapCollisionBound`, `SpongeOnPerm`, `V1LaneSpongeCalls`), and the duplex trace with Chiesa and Orrù's BackTrack and LookAhead (`DuplexTrace`, `BackTrackUnique`, `BackTrackHonest`, `V1BackTrack`). DR-013 expects the forking step to leave the level well below 120 bits at large query counts. DR-018's (A1) extends DR-013's assumption to a prover whose circuit computes Poseidon2, and (A1) has no level either. | DR-013, Status, decision 3, Next and Consequences; `TRUST.md` section 4 |
| The IVC verifier accepts exactly what HyperNova's Construction 2 accepts over v1's step in one slot, and every honest run of at most 64 steps. It rejects every run of more than 64 steps. | Proved for Lean's executable verifier, completeness at v1 for every seed and every block that fits, at `2^19`. The Rust is checked against a Python IVC verifier, not against Lean's. | `V1LaneVerifyAccepts` in `LaneIVCTargets`, `V1LaneComplete`; `TRUST.md` section 6 |
| An application that Rust attaches is covered. For a block that meets `StepBuilder`'s invariants and fits, the assembly on cells of `F'` alone and the block is the CCS of v1's IVC with that block, whose validity is the block's cells holding. `F'` is sound and complete for its layout. | Proved in Lean at v1 for the assembly on cells, at the one size Lean emits, `2^19`, on v1's layout. Rust's assembler is tested against it, not proved. It gives Lean's golden assembly of `F'` at `2^19`, its interface, layout, word count, block cells and `pp`, and it gave the R1CS packages' interface and `pp` at `2^20` to `2^23` (measured once, before DR-019), and it has a rejection test per invariant and a fuzz target. A per-circuit layout (`LaneAssembly::with_layout`, the `prototype` feature) is not covered. | `V1LaneAssembly`, `v1_laneAssembleCells`, `Block.valid_ofCells`, `xc_alone_v1`, `V1LaneFPrimeEncodes`; `TRUST.md` section 6 |
| Module-SIS is hard at v1's instances | Assumed. The table below gives the estimates. | `TRUST.md` sections 4 and 5 |
| Challenges are uniform in `E` and `C`. The step's errors, and its margin of 19 units within the 255-unit budget at `2^19`, assume it (DR-027, The review, risk 2). | Assumed, with the next row. | `TRUST.md` section 4 |
| Poseidon2 is a random permutation, and SHAKE128 is a random oracle. For the IVC, the state hash is collision resistant, DR-018's (A2). | Assumed. A collision of the state hash is an output of `V1LaneKnowledge`'s extraction, and `V1LaneStateHashBinds` makes it a collision of DR-008's sponge or of the accumulator digest. | `TRUST.md` section 4 |
| The Rust computes what Lean specifies | Tested byte for byte on every vector. Not proved. | `TRUST.md` section 6 |

Every target depends only on the axioms `propext`, `Classical.choice` and `Quot.sound`. Eight
targets take DR-018's Assumption 1 (`Assumption1`), `IVCLemma17`, `V1LaneKnowledge`,
`V1LaneRunMemory`, `V1LaneRunMemoryBlock`, `V1LaneRunMemoryJoined`, `LaneFinalKnowledge`,
`LaneFinalRealKnowledge` and `V1LaneFinalKnowledge`. Three take Akita's knowledge soundness
(`AkitaKnowledge`), `LaneFinalRealSound`, `LaneFinalRealKnowledge` and `V1LaneFinalKnowledge`.
Three take Akita's opening knowledge for DR-037's create (`OpeningKnowledge`),
`WholeRunCreateRealSound`, `LinkedRunCreateRealSound` and `LinkedRunCreateWireSound`, and four
take its checkpoint coupling (`CheckpointOpening`), `CompactRegisteredSmallCreateSound`,
`CompactRegisteredWholeRunSound`, `RegisteredWholeRunSound` and `WholeRunCheckpointSound`. No
target takes another
(`formal/STATUS.md`, Summary). Since the snapshot these counts have grown, and `formal/STATUS.md`
gives the current ones. At the snapshot fifteen of the twenty-nine decision records state that
their choices were not confirmed with the paper's authors, and none states that they were.

v1 targets 120 bits (DR-012, "Security target"). The owner counts the interactive step's 120 bits
against AFK22's knowledge error, about `2^−120.12` for the step on the lane cube at `2^19`, which
Lean computes from a cited theorem it does not prove (`V1LaneKnowledgeErrors`; computed). That
theorem's extractor makes about `2^118.83` prover calls (computed), so it gives no concrete
bound at the target (`TRUST.md` section 4). The concrete extractor that Lean proves, the binding
route's, reaches about 119.49 bits (DR-033, item 5). The owner accepted that route below 120 bits on 2026-10-23,
at about 119.86 then (DR-012). For Module-SIS, the target is 120 bits in the lattice estimator's
default cost model, for the ℓ2 problem with bound `β_∞ √(mN)`. That cost bounds the ℓ∞ problem's
cost from below, and nobody has measured how loose the bound is. These are the estimates at v1's
key width, `m = 2^19`, from the estimator's runs at commit `3e48ef4` with Sage 10.9
(`paper/checks/msis_estimates.json`, DR-033's item 5), which `msis_cost.py` reproduces in CI:

| Instance | Bound `β_∞` | Estimator default | ADPS16 classical core-SVP | ADPS16 quantum core-SVP |
|---|---|---|---|---|
| Binding route, κ = 17 | 6,291,456 | 194.16 | 168.78 | 153.17 |
| Fold's extraction, κ = 17 | 8,388,608 | 189.13 | 163.52 | 148.40 |
| A run's first node, κ = 17 | 12,484,608 | 182.15 | 156.22 | 141.78 |
| Run's and IVC's extraction, κ = 17 | 16,777,216 | 177.40 | 151.26 | 137.27 |
| Run's and IVC's extraction, κ = 16 | 16,777,216 | 165.63 | 138.99 | 126.14 |

The fourth row is the chain's bound `16LT²B`, which `V1LaneFoldChain` and `V1LaneKnowledge` need,
and v1's largest since DR-027 dropped the refresh. A run's nodes need at most 12,484,608
(`V1LaneFoldChain`). At v1's κ = 17 every instance meets 120 bits in all three models.
`v1_security.py` checks κ against the chain's bound. κ = 17 was the smallest rank at 120 bits in
all three models on a key of `2^21`, where κ = 16 gave 116.60 bits in the quantum model (DR-030).
On v1's key of `2^19` κ = 16 meets 120 bits on every bound, 126.14 at the chain's, and v1 keeps
κ = 17 (computed, DR-033). The key's size is not Module-SIS's: the step's knowledge error allows
up to `2^21`, `2^−120.01` against `2^−119.96` at `2^22`, and v1's `2^19`, SuperNeo's
compression key, gives `2^−120.12` (computed, DR-030 section 4, DR-033 item 5). SuperNeo keeps κ = 18 (read, its `crates/neo-params/src/lib.rs` at `e57744b`). The
owner allowed v1's rank to differ from it on 2026-11-19, chose κ = 16 on 2026-11-20 (DR-031), and
accepted κ = 17 with DR-030 on 2026-11-21.

## Known issues

1. **The final proof is large, and the IVC verifier may not fit a 32-bit wasm verifier.** Since
   DR-027 the final proof carries one witness, the last fold's output's, up to `F'`'s live columns
   and the block's own (`SPEC.md` section 4.6). At v1's `2^19` with the reference application it
   is 32,103,765 bytes after any number of steps, 32,073,216 of them the witness's 62,643 ring
   elements, the elements the assembly's columns' lanes reach (computed from Lean's sizes;
   `vectors/ivc/ivc_v1.json` records the measured length). The compressed final proof (kind 15,
   `SPEC.md` Algorithm 6) carries no witness and no last fold. The vectors' run of 64 steps
   compresses to 118,123 bytes at `2^19` (measured, `vectors/compressed/compressed_v1.json`), but
   its verifier needs Akita, which does not build for wasm32 (DR-028, Open, item 5). At `2^19` the witness can reach
   `2^19` ring elements of 512 bytes, 268,435,456 bytes, a sixteenth of the 4 GiB that a 32-bit
   wasm verifier can address (computed). The lane IVC's verifier has not had its memory measured,
   so whether a wasm32 verifier fits at `2^19` is not known. At `fe93152` (DR-026), on the Mac mini, an Apple M5 Pro with 18 cores and
   no build running beside it, the two-slot IVC's verifier, which DR-027's unit F1 deleted
   (`ivc::verify_ivc`), took 2.604 s on its 66-step proof of 370,891,925 bytes (median of 3 runs,
   2.602 to 2.618), and the verifying process peaked at 4,407.2 MiB in its key's constructor
   (`IvcKey::new`), which built both circuits' decider keys (measured
   2026-11-15; DR-026, Measured; `crates/DESIGN-HISTORY.md`, open question 6). `codec::decode_rq_vec`
   decodes the witness straight into ring elements, and DESIGN-HISTORY's open question 6 keeps the
   earlier figures.
2. **Fuzzing and the property tests cover small fixtures only.** On 2026-10-31 each target in
   `fuzz/` ran for 10 minutes under AddressSanitizer with debug assertions and a 1 GiB allocation
   limit. The accumulator, commitment, step bundle and `verify_run` targets ran 5.4 million to 199
   million inputs with no failure (the `verify_run` target, deleted in DR-018's Phase 8). The
   verifier key target found that a key's κ and b were unbounded, which `StepShape::new` now
   refuses (`fuzz/regressions/verifier_key/`). After that fix it ran 8.3 million inputs in
   5 minutes with no failure. Since 2026-11-01 CI's `fuzz` job replays `fuzz/regressions/`, then
   fuzzes each target for 60 seconds on every push and for 10 minutes nightly, and the first
   failure fails it (`fuzz/README.md`). The targets of Lean's package and of the final proof came
   later, in DR-018's Phase 7d. On 2026-11-06 each ran for 60 seconds under CI's limits with no
   failure, on 6.5 million and 150,000 inputs (DR-018, Phase 7d). The `assembly` target, from
   DR-018's Phase 9c, attaches a block to arbitrary package bytes, and 60 seconds ran 6.6 million
   inputs with no failure (DR-018, Phase 9c). The final proof's target then decoded under the key
   of a small assembly, the `assembly` target's block at width 2 on its 64 × 64 package. On the
   two-slot `FinalProof::from_bytes`, under that key, it ran 41,924 inputs in 60 seconds under
   CI's limits with no failure, on a loaded machine (2026-11-08, before DR-022). These runs were
   on the formats of DR-015's step and the two-slot IVC. DR-027's unit F2 switched every target to
   the stacked step's formats (DR-027, "The plan"), and DR-030's unit H6d to the lane cube's on
   2026-11-22. They are the key (kind 11), the accumulator (12), the commitment, the bundle (13),
   the package, the assembly, the final proof (14) and the compressed final proof (15). The final
   proof's and the compressed final proof's targets now decode under v1's own IVC key, Lean's `F'`
   on the lane cube with the reference block at κ = 17, from the run of 64 steps of
   `vectors/ivc/` and its compressed final proof. The final check on that run's statement is not
   reached, since on the vector's final proof it timed out at 12 s in the fuzz build, past CI's
   10 s an input (measured, `fuzz/README.md`). No count of inputs on the lane formats is recorded. A
   verifier key's matrix count and degree are bounded only by the key's length. Each 4 bytes of
   key, one more matrix, add 1,024 bytes of accumulator, one more vector `K_l` of 64 elements of
   `E`, and 16 more when `ℓ₂` grows (computed, from `V1LaneAccDigest`'s count). The property
   tests are
   `crates/pgl-arith/tests/codec_props.rs`, 2,000 generated cases for each of the codec's round
   trip, its length check and its report of the first word not below q, and
   `crates/pgl-conformance/tests/wire.rs`, which refuses every strict prefix of each wire
   encoding of one run step, and that encoding with one more byte. Nothing generates verifier
   keys, accumulators or bundles beyond the fixtures.
3. **No record pins the wire formats.** The headers of v1's formats carry version 1: the
   commitment (kind 3), and the lane step's key (kind 11), accumulator (kind 12), bundle (kind 13),
   final proof (kind 14) and compressed final proof (kind 15), which DR-030's units H6a to H6d
   added as new kinds rather than change the old ones. Kinds 2, 4, 5 and 6, the accumulator, the
   bundle, the two-slot final proof and the refresh bundle of the step before DR-027, and kinds 1,
   7, 8, 9 and 10, the key, the accumulator, the bundle, the final proof and the compressed final
   proof of DR-027's stacked step on the position cube, are retired, and no decoder reads them
   (`crates/protogalattice/src/support/wire.rs`). Before, DR-015 changed the verifier key's and the
   accumulator's bodies, and DR-020 the final proof's, without a new version. The decider key
   has no framing (DR-014, Open; `crates/DESIGN.md`, open question 2). DR-017, proposed, sets out
   each format and the choices the owner has to make. It was written for the run package, which
   DR-018's Phase 8 deleted, and gives kind 5 to it. Since the snapshot kinds 16 and 17 carry the
   direct one-step proofs (DR-034), and version 2 marks the compact lane's formats (DR-035).
4. **The prover's commitment and encoding took a different time on some inputs that are almost
   all zero, and the lane kernels have not been timed in full.** Before DR-030 the dudect test in
   `crates/protogalattice/src/tests/ct_timing.rs` failed on an Apple M5 Pro with its all-zero
   fixed class: max |t| is 34.6 for `setup::commit` and 139.8 for
   `ccs::encode_entry`, against a limit of 4.5. Random against random passes (max |t| 2.2 and
   0.8), and so does one fixed random input against random (3.0 and 1.9). `timing/` finds the gap
   also for an all-ONE input (144.5 and 13.7) and for a commitment witness 98% zero with +1
   elsewhere (44.9). It finds none for sparse witnesses with ±1 values, for random booleans, or
   for inputs half zero. Real sparse boolean assignments show it in both kernels: a one-hot
   against a random assignment gives max |t| 26.7 in the encoding and 52.4 in the commitment, and
   2% ones gives 6.9 and 29.5. The encoding also tells a one-hot from a dense boolean assignment
   (30.9). Since 2026-11-01 the step prover and the prover's final check run under Apple's DIT
   bit, `lane::prove_lane` and `lane::decide_lane` since DR-030, at 4.8% of a proving step (measured then).
   DIT shrinks the gap but does not remove it reliably: the dudect test failed in two of
   three full runs under it, once in each kernel (max |t| 17.9 and 14.4), and a probe of the full
   commitment on performance cores gave 15.1. Both commitments to secrets are now blinded:
   the prover commits `w + r` and subtracts the commitment to a fresh random `r`, at 12.6% of a
   proving run. Under DIT and blinding the dudect test passed one of three full runs and failed
   two by a small margin (max |t| 4.7 and 5.8 for the commitment, against 17.9 to 34.6 before;
   at most 3.6 for the encoding) (`crates/DESIGN-HISTORY.md`, open question 8). The cause of what
   remained is not known, and x86_64 is not measured. Since DR-030's unit H6f the test
   (`tests::ct_timing::ct_timing_lane_prover`) times the lane prover's kernels at κ = 17 against an all-zero fixed
   class. They are the commitment, the lane encoding, the digits at one lane, the claims' scaled
   sums, `Secret::dot` and the twisted reads. It has run only twice, as smoke runs at a load of 2.7 to
   3.0. At `PGL_CT_ROUNDS=1000` the scaled sums gave max |t| 8.2 and failed, and at 10,000 every
   kernel gave at most 1.8 (measured 2026-11-22). Neither means anything on a loaded machine. The
   full run takes about 6.2 minutes after its build (computed; `crates/DESIGN-HISTORY.md`, DR-030's unit
   H6f), and it is pending on a quiet machine.
5. **Rust does not regenerate Poseidon2's round constants.** DR-022 deleted the unfinished
   test-only Grain generator that would have, a `todo!()` body, and no body is `todo!()` since. The
   constants are written out in `crates/pgl-hash/src/poseidon2.rs`, and the known-answer vector of
   `vectors/poseidon2/v1.json` and every transcript vector check them.
   `paper/checks/poseidon2_params.py` regenerates them from the reference's Grain LFSR (`TRUST.md`
   section 5).
6. **Wiping the prover's secret buffers rests on two things the code cannot enforce.**
   `Witness::from_bytes` checks the length, allocates the buffer it returns at full size, and
   decodes each word straight into its coefficient (`codec::decode_rq_vec_into`). That buffer is
   wiped on drop, on a malformed input too, and no element-sized copy is made on the way (read).
   Two gaps remain (`crates/protogalattice/src/support/backend/secret.rs`, read). The caller's byte slice
   holds the same words and is the caller's to wipe. `Assignment::new` and `Witness::new` classify
   the caller's vector by collecting it into the same buffer, and Rust reuses the buffer without
   promising to. `crates/protogalattice/tests/secret.rs` fails if it stops, on the toolchain that
   CI tests with (Rust 1.99.1, also the workspace's minimum). Register and stack temporaries are
   not wiped, as the module's rule states.
7. **A green CI run does not show every proof checked from source.** CI runs on self-hosted
   runners. The Lean job restores earlier build output (`formal/.lake/build`) from a cache and
   rebuilds only the modules whose sources changed. The Rust job restores `target/` from a cache.
   Mathlib's compiled files come from `lake exe cache get`, and nothing checks them again
   (`TRUST.md` section 2). To check every proof, build from an empty `formal/.lake` (`VERIFY.md`,
   step 4). The nightly `dependencies` and `ct-timing` jobs and the `fuzz` job's 10-minute runs
   run only from the default branch, so they start once they are merged. Since the snapshot
   the Rust jobs other than `ct-timing` moved to GitHub-hosted runners
   (`.github/workflows/rust.yml`).
8. **CI's largest jobs.** The Lean job's longest program is `pgl-lane-golden`, which writes the
   golden circuit, setup and run at κ = 17 in 705 s beside a Lean build, and `pgl-lane-package`
   writes v1's `F'` on the lane cube and its package in about 64 s (measured 2026-11-22 and in
   DR-030's unit H4; `.github/workflows/lean.yml`). `lane_package_check.py` checks the package in
   165 s at a peak of 0.64 GB, and with `--pack` in 243 s at 1.18 GB (measured 2026-11-22;
   `vectors/README.md`). Until DR-030's unit H6e the job wrote the stacked `F'` instead, in 86 s at
   a peak of 1.89 GB (measured 2026-11-18). Until DR-027's unit F4 it also wrote the two-slot IVC's
   two step circuits, in 350 s at a peak of 8.97 GB on one core (measured 2026-11-15 at
   `e42356a`). CI's self-hosted runners share one workstation and have lost their connection at
   2.4 GB (DR-020, section 6). The Rust job's example proves a run of 64 steps in one slot on the
   lane cube. It took 19.2 s at a peak footprint of 2.42 GB, and `vectors/ivc_check.py` took 76 s
   (measured 2026-11-22, one run each, the example under `/usr/bin/time -l`). The stacked run took
   102 s at a peak of 1.56 GB after DR-027's flip (measured 2026-11-18). CI does not regenerate
   `vectors/compressed/`, whose emitter commits v1's key polynomial at a peak footprint of 43.4 GB
   (measured 2026-11-23; `.github/workflows/rust.yml`).

## Decisions for the owner

1. **Is the 120-bit target classical or post-quantum?** Since DR-027 v1's largest Module-SIS bound
   is the chain's, 16,777,216, which gives 137.27 bits in the quantum model at v1's κ = 17 on v1's
   key of `2^19`, so Module-SIS meets either target (computed, the table above). No record covers the
   extractors or Fiat–Shamir against a quantum adversary.
2. **Fiat–Shamir in the audit.** Either the audit waits for DR-013's proof, or its scope lists
   Fiat–Shamir as an assumption with no security level. DR-013 expects the forking step to leave
   the level well below 120 bits at large query counts.
3. **Verifier keys from untrusted parties.** A light client has to trust its key's public cells
   and `pgl/pp` (DR-014, Open). Decide how a light client gets a key it can trust.
4. **Run-level soundness.** The owner accepted DR-018's security statement on 2026-11-01, with
   its limits: no concrete figure at 64 steps, and a claim there that rests on (A1) (DR-018, "What
   the owner decided", item 1). DR-027 keeps the statement over the stacked light fold, DR-030 on
   the lane cube, for runs of at most 64 steps, and `V1LaneKnowledge` proves it from (A1) and
   `Closed`. What remains is
   whether the audit lists (A1) as an assumption with no security level, as decision 2 offers for
   Fiat–Shamir.
5. **The license.** `Cargo.toml` declares Apache-2.0 for the crates. The repository has no license
   file, and the GitHub repository is internal with no license. Since the snapshot this is settled in
   part: this repository has held the Apache-2.0 text in [LICENSE](LICENSE) since its import.
6. **PR #8.** Whether the Aeneas extraction of `pgl-arith` (DR-016, proposed in that PR) is part of
   the audit.
7. **The pinned paper.** How the auditor receives the Markdown copy that `paper/errata.py` pins.
   No file records how that copy was made from the ePrint PDF.
8. **The freeze point.** The repository has no tag. The audit needs one commit.
9. **The decisions that can still change.** DR-026's Poseidon2 instance, DR-009, DR-011's seed
   and DR-014's framing (`crates/DESIGN.md`, open question 9). Each should be settled, or listed as
   subject to change, before the audit. DR-030 replaced DR-010's encoding with the layout on the
   lane cube, which the owner accepted on 2026-11-21. v1's layout is the span layout, `F'`'s
   columns each a field value on 41 lanes and the block's by their spans, 41 lanes a field value
   and one a bit, the lanes in column order 64 to an element, which Lean proves at every `ℓz` with
   its words in `pgl/pp` (DR-030's unit H7b2, Open item 7; DR-033, item 4).
10. **DR-027 is proposed, not accepted.** The owner asked for the stacked claims on 2026-11-16,
    gave the go-ahead on 2026-11-17 ("proceed with all"), dropped DR-020's refresh the same day
    ("no, 65 steps is enough, drop the refresh"), so a run has at most 64 steps, and kept `2^22`
    as v1's largest size, which DR-028 lowered to `2^20` on 2026-11-18, DR-030 set to `2^21`
    on 2026-11-21 and DR-033 to `2^19` on 2026-11-23. Accepting it settles
    what its record leaves open: three defaults that no
    recorded word of the owner's confirms, the form `λ⃗ ∈ E^3`,
    a review by an agent on another model in place of an outside human review, and the stacked
    names (DR-027, Open and "What the owner decided"). For v1 it supersedes DR-020, which was
    proposed too, and DR-024.
11. **The rest of the timing gap of known issue 4.** DIT is on and both commitments are blinded.
    Whether the audit waits for the small gap that remained before DR-030 to be traced, or takes
    it as a documented limitation. The test now times the lane kernels, and its full run on a
    quiet machine is pending (known issue 4).
12. **DR-022's choices that are Claude's.** The owner accepted the field, the ring and κ = 18,
    lowered κ to 16 on 2026-11-20 (DR-031) and accepted κ = 17 with DR-030 on 2026-11-21. The
    challenge box `[−2, 2]^64` and `E = F_q[u]/(u² − 2)` were chosen while the owner was away
    (DR-022, Status). DR-022's Poseidon2 instance was too. DR-025 and DR-026 replaced it on 2026-11-14 with
    SuperNeo's instance, which the owner accepted: `x^7`, 8 full and 22
    partial rounds, the reference's Grain constants for `(8, 22)` and SuperNeo's diagonal.
    This instance has had less public cryptanalysis than Plonky3's Goldilocks one.

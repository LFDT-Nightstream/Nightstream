# DR-028: Compressing the final proof with Akita

Status: **Accepted** by the owner, 2026-11-18, for five choices. Akita compresses the claim that each run's final proof leaves. v1's largest step becomes `2^20`. Akita keeps SuperNeo's configuration with its 169-bit Module-SIS policy ("nightstreams seems simpler and 10kb doesnt seem that much?"). Akita's knowledge soundness is a named assumption, and the Lean above Akita is ported from SuperNeo's ("copy as much as possible from that Lean implementation"). The owner allowed the planner and benchmark runs below ("yes, run the Akita planner and benchmark") and then accepted the five choices together ("yes"). The same day the owner allowed Akita's dependencies in the product ("we definitely can do more than 5 outside lib"; Open, item 1). The norm argument, the units and every other detail are Claude's proposals. This record is the Akita record that DR-022 announced, and it takes up DR-021's compression on the field and step v1 has now. Unit C5 made `2^20` v1's one size on 2026-11-18, and DR-026 and DR-027 record the amendment. Since unit C8, DR-017 and DR-018 record the amendment: the compressed final proof, wire kind 10, sits beside the uncompressed one, kind 9, which still ships the witness. On 2026-11-19 the owner set the end goal, a Starstream PR like Enzo's SuperNeo one, in which each of a transaction's proofs is compressed and verified by another process. For it the record takes one claim per run, and N runs may share one argument (section 1). That choice is Claude's.

**Amended by DR-031**, 2026-11-20. v1's κ is 16, so the key polynomial has 16 rows and no padding, `6 + 20 + 4 = 30` variables, Akita's schedules are the key's at 30 variables, and a run's claim has `κ + 1 + s = 21` ring equations. One argument takes up to 129 runs (DR-031). This record's figures at κ = 18 are as measured and computed then.

**Amended by DR-030**, 2026-11-21, the owner's acceptance of that day ("yes accept DR-030, start H2 through H7"). v1's one size is 2^21 positions, not 2^20 (DR-030, section 4). Lean, the vectors and Rust follow as DR-030's units H2 to H6 land. They landed on 2026-11-22, and unit H6d moved this record's compressed final proof to the lane IVC. At κ = 17 one argument takes up to 128 runs at 2^−120. 128 runs give 2^−120.0056 and 129 give 2^−119.9944 (computed from Lean's formula, `CompressLaneError`, whose bound holds for at most 128 runs and fails from 129). κ = 16 allowed 129 runs (DR-031).

**Amended by DR-033**, 2026-11-23, item 6, which the owner accepted ("yes to whatever u recommend"). The compressed final proof has no last fold, as SuperNeo's has none. It holds each run's `U_n` and its last fresh instance `u_n`. After the prover commits `W`, the verifier runs Π_CCS on each `u_n`, the merged sum-check without the accumulator's term. The argument then proves each run's running claim at `U_n` with its table and its fresh claim without one. A run of one step has `U_1 = u_⊥` and no running claim, so its argument has no table. One argument takes up to 64 runs, 128 claims, at 2^−120 (Lean, `V1LaneFinalKnowledge`). One run of one step gives 121.45 bits, one run of several steps 121.09 and 64 such runs 120.02, at v1's key of 2^19 ring elements since DR-033's item 5 (computed, `CompressLaneError`). A run's knowledge error at v1 is `63 ε + Q / 2^120`, one stage fewer than before (Lean, `LaneFinalKnowledge`). This record's one combined claim per run is as it stood before.

The record marks where its claims come from. "Lean" means a theorem or target on branch `stacked-claims` proves it. "Computed" means arithmetic on stated numbers or a script in `paper/checks`. "Measured" means a run on the owner's Mac mini (Apple M5 Pro, 18 cores, 64 GiB), named where it is cited. "Read" means the cited file says it. For SuperNeo, "read" always means its code at main `b4e170d` (Rust and Lean), never its documents. "Inferred" means this record derives it and nothing checks it.

## The decision in one picture

```
                 today (DR-018, DR-027)               this record
final proof      U_n, input state, last fold          U_n, input state, last fold    27,301 B
                 witness w of U_{n+1}                 Akita commitments to W, V      942 B
                                                      sum-checks and values          ~3.5 KB
                                                      one Akita opening              76,567 B
size at 2^20     50,035,877 B (measured)              ~108 KB (measured + computed + inferred)
verifier         runs the last fold, then             runs the last fold, then checks
                 stackDecide on w                     the argument; reads no key, no witness
largest step     2^22                                 2^20 (key polynomial of 2^31 variables)
runs             one final proof each                 one claim each, up to 128 runs in
                                                      one argument (section 1)
```

## Problem

The final verifier runs the last fold natively (`stackFsCheck`) and then the final check `stackDecide` on the witness the proof carries (Lean, `Spec/IVC/Scheme/StackV1.lean`). The witness is most of the proof. At `2^20` the reference run's final proof is 50,035,877 B, of which 50,008,576 B are the witness and 27,301 B the rest (measured, `vectors/ivc/ivc_v1.json`; computed from SPEC section 4.6). At `2^22`, v1's largest step before unit C5, a witness could reach 2,147,483,648 B (computed). DR-022 accepted Akita in place of WHIR, which cannot run over q = 2^64 − 59.

Only the final check reads the witness, so it is the statement to compress. For the accumulator `U_{n+1} = (cm, r, r'_lo, λ⃗, μ, Ŷ, β, e, u)` and a witness `w` it is three clauses (Lean `stackDecide`, `stackDecide_iff`):

1. the opening `A w = cm`, with κ = 18 rows;
2. the equation `Σ_a pow_a(β) row_a(u, Ŷ, w) = e` over the two stacked rows at the carried point, which is one inner product of `w` with public weights (Lean `AccLin`);
3. the norm `‖w‖∞ ≤ n T (b − 1) = 128 n`, at most 8,192 after 64 steps (Lean `v1_bounds`).

The knowledge proof uses the final check at exactly that bound (Lean `finalCheck_relaxes`), so the argument must prove the norm bound exactly, with no slack.

## Decision

### 1. One claim per run

The final verifier keeps running each run's last fold natively, as today. Each run's output accumulator is one claim of the argument, the argument proves the three clauses for it, and the final proof carries the argument in place of the witness. The fresh instance is folded before compression, so it is not a claim of its own. That keeps v1's cap at 64 steps (DR-027, "Dropping the refresh").

N runs may share one argument. A transaction makes several proofs, three today (two WASM circuits and an interleaving circuit), and Enzo asked for "a single compression rather than 3". Each run may use a different application circuit, so each claim carries the matrices of its run's private CCS and its run's bound `128 n` after `n` steps. The runs share the Ajtai key, v1's one key at `2^20`, and W holds each run's witness in a slice of its own. The owner set the end goal on 2026-11-19. One claim per run, with N runs in one argument, is Claude's choice.

A run's claim sits at the point `0^6 ‖ r` and has the model's `κ + 1 + s = 23` ring equations (Lean `params`, unit C3):

- the 18 rows of `A w = cm`;
- Eval_K, the lanes of `X_0 = Σ_x eq(x, r) w_x`, since at the lane point `0^6` its weights are the constants `eq(r, j)`;
- one Eval_A per matrix `M_m`, the lanes of `X_{m+1}` without the term `u · Σ_row eq(r, row) M_m(row, 0)` of the constant column, which the verifier adds.

The verifier checks the named commitment, the named point and `Σ_a pow_a(β) row_a = e` on the named claims (Lean `ClaimCheck`). With the model's `Relation` that check gives `stackDecide` for each run's witness (Lean `CompressStackSound`, `CompressStackDecide`), and the honest values pass it (Lean `CompressStackComplete`). The private CCS has its public columns at zero, so the check reads no public value.

Each run adds `1/|K|` to the error, and the span of W adds `1/|K|` per variable. At the 120-bit target one argument takes up to 128 runs. One run gives about `2^−121.08`, three runs give `2^−121.03`, and 128 runs give `2^−120.006`. At 129 runs the error exceeds `2^−120` (Lean `CompressStackError`; bits computed). W grows with the runs. At three runs it has `2^28` cells and V has `2^30`, against `2^27` and `2^28` for one run (computed from the layout).

SuperNeo compresses 2 or 3 claims of one run instead (read, `crates/nightstream/src/lifecycle/bounded_depth/compression.rs`). It keeps a refresh, so it has two slots, and it compresses its fresh instance as its own claim after a separate Π_CCS run, which buys a 65th step. Its claims in the clear are about 57 KB in the three-claim mode, against our 27,301 B (computed from both projects' encoders).

### 2. v1's largest step is `2^20`

Akita commits the Ajtai key as one polynomial of `6 + log2(blocks) + 5` variables: 64 lanes, the key's blocks, and the 18 rows padded to 32 (read, SuperNeo's `crates/ns-compress/src/key.rs`). A block is one ring element, one column of a step. The key polynomial at each largest step:

| Largest step | Key polynomial | App columns per step | Peak memory to prove | Status |
|---|---|---|---|---|
| `2^19` | 2^30, SuperNeo's | ~427,000 (inferred) | 12.1 GB (measured) | fallback |
| **`2^20`** | **2^31** | **951,053 (Lean)** | **18.1 GB (measured)** | **chosen** |
| `2^22` | 2^33 | ~4,099,000 (computed) | 50 to 80 GB (inferred) | dropped |

At `2^22` the planner gives a schedule (measured), but proving needs more memory than the 64 GiB machine has, by extrapolation from the two measured sizes (inferred). A `2^22` run could fold but its final proof could not be compressed in practice, so keeping `2^22` would leave a limit that no compressed proof can reach. `2^20` is the size every run artifact already uses, so lowering the maximum changes none of them. Only the files that state v1's own words and sizes change: `vectors/params/v1.json` and the two v1 tags of `vectors/stack_fs/tags.json` (unit C5).

Security improves. At `2^20` the light step spends 221 units over `E`, so its knowledge error is about `2^−120.21`, against 239 units and `2^−120.10` at `2^22` (computed, `paper/checks/v1_security.py`'s `step`; Lean `V1StackKnowledgeErrors` at `2^20` since unit C5). κ stays 18, a joint parameter. A narrower key is at least as hard, since a solution on it pads to one on a wider key (Lean `isMSISSolution_padZero`).

### 3. Akita's configuration is SuperNeo's

Akita at git revision `d50f700fb1a292395a717cef0e6f437c7ce2cdb1`, with `RecursiveCommitmentConfig<fp64::Dense>`. Its base field is q = 2^64 − 59 and its extension `F_q[u]/(u² − 2)`, which is this project's `E` (read, Akita's `crates/akita-config/src/proof_optimized/fp64.rs` and SuperNeo's `crates/ns-compress/src/akita.rs`). Schedules come from Akita's planner with its 169-bit policy, Quantum169BitADPS16, as SuperNeo's do.

For live Starstream proving, ProtogaLattice uses `nicarq/akita` at `bee78ecd` for batched recursive openings. The pinned SuperNeo comparison uses its own prover at `5a2a2db`. The independent verifier and the schedule artifacts use upstream Akita at `d50f700`, as in SuperNeo `171967cc` (`crates/ns-compress/Cargo.toml`).

The 120-bit target is met with room. Akita prices its Module-SIS instances at 169 bits of quantum core-SVP cost in the ADPS16 model (read, the policy's name in the schedule files and Akita's `specs/sis-nist-level3-policy.md`). Its paper's 128-bit setting would make the opening about 10 KB smaller (read, ePrint 2026/1983 Tables 6 and 16, against the planner's figures). The owner kept SuperNeo's setting, since one Akita configuration across both projects is simpler to review and needs no joint decision.

### 4. The key is committed once

The verifier reads no element of the Ajtai key. Preprocessing commits the key polynomial with Akita, the verification key holds that commitment, and its bytes are pinned for each supported size, as SuperNeo does (read, `crates/ns-compress/src/key.rs`, `crates/ns-compress/tests/verifier_reads_no_key.rs`). One sum-check reduces the key's part of the weights to one opening of the key polynomial. Today the verifier derives each key entry it needs from DR-011's seed, which at a random point would touch 1.2 × 10^9 field elements at `2^20` (computed: 18 × 2^20 × 64).

### 5. The norm argument proves the bound exactly

The argument proves `‖w‖∞ ≤ 8,192` exactly. Two methods fit. SuperNeo's logUp lookup into the 16,385 values of `[−8192, 8192]` takes four challenges of `F_q` and commits their inverses as a second polynomial V (read, `crates/ns-compress/src/lookup.rs`). Four is the least number at the 120-bit target. With three, one run's lookup alone is about `2^−114`, and with four it is about `2^−152` (Lean `CompressStackError`). Akita's own digit range checks avoid V (read, ePrint 2026/1983 section 6.1). Unit C6 measures both, and the faster one at the same size is chosen. The benchmark below already includes V.

### 6. The transcript

DR-008's Poseidon2 sponge binds the statement, then the commitment to W, before the argument's first challenge, as DR-018 item 2 requires of every statement. Akita makes its own challenges inside its Keccak transcript. No circuit recomputes those challenges, so DR-022's acceptance of SHAKE for such challenges covers them.

### 7. Lean

Everything this project implements gets a Lean proof. Akita's knowledge soundness is a named assumption instead, beside `MSISHardFor` and (A1).

- **Ported from SuperNeo.** The Lean above Akita is `formal/nightstream-fprime/NightstreamFPrime/Spec/Compression`, 36 files and 7,124 lines (measured, `wc`). At the time of the port, both projects used Lean v4.35.0 and Mathlib `56a0058`. SuperNeo is licensed under Apache-2.0. Its libraries (logUp, sum-check, the state-restoration game), its algebra (ring equations at a random point, batching, the committed key) and its verifier model, a game over any claims' shapes, port as they are (unit C2). Its claims are rewritten for ours, one stacked accumulator per run (unit C3). Its fresh-claim part has no counterpart here.
- **The assumption.** `AkitaKnowledge` has the shape of SuperNeo's `FinalVerifier.AkitaKnowledge` (read). For every prover against Akita's real openings there is a prover of the game with ideal openings and the same `Q` queries whose probability of the target's event is at most `εAkita` lower. The event is an accepted run that `verify` rejects in the clear with every witness, or a false history of a run. It is a `def … : Prop` that targets take as a hypothesis, as SuperNeo's `FinalVerifier.real_soundness` takes it (read). `formal/STATUS.md` lists the targets that take it, and `TRUST.md` section 4 lists it beside `MSISHardFor` and (A1). Lean does not bound `εAkita`.
- **What narrows the assumption.** Akita's extractor cancels challenge differences, so it needs them to be units (read, ePrint 2026/1983 Lemma 10.23, Theorem 10.31). Akita uses `X^d + 1` for every power of two d from 64 to 2048 (read). At this q each splits into two irreducible factors, and every challenge difference has `‖Δc‖∞ ≤ 4` (computed). Unit C1 proved the units statement at every such d, generalizing `nega64_isUnit` through `negaIsUnit_of_infNorm_le` (Lean `AkitaRingUnits`). That premise of Akita's is proved, not assumed.
- **The final verifier.** Lean states it as one public-coin game, as SuperNeo does (`CompressSetup.game`). The prover names each run's statement, `U_n`, `u_n` and `π_n`. The verifier runs each run's last fold as `verify` does. The prover names the claims and `W`, the argument runs with ideal openings, and the verifier checks each claim against its run's fold. With ideal openings, a prover with `Q` queries makes it accept a run that `verify` rejects in the clear with its slice of `W` with probability at most `Q · error` (Lean `StackFinalSound`). With Akita's openings the bound is `Q · error + εAkita` (Lean `StackFinalRealSound`). Runs that `verify` accepts in the clear pass their folds, and their witnesses and the honest values satisfy `Relation` and every claim's check (Lean `StackFinalComplete`).
- **The IVC theorem.** Lemma 17 takes a final proof with a decider part, a decider, its extractor and an error `δ`, as DR-021 generalized it on branch `claude/compression-fuzz` (`1e99e6b`), and its bound is `n ε + δ` (Lean `IVCLemma17`). DR-021's `δ` was a share of uniform coins drawn after the claim. Fiat-Shamir's prover sees its challenges before it names the proof, so `δ` here bounds the share of the adversary's own tapes on which the decider accepts and the extracted witness fails (`DeciderSound`). The final check in the clear has `δ = 0` for every adversary, so `V1StackKnowledge` is that instance of the same theorem. A prover with `Q` queries becomes an adversary whose tape is the experiment's draws, uniform over a finite type, on which an event's share is its probability (Lean `Spec.IVC.Scheme.Experiment`). So C3's bound is `δ = Q · error`, and each run's knowledge error is `L ε + Q · error`, its extractor the witness of the run's slice of `W` (Lean `StackFinalKnowledge`). With Akita's openings, a false history of a run has probability at most `L ε + Q · error + εAkita`, plus the share of the extraction's collisions of the state hash and Module-SIS solutions (Lean `StackFinalRealKnowledge`), as SuperNeo's `FinalHistory.real_soundness` bounds its own (read). At v1, up to 128 runs with v1's shapes give `64 ε + Q / 2^120`, and `64 ε + Q / 2^120 + εAkita` with Akita's openings (Lean `V1StackFinalKnowledge`).
- **What stays a hypothesis.** (A1), `AkitaKnowledge` and `Closed`, with admission and efficiency abstract as before. The argument's premises at each run's bound are hypotheses too (`CompressSetup.Fits`). They are Rust's layout, which Lean does not model. The verifier's matrix part is proved since unit C4b. Each run's matrix weights are the `Matrices.form` of its private CCS on cells, as the ported verifier's factored rows (`stackRows`, `stackForm`), and they equal C3's earlier weights at `0^6 ‖ r` (`stackForm_zero`). The verifier's matrix part is the ported `matrixPass` over those rows, so the ported `matrixPass_spec` proves `MatrixSpec` (`matrixSpec_stackVerifier`). It is the pass that unit C7b's Rust verifier makes over each run's private cells outside column 0 (read, `crates/protogalattice/src/compress/weights.rs`).

## Measured

**The planner.** Akita's planner binary, gen_schedule_artifacts, built in release at Akita's revision, with one final group (V) and two precommitted groups (the key, then W), as SuperNeo's `scripts/akita_schedules.sh` runs it (measured, 2026-11-18):

| Key, W, V variables | Time | Result |
|---|---|---|
| 30, 26 to 27, 28 | 270 s | byte for byte SuperNeo's key30.aks, SHA-256 `b71861d2…` |
| 31, 27, 28 | 1,481 s | schedule file of 17,569 B |
| 33, 29, 30 | 2,138 s | schedule file of 17,601 B |

The planner is deterministic, so unit C7 pins the 2^31 file's hash and anyone can regenerate it.

**The opening.** A throwaway harness calls Akita's API as SuperNeo's `crates/ns-compress/src/akita/prover.rs` and `verifier.rs` do. It commits the key (`18 × 2^(k−5)` cells), W and V with random values (W's in `[−8192, 8192]`), opens all three in one batched proof, and verifies it. On SuperNeo's small 2^20 schedule it verifies with a 71,033 B proof. Measured, 2026-11-18, one run each:

| | key 2^30, W 2^26, V 2^28 | key 2^31, W 2^27, V 2^28 |
|---|---|---|
| commit the key (once per size) | 0.82 s | 5.93 s |
| commit W and V (each final proof) | 0.68 s | 0.75 s |
| batched opening | 1.41 s | 1.76 s |
| proof | 75,709 B | 76,567 B |
| each commitment | 471 B | 471 B |
| verification | 5 ms | 6 ms |
| peak resident set | 12.1 GB | 18.1 GB |

The peak includes the harness holding each polynomial twice while it converts it. The values are random, not a run's witness. The verifier reuses the prover's setup, so deriving Akita's setup from its seed, as a real verifier does, is not timed.

**Real runs.** Units C7b and C8 measured what this section's opening left open: the argument on a run's witness, an argument that three runs share, and the verifier deriving Akita's setup from its seed. The runs fold Lean's `F′` at `2^20` with v1's key. The three runs are the reference application after one step, an application with private inputs after two and a counter after three. Measured once each, 2026-11-19, by the ignored release tests in `crates/protogalattice/src/tests/compress_argument.rs` (C7b) and `compress_final.rs` (C8):

| | one run | three runs, one argument |
|---|---|---|
| the argument alone (C7b) | 85,682 B | 96,209 B |
| the compressed final proof, the last folds included (C8) | 113,023 B | 178,142 B |
| compress (C8) | 5.7 s | 18.2 s, with paging |
| verify, deriving Akita's setup (C8) | 56 ms | 179 ms |
| peak footprint of the process (C8) | 24.6 GB | 46.8 GB, 31.8 GB of it resident |

## Alternatives

- **`2^19` with SuperNeo's 2^30 schedule.** It works as is (measured above), but it halves the app columns per step, to about 427,000 from 951,053 (inferred; Lean), and doubles F′'s share of a step.
- **Keep `2^22` with a 2^33 schedule.** It plans (measured), but proving needs an estimated 50 to 80 GB (inferred).
- **Akita's 128-bit setting.** About 10 KB smaller (read, against the planner), with our own schedules and a joint decision with SuperNeo. The owner kept SuperNeo's.
- **Prove Akita's knowledge soundness in Lean.** About 18 Akita-specific results over 37 pages of the paper's soundness, on top of a model of 39 pages of protocol (read, the paper's sections 4 to 10 and appendices D and E). It stays open below.
- **One argument per run.** Each run keeps its own W, V and Akita opening, about 81 KB each (computed from the measured opening and commitments and the inferred sum-checks above). A shared argument has one opening for all its runs, and its error grows by `1/|K|` per run (Lean `CompressStackError`). At three runs one shared proof is 178,142 B, against 339,069 B for three proofs of one run (measured, Real runs; computed).
- **Another commitment scheme.** A survey of the owner's ePrint library found no post-quantum scheme on a standard assumption with smaller proofs at this field. Greyhound and LaBRADOR are the same size class with 32-bit code only and an ℓ2 norm with slack. Hash-based schemes that run over this field are 4 to 94 MB. FRI, STIR and WHIR need a smooth subgroup that q lacks (DR-022).

## Units

Each unit ends in a check that passes, and the next starts only after it does.

| Unit | Content |
|---|---|
| C1 | Lean: every nonzero element with `‖c‖∞ < √(q/2)` is a unit of `F_q[X]/(X^d + 1)` for d = 64 to 2048. Done, 2026-11-18: target `AkitaRingUnits` |
| C2 | Lean: SuperNeo's compression libraries, game and algebra, ported with attribution. Done, 2026-11-18: the compression layer, 26 files of SuperNeo's `Spec/Compression` at `b4e170d` (`Lib/`, `Game/`, `Foundations/Polynomials/` and `Verifier/`, 4,945 lines, measured with `wc`), unchanged except for names and imports, with `expect_mem` public for its audit. Dropped: `fieldOrder`, `production_error_lt`, `production_rust_error_lt` and `error_le_production`, which state SuperNeo's production instance. Targets `LogUpSound`, `SumCheckGameSound`, `StateRestorationSound`, `CompressionKeyReduction` and `CompressionSoundness` |
| C3 | Lean: the claim relation of the stacked accumulator, the verifier model, and its soundness bound with ideal openings. Done, 2026-11-19: `Exec/Stack/Compress.lean` and `Exec/Stack/CompressError.lean` (958 lines, measured with `wc`). Each run is one claim of the ported model, which stays unchanged, and N runs share one argument. A claim has its run's private CCS and bound, and the runs share the Ajtai key. `L = 4` lookup challenges is the least number at 120 bits, and one argument takes up to 128 runs. Targets `CompressStackSound`, `CompressStackDecide`, `CompressStackComplete`, `CompressStackGame` and `CompressStackError` |
| C4 | Lean: the named assumption, the final verifier's soundness with Akita, and `V1StackKnowledge` with the compressed final proof through Lemma 17's `n ε + δ`. Done, 2026-11-19: `Spec/IVC/Scheme/Experiment.lean`, `Exec/IVC/StackFinal.lean` and `Exec/IVC/StackFinalKnowledge.lean` (947 lines, measured with `wc`), and Lemma 17 with a decider part, a decider and its error `δ`. `AkitaKnowledge` is the named assumption. The compressed final verifier is one game over `k` runs, sound with `Q · error` and, under the assumption, `Q · error + εAkita`. Each run's knowledge error is `L ε + Q · error`, at v1 `64 ε + Q / 2^120` for up to 128 runs. The proof in the clear is the instance `δ = 0`. `MatrixSpec` stays a premise. Targets `StackFinalSound`, `StackFinalRealSound`, `StackFinalComplete`, `StackFinalKnowledge`, `StackFinalRealKnowledge` and `V1StackFinalKnowledge` |
| C5 | v1's largest step `2^20`: `Params`, the targets that state `ℓ₁ ≤ 22`, `vectors/params/v1.json`, SPEC.md, DR-026 and DR-027. Done, 2026-11-18: `Params.v1` has `m = 2^20`, every v1 target states `2^20` alone, and `pgl-stack-package` emits no other size |
| C6 | Prototype: logUp against Akita's digit checks at `2^20`, prover time and size; the record takes the result. Dropped, 2026-11-19 (Claude): Akita's own digit checks would sit under the named assumption, moving the norm proof out of our Lean, while logUp is proved (C2, C3) and its cost is in the measured opening |
| C7a | Rust: Akita behind the default `compress` feature, its boundary from `ns-compress`, the schedules and the committed key. Done, 2026-11-19: Akita and Jolt's field crate at their pins, the workspace at Rust 1.99.1, `deny.toml` with their crates and git sources, schedules for one to four runs and a small test schedule with their hashes pinned, and our key from DR-011's seed committed with its verification key pinned at 2,073 B; committing the 2^31 key took 4.1 s at a 10.6 GB peak (measured, once) |
| C7b | Rust: the sum-check, the norm argument and each run's claim from C3, the prover and the verifier for several runs, the error bits as C3's. Done, 2026-11-19, in `8a07c00`: `compress::prove` and `compress::verify` run SuperNeo's argument at `b4e170d` on C3's claims, one per run at the point `0^6 ‖ r` with `L = 4`, every ported file naming its source, and the verifier makes the matrix pass over each run's private cells. `layout::error_bits` is Lean's `error_params`, 121.08 bits for one run, and a layout below 120 bits is refused. At `2^20`, one run's argument is 85,682 B, proved in 4.9 s and verified in 75 ms, and three runs' is 96,209 B, proved in 19.7 s with paging and verified in 174 ms (measured, once each) |
| C4b | Lean: `MatrixSpec` discharged with the ported `matrixPass_spec`, by stating each run's matrix weights in the cell form Rust's verifier pass reads (C7b). Done, 2026-11-19: `Exec/Stack/Compress.lean`, `Exec/IVC/StackFinal.lean`, `Exec/IVC/StackFinalKnowledge.lean` and two test modules (230 lines added and 82 removed, measured with `git diff --stat`). Each run's private CCS is written on cells as factored rows with slots of width 1 (`stackRows`), and its matrix weights are their `Matrices.form` (`stackForm`), equal to C3's earlier weights at `0^6 ‖ r` on every lane (`stackForm_zero`). The verifier's matrix part is the ported `matrixPass` over those rows, one group per run (`stackVerifier`), and `matrixPass_spec` gives `MatrixSpec` for it (`matrixSpec_stackVerifier`). `CompressSetup` holds the column point's variables and `V`'s zeros in place of the verifier's data, and `Fits` no longer takes `MatrixSpec`. Targets `CompressStackGame` and `V1StackFinalKnowledge` no longer take it, and the fingerprints of C3's and C4's eleven targets moved |
| C8 | The final proof's wire format (DR-017), DR-018's final verifier, SPEC.md, the IVC vectors and their checker. Done, 2026-11-19, in `5ab0c82`: `compress_stack_ivc` and `verify_stack_ivc_compressed`, the bytes of wire kind 10 beside kind 9, a strict decoder that takes the runs' keys and steps from the caller, the verifier in the order of Lean's `CompressSetup.game`, SPEC.md section 4.7 and Algorithm 6, and `vectors/compressed/`, the 64-step reference run compressed alone in 112,944 B with 51 cases, which `compressed_check.py` checks up to the argument. At `2^20`, one run's compressed final proof is 113,023 B, compressed in 5.7 s and verified in 56 ms, and three runs of three applications share one of 178,142 B, compressed in 18.2 s with paging and verified in 179 ms (measured, once each) |
| C9 | An end-to-end test of DR-029's flow: several runs with different app circuits, each proved, compressed alone and together, serialized, read back and verified, with per-phase timings. Done, 2026-11-19: `crates/protogalattice/examples/transaction/`, whose `prove` is a client that proves three runs of three applications at `2^20`, compresses each alone and the three together, and writes the bytes, the pinned verification key and the runs' statements, and whose `verify` is a node that reads them in a fresh process. `check.py` runs both and requires the node to reject the shared proof with one byte flipped and accept the rest. Over two runs, each run's setup took 5.8 to 6.0 s, its proving 1.4 to 4.6 s for one to three steps and its compression alone 4.3 to 4.8 s, to 113,018 to 113,042 B. The shared proof is 178,142 B, against 339,087 B for the three alone, compressed in 16.6 to 17.4 s. The node verifies it in 91 ms and each run's own in 29 to 33 ms. The client's maximum resident set was at most 36.7 GB and the node's 1.3 GB (measured) |

## Open

1. **Dependencies, decided 2026-11-18.** `crates/DESIGN.md` listed the product's dependencies as `sha3`, `subtle`, `zeroize`, `aarch64-dit` and `getrandom`, a rule Claude sessions wrote during earlier hardening. The owner allowed more ("we definitely can do more than 5 outside lib"). Unit C7 adds Akita's crates, Jolt's field crate and rayon at pinned revisions, extends `deny.toml` to them, and raises the workspace's minimum Rust from 1.88, with CI on 1.95.0, to 1.99.1, which Akita needs.
2. **Akita's Fiat-Shamir proof is in the classical random-oracle model only** (read, ePrint 2026/1983 Theorem 3.10 and section 14). The quantum random-oracle model is the paper's main open gap.
3. **Akita is version 0.1.0 and unaudited** (read, its README and SECURITY.md).
4. **A Lean proof of Akita's knowledge soundness**, which would turn the named assumption into a theorem. It could be shared with SuperNeo, whose Lean assumes the same statement.
5. **Akita's verifier does not build for wasm32** (measured, 2026-11-19): `akita-params` computes `1usize << 52`, which overflows a 32-bit `usize`. Our builds without the `compress` feature still check for `wasm32-unknown-unknown` and `wasm32v1-none`. A browser verifier needs a fix in Akita.

## Sources

- Akita: ePrint 2026/1983, revised 2026-10-15 (read, the owner's library), and its code at `d50f700` (read).
- SuperNeo: its code at `b4e170d` (read). `crates/ns-compress/src`, `crates/nightstream/src/lifecycle/bounded_depth`, and the Lean `formal/nightstream-fprime/NightstreamFPrime/Spec/Compression` and `Export/BoundedDepth/FinalVerifier.lean`.
- This project: DR-017, DR-018, DR-021 (branch `claude/compression-fuzz`), DR-022, DR-026, DR-027; Lean `Spec/IVC/Scheme/StackV1.lean`, `Exec/Stack/Decide.lean`, `Exec/IVC/StackKnowledge.lean`, `Exec/Stack/Compress.lean`, `Exec/Stack/CompressError.lean`.

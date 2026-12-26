# DR-043: Compressing the two lattice slot witnesses of variant R

Status: **Proposed**, 2026-12-26, pending the owner's acceptance and cryptographic review. Nothing here is implemented in Rust. Lean states the compressed slot check, proves its knowledge with ideal Akita openings, its knowledge with Akita's openings under DR-028's named assumption stated for this game, its completeness at the level of the claims, and both at the deployed instance with 9 and with 10 children. It proves no probability for the deployed scheme of variant R, with or without this argument (DR-041, section 8). The record concerns the two-slot scheme, which is outside deployed v1 (DR-027 governs v1).

The record marks where each claim comes from. "Lean" means the named declaration in `formal/` proves it. "Computed" means arithmetic on stated numbers. "Measured" means a run that DR-028 records. "Read" means the cited paper or file says it. "Inferred" means this record derives it and nothing checks it.

## Summary

The deployed final proof of variant R holds one witness for each lattice slot, `2^20` ring elements of 64 coefficients each. The two are 134,217,728 elements of `ℤ_q`, `2^30` bytes at 8 bytes an element (Lean, `rSlotWitnessElems`). This record puts one compression argument in their place: DR-028's argument, unchanged, with one running claim and one table for each slot.

| | |
|---|---|
| What each slot witness must satisfy | DR-030's relation `LaneAccRel` for the slot: the opening `A w = cm` under the one key of rank 17, the equation `∑_a pow_a(β) row_a(u, Ŷ, w) = e` at the accumulator's carried point, and `‖w‖_∞ ≤ limit K d` at the slot's depth `d`, exactly (Lean, `slot_final_check_relation`) |
| The bound | `limit K d = (K + 1 + d) · 128`. At the cap 64 it is 9,472 with 9 children and 9,600 with 10 (Lean, `slot_bound_by_depth`, `V1RSlotCompression`, `V1RSlotCompressionTen`) |
| The field of the carried point | The quadratic extension `F_q[u]/(u^2 − 2)`, of `q^2` elements, which is the field of DR-028's argument. The degree-4 extension is the hash accumulators' field and the lattice final check does not read it (Lean, `finalCheck_iff`, `Fq2.card`; section 4) |
| The argument | One, for both slots: two running claims, each with a table, and no fresh claim. `W` has `2^28` cells, the two witnesses on `2^26` each (Lean, `slotLayout`, `slotLayout_wellFormed`) |
| Error of one draw | Below `2^−121` (Lean, `slot_compression_error`, `slot_error`). DR-028's number does not cover these shapes (section 2) |
| Knowledge, ideal openings | A prover with `Q` queries makes the verifier accept a running instance whose slices of `W` fail the two-slot final check with probability at most `Q / 2^121` (Lean, `slot_compression_knowledge_ideal`) |
| Knowledge, Akita's openings | At most `Q / 2^121 + εAkita`, under `AkitaKnowledge` for this game (Lean, `slot_compression_knowledge`). `εAkita` has no number and is a term of its own |
| Completeness | At the level of the claims: the honest values satisfy the argument's relation and every check (Lean, `slot_compression_complete`) |
| What the final proof loses | 134,217,728 of at most 419,573,410 elements with 9 children, which leaves at most 285,355,682, about 2.126 GiB (computed from Lean's `V1RProofSize` and `rSlotWitnessElems`). The rest is the hash accumulators' deciders, which this record does not touch |
| What it gains | The argument's bytes. Not measured at this shape. Estimated at 92 to 104 KB, above the live benchmark's 75 to 80 KB (section 5) |
| What else it still holds | The last fold, the instances, pending lists, tail certificates and the hash accumulators with their witnesses (section 6) |

## Problem

- **The final proof of variant R is not small.** An accepted proof holds at most 419,573,410 elements with 9 children, about 3.126 GiB (Lean, `V1RProofSize`; DR-041). Two parts make almost all of it: the hash accumulators' decider witnesses, 285,212,672 elements (Lean, `rFinalElems`), and the two lattice slot witnesses, 134,217,728.
- **The lattice part has a known answer.** DR-028 compresses the single-lane final check with Akita, and its Lean is generic in the number of claims, their bounds and the layout (read, `Implementation/Folding/Lane/Computation/Compress.lean`). This record restates it over the two-slot final check. The hash part is another record's subject.

## Decision

### 1. The relation

The two-slot final check `LaneTwoSlotIVC.finalCheck` asks that both depths are within the cap and that `laneDecide` accepts each slot's accumulator with its witness at the bound `Params.TwoSlot.limit K d`, where `d` is the slot's depth in the schedule (read, `Spec/IVC/Scheme/TwoSlotV1.lean`). `laneDecide` decides DR-030's relation `LaneAccRel`. So for every instance, with no hypothesis beyond the instance's own fields:

> the final check accepts exactly when both depths are within the cap and each slot's witness opens the slot's commitment under the key, has infinity norm at most `limit K d`, and satisfies the linear equation at the accumulator's carried point (Lean, `finalCheck_iff`, claim `slot_final_check_relation`).

The norm is checked exactly, not up to slack. `limit K d = (K + 1) · 128 + 128 · d = (K + 1 + d) · 128` (Lean, `limit_eq`). It grows with the depth, so at depths within the cap it is at most `limit K 64`: 9,472 with 9 children and 9,600 with 10 (Lean, `limit_le_cap`, `limit_le_ten`; the two values by `decide` in `v1RSlotCompression` and `v1RSlotCompressionTen`). The design study's reading, `(K + 1 + d) · 128` and at most 9,472 at 9 children, is right.

### 2. What of DR-028 applies

- **The claim-level theorems apply unchanged.** `claims_decide`, `claims_complete` and `claimCheck_honest` are stated for any number of claims, any bound for each and any layout. Each slot's claim is a running claim of the lane accumulator, as each run's is in DR-028 after DR-033.
- **The number does not.** `CompressLaneError` is stated for claims of at most `2^25` cells and a table bound of at most 8,192. A slot has `2^26` cells and a bound of up to 9,600. `error_le_shapes` restates the same formula at any cell count `2^C`, table bound `B`, claim count `N` and span `2^S`, and `slot_error` evaluates it at `C = 26`, `B = 9600`, `N = 2`, `S = 27`: below `2^−121` (Lean). The lookup term dominates: `2 · ((2^26 + 19201) / q)^4` is about `2^−151`, and the terms over `q^2` are 122 in all, about `2^−121.07` (computed).
- **One argument serves both slots.** The two claims share `W`, the key and the challenges, as DR-028's runs share one argument. Two arguments would pay two Akita openings, about 76 KB each (measured, DR-028), for nothing.
- **No fresh claim.** `RAccepts` runs the last fold and decides the folded running instance, so the argument has two running claims with tables and no Π_CCS on a last fresh instance. This differs from DR-033's item 6, where the single-lane compressed proof has no last fold.

### 3. The compressed slot check

`SlotCompression.game` is one public-coin game in DR-028's verifier model. The prover names the lattice running instance. If its depths are within the cap, the unmodified `Compression.Verifier.game` runs with the claims' parameters at those depths (table bound `slotBound`, the slot's private CCS, the slot's lane layout, the one key), and the verifier then checks each claim's values against its slot's accumulator (`Checks`). The statement comes before `W` because a running claim's point is fixed by its accumulator.

- **Knowledge with ideal openings.** For a setup that fits with error at most `ε` at all depths within the cap (`Premises`), a prover with `Q` queries in the state-restoration experiment makes the verifier accept an outcome that is not `Clear` with probability at most `Q · ε` (Lean, `SlotCompression.sound`). `Clear` says that the two-slot final check accepts the outcome's running instance with the witnesses that `W` holds on the two slices. The extractor reads `W` and does not rewind.
- **Knowledge with Akita's openings.** Under `OpeningKnowledge S.game winsOf SlotForged Q εAkita`, each real prover wins with probability at most `Q · ε + εAkita` (Lean, `SlotCompression.real_sound`). The hypothesis is the body of DR-028's `AkitaKnowledge` at this game: `Lane.AkitaKnowledge` is typed to the single-lane setup, so it cannot be applied to the slot game by name. It is the same assumption about Akita, made for one more game, and `TRUST.md` lists it so.
- **The error stays separate.** Akita's extractor rewinds the prover in the classical random-oracle model (read, ePrint 2026/1983, Theorem 3.10). `εAkita` is therefore a computational term and not a share of the permutations that DR-041's bounds count. No theorem here adds it to a permutation-query bound.
- **The bridge to `RAccepts`.** `VariantR.CompressedAccepts` is `RAccepts` with the slot argument's result in the proof's decider part in place of the two witnesses, and with the requirement that the result is an accepted outcome for the lattice running instance that the last fold returns. A claim that it accepts has slot witnesses with which `RAccepts` accepts it, or its slot result is `SlotForged` (Lean, `compressedAccepts_witnessed`, claim `slot_compression_accepts_witnessed`). This is a case split on a field of the claim and has no probability: `CompressedAccepts` reads the slot result from the proof and does not run the game's verifier. `real_sound` bounds `SlotForged` as an event of the game's own experiment, for a prover of the game; no theorem bounds the chance that an adversary of `CompressedAccepts` writes a forged result into a claim. That needs a final verifier defined by running the argument's verifier, which is not stated. The certificate part and its checks are untouched.
- **Completeness.** For a running instance that passes the two-slot final check with witnesses `Ws`, and a `W` that holds them on the claims' slices, the honest values satisfy the argument's `Relation` and pass every check (Lean, `SlotCompression.complete`). At the deployed instance `slotTable` is such a `W` for `slotLayout`, so the statement is not vacuous (Lean, `slotTable_holds`, inside `RSlotCompression`).

### 4. The field of the carried point

The lattice accumulator of the two-slot IVC is `LaneAccC (RqC q N) (Fq2 q r) …`. Its carried point and the claim's challenges are in `Fq2 q r = F_q[u]/(u^2 − r)`, the quadratic extension, with `r = 2` at the deployed instance and `q^2` elements (Lean, `Fq2.card`, stated inside `RSlotCompression`). That is the field of DR-028's argument and of Akita's configuration here (read, DR-028, section 3). Variant R's degree-4 extension `Fq4` is the type parameter of `VariantR`, the field of the hash accumulators and their certificates. `finalCheck` does not mention it (read, `Spec/IVC/Scheme/TwoSlotV1.lean`, `TwoSlotR.lean`). No adaptation is needed, and none is made.

### 5. Sizes at v1

- **The setup.** `rSlotSetup`: coefficient slots `binEquiv 6`, 4 lookup challenges, 5 row variables for the key's 17 rows, a column point of 2 variables, and the layout `slotLayout`: the light slot's witness on cells `[0, 2^26)`, the refresh slot's on `[2^26, 2^27)`, each table's counts on `2^15` cells from `2^27`, in a `W` of `2^28` cells, with key blocks of `2^20`. It is well formed for bounds of at most 9,600 and fits at all depths within the cap with error at most `2^−121` (Lean, `slotLayout_wellFormed`, `rSlotSetup_premises`).
- **The targets.** `V1RSlotCompression` (9 children, bound 9,472) and `V1RSlotCompressionTen` (10 children, bound 9,600), both `AtDeployed`: at the deployed parameter list, seed and tags, for all circuits, blocks, lane layouts and lane words (Lean, `tests/V1R/TwoSlotRSlotCompression.lean`).
- **What leaves the proof.** 134,217,728 elements, `2^30` bytes (Lean, `rSlotWitnessElems`).
- **What enters it is not a theorem.** DR-028's argument sizes are measurements: 85,682 B for one run and 96,209 B for three runs in one argument, at a step of `2^20` (measured, DR-028, "Real runs"). The slot argument has two claims of twice that size, a `W` of `2^28` cells and the key of `17 · 2^26` cells, which pads to `2^31` (computed). DR-028's planner ran at key `2^31` with `W` at `2^27` and at key `2^33` with `W` at `2^29`, not at `W = 2^28` (measured, DR-028). Lean carries no size for Akita's bytes.
- **Estimate: 92 to 104 KB, above the 75 to 80 KB of the live benchmark.** The live Starstream create submits 77,698 B (measured, `crates/pgl-starstream/live/README.md`, "Whole-run smoke sample"; DR-037). That proof takes DR-034's direct path: six one-step lanes, no norm table, and a single-group Akita opening of a `W` of `2^24` cells alone. The slot claims are running claims with an exact norm bound, so they take the general path with `V` and the lookup, which is DR-028's 85,682 B for one claim. A second claim adds between 5.3 KB (computed from DR-028's three runs against one) and 17.5 KB (measured for a run on the general path with its instances, DR-037, "Runs of several steps", so an upper end), and `W` at `2^28` against `2^27` adds under 1 KB (inferred from DR-028's opening, 858 B for doubling the key and `W`). The batched opening of the key, `W` and `V` is 76,567 B of it and does not shrink with the claims (measured, DR-028). So one argument for both slots does not meet 75 to 80 KB as the general path is measured today, and two arguments would be about twice as far (inferred).

### 6. What the final proof still holds

Besides the argument and the public inputs, an accepted deployed final proof holds the following, at 8 bytes an element (Lean, `rProofBound`, `rFinalElems`, `VariantR.latticeBound`, `VariantR.kindElems`; the bytes and the differences computed).

| Part | Elements | Bytes |
|---|---|---|
| Two lattice accumulators, 1,980 each (`laneAccLen`) | 3,960 | 31,680 |
| The schedule: the kind and two depths | 3 | 24 |
| The last fresh instance: kind, commitment of `17 · 64`, `2w = 8` public elements | 1,097 | 8,776 |
| The last fold's proof, the longer kind: 9 children, 10 children | at most 11,672, 12,900 | 93,376, 103,200 |
| The running instance's side state, 26, and the exported statement, 12 | 38 | 304 |
| Pending public inputs, at most 64 of 8 for each kind | 1,024 | 8,192 |
| Tail certificates, at most one of 62,360 for each kind | 124,720 | 997,760 |
| Two hash accumulators of 248 | 496 | 3,968 |
| Two hash accumulator witnesses of `(2^25 + 2^21) · 4` | 285,212,672 | 2,281,701,376 |

The first five rows are 16,770 elements with 9 children, 134,160 B. The last four are the certificate part, 285,338,912 elements. A light last fold is 6,080 B. This record removes none of them.


## Alternatives

- **One argument for each slot.** Rejected: two openings for no gain (section 2).
- **A claim list that depends on the schedule.** The claim count is fixed at 2 with the map `slotAt`, and only the table bound depends on the depths. A layout for each depth pair would be `65^2` layouts. One layout sized for the largest bound serves all (Lean, `slotLayout_wellFormed` at bounds of at most 9,600).
- **A new named assumption for the slot game.** Rejected. The hypothesis is written as `OpeningKnowledge` at the game, which is what `AkitaKnowledge` unfolds to, so no new name hides that it is the same assumption.
- **Opening coordinate-wise over the base field.** Not needed (section 4).

## What Lean proves, and what it does not

Proved, with no hypothesis beyond those stated (`#audit_axioms` reports `propext`, `Classical.choice` and `Quot.sound` alone):

| Claim (`Claims/TwoAccumulator/SlotCompression.lean`) | Statement |
|---|---|
| `slot_final_check_relation` | Section 1's equivalence |
| `slot_bound_by_depth` | The bound's value, its growth with depth, and at most 9,600 for at most 10 children |
| `slot_compression_knowledge_ideal` | `Q · ε` with ideal openings |
| `slot_compression_knowledge` | `Q · ε + εAkita` under the hypothesis `akita` |
| `slot_compression_accepts_witnessed` | The bridge to `RAccepts`: a case split on the slot result that the claim holds, with no probability |
| `slot_compression_complete` | Completeness at the level of the claims |
| `slot_compression_error` | `Premises (1 / 2^121)` at v1's shapes for a well-formed layout |

Limitations:

1. **Defence in depth, not a soundness theorem for variant R.** The one probability theorem of variant R, `V1RIdealSound`, has no hypothesis on the lattice fold and does not read the lattice final check (DR-041). So nothing proved about variant R weakens or strengthens with this argument. The deployed scheme has no probability statement at all (`OpenSecurity.two_slot_recursion_transfer`).
2. **`AkitaKnowledge` is assumed for one more game.** No number bounds `εAkita`. Akita's Fiat-Shamir proof is in the classical random-oracle model only, its extractor rewinds, and Akita is unaudited (read, ePrint 2026/1983, Theorem 3.10 and section 14; DR-028, Open).
3. **The game's bound is in the state-restoration model with ideal openings**, as DR-028's is. `CompressedAccepts` holds the game's result, with `W`, in the proof, where the prover wrote it. `VariantR.finalGame` is the verifier that runs the argument: its result is the run's, and `slot_compression_run_knowledge_ideal` and `slot_compression_run_knowledge` bound by `Q · ε` and `Q · ε + εAkita` the probability that it accepts a claim that `RAccepts` rejects (Lean; `V1RSlotCompressionRun`, `V1RSlotCompressionRunTen` at `2^-121`). Use those in place of the bridge. It is a model and not a wire format, and no theorem bounds the size of a compressed proof.
4. **Completeness of the run has an error.** `slot_compression_run_complete` proves that some prover of `finalGame` is accepted with probability at least one less `Verifier.completenessError`, the density of the lookup challenges that meet a table value plus that of the challenges with no row point (Lean). The error is not zero, since the honest prover has no inverse at such a challenge, and no number bounds it here. `slot_compression_complete` remains completeness at the level of the claims.
5. **The layout is a hypothesis of the general theorems.** `Premises` is proved for `rSlotSetup`. Rust's layout is not modelled and does not exist yet.
6. **The bridge gives slot witnesses, not a valid run.** What `RAccepts` gives in turn is DR-041's subject.
7. **The specialization.** The slot game is stated for instances with `N = M = 2^ℓ₀` and coefficient slots `binEquiv ℓ₀`, as the lane compression claims require. The deployed instance meets it by `rfl`.

## Ways this could be wrong, for a reviewer

- `SlotForged` quantifies over all slot witnesses, and `Clear` over the slices of `W`. The real theorem bounds `SlotForged`, the weaker event, as DR-028 does. Check that this is the event Akita's theorem can deliver for a committed `W`.
- The argument is run after the last fold. Check that the transcript order in an implementation binds the lattice running instance before `W` is committed, as the game's first move does.
- `slot_error` is the formula's value for 2 claims. If an implementation adds claims (for example the fresh instance), the number must be recomputed with `error_le_shapes`.

## Open

1. **The argument's size against the 75 to 80 KB of the live benchmark.** The estimate is above it (section 5), because the slot claims need the norm table and so the three-group opening. No design here closes that gap.
2. **Measure the argument at this shape**: an Akita schedule for key `2^31`, `W` `2^28` and the matching `V`, and the proof's bytes and prover memory. DR-028's peak at key `2^31` was 18.1 GB with `W` at `2^27` (measured).
3. **Rust**: the wire format, the layout and the verifier in the game's order.
4. **Everything in section 6** remains in the proof. Another record covers the hash accumulators' deciders.
5. **A Lean proof of Akita's knowledge soundness** (DR-028, Open, item 4) would discharge the hypothesis here too.

## Sources

- Akita: ePrint 2026/1983 (read), as DR-028 cites it.
- This project: DR-028, DR-030, DR-033, DR-041. Lean: `Spec/IVC/Scheme/TwoSlotRSlotCompression.lean`, `Proofs/IVC/Scheme/TwoSlotRSlotCompression.lean`, `Claims/TwoAccumulator/SlotCompression.lean`, `tests/V1R/TwoSlotRSlotCompression.lean`; and, read, `Spec/IVC/Scheme/TwoSlotV1.lean`, `Spec/IVC/Scheme/TwoSlotR.lean`, `Implementation/Folding/Lane/Computation/Compress.lean`, `CompressError.lean`, `Decide.lean`, `Implementation/IVC/Verifier/Final.lean`.

## Revision history

- **A final verifier that runs the argument, 2026-12-26.** `CompressedAccepts` reads the argument's result from the claim, so the bridge of section 3 is a case split with no probability. `VariantR.finalGame` runs the slot argument's verifier against the prover and accepts on its own result. Lean proves its knowledge with ideal openings and under `OpeningKnowledge`, and its completeness with the exact error of the compression verifier's game (`Claims/TwoAccumulator/CompressionRuns.lean`: `slot_compression_run_knowledge_ideal`, `slot_compression_run_knowledge`, `slot_compression_run_complete`; limitations 3 and 4). `CompressedAccepts` and its theorems are kept.

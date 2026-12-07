# DR-027: Stacked claims, one claim per instance after the merged sum-check

Status: **Proposed**, 2026-11-17. The owner asked for it on 2026-11-16: "can we shrink the claims then?", then "yes, price it. also anything that we implement needs to have a Lean verification (this also applies for stuff that it's already there and you notice it)" and "proceed with Lean first". The Lean-first phase is done on branch `stacked-claims` (`5563b12` to `4e8a05c`, units U1 to U13 under "What Lean proves"). Lean proves the stacked step and the stacked refresh complete and special sound on trees, the binding route's count, extraction backwards over both runs and v1's numbers, beside today's step, and did not refute the design. On 2026-11-17 the owner gave the go-ahead for the rest: "proceed with all". **Amended** 2026-11-17 by the owner's decision to drop DR-020's refresh from v1: "no, 65 steps is enough, drop the refresh". It reverses the owner's request of 2026-11-10 that DR-020 records ("we need the refresh so we dont have a 64 fold cap limit"). v1 is the light fold alone, in one slot: an accumulator takes at most 64 light folds, so an IVC run has at most 64 steps, since a run of `n` steps takes `n` folds, the last in the final proof (DR-018, item 1). The cap is 64 steps, not the quote's 65, and the owner was told on 2026-11-17 ("Dropping the refresh"). The owner kept v1's largest size at `2^22` the same day: "lets keep 2^22 for now". **Progress**, 2026-11-18. Phase A, the executable stacked step and its circuits, is done (`7e08c71` to `298be38`), and so is B1, the stacked IVC and `F′` in one slot at v1 (`902062b` to `b656361`), both on branch `stacked-claims` beside today's step ("What Lean proves"). B2a, the stacked step's vectors (`a7fe42f`), and B3a, Rust's stacked light step (`9381f94`), are done too. A cutover replaces the rest of the old Phases B and C: Stage A, units A0 to A7, beside today's step, then Stage F, units F1 to F6, the flip ("The plan"). A0 updated this record, and A1 deleted the stacked refresh on 2026-11-18. When the cutover lands, this record amends DR-002 (what a v1 step is, and the cap), DR-007 and DR-008 (the patterns, their tags, the accumulator digest and the known answers), DR-015 (the claims, the fold's rows and the accumulator), DR-017 (the accumulator's body and the bundles), DR-018 (`F′`'s verifier, the IVC with one slot, and its item 6, the cap) and DR-026 (the shape table's claim rows and `t`), and it supersedes DR-020 and DR-024 for v1. DR-024's 14 children were aligned with SuperNeo, which keeps its own refresh. Unit F3 edits those records. Until then they describe today's step. This record takes up DR-015's alternative "Stacking" in another form: ring multipliers after the sum-check, not two more sum-check variables. An agent on another model reviewed it (The review). An outside human review, DR-015's open item 2, stays the owner's call. Not confirmed with the paper's authors. **Flipped**, 2026-11-18. Stage A is done (`3e8044d` to `dff7836`), and F1 to F3 landed as one commit. Rust's IVC is the stacked one in one slot, at most 64 steps, and Rust's step is the stacked one. Rust's refresh and today's Rust step are deleted, and the conformance, hash and fuzz crates run on the stacked vectors. The documents F3 names state the stacked step: DR-002, DR-007, DR-008, DR-015, DR-017, DR-018 and DR-026 each record the amendment, and DR-020 and DR-024 are superseded for v1. **F6**, 2026-11-18: `vectors/params/v1.json` and the paper checks state the stacked step, and `v1_security.py` derives κ = 18 from the light chain's bound ("Dropping the refresh"). **F4**, 2026-11-18: today's executable step, refresh and two-slot IVC are deleted from Lean, with their exporters, vectors and checkers. **F5**, 2026-11-18, closes the cutover: DR-015's step, DR-020's refresh and DR-014's two-slot chain are deleted from `Protocols/` with their `Params` definitions and their targets, and v1's numbers are restated at the stacked step ("The plan"). **Amended by DR-028**, 2026-11-18: v1's one size is `2^20`, not `2^22`, so the stacked step spends 221 units over `E`, its proof is 5,696 bytes and its accumulator 1,540 field elements (Lean `V1StackKnowledgeErrors`, `V1StackSizes`). The figures below at `2^22` are this record's at its date.

**Amended by DR-031**, 2026-11-20. v1's κ is 16, so the accumulator is 1,412 elements of `F_q`, not 1,540, and the sizes that hold κ move with it (DR-031). This record's figures at κ = 18 are as computed then.

**Amended by DR-030**, 2026-11-21, the owner's acceptance of that day ("yes accept DR-030, start H2 through H7"). Every reading is through ct, the carried point is the whole r' of 6 + l_hi coordinates, and the accumulator is 1,490 elements of F_q at κ = 17 and 2^21 (DR-030, section 3). Lean, the vectors and Rust follow as DR-030's units H2 to H6 land.

The record marks where its claims come from. "Lean" means a theorem or target on branch `stacked-claims` proves it, on `propext`, `Classical.choice` and `Quot.sound` only. "Computed" means the `paper/checks` cost model printed it at v1's shape; for the stacked step that model ran in a working copy until unit F6 put it in the repository's scripts on 2026-11-18. "Inferred" means this record or the planning pass of 2026-11-17 derives it and nothing checks it. "Read" means the cited file says it. "Measured" means a run of the code timed it, with the run named where it is cited. Stage A's unit A1 deleted the stacked refresh's Lean on 2026-11-18 ("Dropping the refresh"). Its "Lean" citations, in the picture and sections 6, 8 and 9, name what branch `stacked-claims` proved before then, in the branch's history. The sections written before the flip call DR-015's step, v1's until 2026-11-18, "today's step"; F4 and F5 deleted it.

## The decision in one picture

```
                        today (DR-015, DR-026)          stacked (this record)
after the sum-check     each instance sends its         each instance sends 6 values v_k ∈ E
at r' = (r'_lo, r'_hi)  5 claims Y_l ∈ R ⊗ E,           of one shared reading family
                        10 ring elements                verifier draws λ⃗ ∈ E^3
                                                        each instance sends 1 claim Ŷ ∈ R ⊗ E,
                                                        2 ring elements: Ŷ = Σ_l G_l · Y_l
verifier                final check on the claims       ct(Ŷ) = Σ_k eq(λ⃗, bits k) · v_k
                                                        final check on the values
fold (DR-001, d = 1)    10 rows, t = 4                  2 rows, t = 1
accumulator carries     Y: 10 ring elements             Ŷ: 2 ring elements, G by its generators
                                                        r'_lo, λ⃗, μ: 14 elements of E

light proof, 2^22       15,488 B                        5,952 B                 Lean
accumulator             2,220 elements of F_q           1,544                   Lean
refresh proof, 2^22     211,072 B                       149,536 B               Lean
light step error        236 + 23 units, 2^−120.12       239 + 4, 2^−120.10      Lean; bits computed
refresh error, 2^22     250 + 37 units, 2^−120.03       253 + 18, 2^−120.017    Lean; bits computed
permutations per fold   651                             440                     computed
F′ rows, 2^20           135,363                         94,148                  Lean
chain's MSIS bounds     25,164,800 and 18,775,296       unchanged               Lean
```

Units are over `E` then over `C`. Without the refresh ("Dropping the refresh") the refresh rows go, and v1's largest Module-SIS bound is the light chain's 16,777,216.

## Problem

- **The claims are most of a step's proof.** At `2^22` a light proof is 15,488 bytes: 3,200 of rounds, 10,240 of the two instances' claims and 2,048 of `F` (Lean `V1Sizes`). Each instance sends `s + 1 = 5` claims in `R ⊗ E`, 10 ring elements.
- **The claims set the fold's size.** The fold has `(s + 1)ν = 10` rows, so `t = 4`: `F` is 4 ring elements, `σ` and `δ` have arity 10, and the step spends 23 units over `C` (Lean `V1KnowledgeErrors`).
- **The accumulator carries them.** Its 5 claims and its `β` are 896 of its 2,220 elements (Lean `V1Sizes`). A light fold makes 651 permutations at `2^22` (computed, DR-008).
- **The refresh pays them 15 times.** A refresh proof is 211,072 bytes at `2^22`: 129,024 of the children's commitments and 76,800 of the 15 inputs' claims (Lean `V1RefreshSizes`).
- **The final check reads 6 values.** It reads the fresh input's claims through 5 values and the accumulator's through 1 (Lean `mergedFinalL_eq_finalV`). The claims are sent whole only so that the fold can make them exact.

## Decision

### 1. The readings

A reading is a coefficient functional of an instance's claims, `read_C(Y) = Σ_l Σ_{t<D} C_{l,t} Ŷ_{l,t}` for vectors `C_l ∈ E^D` (Lean `readCf`). DR-015's final check reads `s + 2 = 6` of them (Lean `mergedRead`, `mergedCf`, `readCf_mergedCf`):

- `ct(ê(r'_lo) · Y_0)`, the witness claim's, for `NC`;
- `θ(Y_l)` for the 4 matrices, `l = 1, …, s`, for `F`;
- `Σ_l μ_l ct(ê(r'_lo) · Y_l)`, the accumulator's one weighted reading, with `μ_l = Σ_a K̃_{νl+a}(r'_lo) ẽ_a(r'_hi)` (Lean `accWt`).

`finalV` is the final check on values: it reads the fresh input's first 5 and the accumulator's last (Lean `finalV`, `mergedFinalL_eq_finalV`). Both instances use this one family, so that they share the multipliers of section 2.

### 2. The stacked claim

After `r'` each instance sends the 6 values `v_k` of its readings. The verifier draws `λ⃗ ∈ E^3`, since `3 = ⌈log₂ 6⌉`, and places reading `k` at the point `bits(k) ∈ {0,1}^3` (Lean `binBits`). The multipliers are

`G_l = Σ_k eq(λ⃗, bits(k)) · C_{k,l} ∈ E^D`,  `l = 0, …, s`,

that is `G = stackCf binBits (mergedCf r'_lo accWt) λ⃗` (Lean `stackMult`, `stackCf`). Each instance sends one claim `Ŷ = Σ_l G_l · Y_l ∈ R ⊗ E`, 2 ring elements (Lean `stackClaim`). The verifier checks, for each instance,

`ctR(Ŷ) = Σ_k eq(λ⃗, bits(k)) · v_k`,

and runs the final check on the values. The round checks are DR-015's.

### 3. The ring twist

One claim carries readings of two kinds, `ê(r'_lo)` and `θ`'s `(3^t)_t`, because of a ring twist. A ring twist is a map `tw : Z_q^D → R` with `ct(tw(c) · p) = Σ_{t<D} c_t p_t` for every `p ∈ R` (Lean `RingTwist`). A vector `C ∈ E^D` acts on `R ⊗ E` as the multiplier `Σ_c e_c tw(coord_c ∘ C)`, and `ct` of the product is `Σ_t C_t ŷ_t` (Lean `twR`, `mulCoord`, `ctR_mulCoord`, `ctR_sum_mulCoord`). So `ct(Ŷ) = Σ_k eq(λ⃗, bits(k)) read_k(Y)` (Lean `ctR_stackClaim`). v1's twist is `negaTwR` on `Z_q[X]/(X^64 + 1)` (Lean `negaRingTwist`, `cf_negaTwR_mul`). It is SuperNeo's Lemma 6 stated in `R` (read, `Implementation.Folding.Stack.Twist`).

### 4. The fold

The claim is exact for a witness when `Ŷ = Σ_l G_l · X_l(u, w)`, with `X_l(u, w)` claim `l` of `w` at `r'_hi`. That is `ν = 2` rows, `coord_a(Σ_l G_l · X_l(u, w)) − Ŷ_a`, linear in `(u, Ŷ, w)` with no constant term (Lean `stackRow`, `stackRowPoly`, `stackRows_eq_zero_iff`, `totalDegree_stackRowPoly_le`). DR-001's fold at degree 1 folds them with `t = ⌈log₂ ν⌉ = 1`. `σ` and `δ` have arity 2, `α_f` 2 and `c` 2, and `F` is one ring element. Both instances use one `G`, so the fold of their claims is the claim of the fold. The output carries `r'_hi`, `G` and `Ŷ_0 + c Ŷ_1`, with DR-015's `cm*`, `β*`, `e*` and `u*` (Lean `stackStepOut`, `stackStepAccepts_out`).

### 5. The accumulator

The accumulator is `(cm, r, G, Ŷ, β, e, u)`, with one claim `Ŷ` at the carried point `r` under the multipliers `G`, and `β ∈ R^t` at `t = 1` (Lean `StackAccInst`). A witness satisfies it when `A w = cm`, `‖w‖∞ ≤ γ` and `Σ_a pow_a(β) row_a(u, Ŷ, w) = e` (Lean `StackAccRel`). The all-zero accumulator holds at `w = 0` with any point and multipliers (Lean `stackAccRel_zero`).

It carries `G` by its generators, `r'_lo ∈ E^6`, `λ⃗ ∈ E^3` and `μ ∈ E^5`, 28 elements of `F_q`, in place of 10 ring elements of claims. That is 1,544 elements in all, 2,156 with `G` as data, against 2,220 (Lean `V1StackSizes`). The next step's verifier rebuilds `G` from them.

The front end reads an accumulator only through one linear equation in its witness, `Σ_i ω_i X_i(u, w) = c_0` (Lean `AccLin`). The stacked accumulator is one: `ω_{νl+b} = Σ_a pow_a(β) mulCoordCoeff(G_l, b, a)` and `c_0 = e + Σ_a pow_a(β) Ŷ_a` (Lean `StackAccInst.toLin`, `stackAccEq_iff_lin`, `mergedValidL_stack_iff`). So DR-015's sum-check runs on it unchanged.

### 6. The refresh

v1 drops the refresh ("Dropping the refresh"). Stage A's unit A1 deleted the Lean of the stacked refresh this section describes on 2026-11-18, F4 deleted DR-020's executable side and F5 its Protocols, both on 2026-11-18 ("The plan"). Here DR-020's refresh changes as the light step does. After the refresh sum-check the fresh input and each of the 14 children send the 6 values of the shared family, then one claim each under the same `G` (Lean `stackRefreshAccepts`). The readings are linear, so the parent's last reading is `Σ_j 2^j v_{j,s+1}`, and no reading reads a slack (Lean `readCf_recomb`, `mergedRead_recomb`). The final check is `finalV` on the fresh input's values and the parent's last reading, plus `θ eq(r', α) Σ_j θ^j NC(v_{j,0})` (Lean `refreshFinalV`, `refreshFinalL_eq_refreshFinalV`). The fold of the 15 inputs onto the zero accumulator runs on the 2 stacked rows, with each input's slack read from `x` (Lean `refreshRowPolyOf`, `stackRefreshStepOut`). A refresh proof is 149,536 bytes at `2^22`: 129,024 of the children's commitments, 3,200 of rounds, 16,800 of the 15 inputs' values and claims, and 512 of `F` (Lean `V1StackSizes` before A1, which took the refresh's figures out of it).

### 7. The transcript and the parameter words

The order is the Lean model's: the values after `r'`, then `λ⃗`, then the claims, then `σ` (Lean `StackPath`, `StackStepProver`). After the last round's `sum/r`, the light pattern becomes (read, `Implementation.Folding.Stack.Computation.Step`; Phase A's unit A4 fixed the labels):

| Operation | Label | Count |
|---|---|---|
| absorb | `sum/values` | 24: the fresh input's 6 values of `E`, then the accumulator's |
| squeeze | `sum/lambda` | 3 of `E` |
| absorb | `sum/claims` | 256: `Ŷ_1`, then `Ŷ_0`. Today 1,280 |
| squeeze | `fold/sigma`, then `fold/delta` | 1 of `C` each |
| absorb | `fold/F` | 64. Today 256 |
| squeeze | `fold/alpha`, then `fold/c` | 1 of `C` each |

The pattern has 71 operations, against 69. The refresh pattern changes the same way: 180 elements of values for 15 inputs, `sum/lambda`, 1,920 elements of claims and 64 of `F`. The accumulator digest absorbs 1,544 elements, 129 permutations at rate 12, against 2,220 and 185 (Lean `V1StackAccDigest`, `V1StackSpongeCalls`, which also gives the 71 operations; the 69 and the refresh's figures inferred).

The parameter words do not change. `n = sν = 8` still fixes `s = 4` at `ν = 2`, hence the 6 readings, `ℓ₂ = 3` and `t = 1` (Lean `ccsMats`, `stackReads`, `stackLam`, `stackT`). The patterns change, so both tags change (DR-007, DR-008).

### 8. Soundness

**The tree.** In transcript order: DR-015's front end, then 2 values per coordinate of `λ⃗`, then `σ`, `δ`, `α_f` and `c` of arity 2 (Lean `stack_step_tree_extract`, `Params.v1.stackRoundList`).

**Extraction, in order** (Lean):

1. **`λ⃗`.** If an instance's values are not the true claims' readings, the check passes on at most `3 |S|^2` of the `λ⃗ ∈ S^3` (`card_stack_zeros_le`). On a tree with 2 children per coordinate, the values are the true readings (`eq_of_stack_tree`).
2. **The front end.** With true readings the final check on values is DR-015's on the true claims (`mergedFinalL_eq_finalV`), so the merged front end's soundness on the linear equation applies (`merged_sound_treeL`, `stack_sound_tree`, `stack_sound_tree_fresh`).
3. **The fold.** It makes the stacked claims exact on every path (`rowFold_sound_tree`). Every break is 0 or an `MSIS_{6Tγ}` solution, as on DR-015's step, and with none the openings are valid (`stack_step_tree_extract`, `stackCollision_spec`, `StackBindValid`). Path independence holds on every path of the front end (`StackPathIndependence`).

`stack_sound_tree` assumes exact claims. The step-level theorems discharge that, so they are the ones to quote.

**The light step's knowledge error.** 239 units over `E`, DR-015's step's 236 and 3 for `λ⃗`, and 4 over `C`, against DR-015's 23. `Er` is between `238/2^128` and `240/2^128`, about `2^−120.10`, against DR-015's `2^−120.12` (Lean `V1StackKnowledgeErrors`). The tree has `2^41 · 3 · 5^6 · 9^22` leaves, between `2^126` and `2^127`; DR-015's had between `2^129` and `2^130` (Lean). At other sizes the step spends DR-015's units plus 3 (inferred from `stack_count`, which adds `ℓ₂` at any size). Its hypotheses hold at v1 (Lean `V1StackStepNonVacuous`).

**The binding route.** The openings are fixed and the paths counted. `λ⃗` adds `ℓ₂ = 3` units to the front end's count (Lean `stack_count`), and the fold on 2 rows adds `(ν − 1 + t)|C|^2` triples (Lean `stack_count_inexact`, `stack_step_bind_count`). The fraction is `(ν + t)/|C| + (236 + 3)/|E| = 3/|C| + 239/|E|` (Lean `stack_bindError_eq`), within `Spec.Parameters.Binding`'s budget of `U ≤ 255` units. The threshold `239/q² + 23/5^64 + 2^−121` is between `2^−120` and `23/(8 · 2^121)`, about `2^−119.48`. The extractor makes fewer than 349 expected calls, against DR-015's 347, and every win is valid openings or an `MSIS_{6Tγ}` solution (Lean `stack_bind_extractor`, `V1StackBindArithmetic`). v1's claim rests on this route, as it did on DR-015's step.

**The refresh, before it was dropped.** Stage A's unit A1 deleted the stacked refresh on 2026-11-18, and v1 has none ("Dropping the refresh"). Before then Lean proved its knowledge error `(55 + 9ℓ₁)/q² + 18/5^64` below `2^−120` from `2^18` to `2^22`, 253 of the 255 units at `2^22` against DR-020's 250, and 262 units at `2^23`; its breaks were `MSIS_{8Tγ}` solutions, and its chain's MSIS bound was 25,164,800 (Lean `V1StackRefreshErrors`, `StackRefreshBindValid`, `V1StackBoundedChain`, in the branch's history before A1). The two-unit margin was a question for the owner until the refresh was dropped.

**The chain.** A v1 run is at most 64 light folds from the zero accumulator. Every node's collision is 0 or an MSIS solution with bound at most `v1.chainMSIS = 16LT²B = 16,777,216`, the largest node's being 12,484,608, and with no break the extracted witness is in `StackAccRel` with every fresh opening valid, on the instance `(κ, m, N, q, β) = (18, 2^22, 64, q, 16777216)` (Lean `V1StackFoldChain`, `StackChainExtraction`, `StackChainNodes`). Its hypotheses hold at v1, and the run's budget `64 · 128 · (2 − 1) = 8192` is exactly `Params.v1.foldOut` (Lean `StackChainNonVacuous`).

**Completeness.** The honest step is accepted at every `c ∈ C`, and its output is in `StackAccRel` at `γ + T(b − 1)` with `e* = 0` (Lean `stack_step_complete`). Honest runs are accepted on every schedule the cap allows, from the zero accumulator (Lean `run_complete_zero`, `StackScheduleComplete`, `StackHonestChainAccepts`).

### 9. Sizes and recursion

| At v1 | Today | Stacked | Source |
|---|---|---|---|
| Light proof, `2^22` | 15,488 B: 3,200 rounds, 10,240 claims, 2,048 `F` | 5,952 B: 3,200 rounds, 192 values, 2,048 claims, 512 `F` | Lean `V1Sizes`, `V1StackSizes` |
| Accumulator | 2,220 elements | 1,544 (2,156 with `G` as data) | Lean |
| Refresh proof, `2^22` | 211,072 B | 149,536 B | Lean `V1RefreshSizes`, `V1StackSizes` |
| Poseidon2 permutations per light fold, `2^22` | 651 | 440 | computed |
| `F′` rows and own columns, `2^20` | 135,363 and 135,291, two slots | 94,148 and 94,077, one slot | Lean `StackFPrimeSized` |
| The application's own columns and rows, `2^20` | 465,214 and 493,595 | 951,053 and 954,420 | Lean `StackFPrimeV1` |

The planning pass inferred about 95,000 rows for `F′`. Lean counts 94,148 at `2^20`: the guard's 10, two digests of 129 Poseidon2 calls each, 38,700, the stacked verifier's 53,282, the scaling's 1,540, two state hashes' 600 and 16 rows of checks (Lean `stackFPrime_v1_sized`; read, `Proofs.FPrime.Stack.Size`; computed at `2^20`). The stacked verifier is 23,108 rows smaller than today's light verifier, though it rebuilds `G` and checks `λ⃗` (Lean `StackVerifierV1`).

## Dropping the refresh

On 2026-11-17 the owner dropped DR-020's refresh from v1: "no, 65 steps is enough, drop the refresh". v1 is the light fold alone. It has one slot, an accumulator takes at most 64 light folds, and an IVC run has at most 64 steps: a run of `n` steps takes `n` folds, the last in the final proof (DR-018, item 1). The cap is 64 steps, not 65, and the owner was told on 2026-11-17. DR-018's cap (its item 6) comes back. DR-024's 14 children no longer concern ProtogaLattice: they were aligned with SuperNeo, which keeps its own refresh.

**What goes.** Stage A's unit A1 deleted the stacked refresh's Lean on 2026-11-18: `Protocols/Stack/Refresh*`, `Exec/Stack/Refresh*`, `Exec/Circuit/StackRefresh*` and `Exec/Refresh/Lin.lean`, which only it imported, with their tests, their targets (`V1StackRefreshErrors`, `V1StackBoundedChain`, `V1StackRefreshProofLen`, `StackRefreshVerifierV1`) and the refresh's figures in `V1StackSizes`. F1 deleted Rust's refresh in the flip. F4 deleted today's refresh in Lean's executable layer on 2026-11-18, `Exec/Refresh/*` and `Exec/Circuit/Refresh*`, with `vectors/refresh/` and `refresh_check.py`, and F5 deleted `Protocols/Refresh/*` the same day, with `V1RefreshErrors`, `V1RefreshNumbers`, `RefreshSplit`, `RefreshFrontEnd`, `RefreshStepComplete`, `RefreshStepTreeSS`, `SlotChainNodes`, `SlotChainExtraction`, `SlotChainNonVacuous`, `V1BoundedChain` and `Params.refreshRoundList` ("The plan"). B1 built the IVC and `F′` in one slot. No stacked light module imports a refresh module, and B1's modules reach no refresh, two-slot or `Exec.IVC.V1` module (read, B1's commits). Outside the refresh, only today's IVC (`Exec.IVC.V1`, `Exec.IVC.Complete`), `F′` (`Exec.Circuit.FPrimeV1`) and its CCS (`Exec.Circuit.StepCCS`) import one (read, the imports).

**What stays.** The light fold, the stacked light step (sections 1 to 5 and 7), one slot, the cap of 64 light folds, and the stacked light chain, `StackChain.extract`, with its v1 bound `V1StackFoldChain`, of `V1FoldChain`'s form (B1).

**The step's numbers.** The refresh set three of v1's limits: the largest size `2^22`, where it spent 253 units; the chain's Module-SIS bound, 25,164,800 at a refresh node; and κ = 18 at the 120-bit ADPS16 quantum target shared with SuperNeo (DR-012, DR-024). Without it the stacked light step and its chain set them.

| Size | Units over `E` | Over `C` | `Er` | At most `2^−120` | `U ≤ 255` | Source |
|---|---|---|---|---|---|---|
| `2^22` | 236 + 3 = 239 | 4 | `2^−120.10` | yes | yes | Lean `V1StackKnowledgeErrors`, `V1StackBindArithmetic` |
| `2^23` | 245 + 3 = 248 | 4 | `2^−120.05` | yes | yes | computed |
| `2^24` | 254 + 3 = 257 | 4 | `2^−119.99` | no | no | computed |

The units are Lean's formula, today's `mergedUnits 6 ℓ₁ 2 7` plus 3 for `λ⃗` (`stack_count`). `Er` is `v1_security.py`'s product on the rounds of `Params.v1.stackRoundList` at `2^ℓ₁`, and at `2^22` it gives Lean's 239 units and bounds (computed; the script asserts the three rows since F6). At `2^23` the binding route's threshold is about `2^−119.45` and the extractor makes fewer than 358 expected calls, within the 365 that `V1BindArithmetic` proves for every `U ≤ 255` (computed; Lean).

**The chain's numbers.** In a run, a node with `j` folds below it needs `MSIS_{6T(γ_max + jT(b − 1))}`, and the extracted witness has bound `γ_max + LT(b − 1)` (`StackChain.extract`). At v1's `T = 128`, `b = 2` and `γ_max = Params.v1.foldOut = 8192`, a run of 64 folds needs 12,484,608 at its first node and extracts at 16,384 (Lean `V1StackFoldChain`). These are today's run's numbers. Every node is within `Params.v1.chainMSIS = 16LT²B = 16,777,216` (Lean `V1FoldChain`), v1's chain instance `(18, 2^22, 64, q, 16777216)` (Lean `V1MSIS`). Without the refresh that is v1's largest Module-SIS bound, against 25,164,800.

| Bound | κ | Default, `m = 2^22` | ADPS16 quantum, `m = 2^22` | Default, `m = 2^23` | ADPS16 quantum, `m = 2^23` |
|---|---|---|---|---|---|
| 12,484,608 | 17 | 165.96 | 126.41 | 161.21 | 121.90 |
| 12,484,608 | 18 | 177.17 | 137.00 | 171.86 | 131.97 |
| 16,777,216 | 17 | 161.77 | 122.43 | 157.03 | 117.93 |
| 16,777,216 | 18 | 172.70 | 132.77 | 167.68 | 128.00 |

The bits are the lattice estimator's at `3e48ef42` with Sage 10.9, in DR-012's convention, on a group added in a working copy of `msis_estimates.py`, and `msis_cost.py` gives the same bits to 0.01 (computed). The `2^23` figures at κ = 18 and 16,777,216 are `msis_estimates.json`'s "v1, chain" instance (read). At 12,484,608, κ = 17 meets the ADPS16 quantum target at both widths. At 16,777,216 it meets it on a key of `2^22` and misses it on `2^23`, with 117.93 bits, where κ = 18 gives 128.00. κ stays 18, the owner's choice of 2026-11-13 (DR-022), joint with SuperNeo, and it meets 120 bits in ADPS16 quantum at 16,777,216 on keys of `2^22` and `2^23` (computed, above). This record changes no parameter.

**κ's derivation since F6.** κ rests on the light chain's bound, 16,777,216. Unit F6 ran the lattice estimator, at `3e48ef42` with Sage 10.9 on 2026-11-18, at that bound for κ = 12 to 22 on keys of `2^22` and `2^23`, and `msis_estimates.json` holds the 22 instances (computed). `v1_security.py` derives κ from them and asserts each figure below:

| Key | Smallest κ at 120 bits: default | ADPS16 classical | ADPS16 quantum | κ = 17, ADPS16 quantum | κ = 18, ADPS16 quantum |
|---|---|---|---|---|---|
| `2^22`, v1's | 13 (120.05) | 16 (123.81) | 17 (122.43) | 122.43 | 132.77 |
| `2^23` | 14 (126.51) | 17 (129.94) | 18 (128.00) | 117.93 | 128.00 |

κ = 18 is needed on a key of `2^23`, whose figures bound v1's key of `2^22` from below. On v1's key κ = 17 meets all three models, and κ stays 18 there because the rank is joint with SuperNeo (DR-022, DR-024). The figures at κ = 17 and 18 are the table above's, and the rerun gave the six instances `msis_estimates.json` already held unchanged (computed).

**v1's largest size stays `2^22`.** The owner decided it on 2026-11-17: "lets keep 2^22 for now". The refresh's error set `2^22` (DR-026). Without it the stacked light step sets the limit, and the numbers show what a later change would allow. The step meets `2^−120` and `U ≤ 255` at `2^23` and misses both at `2^24` (computed, above). A largest size of `2^23` takes a key of `2^23` ring elements, where the figures above are exact rather than lower bounds, and at κ = 18 the chain's 16,777,216 gives 167.68 bits by default and 128.00 in ADPS16 quantum (computed). So `2^23` meets every 120-bit target at κ = 18. It widens `Params.v1`'s key, the shapes today's binding claim covers (`V1BindShape`, `ℓ₁ ≤ 22`) and the sizes Lean emits packages for, `2^18` to `2^22` (read, `step_security.py`).

## Alternatives

| Option | Light proof, `2^22` | Fold | Units over `E`, light and refresh at `2^22` | Evidence |
|---|---|---|---|---|
| A. Today's claims | 15,488 B | 10 rows, `t = 4` | 236 and 250 | Lean |
| **B. One claim, ring multipliers, `λ⃗ ∈ E^3` (this record)** | **5,952 B** | **2 rows, `t = 1`** | **239 and 253** | Lean |
| C. One claim, one `λ ∈ E` with powers | 5,952 B | 2 rows, `t = 1` | 241 and 255 | inferred |
| D. Two stacked claims per instance, `E`-scalar coefficients, no ring twist | 8,512 B | 4 rows, `t = 2` | not priced | inferred |
| E. DR-015's sum-check stacking | not priced | not priced | about 242 and 256 | inferred, estimated |

- **C** weights reading `k` by `λ^k`. Its check is a polynomial of degree 5 in `λ`, so 5 units. The refresh at `2^22` spends exactly 255, with no margin. B places the 6 readings on `{0,1}^3` and pays 3, with the same bytes.
- **D** has no twist. An `E`-scalar combination keeps a reading's functional, and the readings use two, `ê(r'_lo)` and `θ`'s, so each instance needs one claim for each. The proof is `3,200 + 192 + 4,096 + 1,024 = 8,512` bytes, and the fold has 4 rows and `t = 2`. B's twist (U1) saves 2,560 bytes and 2 rows.
- **E** adds sum-check variables over the stack `[M_1; …; M_s; I]` (DR-015, Alternatives). Its extra rounds were estimated at 6 units, so the refresh at `2^22` would spend about 256, beyond the 255-unit budget. It adds rounds to `F′`, and DR-015 left it unreviewed.
- **A** is 2.6 times B's proof and 1.4 times its refresh proof.

## The review

On 2026-11-17 an agent on another model (Sonnet) reviewed the design from the Lean on `stacked-claims` alone. It found no soundness break. It named four residual risks. Each has an answer:

1. **The transcript order.** The transcript must absorb the values and `r'` before `λ⃗`, and the claims before `σ`. The verifier must recompute `G′` from the path and never take it from the prover. In the model the types enforce both: `λ⃗` is part of the path after `r'` (`StackPath`), and `G′` is `stackMult` of the path. The executable step's agreement theorems state both (Lean `StackChallengeOrder`, `StackFSVerifyAccepts`, Phase A's unit A4).
2. **Uniform challenges.** The margin assumes uniform challenges in `E`. The stacked refresh, like today's (DR-020), takes its error from the tree's sum, with no binding-route count. Neither is new: today's errors are stated for uniform challenges, and today's refresh has had only the tree's sum since DR-020. F3 carries the first into `TRUST.md` for the stacked step. The second goes with the refresh: Stage A's A1 deleted the stacked one and F5 today's, both on 2026-11-18.
3. **Values that `finalV` does not read.** The accumulator's readings 0 to `s` and the fresh input's last reading are sent and checked against `λ⃗`, but `finalV` does not read them. They are 6 of the 12 values, 96 of the readings' 192 bytes, and the 3 units of `λ⃗` cover them (Lean `V1StackSizes`; inferred). They are the price of one `G` for both instances, which section 4 needs.
4. **Which theorem to quote.** `stack_sound_tree` assumes exact claims. Documents quote the step-level theorems, `stack_step_tree_extract` and `stack_bind_extractor` (section 8).

An outside human review stays the owner's call (DR-015, "What the owner decides", item 2).

## What Lean proves

Every theorem below is on branch `stacked-claims`, beside today's step. `lake build --wfail` passed with 3,238 jobs after U13 and 3,296 at `b656361`, passed with 3,279 after A1, and passes with 3,289 at `dff7836`, the end of Stage A (measured). The v1 targets are registered in `formal/STATUS.md`. Stage A's unit A1 deleted the stacked refresh's on 2026-11-18 ("Dropping the refresh"): U11a, U12, `Protocols.Stack.RefreshStep` of U11b and `V1StackRefreshErrors` of U13. They are in the branch's history.

| Unit | Commit | Modules | Main theorems |
|---|---|---|---|
| U1 | `5563b12` | `Implementation.Folding.Stack.Twist`, `Implementation.Folding.Stack.Nega`, `Foundations.Ring.Nega.Twist` | `RingTwist`, `ctR_mulCoord`, `ctR_sum_mulCoord`, `negaRingTwist`, `cf_negaTwR_mul` |
| U2 | `df8550e` | `Spec.Folding.Merged.FrontEnd`, `Merged.Batch`, `Merged.Count` | the front end at any `AccLin`: `merged_sound_treeL`, `merged_countL`; today's at `PointAccInst.toLin` (`mergedValid_iff_lin`) |
| U3 | `d17c0e7` | `Proofs.Folding.Merged.Fold`, `Merged.Bind` | the degree-1 fold on any rows of degree at most 1: `rowFold_out`, `rowFold_complete`, `rowFold_identity_at`, `rowFold_sound_tree`, `count_inexact` |
| U4 | `65597c0` | `Proofs.Folding.Stack.Reads` | `mergedRead`, `accWt`, `finalV`, `mergedFinalL_eq_finalV`, `stackCf`, `ctR_stackClaim`, `eq_of_stack_tree`, `card_stack_zeros_le` |
| U5 | `e447b05` | `Spec.Folding.Stack.Acc` | `StackAccRel`, `stackRows_eq_zero_iff`, `stackAccRel_zero`, `stackAccEq_iff_lin`, `mergedValidL_stack_iff` |
| U6 | `936c7c3` | `Spec.Folding.Stack.FrontEnd` | `stackAccepts`, `stackMult`, `ctR_of_stackRows`, `stack_complete`, `stack_sound_tree`, `stack_sound_tree_fresh` |
| U7 | `eb18b15` | `Spec.Folding.Stack.Step` | `stackStepAccepts_out`, `stack_step_complete`, `stack_bind_compare`, `stack_identity_at`, `stack_step_tree_extract` |
| U8 | `43219d8` | `Proofs.Folding.Stack.Count`, `Proofs.Folding.Stack.Bind` | `stack_count`, `stack_count_inexact`, `stack_step_bind_count`, `stack_bindError_eq`, `stack_bind_extractor` |
| U9 | `e7458f0` | `Proofs.Folding.Stack.Chain`, `Spec.Folding.Stack.Schedule` | `StackChain.extract_fold`, `StackChain.extract`, `run_complete`, `run_complete_zero` |
| U10 | `d09625f` | `Protocols.Refresh.FrontEnd` | the refresh's front end at any `AccLin`: `refresh_completeL`, `refreshValidL_of_rel`, `refresh_sound_treeL` |
| U11a | `c64065b` | `Protocols.Stack.RefreshFront` | `refreshFinalL_eq_refreshFinalV`, `stackRefresh_complete`, `stackRefresh_sound_tree`, `stackRefresh_sound_tree_fresh` |
| U11b | `a84ccce` | `Protocols.Refresh.Step`, `Protocols.Stack.RefreshStep` | the refresh fold on any rows: `rowRefreshFold_out`, `rowRefreshFold_complete`, `rowRefreshFold_star_tree`, `starExtract_spec`; `stack_refresh_step_complete`, `stack_refresh_step_tree_extract` |
| U12 | `4e8a05c` | `Protocols.Stack.RefreshChain`, `Protocols.Stack.RefreshSchedule` | `StackSlotChain.extract_refresh`, `StackSlotChain.extract`, `StackSlotChain.honestTree_accepts`, `StackSlotChain.honestTree_accepts_zero`; target `V1StackBoundedChain` |
| U13 | `d04bc58` | `Spec.Parameters.Profile`, `Spec.Parameters.Knowledge` | targets `V1StackKnowledgeErrors`, `V1StackRefreshErrors`, `V1StackBindArithmetic`, `V1StackSizes` |

**The generalizations keep today's statements.** U2, U3, U10 and U11b restated modules that today's step uses, for any linear accumulator equation (`AccLin`) or any rows of degree at most 1. Today's definitions are unchanged and equal their general versions at today's instance, and today's theorems keep their exact statements and follow from the general ones: U2's and U10's `formal/STATUS.md` fingerprints are unchanged, U3's `pointFold_…` theorems and `merged_count_inexact` are instances at `pointRowPoly`, and U11b's refresh theorems are instances at `pointRowPoly` and the refresh's fold (read, the commits' messages).

**Phase A, the executable step and its circuits** (`7e08c71` to `298be38`, 2026-11-17). Its units keep their commits' names; the cutover's Stage A ("The plan") numbers its own.

| Unit | Commit | Modules | Main theorems and targets |
|---|---|---|---|
| A1 | `7e08c71` | `Implementation.Folding.Stack.Computation.Twist`, `Implementation.Folding.Stack.Computation.Reads` | computable twins: `negaTwRC_eq`, `ctRC_eq`, `mulCoordC_eq`, `mergedCfC_eq`, `stackCfC_eq`, `stackClaimC_eq`, `finalVC_eq` |
| A2 | `8c996ae` | `Implementation.Folding.Merged.Computation.Verifier`, `Implementation.Folding.Merged.Computation.Prover` | the merged verifier and prover at any `AccLin`: `mergedHoldsL_iff`, `accWtC_eq`, `toSpec_mergedHonestLC` |
| A3 | `ff5d36d` | `Implementation.Folding.Stack.Computation.Acc`, `Exec.Stack.Verifier`, `Implementation.Folding.Stack.Computation.Prover` | `stackHolds_iff`, `toSpec_stackHonestC` |
| A4 | `999008c` | `Implementation.Folding.Stack.Computation.Step`, `Implementation.Folding.Stack.Computation.StepSpec` | `stackFsVerify_eq_some_iff`, `toStackAcc_stackOut`, `stackFsVerify_honest`; targets `StackFSVerifyAccepts`, `StackChallengeOrder`, `StackFSVerifyStep`, `StackFSHonest`, `V1StackProofLen`, `V1StackAccDigest`, `V1StackSpongeCalls` |
| A5 | `e8119fc` | `Exec.Stack.Decide`, `Exec.Stack.Run`, `Exec.Stack.RunSpec` | `stackDecide_iff`; targets `StackDecideIff`, `StackHonestRunDecide`, `V1StackRunDecide` |
| A7 | `e344112` | `Proofs.Circuits.Stack.Claims`, `Proofs.Circuits.Stack.Size` | the checks of `λ⃗` and of the values, and the multipliers, as gadgets |
| A8a | `24962bc` | `Implementation.Circuits.Stack.Weights` | `stackOmegaFC_sound`, `accWtFC_sound` |
| A8b | `298be38` | `Implementation.Circuits.Stack.Transcript`, `Implementation.Circuits.Stack.Final`, `Circuit.StackFold`, `Circuit.StackVerifier`, `Proofs.Circuits.Stack.VerifierSize` | `stackVerifierFC_sound`, `stackVerifierFC_complete_honest`; targets `StackTranscriptChallenges`, `StackVerifierCircuit`, `StackVerifierHonest`, `StackVerifierV1` |

These are the agreement theorems the old plan asked of Phase A. The twins equal the specification's functions. The executable verifier accepts exactly when `stackAccepts` does at the transcript's challenges, in review risk 1's order, and its output is `stackStepOut`. The honest step is accepted, the decider accepts exactly `StackAccRel`, and the circuit is sound and complete down to these. A6a (`c857049`), A6b (`8a47959`) and A9 (`71988cb`) built the stacked refresh's executable side and circuit before the owner dropped the refresh. Stage A's unit A1 deleted them on 2026-11-18.

**B1, the IVC and `F′` in one slot at v1** (`902062b` to `b656361`, 2026-11-17 and 18). The new modules reach no refresh, two-slot or `Exec.IVC.V1` module (read, the commits).

| Commit | Modules | Main theorems and targets |
|---|---|---|
| `902062b` | `tests.V1.StackChain` | target `V1StackFoldChain`: `StackChain.extract` at v1 with `t = 1`, nodes at most `6T γ(1) = 12484608`, within `chainMSIS = 16777216`, and the witness at `γ(d) = 8192 + (64 − d) · 128` |
| `9d8315c` | `Spec.IVC.Scheme.StackV1`, `Exec.IVC.StackTargets` | `StackIVC`, DR-018's one-slot IVC over the stacked step, and today's IVC targets stated for it |
| `a303183` | `Implementation.Circuits.Gadgets.Gadgets`, `Implementation.Circuits.Rows.Columns`, `Proofs.Circuits.Gadgets.GadgetSize`, `Proofs.Transcript.Encoding.SpongeOutput` | moves only: the generic pieces leave the modules F4 deletes |
| `8918efe` | `Exec.IVC.StackKnowledge`, `Exec.IVC.StackComplete` | generic in `F′`: targets `V1StackCircuitSound`, `V1StackFinalCheckRelaxes`, `V1StackStateHashBinds`, `V1StackVerifyAccepts`, `V1StackIVCComplete`, `V1StackIVCNonVacuous` |
| `c1b0ba5` | `Implementation.FPrime.Stack.Transition` | `stackFPrimeFC_sound`; target `StackFPrimeCircuit` |
| `0463e3f` | `Proofs.FPrime.Stack.Size` | `stackFPrime_v1_sized`, `stackFPrime_v1_fits`; target `StackFPrimeSized` |
| `3723330` | `Exec.Circuit.StackFPrimeCCS` | `stackFprime_encodes`; target `StackFPrimeEncodes` |
| `b3f1e4e` | `Exec.Circuit.StackFPrimeV1`, `Exec.Circuit.StackPackage`, `Proofs.Circuits.Assembly.ChainApp` | `v1StackFits_room`, `stackFprime_v1_encodes`; targets `StackFPrimeV1`, `V1StackAssembly` |
| `b656361` | `Exec.IVC.StackKnowledge`, `Exec.IVC.StackComplete` | `v1Stack_knowledgeSound`, `v1Stack_complete`; targets `V1StackKnowledge`, `V1StackComplete` |

`V1StackKnowledge` is `V1Knowledge`'s counterpart: IVC knowledge soundness at v1 in Lemma 17's shape, from `2^20` to `2^22`, for every block that fits, at the chain's bounds `γ(k) = 8192 + (64 − k) · 128` with Module-SIS solutions at 16,777,216, under (A1). `V1StackComplete` states that the honest final proof of every valid run of at most 64 steps is accepted.

**Proved by Stage A's unit A2** (`1b3b22a`, `5225f38`, 2026-11-18). The stacked counterparts of the targets today's documents pin: `V1StackBindKnowledge`, `V1StackStepTreeSS`, `V1StackBindShapes`, the twins' and gadgets' targets, and the step's completeness, fold, front end, batching, accumulator relation and chain (`StackStepComplete`, `StackFold`, `StackFrontEndComplete`, `StackBatching`, `StackAccRelation`, `StackChainExtraction`). DR-013's Fiat-Shamir assumption stays as it is.

**Proved by unit F7** (2026-11-18). The stacked run's model, its completeness and v1's non-vacuity, in `tests.V1.StackRun`: `StackChainNodes` writes the run out node by node, `StackHonestChainAccepts` and `StackScheduleComplete` accept the honest tree and every honest run under the budget, `StackChainNonVacuous` meets `StackChainExtraction`'s hypotheses at v1 on a run of 64 folds from the zero accumulator, and `V1StackStepNonVacuous` meets `V1StackStepTreeSS`'s and `V1StackBindKnowledge`'s at `ε = 1`. These five are the counterparts of `MergedChainNodes`, `MergedHonestChainAccepts`, `MergedScheduleComplete`, `MergedChainNonVacuous` and `V1StepNonVacuous`, which F5 deleted with DR-015's run. **F7b**, 2026-11-18, adds the two claims F7 found proved and audited as library theorems that no `def … : Prop` target stated. `tests.V1.MergedStep` gains `StackPathIndependence`, `MergedPathIndependence`'s counterpart for the stacked step over `stackCollision_spec`, `mulVec_stackExtract` and `stack_bind_compare`, stated last in its module so that `V1Conjugate` keeps the hoisted proofs its fingerprint covers. `StackScheduleComplete` gains `run_complete_zero`, the run from the all-zero accumulator that v1's runs start from (section 8, "Completeness"), as a sixth conjunct, which changes its fingerprint. Both targets are on `propext`, `Classical.choice` and `Quot.sound` only.

## The plan

The cutover, for the stacked light step in one slot. It replaces the old Phases B and C. The owner's rule that everything implemented has a Lean verification sets its shape: each executable definition comes with a theorem that it equals the specification above, and each circuit with soundness and completeness down to those theorems. Lean generates the circuit, and Rust loads Lean's package (DR-018).

**Done, beside today's step.** Phase A, the executable step and its circuits (`7e08c71` to `298be38`), and B1, the IVC and `F′` in one slot at v1 (`902062b` to `b656361`), are under "What Lean proves". B2a (`a7fe42f`) exports the stacked step's vectors, `vectors/stack_fs/` and `vectors/stack_run/`, and checks them with `stack_fs_check.py` and `stack_run_check.py`, a second verifier and final check written from this record. B3a (`9381f94`) is Rust's stacked light step, `crates/protogalattice/src/stack/`, which reproduces both.

**Stage A, beside today's step.** Every commit is green.

| Unit | Work |
|---|---|
| A0 | This record's update for the cutover. Done |
| A1 | Delete the stacked refresh: `Protocols/Stack/Refresh*`, `Exec/Stack/Refresh*`, `Exec/Circuit/StackRefresh*`, `Exec/Refresh/Lin.lean` and their targets. Done, 2026-11-18 |
| A2 | The stacked counterparts of the targets today's documents pin: the binding route's knowledge (`V1BindKnowledge`), the step's tree (`V1StepTreeSS`), the bind shapes (`V1BindShapes`) at 239 units, and the stacked twins and gadgets. Done, `1b3b22a` and `5225f38` |
| A3 | The stacked package's exporter, `vectors/stack_package/`. Done, `4149d63` |
| A4 | The stacked golden run, and `circuit/` on the stacked check. Done, `15e3bd7` |
| A5 | The moves that split out of today's modules what the stacked code still imports. Done, `dff7836` |
| A6 | Rust's preparation: the moves, the codecs for the stacked accumulator and bundle, and the stacked final check in the verifier's build. Done, `1620830` |
| A7 | Rust's one-slot stacked IVC, beside today's. Done, `c061bb5` |

**Stage F, the flip.**

| Unit | Work |
|---|---|
| F1 | Rust's IVC switches to the stacked one, and Rust's refresh is deleted. `ivc_vectors.rs` and `ivc_check.py` run with one slot and 64 steps. Done, 2026-11-18 |
| F2 | Today's Rust step is deleted, and the conformance, hash and fuzz crates switch to the stacked vectors. Done, 2026-11-18 |
| F3 | The documents: `SPEC.md`, the records this one amends or supersedes, `README.md`, `AUDIT.md`, `TRUST.md`, `vectors/README.md`, `crates/DESIGN.md` and `paper/recursion-costs.md`. Done, 2026-11-18 |
| F4 | Delete today's Exec, its exporters, vectors and checkers. Done, 2026-11-18: today's executable step, refresh, two-slot IVC and `F′` are deleted from Lean with their exporters and exes (`pgl-fs-vectors`, `pgl-run-vectors`, `pgl-refresh-vectors`, `pgl-golden`, `pgl-package`), `vectors/{fs,run,refresh,package}/`, the golden run and its rejections, and their checkers; `pgl-stack-golden` writes the golden circuit and setup, and the pieces the stacked targets use moved beside them |
| F5 | Delete today's Protocols step and refresh, their `Params` fields and their targets. Done, 2026-11-18: `Protocols/Merged/{Step,Chain,Schedule,Bind}` and `Protocols/Refresh/*` are deleted, with `tests/V1/{MergedRun,Refresh,RefreshChain,RefreshChainNonVacuity}.lean` and the targets of today's step (`V1Rounds`, `V1KnowledgeErrors`, `V1StepTreeSS`, `V1BindError`, `V1BindKnowledge`, `V1BindShapes`, `V1Sizes`, `V1FoldChain`, `V1ScheduleComplete`, `MergedStepComplete`, `MergedPathIndependence`), `Params.{stepRoundList,refreshRoundList,foldProofBits,accElems}` with today's knowledge-error and binding-route theorems, and `Params.aff_bind_knowledge`; `V1Numbers`, `V1StackSizes`, `V1BindArithmetic`, `V1FiatShamirErrors` and `Params.v1_sizes` are restated at the stacked step, `V1BindArithmetic` at 239 units, which changes 7 fingerprints; the stacked chain's library theorems move to `tests/V1/StackChain.lean`'s audit; ERR-PGL-015 and ERR-PGL-016 state the stacked figures |
| F6 | `params/v1.json` at the stacked numbers, the paper checks, with κ from the chain's bound ("Dropping the refresh"), and the errata. Done, 2026-11-18: `v1.json` (schema `v3`) carries the stacked step's knowledge error, binding numbers at 239 units and sizes; `poseidon2_params.py`, `recursion_costs.py`, `merged_costs.py`, `step_security.py`, `v1_security.py`, `msis_cost.py` and `field_embedding.py` price the stacked step, and `ExecDuplex.lean` and Rust's `poseidon2_reference.rs` reproduce the script's new known answers; `refresh_security.py`, `refresh_toys.py` and `merged_toys.py` are deleted; ERR-PGL-014 and ERR-PGL-017 state the stacked figures |
| F7 | The stacked counterparts of the five targets F5 deleted with DR-015's run, which the stacked step had none of. Done, 2026-11-18: F5 deleted `MergedChainNodes`, `MergedHonestChainAccepts`, `MergedScheduleComplete`, `MergedChainNonVacuous` and `V1StepNonVacuous`, so no target wrote out v1's run and none showed that the hypotheses of v1's soundness theorems can be met at v1; `tests/V1/StackRun.lean` adds `StackChainNodes`, `StackHonestChainAccepts`, `StackScheduleComplete`, `StackChainNonVacuous` and `V1StackStepNonVacuous`, each on `propext`, `Classical.choice` and `Quot.sound` only, the two non-vacuity targets with an `example` that feeds their hypotheses to `stackChainExtraction`, `v1StackStepTreeSS` and `v1StackBindKnowledge`; the eight modules that deferred the stacked step's decision record name this one, and `TRUST.md` says which key width each Module-SIS pair is at. F7b, 2026-11-18, adds the two claims F7 found proved and audited as library theorems that no target stated. `tests/V1/MergedStep.lean` gains `StackPathIndependence` over `stackCollision_spec`, `mulVec_stackExtract` and `stack_bind_compare`, last in its module so that `V1Conjugate` keeps the hoisted proofs its fingerprint covers, and `StackScheduleComplete` gains `run_complete_zero` as a sixth conjunct, which changes its fingerprint; both on `propext`, `Classical.choice` and `Quot.sound` only |

F1, F2 and F3 landed as one commit on 2026-11-18, so every document stays correct. No unit leaves tests red.

**Names.** The stacked names stay: `V1StackKnowledge`, `vectors/stack_fs/`, Rust's `stack::`. A deleted name goes to the REMOVED set of `doc_names.py`. Reusing today's names would silently change the meaning of about 20 dated records that cite them. This is Claude's decision of 2026-11-18.

## Cost

- **`F′`.** The verifier rebuilds `G` from its generators and checks `λ⃗`, and it is still smaller: 52,418 rows against 75,526 at `2^18` (Lean `StackVerifierV1`). `F′` in one slot is 94,148 rows and 94,077 own columns at `2^20`, against today's 135,363 and 135,291, and 95,016 and 94,945 at `2^22` (Lean `StackFPrimeSized`). `F′` alone fits from `2^17` (Lean `StackFPrimeSized`).
- **The application's room.** At `2^20` a block fits with at most 951,053 own columns and 954,420 rows, against today's 465,214 and 493,595 (Lean `StackFPrimeV1`, `v1StackFits_room`).
- **The step's time.** Rust's stacked step takes 2.5 to 2.9 ms against today's 2.9 to 3.3 ms on the vectors' small instances (measured, B3a, median of 21, `crates/protogalattice/src/tests/stack.rs`). One step of the one-slot IVC at `2^20` with the reference application takes 1.50 s (measured after F1 and F2, release, the median of three runs of steps 1 to 7, with another process holding one core, `crates/protogalattice/src/tests/stack_ivc.rs`).
- 96 bytes a step of values that only the `λ⃗` check reads (review risk 3).
- Phase A and B1 built a second executable step, its circuits, IVC and `F′` beside today's, and B2a and B3a its vectors and Rust step. Stage A's A1 deleted the stacked refresh's executable side and circuit, F4 today's executable step and refresh, and F5 their Protocols, all on 2026-11-18.
- Every tag, vector, package and wire body changes, and the Rust step and IVC are rewritten (B3a, Stage A's A6 and A7, F1, F2).

## What the owner decided

1. **Shrink the claims, with Lean.** 2026-11-16: "can we shrink the claims then?", then "yes, price it. also anything that we implement needs to have a Lean verification (this also applies for stuff that it's already there and you notice it)".
2. **Lean first.** 2026-11-16: "proceed with Lean first". Done, U1 to U13.
3. **The rest.** 2026-11-17: "proceed with all", given when the refresh's two-unit margin was raised. Phase A, B1, Stage A, the flip and F1 to F7 are done ("The plan").
4. **Drop the refresh.** 2026-11-17: "no, 65 steps is enough, drop the refresh" ("Dropping the refresh"). The cap is 64 steps, since the final proof makes a run's last fold (DR-018, item 1), and the owner was told on 2026-11-17. The refresh's two-unit margin no longer applies.
5. **Keep `2^22`.** 2026-11-17: "lets keep 2^22 for now". Without the refresh, `2^23` meets every 120-bit target at κ = 18 and `2^24` does not ("Dropping the refresh").

The work took three defaults that no recorded word of the owner's confirms:

- **The form.** `λ⃗ ∈ E^3` over one `λ ∈ E` (Alternatives, C), for 2 more units of margin at the same bytes.
- **The review.** An agent on another model reviewed the Lean. An outside human review is the owner's call.
- **The names.** The stacked names stay, and deleted names are listed as removed (The plan, "Names"). Claude's decision, 2026-11-18.

## Open

- **The Lean docstrings name "the stacked step's" record as to come.** The cutover's units that touch each module name DR-027.

## Sources

- Branch `stacked-claims`, `5563b12` to `4e8a05c` (2026-11-16 and 17): the modules in `formal/ProtogaLattice/Spec/Folding/Stack/`, the generalized ones in `Spec/Folding/Merged/` and `Protocols/Refresh/`, `formal/tests/V1/{Knowledge,Refresh,Binding,Profile,RefreshChain}.lean` and `formal/STATUS.md`.
- Branch `stacked-claims`, `7e08c71` to `b656361` (2026-11-17 and 18): Phase A, B2a, B3a and B1, in `formal/ProtogaLattice/Implementation/Folding/Stack/Computation/`, `formal/ProtogaLattice/Exec/Circuit/Stack*`, `formal/ProtogaLattice/Exec/IVC/Stack*`, `formal/tests/V1/StackChain.lean`, `vectors/stack_fs/`, `vectors/stack_run/` and `crates/protogalattice/src/stack/`.
- SuperNeo's Lemma 6 (`docs/SuperNeo.pdf.md`, lines 543 to 600), the twist's source (read, `Implementation.Folding.Stack.Twist`).
- DR-001, DR-002, DR-007, DR-008, DR-013, DR-015, DR-017, DR-018, DR-020, DR-024, DR-026.

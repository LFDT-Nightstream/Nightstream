# DR-046: A refresh step runs no application

Status: **Proposed**, 2026-12-27, pending the owner's acceptance and cryptographic review. Nothing here is implemented in Rust. Lean states the changed scheme, proves the step circuits sound and complete with it, proves knowledge soundness of the ideal scheme and of the ideal direct close for it and completeness of the ideal and the deployed ones, and proves that the measured dimensions satisfy the light circuit's bounds. A block with those dimensions fits if its `lane` columns are ternary. No block of those dimensions exists in Lean. The record concerns the two-slot scheme, variant R of DR-041 with the direct close of DR-044 and DR-045, which is outside deployed v1 (DR-027 governs v1).

The record marks where each claim comes from. "Lean" means the named declaration in `formal/` proves it. "Computed" means arithmetic on stated numbers. "Measured" means a run on the live benchmark reported the number. "Inferred" means this record derives it and nothing checks it.

## Summary

In variant R every step ran the application, whichever of the two step circuits ran it. The refresh circuit also verifies a certificate, so it is about eleven times the light circuit, and the application's block had to fit after it. The blocks of the live benchmark do not.

This record changes one thing. **A step that the refresh circuit runs carries no application step.** Its block is a fixed block of 4 rows that copies the state, called the rest block. The application's block now has to fit the light circuit alone. The scheme stays a true IVC: every step still folds the previous step's instance, and the refresh circuit still verifies its certificate.

| | |
|---|---|
| First block row and column, light circuit | 120,278 and 126,071 (Lean, `rDeployed_light`) |
| First block row and column, refresh circuit with 9 children | 1,374,051 and 1,445,848 (Lean, `rDeployed_refresh`) |
| Bounds | `2^26` rows, `2^21` columns, a key of `2^20` ring elements |
| Measured WASM block | 1,132,258 rows, 914,801 own columns: 771,720 on `lane` spans, 143,081 on `field` spans (Measured) |
| Measured interleaving block | 606,748 rows, 584,903 own columns: 393,842 on `lane` spans, 191,061 on `field` spans (Measured) |
| Before this record | Neither block fits the refresh circuit (Lean, `wasmShape_not_fits_refresh`, `interleavingShape_not_fits_refresh`) |
| After this record | The measured dimensions of each block satisfy the light circuit's bounds, and so do those of one WASM block and the interleaving block side by side with 16 more rows and columns (Lean, `shapes_fit_light`). A block with them fits if its `lane` columns are ternary (Lean, `ShapeFits.rStepFits`). No block of those dimensions exists in Lean |
| The benchmark's three runs | Two WASM blocks and the interleaving block side by side pass the column bound (Lean, `three_blocks_exceed_columns`). The joint shape holds one WASM block, so it covers the three runs only with a selector and one WASM circuit for both WASM runs (section 6). The selector's cost is not measured |
| Cost | One step in 66 runs no application, and about one more in every 4,225 (Computed, section 4) |
| Meaning of a claim of `n` steps | A valid run of the application of exactly `n − restCount cap base n` steps, and a claim has a run on the schedule exactly when it has that run (Lean, `IsApplicationRun`, `isHistory_application`, `scheduledRun_iff_application`). For the ideal scheme this is a bound: the share of the permutations on which the verifier accepts a claim whose extraction is not that run is at most the ideal error plus the share `ε` on which the extraction is a collision of a fixed sponge (Lean, `V1RIdealApplicationSound`). For the deployed scheme the reading rests on the open transfer, which is assumed and not proved (`V1RTransferGivesApplication`, `V1RDirectCloseTransferGivesApplication`) |

## Problem

- **The refresh circuit leaves too little room.** With 9 children its columns end at 1,445,839, and a block's own columns start at 1,445,848. The column bound is `2^21 = 2,097,152`, so 651,304 columns are left. The key holds `2^20 = 1,048,576` ring elements, and the circuit alone takes 926,246 of them (Lean, `rRestFits_nine`).
- **The WASM block passes the column bound.** Its 914,801 own columns would end at 2,360,649 (Lean, `wasmShape_not_fits_refresh`).
- **The interleaving block passes the key.** Its columns end within `2^21`, but its span layout after the refresh circuit takes 1,054,798 ring elements (Lean, `interleavingShape_not_fits_refresh`).
- **Larger sizes are ruled out.** Section 5 lists the options that were rejected.

## Decision

### 1. The rest block

`Block.rest` (Lean, `Implementation/Circuits/Assembly/Block.lean`) is a block on the state with no own column. It has one row for each state element, and the row says that the next state's element is the current one. A witness satisfies it exactly when its next state is the state (Lean, `Block.rest_valid_iff`).

### 2. What each kind of step takes

`kindValid` (Lean, `Spec/IVC/Scheme/TwoSlotV1.lean`) says which witnesses a step takes.

- A **light** step takes a witness of the application's block, as before.
- A **refresh** step takes the rest's witness: the state as next state, and zero in every own column.

The refresh rule fixes the own columns at zero, which is stronger than satisfying the rest block. The refresh circuit has no column for them, so its layout cannot read them back. With zeros the witness that the layout reads is the witness of the step (Lean, `rWitnessOf_eq`).

The scheme of Construction 2 that variant R extends is `schemeWithRest`. Its step is valid when it is an application step or a rest (`stepOrRest`). The scheme of the one-circuit claims, `scheme`, is unchanged.

### 3. The step circuits

`rBlock` assembles each kind's rows with that kind's block (`kindBlock`): the application's for the light kind and the rest block for the refresh kind. Soundness and completeness of both step circuits are proved again with a row bound and a column bound for each kind's own block (Lean, `rstep_sound`, `rstep_complete`, and the ideal circuits' `idealStep_sound`, `idealStep_complete`).

At the deployed sizes the block has to meet the light circuit's bounds only: `120278 + rows ≤ 2^26`, and with its spans from column 126,071 (Lean, `RDeployedSound`, `RDeployedComplete`). The refresh circuit holds the rest block at every size, and its span layout has no span (Lean, `RRestFits`, `rRestFits_nine`, `rRestFits_ten`).

### 4. What a claim of `n` steps means

The schedule decides which circuit runs each step. It is `Schedule.advance` from `base`, and it reads nothing but the cap. With the cap of 64, steps 1 to 65 are light and step 66 is the first refresh step. A refresh step then comes every 66 steps, and once in every 4,225 steps two come in a row: steps 4,290 and 4,291 are the first such pair (Lean, `restCount_double_refresh`).

`restCount cap base n` (Lean, `Spec/IVC/Scheme/TwoSlot.lean`) is the number of refresh steps among the first `n` steps. It is a function of `n` and the cap. At the cap of 64 it is `0` for `n < 66` and `1 + 65 · ⌊(n − 66) / 4225⌋ + ⌊((n − 66) mod 4225) / 66⌋` from 66 on (Lean, `restCount_v1`, `tests/V1R/TwoSlotRApplicationComplete.lean`). At `n` = 4,289, 4,290, 4,291 and 4,292 it is 64, 65, 66 and 66 (Lean, `restCount_double_refresh`).

- **Soundness.** A claim says that `n` steps lead from `z_0` to `z_n`. The extractor returns the witnesses of a run on the schedule of exactly `n` steps (`IsHistory`). Its light steps are a valid run of the application from `z_0` to `z_n` of exactly `n − restCount cap base n` steps (Lean, `scheduledRun_application`, `isHistory_application`). The knowledge-soundness theorems are stated for this conclusion (Lean, `variant_r_ideal_application_sound`, `direct_close_ideal_application_sound`).
- **Completeness.** The honest prover takes a valid run of the application and puts a rest at every refresh step (`withRests`). The result is a run on the schedule with the same last state, and its steps less its refresh steps are the application's steps (Lean, `scheduledRun_withRests`, `withRests_length`). The final verifiers accept it (Lean, `variant_r_ideal_complete_application`, `variant_r_complete_application`, `direct_close_complete_application`). At v1 this is stated for every valid run of the application of every block that fits, with the claim's length less its refresh steps equal to the application's steps: `V1RIdealApplicationComplete`, `V1RApplicationComplete`, `V1RDirectCloseApplicationComplete` for the ideal direct close and `V1RDirectCloseDeployedApplicationComplete` for the deployed one, each with a twin with 10 children.
- **Both directions.** A claim of `n` steps from `z_0` to `z_n` has a run on the schedule exactly when the application has a valid run of `n − restCount cap base n` steps from `z_0` to `z_n` (Lean, `scheduledRun_iff_application`). So `NoValidRun` is the negation of having a run on the schedule (Lean, `VariantR.noValidRun_iff`).
- **Several lengths, one count.** The map from `n` to `n − restCount cap base n` is not injective. Claims of 65 and of 66 steps both hold 65 steps of the application, and claims of 4,289, 4,290 and 4,291 steps all hold 4,225 (Lean, `applicationSteps_same`). A claim whose last step is a refresh step says what the claim one step shorter says: the rest leaves the state. The honest prover never emits such a length: its run of a nonempty application run ends in a light step (Lean, `withRests_ends_light`). This has no effect on soundness, since each length is read for its own count. A verifier that compares claims by length must compare the counts.

A verifier that wants to know how many application steps a claim covers computes `n − restCount cap base n` itself. The count is not a field of the proof.

**Cost.** With the cap of 64, 65 application steps take 66 steps. That is one more fold, one more light-or-refresh circuit run, and no more certificates: the refresh step existed before and now carries no application step. The overhead in steps is 1 in 65, about 1.5 percent (Computed). The run time of a rest step against an application step on the live benchmark is not measured.

### 5. Rejected options

- **Column exponent 22.** It doubles the columns and the commitment key. The final table of the direct close then has `2^30` entries. Rejected for the size of the final argument and its prover.
- **Fewer queries in the certificate.** It shrinks the refresh circuit, and it breaks the error bound of the certificates. Rejected.
- **A third circuit kind** that runs the application after a refresh. It adds a slot, a schedule with three kinds and a third set of proofs. Rejected: the rest block needs no new kind.
- **Raising the row exponent or the key alone.** The WASM block fails on columns and the interleaving block on the key, so neither change is enough alone.

## What Lean proves

All in `formal/`. The audited list is `formal/STATUS.md`.

- **The block and the run.** `Block.rest`, `Block.rest_valid_iff`, `ScheduledRun`, `restCount`, `lightSteps_length_eq`, `ScheduledRun.lightSteps`, `scheduledRun_insertRests`, `lightSteps_insertRests`, `foldl_insertRests`.
- **The walk.** The abstract ideal scheme carries the schedule in its state, and what a step binds includes the kind's validity and the advance of the schedule (`IdealScheme.Binds`). The extractor's walk returns a run on the schedule (`IdealScheme.walk_valid`).
- **The step circuits.** `kindBlock_valid_iff`, `rstep_sound`, `rstep_complete`, `idealStep_sound`, `idealStep_complete`, with each kind's block.
- **The scheme.** Completeness for runs on the schedule, the honest extraction, and the direct close with its register, at the declarations that DR-041, DR-044 and DR-045 name. Their run hypotheses are now `ScheduledRun`.
- **The dimensions.** `shapes_fit_light`: the two measured shapes and the joint one satisfy the light circuit's bounds. `ShapeFits.rStepFits` turns the numbers into `RStepFits` for every block with those dimensions whose `lane` columns hold `−1`, `0` or `1`. No block with those dimensions is defined in Lean, so no theorem says that a measured block fits. `jointShape_columns`, `three_blocks_exceed_columns` and `selector_column_a_row_exceeds` are the column arithmetic of section 6.
- **Non-vacuity.** For every `n < q` the reference block has a run on the schedule of `n` steps that the deployed final verifier accepts (`V1RCompleteNonVacuous`). For `n ≥ 66` that run holds a rest (`restCount_r`). Past the first pair of refresh steps in a row: the deployed final verifier accepts on Poseidon2 the honest claim of 4,292 steps of a valid run of 4,226 steps of the reference application, with 66 refresh steps (`V1RApplicationPastDoubleRefresh`). At the abstract level the toy of `tests/Meta/TwoSlotIdealNonVacuity.lean` now has a `kindValid` that takes one bit at a light step and the other at a refresh step: its run of three steps holds a rest, the same list with an application step at the refresh step is not a run on the schedule, and no witness of the wrong kind has `Binds` (`IdealExtractionNonVacuous`). At the ideal scheme's v1 instance, `V1RIdealApplicationSound` bounds the share of the permutations on which the verifier accepts a claim whose extraction is not the application's run of exactly `n − restCount 64 base n` steps, and `V1RIdealApplicationNonVacuous` gives a valid run of 66 steps of the reference application whose run on the schedule holds a rest and whose honest claim the ideal final verifier accepts on every permutation.
- **The application's run at every v1 instance** (`tests/V1R/TwoSlotRApplicationRun.lean`). The same two claims are stated for the ideal scheme with 10 children (`V1RIdealApplicationSoundTen`, `V1RIdealApplicationNonVacuousTen`) and for the ideal direct close with 9 and 10 (`V1RDirectCloseApplicationSound`, `V1RDirectCloseApplicationNonVacuous`, and each with `Ten`). The deployed final verifiers accept on Poseidon2 the honest claim of a valid run of 66 steps of the reference application with its rest: `V1RApplicationNonVacuous` for the deployed scheme and `V1RDirectCloseDeployedApplicationNonVacuous` for its clear direct close, each with a twin with 10 children. Each witness is one run: 66 steps of the application, at least one refresh step, and a claim from the first state to the application's last state.
- **The open transfers, read for the application** (`tests/V1R/TwoSlotRTransferApplication.lean`). `OpenSecurity.two_slot_recursion_transfer` and `two_slot_direct_close_transfer` now conclude a run on the schedule. At the deployed instance each still holds exactly when its written-out conclusion does (`V1RTransferGives`, `V1RDirectCloseTransferGives`, `V1RDirectCloseTransferGivesTen`), and each implies, with the same extractor and error, that the extractor's string is the witnesses of the claim's `n` steps whose light steps are a valid run of the application of exactly `n − restCount 64 base n` steps (`V1RTransferGivesApplication`, `V1RDirectCloseTransferGivesApplication`, `V1RDirectCloseTransferGivesApplicationTen`). The converse is not proved: the application's reading asks nothing of the witnesses at the refresh steps.
- **A claim with no valid run.** `NoValidRun` (`Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinEvery.lean`) is now the negation of what `IsApplicationRun` supplies: no valid run of the application of `n − restCount cap base n` steps from `z_0` to `z_n` (`not_isApplicationRun_of_noValidRun`), which is the same as no run on the schedule (`VariantR.noValidRun_iff`). The bounds for every prover of DR-045, section 12, are stated with it.
- **The assumption on Poseidon2 past the first refresh is replaced** (section 7). `two_slot_direct_close_poseidon_terms_seeded` takes a sampled seed and a prover that a bounded machine computes, and `V1RDirectCloseAccSeeded` and `V1RDirectCloseAccSeededTen` bound such a prover under it. Both are deleted on 2026-12-27 (DR-048).

## What is not measured or proved

1. **The joint block.** The benchmark's joint proof covers three runs: the coordinator's WASM run, the UTXO's WASM run and the interleaving run. `jointShape` adds one measured WASM shape, the interleaving shape, and 16 rows and 16 columns. It holds one WASM block. See section 6. The joint block does not exist, so its selector, its state commitment and its true size are not measured, and the allowance of 16 is a guess.
2. **The `lane` columns, and the blocks.** `ShapeFits.rStepFits` asks that every own column on a `lane` span holds `−1`, `0` or `1` in every valid witness. That is a property of the real blocks, and Lean has no model of them: the shapes are four numbers each, and no block with them is defined.
3. **Run time.** No rest step has been timed.
4. **Rust.** The prover and the circuits in Rust do not implement the rest block.
5. **The older count.** `refreshCount cap kind i` counts each kind's refresh folds and bounds the exported certificates. No theorem relates it to `restCount`.
6. **The open transfers are compared at the changed scheme only.** Before this record each open transfer named a valid run of the claim's length of a scheme whose every step ran the application, for a final verifier whose refresh circuit held the application's block. It now names a run on the schedule, for a verifier whose refresh circuit holds the rest block. The two are statements about different verifiers, and no theorem relates them (Inferred). At the changed scheme, a run on the schedule is a valid run of the scheme whose refresh steps may rest (`scheduledRun_validRun`), so the new conclusion is the stronger of the two readings of the old sentence, and the weaker reading would let an extractor put a rest at any step.
7. **The lattice fold.** As DR-045 says, under the direct close nothing that the final verifier accepts depends on the lattice commitment. This record does not change that.

### 6. The joint shape and the benchmark's three runs

The joint shape holds one WASM block and the interleaving block. From column 126,071 its own columns end at 1,625,791, within `2^21 = 2,097,152` (Lean, `jointShape_columns`).

- **Three blocks side by side do not fit.** Two WASM blocks and the interleaving block with 16 more columns end at 2,540,592, past `2^21` (Lean, `three_blocks_exceed_columns`). So the light circuit cannot hold the coordinator run, the UTXO run and the interleaving run side by side.
- **What the joint shape needs.** It covers the three runs only if each step selects one sub-block, and if one WASM circuit serves both WASM runs. The second holds on the benchmark: the coordinator run and the UTXO run share one circuit (Measured).
- **The selector is not free.** A selector that takes one own column for each gated row also passes the column bound: with one for each row of both sub-blocks the columns end at 3,364,797, and with one for each row of the interleaving block alone at 2,232,539 (Lean, `selector_column_a_row_exceeds`). A selector has to cost less than that. No selector is defined, and its cost is unknown and not measured.

### 7. The assumption on Poseidon2 past the first refresh

DR-045, section 12, named one assumption for the two probabilities that no theorem bounds on the fixed Poseidon2, `two_slot_direct_close_poseidon_terms`. It ranged over every strategy tree at one fixed instance. That form is expected false: a tree may hold a collision of that instance's sponge in its messages, and one tree that the game accepts for a claim with no valid run refutes it at every `ε` below the tree's probability (Lean, `DirectCloseCoin.terms_false_of_one_tree`). It is no longer an open proposition and no target takes it.

**Deleted on 2026-12-27 (DR-048, section "Deleted").** The seeded proposition and every target under it are deleted: its class of provers was empty at the table game of v1, and with a class that is not empty it is expected false. What follows is the record of what was stated. 

The form that replaces it is `two_slot_direct_close_poseidon_terms_seeded` (`Proofs/IVC/Scheme/TwoSlotRDirectClosePoseidonTermsSeeded.lean`).

- **The seed.** A uniform 32-byte seed keys a family of instances. Each instance's parameter words are the base list and then the seed's bytes, the four tree tags of the certificates and the spot-check deciders' tags are functions of those words, and the state, digest, pending, accumulator and export tags read the same words. At v1 these hold by the definitions and are not assumed (Lean, `V1RDirectCloseAccSeededPremises`). Poseidon2 itself is one fixed permutation and is not sampled.
- **The machine.** The prover is a family of trees, one for each seed and tape, that one machine within a profile computes: on the seed, the tape and the answers and coins read so far it prints the next move (Lean, `Restorer.Computes`, over `MachineProfile`). Every tree has at most `n` restorations and `m` queries.
- **The statement.** The mean over the seed and the tape of the two probabilities' sum is at most `ε n m`.
- **Under it.** A prover of the class is accepted with valid certificates for a claim with no valid run of the application with mean probability at most `n / 2^119 + ε n m` (Lean, `DirectCloseCoin.seeded_no_run_of_terms`, `TwoAccumulator.direct_close_coin_seeded_prover_open`, `V1RDirectCloseAccSeeded`, `V1RDirectCloseAccSeededTen`).
- **The old counter-argument.** A prover that wins on a set of seeds and nowhere else moves the bound by twice that set's share. One seed costs `2^−255` (Lean, `poseidon_terms_seeded_of_all_but`). What refutes the new form is a machine within the profile that wins on a large share of the seeds (Lean, `poseidon_terms_seeded_false_of_family`).

It is an assumption of the kind of collision resistance of the seeded Poseidon2 sponge together with the heuristic step of recursive composition. No proof of it is possible while the closing lane arithmetises Poseidon2: no setup binds on every permutation, so there is no permutation to sample. Its limits, each stated in its docstring:

- It holds at `ε = 2` and is unproved below (Lean, `poseidon_terms_seeded_two`).
- The bound is a mean over seeds. A deployment with one fixed seed is one point of the mean.
- That a collision at one seed's tags is none at another's is part of what is assumed. No theorem bounds how many seeds share a tag.
- The three hypotheses that tie the tags to the seed restrict nothing for free tag maps, since the parameter words determine the seed. Their content is in the maps that a statement names, which at v1 are `certRoot` and `directCloseRoot`.
- Every family is computed within a profile whose control holds a table over the seeds (Lean, `Restorer.exists_computes`). So the class is not empty, and the proposition is expected false at such a profile, as `SeedTableLimit.floor` shows for the seeded primitives. Its content is at profiles below a table.
- The honest family is accepted with probability 1 at every seed and is in the class at the table's profile (Lean, `V1RDirectCloseAccSeededNonVacuous`). No theorem computes the honest prover within a smaller profile.
- The codes by which the machine reads a view and writes a move, and the map from outputs to claims, are parameters. The proposition has meaning only for codes that one machine computes.

## Targets whose statement changed under an unchanged name

This record changed definitions that many earlier targets reach, so those targets kept their names and now say something else. The two changes: a valid run became a run on the schedule (`ScheduledRun`, with `kindValid` and the rest at each refresh step), and the block's row and column bounds moved to the light circuit, with the rest block in the refresh circuit.

The list is generated, not written by hand. It is every target that `formal/STATUS.md` lists at both `402fad54` (before this record) and `a7c04341` (after it) with a different statement fingerprint. The fingerprint covers the types and bodies of the definitions that a statement reaches. There are 177 such targets. A target on the list may be unchanged in what it says to a reader and still reach a changed definition.

- `tests.Meta.TwoSlotIdealNonVacuity` (1): `IdealExtractionNonVacuous`.
- `tests.V1R.TwoSlotRDirectCloseAccEvery` (8): `V1RDirectCloseAccEvery`, `V1RDirectCloseAccEveryAt`, `V1RDirectCloseAccEveryHonest`, `V1RDirectCloseAccEveryHonestAt`, `V1RDirectCloseAccEveryHonestTen`, `V1RDirectCloseAccEveryHonestTenAt`, `V1RDirectCloseAccEveryTen`, `V1RDirectCloseAccEveryTenAt`.
- `tests.V1R.TwoSlotRDirectCloseAccHonest` (10): `V1RDirectCloseAccSetupComplete`, `V1RDirectCloseAccSetupCompleteTen`, `V1RDirectCloseAccSetupHonest`, `V1RDirectCloseAccSetupHonestAt`, `V1RDirectCloseAccSetupHonestTen`, `V1RDirectCloseAccSetupHonestTenAt`, `V1RDirectCloseAccSetupNonVacuous`, `V1RDirectCloseAccSetupNonVacuousAt`, `V1RDirectCloseAccSetupNonVacuousTen`, `V1RDirectCloseAccSetupNonVacuousTenAt`.
- `tests.V1R.TwoSlotRDirectCloseAccLogged` (4): `V1RDirectCloseAccLoggedHonest`, `V1RDirectCloseAccLoggedHonestTen`, `V1RDirectCloseAccLoggedHonestWithin`, `V1RDirectCloseAccLoggedHonestWithinTen`.
- `tests.V1R.TwoSlotRDirectCloseAccSetup` (12): `V1RDirectCloseAccSetup`, `V1RDirectCloseAccSetupAnchored`, `V1RDirectCloseAccSetupAnchoredTen`, `V1RDirectCloseAccSetupDeployed`, `V1RDirectCloseAccSetupExists`, `V1RDirectCloseAccSetupExistsOne`, `V1RDirectCloseAccSetupSeeded`, `V1RDirectCloseAccSetupTen`, `V1RDirectCloseAnchoredExtraction`, `V1RDirectCloseAnchoredExtractionAt`, `V1RDirectCloseAnchoredExtractionTen`, `V1RDirectCloseAnchoredExtractionTenAt`.
- `tests.V1R.TwoSlotRDirectCloseCoin` (6): `V1RDirectCloseCoin`, `V1RDirectCloseCoinComposed`, `V1RDirectCloseCoinComposedAt`, `V1RDirectCloseCoinComposedTen`, `V1RDirectCloseCoinComposedTenAt`, `V1RDirectCloseCoinTen`.
- `tests.V1R.TwoSlotRDirectCloseCompact` (3): `V1RDirectCloseCompact`, `V1RDirectCloseCompactDeployed`, `V1RDirectCloseCompactTen`.
- `tests.V1R.TwoSlotRDirectCloseComposed` (4): `V1RDirectCloseComposed`, `V1RDirectCloseComposedAt`, `V1RDirectCloseComposedTen`, `V1RDirectCloseComposedTenAt`.
- `tests.V1R.TwoSlotRDirectCloseCompression` (3): `V1RDirectCloseCompression`, `V1RDirectCloseCompressionDeployed`, `V1RDirectCloseCompressionTen`.
- `tests.V1R.TwoSlotRDirectCloseGameComplete` (2): `V1RDirectCloseGameComplete`, `V1RDirectCloseGameCompleteTen`.
- `tests.V1R.TwoSlotRDirectCloseHonest` (10): `V1RDirectCloseSetupComplete`, `V1RDirectCloseSetupCompleteTen`, `V1RDirectCloseSetupHonest`, `V1RDirectCloseSetupHonestAt`, `V1RDirectCloseSetupHonestTen`, `V1RDirectCloseSetupHonestTenAt`, `V1RDirectCloseSetupNonVacuous`, `V1RDirectCloseSetupNonVacuousAt`, `V1RDirectCloseSetupNonVacuousTen`, `V1RDirectCloseSetupNonVacuousTenAt`.
- `tests.V1R.TwoSlotRDirectCloseRun` (10): `V1RDirectCloseComplete`, `V1RDirectCloseCompleteAt`, `V1RDirectCloseIdealComplete`, `V1RDirectCloseIdealCompleteAt`, `V1RDirectCloseIdealNonVacuous`, `V1RDirectCloseIdealNonVacuousAt`, `V1RDirectCloseNonVacuous`, `V1RDirectCloseNonVacuousAt`, `V1RDirectCloseSound`, `V1RDirectCloseSoundAt`.
- `tests.V1R.TwoSlotRDirectCloseSetup` (9): `V1RDirectCloseSetup`, `V1RDirectCloseSetupComposed`, `V1RDirectCloseSetupComposedAt`, `V1RDirectCloseSetupComposedTen`, `V1RDirectCloseSetupComposedTenAt`, `V1RDirectCloseSetupDeployed`, `V1RDirectCloseSetupDeployedTen`, `V1RDirectCloseSetupSeeded`, `V1RDirectCloseSetupTen`.
- `tests.V1R.TwoSlotRDirectCloseTen` (10): `V1RDirectCloseCompleteTen`, `V1RDirectCloseCompleteTenAt`, `V1RDirectCloseIdealCompleteTen`, `V1RDirectCloseIdealCompleteTenAt`, `V1RDirectCloseIdealNonVacuousTen`, `V1RDirectCloseIdealNonVacuousTenAt`, `V1RDirectCloseNonVacuousTen`, `V1RDirectCloseNonVacuousTenAt`, `V1RDirectCloseSoundTen`, `V1RDirectCloseSoundTenAt`.
- `tests.V1R.TwoSlotRDirectCloseTransferTen` (2): `V1RDirectCloseTransferGivesTen`, `V1RDirectCloseTransferPremisesTen`.
- `tests.V1R.TwoSlotRDirectCloseTransfer` (2): `V1RDirectCloseTransferGives`, `V1RDirectCloseTransferPremises`.
- `tests.V1R.TwoSlotRDirectCloseVerifier` (2): `V1RDirectCloseVerifier`, `V1RDirectCloseVerifierTen`.
- `tests.V1R.TwoSlotRExplicitTen` (14): `V1RCompleteExplicitNonVacuousTen`, `V1RCompleteExplicitNonVacuousTenAt`, `V1RCompleteExplicitTen`, `V1RCompleteExplicitTenAt`, `V1RIdealCompleteExplicitTen`, `V1RIdealCompleteExplicitTenAt`, `V1RIdealExplicitNonVacuousTen`, `V1RIdealExplicitNonVacuousTenAt`, `V1RIdealHonestExtractsTen`, `V1RIdealHonestExtractsTenAt`, `V1RIdealHonestRunTen`, `V1RIdealHonestRunTenAt`, `V1RIdealHonestTen`, `V1RIdealHonestTenAt`.
- `tests.V1R.TwoSlotRHonestExact` (4): `V1RIdealHonestExact`, `V1RIdealHonestExactAt`, `V1RIdealHonestExactTen`, `V1RIdealHonestExactTenAt`.
- `tests.V1R.TwoSlotRHonest` (10): `V1RCompleteExplicitNonVacuous`, `V1RCompleteExplicitNonVacuousAt`, `V1RIdealExplicitNonVacuous`, `V1RIdealExplicitNonVacuousAt`, `V1RIdealHonest`, `V1RIdealHonestAt`, `V1RIdealHonestExtracts`, `V1RIdealHonestExtractsAt`, `V1RIdealHonestRun`, `V1RIdealHonestRunAt`.
- `tests.V1R.TwoSlotRIdealRun` (6): `V1RIdealComplete`, `V1RIdealCompleteAt`, `V1RIdealNonVacuous`, `V1RIdealNonVacuousAt`, `V1RIdealSound`, `V1RIdealSoundAt`.
- `tests.V1R.TwoSlotRIdealTen` (6): `V1RIdealCompleteTen`, `V1RIdealCompleteTenAt`, `V1RIdealNonVacuousTen`, `V1RIdealNonVacuousTenAt`, `V1RIdealSoundTen`, `V1RIdealSoundTenAt`.
- `tests.V1R.TwoSlotRNonVacuity` (2): `V1RCompleteNonVacuous`, `V1RCompleteNonVacuousAt`.
- `tests.V1R.TwoSlotRProverExplicit` (4): `V1RCompleteExplicit`, `V1RCompleteExplicitAt`, `V1RIdealCompleteExplicit`, `V1RIdealCompleteExplicitAt`.
- `tests.V1R.TwoSlotRRun` (4): `V1RBridge`, `V1RBridgeAt`, `V1RComplete`, `V1RCompleteAt`.
- `tests.V1R.TwoSlotRSlotCompressionRun` (2): `V1RSlotCompressionRun`, `V1RSlotCompressionRunTen`.
- `tests.V1R.TwoSlotRSlotCompression` (2): `V1RSlotCompression`, `V1RSlotCompressionTen`.
- `tests.V1R.TwoSlotRSteps` (4): `RDeployedComplete`, `RDeployedCompleteAt`, `RDeployedSound`, `RDeployedSoundAt`.
- `tests.V1R.TwoSlotRTagSeparation` (1): `V1RTagSeparation`.
- `tests.V1R.TwoSlotRTen` (10): `RDeployedCompleteTen`, `RDeployedCompleteTenAt`, `RDeployedSoundTen`, `RDeployedSoundTenAt`, `V1RBridgeTen`, `V1RBridgeTenAt`, `V1RCompleteNonVacuousTen`, `V1RCompleteNonVacuousTenAt`, `V1RCompleteTen`, `V1RCompleteTenAt`.
- `tests.V1R.TwoSlotRTransferPremises` (2): `V1RTransferGives`, `V1RTransferPremises`.
- `tests.V1R.TwoSlotRVerifier` (8): `V1RKeyedVerifierCalls`, `V1RKeyedVerifierCallsTen`, `V1RKeyedVerifierTerms`, `V1RKeyedVerifierTermsTen`, `V1RProofSize`, `V1RProofSizeTen`, `V1RVerifierCalls`, `V1RVerifierCallsTen`.

Three open propositions changed the same way: `OpenCost.two_slot_ideal_extractor`, `two_slot_direct_close_transfer`, `OpenSecurity.two_slot_recursion_transfer`. One more, `RStepFits`, has a row with a test theorem at the first commit and is listed among the definitions without a qualifying test theorem at the second.

The list ends at `a7c04341`. Later commits rename the assumption of section 7 and its targets (the three targets named V1RDirectCloseAccOpen, with Ten and NonVacuous, become `V1RDirectCloseAccSeeded` and its companions), which is a change of name and of statement together, and change the toy of `IdealExtractionNonVacuous`.

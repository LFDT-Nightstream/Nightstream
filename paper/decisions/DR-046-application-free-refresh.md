# DR-046: A refresh step runs no application

Status: **Proposed**, 2026-12-27, pending the owner's acceptance and cryptographic review. Nothing here is implemented in Rust. Lean states the changed scheme, proves the step circuits sound and complete with it, proves knowledge soundness and completeness of variant R and of the direct close for it, and proves that the measured blocks fit. The record concerns the two-slot scheme, variant R of DR-041 with the direct close of DR-044 and DR-045, which is outside deployed v1 (DR-027 governs v1).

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
| After this record | Both fit the light circuit, and so do the two side by side with 16 more rows and columns (Lean, `shapes_fit_light`) |
| Cost | One step in 66 runs no application, and about one more in every 4,225 (Computed, section 4) |
| Meaning of a claim of `n` steps | A valid run of the application of exactly `n − restCount cap base n` steps (Lean, `IsApplicationRun`, `isHistory_application`) |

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

The schedule decides which circuit runs each step. It is `Schedule.advance` from `base`, and it reads nothing but the cap. With the cap of 64, steps 1 to 65 are light and step 66 is the first refresh step. A refresh step then comes every 66 steps, and at about every 4,225th step two come in a row (Computed, by running `Schedule.advance`; Lean checks the first cases in `restCount_r`).

`restCount cap base n` (Lean, `Spec/IVC/Scheme/TwoSlot.lean`) is the number of refresh steps among the first `n` steps. It is a function of `n` and the cap.

- **Soundness.** A claim says that `n` steps lead from `z_0` to `z_n`. The extractor returns the witnesses of a run on the schedule of exactly `n` steps (`IsHistory`). Its light steps are a valid run of the application from `z_0` to `z_n` of exactly `n − restCount cap base n` steps (Lean, `scheduledRun_application`, `isHistory_application`). The knowledge-soundness theorems are stated for this conclusion (Lean, `variant_r_ideal_application_sound`, `direct_close_ideal_application_sound`).
- **Completeness.** The honest prover takes a valid run of the application and puts a rest at every refresh step (`withRests`). The result is a run on the schedule with the same last state, and its steps less its refresh steps are the application's steps (Lean, `scheduledRun_withRests`, `withRests_length`). The final verifiers accept it (Lean, `variant_r_ideal_complete_application`, `direct_close_complete_application`).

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
- **The fit.** `shapes_fit_light` for the two measured shapes and the joint one; `ShapeFits.rStepFits` turns the numbers into `RStepFits` for every block with those dimensions whose `lane` columns hold `−1`, `0` or `1`.
- **Non-vacuity.** For every `n < q` the reference block has a run on the schedule of `n` steps that the deployed final verifier accepts (`V1RCompleteNonVacuous`). For `n ≥ 66` that run holds a rest (`restCount_r`). At the ideal scheme's v1 instance, `V1RIdealApplicationSound` bounds the share of the permutations on which the verifier accepts a claim whose extraction is not the application's run of exactly `n − restCount 64 base n` steps, and `V1RIdealApplicationNonVacuous` gives a valid run of 66 steps of the reference application whose run on the schedule holds a rest and whose honest claim the ideal final verifier accepts on every permutation.
- **The application's run at every v1 instance** (`tests/V1R/TwoSlotRApplicationRun.lean`). The same two claims are stated for the ideal scheme with 10 children (`V1RIdealApplicationSoundTen`, `V1RIdealApplicationNonVacuousTen`) and for the ideal direct close with 9 and 10 (`V1RDirectCloseApplicationSound`, `V1RDirectCloseApplicationNonVacuous`, and each with `Ten`). The deployed final verifiers accept on Poseidon2 the honest claim of a valid run of 66 steps of the reference application with its rest: `V1RApplicationNonVacuous` for the deployed scheme and `V1RDirectCloseDeployedApplicationNonVacuous` for its clear direct close, each with a twin with 10 children. Each witness is one run: 66 steps of the application, at least one refresh step, and a claim from the first state to the application's last state.
- **The open transfers, read for the application** (`tests/V1R/TwoSlotRTransferApplication.lean`). `OpenSecurity.two_slot_recursion_transfer` and `OpenSecurity.two_slot_direct_close_transfer` now conclude a run on the schedule. At the deployed instance each still holds exactly when its written-out conclusion does (`V1RTransferGives`, `V1RDirectCloseTransferGives`, `V1RDirectCloseTransferGivesTen`), and each implies, with the same extractor and error, that the extractor's string is the witnesses of the claim's `n` steps whose light steps are a valid run of the application of exactly `n − restCount 64 base n` steps (`V1RTransferGivesApplication`, `V1RDirectCloseTransferGivesApplication`, `V1RDirectCloseTransferGivesApplicationTen`). The converse is not proved: the application's reading asks nothing of the witnesses at the refresh steps.
- **A claim with no valid run.** `NoValidRun` (`Proofs/IVC/Scheme/TwoSlotRDirectCloseCoinEvery.lean`) is now the negation of what `IsApplicationRun` supplies: no valid run of the application of `n − restCount cap base n` steps from `z_0` to `z_n` (`not_isApplicationRun_of_noValidRun`). The bounds for every prover of DR-045, section 12, are stated with it.

## What is not measured or proved

1. **The joint block.** The benchmark's joint proof needs one block that holds the WASM run and the interleaving run. `jointShape` adds the two measured shapes and 16 rows and 16 columns for a selector and a state commitment. That allowance is a guess. The joint block does not exist, so its selector, its state commitment and its true size are not measured.
2. **The `lane` columns.** `ShapeFits.rStepFits` asks that every own column on a `lane` span holds `−1`, `0` or `1` in every valid witness. That is a property of the real blocks, and Lean has no model of them.
3. **Run time.** No rest step has been timed.
4. **Rust.** The prover and the circuits in Rust do not implement the rest block.
5. **The older count.** `refreshCount cap kind i` counts each kind's refresh folds and bounds the exported certificates. No theorem relates it to `restCount`.
6. **The open transfers are compared at the changed scheme only.** Before this record each open transfer named a valid run of the claim's length of a scheme whose every step ran the application, for a final verifier whose refresh circuit held the application's block. It now names a run on the schedule, for a verifier whose refresh circuit holds the rest block. The two are statements about different verifiers, and no theorem relates them (Inferred). At the changed scheme, a run on the schedule is a valid run of the scheme whose refresh steps may rest (`scheduledRun_validRun`), so the new conclusion is the stronger of the two readings of the old sentence, and the weaker reading would let an extractor put a rest at any step.
7. **The lattice fold.** As DR-045 says, under the direct close nothing that the final verifier accepts depends on the lattice commitment. This record does not change that.

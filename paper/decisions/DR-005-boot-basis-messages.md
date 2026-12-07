# DR-005: PGL-Boot's quotient part sent in a basis

Status: **Deferred**, 2026-10-21, by the user. Later that day the user removed the boot itself from v1 (DR-002), so this applies only if the boot is added back, with Figure 3's quotient messages as the default. This record keeps the alternative and its evidence so it can be adopted later without new proofs. **Amended by DR-022**, 2026-11-13: a ring element is 512 bytes, so the boot message is 25,600 bytes with Figure 3's quotients and 13,824 in the basis (Lean `V1BootBasis`). The saving is 11,776 bytes per boot, about 0.80% of the deferred boot's 1,469,568 bytes per 64-fold cycle (`V1RepairedSizes`; computed). The counts of ring elements stay. **Amended by DR-026**, 2026-11-14: the deferred boot's profile takes v1's 8 claim rows of the matrices and `m = 2^22`, so its 64-fold cycle is 1,673,728 bytes (Lean `V1RepairedSizes`), and the saving of 11,776 bytes per boot is about 0.70% of it (computed). The boot message's two sizes do not change (Lean `V1BootBasis`).

The record marks where its claims come from. "Read" means the paper says it. "Lean" means a target in `formal/tests/Paper/AuthorPoints.lean` proves it. "Computed" means arithmetic outside Lean.

## Problem

In PGL-Boot (Figure 3) the prover sends quotient polynomials `K_rs` of degree at most `d − 2` for `r ≤ s` (read, with ERR-PGL-001's index set). The verifier uses them only through their combination `Q = Σ_{r ≤ s} K_rs Z_rs`, evaluated on the slice `y_0 = 1`: at the challenges `(1, y)` and at `D`, whose first coordinate is 1. Many choices of `K_rs` give the same `Q`, so the message carries more ring elements than the verifier needs.

## The alternative

Send `Q` on the slice directly, as its coefficients in the basis `{y^a − 1 : 1 ≤ |a| ≤ d}`. The constraint that `Q` vanishes at `(1, …, 1)` is built into the basis, so the verifier checks nothing extra.

- **Same verifier behaviour.** The quotient forms give exactly the polynomials that the basis forms give (`BasisSeesQuotients`, from `SliceDecomposition`). Every basis message has a quotient message with the same checks and outputs, and conversely for messages that pass the degree check (`BootBasisTransfer`). Lean.
- **Same guarantees.** PGL-Boot with basis messages is complete, deterministically sound, and has the same extraction with the same MSIS bound (`HBootBasisComplete`, `HBootBasisSound`, `HBootBasisExtraction`). Lean.
- **Minimal.** The space has `binom(k' − 1 + d, d) − 1` elements of basis over any commutative ring (`SliceBasis`), and over a finite ring no encoding of it uses fewer ring elements (`BasisMinimal`). The protocol-level minimum (`BootMessageMinimal`) rests on one stated modelling step: the verifier must be able to evaluate the slice at every challenge. Lean.
- **Simpler prover.** The honest prover reads the coefficients off Theorem 1's defect on the slice, with no division by the `Z_rs` (`bootBasisHonest_eq_toBasis`). Lean.

Library code: `formal/ProtogaLattice/Foundations/Polynomials/SliceBasis.lean` and `formal/ProtogaLattice/Proofs/Folding/Boot/Basis.lean`.

## Cost at v1

The deferred boot's profile (`Params.v1Boot`) folds at degree 25, one above the 24 of DR-010's step, which that profile keeps, since DR-004's selector raises it (DR-003, ERR-PGL-014), and `k' = 2`. v1's own fold has had degree 1 since DR-015 (2026-10-28), which leaves these figures unchanged.

| | Figure 3's quotients | Basis |
|---|---|---|
| Ring elements for the quotient part | 48 | 25 |
| Boot message, with the `k'` values `e_j` | 50 ring elements, 16800 bytes | 27 ring elements, 9072 bytes |

The counts and bytes are Lean facts (`V1BootBasis`). The saving is 7728 bytes per boot, about 0.72% of the deferred boot's 1072096 bytes per 64-fold cycle with DR-004 (`V1RepairedSizes`; computed). At the paper's own degree `d = 2` the two forms have the same size for every `k'` (`QuotientCounts`, `V1BootBasis`, Lean).

## Why it is deferred

The user chose to keep v1's boot identical to Figure 3, so that the specification and the Rust code read like the paper. The gain at v1 is small.

## How to adopt it later

- Switch v1's boot message to `BootBasisMsg` and its verifier to `hbootBasisVerifier`. The soundness and extraction theorems carry over through `BootBasisTransfer`.
- Update the boot's size functions in `Spec/Parameters/Profile.lean` (`bootQuotients`, `bootQuotCoeffs`, `bootMsgs`, `bootProofBits`) to the basis count, and the executable boot and its vectors to the basis message.
- Record the change in DR-002 and in the transcript order for Fiat–Shamir.


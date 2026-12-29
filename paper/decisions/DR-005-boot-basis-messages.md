# DR-005: PGL-Boot's quotient part sent in a basis

Status: **Deferred** 2026-10-21. DR-022 amended the sizes on 2026-11-13
and DR-026 amended the cycle cost on 2026-11-14. v1 has no boot (DR-002).

Keep Figure 3's quotient format for comparison with the paper. Its
verifier uses `Q = Σ_{r ≤ s} K_rs Z_rs` only on `y₀ = 1`, at the challenge
and at `D` (ERR-PGL-001). The alternative sends the coefficients of
that slice in the basis `y^a − 1` for `1 ≤ |a| ≤ d`. Every such polynomial
vanishes at the all-ones point. The prover can read the coefficients
from Theorem 1's defect without division (`bootBasisHonest_eq_toBasis`).

For quotient messages passing the degree check, `BootBasisTransfer`
matches verifier checks and outputs in both directions.
`SliceBasis` gives `binom(k' − 1 + d,d) − 1` basis elements.
`BasisMinimal` assumes a finite ring. The protocol minimum in
`BootMessageMinimal` further assumes evaluation at every challenge.

At the paper's `d = 2` both encodings cost the same for all `k'`.
At `d = 25`, `k' = 2`, the quotient part falls from 48 ring elements
to 25. Including both `e_j`, that saves 11,776 bytes per boot at 512 bytes
per element ([`QuotientCounts` and `V1BootBasis`](../../formal/tests/Paper/AuthorPoints.lean)).
The saving was under 1% per 64-fold cycle at both amended profiles.

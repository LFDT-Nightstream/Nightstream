# DR-006: Keep Π_NC for the range proof

Status: **Accepted** 2026-10-21. Keep Π_NC. DR-015 adopted option (C)
in merged form on 2026-10-28. Option (B) remains deferred. DR-010,
DR-012, DR-022, DR-023 and DR-026 changed the comparison profiles.

## Why keep Π_NC

Tensor-train random projections (TTRP, ePrint 2026/2146, Definition 4,
Lemma 6) end in the same multilinear evaluation as Π_NC. Folding the
point still costs degree `log m + 1`. Folding the projections directly
would cost degree `μ + 2` with batching but require the accumulator to
carry the cores. Reusing them conflicts with Theorems 2 and 3, which
fix the witness before sampling.

At DR-012's 42 coefficients and DR-010's `m = 2^23`, the
[comparison](../checks/range_options.py) priced Π_NC at 2,528 bytes
and TTRP at 18,800 for Table 4's `k = 292`, `p ≈ 2^−90`. The smallest
projection in the search had about `2^21.6` entries. TTRP allows an
honest retry (Theorem 4, Remark 2) and gives an approximate Euclidean
bound with slack `2^7` or `2^10`. The fold uses an exact coefficient
bound of one (DR-003).

## Alternatives

- **(B) Block tensors.** Store the equality table of each block of the point. Both range and claim rows need blocking. At DR-010's shape, four-bit blocks cut degree 24 to 7 but raised the accumulator's `x` from 100 to 360 ring elements. Six-bit blocks gave degree 5 and 904 elements. See `recursion_costs.py` at `39621a4`, `0addc0c` and `cbbe34e` for the DR-012, DR-022 and DR-023 comparisons.
- **(C) Shared point.** Cyclo (ePrint 2026/359, Figure 3 step 4) and SuperNeo move the claims before folding. DR-015 does so in one sum-check. The fold now has degree one and no point to block.

## Open

The authors' interpretation of `μ` as a projection or block degree
remains unclear. Theorem 3 and section 7.1 state different overflow
conditions. Table 4 counts `k d μ c²` core entries where the stated
formula gives `k d ((μ − 2)c² + 2c)`. The comparison uses the stated
formula and approximates `d = (42 · 2^23)^{1/μ}` since the dimension
does not split into equal power-of-two factors.

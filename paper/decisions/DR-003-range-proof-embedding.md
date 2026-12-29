# DR-003: Π_NC's output as an R_q constraint, through the Neo embedding

Status: **Accepted** for v1 and Rust, 2026-10-21. Proposed 2026-10-20.
DR-012 changed the ring on 2026-10-22 and 2026-10-27. DR-015 replaced
item 4 and changed item 3 on 2026-10-28. DR-022 restored the negacyclic
ring on 2026-11-13.

The paper's line 1054 leaves the embedding open. Π_NC checks a
coefficient norm. One CRT slot gives a ring evaluation, which cannot
supply an arbitrary coefficient reading. In `Z₅[X]/(X² + 1)`, `3 + 4X`
has slots 1 and 0 but a coefficient outside the ternary range.
`1 + X` exhibits the converse (`SlotRangeNotNorm`).
Use Neo [NS26, Theorems 9 and 10] and SuperNeo's constant-term identity
(Definition 2, Lemmas 5 and 6, Theorem 10, Π_CCS steps 3 and 4).

## Decision

1. Run Π_NC over `E = F_{q²}` on the coefficients of the witness. Both parties use the same bijection `idx` for the low coefficient bits. High bits index witness entries.
2. Send `ŷ_i = Σ_j eq(r'_hi,j) w_{i,j}` over the extension ring. The verifier recovers the field answer as `ct(ê(r'_lo) · ŷ_i)`. For `X^64 + 1` and the 64 equality weights `c`, the twist has `t₀ = c₀`, `t_h = −c_{64−h}` for `h > 0` (`NegaConstantTermIdentity`). No padding is needed.
3. Definition 7 uses `x_RP = (r'_hi, ŷ)` and one row per extension coordinate of `ŷ − Σ_j eq(r'_hi,j) w_j`.
4. Folding the point with the witness costs degree `max(deg f, ℓ_hi + 1)`. At Table 3 that is 26 and costs 24 extra ring elements per fold at `k = 1` (ERR-PGL-014).
5. With one opening across all accepting paths, the ring claims imply the coefficient bound `B = b − 1`. The grid proof assumes `1 ≤ b`, `2b < |S|` and `k ≤ |S|` (`NCSound`, `NCRingSound`, `NegaNCFoldingRangeProof`). In Corollary 1, `StepSound` supplies the opening when its binding collision is zero.

DR-015 merges Π_NC into the sum-check and carries the new high point.
The point is then a parameter, so the claim rows are linear. SuperNeo's
Π_CCS and Cyclo Figure 3 step 4 also move claims to a common point.
DR-027 and DR-030 change which readings the prover sends.

The authors' intended CRT construction and the reduction at line 314
remain unclear. The [grid results](../../formal/tests/Paper/RangeProof.lean)
do not establish Appendix C.3's probabilistic estimate.

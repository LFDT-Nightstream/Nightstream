# DR-010: F_q circuits through Cyclo's linearization (Π_CCS)

Status: **Accepted** 2026-10-21. Supersedes DR-009 items 1 to 3.
DR-015 replaced items 3 to 5 on 2026-10-28. DR-030 replaced item 2
on 2026-11-21. DR-012, DR-014, DR-022, DR-023 and DR-026 amend
the profile and public inputs.

The ring can admit solutions absent from the field. For example,
`x² = 2` has no solution over `ℤ₅` but has solution `1 + 2X` modulo
`X² + X + 1` (`NaiveEmbeddingUnsound`, ERR-PGL-018). Use Cyclo's
linearization (ePrint 2026/359, section 7.1, Lemmas 5 and 6, Figure 4,
Theorems 4 and 5). Its digit reading commutes with multilinear evaluation
by field linearity. Only linear claims remain over the ring. The paper
mentions this extra reduction at line 314. Cyclo credits Neo.

## Decision

1. Use a CCS over `F_q` with `n` rows, `M` columns, `s` sparse matrices, and terms `(c_j,S_j)`. Pad dimensions to powers of two. Column zero is the constant `z₀ = 1`. DR-014 reserves the next `2w` public columns.
2. In the 2026-10-27 layout, `m = M`. Read column `b ≥ 1` as `θ(w_b) = Σ_{t<N} 3^t w_{b,t}`. Honest coefficients are balanced-ternary digits of the centered value, padded with zeros as in SuperNeo. Π_NC checks the digits. Honest inputs set the unused `w₀ = 0`. The fold reads `u` in its place. DR-030 generalizes decoding to `G·cf(w)`.
3. Π_CCS used a fresh sum-check at `τ` over the matrix products, then checked their claimed evaluations through `θ`. DR-015 uses `τ = α_hi` inside the merged sum-check.
4. Folding the point cost degree `max(ℓ₁ + 1, log₂ n + 1)` across range and claim rows. DR-015 carries a shared point instead and folds linear rows.
5. The transcript ran Π_CCS before Π_NC. DR-015 section 4 replaces both schedules.
6. The proof obligations cover linear decoding, the honest encoding for a CCS solution with `z₀ = 1` (`CCSHonestWitness`), the sum-check on accepting grids, step extraction up to binding collisions, and agreement of executable rows and the final check.

At DR-012's profile the change reduced the fold from one row per
constraint plus range rows to eight rows. Proofs went from 19,056 to
14,384 bytes, including 3,120 for Π_CCS. DR-015 reduced them to 8,240.
See [the field checks](../checks/field_embedding.py) for the encoding.
The first term of Cyclo Theorem 5's printed knowledge error remains
unclear. No v1 bound uses it.

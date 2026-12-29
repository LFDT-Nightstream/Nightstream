# DR-001: fold with a homogenizing slack instead of fixing y_0 to 1

Status: **Accepted** for v1 and Rust, 2026-10-21. Approved for Lean on 2026-10-20.
DR-015 amended the use of the fold on 2026-10-28. The authors have yet to confirm the repair.

Figure 2 fixes the accumulator coefficient at one to keep norm growth linear.
With ERR-PGL-002's indices, the corrections span every degree-`d` defect that
vanishes at the all-ones point. That point recovers only the accumulator
([ERR-PGL-003](../errata.md), `theorem2Soundness_false`). Sampling the coefficient
would allow multiplicative norm growth. Keep it fixed and use the homogeneous
relaxation of Nova and Protostar to test fresh inputs.

## Decision

1. For each row of degree at most `d` with `f_i(0) = 0`, replace each homogeneous part `f_{i,l}(ω)` by `u^{d−l} f_{i,l}(ω)`. Their sum is `f_i^h`.
2. Fresh instances set `u = 1`. The accumulator carries `u` and satisfies `Σ_i pow_i(β) f_i^h(u, x_RP, w) = e`. The relation places no size or unit condition on `u`.
3. With `ω = (x_RP, w)`, sample `δ`, send the nonconstant coefficients of `F(X) = Σ_i pow_i(β + Xδ⃗) f_i^h(u₀, ω₀)`, sample `α`, and set `β* = β + αδ⃗`.
4. Expand `Σ_i pow_i(β*) f_i^h(u₀ + Σ c_j, ω₀ + Σ c_j ω_j)`. Send the terms of degrees 1 through `d` except each pure `c_j^d`. Call the sent polynomial `G`. Sample `c_j ∈ C`, add `Σ c_j(t_j,x_j,1)` to `(t₀,x₀,u₀)`, and set `e* = F(α) + G(c)`.
5. Each omitted coefficient batches a fresh witness's rows, so honest inputs make it zero. For input bounds `γ,B` and expansion `T`, the output norm is at most `γ + kTB` (`Homogenization`, `HFoldComplete`).
6. If the checks and output equation hold on the full sampling grid, the pure powers recover the fresh constraints and the constant recovers the accumulator equation. `HFoldSound` and `SeedCoefficients` require `d ≥ 1`, `n ≤ 2^t`, `|S| > d` and `|S| > 2^t − 1`.
7. Rewinding one coordinate gives a fresh opening with slack `c_j − c'_j` of operator norm at most `2T` (`HFoldExtraction`). With folding range proofs and no binding collision, `StepSound` gives tight fresh witnesses and reconstructs `w₀ = w* − Σ c_j w_j` with slack one.
8. Figure 3 keeps `u` fixed. Its ghost zero witness requires the specialized map to have zero constant term (`HBootComplete`, `HBootSound`). DR-015 section 7 explains the caveat for CCS constants.

The fold sends `t + binom(k+d,d) − 1 − k` ring elements in three rounds
(`QuotientCounts`). DR-015 fixes the evaluation point and runs the fold at
`k = d = 1` with fresh seed powers and error zero. Only `F` remains on the wire.
DR-027 stacks the claims. The grid argument alone gives no probabilistic
result for `k > 1` or Fiat-Shamir guarantee. See [DR-002](DR-002-v1-scope.md)
and the [Lean targets](../../formal/tests/V1/SlackFold.lean).

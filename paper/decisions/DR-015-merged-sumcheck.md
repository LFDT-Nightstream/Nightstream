# DR-015: One sum-check for Π_CCS, Π_NC and the accumulator's claims

Status: **Accepted** 2026-10-28. Proposed 2026-10-27. DR-022, DR-023
and DR-026 amended the profile. DR-027 stacked the claims and DR-030
moved the check to the lane cube. This record describes the original
square CCS construction.

DR-010 folded two points, so even linear witness claims required a
degree-24 fold. Use DR-006 option (C) in one sum-check. SuperNeo
section 7.3, Lemmas 7 and 8 and Theorem 12, and Cyclo Figure 3 step 4
supply the precedents. Check the range of the fresh witness only.
This changes the composition in Definition 7 and Corollary 1.

## 1. What the accumulator carries

The instance is `(cm, r, Y, β, e, u)`. Carry the point `r` as a parameter.
Take `L₀(u,w) = w` and `L_l(u,w) = M_l^priv w′`, where `w′` replaces
column zero by `u`. Each claim `Y_l` supplies one row per extension
coordinate. Row `i = 2l + a` is
`coord_a(Σ_j eq(r,j) L_l(u,w)_j − Y_l)`.
The relation checks `A w = cm`, the norm bound and
`Σ_i pow_i(β) row_i = e`. Fixing the point makes each row linear
(`PointAccRelation`).

## 2. The merged sum-check

1. Draw `α`, then `β_lo`, then `γ`. The CCS zero check uses `α_hi`. The low coordinates of `β_lo` batch the old accumulator's coefficients.
2. Check `Q(X) = eq(X,α)(NC(w̃₁(X)) + γ F(X_hi)) + γ² Acc(X)` with sum `γ² v_acc`. Here `NC(y) = (y+1)y(y−1)` and `F` evaluates the CCS terms on the full fresh assignment. The accumulator term is `Σ_{l,a} K̃_{l,a}(X_lo) ẽ_a(X_hi) L̃_l(X)`. The tilde denotes multilinear extension. Use `e_a(j) = coord_a(eq(r,j))`, the coefficient table of `L_l`, and the coefficient weights `K` of `p ↦ ct(ê(β_lo) pow_i(β) p)`. Apply that same twist to `e + Σ_i pow_i(β) coord_a(Y_l)` and take its constant term for `v_acc`.
3. Check coefficient variables first at degree four, then position variables at `max(4, deg + 1)`. Recover each linear coefficient from the running claim (DR-007).
4. At `r′`, send fresh claims `Y′₁` then accumulator claims `Y′₀` at `r′_hi`.
5. Check the final value with DR-003's constant-term reading and DR-014's public contribution. Evaluate `K̃_i(y)` by applying the same linear map to the polynomial with coefficients `eq(idx⁻¹(t),y)`. For quadratic generator `v`, write `p = eq(r,x)`, `p′ = eq(conj(r),x)`. Then `ẽ₀(x) = (p+p′)/2` and `ẽ₁(x) = (p−p′)/(2v)`.

DR-030 section 3 changes the dependence on coefficient variables,
their degree and the accumulator batching. [SPEC.md](../../SPEC.md)
gives the lane equations.

## 3. The fold at degree 1

1. Draw `σ` after both sets of claims. The old `β` would constrain only one combination chosen before the claims.
2. Use the seed `(σ, σ², σ⁴)` and error zero for the eight original rows. The sum-check consumed the old relaxation.
3. Draw `δ`, absorb `F₁,…,F_t`, draw `α_f`, then `c`. Degree one leaves no `g`.
4. Carry `r′_hi`. Combine commitments and claims with weights `1,c`. Set `u* = u₀ + c`, `β* = β_in + α_f δ⃗` and `e* = Σ_i F_i α_f^i`.

## 4. The transcript

The tag counts only matrix rows in `n = sν`. A further `ν` witness
rows belong to the range proof. The original R1CS thus used `n = 6`
and `d = 1`. DR-007 gives the order. DR-027 adds readings and `λ⃗`
before the stacked claims.

## 5. Soundness

The original R1CS tree takes two values per coordinate of `α` and
`β_lo`, three of `γ`, five per round, eight each of `σ` and `δ`, four
of `α_f` and two of `c`. The following steps require accepting output
witnesses on that tree and unit differences in the challenge grids.

1. Rewind `c` to obtain a relaxed fresh opening.
2. Compare accepted outputs to establish one fresh opening across paths, subject to binding.
3. Reconstruct the accumulator before assuming fresh shortness. `aff_collision_spec` bounds the collision by `6T γ_out` for outputs bounded by `γ_out`. A zero collision gives consistency.
4. With fixed openings, `HFoldSound` gives every fresh row. Eight distinct seeds with unit differences recover the accumulator rows (`SigmaSeed`).
5. Exact claims make every final check an evaluation of the same polynomial (`MergedFrontEndTree`).
6. `MergedFrontEndFresh` gives the coefficient range and the CCS statement with the public coordinates fixed. The old accumulator satisfies its equation.

## 6. Completeness

On honest inputs the fresh range and CCS terms vanish on the cube.
Exact claims make the new rows zero, so the honest fold sends zero
`F`. After `n` folds from zero the bound is `n T (b − 1)`.
The separate interactive binding route counts paths on fixed openings
and rewinds only `c` (DR-002). DR-013 covers the non-interactive gap.

## 7. DR-014's final check and the deferred boot

Check the commitment, bound and relaxed equation at the carried point,
using private cells only. A boot would need claims there for every
decomposition part. Fixing `u` leaves a constant from column zero.
DR-001 item 8 would require treating it as a variable.

## Alternatives

1. Keep DR-001's fold and Definition 6's relaxation. Cyclo's random linear combination (Figure 3 steps 5 and 6, SuperNeo section 7.4) saved another 1,008 bytes but changed both. At `Φ_43`, merging cut 52 rounds to 29, 14,384 bytes to 8,240 and 5,628 accumulator elements to 1,810. A separate point update took 104 rounds and missed DR-012's target.
2. DR-027 resolved the stacking choice on 2026-11-18. Outside human review remains open.

## Original proof obligations

These item numbers identify the original [front end](../../formal/tests/V1/MergedFrontEnd.lean)
and [fold](../../formal/tests/V1/MergedStep.lean) obligations.

1. Linear claim rows at a fixed point and the zero starting instance.
2. The sum of `Acc` minus `v_acc` equals the twisted constant term of the old equation's residual.
3. Front-end completeness and soundness on trees with fixed openings.
4. The degree-one fold with a fresh seed and zero error (`MergedFold`).
5. Consistency of both openings up to a bounded collision.
6. Step completeness, tree extraction and the interactive count.
7. Backward extraction with the point carried at each node.
8. The original proof and accumulator sizes above.
9. Agreement of the executable step and final check, including rejection cases.

## Open

Omitting the honest zero `F` would change the reachable relaxation.
Cyclo's public prefix, Gruen's round encoding and `k > 1` were separate
alternatives. At the original profile a two-step run peaked at 7.0 GiB
RSS (2026-10-29). The cost of full-size CPU proving remained open.

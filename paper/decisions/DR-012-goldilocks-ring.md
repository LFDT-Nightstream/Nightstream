# DR-012: Goldilocks with the ring F_q[X]/(Φ_43)

Status: **Superseded by DR-022** on 2026-11-13 for the field and ring.
Accepted 2026-10-22, amended 2026-10-27 and by DR-015, DR-020, DR-026
and DR-027. The target and reporting convention survive.

## Security target

The component target is 120 bits, with at least 119 bits above `2^24`
rows. The [separate end-to-end requirement](../../SPEC.md#1-status-and-authority)
is at least 100 bits. These are selection criteria.

- For the interactive step use AFK22's exact `Er(k; N)`. The 2026-10-23 decision accepts a concrete binding extractor threshold near 119.4 bits to keep the extension degree at two. The search miss term is separate. The AFK22 extraction tree prevents a useful concrete reduction by that route (DR-002).
- Since 2026-11-14 the shared Module-SIS target uses ADPS16's quantum core-SVP model at the largest extraction bound. Report the default lattice-estimator model alongside it. The former convention used the default with `β₂ = β_∞ √(mN)` across the full witness width. The paper leaves its convention unstated. The inference came from matching SuperNeo and Table 5, with widths scaled from Table 3. The unfinished infinity-norm run supplied no estimate.
- The sponge design uses four capacity words and the Poseidon2 reference's 128-bit rule (DR-008). Fiat-Shamir and recursive extraction have separate assumptions (DR-013 and DR-018).

The historical calibration used Sage 10.9 and lattice-estimator
`3e48ef42`. The 2026-10-28 comparison covered 45 calibration cases
and 14 on `Φ_43`. At rank 29 the reported figures were 155.17 default,
127.90 classical and 116.07 quantum. That profile predates the shared
quantum target. Estimator outputs are external inputs to the argument.

## Historical decision

1. Share the Goldilocks field `q = 2^64 − 2^32 + 1` with Starstream. The paper's `X^32 + 1` splits completely there. Its challenge differences need not be units.
2. Use `Φ_43 = 1 + X + … + X^42`. Goldilocks has order 42 modulo 43. The ring fit 41 ternary digits and reduced the proof from 17,648 to 14,384 bytes at DR-010's step (`merged_costs.py`, `39621a4`). It replaced SuperNeo's `X^54 + X^27 + 1`.
3. Use `E = F_q[u]/(u² − 7)` for sum-checks.
4. Keep the symmetric box `[−4,4]^42`. After DR-015 the alternative `[−3,4]^42` saved nothing in expansion.
5. Cyclic convolution modulo `X^43 − 1` followed by subtraction of the top coefficient gives the factor `2‖c‖₁`, hence `T = 336` for the box.
6. Measure the operator norm by the maximum absolute row sum of the centered multiplication matrix.
7. Set `κ = 29` at `m = 2^23`.
8. Pad 42 coefficients to 64 slots for Π_NC.
9. Use SuperNeo Lemma 6's constant-term reading with `t₀ = c₀` and `t_i = −Σ_{j=1}^{42−i} c_j` for positive indices below 42.
10. Use Plonky3's width-16 Goldilocks permutation and the corresponding 42-coefficient sampling and key layout.

SuperNeo's `d` denotes our `N`, its `n_R` our witness length `m`,
and its `m` the circuit row count (Definitions 1, 19 and 22).
DR-022 replaces the profile. The historical Lean targets were removed.

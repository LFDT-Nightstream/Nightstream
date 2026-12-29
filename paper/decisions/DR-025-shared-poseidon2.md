# DR-025: The Poseidon2 rule shared with SuperNeo

**Accepted 2026-11-14.** Amends DR-008 and DR-022. A same-day amendment
allowed separate exponents. [DR-026](DR-026-poseidon2-x7.md) replaced
that choice and the cubic instance. The round rule, generator and
diagonal still apply.

## Shared parameters

Use the reference Grain LFSR for the chosen round counts and SuperNeo's
internal diagonal. For `y_i = Σ_j x_j + d_i x_i`, the diagonal is
`[1, 2, −2, 3, −3, 4, −4, −5, 6, −6, 7, −7, 8, −8, 9, −9]`.
Keep Plonky3's `M_4 = circ(2, 3, 1, 1)` and `M_E = circ(2 M_4, M_4, …)`.

At eight full rounds take the larger partial-round count from the
reference rule with its margin and the designer bound of Bak and
Hostettler (ePrint 2026/1905 §6, `C_res2 ≥ 2^128`). This gave 43 for
`x³` and 22 for `x⁷`. The [parameter checker](../checks/poseidon2_params.py)
records the rule and diagonal checks. See also Poseidon2, ePrint
2023/323 §5.2, and SuperNeo PR 266.

## Why the exponents briefly differed

DR-019's cubic gate used 171 rows per cubic permutation and 300 for
seventh powers. SuperNeo's degree-seven gate needed only 150 for
seventh powers. Each project could choose independently because neither
replayed the other's transcript.

Sharing the diagonal simplified agreement. Seven alternating release
runs of two million permutations gave medians of 1,795 ns for DR-022
and 1,822 ns with the shared diagonal and one more partial round.
Those runs showed no native speedup. The cubic permutation of
`(0, …, 15)` began with `0x38a59e67e70fc72b`. DR-026 gives the
replacement vector.

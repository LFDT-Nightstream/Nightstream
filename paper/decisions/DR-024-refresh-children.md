# DR-024: 14 refresh children, shared with SuperNeo

**Superseded by [DR-027](DR-027-stacked-claims.md#dropping-the-refresh) for v1, 2026-11-18.**
Accepted 2026-11-14. The child count applied to DR-020's refresh, which
SuperNeo retained. The shared Module-SIS selection target survived the
removal of refresh. It is 120 bits in ADPS16's quantum core-SVP model
with the default estimate reported alongside it. See [DR-031](DR-031-kappa-16.md).

## Why 14 children

A refresh folded the fresh instance and `K` children onto zero. Binary
children could represent a slot at depth 64 only if
`(K + 1 + 64)T ≤ 2^K − 1`. At DR-020's `T = 336` this required 15.
At DR-022's `T = 128`, 14 covered 10,112 with room to 16,383. Thirteen
held only 8,191 against 9,984 (historical `V1RefreshNumbers`). Both
projects chose `k_rho = 14`. DR-026 changed the maximum size to `2^22`
without changing the bounds.

| At κ = 18, `m = 2^23` | `K = 15` | `K = 14` |
|---|---|---|
| `accBound 64` | 10,240 | 10,112 |
| Refresh MSIS bound `8T(2^K − 1 + 64T)` | 41,942,016 | 25,164,800 |
| Default model | 155.40 bits | 162.10 bits |
| ADPS16 classical | 128.19 bits | 135.20 bits |
| ADPS16 quantum | 116.34 bits | 122.70 bits |

These historical estimates used lattice estimator `3e48ef4`. With DR-025's
simultaneous change to Poseidon2, the 66-step proof shrank from
384,135,573 bytes to 368,762,261. Two M5 Pro runs at each revision
(`9d63f86` and `0a7a7a7`) put the mean refresh time at 14.23 s and
13.37 s. The [measurements](README.md#decision-history) do not isolate either change.

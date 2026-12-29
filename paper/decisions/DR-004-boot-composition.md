# DR-004: a range proof on PGL-Boot's digits, so that extraction composes across boots

Status: **Superseded by DR-020** on 2026-11-10. Proposed 2026-10-20,
accepted then deferred 2026-10-21, parked 2026-10-24. Amended 2026-10-27
and by DR-015, DR-022, DR-024 and DR-026. DR-027 later dropped refresh.
v1 uses neither scheme.

## Why the repair mattered

Theorem 2 and Corollary 1 need slack one. Theorem 3 returns the boot's
input with a product of challenge differences and a larger bound.
These relations fail the matching condition in Kothapalli and Parno's
composition theorem (ERR-PGL-016). Bounding a combination of digits
does not bound each digit. Even choosing unit gaps in a deterministic
grid leaves bound growth (`V1ChainThresholdChosenGaps`).

SuperNeo checks the accumulator witnesses too (line 906). A check on
the whole accumulator or Cyclo's separate refresh changes the architecture.
Π_NC's cost grows with the range. At DR-012's profile checking full
digits added 2,543,648 bytes per boot, against 152,192 for sub-digits.

## Decision

1. Split each of the `k'` digit commitments into `s` sub-digit commitments and check `Σ_i B_s^i t_{j,i} = t_j`.
2. Run DR-003's Π_NC on each sub-digit with coefficient bound `B_d`.
3. Fold each range claim immediately after the boot with `k = 1`. A selector enables the application rows for fresh inputs only. The degree is `max(deg f + 1, log m + 1)`.
4. Recombine tight openings into digits `ŵ_j` bounded by `B_d Σ_{i<s} B_s^i`. Reconstruct `(Σ_j b^j ŵ_j, 1)` without rewinding the boot. `BootRPReconstruction` requires tight digit openings and returns the reconstruction or a binding collision.
5. With `s = k' = 2`, use balanced digits covering `b − 1` and require the next 64 folds plus the sub-digit folds to fit below `b²`. DR-012's profile used `(b,B_s,B_d) = (736,39,19)`. DR-022 changed this to `(304,25,12)` (`V1RepairedProfile`).

## Limits

For schedules with at most 64 folds between boots, `V1ChainInstance`
bounds the repaired chain at 112,123,904 with slack one. The extraction
in `ChainExtraction` needs an accepting deterministic tree and zero
collisions for the witness conclusion. `RepairedScheduleComplete` and
`HonestChainAccepts` cover honest schedules given the range proof,
with `GatedNC` separate. `RepairedChainNonVacuous` uses one witness
entry and one row. See [Chain](../../formal/tests/V1/Chain.lean) and
[Repaired](../../formal/tests/V1/Repaired.lean).

The sub-digit error in `V1DigitKnowledge` lies between `2^−119` and
`2^−118`, outside DR-012's target. DR-020 chose refresh instead.
Open questions include the digit bound and extension degree, estimator
results, batching or a range proof such as LatticeFold+'s, and a
probabilistic extractor for growing depth. HyperNova's IVC proof fixes
the depth. The authors' composition argument remains unknown.

This profile keeps DR-010's step. DR-015 carries a point and needs
claims there for each part. Its CCS constants also require treating
`u` as a variable for DR-001 item 8's zero witness.

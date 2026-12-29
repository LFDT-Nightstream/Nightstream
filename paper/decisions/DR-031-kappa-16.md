# DR-031: Module-SIS rank κ = 16

**Accepted 2026-11-20.** Amends DR-022, DR-027 and DR-028.
[DR-030](DR-030-hybrid-encoding.md) replaced rank 16 with rank 17 on
2026-11-21. DR-033 retained 17 when the key shrank on 2026-11-23.

## Why the key width mattered

DR-028 fixed the key at `2^20` ring elements. Each live column cost
`κ + 1` key elements including the blinding mask and `2κ` ring
products. Keeping SuperNeo's rank 18 carried that cost even though
its profile had a different width (SuperNeo `e57744b`, `neo-params`).

Under DR-012's full-width norm convention and DR-024's target, the
chain was the limiting instance for 64 folds. At bound 16,777,216 the
historical estimates with lattice estimator `3e48ef4` were 160.60
bits by default, 133.74 classical and 121.37 quantum in ADPS16 at rank
16. Rank 15 missed the target. Increasing the width to `2^21` also
put rank 16 below target. [The original estimates](README.md#decision-history) apply to
that key and run cap. Akita prices its own instances separately.

## Effect on compression

Six lane variables, 20 block variables and four row variables gave
a 30-variable key polynomial. Rank 18 had required padding to 32
rows. At rank 16 the schedules needed no padding, so keeping the old
schedules would have doubled the cells. The step proof omitted the
commitment and kept its length. The smaller circuit and witness
shortened the uncompressed proof by 2,993,152 bytes.

Five alternating pairs with the same block at both ranks used
`7cf9457` as the baseline. Each run averaged three folds. The `bits`
median fell from 2.104 s to 1.990 s, with one slower pair. Peak
footprint fell from 22.6 to 21.0 GB. The [original measurements](README.md#decision-history)
include the load and the smaller test application.

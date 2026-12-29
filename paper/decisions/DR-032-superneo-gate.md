# DR-032: SuperNeo's row `a·b − c + s⁷`

**Accepted 2026-11-23.** Supersedes DR-019 decision 1. Retains DR-026's
fourth form, four matrices and degree seven.

## 1. The row

Use SuperNeo's `GatePolynomial.termData` for
`(Az)·(Bz) − Cz + (Sz)^7 = 0`. The terms are `(1, [0, 1])`,
`(−1, [2])` and `(1, [3, 3, 3, 3, 3, 3, 3])`. Once seventh powers
had their own term, the repeated `b` no longer saved S-box rows.
Two-square products consumed 504,026 of the Small memory block's
1,031,442 columns. A bilinear term restores one-row products.

## 2. Digit checks

The sampler used cubic constraints on non-bits. For a quinary
coefficient `c`, set `s = c²`, `w = c(s − 1)` and require
`w(s − 4) = 0`. For a ternary digit `t`, require `u = t(t − 1)`
and `u(t − 2) = 0`. This costs 222 extra rows and columns per draw
([`drawFC_sized`](../../formal/ProtogaLattice/Proofs/Circuits/Gadgets/GadgetSize.lean)).
[DR-035](DR-035-compact-lane.md) describes the compact alternative.

## 3. The memory compiler

Follow SuperNeo's `Layout/R1CS.lean`. A general product costs one
row and one output column. A sum with at most one product of linear
forms needs one row and no new column (`bilinearForm`). Bit-gated
rows no longer need H8's square. The Starstream converter preserves
its S-box rewrite and bit rows and copies other R1CS rows with `s = 0`.

## 4. Sizes

At the then-current size `F′` fell from 106,943 to 95,434 columns
and from 107,014 to 95,505 rows. The Small memory block fell to
522,874 ring elements.

## 5. Joined segments

Two release trials on a Mac mini timed the Small fold at 1.553 and
1.620 s, down from 2.726 and 2.818 s. Interleaving took 0.303 to
0.321 s per fold. See the [original assembly counts and timings](README.md#decision-history).
The generic prover kept evaluating terms. Position rounds used only
7 ms of H6c's 179 ms fold, leaving little scope for SuperNeo's
specialized kernel.

## 6. Step and encoding

The degree and number of matrices stayed fixed. Removing one index
shortened the term list by a word, changing `pp` and every circuit
package using the gate. DR-009's golden circuit has its own CCS.
[DR-030's cost model](../checks/hybrid_costs.py) retains the old row.

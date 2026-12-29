# DR-019: The row `a·b·b = c` replaces R1CS

**Accepted 2026-11-10.** Supersedes DR-018 item 4 and amends Phase 9 decisions 4 and 5.
[DR-032](DR-032-superneo-gate.md) supersedes decision 1.

## 1. The cubic row

Poseidon2 used 310,800 of the recursive verifier's 335,480 R1CS rows at
`2^19`. The prover skipped public padding, so reducing the number of occupied
rows and columns mattered more than shrinking the package.

The constraint `(Az)·(Bz)² = Cz` kept three matrices. A fourth would have
required more claims and new step proofs. The cubic row computed `x^7` in
two rows, `t = x³` and `y = x·t²`, down from four. A bit still selected
between two values in one row because `b² = b` for a bit. General products
cost twice as much. In unit 3, over odd `q`, the two rows `(x+y)² = s` and
`(x−y)² = s − 4v` gave `v = xy`.

Unit 1 retired three targets specific to the R1CS hash example. Unit 4
changed the circuit layer, application builder and assembly. General CCS
tests could still use R1CS. The repeated matrix index changed the CCS
words and hence every application digest. At fixed size the step proof
kept its length, but a Poseidon2 trace now used 300 columns instead of 600.

## Cost on the original parameters

At `2^19`, `FPrimeV1` counted 189,984 rows and 193,512 columns after the
change. Giving each sampled coefficient its own column saved 926,113
cells in the recount. Unit 6 chose the smallest package that fit, `2^18`, with
69,652 columns left for applications.

Unit 5 measured the Lean package at `1349743` on a Mac mini on 2026-11-10.
With five links, the median of five 64-step run medians was 1.435 s
(range 1.423 to 1.566 s) at `2^18` and 1.455 s at `2^19`. The smaller
package halved the final proof to 88,112,517 bytes. The 2.37 s R1CS
result and SuperNeo's 1.70 s target came from separate runs. The advantage
depended on the mix of hashes and products. See the [original counts and measurements](README.md#decision-history).

## Later rows

DR-022 used a cubic S-box and DR-025 changed the round count. DR-026
added `s⁷` to the cubic row, so a seventh power took one row. It also
set `Params.v1.degCCS` to 7. DR-032 restored single-row products with
`a·b − c + s⁷ = 0`.

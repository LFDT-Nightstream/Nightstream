import ProtogaLattice.Claims.Fold.LaneKeyCodec
import ProtogaLattice.Claims.Fold.Retry
import ProtogaLattice.Claims.Fold.Paper
import ProtogaLattice.Claims.Fold.Repaired

/-!
# PGL-Fold and the DR-001 repair

Figure 2 of [ProtogaLattice](https://eprint.iacr.org/2026/1317) uses the fixed-coordinate
challenge from [Cyclo](https://eprint.iacr.org/2026/359). ERR-PGL-003 gives a counterexample
to Figure 2's knowledge soundness for the constraint equations (`theorem2Soundness_false` in
`tests/Paper/Counterexamples.lean`). DR-001 changes the verifier
and homogenizes the accumulator relation to recover extraction of satisfying witnesses.
-/

import ProtogaLattice.Claims.CCS.Linearization
import ProtogaLattice.Claims.CCS.Encoding
import ProtogaLattice.Claims.CCS.MergedStep

/-!
# Cyclo-style CCS linearization

[Cyclo](https://eprint.iacr.org/2026/359), Sections 7.1–7.3, gives the coefficient evaluation
map and the field CCS linearization. DR-010 specializes the encoding to balanced ternary.
DR-014 binds the public columns. DR-015 checks the linearized rows inside PGL's merged sum-check.
-/

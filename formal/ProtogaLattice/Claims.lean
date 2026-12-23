import ProtogaLattice.Claims.Ring.Toom8x4
import ProtogaLattice.Claims.Fold
import ProtogaLattice.Claims.FPrime
import ProtogaLattice.Claims.IVC
import ProtogaLattice.Claims.History
import ProtogaLattice.Claims.CCS
import ProtogaLattice.Claims.Nebula
import ProtogaLattice.Claims.Compiler
import ProtogaLattice.Claims.Compression
import ProtogaLattice.Claims.Cost
import ProtogaLattice.Claims.Security

/-! # Public protocol claims

The radix-7 profile exposes [augmented circuit claims](Claims/FPrime/V2Key28.lean) and
[conditional extraction claims](Claims/IVC/V2Key28KnowledgeSoundness.lean).

Each component exposes the claims in its child modules. The theorem signatures give their exact
hypotheses. See `Claims/README.md` for the claims and assumptions by declaration. -/

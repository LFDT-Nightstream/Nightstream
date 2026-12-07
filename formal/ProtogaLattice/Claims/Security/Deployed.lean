import ProtogaLattice.Claims.Security.Deployed.Verifier
import ProtogaLattice.Claims.Security.Deployed.CompressedHistory
import ProtogaLattice.Claims.Security.Deployed.Akita.Folding
import ProtogaLattice.Claims.Security.Deployed.Akita.Setup
import ProtogaLattice.Claims.Security.Deployed.Akita.Child
import ProtogaLattice.Claims.Security.Deployed.Akita.Extension
import ProtogaLattice.Claims.Security.Deployed.Akita.Terminal.Opening
import ProtogaLattice.Claims.Security.Deployed.Akita.Terminal.Nonce
import ProtogaLattice.Claims.Security.Deployed.Akita.Terminal.Recovery

/-!
# Executable lane verifier, interactive fold and compressed final proof

DR-013 distinguishes Fiat–Shamir transcript replay from interactive extraction.
DR-018 composes fold and final-decider errors for the single-function IVC.
-/

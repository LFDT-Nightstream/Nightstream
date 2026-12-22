import ProtogaLattice.Proofs.FPrime.Key28Claims

/-! # Public radix-7 augmented circuit claims

`v2Key28_augmented` relates satisfying assignments to transitions and honest encodings.
`v2Key28_base` specializes the construction to the reference block.
-/

namespace ProtogaLattice.Claims.FPrime

export Exec.Circuit.Key28Claims (Key28Augmented Key28Base v2Key28_augmented v2Key28_base)
export Exec.Circuit (v2Key28_fprime_sound v2Key28_fprime_encodes v2Key28_fprime_base)

end ProtogaLattice.Claims.FPrime

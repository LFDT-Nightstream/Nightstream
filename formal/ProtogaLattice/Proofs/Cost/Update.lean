import ProtogaLattice.Spec.IVC.Compiler.Model

/-!
# Affine time for a complete encoded v1 prefix update
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel

/-- A single finite machine extends every accepted v1 prefix on valid advice. Its step bound
is affine in the byte length of the entire encoded request, including configuration and proof.
HyperNova Definition 11(iv) states the per-step prover bound in terms of the applied function's
size and the total number of functions. -/
def uniform_update_time : Prop :=
  ∃ (M : Turing.TM2ComputableAux UInt8 UInt8) (a b : ℕ), (∀ k, Finite (M.tm.Γ k)) ∧
    ∀ u : Update, Update.Accepted u →
    Nonempty (Turing.TM2OutputsInTime M.tm ((Update.inputBytes u).map M.inputAlphabet.invFun)
      (some ((Update.nextBytes u).map M.outputAlphabet.invFun))
      (a * (Update.inputBytes u).length + b))

end ProtogaLattice.Exec.IVC.CompilerModel

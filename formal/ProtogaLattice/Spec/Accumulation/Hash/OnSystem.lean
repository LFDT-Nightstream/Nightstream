import ProtogaLattice.Spec.Accumulation.Hash.Compiled

/-!
# A compiled step on another equation system, and with another transcript tag

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). The two
step circuits of variant R have different equation systems and one compiled accumulation step
otherwise: the same trees, heights, coordinates and parameters. Their transcripts' tags differ
in one capacity element. The refresh circuit runs one verifier for both, with that element on a
column.

* `CompiledStep.onSystem`: a compiled step with its equation system replaced.
* `CompiledStep.withTag`: a compiled step with its transcript's tag replaced.
* `Statement.onSystem`, `Statement.offSystem`, `Proof.onSystem`, `Proof.offSystem`: a statement
  and a proof of a step as those of the step on another system, and back.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree

variable {F K : Type} [Field F] [Field K] [Algebra F K] {c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ) (S : EquationSystem F m κ k)

/-- The compiled step on the equation system `S`, with nothing else changed. -/
def onSystem : CompiledStep F K c m κ k ν lam l₂ s t ρ :=
  { Z with step := { Z.step with system := S } }

/-- The compiled step with the transcript's tag `τ`, with nothing else changed. -/
def withTag (τ : Fin c → F) : CompiledStep F K c m κ k ν lam l₂ s t ρ :=
  { Z with tag := τ }

variable {Z}

/-- A statement of a step as a statement of the step on the system `S`. -/
def Statement.onSystem (x : Z.Statement) : (Z.onSystem S).Statement :=
  ⟨x.xs, x.freshRoot, x.olds⟩

/-- A proof of a step as a proof of the step on the system `S`. -/
def Proof.onSystem (π : Z.Proof) : (Z.onSystem S).Proof :=
  ⟨π.μs, π.first, π.ν₀, π.second, π.freshOpen, π.oldOpen⟩

variable {S}

/-- A statement of the step on the system `S` as a statement of the step. -/
def Statement.offSystem (x : (Z.onSystem S).Statement) : Z.Statement :=
  ⟨x.xs, x.freshRoot, x.olds⟩

/-- A proof of the step on the system `S` as a proof of the step. -/
def Proof.offSystem (π : (Z.onSystem S).Proof) : Z.Proof :=
  ⟨π.μs, π.first, π.ν₀, π.second, π.freshOpen, π.oldOpen⟩

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep

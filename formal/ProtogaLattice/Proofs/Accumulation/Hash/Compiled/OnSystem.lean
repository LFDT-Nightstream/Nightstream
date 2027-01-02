import ProtogaLattice.Spec.Accumulation.Hash.OnSystem

/-!
# The compiled verifier reads the equation system through the dummy claim alone

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R).
`CompiledStep.AcceptsOn` reads the step's equation system in one place: the dummy claim that
pads the step's claims (`StepInput.claims`).

* `challengesOn_onSystem`: the challenges do not depend on the system.
* `acceptsOn_onSystem`, `acceptsOn_offSystem`: for a system with the step's dummy claim, the
  verifier of the step on that system accepts exactly what the step's verifier accepts.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  {Z : CompiledStep F K c m κ k ν lam l₂ s t ρ} (S : EquationSystem F m κ k)

theorem challengesOn_onSystem (O : Block F r c → Block F r c) (x : Z.Statement)
    (new : AccInstance Z.acc.Digest K m κ ν) (π : Z.Proof) :
    (Z.onSystem S).challengesOn O (x.onSystem S) new (π.onSystem S) = Z.challengesOn O x new π :=
  rfl

/-- The step's claims on a system with the same dummy claim are the step's. -/
theorem claims_onSystem (hd : (dummyClaim S : Claim K m κ ν) = dummyClaim Z.step.system)
    (x : Z.Statement) (μs : Fin Z.fresh.width → K) (τs : Fin Z.fresh.width → Fin m → K) :
    (Z.onSystem S).claims (lam := lam) (x.onSystem S) μs τs = Z.claims x μs τs := by
  show StepInput.claims _ S _ _ = StepInput.claims _ Z.step.system _ _
  unfold StepInput.claims
  rw [hd]
  rfl

/-- **The step on a system with the same dummy claim accepts what the step accepts.** -/
theorem acceptsOn_onSystem (hd : (dummyClaim S : Claim K m κ ν) = dummyClaim Z.step.system)
    (O : Block F r c → Block F r c) (x : Z.Statement) (new : AccInstance Z.acc.Digest K m κ ν)
    (π : Z.Proof) :
    (Z.onSystem S).AcceptsOn O (x.onSystem S) new (π.onSystem S) ↔ Z.AcceptsOn O x new π := by
  have e := claims_onSystem (lam := lam) S hd x π.μs (Z.challengesOn O x new π).1
  have e₇ := congrArg (fun cl => StepAccepts Z.step cl
    ⟨π.first, 0, π.ν₀, new.claim.η, π.second, new.claim.μ⟩ (Z.challengesOn O x new π).2
    (Z.opened π)) e
  constructor
  · rintro ⟨h₁, h₂, h₃, h₄, h₅, h₆, h₇⟩
    exact ⟨h₁, h₂, h₃, h₄, h₅, h₆.trans (congrArg (fun cl => outClaim cl _ _ _ _) e), e₇.mp h₇⟩
  · rintro ⟨h₁, h₂, h₃, h₄, h₅, h₆, h₇⟩
    exact ⟨h₁, h₂, h₃, h₄, h₅, h₆.trans (congrArg (fun cl => outClaim cl _ _ _ _) e.symm),
      e₇.mpr h₇⟩

/-- **The step accepts what the step on a system with the same dummy claim accepts.** -/
theorem acceptsOn_offSystem {S : EquationSystem F m κ k}
    (hd : (dummyClaim S : Claim K m κ ν) = dummyClaim Z.step.system)
    (O : Block F r c → Block F r c) (x : (Z.onSystem S).Statement)
    (new : AccInstance Z.acc.Digest K m κ ν) (π : (Z.onSystem S).Proof) :
    Z.AcceptsOn O x.offSystem new π.offSystem ↔ (Z.onSystem S).AcceptsOn O x new π :=
  (acceptsOn_onSystem S hd O x.offSystem new π.offSystem).symm

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep

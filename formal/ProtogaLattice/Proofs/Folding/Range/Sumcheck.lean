import ProtogaLattice.Proofs.Folding.Sumcheck

/-! # DR-003 range checks under replacement of all sum-check rounds -/

namespace ProtogaLattice.Exec.NCRqProverC

open ProtogaLattice.Math ProtogaLattice.RoK ProtogaLattice.Relations ProtogaLattice.Protocols

variable {q r N M m κ ℓ ℓ₀ ℓ₁ n : ℕ} [Fact q.Prime] [NeZero N]

abbrev Rounds (P : NCRqProverC q r N ℓ) :=
  ∀ α γ, SumcheckProverC.Replacement (P.sc α γ)

def replace (P : NCRqProverC q r N ℓ) (S : P.Rounds) : NCRqProverC q r N ℓ :=
  { P with sc := fun α γ => (S α γ).run }

theorem replace_toSpec [Fact (NonSquare q r)] (P : NCRqProverC q r N ℓ) (S : P.Rounds) :
    (P.replace S).toSpec = P.toSpec := by
  simp only [replace, toSpec, SumcheckProverC.Replacement.toSpec]

variable [Fact (NonSquare q r)] (b : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
  (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (w : Fin m → RqC q N)

omit [NeZero N] in
theorem accepts_eq (P : NCRqProverC q r N (ℓ₀ + ℓ₁)) (S : P.Rounds)
    (ρ : NCPath (Fq2 q r) (ℓ₀ + ℓ₁)) :
    (P.replace S).accepts b idx ρ = P.accepts b idx ρ := by
  apply Bool.eq_iff_iff.mpr
  simp only [accepts, ncRqVerify, ncAcceptsC_iff, replace, SumcheckProverC.msgs,
    SumcheckProverC.Replacement.agree]

/-- Supply the coefficient table before the challenge draws, as in `ncRqHonestC`.
A caller with a cached table can reuse it by proving that it has the same entries. -/
def ofLine (L : ∀ γ : Fq2 q r, TExpr.Line (ncTExpr b γ 1))
    (T : Vector (Fq2 q r) (2 ^ (ℓ₀ + ℓ₁)) := cfTabVec (r := r) idx pos w)
    (hT : T = cfTabVec (r := r) idx pos w := by rfl) :
    (ncRqHonestC (r := r) b idx pos w).Rounds :=
  fun α γ =>
    let S := (L γ).replace (eqTabs α fun _ : Fin 1 => T)
    ⟨S.toSumcheckBox, by
      intro i pre
      rw [S.agree, hT]
      rfl⟩

theorem complete (hM : N ≤ M) (hb : 1 ≤ b)
    (A : Matrix (Fin κ) (Fin m) (NegaQ q N)) (f : Fin n → MvPolynomial (Fin m) (NegaQ q N))
    {cm : Fin κ → NegaQ q N}
    (hw : FreshRel (negaNorm q N) A f (b - 1) cm fun j => RqC.toRq (w j))
    (S : (ncRqHonestC (r := r) b idx pos w).Rounds) (ρ : NCPath (Fq2 q r) (ℓ₀ + ℓ₁)) :
    let P := (ncRqHonestC b idx pos w).replace S
    P.accepts b idx ρ = true ∧
      FoldRel (negaNorm q N) A (withRP f (ncFRP (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r)) pos)) (b - 1) 1
        ⟨cm, fun i => RqC.toRq (P.xRP ρ i)⟩ ⟨fun j => RqC.toRq (w j), 1⟩ := by
  simp only [accepts_eq]
  exact ncRqC_complete hM hb idx pos A f hw ρ

end ProtogaLattice.Exec.NCRqProverC

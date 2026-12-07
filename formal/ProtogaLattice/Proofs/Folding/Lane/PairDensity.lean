import ProtogaLattice.Proofs.Folding.Lane.Bind

/-!
# Density of collision witnesses after selecting a pair of accepting final challenges

DR-030 §3. This bound applies to each chosen pair and supplies the density premise for
retry schedules that use correlated samples.
-/

namespace ProtogaLattice.Protocols

open Finset Fintype Math Relations RoK
open scoped Matrix

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  (rt : RingTwist cr) {ℓ₁ ℓz m s κ t ℓ₂ : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
  (lay : Layout q ℓz m D) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) [Fact q.Prime]

open Classical in
theorem lane_pair_density {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {b : ℕ} (hb : 1 ≤ b)
    (hDM : D ≤ M) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet N) (S : Finset E)
    (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (cm1 : Fin κ → R)
    (pr : StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t) (γ : ℕ) :
    let G := stackPaths S ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ ×ˢ Ch.C
    let Acc := LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr
    let X := stepTuples G Ch.C
    let ε : ℚ := (#{y ∈ X | Acc y} : ℚ) / #X
    let εbind : ℚ := ((ν + t : ℕ) : ℚ) / #Ch.C + ((laneUnits ℓ₀ ℓ₁ b cs.degree + ℓ₂ : ℕ) : ℚ) / #S
    ∀ (ρ : StackPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) (δ α c c' : R),
      c ∈ Ch.C → c' ∈ Ch.C → c ≠ c' → Acc (ρ,δ,α,c) → Acc (ρ,δ,α,c') →
      ¬ LaneBindValid cr bE rt pos lay N A cs P x b γ Ch.T inst cm1 (bindExtract pr ρ δ α c c') →
      ε - εbind ≤ (#{y ∈ X | Acc y ∧ bindCollision pr ρ δ α c c' y ≠ 0} : ℚ) / #X := by
  intro G Acc X ε εbind ρ δ α c c' hc hc' ne first second invalid
  by_cases hε : εbind < ε
  swap
  · exact (sub_nonpos.mpr (le_of_not_gt hε)).trans (by positivity)
  have haff : ∀ y, Acc y → IsAffOpening N A γ
      (Fin.cons inst.cm fun _ => cm1 : Fin (1+1) → Fin κ → R) (fun _ => y.2.2.2)
      (stepOut1 pr y) := fun y hy => hy.isAffOpening
  set bc := bindCount 1 ν t
    ((laneUnits ℓ₀ ℓ₁ b cs.degree + ℓ₂) * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀ + ℓ₂) * #Ch.C) #G #Ch.C
    with hbc
  have hpairs : #G * #Ch.C ^ 2 ≤ bc := by
    rw [hbc, bindCount, one_mul]
    exact Nat.le_add_right _ _
  have hXpos : 0 < #X := by
    by_contra h0
    have hε0 : ε = 0 := by
      show (#{y ∈ X | Acc y} : ℚ) / #X = 0
      rw [Nat.eq_zero_of_not_pos h0, Nat.cast_zero, div_zero]
    have : (0 : ℚ) ≤ εbind := by positivity
    linarith
  have hX : #X = #G * #Ch.C ^ 3 := card_stepTuples G Ch.C
  have hG0 : 0 < #G := Nat.pos_of_mul_pos_right (hX ▸ hXpos)
  have hC0 : 0 < #Ch.C := Nat.pos_of_ne_zero fun h => by simp [hX, h] at hXpos
  have hS0 : 0 < #S := by
    have h := hG0
    rw [card_product, card_stackPaths] at h
    exact Nat.pos_of_ne_zero fun hS => by simp [hS] at h
  have hν : 1 ≤ ν := Fin.pos_iff_nonempty.mpr bE.index_nonempty
  have he : (bc : ℚ) / #X = εbind := by
    rw [hX, Nat.cast_mul, Nat.cast_pow, bindCount_div hG0 hC0, lane_bindError_eq hν S hS0 hC0]
  have hXq : (0 : ℚ) < #X := by exact_mod_cast hXpos
  have hgt : bc < #{y ∈ stepTuples G Ch.C | Acc y} := by
    have hlt : (bc : ℚ) / #X < (#{y ∈ X | Acc y} : ℚ) / #X := by
      rw [he]
      exact hε
    rw [div_lt_div_iff_of_pos_right hXq] at hlt
    exact_mod_cast hlt
  have cores := aff_bind_extract (G := G) Ch pr haff
    (fun o ho0 ho1 hinv => lane_step_bind_count cr ctw idx bE rt pos lay bits hN hb hDM hn Ch S A
      cs P x inst cm1 pr ho0 ho1 hinv) hpairs hgt
  have enough := (cores.2 ρ δ α c c' hc hc' ne first second).2.2 invalid
  change (#{y ∈ X | Acc y} : ℚ) / #X - εbind ≤ _
  rw [← he,← sub_div,div_le_div_iff_of_pos_right hXq,← Nat.cast_sub hgt.le]
  exact_mod_cast enough

end ProtogaLattice.Protocols

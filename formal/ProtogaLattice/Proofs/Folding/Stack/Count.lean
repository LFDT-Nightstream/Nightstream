import ProtogaLattice.Proofs.Folding.Merged.Count
import ProtogaLattice.Spec.Folding.Stack.FrontEnd

/-!
# The stacked front end on fixed openings, counted

Decision records: `paper/decisions/DR-027-stacked-claims.md`, section 8 ("The binding route"), and
DR-002's binding route, which fixes the openings before the challenges and counts the paths.

`stack_sound_tree` needs a tree. Here the openings `(w̄_0, w̄_1)` are fixed and `MergedValidL` at
`toLin` fails. A path is a path `ρ` of the merged front end, then `λ⃗ ∈ S^{ℓ₂}` (`stackPaths`,
`|S|^{2ℓ+ℓ₀+ℓ₂+1}` of them, `ℓ = ℓ₀ + ℓ₁`).

* `stack_count`: every prover is accepted with exact claims on at most
  `(mergedUnits + ℓ₂) · |S|^{2ℓ+ℓ₀+ℓ₂}` paths. If the values `v_1`, `v_0` on `ρ` are not the
  readings of the true claims, `ct(Ŷ_i) = ∑_k eq(λ⃗, bits(k)) v_{i,k}` with exact claims holds for
  at most `ℓ₂ |S|^{ℓ₂−1}` of the `λ⃗` (`card_stack_zeros_le`). If they are, one accepted `λ⃗` makes
  `toMerged` accepted with exact claims on `ρ` (`mergedFinalL_eq_finalV`), which happens on at most
  `mergedUnits · |S|^{2ℓ+ℓ₀}` of the `ρ` (`merged_countL`). So `λ⃗` adds `ℓ₂` units: `221` at v1's
  sizes (`mergedUnits_v1`) with `ℓ₂ = 3`.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset Fintype ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK

section Paths

variable {E : Type*}

/-- The stacked front end's paths: `mergedPaths`, then `λ⃗ ∈ S^{ℓ₂}`. -/
def stackPaths (S : Finset E) (ℓ₀ ℓ ℓ₂ : ℕ) : Finset (StackPath E ℓ₀ ℓ ℓ₂) :=
  mergedPaths S ℓ₀ ℓ ×ˢ piFinset fun _ : Fin ℓ₂ => S

theorem card_stackPaths (S : Finset E) (ℓ₀ ℓ ℓ₂ : ℕ) :
    #(stackPaths S ℓ₀ ℓ ℓ₂) = #S ^ (2 * ℓ + ℓ₀ + ℓ₂ + 1) := by
  rw [stackPaths, card_product, card_mergedPaths, card_piFinset, prod_const, card_univ,
    Fintype.card_fin, ← pow_add]
  ring

end Paths

variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  (rt : RingTwist cr) {ℓ₁ m s κ t ℓ₂ : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
  (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) [Fact q.Prime]

open Classical in
/-- The stacked front end on fixed openings, counted. If `MergedValidL` at `toLin` fails for
`(w̄_0, w̄_1)`, every prover is accepted with claims exact for `(w̄_0, w̄_1)` on at most
`(mergedUnits + ℓ₂) · |S|^{2ℓ+ℓ₀+ℓ₂}` of the `|S|^{2ℓ+ℓ₀+ℓ₂+1}` paths. -/
theorem stack_count {b : ℕ} (hb : 1 ≤ b) (hDM : D ≤ M) (S : Finset E)
    (cs : FieldCCS (ZMod q) ℓ₁ ℓ₁ s) (P : Finset (Fin ℓ₁ → Bool)) (x : (Fin ℓ₁ → Bool) → ZMod q)
    (inst : StackAccInst R E κ ℓ₁ s D ν t) (pr : StackProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν)
    {w0 w1 : Fin m → R} (hv : ¬ MergedValidL cr idx bE pos b cs P x (inst.toLin bE rt) w0 w1) :
    #{π ∈ stackPaths S ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ | pr.Accepts cr ctw idx bE rt bits b cs P x inst π ∧
        pr.Exact cr ctw idx bE rt pos bits cs P inst w0 w1 π} ≤
      (mergedUnits ℓ₀ ℓ₁ b cs.degree + ℓ₂) * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀ + ℓ₂) := by
  set G := mergedPaths S ℓ₀ (ℓ₀ + ℓ₁)
  set Λ := piFinset fun _ : Fin ℓ₂ => S
  set mp := pr.toMerged bE pos cs P inst w0 w1
  have hsplit : #{π ∈ stackPaths S ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ |
      pr.Accepts cr ctw idx bE rt bits b cs P x inst π ∧
        pr.Exact cr ctw idx bE rt pos bits cs P inst w0 w1 π} =
      ∑ ρ ∈ G, #{lam ∈ Λ | pr.Accepts cr ctw idx bE rt bits b cs P x inst (ρ, lam) ∧
        pr.Exact cr ctw idx bE rt pos bits cs P inst w0 w1 (ρ, lam)} :=
    card_filter_product _ _ _
  have hgood : ∀ ρ ∈ G, mp.AcceptsL cr ctw idx bE b cs P x (inst.toLin bE rt) ρ ∧
      mp.ExactL bE pos cs P (inst.toLin bE rt) w0 w1 ρ →
      #{lam ∈ Λ | pr.Accepts cr ctw idx bE rt bits b cs P x inst (ρ, lam) ∧
        pr.Exact cr ctw idx bE rt pos bits cs P inst w0 w1 (ρ, lam)} ≤ #S ^ ℓ₂ :=
    fun _ _ _ => (card_filter_le _ _).trans (by simp [Λ])
  have hbad : ∀ ρ ∈ G, ¬ (mp.AcceptsL cr ctw idx bE b cs P x (inst.toLin bE rt) ρ ∧
      mp.ExactL bE pos cs P (inst.toLin bE rt) w0 w1 ρ) →
      #{lam ∈ Λ | pr.Accepts cr ctw idx bE rt bits b cs P x inst (ρ, lam) ∧
        pr.Exact cr ctw idx bE rt pos bits cs P inst w0 w1 (ρ, lam)} ≤ ℓ₂ * #S ^ (ℓ₂ - 1) := by
    rintro ⟨α, βlo, γ, r⟩ _ hg
    set v1 := mergedRead cr ctw idx bE (fun j => r (Fin.castAdd ℓ₁ j))
      (accWt cr ctw idx bE (inst.toLin bE rt) βlo r)
      (fun i => pointVal bE pos (cs.priv P) (fun j => r (Fin.natAdd ℓ₀ j)) i 1 w1)
    set v0 := mergedRead cr ctw idx bE (fun j => r (Fin.castAdd ℓ₁ j))
      (accWt cr ctw idx bE (inst.toLin bE rt) βlo r)
      (fun i => pointVal bE pos (cs.priv P) (fun j => r (Fin.natAdd ℓ₀ j)) i inst.u w0)
    by_cases h1 : pr.v1 α βlo γ r = v1
    · by_cases h0 : pr.v0 α βlo γ r = v0
      · refine (Finset.card_eq_zero.mpr (filter_eq_empty_iff.mpr fun lam _ hp => hg ?_)).trans_le
          (Nat.zero_le _)
        obtain ⟨⟨hc, hfin, -, -⟩, -⟩ := hp
        refine ⟨⟨hc, hfin.trans ?_⟩, fun i => ⟨sub_self _, sub_self _⟩⟩
        rw [h1, h0]
        exact (mergedFinalL_eq_finalV cr ctw idx bE b cs P x _ α βlo γ r _ _).symm
      · refine (card_le_card fun lam hlam => ?_).trans (card_stack_zeros_le bits S h0)
        rw [mem_filter] at hlam ⊢
        obtain ⟨hl, ⟨-, -, -, hY0⟩, hex⟩ := hlam
        exact ⟨hl, hY0.symm.trans (ctR_of_stackRows cr ctw idx bE rt pos bits (cs.priv P) _ _ _
          lam inst.u _ w0 fun a => (hex a).2)⟩
    · refine (card_le_card fun lam hlam => ?_).trans (card_stack_zeros_le bits S h1)
      rw [mem_filter] at hlam ⊢
      obtain ⟨hl, ⟨-, -, hY1, -⟩, hex⟩ := hlam
      exact ⟨hl, hY1.symm.trans (ctR_of_stackRows cr ctw idx bE rt pos bits (cs.priv P) _ _ _
        lam 1 _ w1 fun a => (hex a).1)⟩
  rw [hsplit]
  calc ∑ ρ ∈ G, #{lam ∈ Λ | pr.Accepts cr ctw idx bE rt bits b cs P x inst (ρ, lam) ∧
          pr.Exact cr ctw idx bE rt pos bits cs P inst w0 w1 (ρ, lam)}
      ≤ #{ρ ∈ G | mp.AcceptsL cr ctw idx bE b cs P x (inst.toLin bE rt) ρ ∧
          mp.ExactL bE pos cs P (inst.toLin bE rt) w0 w1 ρ} * #S ^ ℓ₂ +
          #G * (ℓ₂ * #S ^ (ℓ₂ - 1)) :=
        sum_le_card_filter_mul_add G _ _ hgood hbad
    _ ≤ mergedUnits ℓ₀ ℓ₁ b cs.degree * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀) * #S ^ ℓ₂ +
          #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀) * (ℓ₂ * #S ^ ℓ₂) := by
        refine Nat.add_le_add (Nat.mul_le_mul_right _
          (merged_countL cr ctw idx bE pos hb cr.one_le hDM S cs P x (inst.toLin bE rt) mp hv)) ?_
        calc #G * (ℓ₂ * #S ^ (ℓ₂ - 1))
            = #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀) * (ℓ₂ * #S ^ (ℓ₂ - 1) * #S) := by
              rw [card_mergedPaths, pow_succ]
              ring
          _ ≤ #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀) * (ℓ₂ * #S ^ ℓ₂) :=
              Nat.mul_le_mul_left _ (mul_le_mul_pow_of_le_pred le_rfl)
    _ = (mergedUnits ℓ₀ ℓ₁ b cs.degree + ℓ₂) * #S ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀ + ℓ₂) := by
        rw [pow_add #S (2 * (ℓ₀ + ℓ₁) + ℓ₀) ℓ₂]
        ring

end ProtogaLattice.Protocols

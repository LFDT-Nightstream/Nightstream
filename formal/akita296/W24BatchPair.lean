import PrefixCheckpoint

/-! DR-034, `compress::transcript::fresh_only::Fresh::start`. No message intervenes between the
two field challenges γ and β. The application game draws their product. -/

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.Pieces

open Finset Polynomial ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
open NightstreamFPrime.Spec.Compression.Akita.Extract (Fair)
open Early (Fits)

variable {K : Type} [Field K] [Fintype K] [DecidableEq K] {n d m : ℕ}
  (H F : Fin m → ℕ → K) (α : Fin n → K)

noncomputable def forbidden : Finset (Fin 2 → K) :=
  ((batchGammaBad H F α ×ˢ (univ : Finset K)) ∪
    univ.biUnion fun γ => {γ} ×ˢ batchBetaBad H F α γ).map (finTwoArrowEquiv K).symm.toEmbedding

theorem forbidden_iff (pair : Fin 2 → K) :
    pair ∈ forbidden H F α ↔ pair 0 ∈ batchGammaBad H F α ∨ pair 1 ∈ batchBetaBad H F α (pair 0) := by
  simp [forbidden, finTwoArrowEquiv]

theorem forbidden_size :
    (forbidden H F α).card ≤ (m + 1) * Fintype.card K := by
  have hγ : (batchGammaBad H F α).card ≤ 1 := by
    unfold batchGammaBad
    split
    · exact zeros_card_le_of_natDegree_le (linePoly_natDegree ..)
    · simp
  have hβ (γ : K) : (({γ} : Finset K) ×ˢ batchBetaBad H F α γ).card ≤ m := by
    rw [card_product, card_singleton, one_mul]
    exact zeros_card_le_of_natDegree_le (coeffPoly_natDegree_le _)
  unfold forbidden
  rw [card_map]
  apply le_trans (card_union_le ..)
  rw [add_mul, Nat.mul_comm m, add_comm (Fintype.card K * m)]
  apply add_le_add
  · rw [card_product, card_univ]
    exact Nat.mul_le_mul_right _ hγ
  · refine card_biUnion_le.trans ?_
    simpa using sum_le_sum (s := (univ : Finset K)) (fun γ _ => hβ γ)

theorem forbidden_density :
    density (forbidden H F α) ≤ ((m + 1 : ℕ) : ℝ) / Fintype.card K := by
  have card : (0 : ℝ) < Fintype.card K := by exact_mod_cast Fintype.card_pos
  rw [density, Fintype.card_fun, Fintype.card_fin, Nat.cast_pow, div_le_div_iff₀ (by positivity) card]
  have h : ((forbidden H F α).card : ℝ) ≤ ((m + 1 : ℕ) : ℝ) * Fintype.card K := by
    exact_mod_cast forbidden_size H F α
  simpa only [pow_two, mul_assoc] using mul_le_mul_of_nonneg_right h card.le

noncomputable def paired (n d m : ℕ) (H F : Fin m → ℕ → K)
    (round : (Fin n → K) → K → K → List K → K[X]) : Game (Option (BatchedFreshOut K n)) :=
  .draw (Fin n → K) (batchAlphaBad n m H F) fun x =>
    .draw (Fin 2 → K) (forbidden H F x) fun p =>
      Game.bind (sumcheck d (round x (p 0) (p 1)) n [] 0) fun res =>
        .pure (res.map fun pv => (x, p 0, p 1, pv.1, pv.2))

variable {H F : Fin m → ℕ → K} {round : (Fin n → K) → K → K → List K → K[X]}

theorem paired_avoids {T : Type} {after : Option (BatchedFreshOut K n) → Game T} {p : T → Prop}
    (h : ((batchedFreshGame n d m H F round).bind after).Avoids p) :
    ((paired n d m H F round).bind after).Avoids p := by
  intro x hx u hu
  obtain ⟨a, b⟩ := not_or.mp (mt (forbidden_iff H F x u).mpr hu)
  exact h x hx (u 0) a (u 1) b

theorem paired_fits {Reply : Type} [Fintype Reply]
    (scalar : ∃ decode : Reply → K, Fair decode)
    (vector : ∃ decode : Reply → Fin n → K, Fair decode)
    (two : ∃ decode : Reply → Fin 2 → K, Fair decode) :
    Fits Reply (paired n d m H F round) (n + 2) := by
  refine ⟨by omega, vector, fun _ => ⟨by omega, two, fun _ => ?_⟩⟩
  exact Early.fits_bind (k := 0) (Early.sumcheck_fits scalar ..) fun _ => trivial

theorem paired_density {truth : (Fin n → K) → K → K → List K → K}
    (ht : BatchedFreshTruth n d m H F truth round) {limit : ℕ}
    (size : n ≤ limit) (deg : d ≤ limit) (count : m + 1 ≤ limit) :
    (paired n d m H F round).DensityLe ((limit : ℝ) / Fintype.card K) := by
  classical
  have up {r : ℕ} (h : r ≤ limit) : (r : ℝ) / Fintype.card K ≤ (limit : ℝ) / Fintype.card K :=
    div_le_div_of_nonneg_right (by exact_mod_cast h) (by positivity)
  refine ⟨?_, fun x => ⟨(forbidden_density H F x).trans (up count), fun u => ?_⟩⟩
  · change density (batchAlphaBad n m H F) ≤ _
    rw [batchAlphaBad]
    split_ifs with hH hF
    · exact (density_mle_zero_le n _ (Classical.choose_spec hH)).trans (up size)
    · exact (density_mle_zero_le n _ (Classical.choose_spec hF)).trans (up size)
    · rw [density_empty]; positivity
  · exact densityLe_bind ((sumcheck_densityLe d n _ (ht.roundTruth x (u 0) (u 1)).degree n [] 0
      (by simp)).mono (up deg)) (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _)
      fun _ _ => trivial

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.forbidden_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.forbidden_size
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.forbidden_density
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.paired_avoids
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.paired_fits
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.paired_density

end ProtogaLattice.Akita.Fresh24.Pieces

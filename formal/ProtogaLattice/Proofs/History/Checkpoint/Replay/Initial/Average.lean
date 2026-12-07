import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Resample
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Full.Output
import ProtogaLattice.Proofs.History.Checkpoint.Block.Visit

/-! # Averaging the six-block retry over every permutation consistent with the initial history -/

namespace ProtogaLattice.Exec.IVC.CheckpointInitialAverage
open CheckpointPermutation CheckpointInitialWalk CheckpointInitialResample RoK Finset Fintype Equiv
open scoped BigOperators Classical
local notation "Q" => Params.v1Modulus
abbrev Worlds (h : History) := CheckpointFullOutput.Completion h
variable {h : History} {x : Block}

noncomputable def capLoss (N : ℕ) : ℝ := ((36+12*N : ℕ) : ℝ)/(Q^4-1 : ℕ)

theorem cap_mean (p₀ : Worlds h) (fresh : x ∉ h.map Prod.fst) (N : ℕ)
    (size : h.length ≤ N) (room : N+6 ≤ Q^12) :
    (𝔼 p : Worlds h, if FreshProfile h x (profile p.val x) then (0:ℝ) else 1) ≤ capLoss N := by
  classical
  let : Nonempty (Worlds h) := ⟨p₀⟩
  have domSize : (dom h).card ≤ N :=
    (by simpa only [dom,List.length_map] using (h.map Prod.fst).toFinset_card_le : (dom h).card ≤ h.length).trans size
  have count := collision_count h x fresh (by omega : (dom h).card+6 ≤ Q^12)
  let bad := fun p : Perm Block => ¬FreshProfile h x (profile p x)
  let e := Equiv.subtypeSubtypeEquivSubtypeInter (fun p : Perm Block => Agrees p h) bad
  have card := Nat.card_congr e
  change Nat.card {p : Worlds h // bad p.val} = _ at card
  change (Nat.card {p : Perm Block // Agrees p h ∧ bad p} : ℚ) ≤ _ at count
  rw [←card,Nat.card_eq_fintype_card,Nat.card_eq_fintype_card] at count
  have norm : (𝔼 p : Worlds h, if FreshProfile h x (profile p.val x) then (0:ℝ) else 1) =
      (Fintype.card {p : Worlds h // bad p.val} : ℝ) / Fintype.card (Worlds h) := by
    rw [Fintype.expect_eq_sum_div_card,Fintype.card_subtype]
    conv_lhs => arg 1; arg 2; intro p; rw [←ite_not]
    rw [Finset.sum_boole,Fintype.card_subtype]
  rw [norm,div_le_iff₀ (by exact_mod_cast Fintype.card_pos)]
  have R : (Fintype.card {p : Worlds h // bad p.val} : ℝ) ≤
      ((36+12*(dom h).card : ℕ) : ℝ)/(Q^4-1 : ℕ) * Fintype.card (Worlds h) := by
    have cast := (Rat.cast_le (K := ℝ)).mpr count
    push_cast at cast ⊢
    exact cast
  apply R.trans
  exact mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right (by exact_mod_cast (show 36+12*(dom h).card ≤ 36+12*N by omega))
    (Nat.cast_nonneg _)) (Nat.cast_nonneg _)

theorem restrict_mean (p₀ : Worlds h) (fresh : x ∉ h.map Prod.fst) (score : Worlds h → ℝ)
    (δ : ℝ) (δ₀ : 0 ≤ δ) (K : ℝ) (K₀ : 0 ≤ K) (N : ℕ) (size : h.length ≤ N) (room : N+6 ≤ Q^12)
    (good : ∀ cs, FreshProfile h x cs → Nonempty (Completion h x cs) →
      (𝔼 p : Completion h x cs, score ⟨p.val,p.property.1⟩) ≤ δ)
    (dirty : ∀ p, ¬FreshProfile h x (profile p.val x) → score p ≤ K) :
    (𝔼 p, score p) ≤ δ+K*capLoss N := by
  classical
  let : Nonempty (Worlds h) := ⟨p₀⟩
  let key := fun p : Worlds h => profile p.val x
  let loss (cs : Profile) : ℝ := if FreshProfile h x cs then 0 else 1
  let adj (p : Worlds h) := score p - K*loss (key p)
  have piece (cs : Profile) (inh : Nonempty {p : Worlds h // key p = cs}) :
      (𝔼 p : {p : Worlds h // key p = cs}, adj p.val) ≤ δ := by
    let : Nonempty {p : Worlds h // key p = cs} := inh
    by_cases ok : FreshProfile h x cs
    · let e := Equiv.subtypeSubtypeEquivSubtypeInter (fun p : Perm Block => Agrees p h) (fun p => profile p x = cs)
      exact (Fintype.expect_equiv e _ (fun p : Completion h x cs => score ⟨p.val,p.property.1⟩)
        (fun p => by
          have yes : FreshProfile h x (key p.val) := (show key p.val = cs from p.property).symm ▸ ok
          change score p.val - K * loss (key p.val) = score p.val
          simp only [loss,ite_eq_left yes,mul_zero,sub_zero])).le.trans
        (good cs ok (inh.map e))
    · exact expect_le univ_nonempty (fun p _ => by
        have off : ¬FreshProfile h x (key p.val) := p.property.symm ▸ ok
        change score p.val - K*loss (key p.val) ≤ δ
        simp only [loss,ite_eq_right off,mul_one]
        linarith [dirty p.val off])
  have total := CheckpointBlockVisit.expect_partition key adj δ piece
  change (𝔼 p : Worlds h, (score p - K*loss (key p))) ≤ δ at total
  rw [expect_sub_distrib,←mul_expect] at total
  have bound : (𝔼 p, loss (key p)) ≤ capLoss N := cap_mean p₀ fresh N size room
  linarith [mul_le_mul_of_nonneg_left bound K₀]

end ProtogaLattice.Exec.IVC.CheckpointInitialAverage

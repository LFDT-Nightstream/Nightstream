import ProtogaLattice.Proofs.IVC.Verifier.ClearFile.Deadline

/-! # Simultaneous truncation of the entire query tree and seed-independent tape selection -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Deadline
open Protocols.IVC Producer Kind14History CheckpointChosenApplication CheckpointChosenTape
open scoped Classical BigOperators
open Finset Fintype
set_option maxRecDepth 4096

variable {p : MachineProfile} {bits : ℕ → ℕ} {A : Run bits} (C : ExpectedTime p.time bits A)

theorem first_mean (z : Seed) :
    (𝔼 r : Tape bits, (initialSteps (p := p) C z r : ℝ)) ≤ p.time.eval 256 := by
  let x := seedBits (List.ofFn z)
  let e := Equiv.arrowCongr (finCongr (congrArg bits (input_length z))) (Equiv.refl Bool)
  rw [Fintype.expect_equiv e.symm (fun r : Tape bits => (initialSteps (p := p) C z r : ℝ)) (fun r => (C.steps x r : ℝ)) (fun _ => rfl)]
  rw [Fintype.expect_eq_sum_div_card,Fintype.card_fun,Fintype.card_fin,Fintype.card_bool]
  apply (div_le_iff₀ (by positivity)).mpr
  have h := C.expected x
  rw [show p.time.eval 256 = p.time.eval x.length from congrArg p.time.eval (input_length z).symm]
  exact_mod_cast h

theorem tree_error (tape : ∀ j, bits j ≤ p.tape.eval j) (q T : ℕ) (z : Seed) :
    (𝔼 r : Tape bits, if (device (p := p) C q T).tree r z ≠ original A q z r then (1:ℝ) else 0) ≤
      p.time.eval 256 / (T+1:ℝ) := by
  rw [le_div_iff₀ (by positivity),Finset.expect_mul]
  refine le_trans (Finset.expect_le_expect fun r _ => ?_) (first_mean (p := p) C z)
  split
  next bad =>
    rw [one_mul]
    have late := lt_of_not_ge (fun h => bad (exact_tree C tape q T z r h))
    exact_mod_cast Nat.succ_le_of_lt late
  next => rw [zero_mul]; positivity

noncomputable def density (D : Device) (r : Fin D.width → Bool) (test : Seed → Raw → ℝ) :=
  𝔼 z : Seed, test z (D.tree r z)

theorem comparison (tape : ∀ j, bits j ≤ p.tape.eval j) (q T : ℕ)
    (test : Seed → Raw → ℝ) (bounds : ∀ z d, test z d ∈ Set.Icc (0:ℝ) 1) :
    (𝔼 r : Tape bits, 𝔼 z : Seed, test z (original A q z r)) ≤
      (𝔼 r : Tape bits, density (device (p := p) C q T) r test) + p.time.eval 256 / (T+1:ℝ) := by
  unfold density
  conv_rhs => lhs; rw [Finset.expect_comm]
  rw [Finset.expect_comm]
  let g := fun z : Seed => 𝔼 r : Tape bits, test z ((device (p := p) C q T).tree r z)
  calc
    _ ≤ (𝔼 z : Seed, (g z + p.time.eval 256 / (T+1:ℝ))) := by
      refine Finset.expect_le_expect fun z _ => ?_
      refine le_trans ?_ (add_le_add_right (tree_error C tape q T z) (g z))
      unfold g
      rw [←Finset.expect_add_distrib]
      refine Finset.expect_le_expect fun r _ => ?_
      split
      next => exact (bounds _ _).2.trans (le_add_of_nonneg_left (bounds _ _).1)
      next h => rw [not_ne_iff.mp h,add_zero]
    _ = _ := by rw [Finset.expect_add_distrib,Fintype.expect_const]

theorem choose_tape (tape : ∀ j, bits j ≤ p.tape.eval j) (q T : ℕ)
    (test : Seed → Raw → ℝ) (bounds : ∀ z d, test z d ∈ Set.Icc (0:ℝ) 1) :
    ∃ r : Tape bits, (𝔼 s : Tape bits, 𝔼 z : Seed, test z (original A q z s)) ≤
      density (device (p := p) C q T) r test + p.time.eval 256 / (T+1:ℝ) := by
  obtain ⟨r,_,bound⟩ := Finset.exists_le_of_le_expect univ_nonempty
    (sub_le_iff_le_add.mpr (comparison C tape q T test bounds))
  exact ⟨r,sub_le_iff_le_add.mp bound⟩

theorem independent_law (D : Device) (law : (Fin D.width → Bool) → ℝ)
    (nonneg : ∀ t, 0 ≤ law t) (total : ∑ t, law t = 1) (test : Seed → Raw → ℝ) :
    ∃ r, (∑ t, law t * density D t test) ≤ density D r test := by
  obtain ⟨r,_,best⟩ := Finset.exists_max_image univ (fun t => density D t test) univ_nonempty
  refine ⟨r,le_trans (Finset.sum_le_sum fun t h => mul_le_mul_of_nonneg_left (best t h) (nonneg t)) ?_⟩
  rw [←Finset.sum_mul,total,one_mul]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.Kind14Work.Deadline

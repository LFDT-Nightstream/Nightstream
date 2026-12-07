import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Round
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Trials.EntryRetry

/-! # Return density of a capped pair at a fixed fresh initial checkpoint -/

namespace ProtogaLattice.Exec.IVC.CheckpointReturnDensity
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointPermutation
  CheckpointNestedBlock CheckpointBlockMatch CheckpointPairCertificate CheckpointPairProgram
  CheckpointBlockLeaf CheckpointReplayResidual CheckpointInitialWalk CheckpointInitialResample Finset Fintype
open scoped BigOperators Classical

variable {h : History} {x : Block} {cs : Profile} (ok : FreshProfile h x cs)

noncomputable def returnChance (score : Completion h x cs → ℝ) (padding : ℕ) (p : Completion h x cs) : ℝ :=
  𝔼 b : CheckpointWalkTrial.Coin padding, score (withRates ok p (sample padding b))

theorem thin_mass (base : Completion h x cs) (score : Completion h x cs → ℝ)
    (lo : ∀ p, 0 ≤ score p) (hi : ∀ p, score p ≤ 1) (padding : ℕ) (θ : ℝ) (pos : 0 ≤ θ) :
    (𝔼 p, if returnChance ok score padding p < θ then score p else 0) ≤ θ + 1/2^padding := by
  let : Nonempty (Reference h x cs) := ⟨((separate ok) base).1⟩
  rw [independent ok]
  apply Finset.expect_le Finset.univ_nonempty
  intro ref _
  let e := separate ok
  let test := fun r => score (e.symm (ref,r))
  let density := 𝔼 b : CheckpointWalkTrial.Coin padding, test (sample padding b)
  have same (r : Rates) : returnChance ok score padding (e.symm (ref,r)) = density := by
    simp only [returnChance,withRates,e,Equiv.apply_symm_apply,test,density]
  change (𝔼 r : Rates, if returnChance ok score padding (e.symm (ref,r)) < θ then test r else 0) ≤ _
  simp_rw [same]
  by_cases small : density < θ
  · simp only [ite_eq_left small]
    have bias := sample_bias padding test (fun r => lo _) (fun r => hi _)
    linarith [(abs_le.mp bias).1]
  · simp only [ite_eq_right small,expect_const_zero]
    positivity

theorem sample_atom (padding : ℕ) (r : Rates) :
    (𝔼 b, if sample padding b = r then (1:ℝ) else 0) ≤ 1 / (Fintype.card Rates : ℝ) + 1/2^padding := by
  let atom := fun s : Rates => if s = r then (1:ℝ) else 0
  have bias := sample_bias padding atom (fun s => by unfold atom; split <;> norm_num)
    (fun s => by unfold atom; split <;> norm_num)
  have prob : (𝔼 s, atom s) = 1/(Fintype.card Rates : ℝ) := by
    rw [Fintype.expect_eq_sum_div_card]
    simp [atom]
  rw [prob] at bias
  linarith [(abs_le.mp bias).2]

noncomputable def forkLoss (mark : Completion h x cs → Bool) (padding k : ℕ) (p : Completion h x cs) : ℝ :=
  let test := fun b => mark (withRates ok p (sample padding b))
  if mark p then
    𝔼 bs : Retry.Tape (CheckpointWalkTrial.Coin padding) k,
      Retry.miss (fun b => decide (sample padding b = rates p.val x)) (Retry.search test k bs).1
  else 0

theorem fixed_checkpoint (base : Completion h x cs) (mark : Completion h x cs → Bool) (padding k : ℕ) :
    (𝔼 p, forkLoss ok mark padding k p) ≤
      1 / ((k:ℝ)+1) + (1 / (Fintype.card Rates : ℝ) + 1/2^padding) + 1/2^padding := by
  let : Nonempty (Reference h x cs) := ⟨((separate ok) base).1⟩
  rw [independent ok]
  apply Finset.expect_le Finset.univ_nonempty
  intro ref _
  let e := separate ok
  let draw := sample padding
  let test := fun b => mark (e.symm (ref,draw b))
  let loss (r : Rates) : ℝ := if mark (e.symm (ref,r)) then
    𝔼 bs : Retry.Tape (CheckpointWalkTrial.Coin padding) k,
      Retry.miss (fun b => decide (draw b = r)) (Retry.search test k bs).1 else 0
  have atRate (r : Rates) : forkLoss ok mark padding k (e.symm (ref,r)) = loss r := by
    have rate : rates (e.symm (ref,r)).val x = r := congrArg Prod.snd (e.apply_symm_apply (ref,r))
    simp only [forkLoss,withRates,e,Equiv.apply_symm_apply,rate,loss,draw,test]
  change (𝔼 r, forkLoss ok mark padding k (e.symm (ref,r))) ≤ _
  simp_rw [atRate]
  have bounds (r : Rates) : 0 ≤ loss r ∧ loss r ≤ 1 := by
    unfold loss
    split
    · constructor
      · apply expect_nonneg; intro bs _; cases (Retry.search test k bs).1 <;> simp [Retry.miss]; split <;> norm_num
      · apply Finset.expect_le Finset.univ_nonempty; intro bs _; cases (Retry.search test k bs).1 <;> simp [Retry.miss]; split <;> norm_num
    · norm_num
  have bias := sample_bias padding loss (fun r => (bounds r).1) (fun r => (bounds r).2)
  have weighted := (CheckpointEntryRetry.retry_test test draw k _ (fun b => sample_atom padding (draw b))).1
  change (𝔼 b, loss (sample padding b)) ≤ _ at weighted
  linarith [(abs_le.mp bias).1]

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack n L : ℕ)
  (bits : Retry.Tape (Coin slack) n)

noncomputable def returnsTo (x : Block) (q : World) : Bool :=
  decide (∃ y, (attemptPair a seed A slack n L bits).run q = some y ∧
      Clean a seed (guardedRun a seed A) q ∧ initialAddress a seed q y = x)

theorem thin_returns (base : Completion h x cs) (padding : ℕ) (θ : ℝ) (pos : 0 ≤ θ) :
    let hit := fun p : Completion h x cs => if returnsTo a seed A slack n L bits x p.val then (1:ℝ) else 0
    (𝔼 p, if returnChance ok hit padding p < θ then hit p else 0) ≤ θ + 1/2^padding := by
  intro hit
  apply thin_mass ok base hit _ _ padding θ pos
  · intro p; unfold hit; split <;> norm_num
  · intro p; unfold hit; split <;> norm_num

theorem pair_fork (base : Completion h x cs) (padding k : ℕ) :
    let hit := fun p : Completion h x cs => returnsTo a seed A slack n L bits x p.val
    (𝔼 p, forkLoss ok hit padding k p) ≤
      1 / ((k:ℝ)+1) + (1 / (Fintype.card Rates : ℝ) + 1/2^padding) + 1/2^padding :=
  fixed_checkpoint ok base _ padding k

end ProtogaLattice.Exec.IVC.CheckpointReturnDensity

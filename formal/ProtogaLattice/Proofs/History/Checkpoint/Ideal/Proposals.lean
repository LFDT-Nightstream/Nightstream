import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Relative

/-! # Replay cost and failure for a fixed completion of the permutation -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockVisit CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointBlockSampling CheckpointUnusedSampler
open CheckpointBlockChosen (attemptRun cached cached_search output_miss)
open CheckpointNestedBlock (win)

noncomputable def replayAtom (N : ℕ) : ℝ :=
  ((1+1/2^171)/5^64) * ((Q:ℝ)^5 / (Q^5 - N : ℕ))

noncomputable def siteFee (N m slack : ℕ) : ℝ :=
  (1/((m:ℝ)+1) + inflation slack * replayAtom N) * inflation slack

theorem mapped_miss {R S : Type} (pick : R → S) (test bad : S → Bool)
    (m : ℕ) (xs : Retry.Tape R m) :
    Retry.miss bad (Retry.search test m (mapTape pick m xs)).1 =
      Retry.miss (bad ∘ pick) (Retry.search (test ∘ pick) m xs).1 := by
  induction m with
  | zero => rfl
  | succ m ih =>
    obtain ⟨r,rs⟩ := xs
    cases hit : test (pick r) <;> simp [Retry.search,mapTape,Function.comp_apply,hit,ih]
    rfl

variable {b : Block} {h : List (Block × Block)} {N : ℕ}

attribute [local irreducible] CheckpointBlockFamily.available

theorem sampled_cost (fits : h.length < Q^5) (slack m : ℕ)
    (test : UnusedWords b h → Bool) :
    let pick := CheckpointUnusedSampler.draw b h fits (padding b h slack)
    Retry.calls (Retry.rejects (test ∘ pick)) m ≤ inflation slack * Retry.calls (Retry.rejects test) m := by
  intro pick
  let : Nonempty (UnusedWords b h) := ⟨pick (fun _ => false)⟩
  refine scaled_calls (r := Retry.rejects test) (s := Retry.rejects (test ∘ pick)) (expect_nonneg fun _ _ => by split <;> norm_num)
    (expect_nonneg fun _ _ => by split <;> norm_num) (unit_le_inflation _) ?_ m
  rw [accept_mean,accept_mean]
  exact (draw_relative b h fits slack (fun y => if test y then 1 else 0)
    (fun _ => by split <;> norm_num)).2

theorem sampled_atom (free : b ∉ h.map Prod.snd) (size : h.length ≤ N) (room : N < Q^5)
    (slack : ℕ) (test : UnusedWords b h → Bool) (ref : Words) :
    let pick := CheckpointUnusedSampler.draw b h (size.trans_lt room) (padding b h slack)
    let bad := fun y : UnusedWords b h => decide (CheckpointFinalEntry.decode y.val = CheckpointFinalEntry.decode ref)
    Retry.badMass (test ∘ pick) (bad ∘ pick) ≤ inflation slack * replayAtom N := by
  intro pick bad
  let score := fun y : UnusedWords b h =>
    if CheckpointFinalEntry.decode y.val = CheckpointFinalEntry.decode ref then (1:ℝ) else 0
  have rel := (draw_relative b h (size.trans_lt room) slack score (fun _ => by unfold score; split <;> norm_num)).1
  apply le_trans _ (rel.trans _)
  · apply expect_le_expect
    intro bits _
    simp only [Function.comp_apply,Retry.miss,bad,decide_eq_true_eq,score]
    split_ifs <;> norm_num
  · apply mul_le_mul_of_nonneg_left _ (zero_le_one.trans (unit_le_inflation _))
    apply (unused_atom free ref).trans
    have positive : (0:ℝ) < (Q^5 - N : ℕ) := by exact_mod_cast Nat.sub_pos_of_lt room
    have sz : ((Q^5 - N : ℕ) : ℝ) ≤ (CheckpointBlockFamily.available b h).card := by
      exact_mod_cast le_trans (Nat.sub_le_sub_left size _) (available_size b h)
    exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_left (by positivity) positive sz) (by positivity)

theorem sampled_miss (free : b ∉ h.map Prod.snd) (size : h.length ≤ N) (room : N < Q^5)
    (slack m : ℕ) (test : UnusedWords b h → Bool) (ref : Words) :
    let pick := CheckpointUnusedSampler.draw b h (size.trans_lt room) (padding b h slack)
    let bad := fun y : UnusedWords b h => decide (CheckpointFinalEntry.decode y.val = CheckpointFinalEntry.decode ref)
    (𝔼 xs, Retry.miss (bad ∘ pick) (Retry.search (test ∘ pick) m xs).1) ≤
      siteFee N m slack * Retry.calls (Retry.rejects test) (m+1) := by
  intro pick bad
  rw [Retry.failure]
  have lo : 0 ≤ Retry.rejects (test ∘ pick) := expect_nonneg fun _ _ => by split <;> norm_num
  have hi : Retry.rejects (test ∘ pick) ≤ 1 := expect_le univ_nonempty fun _ _ => by split <;> norm_num
  have tail := tail_calls lo hi m
  unfold siteFee
  rw [mul_assoc]
  apply le_trans _ (mul_le_mul_of_nonneg_left (sampled_cost (size.trans_lt room) slack (m+1) test)
    (by unfold inflation replayAtom; positivity))
  rw [add_mul]
  exact add_le_add tail.1 (mul_le_mul (sampled_atom free size room slack test ref)
    tail.2 (Retry.calls_nonneg lo m) (by unfold inflation replayAtom; positivity))

variable {x : Block} {α : Type} (p : Completion h) (f : x ∉ h.map Prod.fst)
  (fits : h.length < Q^5) (read : World → Option α) (slack m : ℕ)

theorem trial_cost :
    (𝔼 bits, ((CheckpointNestedBlock.trial p f fits read slack m bits).2 : ℝ)) ≤
      inflation slack * 𝔼 ys, ((attemptRun p f fits read m ys).2 : ℝ) := by
  let base := key x h p
  let pick := CheckpointUnusedSampler.draw base h fits (padding base h slack)
  let e := bins x base h f (hub_free (p.val x) h fits)
  let q₀ := own x h p fits
  let next := fun y => (e ((e.symm q₀).1,y)).val
  let test := fun y => (read (next y)).isSome
  let : Nonempty (UnusedWords base h) := ⟨pick (fun _ => false)⟩
  have cost (ys : Retry.Tape (UnusedWords base h) m) :
      (attemptRun p f fits read m ys).2 = (Retry.search test m ys).2 :=
    congrArg Prod.snd (cached_search next read _ m ys)
  rw [Fintype.expect_equiv (coinsEquiv base h fits slack m) (fun bits => ((CheckpointNestedBlock.trial p f fits read slack m bits).2 : ℝ))
    (fun bits => ((attemptRun p f fits read m (mapTape pick m bits)).2 : ℝ)) (fun _ => rfl)]
  simp_rw [cost,CheckpointSampledWork.search_mapped]
  rw [Retry.cost,Retry.cost]
  exact sampled_cost fits slack m test

theorem trial_miss (size : h.length ≤ N) (room : N < Q^5) :
    (𝔼 bits, (1 - win (CheckpointNestedBlock.trial p f fits read slack m bits).1)) ≤
      siteFee N m slack * 𝔼 ys, ((attemptRun p f fits read (m+1) ys).2 : ℝ) := by
  let base := key x h p
  let pick := CheckpointUnusedSampler.draw base h fits (padding base h slack)
  let e := bins x base h f (hub_free (p.val x) h fits)
  let q₀ := own x h p fits
  let next := fun y => (e ((e.symm q₀).1,y)).val
  let test := fun y => (read (next y)).isSome
  let ref := (e.symm q₀).2.val
  let bad := fun y : UnusedWords base h => decide (CheckpointFinalEntry.decode y.val = CheckpointFinalEntry.decode ref)
  let : Nonempty (UnusedWords base h) := ⟨pick (fun _ => false)⟩
  have cost (ys : Retry.Tape (UnusedWords base h) (m+1)) :
      (attemptRun p f fits read (m+1) ys).2 = (Retry.search test (m+1) ys).2 :=
    congrArg Prod.snd (cached_search next read bad (m+1) ys)
  have miss (ys : Retry.Tape (UnusedWords base h) m) :
      1 - win (attemptRun p f fits read m ys).1 = Retry.miss bad (Retry.search test m ys).1 := by
    change 1 - win (cached next read bad m ys).1 = _
    rw [cached_search]
    apply Eq.trans _ (output_miss next read bad m ys)
    cases CheckpointBlockChosen.output next read bad (Retry.search test m ys).1 <;> simp [win]
  rw [Fintype.expect_equiv (coinsEquiv base h fits slack m) (fun bits => 1 - win (CheckpointNestedBlock.trial p f fits read slack m bits).1)
    (fun bits => 1 - win (attemptRun p f fits read m (mapTape pick m bits)).1) (fun _ => rfl)]
  simp_rw [cost,miss,mapped_miss]
  rw [Retry.cost]
  exact sampled_miss (hub_free (p.val x) h fits) size room slack m test ref

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte

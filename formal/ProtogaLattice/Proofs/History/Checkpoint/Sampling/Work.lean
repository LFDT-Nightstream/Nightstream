import ProtogaLattice.Proofs.History.Checkpoint.Sampling.Yield

/-! # Expected reruns of the cached checkpoint search driven by finite bit tapes -/

namespace ProtogaLattice.Exec.IVC.CheckpointSampledWork
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockSampling CheckpointBlockChosen
  CheckpointBlockVisit CheckpointBlockExposure CheckpointBlockWork CheckpointUnusedSampler CheckpointBlockFamily
  CheckpointPermutation CheckpointFinalBlock RoK.SelectedCheckpoint Finset Fintype
open scoped BigOperators
local notation "Q" => Params.v1Modulus

noncomputable def workBias (n slack : ℕ) : ℝ := (n : ℝ) * (n-1 : ℝ) / 2 * (1/2^slack)

theorem workBias_nonneg (n slack : ℕ) : 0 ≤ workBias n slack := by
  cases n with
  | zero => simp [workBias]
  | succ n => simp only [workBias,Nat.cast_succ,add_sub_cancel_right]; positivity

theorem search_mapped {R S : Type} (draw : R → S) (test : S → Bool) (n : ℕ) (xs : Retry.Tape R n) :
    (Retry.search test n (mapTape draw n xs)).2 = (Retry.search (test ∘ draw) n xs).2 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    obtain ⟨r,rs⟩ := xs
    cases h : test (draw r) <;> simp [Retry.search,mapTape,Function.comp_apply,h,ih]

theorem calls_le (s : ℝ) (lo : 0 ≤ s) (hi : s ≤ 1) (n : ℕ) : Retry.calls s n ≤ n := by
  induction n with
  | zero => simp [Retry.calls]
  | succ n ih =>
    rw [Retry.calls,Nat.cast_succ]
    linarith [mul_le_mul hi ih (Retry.calls_nonneg lo n) zero_le_one]

theorem calls_change {r s : ℝ} (hr : 0 ≤ r) (rMax : r ≤ 1) (hs : 0 ≤ s) (sMax : s ≤ 1)
    (slack n : ℕ) (bias : r-s ≤ 1/2^slack) :
    Retry.calls r n ≤ Retry.calls s n + workBias n slack := by
  induction n with
  | zero => simp [Retry.calls,workBias]
  | succ n ih =>
    have tail := mul_le_mul_of_nonneg_left ih hr
    have head := mul_le_mul bias (calls_le s hs sMax n) (Retry.calls_nonneg hs n) (by positivity : 0 ≤ (1:ℝ)/2^slack)
    have old := mul_le_mul_of_nonneg_right rMax (workBias_nonneg n slack)
    have step : workBias (n+1) slack = workBias n slack + (1/2^slack)*(n:ℝ) := by
      simp only [workBias,Nat.cast_succ]
      ring
    rw [Retry.calls,Retry.calls,step]
    linarith [show r * (Retry.calls s n + workBias n slack) =
        s * Retry.calls s n + (r-s) * Retry.calls s n + r * workBias n slack by ring]

attribute [local irreducible] available in
theorem proposal_cost {α : Type} {x : Block} {h : List (Block × Block)} (p : Completion h)
    (fresh : x ∉ h.map Prod.fst) (room : h.length < Q^5) (read : World → Option α) (slack n : ℕ) :
    let drawBits := draw (key x h p) h room slack
    (𝔼 bits : Retry.Tape (BitTrial (key x h p) h slack) n,
      ((attemptRun p fresh room read n (mapTape drawBits n bits)).2 : ℝ)) ≤
      (𝔼 ys, ((attemptRun p fresh room read n ys).2 : ℝ)) + workBias n slack := by
  intro drawBits
  let b := key x h p
  let e := bins x b h fresh (hub_free (p.val x) h room)
  let q₀ := own x h p room
  let next := fun y => (e ((e.symm q₀).1,y)).val
  let test := fun y => (read (next y)).isSome
  let : Nonempty (UnusedWords b h) := ⟨⟨finalWords b,original_available (hub_free (p.val x) h room)⟩⟩
  have cost (ys : Retry.Tape (UnusedWords b h) n) : (attemptRun p fresh room read n ys).2 = (Retry.search test n ys).2 := by
    exact congrArg Prod.snd (cached_search next read _ n ys)
  simp_rw [cost,search_mapped]
  rw [Retry.cost,Retry.cost]
  let score := fun y => if test y then (0:ℝ) else 1
  have lo y : 0 ≤ score y := by dsimp [score]; split <;> norm_num
  have hi y : score y ≤ 1 := by dsimp [score]; split <;> norm_num
  have shift := draw_bias b h room slack score lo hi
  exact calls_change (expect_nonneg fun v _ => lo (drawBits v))
    (expect_le univ_nonempty fun v _ => hi (drawBits v)) (expect_nonneg fun y _ => lo y)
    (expect_le univ_nonempty fun y _ => hi y) slack n (abs_le.mp shift).2

variable (a : Application) (seed : List UInt8)
open scoped Classical in
noncomputable def siteWork (x : Block) (s : Site Block (Option (Submission a seed))) (p : World) (slack n : ℕ) : ℝ :=
  if live : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < Q^5 then
    let start : Completion s.before := ⟨p,live.1⟩
    let drawBits := draw (key x s.before start) s.before live.2.2 slack
    𝔼 bits, ((attemptRun start live.2.1 live.2.2 (report a seed x s.next s.before) n (mapTape drawBits n bits)).2 : ℝ)
  else 0

open scoped Classical in
noncomputable def selectedWork (A : Producer a seed) (p : World) (slack n : ℕ) : ℝ :=
  let B := forward (checkedProgram a seed A)
  match B.run (RoK.PermQuery.answer p) with
  | none => 0
  | some r => if escape a seed A p then 0 else
      let x := finalInput a seed r.1 p
      match (inspect x B []).run (RoK.PermQuery.answer p) with
      | .found s => siteWork a seed x s p slack n
      | _ => 0

theorem site_cost (x : Block) (s : Site Block (Option (Submission a seed))) (p : World) (slack n : ℕ) :
    siteWork a seed x s p slack n ≤ (siteStats a seed x s p n).2 + workBias n slack := by
  classical
  unfold siteWork siteStats
  split
  next live =>
    simpa only [dite_eq_left live] using proposal_cost (x := x) ⟨p,live.1⟩ live.2.1 live.2.2
      (report a seed x s.next s.before) slack n
  · simpa only [zero_add] using workBias_nonneg n slack

theorem selected_cost (A : Producer a seed) (p : World) (slack n : ℕ) :
    selectedWork a seed A p slack n ≤ (selected a seed A p n).2 + workBias n slack := by
  classical
  unfold selectedWork CheckpointBlockChosen.selected
  dsimp only
  rw [record_value]
  dsimp only
  change _ ≤ (match (forward (checkedProgram a seed A)).run (RoK.PermQuery.answer p) with
    | none => ((0,0) : ℝ × ℝ)
    | some r => if escape a seed A p then (1,0) else
      match (inspect (finalInput a seed r.1 p) (forward (checkedProgram a seed A)) []).run (RoK.PermQuery.answer p) with
      | .found s => siteStats a seed (finalInput a seed r.1 p) s p n | _ => (1,0)).2 + _
  cases out : (forward (checkedProgram a seed A)).run (RoK.PermQuery.answer p) with
  | none => simpa only [zero_add] using workBias_nonneg n slack
  | some r =>
    by_cases dirty : escape a seed A p
    · simpa only [ite_eq_left dirty,zero_add] using workBias_nonneg n slack
    · simp only [ite_eq_right dirty]
      cases found : (inspect (finalInput a seed r.1 p) (forward (checkedProgram a seed A)) []).run (RoK.PermQuery.answer p)
      all_goals first | exact site_cost a seed _ _ p slack n | simpa only [zero_add] using workBias_nonneg n slack

theorem finite_bit_reruns (A : Producer a seed) (N n slack : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Q^5) :
    (𝔼 p : World, selectedWork a seed A p slack n) ≤ N + workBias n slack := by
  have all := expect_le_expect (s := univ) (fun p _ => selected_cost a seed A p slack n)
  rw [expect_add_distrib,Fintype.expect_const] at all
  have ideal : (𝔼 p : World, (CheckpointBlockChosen.selected a seed A p n).2) ≤ (N : ℝ) :=
    (CheckpointBlockChosen.selected_retry a seed A N n budget room).2
  apply le_trans all
  exact add_le_add ideal (le_refl (workBias n slack))

end ProtogaLattice.Exec.IVC.CheckpointSampledWork

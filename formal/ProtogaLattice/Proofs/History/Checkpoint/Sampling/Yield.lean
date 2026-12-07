import ProtogaLattice.Proofs.History.Checkpoint.Block.Yield
import ProtogaLattice.Proofs.History.Checkpoint.Block.Sampling
import ProtogaLattice.Proofs.History.Checkpoint.Sampling.UnusedSampler

/-! # Final-pair recovery from bounded random bit tapes at the file-selected checkpoint -/

namespace ProtogaLattice.Exec.IVC.CheckpointBlockSampling
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockVisit CheckpointPermutation
open CheckpointBlockWork CheckpointBlockExposure CheckpointFinalBlock RoK.SelectedCheckpoint
open CheckpointBlockYield CheckpointUnusedSampler CheckpointBlockFamily Finset Fintype RoK
open scoped BigOperators
local notation "q" => Params.v1Modulus

theorem width_bound (b : Block) (h : List (Block × Block)) (room : h.length < q^5) (slack : ℕ) :
    drawWidth b h slack ≤ 320 + slack := by
  have le : (samplerPlan b h).1 ≤ q^5 := by
    rw [plan_card]
    exact (available b h).card_le_univ.trans (by simp only [Fintype.card_fun,Fintype.card_fin]; exact le_rfl)
  have lt : (samplerPlan b h).1 < 2^320 := le.trans_lt (by decide +kernel)
  have log := (Nat.log_lt_iff_lt_pow (by decide : 1 < 2)
    (plan_positive b h room).ne').2 lt
  unfold drawWidth InteractiveGame.sampleWidth
  omega

abbrev BitTrial (b : Block) (h : List (Block × Block)) (slack : ℕ) := Fin (drawWidth b h slack) → Bool

noncomputable def sampledAttempt {α : Type} {x : Block} {h : List (Block × Block)} (p : Completion h)
    (fresh : x ∉ h.map Prod.fst) (room : h.length < q^5) (read : World → Option α)
    (slack n : ℕ) (bits : Retry.Tape (BitTrial (key x h p) h slack) n) : Option (World × α) :=
  attempt p fresh room read n (mapTape (draw (key x h p) h room slack) n bits)

attribute [local irreducible] available in
theorem attempt_gap {α : Type} {x : Block} {h : List (Block × Block)} (p : Completion h)
    (fresh : x ∉ h.map Prod.fst) (room : h.length < q^5) (read : World → Option α) (slack n : ℕ) :
    |(𝔼 bits, if (sampledAttempt p fresh room read slack n bits).isSome then (1:ℝ) else 0) -
      (𝔼 ys, if (attempt p fresh room read n ys).isSome then (1:ℝ) else 0)| ≤ n * (1 / 2^slack) := by
  let : Nonempty (UnusedWords (key x h p) h) := ⟨⟨finalWords (key x h p),
    original_available (hub_free (p.val x) h room)⟩⟩
  exact sample_retries (draw (key x h p) h room slack) _ (draw_bias (key x h p) h room slack) n
    (fun ys => if (attempt p fresh room read n ys).isSome then (1:ℝ) else 0)
    (fun ys => by split <;> norm_num) (fun ys => by split <;> norm_num)

variable (a : Application) (seed : List UInt8)

open scoped Classical in
noncomputable def sampledSiteYield (x : Block) (s : Site Block (Option (Submission a seed)))
    (p : World) (slack n : ℕ) : ℝ :=
  if live : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < q^5 then
    let start : Completion s.before := ⟨p,live.1⟩
    𝔼 bits, if (sampledAttempt start live.2.1 live.2.2 (report a seed x s.next s.before)
      slack n bits).isSome then (1:ℝ) else 0
  else 0

open scoped Classical in
noncomputable def sampledRecovered (A : Producer a seed) (p : World) (slack n : ℕ) : ℝ :=
  let B := forward (checkedProgram a seed A)
  match B.run (RoK.PermQuery.answer p) with
  | none => 0
  | some r => if escape a seed A p then 0 else
      let x := finalInput a seed r.1 p
      match (inspect x B []).run (RoK.PermQuery.answer p) with
      | .found s => sampledSiteYield a seed x s p slack n
      | _ => 0

theorem site_gap (x : Block) (s : Site Block (Option (Submission a seed))) (p : World) (slack n : ℕ) :
    |sampledSiteYield a seed x s p slack n - siteYield a seed x s p n| ≤ n * (1/2^slack) := by
  classical
  unfold sampledSiteYield siteYield
  split
  next live => simpa only [dite_eq_left live] using
    attempt_gap (x := x) ⟨p,live.1⟩ live.2.1 live.2.2 (report a seed x s.next s.before) slack n
  · simp only [sub_self, abs_zero]; positivity

theorem recovered_gap (A : Producer a seed) (p : World) (slack n : ℕ) :
    |sampledRecovered a seed A p slack n - recovered a seed A p n| ≤ n * (1/2^slack) := by
  classical
  unfold sampledRecovered recovered
  dsimp only
  cases out : (forward (checkedProgram a seed A)).run (RoK.PermQuery.answer p) with
  | none => simp only [sub_self, abs_zero]; positivity
  | some r =>
    by_cases esc : escape a seed A p
    · simp only [ite_eq_left esc, sub_self, abs_zero]; positivity
    · simp only [ite_eq_right esc]
      generalize found : (inspect (finalInput a seed r.1 p) (forward (checkedProgram a seed A)) []).run
          (RoK.PermQuery.answer p) = result
      cases result
      all_goals try exact site_gap a seed _ _ p slack n
      all_goals simp only [sub_self, abs_zero]; positivity

theorem sampled_opening_yield (A : Producer a seed) (N n slack : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < q^5) :
    (𝔼 p : World, accepted a seed A p) - (capacityLoss N + N * loss N n + n * (1/2^slack)) ≤
      (𝔼 p : World, sampledRecovered a seed A p slack n) := by
  have ideal := (adaptive_opening_yield a seed A N n budget room).1
  have shift := InteractiveGame.mean_bias (fun p : World => sampledRecovered a seed A p slack n)
    (fun p => recovered a seed A p n) (n * (1/2^slack)) (fun p => recovered_gap a seed A p slack n)
  linarith [(abs_le.mp shift).1]

end ProtogaLattice.Exec.IVC.CheckpointBlockSampling

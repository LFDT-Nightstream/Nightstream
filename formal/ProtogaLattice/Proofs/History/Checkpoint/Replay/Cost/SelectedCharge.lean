import ProtogaLattice.Proofs.History.Checkpoint.Replay.Cost.StageCharge

/-! # Charging a measured event at the original accepted file’s selected block -/

namespace ProtogaLattice.Exec.IVC.CheckpointSelectedCharge
open AdaptiveFoldGame
open CheckpointBlockChosen CheckpointBlockVisit CheckpointPermutation CheckpointBlockVisits
  CheckpointBlockExposure CheckpointBlockWork CheckpointFinalBlock AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile
open RoK.SelectedCheckpoint RoK.PermQuery OracleComp Finset Fintype
open scoped BigOperators
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8)
abbrev Meter := Measure (Option (Submission a seed))

open scoped Classical in
noncomputable def measured (A : Producer a seed) (charge : Meter a seed) (p : World) : ℝ :=
  CheckpointStageCharge.measured a seed (finalInput a seed) A charge p

theorem point (A : Producer a seed) (charge : Meter a seed) (nonneg : ∀ x k h f r p, 0 ≤ charge x k h f r p)
    (p : Completion []) :
    measured a seed A charge p.val ≤ charges charge (forward (checkedProgram a seed A)) [] p := by
  exact CheckpointStageCharge.point a seed (finalInput a seed) A charge nonneg p

theorem original_mean (A : Producer a seed) (charge : Meter a seed)
    (pos : ∀ x k h f r p, 0 ≤ charge x k h f r p) (rate : ℝ) (nonneg : 0 ≤ rate)
    (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Q^5)
    (fixedSite : ∀ x k h (fresh : x ∉ h.map Prod.fst) (fits : h.length < Q^5),
      Nonempty (Completion h) → h.length ≤ N → (𝔼 p, charge x k h fresh fits p) ≤ rate) :
    (𝔼 p : World, measured a seed A charge p) ≤ N*rate := by
  exact CheckpointStageCharge.original_mean a seed (finalInput a seed) A charge pos rate nonneg N budget room fixedSite

open CheckpointBlockYield

noncomputable def reported : Meter a seed :=
  fun x k h _ _ p => if (report a seed x k h p.val).isSome then 1 else 0

open scoped Classical in
theorem source (A : Producer a seed) (p : World) (N : ℕ)
    (bound : (forward (checkedProgram a seed A)).QueryBound N) (room : N < Params.v1Modulus^5) :
    accepted a seed A p ≤ (if escape a seed A p then (1:ℝ) else 0) +
      measured a seed A (reported a seed) p := by
  classical
  let B := forward (checkedProgram a seed A)
  unfold accepted measured CheckpointStageCharge.measured
  dsimp only
  simp only [← show B = forward (checkedProgram a seed A) from rfl]
  cases result : B.run (answer p) with
  | none =>
    simp only [Option.isSome_none,Bool.false_eq_true,ite_false,add_zero]
    split <;> norm_num
  | some r =>
    simp only [Option.isSome_some,ite_true]
    by_cases dirty : escape a seed A p
    · simp [dirty]
    simp only [dirty,ite_false,zero_add]
    let x := finalInput a seed r.1 p
    have produced : evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some r :=
      (guard_value a seed p (verified a seed A)).symm.trans ((forward_run p _).symm.trans result)
    obtain ⟨s,site,old,fresh,original,law⟩ := returned_site a seed p (verified a seed A) r produced
    change ((inspect x B []).run (answer p)) = .found s at site
    have found := site
    rw [inspect,ite_eq_right (by simp)] at found
    have len := found_length x (checkedProgram a seed A) [] p s N bound found
    have fits : s.before.length < Params.v1Modulus^5 := by simpa only [List.length_nil,zero_add] using lt_of_le_of_lt len (by simpa using room)
    have trace := (law p old).2
    change ¬ RoK.TraceEscapes _ [] (B.trace (answer p)) at dirty
    change B.trace _ = s.before.reverse.map forwardEntry ++ (Sum.inl x,p x)::(s.next (p x)).trace (answer p) at trace
    rw [trace,RoK.traceEscapes_append,CheckpointBlockChronology.known_forward,List.append_nil] at dirty
    have yes := (report_iff a seed x s.next s.before p r).mpr ⟨original,rfl,fun ev => dirty (Or.inr ev)⟩
    change x ∉ s.before.map Prod.fst at fresh
    simp only [← show x = finalInput a seed r.1 p from rfl,site,dite_eq_left (And.intro old (And.intro fresh fits)),reported,yes,Option.isSome_some,ite_true,le_refl]

theorem measured_sub (A : Producer a seed) (u v : Meter a seed) (p : World) :
    measured a seed A (fun x k h f r w => u x k h f r w - v x k h f r w) p =
      measured a seed A u p - measured a seed A v p := by
  exact CheckpointStageCharge.measured_sub a seed (finalInput a seed) A u v p

theorem recovery (A : Producer a seed) (gain : Meter a seed)
    (le : ∀ x k h f r p, gain x k h f r p ≤ reported a seed x k h f r p)
    (rate : ℝ) (pos : 0 ≤ rate) (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Params.v1Modulus^5)
    (localLoss : ∀ x k h (f : x ∉ h.map Prod.fst) (r : h.length < Params.v1Modulus^5),
      Nonempty (Completion h) → h.length ≤ N →
      (𝔼 p, reported a seed x k h f r p) - (𝔼 p, gain x k h f r p) ≤ rate) :
    (𝔼 p : World, accepted a seed A p) - (capacityLoss N + N*rate) ≤
      (𝔼 p : World, measured a seed A gain p) := by
  classical
  let missed : Meter a seed := fun x k h f r w => reported a seed x k h f r w - gain x k h f r w
  have loss := original_mean a seed A missed (fun x k h f r w => sub_nonneg.mpr (le x k h f r w))
    rate pos N budget room (fun x k h f r live size => by
      dsimp only [missed]; rw [expect_sub_distrib]; exact localLoss x k h f r live size)
  simp_rw [missed,measured_sub] at loss
  rw [expect_sub_distrib] at loss
  have bound := mixed_bound a seed _ N budget
  have all := expect_le_expect (s := univ) (fun p _ => source a seed A p N bound room)
  rw [expect_add_distrib] at all
  have cap := cap_mean a seed A N bound room
  have law := Fintype.expect_equiv emptyCompletion
    (fun p => if escape a seed A p.val then (1:ℝ) else 0)
    (fun p => if escape a seed A p then (1:ℝ) else 0) (fun _ => rfl)
  rw [law] at cap
  linarith

end ProtogaLattice.Exec.IVC.CheckpointSelectedCharge

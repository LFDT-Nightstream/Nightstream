import ProtogaLattice.Proofs.History.Checkpoint.Ideal.InitialVisit

/-! # Selecting the initial visit of a checked two-response fork -/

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
open CheckpointInitialBlock (rawInput)
open CheckpointNestedBlock (win)
open CheckpointPairPresence (gain)

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m : ℕ)

noncomputable def visited (i : Sample slack m) := visitSet a seed A i.1

noncomputable def retained (i : Sample slack m) :=
  if escape a seed A i.1 then none else suppliedPair a seed A slack m i.1 i.2

noncomputable def keyOf (i : Sample slack m) (u : Fork a seed A) :=
  visitKey a seed A i.1 (rawInput a seed u.val.first.1 i.1)

noncomputable def route (i : Sample slack m) :=
  (retained a seed A slack m i).map (keyOf a seed A slack m i)

variable (i : Sample slack m) (u : Fork a seed A)
local notation "keep" => retained a seed A slack m

theorem retained_origin (got : keep i = some u) :
    ¬ escape a seed A i.1 ∧ result A (environment a seed i.1) = some u.val.first ∧
      u.val.original = environment a seed i.1 ∧ u.val.replay = rerun a seed A slack m i := by
  unfold retained at got
  split at got
  · contradiction
  next clean =>
    have runs := (attempt_iff A _ _ u).mp got
    exact ⟨clean,runs.1 ▸ (show result A u.val.original = some u.val.first from u.property.accepted),runs⟩

theorem retained_route (k : VisitKey) :
    route a seed A slack m i = some k ↔ ∃ x, keep i = some x ∧ keyOf a seed A slack m i x = k :=
  Option.map_eq_some_iff

theorem route_cover (k : VisitKey) (hit : route a seed A slack m i = some k) :
    k ∈ visited a seed A slack m i := by
  obtain ⟨x,ok,rfl⟩ := (retained_route a seed A slack m i k).mp hit
  exact visit_original a seed A i.1 _ (retained_origin a seed A slack m i x ok).2.1

theorem route_pool (k : VisitKey) (hit : route a seed A slack m i = some k) (j : Sample slack m) :
    j ∈ pool (visited a seed A slack m) k ↔ RoK.Agrees j.1 k.2 := by
  obtain ⟨x,ok,rfl⟩ := (retained_route a seed A slack m i k).mp hit
  rw [pool,mem_filter,and_iff_right (mem_univ _)]
  exact visit_completions a seed A i.1 _ (retained_origin a seed A slack m i x ok).2.1 j.1

theorem route_match (j : Sample slack m) (v : Fork a seed A)
    (one : keep i = some u) (two : keep j = some v)
    (same : route a seed A slack m i = route a seed A slack m j) :
    input u = input v ∨ CheckpointTerminalRows.DigestCollision a seed u.val.first.1 v.val.first.1 := by
  obtain ⟨clean,first,_⟩ := retained_origin a seed A slack m i u one
  obtain ⟨other,second,_⟩ := retained_origin a seed A slack m j v two
  simp only [route,one,two,Option.map_some,Option.some.injEq] at same
  exact visit_match a seed A i.1 _ j.1 _ first second clean other same

noncomputable def dropped :=
  indicator ((result A (initial a seed slack m i)).isSome = true ∧ keep i = none)

theorem drop_eq : dropped a seed A slack m i =
    CheckpointBlockYield.accepted a seed A i.1 - win (keep i) := by
  rw [CheckpointBlockYield.accepted,forward_result]
  unfold dropped initial
  cases h : keep i with
  | none => cases result A (environment a seed i.1) <;> simp [win,indicator]
  | some x =>
    have first := (retained_origin a seed A slack m i x h).2.1
    simp [first,indicator,win]

theorem drop_bound (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5) :
    (𝔼 j, dropped a seed A slack m j) ≤ replayLoss N m slack := by
  have recov := recovery a seed A (gain a seed slack m)
    (fun x next h fresh fits p => expect_le univ_nonempty (fun b _ =>
      CheckpointFourRate.branch_le p fresh fits (report a seed x next h) slack m b))
    _ (siteFee_nonneg N m slack) N budget room (fun x next h fresh fits live size =>
      site_failure live.some fresh fits (report a seed x next h) slack m N size room)
  have per (p : World) : measured a seed A (gain a seed slack m) p ≤ 𝔼 b, win (keep (p,b)) := by
    by_cases dirty : escape a seed A p
    · unfold measured CheckpointStageCharge.measured
      dsimp only
      split <;> simp [dirty,retained,win]
    · simpa only [retained,ite_eq_right dirty] using measured_pairs a seed A slack m p
  have h := recov.trans (expect_le_expect fun p _ => per p)
  rw [← univ_product_univ,expect_product]
  simp only [drop_eq,expect_sub_distrib,Fintype.expect_const]
  unfold replayLoss
  linarith only [h]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte

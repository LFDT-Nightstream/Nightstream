import ProtogaLattice.Proofs.History.Checkpoint.Replay.Targets.Collision

/-! # Checking framed verifier-target reports with two accumulator digest evaluations -/

namespace ProtogaLattice.Exec.IVC.CheckpointTargetCheck
open OracleComp OracleSpec Math Protocols Protocols.IVC LaneCost AdaptiveFoldGame Circuit Kind14History
  CheckpointTargetCollision CheckpointPermutation
attribute [local instance] fact_nonSquare_v1
open scoped BigOperators Classical
local notation "pinned" => CheckpointDeployedWorld.world
abbrev Program := Kind14RetryProgram.Program

def digest (U : FramedStateHash.Running) : Program (List (Fin Params.v1Modulus)) :=
  RoK.Duplex.hash (Duplex.rootOf HashDomain.accumulator.tag) (laneAccElems 2 U) 4

theorem digest_calls (U : FramedStateHash.Running) : (digest U).QueryBound 165 := by
  have h := RoK.Duplex.queryBound_hash (r := 12) (Duplex.rootOf HashDomain.accumulator.tag) (laneAccElems 2 U) 4
  rw [acc_words,Kind14RetryProgram.accumulator_calls] at h
  exact h

variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed

private def opened (r : FoldClaim k.lane.types) : Bool :=
  laneDecide k.lane.lay k.lane.idx k.lane.bits k.lane.dk.cs k.lane.key (v1LaneGamma (r.folds+1)) r.folded r.witness

noncomputable def compareOutput (r : FoldClaim k.lane.types) (out : Option FramedStateHash.Running) : Program Bool :=
  match out with
  | none => .pure false
  | some V => (digest r.folded).bind fun left =>
    (fun right => opened k r && decide (laneAccElems 2 r.folded ≠ laneAccElems 2 V) && decide (left = right)) <$> digest V

noncomputable def check (r : FoldClaim k.lane.types) : Program Bool :=
  compareOutput k r (k.lane.scheme.verify k.lane.scheme.key r.folds r.running r.fresh r.proof)

theorem check_value (r : FoldClaim k.lane.types) : (check k r).run pinned = true ↔ Wins k r := by
  unfold check compareOutput Wins
  cases got : k.lane.scheme.verify k.lane.scheme.key r.folds r.running r.fresh r.proof with
  | none => simp [RoK.OracleComp.run]
  | some V =>
    simp only [RoK.OracleComp.run_bind,RoK.OracleComp.run_map,Bool.and_eq_true,decide_eq_true_eq,Option.some.injEq,exists_eq_left']
    have distinct : laneAccElems 2 r.folded ≠ laneAccElems 2 V ↔ r.folded ≠ V := laneAccElems_injective.eq_iff.not
    rw [distinct,and_assoc]
    rfl

theorem compare_calls (r : FoldClaim k.lane.types) (out : Option FramedStateHash.Running) :
    (compareOutput k r out).QueryBound 330 := by
  unfold compareOutput
  split
  · exact .pure _ _
  · exact (digest_calls _).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _) fun _ _ => (digest_calls _).map

theorem check_calls (r : FoldClaim k.lane.types) : (check k r).QueryBound 330 :=
  compare_calls k r _

variable (z : Seed)

noncomputable def read (bs : List Bool) : Option ((key : KeyInput) × FoldClaim key.lane.types) := do
  let (header,tail) ← StageProjection.unframe bs
  let v ← Kind14Arguments.encoding.decode header
  let s ← v.check
  let r ← (CanonicalStageWire.foldClaim s.app (List.ofFn z)).decode tail
  return ⟨s.key z,r⟩

noncomputable def checkBits (bs : List Bool) : Program Bool :=
  match read z bs with
  | none => .pure false
  | some ⟨key,r⟩ => check key r

theorem bits_value (bs : List Bool) : (checkBits z bs).run pinned = true ↔ wins z bs := by
  unfold checkBits wins read
  cases h : StageProjection.unframe bs with
  | none => simp
  | some pair =>
    rcases pair with ⟨header,tail⟩
    cases v : Kind14Arguments.encoding.decode header with
    | none => simp [v]
    | some args =>
      cases s : args.check with
      | none => simp [v,s]
      | some app =>
        cases r : (CanonicalStageWire.foldClaim app.app (List.ofFn z)).decode tail with
        | none => simp [v,s,r]
        | some claim =>
          simp [v,s,r]
          constructor
          · intro h
            exact ⟨claim,rfl,(check_value _ _).mp h⟩
          · rintro ⟨x,h,win⟩
            cases h
            exact (check_value _ _).mpr win

theorem bits_calls (bs : List Bool) : (checkBits z bs).QueryBound 330 := by
  unfold checkBits
  split
  · exact .pure _ _
  · exact check_calls ..

open CheckpointHistoryReplay CheckpointChosenApplication CheckpointBlockExposure CheckpointBlockWork
variable (limits : ℕ → Limits) (caps tries : ℕ → ℕ) (history : CheckpointCheckedSeeded.Coins limits tries) (attack : Raw)

noncomputable def experiment : OracleComp PermSpec Bool :=
  program limits caps tries history z attack >>= fun bytes => lift (checkBits z bytes)

theorem experiment_calls (S : ℕ) (budget : attack.QueryBound S) :
    (forward (experiment z limits caps tries history attack)).QueryBound (S + (S + ∑ j ∈ Finset.range 64, tries j * caps j) + 330) := by
  rw [experiment,forward_bind]
  apply (program_calls limits caps tries history z attack S budget).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro bytes _
  rw [forward_lift]
  exact (bits_calls z bytes).mapQuery _

theorem deployed_rate : rate limits caps tries z attack =
    𝔼 h : CheckpointCheckedSeeded.Coins limits tries, if evalWithAnswerFn (answers pinned)
      (experiment z limits caps tries h attack) then (1:ℝ) else 0 := by
  unfold rate
  apply Finset.expect_congr rfl
  intro h _
  simp only [experiment,evalWithAnswerFn_bind,lift_value,bits_value]

end ProtogaLattice.Exec.IVC.CheckpointTargetCheck

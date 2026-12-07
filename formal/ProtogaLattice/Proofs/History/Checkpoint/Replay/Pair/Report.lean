import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Certificate
import ProtogaLattice.Proofs.History.Checkpoint.Physical.Report

/-! # Encoding a running-digest collision or a seeded kernel vector from two capped replays -/

namespace ProtogaLattice.Exec.IVC.CheckpointPairReport
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation CheckpointBlockChosen CheckpointNestedBlock
  CheckpointPairProgram CheckpointPairCertificate CheckpointPhysicalReport
variable (a : Application) (seed : List UInt8)

noncomputable def selectReport (v u : Reading a seed) : Report :=
  let original := v.original.1.running
  if laneAccBytes original ≠ laneAccBytes v.alternate.1.running then .digest original v.alternate.1.running
  else if laneAccBytes original ≠ laneAccBytes u.alternate.1.running then .digest original u.alternate.1.running
  else .msis (evidence a seed v u)

variable (A : Producer a seed) (slack n L : ℕ) (left right : Retry.Tape (Coin slack) n)

noncomputable def wire := (attemptPair a seed A slack n L left).bind fun
  | none => .pure none
  | some v => Option.map (fun u => encode (selectReport a seed v u)) <$> attemptPair a seed A slack n L right

theorem calls : (wire a seed A slack n L left right).QueryBound (L+L) := by
  apply (CheckpointPairFuel.cutoff_bound L _).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro result _
  cases result with
  | none => exact .pure _ _
  | some v => exact (CheckpointPairFuel.cutoff_bound L _).map

theorem checked_bytes (p : World) (v u : Reading a seed)
    (hv : (attemptPair a seed A slack n L left).run p = some v)
    (hu : (attemptPair a seed A slack n L right).run p = some u)
    (clean : CheckpointBlockMatch.Clean a seed (CheckpointBlockMatch.guardedRun a seed A) p)
    (off : ¬CheckpointTreeRows.OnLine (first a seed v) (second a seed v) (second a seed u)) :
    let bytes := encode (selectReport a seed v u)
    (wire a seed A slack n L left right).run p = some bytes ∧ checkBytes a seed bytes = true := by
  refine ⟨by simp only [wire,RoK.OracleComp.run_bind,hv,RoK.OracleComp.run_map,hu,Option.map_some],?_⟩
  rw [checkBytes_encode]
  have base (b : Retry.Tape (Coin slack) n) (r : Reading a seed)
      (h : (attemptPair a seed A slack n L b).run p = some r) :=
    (support a seed p A slack n b r (uncapped a seed A slack n L p b r h)).2.2.2
  obtain ⟨orig,one⟩ := base left v hv
  obtain ⟨again,two⟩ := base right u hu
  have same := Option.some.inj (orig.symm.trans again)
  obtain ⟨d₁,f₁⟩ := HistoryAdaptiveFork.checkpoint_commitments a seed _ _ (one clean)
  obtain ⟨d₂,f₂⟩ := HistoryAdaptiveFork.checkpoint_commitments a seed _ _
    ((congrArg (fun r : Row a seed => HistoryAdaptiveFork.checkpoint a seed r.1) same).trans (two clean))
  unfold selectReport
  dsimp only
  split
  next diff => exact (digest_iff a seed _ _).mpr ⟨fun eq => diff (congrArg laneAccBytes eq),d₁⟩
  next h =>
    split
    next diff => exact (digest_iff a seed _ _).mpr ⟨fun eq => diff (congrArg laneAccBytes eq),d₂⟩
    next k =>
      have leftEq := LaneCost.VerifierCompact.acc_injective (Classical.not_not.mp h)
      have rightEq := LaneCost.VerifierCompact.acc_injective (Classical.not_not.mp k)
      exact binding a seed p A slack n left right v u (uncapped a seed A slack n L p left v hv)
        (uncapped a seed A slack n L p right u hu) ⟨congrArg _ leftEq,f₁⟩ ⟨congrArg _ rightEq,f₂⟩ off

open Finset Fintype
open scoped BigOperators Classical
variable (p : World)
local notation "Tape" => Retry.Tape (Coin slack) n
noncomputable abbrev readPair (b : Tape) := (attemptPair a seed A slack n L b).run p
local notation "reading" => readPair a seed A slack n L p

noncomputable def aligned (v u : Option (Reading a seed)) : ℝ :=
  match v,u with
  | some x,some y => if CheckpointTreeRows.OnLine (first a seed x) (second a seed x) (second a seed y) then 1 else 0
  | _,_ => 0

theorem mass (clean : CheckpointBlockMatch.Clean a seed (CheckpointBlockMatch.guardedRun a seed A) p) :
    (𝔼 b : Tape, if (reading b).isSome then (1:ℝ) else 0)^2 ≤
      (𝔼 b : Tape, 𝔼 c : Tape, aligned a seed (reading b) (reading c)) +
      (𝔼 b : Tape, 𝔼 c : Tape, if ((wire a seed A slack n L b c).run p).any (checkBytes a seed) then (1:ℝ) else 0) := by
  let hit := fun b : Tape => if (reading b).isSome then (1:ℝ) else 0
  have each (b c : Tape) : hit b * hit c ≤ aligned a seed (reading b) (reading c) +
      (if ((wire a seed A slack n L b c).run p).any (checkBytes a seed) then (1:ℝ) else 0) := by
    cases hv : reading b with
    | none => simp only [hit,hv,Option.isSome_none,Bool.false_eq_true,ite_false,zero_mul,aligned,zero_add]; split <;> norm_num
    | some v =>
      cases hu : reading c with
      | none => simp only [hit,hu,Option.isSome_none,Bool.false_eq_true,ite_false,mul_zero,aligned,hv]; split <;> norm_num
      | some u =>
        simp only [hit,hv,hu,Option.isSome_some,ite_true,one_mul,aligned]
        by_cases line : CheckpointTreeRows.OnLine (first a seed v) (second a seed v) (second a seed u)
        · rw [ite_eq_left line]; split <;> norm_num
        · obtain ⟨out,yes⟩ := checked_bytes a seed A slack n L b c p v u hv hu clean line
          simp only [ite_eq_right line,out,Option.any_some,yes,ite_true,zero_add,le_refl]
  have avg := expect_le_expect (s := univ) fun b _ => expect_le_expect (s := univ) fun c _ => each b c
  simpa only [←mul_expect,←expect_mul,expect_add_distrib,sq,hit] using avg

end ProtogaLattice.Exec.IVC.CheckpointPairReport

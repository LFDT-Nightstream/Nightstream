import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PublicTape

/-! # Bit-level wins and genuine predecessor pairs on the sampled trial -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointPairFuel (limit)
open SeededRecursiveUpdate (Seed)
variable {b : ℕ} (F : Family b) (slack m n N k cap h : ℕ)
local notation "obs" => watch F slack m N cap
local notation "L" => limit N m
local notation "extraBits" => publicWords (limit N m) h
local notation "stage" => checkedEntry F slack m n N k cap
local notation "replay" => replayBits F slack m n N k cap
local notation "T" => FiniteTrial b cap (limit N m) h
local notation "run" => finiteRun F slack m n N k cap h
local notation "outcome" => returned F slack m n N k cap h
local notation "mass" => simMass F slack m n N k cap h
attribute [local irreducible] DigestWin Opens Solved Collides

noncomputable def kernelChance {b cap J h : ℕ} (out : FiniteTrial b cap J h → List Bool) :=
  finiteMean fun x => indicator (keySolutionWins 17 (2^19) Params.v1.chainMSIS (List.ofFn x.1) (out x))

noncomputable def digestChance (out : T → List Bool) :=
  finiteMean fun x => indicator (∃ e, run x = some e ∧ DigestWin e.2.2.1 (out x))

theorem finite_real (budget : Guarded F N) (x : T) (e : CheckedEntry) (got : run x = some e) :
    e.2.1 = List.ofFn x.1 ∧ FromRow e.2.2.1 e.2.2.2 ∧
      ∃ p : World, stage (x.1,x.2.1,p,x.2.2.1) = e := by
  obtain ⟨p,rfl⟩ := simulated_run F slack m n N k cap h x.1 x.2.1 x.2.2.1 budget x.2.2.2 e got
  exact ⟨rfl,delivered_valid (F x.1 x.2.1).1 (List.ofFn x.1) (F x.1 x.2.1).2 slack m n N k cap p x.2.2.1,p,rfl⟩

theorem finite_kernel (budget : Guarded F N) : mass hasKernel = kernelChance (vector ∘ outcome) := by
  unfold simMass kernelChance finiteMean
  refine expect_congr rfl fun z _ => expect_congr rfl fun t _ =>
    expect_congr rfl fun u _ => expect_congr rfl fun r _ => ?_
  change score hasKernel (run (z,t,u,r)) = _
  simp only [Function.comp_apply,returned]
  cases eq : run (z,t,u,r) with
  | none =>
    change (0:ℝ) = indicator (keySolutionWins 17 (2^19) Params.v1.chainMSIS (List.ofFn z) [])
    exact (ite_eq_right (empty_solution (List.ofFn z))).symm
  | some e =>
    have seed := (finite_real F slack m n N k cap h budget _ _ eq).1
    change indicator (Solved e.2.1 (reportBytes e.2.2.2)) = _
    rw [Solved,Option.map_some,Option.getD_some]
    exact congrArg (fun s => indicator (keySolutionWins 17 (2^19) Params.v1.chainMSIS s
      (msisVectorOutput (reportBytes e.2.2.2)))) seed

theorem finite_digest (budget : Guarded F N) :
    mass hasDigest = digestChance F slack m n N k cap h (digest ∘ outcome) := by
  unfold simMass digestChance finiteMean
  refine expect_congr rfl fun z _ => expect_congr rfl fun t _ =>
    expect_congr rfl fun u _ => expect_congr rfl fun r _ => ?_
  change score hasDigest (run (z,t,u,r)) = _
  simp only [Function.comp_apply,returned]
  cases eq : run (z,t,u,r) with
  | none => simp [score,indicator]
  | some e =>
    have valid := (finite_real F slack m n N k cap h budget _ _ eq).2.1
    simp only [Option.some.injEq,exists_eq_left']
    exact congrArg indicator (propext (digest_output _ _ valid))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery

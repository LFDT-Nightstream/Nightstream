import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PublicLaw

/-! # Disjoint witness, kernel and digest scores on finite public and private bits -/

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
noncomputable def hasEvidence (e : CheckedEntry) := indicator (e.2.2.2.isSome = true)
noncomputable def hasPair (e : CheckedEntry) := indicator (Opens e.2.2.1 (witnesses e.2.2.2))
noncomputable def hasKernel (e : CheckedEntry) := indicator (Solved e.2.1 (reportBytes e.2.2.2))
noncomputable def hasDigest (e : CheckedEntry) := indicator (Collides e.2.2.1 (reportBytes e.2.2.2))

attribute [local irreducible] Opens Solved Collides result singleTape
theorem evidence_split (e : CheckedEntry) (valid : FromRow e.2.2.1 e.2.2.2) :
    hasEvidence e = hasPair e + hasKernel e + hasDigest e := by
  obtain ⟨a,s,row,out⟩ := e
  change FromRow row out at valid
  have eq := row_partition row out valid
  simp only [hasEvidence,hasPair,hasKernel,hasDigest]
  cases out with
  | none =>
    simp [indicator,witnesses,reportBytes,no_opening,no_kernel,no_digest]
  | some x =>
    obtain ⟨r,hit,_⟩ := valid x rfl
    subst row
    simp only [indicator,Option.isSome_some,reduceCtorEq,and_false,true_and,
      ite_false,ite_true,zero_add] at eq ⊢
    by_cases yes : Opens (some r) (witnesses (some x))
    · simp only [yes,not_true_eq_false,ite_false,ite_true] at eq ⊢
      rw [add_assoc,← eq,add_zero]
    · simp only [yes,not_false_eq_true,ite_false,ite_true,zero_add] at eq ⊢
      exact eq

local notation "sim" => simulate F slack m n N k cap h
local notation "mass" => simMass F slack m n N k cap h

theorem sim_split (budget : Guarded F N) :
    mass hasEvidence = mass hasPair + mass hasKernel + mass hasDigest := by
  unfold simMass
  simp only [← expect_add_distrib]
  refine expect_congr rfl fun z _ => expect_congr rfl fun t _ =>
    expect_congr rfl fun u _ => expect_congr rfl fun r _ => ?_
  cases eq : sim z t u r with
  | none => simp [score]
  | some e =>
    obtain ⟨p,rfl⟩ := simulated_run F slack m n N k cap h z t u budget r e eq
    exact evidence_split _ (delivered_valid (F z t).1 (List.ofFn z) (F z t).2 slack m n N k cap p u)

theorem ideal_evidence : average F acceptedMass =
    idealMass F slack m n N k cap hasEvidence + seedMiss F slack m n N k cap := by
  unfold idealMass seedMiss average acceptedMass tapeMiss
  simp only [← expect_add_distrib]
  refine expect_congr rfl fun z _ => expect_congr rfl fun t _ => expect_congr rfl fun p _ => ?_
  rw [← Fintype.expect_const (ι := Word cap) (indicator _)]
  refine expect_congr rfl fun u _ => ?_
  have ok := delivered_valid (F z t).1 (List.ofFn z) (F z t).2 slack m n N k cap p u
  simp only [hasEvidence,checkedEntry]
  unfold delivered at ok ⊢
  cases eq : (singleTape (F z t).1 (List.ofFn z) (F z t).2 slack m n N k p cap u).join with
  | none => simp [indicator]
  | some e =>
    obtain ⟨r,hit,_⟩ := ok e eq
    dsimp only at hit
    rw [hit]
    simp [indicator]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery

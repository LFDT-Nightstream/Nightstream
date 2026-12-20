import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReturnPartition

/-! # Exact witness and reporter probabilities for the original guarded submission -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N k cap : ℕ)
local notation "E" => singleTape a seed A slack m n N k
local notation "original" => fun p => result A (environment a seed p)

noncomputable def delivered (p : World) (t : Word cap) := (E p cap t).join
noncomputable def emitted (p : World) (t : Word cap) := reportBytes (delivered a seed A slack m n N k cap p t)

local notation "runOne" => delivered a seed A slack m n N k cap
local notation "wireOut" => emitted a seed A slack m n N k cap
attribute [local irreducible] result singleTape ValidPair

theorem delivered_valid (p : World) (t : Word cap) : FromRow (original p) (runOne p t) := by
  intro e got
  unfold delivered at got
  cases eq : E p cap t with
  | none => rw [eq] at got; contradiction
  | some z =>
    rw [eq] at got
    exact single_sound a seed A slack m n N k p cap t e (eq.trans (congrArg some got))

theorem delivered_pair (p : World) (t : Word cap) (pair : Pair)
    (got : witnesses (runOne p t) = some pair) :
    ∃ r, original p = some r ∧ ValidPair a seed r.1 pair :=
  pair_from_row _ _ (delivered_valid a seed A slack m n N k cap p t) pair got

theorem delivered_digest (p : World) (t : Word cap) :
    Collides (original p) (wireOut p t) ↔ Digest a seed (wireOut p t) :=
  digest_from_row _ _ (delivered_valid a seed A slack m n N k cap p t)

noncomputable def acceptedMass := 𝔼 p, indicator ((original p).isSome = true)

noncomputable def witnessMass :=
  𝔼 p, 𝔼 t, indicator (Opens (original p) (witnesses (runOne p t)))

noncomputable def kernelMass :=
  𝔼 p, 𝔼 t, indicator (Solved seed (wireOut p t))

noncomputable def digestMass :=
  𝔼 p, 𝔼 t, indicator (Collides (original p) (wireOut p t))

local notation "W" => witnessMass a seed A slack m n N k cap
local notation "K" => kernelMass a seed A slack m n N k cap
local notation "D" => digestMass a seed A slack m n N k cap

theorem partition :
    acceptedMass a seed A = W + (tapeMiss a seed A slack m n N k cap + K + D) := by
  unfold acceptedMass witnessMass tapeMiss kernelMass digestMass emitted
  simp only [← expect_add_distrib]
  apply expect_congr rfl
  intro p _
  rw [← Fintype.expect_const (ι := Word cap) (indicator _)]
  apply expect_congr rfl
  intro t _
  have eq := row_partition _ _ (delivered_valid a seed A slack m n N k cap p t)
  rw [← show runOne p t = (E p cap t).join from rfl,← eq]
  by_cases ok : Opens (original p) (witnesses (runOne p t))
  · have accepted : (original p).isSome = true := by
      obtain ⟨r,_,hit,_⟩ := ok
      rw [hit]
      rfl
    simp [indicator,ok,accepted]
  · simp [indicator,ok]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery

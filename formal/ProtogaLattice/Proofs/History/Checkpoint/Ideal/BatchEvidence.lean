import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BatchMargin
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.WitnessMass

/-! # Joint recovery of the pairs for all 64 original rows -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
variable (a : Application) (seed : List UInt8) (B : Batch a seed)
  (slack m n N k cap : ℕ)
local notation "A" => projection a seed B
local notation "original" => fun i p => result (A i) (environment a seed p)
local notation "out" => fun i => delivered a seed (A i) slack m n N k cap

def AllAccepted (p : World) := ∀ i, ((original) i p).isSome = true
def AllOpened (p : World) (t : Word cap) :=
  ∀ i, Opens ((original) i p) (witnesses ((out) i p t))
def SomeKernel (p : World) (t : Word cap) :=
  ∃ i, Solved seed (reportBytes ((out) i p t))
def SomeDigest (p : World) (t : Word cap) :=
  ∃ i, Collides ((original) i p) (reportBytes ((out) i p t))

local notation "opened" => AllOpened a seed B slack m n N k cap
local notation "kernel" => SomeKernel a seed B slack m n N k cap
local notation "digest" => SomeDigest a seed B slack m n N k cap
local notation "miss" => MissedRow a seed (A) slack m n N k cap
noncomputable def batchAcceptance := 𝔼 p, indicator (AllAccepted a seed B p)
noncomputable def batchPairs := 𝔼 p, 𝔼 t, indicator (opened p t)
noncomputable def batchKernel := 𝔼 p, 𝔼 t, indicator (kernel p t)
noncomputable def batchDigest := 𝔼 p, 𝔼 t, indicator (digest p t)

attribute [local irreducible] result singleTape Solved Opens Collides

theorem batch_outcomes (p : World) (t : Word cap) (yes : AllAccepted a seed B p)
    (covered : ¬miss p t) : opened p t ∨ kernel p t ∨ digest p t := by
  by_cases s : kernel p t
  · exact .inr (.inl s)
  by_cases d : digest p t
  · exact .inr (.inr d)
  left
  intro i
  by_contra bad
  obtain ⟨r,eq⟩ := Option.isSome_iff_exists.mp (yes i)
  obtain ⟨e,got,_⟩ := Classical.byContradiction fun h => covered ⟨i,r,eq,h⟩
  have hit : (out) i p t ≠ none := by simp only [delivered,got,Option.join_some,ne_eq,not_false_eq_true,reduceCtorEq]
  have law := row_partition _ _ (delivered_valid a seed (A i) slack m n N k cap p t)
  have ns : ¬Solved seed (reportBytes ((out) i p t)) := fun h => s ⟨i,h⟩
  have nd : ¬Collides ((original) i p) (reportBytes ((out) i p t)) := fun h => d ⟨i,h⟩
  simp [indicator,yes i,bad,hit,ns,nd] at law

attribute [local irreducible] AllAccepted AllOpened SomeKernel SomeDigest MissedRow

theorem account_events {acc pairs ker dig failure : Prop}
    (h : acc → ¬failure → pairs ∨ ker ∨ dig) :
    indicator acc ≤ indicator pairs + indicator ker + indicator dig + indicator failure := by
  unfold indicator
  split_ifs <;> norm_num; tauto

theorem batch_account :
    batchAcceptance a seed B ≤ batchPairs a seed B slack m n N k cap +
      batchKernel a seed B slack m n N k cap + batchDigest a seed B slack m n N k cap +
      anyMiss a seed (A) slack m n N k cap := by
  unfold batchAcceptance batchPairs batchKernel batchDigest anyMiss
  simp only [← expect_add_distrib]
  apply expect_le_expect
  intro p _
  rw [← Fintype.expect_const (ι := Word cap) (indicator _)]
  apply expect_le_expect
  intro t _
  exact account_events (batch_outcomes a seed B slack m n N k cap p t)

attribute [local irreducible] batchAcceptance batchPairs batchKernel batchDigest anyMiss

theorem batch_short_pairs (budget : MixedBound B 978961)
    (accepts : 1/2 ≤ batchAcceptance a seed B) :
    203/500 < batchPairs a seed B 16 (2^32) (2^32) (2^20) 4 (2^83) +
      batchKernel a seed B 16 (2^32) (2^32) (2^20) 4 (2^83) +
      batchDigest a seed B 16 (2^32) (2^32) (2^20) 4 (2^83) := by
  have h := accepts.trans (batch_account a seed B 16 (2^32) (2^32) (2^20) 4 (2^83))
  rw [show (203:ℝ)/500 = 1/2 - 47/500 by norm_num]
  rw [sub_lt_iff_lt_add]
  exact h.trans_lt (add_lt_add_right (batch_short a seed B budget) _)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery

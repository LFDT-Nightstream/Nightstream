import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RoundPrefix
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Uniform

/-! # The degree-eight error at an adaptively selected sum-check address -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryFoldCollision
  HistoryAdaptiveFork.ChosenFile HistoryCheckpointBytes HistoryAddressResume HistoryByteSubmission
  ChallengeWords FinalResponse
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "C" => Params.nega64ChallengeSet.C
local notation "E" => Fq2 Q 2
open FoldSegment Finset Fintype
open scoped BigOperators

open CheckpointPermutation CheckpointBlockWork
open CheckpointBlockChosen (World Producer escape)
open CheckpointRoundBlock (absorbedOps rawInput)
open CheckpointRoundUniform (scalar_mean)
open CheckpointBlockExposure (verified)

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (s : Statement seed) (w : Openings) (j : Fin 25)

def RoundBad : Input → E → Prop
  | .sumcheck p g,z => z ∈ exceptional s w p g
  | _,_ => False

theorem round_bad (J : Answers) {n : ℕ} (p : Past n) (g : Fin n → Polynomial E) (i : Fin n)
    (bad : fails s w (stage J (rounds p g i)) (J (rounds p g i))) :
    RoundBad seed s w (stage J (rounds p g i)) (scalar (J (rounds p g i))) := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    cases i using Fin.cases with
    | zero => exact bad
    | succ i => exact ih (.step p (g 0)) (Fin.tail g) i bad

def roundTest (p : World) (r : Submission a seed) (b : Block) :=
  RoundBad seed s w (roundInput a seed j p r) (CheckpointRoundUniform.scalar b)

theorem round_rare (p : World) (r : Submission a seed) :
    (𝔼 b, indicator (roundTest a seed s w j p r b)) ≤ 8/(Q:ℝ)^2 := by
  unfold roundTest
  rw [scalar_mean (fun z => indicator (RoundBad seed s w (roundInput a seed j p r) z))]
  cases roundInput a seed j p r with
  | sumcheck prev g =>
    simpa only [Nat.cast_ofNat,RoundBad] using scalar_mass _ 8 (exceptional_bound s w prev g)
  | _ => simp [RoundBad,indicator]; positivity

def RoundHit := Fires a seed A s (absorbedOps a seed j) (roundTest a seed s w j)

theorem round_fires (p : World) (r : Submission a seed)
    (ok : result A (environment a seed p) = some r) (st : statement a seed r.1 = s)
    (bad : fails s w (roundInput a seed j p r)
      (table a seed (environment a seed p) r.1 (roundKey a seed j p r))) :
    RoundHit a seed A s w j p := by
  have hit := round_bad seed s w (table a seed (environment a seed p) r.1) .start
    (view a seed (environment a seed p) r.1 r.2).rounds j bad
  have eq := (round_point a seed j p r).trans (CheckpointRoundBlock.file_challenge a seed j r.1 p)
  change RoundBad seed s w (roundInput a seed j p r)
    (scalar (table a seed (environment a seed p) r.1 (roundKey a seed j p r))) at hit
  rw [eq] at hit
  exact ⟨r,ok,st,hit⟩

theorem round_rate (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Q^5) :
    (𝔼 p, indicator (¬ escape a seed A p ∧ RoundHit a seed A s w j p)) ≤ N * blockFee N (8/(Q:ℝ)^2) := by
  refine frozen_rate a seed A s (absorbedOps a seed j) (roundTest a seed s w j)
    (CheckpointRoundBlock.query a seed j) ?_ _ (by positivity) (round_rare a seed s w j) N budget room
  intro x site p r q t u v agree b
  unfold roundTest
  rw [round_prefix a seed A s j x site p r q t u v agree]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte

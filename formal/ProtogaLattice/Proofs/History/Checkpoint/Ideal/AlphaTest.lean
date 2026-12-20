import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RingTest
import ProtogaLattice.Proofs.History.Checkpoint.Block.Wide

/-! # The alpha test before reading the block shared with the final challenge -/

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
open CheckpointPermutation CheckpointFinalBlock CheckpointBlockWork
open CheckpointBlockChosen (World Producer escape)
open CheckpointBlockLeaf (leafOracle)
open CheckpointRoundCausal (ch)
open CheckpointBlockExposure (verified)
local notation "R" => NegaQ Q 64

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (s : Statement seed) (w : Openings)

open CheckpointFileSchedule (absorbTranscript accepted_index)
open CheckpointBlockMatch (compatible_blocks matching_checkpoints)

theorem alpha_input (f : File a seed) (p : World) :
    CheckpointAbsorbedSite.inputAt a seed (absorbTranscript a seed) f p = finalInput a seed f p := by
  unfold CheckpointAbsorbedSite.inputAt CheckpointAbsorbedSite.program absorbTranscript
  unfold finalInput CheckpointFinalBlock.input CheckpointFinalBlock.absorbed
  rw [Duplex.run_eq]

def alphaTest (p : World) (r : Submission a seed) (b : Block) :=
  let z := candidateStackRows s w (physicalStack a seed p r)
  let c := ch a seed (leafOracle a seed p) r.1
  ringDraw b ∈ alphaBad z.1 z.2 1 C c.σ.toRq c.δ.toRq (fun i => (r.1.proof.F i).toRq)

def AlphaHit := Fires a seed A s (absorbTranscript a seed) (alphaTest a seed s w)

theorem alpha_rare (p : World) (r : Submission a seed) :
    (𝔼 b, indicator (alphaTest a seed s w p r b)) ≤ ringFee := by
  let z := candidateStackRows s w (physicalStack a seed p r)
  exact ring_rare _ (alpha_bound z.1 z.2 1 C separated _ _ _)

theorem alpha_fires (p : World) (r : Submission a seed)
    (ok : result A (environment a seed p) = some r) (st : statement a seed r.1 = s)
    (bad : let J := table a seed (environment a seed p) r.1
           let t := view a seed (environment a seed p) r.1 r.2
           let k := Key.alpha (claims t) t.foldCoefficients
           fails s w (stage J k) (J k)) :
    AlphaHit a seed A s w p := by
  obtain ⟨σ,δ,α⟩ := ring_eq a seed p r
  have actual : (ch a seed (leafOracle a seed p) r.1).αF =
      CheckpointFinalEntry.decode (alphaWords (p (finalInput a seed r.1 p))) :=
    (CheckpointFinalBlock.file_challenges p a seed r.1).1
  dsimp only [stage,fails] at bad
  rw [stack_eq a seed p r,σ,δ,α,actual] at bad
  refine ⟨r,ok,st,?_⟩
  rw [alpha_input]
  exact bad

theorem alpha_frozen : Frozen a seed A s (absorbTranscript a seed) (alphaTest a seed s w) := by
  intro x site p r q t u v agree b
  have here := u.first
  rw [← u.input,alpha_input] at here
  have same := u.input.trans v.input.symm
  rw [alpha_input,alpha_input] at same
  have one := (original_result a seed A p).symm.trans u.original
  have two := (original_result a seed A q).symm.trans v.original
  have blocks := compatible_blocks a seed A p q r t site one two u.clean v.clean here agree same
  have hf := accepted_index a seed r.1 ((CheckpointBlockExposure.verified_row a seed p A r).mp one).2
  have hg := accepted_index a seed t.1 ((CheckpointBlockExposure.verified_row a seed q A t).mp two).2
  have key := matching_checkpoints a seed r.1 t.1 hf hg blocks
  have run : r.1.running = t.1.running := congrArg (fun z : Statement seed => z.2.running)
    (u.selected.trans v.selected.symm)
  have shared := CheckpointBlockWide.matched_challenges a seed p q A r t site one two u.clean here agree key run
  have proof := HistoryCheckpointBytes.same_proof a seed r.1 t.1 key
  simp only [alphaTest,physicalStack,shared,proof]

theorem alpha_rate (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Q^5) :
    (𝔼 p, indicator (¬ escape a seed A p ∧ AlphaHit a seed A s w p)) ≤ N * blockFee N ringFee := by
  refine frozen_rate a seed A s (absorbTranscript a seed) (alphaTest a seed s w)
    ?_ (alpha_frozen a seed A s w) ringFee (by unfold ringFee; positivity)
    (alpha_rare a seed s w) N budget room
  intro f p n
  rw [alpha_input]
  exact CheckpointBlockCoverage.file_query p a seed f n

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte

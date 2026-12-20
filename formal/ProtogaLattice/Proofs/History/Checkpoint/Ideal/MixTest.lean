import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RoundPrefix
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Uniform

/-! # The stacked reading error at the first visit to the mixing input -/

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
open CheckpointLambdaBlock (absorbedOps rawInput)
open CheckpointLambdaUniform (triples decoded_mean)
open CheckpointBlockExposure (verified)

variable (a : Application) (seed : List UInt8) (A : Producer a seed)
  (s : Statement seed) (w : Openings)

open CheckpointRoundCausal (ch)
open CheckpointBlockLeaf (leafOracle)

noncomputable def mixSet (p : World) (r : Submission a seed) :=
  let c := ch a seed (leafOracle a seed p) r.1
  let y := claimedReads s w c.βlo c.ρ
  readBad (s.1.lane seed).bits fieldChallenges r.1.proof.v1 y.1 r.1.proof.v0 y.2

def mixTest (p : World) (r : Submission a seed) (b : Block) :=
  triples b ∈ mixSet a seed s w p r

def MixHit := Fires a seed A s (absorbedOps a seed) (mixTest a seed s w)

theorem mix_rare (p : World) (r : Submission a seed) :
    (𝔼 b, indicator (mixTest a seed s w p r b)) ≤ 3/(Q:ℝ)^2 := by
  unfold mixTest
  rw [decoded_mean (fun z => indicator (z ∈ mixSet a seed s w p r))]
  simpa only [Nat.cast_ofNat] using vector_mass (n := 3) (by decide) (mixSet a seed s w p r) 3
    (FoldSegment.read_bound _ _ _ _ _ _)

theorem mix_fires (p : World) (r : Submission a seed)
    (ok : result A (environment a seed p) = some r) (st : statement a seed r.1 = s)
    (bad : let J := table a seed (environment a seed p) r.1
           let t := view a seed (environment a seed p) r.1 r.2
           let k := Key.mix (claims t).reads
           fails s w (stage J k) (J k)) :
    MixHit a seed A s w p := by
  let J := table a seed (environment a seed p) r.1
  let t := view a seed (environment a seed p) r.1 r.2
  let c := ch a seed (leafOracle a seed p) r.1
  have h := path_view a seed (environment a seed p) r.1 r.2
  have lowEq : low (J .running) = c.βlo := congrArg (fun z => z.1.1.1.2.1) h
  have pointEq : point J t.rounds = c.ρ := congrArg (fun z => z.1.1.1.2.2.2) h
  have mixEq : mix (J (.mix (claims t).reads)) = c.lam := congrArg (fun z => z.1.1.2) h
  let y := claimedReads s w (low (J .running)) (point J t.rounds)
  change mix (J (.mix (claims t).reads)) ∈
    readBad (s.1.lane seed).bits fieldChallenges r.1.proof.v1 y.1 r.1.proof.v0 y.2 at bad
  have real : c.lam = triples (p (rawInput a seed r.1 p)) :=
    CheckpointLambdaBlock.file_challenge a seed r.1 p
  unfold y at bad
  rw [mixEq,real,lowEq,pointEq] at bad
  exact ⟨r,ok,st,bad⟩

theorem mix_rate (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N) (room : N < Q^5) :
    (𝔼 p, indicator (¬ escape a seed A p ∧ MixHit a seed A s w p)) ≤ N * blockFee N (3/(Q:ℝ)^2) := by
  refine frozen_rate a seed A s (absorbedOps a seed) (mixTest a seed s w)
    (CheckpointLambdaBlock.query a seed) ?_ _ (by positivity) (mix_rare a seed s w) N budget room
  intro x site p r q t u v agree b
  have here := u.first
  rw [← u.input] at here
  obtain ⟨_,one,zero,β,ρ,_⟩ := CheckpointLambdaBlock.matching a seed A p q r t site
    ((original_result a seed A p).symm.trans u.original)
    ((original_result a seed A q).symm.trans v.original)
    u.clean v.clean here agree (u.input.trans v.input.symm)
  simp only [mixTest,mixSet,one,zero,β,ρ]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte

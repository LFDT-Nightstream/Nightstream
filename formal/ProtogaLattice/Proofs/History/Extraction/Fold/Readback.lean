import ProtogaLattice.Proofs.History.Extraction.Fold.Replay
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.TranscriptReplay
import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.PathIndex

/-! # Interactive evidence from a decoded fold claim -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryFoldCollision

open Math Relations Protocols Protocols.IVC InteractiveGame Finset
attribute [local instance] Circuit.fact_nonSquare_v1

variable (a : Application) (seed : List UInt8) (f : FoldClaim (a.lane seed).types)

noncomputable def fileStatement :=
  let X := a.lane seed
  (⟨Duplex.bytesOfElems (List.ofFn X.scheme.key), f.folds, f.running, f.fresh.1, f.fresh.2⟩ :
    LaneStatement Params.v1Modulus 2 64 17 6 19 4 3 1 X.dk.cs.w)

noncomputable def filePath : Path :=
  stackTuple (laneChallenges (a.lane seed).xof (fileStatement a seed f) f.proof)

attribute [local irreducible] fieldChallenges paths Params.nega64ChallengeSet in
set_option maxRecDepth 4000 in
theorem filePath_mem : filePath a seed f ∈ paths := by
  let X := a.lane seed
  let ch := laneChallenges X.xof (fileStatement a seed f) f.proof
  have field (z : Fq2 Params.v1Modulus 2) : z ∈ fieldChallenges := by
    cases z with | mk u v => exact PathIndex.field_mem (u,v)
  rw [PathIndex.path_set]
  change stackTuple ch ∈ stepTuples (stackPaths fieldChallenges 6 25 3 ×ˢ Params.nega64ChallengeSet.C) Params.nega64ChallengeSet.C
  simp only [stackTuple, stepTuples, stackPaths, mergedPaths, Finset.mem_product, Fintype.mem_piFinset]
  refine ⟨⟨⟨⟨fun _ => field _,fun _ => field _,field _,fun _ => field _⟩,fun _ => field _⟩,?_⟩,?_,?_,?_⟩ <;>
    rw [Params.nega64ChallengeSet_C]
  all_goals exact toRq_sampleChallenge_mem (by decide) _

noncomputable def fileStrategy : Strategy :=
  let X := a.lane seed
  let ch := laneChallenges X.xof (fileStatement a seed f) f.proof
  f.proof.toSpec (laneRoundPolys X.idx X.bits f.running ch f.proof) (fun j => RqC.toRq (f.witness j))

set_option maxRecDepth 4000 in
theorem matched_readback (hf : f.Accepted (a.scheme seed) (a.relation seed)) :
    MatchedLeaf a seed f f (fileStrategy a seed f) (filePath a seed f) := by
  let X := a.lane seed
  have v := (X.scheme_verify_eq_some_iff X.scheme.key f.folds f.running f.fresh f.proof f.folded).mp hf.1
  have rel := (laneDecide_iff X.lay X.idx X.bits X.dk.cs X.key (v1LaneGamma (f.folds+1)) f.folded f.witness).mp hf.2
  have spec := laneFsVerify_laneStepAccepts (b := 2) (by decide : 64 ≤ 64) X.lay X.xof X.dk.cs X.L X.idx X.bits
    (fileStatement a seed f) (encodeStackProof f.proof) (negaNorm Params.v1Modulus 64) (X.key.map RqC.toRq)
    (v1LaneGamma (f.folds+1)) (fun j => RqC.toRq (f.witness j))
  obtain ⟨_,π,decoded,checked⟩ := spec.mp ⟨(f.folded,f.folds+1),v,rel⟩
  have same : f.proof = π := Option.some.inj ((decodeStackProof_encodeStackProof (by decide) f.proof).symm.trans decoded)
  subst π
  exact ⟨hf,rfl,rfl,checked,rfl,rfl⟩

attribute [local irreducible] paths fileStrategy filePath in
set_option maxRecDepth 4000 in
theorem matched_of_transcript (h : FoldClaim (a.lane seed).types)
    (accepted : h.Accepted (a.scheme seed) (a.relation seed)) (folds : h.folds = f.folds)
    (running : h.running = f.running) (fresh : h.fresh = f.fresh) (pr : Strategy)
    (answers : transcript (fileStrategy a seed h) (filePath a seed h) = transcript pr (filePath a seed h)) :
    filePath a seed h ∈ paths ∧ MatchedLeaf a seed f h pr (filePath a seed h) := by
  refine ⟨filePath_mem a seed h,?_⟩
  let y := filePath a seed h
  let s : Statement seed := ⟨a,h.folds,h.running,h.fresh⟩
  have own := matched_readback a seed h accepted
  have cap := (((a.lane seed).scheme_verify_eq_some_iff_holds (by decide) (a.lane seed).scheme.key
    h.folds h.running h.fresh h.proof h.folded).mp accepted.1).1
  have passes := (Replay.check_eq seed s (fileStrategy a seed h) y).mpr ⟨cap,own.checked⟩
  rw [answers] at passes
  have checks : foldChecks seed s pr y := ((Replay.check_eq seed s pr y).mp passes).2
  have witness := congrArg (fun t : InteractiveGame.Transcript => t.opening.w) answers
  refine ⟨accepted, congrArg _ running, congrArg _ fresh, ?_, own.challenge, own.witness.trans witness⟩
  rw [← folds, ← running, ← fresh]
  exact checks

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.HistoryFoldCollision

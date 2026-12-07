import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Report

/-! # Testing a fixed candidate from a capped replay at the original initial squeeze -/

namespace ProtogaLattice.Exec.IVC.CheckpointReplayResidual
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision CheckpointBlockChosen CheckpointBlockVisit
  CheckpointPermutation CheckpointBlockWork CheckpointBlockExposure CheckpointFinalBlock CheckpointBlockFamily
  CheckpointNestedBlock CheckpointPairCertificate CheckpointPairProgram CheckpointBlockLeaf CheckpointPairValidity
  OracleComp Finset Fintype
open scoped Classical BigOperators Matrix
attribute [local irreducible] Params.nega64ChallengeSet
variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack n L : ℕ)
  (p : World) (bits : Retry.Tape (Coin slack) n) (v : Reading a seed)

noncomputable abbrev recovered := CheckpointPredecessor.candidate (first a seed v) (second a seed v)

variable (hit : (attemptPair a seed A slack n L bits).run p = some v)
include hit in
theorem opens (same : Matches a seed v.original.1 v.alternate.1)
    (valid : Valid a seed v.original.1 (recovered a seed v)) :
    v.original.1.Extracted (a.relation seed) (asOpening (recovered a seed v)) := by
  have underlying := uncapped a seed A slack n L p bits v hit
  obtain ⟨bl,br,distinct,raw,_⟩ := support a seed p A slack n bits v underlying
  have rhs := transport a seed same br
  have op := interpolate_open _ (Params.nega64ChallengeSet.isUnit_sub _ bl.1 _ rhs.1 distinct) bl.2.1 rhs.2.1
  have ok := verified_check a seed p A v.original (CheckpointFixedRow.verified_output a seed p A v.original raw)
  have eqn : CheckpointLeaf.read a seed (leafOracle a seed p) v.original = first a seed v := by
    rw [CheckpointPairProgram.value] at underlying
    obtain ⟨pair,_,rfl⟩ := Option.map_eq_some_iff.mp underlying
    exact Prod.ext (leaf_challenge a seed p pair.1) rfl
  have useValid := CheckpointPairValidity.extracted_of_openings a seed _ v.original (second a seed v) ok
  rw [eqn] at useValid
  exact useValid valid op.1 op.2

open CheckpointRealInitial CheckpointInitialUniform CheckpointPhysicalReport

include hit in
theorem clean_test (clean : CheckpointBlockMatch.Clean a seed (CheckpointBlockMatch.guardedRun a seed A) p)
    (miss : ¬v.original.1.Extracted (a.relation seed) (asOpening (recovered a seed v))) :
    let collision := Report.digest v.original.1.running v.alternate.1.running
    checkBytes a seed (encode collision) = true ∨
      (𝔼 r : CheckpointInitialUniform.Rates, let ch := pack r
                    if residual a seed v.original.1 (recovered a seed v) ch.1 ch.2.1 ch.2.2.1 = 0 then (1:ℝ) else 0) ≤
        27/(Params.v1Modulus:ℝ)^2 := by
  have underlying := uncapped a seed A slack n L p bits v hit
  have key := (support a seed p A slack n bits v underlying).2.2.2.2 clean
  obtain ⟨digest,fresh⟩ := HistoryAdaptiveFork.checkpoint_commitments a seed _ _ key
  by_cases eqn : v.original.1.running = v.alternate.1.running
  · right
    exact invalid_root a seed _ _ (fun valid => miss (opens a seed A slack n L p bits v hit ⟨congrArg _ eqn,fresh⟩ valid))
  · left
    rw [checkBytes_encode]
    exact (digest_iff a seed _ _).mpr ⟨eqn,digest⟩

open CheckpointInitialWalk CheckpointInitialResample CheckpointRoundCausal

noncomputable abbrev initialAddress := CheckpointInitialBlock.rawInput a seed v.original.1 p
noncomputable abbrev scanProgram := forward (checkedProgram a seed A)

noncomputable def vanishes (q : World) : ℝ :=
  let c := ch a seed (leafOracle a seed q) v.original.1
  if residual a seed v.original.1 (recovered a seed v) c.α c.βlo c.γ = 0 then 1 else 0

include hit in
theorem resampled (clean : CheckpointBlockMatch.Clean a seed (CheckpointBlockMatch.guardedRun a seed A) p)
    (miss : ¬v.original.1.Extracted (a.relation seed) (asOpening (recovered a seed v))) (padding : ℕ) :
    let x := initialAddress a seed p v
    let cs := profile p x
    ∃ s, (RoK.SelectedCheckpoint.inspect x (scanProgram a seed A) []).run (RoK.PermQuery.answer p) = .found s ∧
      ∃ agree : RoK.Agrees p s.before, ∀ ok : FreshProfile s.before x cs,
        checkBytes a seed (encode (.digest v.original.1.running v.alternate.1.running)) = true ∨
        (𝔼 coins : CheckpointWalkTrial.Coin padding, vanishes a seed v
          (withRates ok ⟨p,agree,rfl⟩ (sample padding coins)).val) ≤ 27/(Params.v1Modulus:ℝ)^2 + 1/2^padding := by
  intro x cs
  have raw := (support a seed p A slack n bits v (uncapped a seed A slack n L p bits v hit)).2.2.2.1
  have accepted := (verified_row a seed p A v.original).mp (CheckpointFixedRow.verified_output a seed p A v.original raw)
  obtain ⟨s,site,agree,_,_,_,stable⟩ := CheckpointInitialBlock.accepted_history a seed p A v.original accepted.1 accepted.2 clean
  refine ⟨s,site,agree,fun ok => ?_⟩
  rcases clean_test a seed A slack n L p bits v hit clean miss with collision | root
  · exact Or.inl collision
  right
  let base : CheckpointInitialResample.Completion s.before x cs := ⟨p,agree,rfl⟩
  let score := fun r : CheckpointInitialUniform.Rates => let c := pack r
                                if residual a seed v.original.1 (recovered a seed v) c.1 c.2.1 c.2.2.1 = 0 then (1:ℝ) else 0
  have measured (r : CheckpointInitialUniform.Rates) : vanishes a seed v (withRates ok base r).val = score r := by
    let q := withRates ok base r
    obtain ⟨same,_,rate⟩ := realized ok base r
    have addr := (stable q.val same).1
    obtain ⟨α,β,γ⟩ := CheckpointInitialBlock.file_challenges a seed v.original.1 q.val
    change CheckpointInitialBlock.rawInput a seed v.original.1 q.val = x at addr
    rw [addr,rate] at α β γ
    change vanishes a seed v q.val = score r
    simp only [vanishes,α,β,γ,score]
  have bias := sample_bias padding score (fun r => by dsimp only [score]; split <;> norm_num)
    (fun r => by dsimp only [score]; split <;> norm_num)
  have bound := (le_abs_self _).trans bias
  change (𝔼 coins : CheckpointWalkTrial.Coin padding, vanishes a seed v (withRates ok base (sample padding coins)).val) ≤ _
  simp_rw [measured]
  change (𝔼 r, score r) ≤ _ at root
  linarith

end ProtogaLattice.Exec.IVC.CheckpointReplayResidual

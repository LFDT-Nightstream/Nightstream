import ProtogaLattice.Proofs.History.Checkpoint.Sampling.SiteLaw
import ProtogaLattice.Proofs.History.Checkpoint.Deployed.DeployedWorld

/-! # Expected output score after repeated proposals at the original prover's selected checkpoint -/

namespace ProtogaLattice.Exec.IVC.CheckpointFixedMass
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockVisit CheckpointFinalBlock
  CheckpointPermutation CheckpointBlockExposure CheckpointBlockWork CheckpointNestedBlock CheckpointPhysicalPair
  CheckpointBlockFamily CheckpointSiteLaw RoK.PermQuery RoK.SelectedCheckpoint Protocols.IVC Finset Fintype
open scoped BigOperators Classical
variable (a : Application) (seed : List UInt8) (A : Producer a seed)
abbrev OpeningReport := File a seed × Opening (2^19)

noncomputable def value (slack n : ℕ) (p : World) (score : Option (OpeningReport a seed) → ℝ) : ℝ :=
  let B := forward (checkedProgram a seed A)
  match B.run (RoK.PermQuery.answer p) with
  | none => score none
  | some original =>
    let x := finalInput a seed original.1 p
    match (inspect x B []).run (RoK.PermQuery.answer p) with
    | .found site =>
      if live : RoK.Agrees p site.before ∧ x ∉ site.before.map Prod.fst ∧ site.before.length < Params.v1Modulus^5 then
        let one := proposal ⟨p,live.1⟩ live.2.1 live.2.2 (report a seed x site.next site.before) slack
        let measure := fun output : Option (World × Row a seed) => score (output.map fun v => recovered a seed p (original,v))
        reject one ^ n * score none + contribution one measure * Retry.calls (reject one) n
      else score none
    | _ => score none

theorem exact_score (slack n : ℕ) (p : World) (score : Option (OpeningReport a seed) → ℝ) :
    (𝔼 bits, score ((CheckpointPairOpening.program a seed A slack n bits).run p)) = value a seed A slack n p score := by
  simp_rw [CheckpointPairOpening.value]
  unfold value CheckpointPhysicalPair.run counted
  dsimp only
  let B := forward (checkedProgram a seed A)
  cases result : B.run (RoK.PermQuery.answer p) with
  | none =>
    simp only [Option.map_none,Fintype.expect_const]
  | some original =>
    let x := finalInput a seed original.1 p
    dsimp only
    cases site : (inspect x B []).run (RoK.PermQuery.answer p) with
    | previous | absent | inverse =>
      simp only [Option.map_none,Fintype.expect_const]
    | found s =>
      dsimp only
      by_cases live : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < Params.v1Modulus^5
      · dsimp only [x] at live
        simp only [dite_eq_left live]
        let read := report a seed x s.next s.before
        let measure := fun out : Option (World × Row a seed) => score (out.map fun v => recovered a seed p (original,v))
        have eq := trial_score (⟨p,live.1⟩ : Completion s.before) live.2.1 live.2.2 read slack measure n
        simpa only [CheckpointPhysicalPair.resume,Option.map_map,Function.comp_def,measure,Option.map_none] using eq
      · dsimp only [x] at live
        simp only [dite_eq_right live,Option.map_none,Fintype.expect_const]

end ProtogaLattice.Exec.IVC.CheckpointFixedMass

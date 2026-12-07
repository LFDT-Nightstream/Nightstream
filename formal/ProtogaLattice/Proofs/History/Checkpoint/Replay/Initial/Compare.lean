import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Residual

/-! # Comparing a rerun at the resampled initial checkpoint with the original candidate -/

namespace ProtogaLattice.Exec.IVC.CheckpointReplayCompare
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision CheckpointBlockChosen CheckpointBlockVisit
  CheckpointPermutation CheckpointBlockWork CheckpointBlockExposure CheckpointFinalBlock CheckpointBlockFamily
  CheckpointNestedBlock CheckpointPairCertificate CheckpointPairProgram CheckpointBlockLeaf CheckpointReplayResidual
  CheckpointPhysicalReport
attribute [local irreducible] Params.nega64ChallengeSet
variable (a : Application) (seed : List UInt8) (v u : Reading a seed)

def compatible : Prop :=
  Matches a seed v.original.1 v.alternate.1 ∧ Matches a seed v.original.1 u.original.1 ∧
    Matches a seed v.original.1 u.alternate.1

noncomputable def kernelBytes (r : Leaf) :=
  encode (.msis (CheckpointKernelCheck.difference (first a seed v) (second a seed v) r))

variable (A : Producer a seed) (slack n L : ℕ)
  (p q : World) (left right : Retry.Tape (Coin slack) n)
  (hv : (attemptPair a seed A slack n L left).run p = some v)
  (hu : (attemptPair a seed A slack n L right).run q = some u)

include hv hu in
theorem changing (same : compatible a seed v u) :
    CheckpointReplayResidual.recovered a seed u = CheckpointReplayResidual.recovered a seed v ∨
      checkBytes a seed (kernelBytes a seed v (first a seed u)) = true ∨
      checkBytes a seed (kernelBytes a seed v (second a seed u)) = true := by
  obtain ⟨bl,br,distinct,_⟩ := support a seed p A slack n left v (uncapped a seed A slack n L p left v hv)
  obtain ⟨bx,by',ne,_⟩ := support a seed q A slack n right u (uncapped a seed A slack n L q right u hu)
  rcases CheckpointPairComparison.bounded_pairs a seed _ _ _ _ _ bl (transport a seed same.1 br)
    (transport a seed same.2.1 bx) (transport a seed same.2.2 by') distinct ne with eqn | one | two
  · exact Or.inl eqn
  · exact Or.inr (Or.inl ((checkBytes_encode ..).trans one))
  · exact Or.inr (Or.inr ((checkBytes_encode ..).trans two))

open CheckpointInitialBlock CheckpointPairValidity CheckpointInitialUniform CheckpointRealInitial CheckpointRoundCausal
open scoped Classical BigOperators
open Finset Fintype

theorem same_residual (q : World) (st : fileStatement a seed v.original.1 = fileStatement a seed u.original.1)
    (eqn : CheckpointReplayResidual.recovered a seed u = CheckpointReplayResidual.recovered a seed v) :
    vanishes a seed u q = vanishes a seed v q := by
  have r : v.original.1.running = u.original.1.running := congrArg (fun s => s.acc) st
  have state : v.original.1.fresh.2 = u.original.1.fresh.2 := congrArg (fun s => s.state) st
  let z := CheckpointReplayResidual.recovered a seed v
  have sameAddr : rawInput a seed v.original.1 q = rawInput a seed u.original.1 q :=
    congrArg (fun st => ((RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf (tag a seed))
      ((laneStatementTranscript (a.lane seed).xof.digest st).map Duplex.opOf)).run q).1.block) st
  obtain ⟨α,β,γ⟩ := CheckpointInitialBlock.file_challenges a seed v.original.1 q
  obtain ⟨α',β',γ'⟩ := CheckpointInitialBlock.file_challenges a seed u.original.1 q
  rw [sameAddr] at α β γ
  have ccs : freshCCS a seed v.original.1 z = freshCCS a seed u.original.1 z := by
    funext i; simp only [freshCCS,state]
  have acc : running a seed v.original.1 z = running a seed u.original.1 z := by
    funext i; simp only [running,r]
  simp only [vanishes,eqn,CheckpointRealInitial.residual,← show z = CheckpointReplayResidual.recovered a seed v from rfl,
    ccs,acc,α,β,γ,α',β',γ']

noncomputable def compareReport := [kernelBytes a seed v (first a seed u),kernelBytes a seed v (second a seed u)].find? (checkBytes a seed)

end ProtogaLattice.Exec.IVC.CheckpointReplayCompare

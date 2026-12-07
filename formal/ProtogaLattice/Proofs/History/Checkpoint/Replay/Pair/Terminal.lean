import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Agreement
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Block
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Poly

/-! # Terminal reading discrepancies on the interpolated opening of a capped pair -/

namespace ProtogaLattice.Exec.IVC.CheckpointTerminalPair
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockVisit CheckpointPermutation
  CheckpointBlockWork CheckpointBlockExposure CheckpointFinalBlock CheckpointNestedBlock CheckpointPairCertificate
  CheckpointPairProgram CheckpointBlockLeaf CheckpointReplayResidual CheckpointPhysicalReport CheckpointBlockMatch
  CheckpointReplayMatch CheckpointRoundCausal CheckpointJointSum CheckpointEndRead CheckpointLambdaPoly
  CheckpointLambdaUniform CheckpointValueMix RoK.SelectedCheckpoint

variable (a : Application) (seed : List UInt8) (p q : World) (v u : Reading a seed)

noncomputable abbrev comparison :=
  reference a seed (leafOracle a seed p) v.original.1 (CheckpointReplayResidual.recovered a seed v)

def WrongRow : Prop :=
  let w := CheckpointReplayResidual.recovered a seed v
  ∃ (b : Bool) (i : Fin 2), witnessRow a seed (leafOracle a seed p) v.original.1 (if b then w.2 else w.1) b i ≠ 0

open scoped Classical in
noncomputable def root (y : Block) : Bool :=
  let c := comparison a seed p v
  decide (c.advertised ≠ c.recovered ∧ mix a seed (triples y) c.advertised = mix a seed (triples y) c.recovered)

theorem alternatives (A : Producer a seed) (slack n L : ℕ) (tape : Retry.Tape (Coin slack) n)
    (hv : (attemptPair a seed A slack n L tape).run p = some v)
    (bad : ReadingMismatch a seed (leafOracle a seed p) v.original.1 (CheckpointReplayResidual.recovered a seed v)) :
    WrongRow a seed p v ∨ root a seed p v (p (CheckpointLambdaBlock.rawInput a seed v.original.1 p)) = true := by
  classical
  let H := leafOracle a seed p
  let w := CheckpointReplayResidual.recovered a seed v
  let f := v.original.1
  by_cases wrong : WrongRow a seed p v
  · exact Or.inl wrong
  right
  have rows (b : Bool) : witnessRow a seed H f (if b then w.2 else w.1) b = 0 := by
    funext i
    exact Classical.byContradiction (fun no => wrong ⟨b,i,no⟩)
  have diff : ∃ b, claim a seed f b ≠ actual a seed H f w b := by
    rcases bad with ⟨i,ne⟩ | ne
    · exact ⟨true,fun same => ne (congrFun same i.castSucc)⟩
    · exact ⟨false,fun same => ne (congrFun same (Fin.last 5))⟩
  have raw := (support a seed p A slack n tape v (uncapped a seed A slack n L p tape v hv)).2.2.2.1
  have checked := verified_check a seed p A v.original (CheckpointFixedRow.verified_output a seed p A _ raw)
  have eqn := checked_mix a seed H v.original w checked rows
  apply decide_eq_true
  refine ⟨reference_ne a seed H f w diff,?_⟩
  rw [←CheckpointLambdaBlock.file_challenge]
  unfold comparison reference CheckpointLambdaPoly.select
  split
  · exact eqn true
  · exact eqn false

theorem transfer (A : Producer a seed) (slack n L : ℕ) (left right : Retry.Tape (Coin slack) n)
    (hv : (attemptPair a seed A slack n L left).run p = some v)
    (hu : (attemptPair a seed A slack n L right).run q = some u)
    (cleanP : Clean a seed (guardedRun a seed A) p) (cleanQ : Clean a seed (guardedRun a seed A) q)
    (s : Site Block (Option (Row a seed)))
    (site : (inspect (CheckpointLambdaBlock.rawInput a seed v.original.1 p) (scanProgram a seed A) []).run
      (RoK.PermQuery.answer p) = .found s) (agree : RoK.Agrees q s.before)
    (same : CheckpointLambdaBlock.rawInput a seed v.original.1 p = CheckpointLambdaBlock.rawInput a seed u.original.1 q) :
    comparison a seed p v = comparison a seed q u ∨
      ∃ b, report a seed v u = some b ∧ checkBytes a seed b = true := by
  have rawP := (support a seed p A slack n left v (uncapped a seed A slack n L p left v hv)).2.2.2.1
  have rawQ := (support a seed q A slack n right u (uncapped a seed A slack n L q right u hu)).2.2.2.1
  obtain ⟨_,fresh,running,beta,rho,st⟩ := CheckpointLambdaBlock.matching a seed A p q _ _ s
    (CheckpointFixedRow.verified_output a seed p A _ rawP) (CheckpointFixedRow.verified_output a seed q A _ rawQ)
    cleanP cleanQ site agree same
  rcases CheckpointPairAgreement.shared a seed p q v u A slack n L left right hv hu cleanP cleanQ st with ⟨st,ws⟩ | win
  case inr => exact Or.inr win
  left
  have run : v.original.1.running = u.original.1.running := congrArg (fun z => z.acc) st
  simp only [comparison,reference,claim,actual,readings,fresh,running,run,beta,rho,ws]

end ProtogaLattice.Exec.IVC.CheckpointTerminalPair

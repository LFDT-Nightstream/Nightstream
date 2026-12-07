import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Pair
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Block

/-! # Correct terminal readings or a binding failure on a filtered stacking retry -/

namespace ProtogaLattice.Exec.IVC.CheckpointLambdaEvidence
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation CheckpointBlockChosen CheckpointFinalBlock
  CheckpointBlockExposure CheckpointBlockMatch CheckpointBlockLeaf CheckpointNestedBlock CheckpointEightProgram
  CheckpointLambdaPoly CheckpointSupport RoK.SelectedCheckpoint OracleComp OracleSpec
open CheckpointLambdaBlock (rawInput)
variable (a : Application) (seed : List UInt8)

theorem rooted (A : Producer a seed) (slack n m k : ℕ)
    (i : Retry.Tape (Coin slack) n) (o : Retry.Tape (Coin slack) m) (s : Retry.Tape (Coin slack) k)
    (p : World) (out : Eight a seed) (hit : CheckpointEightProgram.run a seed A slack n m k i o s p = some out) :
    evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some out.1.1.1 ∧ ¬escape a seed A p := by
  have child := CheckpointLambdaPair.original_child a seed A slack n m k i o s p out hit
  have facts := CheckpointFourExperiment.original_evidence a seed A slack n m i o p
    out.1.1.1 out.1.1.2.2 out.1.2.2.1 out.1.2.2.2.2 out.1.1.2.1 out.1.2.1 out.1.2.2.2.1 child
  exact ⟨facts.2.2.1 0,facts.1⟩

def ReadingsOrBreak (p q : World) (l r : Eight a seed) : Prop :=
  CheckpointLambdaPair.Break a seed (fun b : Bool => if b then q else p) (fun b : Bool => if b then r else l) ∨
    ∀ b, claim a seed l.1.1.1.1 b =
      actual a seed (leafOracle a seed p) l.1.1.1.1 (CheckpointLambdaPair.opening a seed p l) b

theorem filtered_rows (A : Producer a seed) (slack n m k : ℕ)
    (inner : Retry.Tape (Coin slack) n) (middle : Retry.Tape (Coin slack) m) (outer : Retry.Tape (Coin slack) k)
    (p q : World) (l r : Eight a seed)
    (first : CheckpointEightProgram.run a seed A slack n m k inner middle outer p = some l)
    (second : CheckpointEightProgram.run a seed A slack n m k inner middle outer q = some r)
    (s : Site Block (Option (Submission a seed)))
    (site : (inspect (rawInput a seed l.1.1.1.1 p) (forward (guardedRun a seed A)) []).run (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before)
    (same : rawInput a seed l.1.1.1.1 p = rawInput a seed r.1.1.1.1 q)
    (filter : let cmp := CheckpointLambdaPair.comparison a seed q r
      cmp.advertised = cmp.recovered ∨ MvPolynomial.eval (CheckpointLambdaUniform.triples (p (rawInput a seed l.1.1.1.1 p)))
        (cmp.polynomial a seed) ≠ 0) : ReadingsOrBreak a seed p q l r := by
  classical
  by_cases wrong : CheckpointLambdaPair.wrong a seed p l
  · obtain ⟨one,cleanP⟩ := rooted a seed A slack n m k inner middle outer p l first
    obtain ⟨two,cleanQ⟩ := rooted a seed A slack n m k inner middle outer q r second
    obtain ⟨ops,_,_,beta,rho,_⟩ := CheckpointLambdaBlock.matching a seed A p q _ _ s one two cleanP cleanQ site agree same
    have key : CheckpointValueAddress.addr a seed l.1.1.1.1 = CheckpointValueAddress.addr a seed r.1.1.1.1 := by
      rw [CheckpointLambdaBlock.at_address,CheckpointLambdaBlock.at_address,ops]
    let P := fun b : Bool => if b then q else p
    let rows := fun b : Bool => if b then r else l
    have hit (b : Bool) : CheckpointEightProgram.run a seed A slack n m k inner middle outer (P b) = some (rows b) := by
      cases b
      · exact first
      · exact second
    rcases CheckpointLambdaPair.detect a seed P rows A slack n m k (fun _ => inner) (fun _ => middle) (fun _ => outer)
      hit key beta rho wrong with br | ⟨ne,_,_,zero⟩
    · exact Or.inl br
    · rcases filter with eq | nz
      · exact (ne eq).elim
      · exact (nz ((congrArg (fun x => MvPolynomial.eval x _) (CheckpointLambdaBlock.file_challenge a seed l.1.1.1.1 p)).symm.trans zero)).elim
  · exact Or.inr (fun b => by_contra fun ne => wrong ⟨b,ne⟩)

end ProtogaLattice.Exec.IVC.CheckpointLambdaEvidence

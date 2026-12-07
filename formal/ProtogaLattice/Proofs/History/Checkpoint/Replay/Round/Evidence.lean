import ProtogaLattice.Proofs.History.Checkpoint.Replay.Deployed.Round
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Round.Block

/-! # A common recovered sum from the successful round-by-round inspections -/

namespace ProtogaLattice.Exec.IVC.CheckpointRoundEvidence
open CheckpointRealRound CheckpointTrueRound
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation CheckpointFinalBlock CheckpointBlockLeaf CheckpointRoundCausal
  CheckpointBlockChosen CheckpointNestedBlock CheckpointLambdaProgram CheckpointSupport CheckpointBlockMatch CheckpointBlockExposure
  OracleComp OracleSpec RoK.SelectedCheckpoint
open CheckpointRoundBlock (rawInput)
variable (a : Application) (seed : List UInt8)

theorem rooted (A : Producer a seed) (slack n m k u : ℕ) (inner : Retry.Tape (Coin slack) n)
    (middle : Retry.Tape (Coin slack) m) (sigma : Retry.Tape (Coin slack) k)
    (lambda : Retry.Tape (CheckpointLambdaTrial.Coin slack) u) (p : World) (out : Sixteen a seed)
    (hit : CheckpointLambdaProgram.run a seed A slack n m k u inner middle sigma lambda p = some out) :
    evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some out.1.1.1.1 ∧
      ¬escape a seed A p :=
  CheckpointLambdaEvidence.rooted a seed A slack n m k inner middle sigma p out.1
    (child_run a seed A slack n m k u inner middle sigma lambda p out hit)

theorem filtered_round (A : Producer a seed) (slack n m k u : ℕ)
    (inner : Retry.Tape (Coin slack) n) (middle : Retry.Tape (Coin slack) m)
    (sigma : Retry.Tape (Coin slack) k) (lambda : Retry.Tape (CheckpointLambdaTrial.Coin slack) u)
    (p q : World) (l r : Sixteen a seed)
    (left : CheckpointLambdaProgram.run a seed A slack n m k u inner middle sigma lambda p = some l)
    (right : CheckpointLambdaProgram.run a seed A slack n m k u inner middle sigma lambda q = some r)
    (j : Fin 25) (s : Site Block (Option (Submission a seed)))
    (site : (inspect (rawInput a seed j l.1.1.1.1.1 p) (forward (guardedRun a seed A)) []).run (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before)
    (same : rawInput a seed j l.1.1.1.1.1 p = rawInput a seed j r.1.1.1.1.1 q)
    (safe : let d := alternate a seed j q r
      d = 0 ∨ d.eval (CheckpointRoundBlock.decode (p (rawInput a seed j l.1.1.1.1.1 p))) ≠ 0) :
    CheckpointLambdaPair.Break a seed (fun b : Bool => if b then q else p) (fun b : Bool => (if b then r else l).1) ∨
      ¬Crosses a seed (leafOracle a seed p) l.1.1.1.1.1 (CheckpointLambdaPair.opening a seed p l.1) j := by
  obtain ⟨one,cleanP⟩ := rooted a seed A slack n m k u inner middle sigma lambda p l left
  obtain ⟨two,cleanQ⟩ := rooted a seed A slack n m k u inner middle sigma lambda q r right
  obtain ⟨ops,alpha,beta,gamma,prior,_⟩ := CheckpointRoundBlock.matching a seed j A p q _ _ s one two cleanP cleanQ site agree same
  have key : CheckpointRound.addr a seed l.1.1.1.1.1 j = CheckpointRound.addr a seed r.1.1.1.1.1 j := by
    rw [CheckpointRoundBlock.at_address,CheckpointRoundBlock.at_address,ops]
  let P := fun b : Bool => if b then q else p
  let outs := fun b : Bool => if b then r else l
  have hit (b : Bool) : CheckpointLambdaProgram.run a seed A slack n m k u inner middle sigma lambda (P b) = some (outs b) := by
    cases b
    · exact left
    · exact right
  rcases transfer a seed A P outs slack n m k u (fun _ => inner) (fun _ => middle) (fun _ => sigma) (fun _ => lambda)
    hit j key ⟨alpha,beta,gamma,prior⟩ with br | ⟨eq,_⟩
  · exact Or.inl br
  right
  intro crossing
  change alternate a seed j p l = alternate a seed j q r at eq
  change alternate a seed j p l ≠ 0 ∧ (alternate a seed j p l).eval ((ch a seed (leafOracle a seed p) l.1.1.1.1.1).ρ j) = 0 at crossing
  rw [eq,CheckpointRoundBlock.file_challenge] at crossing
  rcases safe with zero | nonzero
  · exact crossing.1 zero
  · exact nonzero crossing.2
theorem all_checked (A : Producer a seed) (slack n m k u : ℕ)
    (inner : Retry.Tape (Coin slack) n) (middle : Retry.Tape (Coin slack) m)
    (sigma : Retry.Tape (Coin slack) k) (lambda : Retry.Tape (CheckpointLambdaTrial.Coin slack) u)
    (p : World) (root : Sixteen a seed) (qs : Fin 25 → World) (alts : Fin 25 → Sixteen a seed)
    (left : CheckpointLambdaProgram.run a seed A slack n m k u inner middle sigma lambda p = some root)
    (right : ∀ j, CheckpointLambdaProgram.run a seed A slack n m k u inner middle sigma lambda (qs j) = some (alts j))
    (s : Fin 25 → Site Block (Option (Submission a seed)))
    (site : ∀ j, (inspect (rawInput a seed j root.1.1.1.1.1 p) (forward (guardedRun a seed A)) []).run
      (RoK.PermQuery.answer p) = .found (s j))
    (agree : ∀ j, RoK.Agrees (qs j) (s j).before)
    (same : ∀ j, rawInput a seed j root.1.1.1.1.1 p = rawInput a seed j (alts j).1.1.1.1.1 (qs j))
    (safe : ∀ j, let d := alternate a seed j (qs j) (alts j)
      d = 0 ∨ d.eval (CheckpointRoundBlock.decode (p (rawInput a seed j root.1.1.1.1.1 p))) ≠ 0) :
    let f := root.1.1.1.1.1
    let H := leafOracle a seed p
    let w := CheckpointLambdaPair.opening a seed p root.1
    let Q := recoveredTarget a seed H f w
    CheckpointLambdaPair.Break a seed (fun b : Bool => if b then root.2.1 else p)
        (fun b : Bool => if b then root.2.2 else root.1) ∨
      (∃ j : Fin 25, CheckpointLambdaPair.Break a seed (fun b : Bool => if b then qs j else p)
        (fun b : Bool => (if b then alts j else root).1)) ∨
      (start a seed H f = RoK.cubeSum Q ∧
        RoK.reducedClaim (start a seed H f) (CheckpointRoundCausal.polynomial a seed H f) (ch a seed H f).ρ =
          MvPolynomial.eval (ch a seed H f).ρ Q) := by
  intro f H w Q
  rcases for_original a seed A slack n m k u inner middle sigma lambda p root left with br | ⟨terminal,crossing⟩
  · exact Or.inl br
  right
  by_cases correct : start a seed H f = RoK.cubeSum Q
  · exact Or.inr ⟨correct,terminal⟩
  obtain ⟨j,invalid⟩ := crossing correct
  exact Or.inl ⟨j,(filtered_round a seed A slack n m k u inner middle sigma lambda p (qs j) root (alts j) left
    (right j) j (s j) (site j) (agree j) (same j) (safe j)).resolve_right (fun no => no invalid)⟩

end ProtogaLattice.Exec.IVC.CheckpointRoundEvidence

import ProtogaLattice.Proofs.History.Checkpoint.Replay.Eight.Program
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Poly

/-! # Detecting incorrect terminal readings from two successful eight-leaf runs -/

namespace ProtogaLattice.Exec.IVC.CheckpointLambdaPair
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryCheckpointBytes
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockLeaf CheckpointRoundCausal
  CheckpointPredecessor CheckpointJointSum CheckpointKernelCheck CheckpointValueMix
  HistoryAddressResume CheckpointSupport Math Protocols OracleComp OracleSpec CheckpointBlockChosen
  CheckpointEndRead CheckpointTrueRound HistoryJointOracle CheckpointValueAddress
  CheckpointBlockExposure CheckpointAlphaBlock CheckpointNestedBlock CheckpointEightProgram
  CheckpointLambdaPoly RoK.SelectedCheckpoint RoK.PermQuery CheckpointBlockWork CheckpointFourExperiment
attribute [local instance] Circuit.fact_nonSquare_v1

variable (a : Application) (seed : List UInt8)

theorem original_child (A : Producer a seed) (slack n m k : ℕ)
    (inner : Retry.Tape (Coin slack) n) (middle : Retry.Tape (Coin slack) m)
    (tape : Retry.Tape (Coin slack) k) (p : World) (out : Eight a seed)
    (hit : CheckpointEightProgram.run a seed A slack n m k inner middle tape p = some out) :
    CheckpointFourExperiment.run a seed A slack n m inner middle p = some out.1 := by
  classical
  obtain ⟨l,w,r⟩ := out
  unfold CheckpointEightProgram.run at hit
  dsimp only at hit
  cases orig : (forward (checkedProgram a seed A)).run (RoK.PermQuery.answer p) with
  | none => simp [orig] at hit
  | some row =>
    simp only [orig] at hit
    by_cases esc : escape a seed A p
    · simp [esc] at hit
    simp only [ite_eq_right esc] at hit
    let x := CheckpointSigmaBlock.rawInput a seed row.1 p
    cases site : (inspect x (forward (checkedProgram a seed A)) []).run (RoK.PermQuery.answer p) with
    | found s =>
      simp only [← show x = CheckpointSigmaBlock.rawInput a seed row.1 p from rfl,site] at hit
      split at hit
      next live =>
        exact (outer_result a seed ⟨p,live.1⟩ live.2.1 live.2.2 _ slack k tape l w r hit).1.1
      next => contradiction
    | previous | inverse | absent =>
      simp only [← show x = CheckpointSigmaBlock.rawInput a seed row.1 p from rfl,site] at hit; contradiction

abbrev Index := Bool × Bool × Fin 4
noncomputable def worlds (p : World) (out : Eight a seed) (side : Bool) : Fin 4 → World :=
  let q := if side then out.2.1.trans exchange.symm else p
  let t := if side then out.2.2 else out.1
  ![q,t.1.2.1,t.2.1.trans exchange.symm,t.2.2.2.1]
def records (out : Eight a seed) (side : Bool) : Fin 4 → Row a seed :=
  let t := if side then out.2.2 else out.1
  ![t.1.1,t.1.2.2,t.2.2.1,t.2.2.2.2]

variable (p : Bool → World) (t : Bool → Eight a seed)
local notation "H" => fun b => leafOracle a seed (p b)
local notation "f" => fun b => Prod.fst (Prod.fst (Prod.fst (Prod.fst (t b))))
local notation "S" => fun (i : Index) => records a seed (t (Prod.fst i)) (Prod.fst (Prod.snd i)) (Prod.snd (Prod.snd i))
local notation "O" => fun (i : Index) => leafOracle a seed (worlds a seed (p (Prod.fst i)) (t (Prod.fst i)) (Prod.fst (Prod.snd i)) (Prod.snd (Prod.snd i)))
local notation "L" => fun (i : Index) => CheckpointLeaf.read a seed (O i) (S i)
local notation "UV" => fun b => candidate (L (b,false,0)) (L (b,false,1))
local notation "C₀" => fun b => ch a seed (H b) (f b)

noncomputable def opening (q : World) (out : Eight a seed) :=
  candidate (CheckpointLeaf.read a seed (leafOracle a seed q) out.1.1.1)
    (CheckpointLeaf.read a seed (leafOracle a seed out.1.1.2.1) out.1.1.2.2)

noncomputable def comparison (q : World) (out : Eight a seed) :=
  CheckpointLambdaPoly.reference a seed (leafOracle a seed q) out.1.1.1.1 (opening a seed q out)

def wrong (q : World) (out : Eight a seed) : Prop :=
  ∃ b, claim a seed out.1.1.1.1 b ≠ actual a seed (leafOracle a seed q) out.1.1.1.1 (opening a seed q out) b

def Break : Prop :=
  (∃ i j : Index, CheckpointTerminalRows.DigestCollision a seed (S i).1 (S j).1) ∨
    ∃ i j k : Index, kernel a seed (difference (L i) (L j) (L k)) = true

theorem shared_at_gamma (A : Producer a seed) (slack n m k : ℕ)
    (inner : Bool → Retry.Tape (Coin slack) n) (middle : Bool → Retry.Tape (Coin slack) m)
    (tape : Bool → Retry.Tape (Coin slack) k)
    (hit : ∀ b, CheckpointEightProgram.run a seed A slack n m k (inner b) (middle b) (tape b) (p b) = some (t b))
    (key : HistoryReplayGammaLimit.address a seed (f false) = HistoryReplayGammaLimit.address a seed (f true)) :
    Break a seed p t ∨ (opening a seed (p false) (t false) = opening a seed (p true) (t true) ∧
      fileStatement a seed (f false) = fileStatement a seed (f true) ∧
      evalWithAnswerFn (HistoryAddressResume.answer (H false)) (check a seed (S (false,false,0))) = true) := by
  classical
  by_cases br : Break a seed p t
  · exact Or.inl br
  right
  have child b := original_child a seed A slack n m k (inner b) (middle b) (tape b) (p b) (t b) (hit b)
  have ok b := CheckpointFourExperiment.original_evidence a seed A slack n m (inner b) (middle b) (p b)
    (t b).1.1.1 (t b).1.1.2.2 (t b).1.2.2.1 (t b).1.2.2.2.2 (t b).1.1.2.1 (t b).1.2.1 (t b).1.2.2.2.1 (child b)
  let pair : Fin 4 → Index := ![(false,false,0),(false,false,1),(true,false,0),(true,false,1)]
  have checked (b : Bool) (i : Fin 4) := verified_check a seed (worlds a seed (p b) (t b) false i)
    A (S (b,false,i)) ((ok b).2.2.1 i)
  have gamma (b : Bool) (i : Fin 4) :
      HistoryReplayGammaLimit.address a seed (S (b,false,i)).1 = HistoryReplayGammaLimit.address a seed (f false) := by
    have sig := (ok b).2.2.2.1 i
    have vk := (CheckpointRingCausal.compatible a seed .sigma _ _ sig).1
    have gram := (CheckpointRound.compatible a seed _ _ 24 (compatible a seed _ _ vk).1).1
    exact gram.trans (by cases b <;> first | rfl | exact key.symm)
  have checkedPair (j : Fin 4) : evalWithAnswerFn (HistoryAddressResume.answer (O (pair j))) (check a seed (S (pair j))) = true := by
    fin_cases j
    · exact checked false 0
    · exact checked false 1
    · exact checked true 0
    · exact checked true 1
  have gammaPair (j : Fin 4) : HistoryReplayGammaLimit.address a seed (S (pair j)).1 = HistoryReplayGammaLimit.address a seed (S (pair 0)).1 := by
    fin_cases j
    · rfl
    · exact gamma false 1
    · exact gamma true 0
    · exact gamma true 1
  have cmpRows := CheckpointPairComparison.checked_at_gamma a seed (fun j => O (pair j)) (fun j => S (pair j))
    checkedPair gammaPair
    (ok false).2.2.2.2 (ok true).2.2.2.2
  have eqW : UV true = UV false := by
    rcases cmpRows with ⟨i,col⟩ | eq | k₀ | k₁
    · exact (br (Or.inl ⟨pair 0,pair i,col⟩)).elim
    · exact eq
    · exact (br (Or.inr ⟨pair 0,pair 1,pair 2,k₀⟩)).elim
    · exact (br (Or.inr ⟨pair 0,pair 1,pair 3,k₁⟩)).elim
  have inputs := CheckpointGammaFork.same_inputs a seed (f false) (f true) key
    (CheckpointTreeRows.depth a seed _ _ (checked false 0)) (CheckpointTreeRows.depth a seed _ _ (checked true 0))
  have run : (f false).running = (f true).running := by
    by_contra ne
    exact br (Or.inl ⟨(false,false,0),(true,false,0),ne,inputs.2.2⟩)
  refine ⟨eqW.symm,?_,checked false 0⟩
  simp only [fileStatement,inputs.1,inputs.2.1,run]

theorem detect (A : Producer a seed) (slack n m k : ℕ)
    (inner : Bool → Retry.Tape (Coin slack) n) (middle : Bool → Retry.Tape (Coin slack) m)
    (tape : Bool → Retry.Tape (Coin slack) k)
    (hit : ∀ b, CheckpointEightProgram.run a seed A slack n m k (inner b) (middle b) (tape b) (p b) = some (t b))
    (key : addr a seed (f false) = addr a seed (f true))
    (beta : (C₀ false).βlo = (C₀ true).βlo) (rho : (C₀ false).ρ = (C₀ true).ρ)
    (wrongRead : wrong a seed (p false) (t false)) :
    let cmp := comparison a seed (p true) (t true)
    let poly := cmp.polynomial a seed
    Break a seed p t ∨ cmp.advertised ≠ cmp.recovered ∧ poly ≠ 0 ∧ poly.totalDegree ≤ 3 ∧ MvPolynomial.eval (C₀ false).lam poly = 0 := by
  classical
  intro cmp poly
  by_cases br : Break a seed p t
  · exact Or.inl br
  right
  change ∃ b, claim a seed (f false) b ≠ actual a seed (H false) (f false) (UV false) b at wrongRead
  have gate := (CheckpointRound.compatible a seed _ _ 24 (compatible a seed _ _ key).1).1
  obtain ⟨eqW,st,checked⟩ := (shared_at_gamma a seed p t A slack n m k inner middle tape hit gate).resolve_left br
  have run : (f false).running = (f true).running := congrArg (fun s => s.acc) st
  change UV false = UV true at eqW
  have val := compatible a seed _ _ key
  have equalClaim (b : Bool) : claim a seed (f false) b = claim a seed (f true) b := by
    cases b
    · exact val.2.2
    · exact val.2.1
  have equalActual (b : Bool) : actual a seed (H false) (f false) (UV false) b =
      actual a seed (H true) (f true) (UV true) b := by
    simp only [actual,readings,← eqW,run,beta,rho]
  have altWrong : ∃ b, claim a seed (f true) b ≠ actual a seed (H true) (f true) (UV true) b := by
    obtain ⟨b,ne⟩ := wrongRead
    exact ⟨b,fun eq => ne ((equalClaim b).trans (eq.trans (equalActual b).symm))⟩
  have ne := reference_ne a seed _ _ _ altWrong
  refine ⟨ne,polynomial_ne a seed _ _ ne,degree a seed _ _,?_⟩
  have good := CheckpointEightProgram.original_rows a seed A slack n m k (inner false) (middle false) (tape false) (p false) (t false) (hit false)
  rcases good with (⟨i,j,col⟩ | ⟨i,j,k,ks⟩) | ⟨rows,_,_⟩
  · exact (br (Or.inl ⟨(false,i),(false,j),col⟩)).elim
  · exact (br (Or.inr ⟨(false,i),(false,j),(false,k),ks⟩)).elim
  · have valid := checked_mix a seed (H false) (S (false,false,0)) (UV false) checked
      (fun b => (rows b).1)
    change MvPolynomial.eval (C₀ false).lam (CheckpointLambdaPoly.polynomial a seed cmp.advertised cmp.recovered) = 0
    rw [CheckpointLambdaPoly.eval_eq]
    apply sub_eq_zero.mpr
    have sides (b : Bool) := (congrArg (mix a seed (C₀ false).lam) (equalClaim b)).symm.trans
      ((valid b).trans (congrArg (mix a seed (C₀ false).lam) (equalActual b)))
    change mix a seed _ (CheckpointLambdaPoly.reference a seed (H true) (f true) (UV true)).advertised =
      mix a seed _ (CheckpointLambdaPoly.reference a seed (H true) (f true) (UV true)).recovered
    unfold CheckpointLambdaPoly.reference CheckpointLambdaPoly.select
    split
    · exact sides true
    · exact sides false

end ProtogaLattice.Exec.IVC.CheckpointLambdaPair

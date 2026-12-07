import ProtogaLattice.Proofs.History.Checkpoint.Replay.Lambda.Program
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Branches.TrueRound
/-! # A false lane sum must cross the recovered polynomial at a checked round -/

namespace ProtogaLattice.Exec.IVC.CheckpointRealRound
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryCheckpointBytes
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockLeaf CheckpointRoundCausal
  CheckpointPredecessor CheckpointJointSum CheckpointKernelCheck HistoryAddressResume CheckpointSupport Math Protocols
  OracleComp OracleSpec CheckpointBlockChosen CheckpointEndRead CheckpointTrueRound HistoryJointOracle
  CheckpointBlockExposure CheckpointAlphaBlock CheckpointNestedBlock CheckpointEightProgram
  CheckpointLambdaPoly CheckpointLambdaProgram RoK.SelectedCheckpoint RoK.PermQuery CheckpointBlockWork CheckpointFourExperiment
open RoK
open CheckpointGamma (E)
attribute [local instance] Circuit.fact_nonSquare_v1
variable (a : Application) (seed : List UInt8)
noncomputable def recoveredTarget (H : Oracle) (f : File a seed) (uv : Witness × Witness) :=
  target a seed (lane a seed f uv.1 uv.2) H f

noncomputable def discrepancy (H : Oracle) (f : File a seed) (uv : Witness × Witness) (j : Fin 25) :=
  CheckpointRoundCausal.polynomial a seed H f j - (honest (recoveredTarget a seed H f uv)).msgs (ch a seed H f).ρ j

theorem round_degree (H : Oracle) (f : File a seed) (uv : Witness × Witness) (j : Fin 25) :
    (discrepancy a seed H f uv j).natDegree ≤ 8 := by
  have t := sumcheck_complete (Q := recoveredTarget a seed H f uv) (lane_degree a seed f uv.1 uv.2 _ _ _) (ch a seed H f).ρ
  exact (Polynomial.natDegree_sub_le ..).trans (max_le ((checks a seed H f j).1) ((t.1 j).1))

theorem checked_terminal (H : Oracle) (r : Submission a seed) (uv : Witness × Witness)
    (ok : evalWithAnswerFn (HistoryAddressResume.answer H) (check a seed r) = true)
    (values : ∀ b, claim a seed r.1 b = actual a seed H r.1 uv b) :
    let c := ch a seed H r.1
    reducedClaim (start a seed H r.1) (CheckpointRoundCausal.polynomial a seed H r.1) c.ρ =
      MvPolynomial.eval c.ρ (recoveredTarget a seed H r.1 uv) := by
  intro c
  let f := r.1
  let X := a.lane seed
  let L := toRqLin (laneToLinC X.idx X.bits f.running)
  have fresh : (fun i : Fin 5 => f.proof.v1 i.castSucc) = (fun i : Fin 5 => readings a seed H f 1 uv.2 i.castSucc) :=
    funext fun i => congrFun (values true) i.castSucc
  have running := congrFun (values false) (Fin.last 5)
  have valid := (decision_iff a seed f r.2 _).2 ((checked_row a seed H r).1 ok)
  simp only [decision,laneHolds,Bool.and_eq_true,decide_eq_true_eq] at valid
  have finalCheck := valid.1.2.1.1
  change roundClaim f.proof.msgs c.ρ (start a seed H f) 25 le_rfl = laneFinalVC 2 X.dk.cs f.fresh.2 c.α c.γ c.ρ _ _ at finalCheck
  change f.proof.v0 (Fin.last 5) = readings a seed H f (RqC.toRq f.running.u) uv.1 (Fin.last 5) at running
  rw [laneFinalVC_eq,fresh,running] at finalCheck
  have ev := eval_laneQ (negaCoeffRep Params.v1Modulus 64) (negaCtTwist E 64) X.idx Fq2.basis (negaRingTwist Params.v1Modulus 64)
    (binEquiv 19) (X.lay.span.toLayout Params.v1Modulus) (by decide : 64 ≤ 64) 2 X.dk.cs.toSpec X.dk.cs.pubSet
    (X.dk.cs.pubVals f.fresh.2) L c.α c.βlo c.γ c.ρ uv.1 uv.2
  exact (reducedClaim_roundPolys f.proof.msgs c.ρ (start a seed H f)).trans (finalCheck.trans ev)

def Crosses (H : Oracle) (f : File a seed) (uv : Witness × Witness) (j : Fin 25) : Prop :=
  let d := discrepancy a seed H f uv j
  d ≠ 0 ∧ d.eval ((ch a seed H f).ρ j) = 0

theorem at_round (H : Oracle) (r : Submission a seed) (uv : Witness × Witness)
    (ok : evalWithAnswerFn (HistoryAddressResume.answer H) (check a seed r) = true)
    (values : ∀ b, claim a seed r.1 b = actual a seed H r.1 uv b)
    (wrong : start a seed H r.1 ≠ cubeSum (recoveredTarget a seed H r.1 uv)) :
    ∃ j, Crosses a seed H r.1 uv j := by
  let Q := recoveredTarget a seed H r.1 uv
  have truth := sumcheck_complete (Q := Q) (lane_degree a seed r.1 uv.1 uv.2 _ _ _) (ch a seed H r.1).ρ
  have last := checked_terminal a seed H r uv ok values
  obtain ⟨j,ne,eq⟩ := crossing (checks a seed H r.1) truth.1 wrong (last.trans truth.2.symm)
  exact ⟨j,sub_ne_zero.mpr ne,by simpa only [discrepancy,Polynomial.eval_sub,sub_eq_zero] using eq⟩
theorem child_run (A : Producer a seed) (slack n m k j : ℕ) (inner : Retry.Tape (Coin slack) n)
    (middle : Retry.Tape (Coin slack) m) (sigma : Retry.Tape (Coin slack) k)
    (lambda : Retry.Tape (CheckpointLambdaTrial.Coin slack) j) (p : World) (out : Sixteen a seed)
    (hit : CheckpointLambdaProgram.run a seed A slack n m k j inner middle sigma lambda p = some out) :
    CheckpointEightProgram.run a seed A slack n m k inner middle sigma p = some out.1 :=
  (CheckpointLambdaProgram.original_evidence a seed A slack n m k j inner middle sigma lambda p out hit).1

theorem for_original (A : Producer a seed) (slack n m k u : ℕ) (inner : Retry.Tape (Coin slack) n)
    (middle : Retry.Tape (Coin slack) m) (sigma : Retry.Tape (Coin slack) k)
    (lambda : Retry.Tape (CheckpointLambdaTrial.Coin slack) u) (p : World) (out : Sixteen a seed)
    (hit : CheckpointLambdaProgram.run a seed A slack n m k u inner middle sigma lambda p = some out) :
    let f := out.1.1.1.1.1
    let H := leafOracle a seed p
    let w := CheckpointLambdaPair.opening a seed p out.1
    CheckpointLambdaPair.Break a seed (fun b : Bool => if b then out.2.1 else p)
        (fun b : Bool => if b then out.2.2 else out.1) ∨
      (reducedClaim (start a seed H f) (CheckpointRoundCausal.polynomial a seed H f) (ch a seed H f).ρ =
        MvPolynomial.eval (ch a seed H f).ρ (recoveredTarget a seed H f w)) ∧
      (start a seed H f ≠ cubeSum (recoveredTarget a seed H f w) → ∃ j, Crosses a seed H f w j) := by
  intro f H w
  rcases CheckpointLambdaProgram.original_readings a seed A slack n m k u inner middle sigma lambda p out hit with br | values
  · exact Or.inl br
  have checked := verified_check a seed p A out.1.1.1.1 (CheckpointLambdaEvidence.rooted a seed A slack n m k
    inner middle sigma p out.1 (child_run a seed A slack n m k u inner middle sigma lambda p out hit)).1
  exact Or.inr ⟨checked_terminal a seed H _ w checked values,at_round a seed H _ w checked values⟩

theorem common_message (H G : Oracle) (f g : File a seed) (j : Fin 25)
    (key : CheckpointRound.addr a seed f j = CheckpointRound.addr a seed g j)
    (st : fileStatement a seed f = fileStatement a seed g)
    (beta : (ch a seed H f).βlo = (ch a seed G g).βlo)
    (gamma : (ch a seed H f).γ = (ch a seed G g).γ)
    (prior : ∀ i < j, (ch a seed H f).ρ i = (ch a seed G g).ρ i) :
    CheckpointRoundCausal.polynomial a seed H f j = CheckpointRoundCausal.polynomial a seed G g j := by
  have run : f.running = g.running := congrArg (fun z => z.acc) st
  have ms := CheckpointRound.typed_messages a seed f g j key
  simp only [CheckpointRoundCausal.polynomial,laneRoundPolys,roundPolys,run,beta,gamma,ms j le_rfl]
  congr 2
  apply claim_prefix
  intro i lt
  exact ⟨ms i (Fin.le_of_lt lt),prior i lt⟩

noncomputable def alternate (j : Fin 25) (p : World) (out : Sixteen a seed) :=
  discrepancy a seed (leafOracle a seed p) out.1.1.1.1.1 (CheckpointLambdaPair.opening a seed p out.1) j

theorem alternate_degree (j : Fin 25) (p : World) (out : Sixteen a seed) :
    (alternate a seed j p out).natDegree ≤ 8 := round_degree a seed _ _ _ j

theorem transfer (A : Producer a seed) (p : Bool → World) (t : Bool → Sixteen a seed) (slack n m k u : ℕ)
    (inner : Bool → Retry.Tape (Coin slack) n) (middle : Bool → Retry.Tape (Coin slack) m)
    (sigma : Bool → Retry.Tape (Coin slack) k) (lambda : Bool → Retry.Tape (CheckpointLambdaTrial.Coin slack) u)
    (hit : ∀ b, CheckpointLambdaProgram.run a seed A slack n m k u (inner b) (middle b) (sigma b) (lambda b) (p b) = some (t b))
    (j : Fin 25)
    (key : CheckpointRound.addr a seed (t false).1.1.1.1.1 j = CheckpointRound.addr a seed (t true).1.1.1.1.1 j)
    (early : let c := ch a seed (leafOracle a seed (p false)) (t false).1.1.1.1.1
      let d := ch a seed (leafOracle a seed (p true)) (t true).1.1.1.1.1
      c.α = d.α ∧ c.βlo = d.βlo ∧ c.γ = d.γ ∧ ∀ i < j, c.ρ i = d.ρ i) :
    let d := alternate a seed j (p true) (t true)
    CheckpointLambdaPair.Break a seed p (fun b => (t b).1) ∨
      (alternate a seed j (p false) (t false) = d ∧ d.natDegree ≤ 8) := by
  intro d
  let f := fun b => (t b).1.1.1.1.1
  let H := fun b => leafOracle a seed (p b)
  let w := fun b => CheckpointLambdaPair.opening a seed (p b) (t b).1
  have child b := child_run a seed A slack n m k u (inner b) (middle b) (sigma b) (lambda b) (p b) (t b) (hit b)
  have key₀ := (CheckpointRound.compatible a seed _ _ j key).1
  rcases CheckpointLambdaPair.shared_at_gamma a seed p (fun b => (t b).1) A slack n m k inner middle sigma child key₀ with br | ⟨ws,st,_⟩
  · exact Or.inl br
  have run : (f false).running = (f true).running := congrArg (fun z => z.acc) st
  have pub : (f false).fresh.2 = (f true).fresh.2 := congrArg (fun z => z.state) st
  obtain ⟨alpha,beta,gamma,prior⟩ := early
  have targetEq : recoveredTarget a seed (H false) (f false) (w false) =
      recoveredTarget a seed (H true) (f true) (w true) := by
    change w false = w true at ws
    simp only [recoveredTarget,CheckpointTrueRound.target,lane,run,pub,ws]
    rw [alpha,beta,gamma]
  have honestEq :
      (honest (recoveredTarget a seed (H false) (f false) (w false))).msgs (ch a seed (H false) (f false)).ρ j =
      (honest (recoveredTarget a seed (H true) (f true) (w true))).msgs (ch a seed (H true) (f true)).ρ j := by
    rw [targetEq]
    apply congrArg ((honest _) j)
    funext i
    exact prior ⟨i.val,by omega⟩ i.isLt
  right
  refine ⟨?_,round_degree a seed _ _ _ j⟩
  exact congrArg₂ (· - ·) (common_message a seed _ _ _ _ j key st beta gamma prior) honestEq

end ProtogaLattice.Exec.IVC.CheckpointRealRound

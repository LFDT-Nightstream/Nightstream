import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Loss

/-! # Terminal values used by a verifier-checked v1 sum-check -/

namespace ProtogaLattice.Exec.IVC.CheckpointEndRead

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryAddressResume HistoryByteSubmission HistoryJointOracle
  CheckpointSupport CheckpointReportFork HistoryFoldCollision OracleComp CheckpointNestedPair CheckpointPairSum
  CheckpointTrueRound CheckpointRoundCausal RoK Math Protocols Finset Fintype
open CheckpointGamma (E)
open CheckpointFinalEntry (Words)
open CheckpointRoundRoots (field)
open CheckpointPairLoss (mass original readCost Exposed)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (a : Application) (seed : List UInt8)

noncomputable def readings (H : Oracle) (f : File a seed) (u : NegaQ Params.v1Modulus 64) (w : Witness) :=
  let X := a.lane seed
  let c := ch a seed H f
  laneReads (negaCoeffRep Params.v1Modulus 64) (negaCtTwist E 64) X.idx Fq2.basis (negaRingTwist Params.v1Modulus 64)
    (binEquiv 19) (X.lay.span.toLayout Params.v1Modulus) X.dk.cs.toSpec X.dk.cs.pubSet (toRqLin (laneToLinC X.idx X.bits f.running)) c.βlo c.ρ u w

def ReadingMismatch (H : Oracle) (f : File a seed) (w : WitnessPair) : Prop :=
  (∃ i : Fin 5, f.proof.v1 i.castSucc ≠ readings a seed H f 1 w.2 i.castSucc) ∨
    f.proof.v0 (Fin.last 5) ≠ readings a seed H f (RqC.toRq f.running.u) w.1 (Fin.last 5)

def WrongRead (H : Oracle) (p : Pair a seed) : Prop :=
  ReadingMismatch a seed H p.1.1 (witnesses a seed H p)

def WrongStart (H : Oracle) (p : Pair a seed) : Prop :=
  let f := p.1.1
  let w := witnesses a seed H p
  start a seed H f ≠ cubeSum (target a seed (lane a seed f w.1 w.2) H f)

theorem final_evaluation (H : Oracle) (r : Submission a seed) (uv : WitnessPair)
    (ok : evalWithAnswerFn (answer H) (check a seed r) = true) (wrong : ¬ReadingMismatch a seed H r.1 uv) :
    let f := r.1
    let ρ := (ch a seed H f).ρ
    reducedClaim (start a seed H f) (polynomial a seed H f) ρ =
      MvPolynomial.eval ρ (target a seed (lane a seed f uv.1 uv.2) H f) := by
  intro f ρ
  let X := a.lane seed
  let c := ch a seed H f
  let L := toRqLin (laneToLinC X.idx X.bits f.running)
  have fresh : (fun i : Fin 5 => f.proof.v1 i.castSucc) = (fun i : Fin 5 => readings a seed H f 1 uv.2 i.castSucc) :=
    funext fun i => Classical.not_not.mp (fun ne => wrong (Or.inl ⟨i,ne⟩))
  have running := Classical.not_not.mp (fun ne => wrong (Or.inr ne))
  have valid := (decision_iff a seed f r.2 _).2 ((checked_row a seed H r).1 ok)
  simp only [decision,laneHolds,Bool.and_eq_true,decide_eq_true_eq] at valid
  have finalCheck := valid.1.2.1.1
  change roundClaim f.proof.msgs c.ρ (start a seed H f) 25 le_rfl = laneFinalVC 2 X.dk.cs f.fresh.2 c.α c.γ c.ρ _ _ at finalCheck
  rw [laneFinalVC_eq,fresh,running] at finalCheck
  have ev := eval_laneQ (negaCoeffRep Params.v1Modulus 64) (negaCtTwist E 64) X.idx Fq2.basis (negaRingTwist Params.v1Modulus 64)
    (binEquiv 19) (X.lay.span.toLayout Params.v1Modulus) (by decide : 64 ≤ 64) 2 X.dk.cs.toSpec X.dk.cs.pubSet (X.dk.cs.pubVals f.fresh.2) L
    c.α c.βlo c.γ c.ρ uv.1 uv.2
  exact (reducedClaim_roundPolys f.proof.msgs c.ρ (start a seed H f)).trans (finalCheck.trans ev)

theorem split_start (H : Oracle) (p : Pair a seed) (ok : evalWithAnswerFn (answer H) (check a seed p.1) = true)
    (bad : WrongStart a seed H p) : WrongRead a seed H p ∨ FalseClaim a seed H p := by
  by_cases wrong : WrongRead a seed H p
  · exact Or.inl wrong
  · exact Or.inr ⟨bad,final_evaluation a seed H p.1 _ ok wrong⟩

theorem mass_split {X : Type} (o : Option X) (P R S : X → Prop)
    (split : ∀ p, o = some p → P p → R p ∨ S p) :
    CheckpointPairLoss.mass (∃ p, o = some p ∧ P p) ≤ CheckpointPairLoss.mass (∃ p, o = some p ∧ R p) + CheckpointPairLoss.mass (∃ p, o = some p ∧ S p) := by
  classical
  cases o with
  | none => simp [CheckpointPairLoss.mass]
  | some p =>
    by_cases hp : P p
    · rcases split p rfl hp with h | h <;> simp [CheckpointPairLoss.mass,hp,h] <;> split <;> norm_num
    · simp [CheckpointPairLoss.mass,hp]; split <;> split <;> norm_num

attribute [local irreducible] field WrongStart WrongRead FalseClaim CheckpointPairLoss.mass

theorem initial_sum (A : Submitter a seed) (n : ℕ) (xs : Retry.Tape Words n) (m : ℕ) (base : Oracle) :
    let H := field a seed base
    let orig := fun t => original a seed A n xs (H t)
    let P := submit a seed Prod.fst (reports a seed A n xs)
    (𝔼 t : Table a seed, mass (∃ p, orig t = some p ∧ WrongStart a seed (H t) p)) ≤
      (𝔼 t : Table a seed, mass (∃ p, orig t = some p ∧ WrongRead a seed (H t) p)) +
      ((𝔼 t : Table a seed, 𝔼 ys : Retry.Tape E m, mass (Exposed a seed A n xs m (H t) ys)) +
        readCost a seed base A * (8/(Params.v1Modulus:ℝ)^2) + readCost a seed base P * CheckpointReportFork.loss m) := by
  classical
  intro H orig P
  let bad := fun (t : Table a seed) => CheckpointPairLoss.mass (∃ p, orig t = some p ∧ WrongStart a seed (H t) p)
  let misread := fun (t : Table a seed) => CheckpointPairLoss.mass (∃ p, orig t = some p ∧ WrongRead a seed (H t) p)
  let falseSum := fun (t : Table a seed) => CheckpointPairLoss.mass (∃ p, orig t = some p ∧ FalseClaim a seed (H t) p)
  have point t : bad t ≤ misread t + falseSum t := by
    apply mass_split (orig t) (WrongStart a seed (H t)) (WrongRead a seed (H t)) (FalseClaim a seed (H t))
    intro p pair wrong
    have hit : (evalWithAnswerFn (answer (H t)) (CheckpointFinalFork.fork a seed id A n xs)).1 = some p := by
      simpa only [orig,CheckpointPairLoss.original,reports,CheckpointFinalFork.pairReports,CheckpointForkStage.pairReports,evalWithAnswerFn_map] using pair
    exact split_start a seed (H t) p (CheckpointFinalFork.row_evidence a seed id A (H t) n xs p.1 p.2.2 p.2.1 hit).1 wrong
  have avg := expect_le_expect (s := univ) fun t _ => point t
  rw [expect_add_distrib] at avg
  exact avg.trans (add_le_add_right (CheckpointPairLoss.charged a seed A n xs m base) _)

end ProtogaLattice.Exec.IVC.CheckpointEndRead

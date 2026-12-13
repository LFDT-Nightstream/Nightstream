import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.CheckpointBudget

/-! # Reconstructing each sum-check input from the preceding answers -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint
open AdaptiveFoldGame Math Relations Protocols Protocols.IVC RoK FoldSegment Finset
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
attribute [local irreducible] fieldChallenges

inductive Prior : ℕ → Type
  | start (a : Fin 25 → E) (b : Fin 6 → E) (γ : E) : Prior 25
  | step {n : ℕ} (prev : Prior (n+1)) (g : Polynomial E) (r : E) : Prior n

variable {seed : List UInt8} (s : Statement seed) (w : Openings)

noncomputable def polynomial : {n : ℕ} → Prior n → MvPolynomial (Fin n) E
  | _, .start a b γ =>
    let X := s.1.lane seed
    let rt := negaRingTwist Q 64
    let L := (toLaneAcc X.idx X.bits s.2.running).toLin Fq2.basis rt
    laneQ (negaCoeffRep Q 64) (negaCtTwist E 64) X.idx Fq2.basis rt (binEquiv 19)
      (X.lay.span.toLayout Q) 2 X.dk.cs.toSpec X.dk.cs.pubSet (X.dk.cs.pubVals s.2.fresh.2)
      L a b γ (w 0) (w 1)
  | _, .step p _ r => fixFirst (polynomial p) r

noncomputable def incoming : {n : ℕ} → Prior n → E
  | _, .start _ b γ =>
    let X := s.1.lane seed
    let L := (toLaneAcc X.idx X.bits s.2.running).toLin Fq2.basis (negaRingTwist Q 64)
    γ^2 * vAccL (negaCoeffRep Q 64) (negaCtTwist E 64) X.idx b L.c0
  | _, .step _ g r => g.eval r

theorem degree_ready {n : ℕ} (p : Prior n) : RoundBounds (polynomial s w p) := by
  induction p with
  | start a b γ =>
    rw [polynomial]
    exact (sumcheck_bounds seed s w a b γ).2
  | step p g r ih =>
    rw [polynomial]
    rw [RoundBounds] at ih
    exact ih.2 r

noncomputable def exceptional {n : ℕ} (p : Prior (n+1)) (g : Polynomial E) :=
  SumcheckSegment.bad fieldChallenges (fun _ => 8) (polynomial s w p) (incoming s p) g

theorem exceptional_bound {n : ℕ} (p : Prior (n+1)) (g : Polynomial E) :
    (exceptional s w p g).card ≤ 8 := by
  have ready := degree_ready s w p
  rw [RoundBounds] at ready
  exact ready.1 _ g

def RoundsSeen (seen : ∀ {n : ℕ}, Prior (n+1) → Polynomial E → E → Prop) :
    {n : ℕ} → Prior n → SumcheckProver E n → (Fin n → E) → Prop
  | 0,_,_,_ => True
  | _+1,p,pr,r => seen p (pr.msgs 0 0) (r 0) ∧
      RoundsSeen seen (.step p (pr.msgs 0 0) (r 0)) (pr.tail (r 0)) (Fin.tail r)

theorem find_round (seen : ∀ {n : ℕ}, Prior (n+1) → Polynomial E → E → Prop)
    {n : ℕ} (p : Prior n) (pr : SumcheckProver E n) (r : Fin n → E)
    (logged : RoundsSeen seen p pr r)
    (hit : SumcheckSegment.hit fieldChallenges (fun _ => 8) (polynomial s w p) (incoming s p) pr r) :
    ∃ (j : ℕ) (q : Prior (j+1)) (g : Polynomial E) (a : E), seen q g a ∧ a ∈ exceptional s w q g := by
  induction n with
  | zero => simp [SumcheckSegment.hit] at hit
  | succ n ih =>
    rw [RoundsSeen] at logged
    rw [SumcheckSegment.hit] at hit
    rcases hit with root | later
    · exact ⟨n,p,_,_,logged.1,root⟩
    · refine ih _ _ _ logged.2 ?_
      rw [polynomial,incoming]
      exact later

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint

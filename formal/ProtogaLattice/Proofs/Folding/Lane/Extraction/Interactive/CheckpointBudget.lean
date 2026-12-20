import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Fixed

/-! # Per-stage bounds for one public-coin checkpoint

The arithmetic follows ePrint 2026/1983, Definition 10.16 and Theorem 10.17. -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint
open AdaptiveFoldGame Math Relations Protocols Protocols.IVC RoK FoldSegment Finset Fintype
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
local notation "R" => NegaQ Q 64
local notation "C" => Params.nega64ChallengeSet.C
attribute [local irreducible] fieldChallenges Params.nega64ChallengeSet

def RoundBounds : {k : ℕ} → MvPolynomial (Fin k) E → Prop
  | 0,_ => True
  | _+1,q =>
    (∀ c g, (SumcheckSegment.bad fieldChallenges (fun _ => 8) q c g).card ≤ 8) ∧
      ∀ a, RoundBounds (fixFirst q a)

theorem rounds : ∀ {k : ℕ} (q : MvPolynomial (Fin k) E),
    (∀ i, q.degreeOf i ≤ 8) → RoundBounds q
  | 0,_,_ => trivial
  | _+1,q,h => by
    rw [RoundBounds]
    exact ⟨fun c g => SumcheckSegment.bound _ _ q c g h,
      fun a => rounds _ fun i => (degreeOf_fixFirst_le q a i).trans (h _)⟩

theorem sumcheck_bounds (seed : List UInt8) (s : Statement seed) (o : Openings)
    (α : Fin 25 → E) (β : Fin 6 → E) (γ : E) :
    let X := s.1.lane seed
    let rt := negaRingTwist Q 64
    let L := (toLaneAcc X.idx X.bits s.2.running).toLin Fq2.basis rt
    laneDeg 25 2 X.dk.cs.toSpec.degree = (fun _ => 8) ∧
    RoundBounds (laneQ (negaCoeffRep Q 64) (negaCtTwist E 64) X.idx Fq2.basis rt (binEquiv 19)
      (X.lay.span.toLayout Q) 2 X.dk.cs.toSpec X.dk.cs.pubSet (X.dk.cs.pubVals s.2.fresh.2)
      L α β γ (o 0) (o 1)) := by
  intro X rt L
  have deg : laneDeg 25 2 X.dk.cs.toSpec.degree = (fun _ => 8) := by
    rw [FqCCS.degree_toSpec]
    rfl
  refine ⟨deg,rounds _ ?_⟩
  have bound := degreeOf_laneQ_le (negaCoeffRep Q 64) (negaCtTwist E 64) X.idx Fq2.basis rt
    (binEquiv 19) (X.lay.span.toLayout Q) (b := 2) (by decide) X.dk.cs.toSpec X.dk.cs.pubSet
    (X.dk.cs.pubVals s.2.fresh.2) L α β γ (o 0) (o 1)
  rw [deg] at bound
  exact bound

theorem field_bounds (f g : Table E 25) (h : Table E 6) (u : Fin 3 → E)
    (bits : Fin 6 ↪ (Fin 3 → Bool)) (v w v₀ w₀ : Fin 6 → E) :
    (hide fieldChallenges f g).card ≤ 25 * fieldChallenges.card^(25-1) ∧
    (hide fieldChallenges h 0).card ≤ 6 * fieldChallenges.card^(6-1) ∧
    (batchBad fieldChallenges u).card ≤ 2 ∧
    (readBad bits fieldChallenges v w v₀ w₀).card ≤ 3 * fieldChallenges.card^(3-1) :=
  ⟨hide_bound fieldChallenges f g,hide_bound fieldChallenges h 0,batch_bound fieldChallenges u,
    read_bound bits fieldChallenges v w v₀ w₀⟩

theorem ring_bounds (v a : Fin 2 → R) (σ δ : R) (F : Fin 1 → R) :
    (sigmaBad v a 1 C).card ≤ 1 ∧ (alphaBad v a 1 C σ δ F).card ≤ 1 :=
  ⟨sigma_bound v a 1 C separated le_rfl,alpha_bound v a 1 C separated σ δ F⟩

def charge (queries : ℕ) : ℚ :=
  (25 + 6 + 2 + 25*8 + 3 : ℚ) / (Q:ℚ)^2 + 3/5^64 +
    queries * max (25/(Q:ℚ)^2) (1/5^64)

theorem arithmetic (queries : ℕ) :
    let tree : ℕ := 2^1 * 2
    tree + (queries+1)*(tree-1) = 3*queries + 7 ∧
    charge queries = (236 + 25*queries)/(Q:ℚ)^2 + 3/5^64 := by
  refine ⟨by dsimp; omega,?_⟩
  unfold charge
  rw [max_eq_left (by norm_num [Params.v1Modulus_eq])]
  ring

theorem at_target :
    (1:ℚ)/2^24 < charge (2^100) ∧ charge (2^100) < 1/2^23 ∧
      64 * charge (2^100) < 1/2^17 ∧
      (2:ℕ)^201 < (3*2^100 + 7) * 2^100 := by
  norm_num [charge,Params.v1Modulus_eq,max_def]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint

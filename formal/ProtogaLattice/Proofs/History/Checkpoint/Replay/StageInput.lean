import ProtogaLattice.Proofs.History.Checkpoint.Replay.RoundInput
import ProtogaLattice.Proofs.History.Checkpoint.Replay.ChallengeWords

/-! # Challenge tests at the message prefix of each v1 stage -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint
open AdaptiveFoldGame Math Relations Protocols Protocols.IVC RoK FoldSegment Finset ChallengeWords
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2
local notation "R" => NegaQ Q 64
local notation "C" => Params.nega64ChallengeSet.C
attribute [local irreducible] fieldChallenges Params.nega64ChallengeSet

structure Stacked where
  lowPoint : Fin 6 → E
  point : Fin 25 → E
  mixPoint : Fin 3 → E
  fresh : Fin 2 → R
  running : Fin 2 → R

inductive Input where
  | fresh
  | running
  | batch (a : Fin 25 → E) (b : Fin 6 → E)
  | sumcheck {n : ℕ} (prev : Prior (n+1)) (g : Polynomial E)
  | reads (b : Fin 6 → E) (r : Fin 25 → E) (v u : Fin 6 → E)
  | sigma (stack : Stacked)
  | alpha (stack : Stacked) (σ δ : R) (F : Fin 1 → R)
  | other

variable {seed : List UInt8} (s : Statement seed) (w : Openings)

noncomputable def residuals : Table E 25 × Table E 25 × Table E 6 :=
  let X := s.1.lane seed
  let cr := negaCoeffRep Q 64
  let rt := negaRingTwist Q 64
  let lay := X.lay.span.toLayout Q
  let cs := X.dk.cs.toSpec
  let P := X.dk.cs.pubSet
  let L := (toLaneAcc X.idx X.bits s.2.running).toLin Fq2.basis rt
  (fun y => algebraMap (ZMod Q) E (freshNC cr X.idx (binEquiv 19) 2 (w 1) y),
   fun y => algebraMap (ZMod Q) E (laneCCS cr lay cs P (X.dk.cs.pubVals s.2.fresh.2) (w 1) y),
   coeffs cr X.idx (laneAccZ Fq2.basis rt (binEquiv 19) lay (cs.priv P) L.r L.ω L.c0 L.u (w 0)))

noncomputable def claimedReads (b : Fin 6 → E) (r : Fin 25 → E) :
    (Fin 6 → E) × (Fin 6 → E) :=
  let X := s.1.lane seed
  let rt := negaRingTwist Q 64
  let inst := toLaneAcc X.idx X.bits s.2.running
  let get := laneReads (negaCoeffRep Q 64) (negaCtTwist E 64) X.idx Fq2.basis rt
    (binEquiv 19) (X.lay.span.toLayout Q) X.dk.cs.toSpec X.dk.cs.pubSet
    (inst.toLin Fq2.basis rt) b r
  (get 1 (w 1),get inst.u (w 0))

noncomputable def candidateStackRows (z : Stacked) : (Fin 2 → R) × (Fin 2 → R) :=
  let X := s.1.lane seed
  let inst := toLaneAcc X.idx X.bits s.2.running
  let rt := negaRingTwist Q 64
  let mult := laneMult (negaCoeffRep Q 64) (negaCtTwist E 64) X.idx Fq2.basis X.bits
    (inst.toLin Fq2.basis rt) z.lowPoint z.point z.mixPoint
  let row := laneStackRow Fq2.basis rt (binEquiv 19) (X.lay.span.toLayout Q)
    (X.dk.cs.toSpec.priv X.dk.cs.pubSet) z.point mult
  (fun i => row i 1 z.fresh (w 1), fun i => row i inst.u z.running (w 0))

def fails : Input → Word → Prop
  | .fresh,b => high b ∈ hide fieldChallenges (residuals s w).1 (residuals s w).2.1
  | .running,b => low b ∈ hide fieldChallenges (residuals s w).2.2 0
  | .batch a b,x =>
    let f := residuals s w
    scalar x ∈ batchBad fieldChallenges ![check f.1 a,check f.2.1 a,check f.2.2 b]
  | .sumcheck p g,x => scalar x ∈ exceptional s w p g
  | .reads b r v u,x =>
    let y := claimedReads s w b r
    mix x ∈ readBad (s.1.lane seed).bits fieldChallenges v y.1 u y.2
  | .sigma z,x => ringValue x ∈ sigmaBad (candidateStackRows s w z).1 (candidateStackRows s w z).2 1 C
  | .alpha z σ δ F,x => ringValue x ∈ alphaBad (candidateStackRows s w z).1 (candidateStackRows s w z).2 1 C σ δ F
  | .other,_ => False

noncomputable def fee : Input → ℝ
  | .fresh => 25/(Q:ℝ)^2
  | .running => 6/(Q:ℝ)^2
  | .batch .. => 2/(Q:ℝ)^2
  | .sumcheck .. => 8/(Q:ℝ)^2
  | .reads .. => 3/(Q:ℝ)^2
  | .sigma .. | .alpha .. => 1/5^64
  | .other => 0

theorem fee_bound (i : Input) : fee i ≤ 25/(Q:ℝ)^2 := by
  cases i <;> norm_num [fee,Params.v1Modulus_eq]

private theorem transfer (i : Input) {p : Word → Prop} [DecidablePred p] {r : ℝ}
    (h : (𝔼 b, if p b then (1:ℝ) else 0) ≤ r)
    (eq : ∀ b, fails s w i b ↔ p b) (price : r = fee i) :
    (𝔼 b, if fails s w i b then (1:ℝ) else 0) ≤ fee i := by
  rw [← price]
  refine le_trans (expect_le_expect fun b _ => ?_) h
  simp only [eq,le_refl]

theorem failure_rate (i : Input) :
    (𝔼 b : Word, if fails s w i b then (1:ℝ) else 0) ≤ fee i := by
  cases i with
  | fresh =>
    refine transfer s w _
      (high_le _ 25 (hide_bound fieldChallenges (residuals s w).1 (residuals s w).2.1))
      (fun _ => Iff.rfl) ?_
    simp only [fee,Nat.cast_ofNat]
  | running =>
    refine transfer s w _
      (low_le _ 6 (hide_bound fieldChallenges (residuals s w).2.2 0))
      (fun _ => Iff.rfl) ?_
    simp only [fee,Nat.cast_ofNat]
  | batch a b =>
    let f := residuals s w
    refine transfer s w _
      (scalar_le _ 2 (batch_bound fieldChallenges ![check f.1 a,check f.2.1 a,check f.2.2 b]))
      (fun _ => Iff.rfl) ?_
    simp only [fee,Nat.cast_ofNat]
  | sumcheck p g =>
    refine transfer s w _ (scalar_le _ 8 (exceptional_bound s w p g)) (fun _ => Iff.rfl) ?_
    simp only [fee,Nat.cast_ofNat]
  | reads b r v u =>
    let y := claimedReads s w b r
    refine transfer s w _
      (mix_le _ 3 (read_bound (s.1.lane seed).bits fieldChallenges v y.1 u y.2))
      (fun _ => Iff.rfl) ?_
    simp only [fee,Nat.cast_ofNat]
  | sigma z =>
    refine transfer s w _
      (ringValue_le _ 1 (sigma_bound (candidateStackRows s w z).1 (candidateStackRows s w z).2 1 C separated le_rfl))
      (fun _ => Iff.rfl) ?_
    simp only [fee,Nat.cast_one]
  | alpha z σ δ F =>
    refine transfer s w _
      (ringValue_le _ 1 (alpha_bound (candidateStackRows s w z).1 (candidateStackRows s w z).2 1 C separated σ δ F))
      (fun _ => Iff.rfl) ?_
    simp only [fee,Nat.cast_one]
  | other => simp [fails,fee]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint

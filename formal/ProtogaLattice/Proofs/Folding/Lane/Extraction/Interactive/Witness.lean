import ProtogaLattice.Proofs.Folding.Lane.Extraction.Interactive.Endpoint

/-! # A valid fixed candidate gives the two predecessor openings

Akita, ePrint 2026/1983, Definition 10.16(v), (viii). -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint
open AdaptiveFoldGame Math Relations Protocols Protocols.IVC RoK RetryBlocks
open scoped Classical Matrix
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

section
variable {q : ℕ} {R : Type*} [CommRing R] [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D)
  {E : Type*} [Field E] [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
  (rt : RingTwist cr) {ℓ₁ ℓz m s κ t ℓ₂ : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m)
  (lay : Layout q ℓz m D) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) [Fact q.Prime]

theorem valid_of_line {N : NormModel R}
    (hN : ∀ x B, N.norm x ≤ B ↔ ∀ t : Fin D, cabs ((cr.rep x).coeff t) ≤ B) {b : ℕ} (hb : 1 ≤ b)
    (hDM : D ≤ M) (Ch : ChallengeSet N)
    (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (cm1 : Fin κ → R)
    (pr : StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t) {γ : ℕ}
    {o : Fin (1+1) → Fin m → R} {y : (StackPath E ℓ₀ (ℓ₀+ℓ₁) ℓ₂ × R) × R × R × R}
    (ho0 : A *ᵥ o 0 = inst.cm) (ho1 : A *ᵥ o 1 = cm1)
    (hyC : y.2.2.2 ∈ Ch.C)
    (hacc : LaneStepAccepts cr ctw idx bE rt pos lay bits N A b γ cs P x inst cm1 pr y)
    (hline : OnLine pr o y)
    (hval : LaneValid cr idx bE rt pos lay b cs P x (inst.toLin bE rt) (o 0) (o 1)) :
    LaneBindValid cr bE rt pos lay N A cs P x b γ Ch.T inst cm1 o := by
  obtain ⟨hNC, hsat, heq⟩ := hval
  have hfr : CCSFreshRelLane cr N A lay cs P x (b - 1) cm1 (o 1) :=
    ⟨ho1, (freshNC_iff cr idx pos hN hb hDM (o 1)).mp hNC, hsat⟩
  have h0 : o 0 = stepOut1 pr y - ∑ _j : Fin 1, y.2.2.2 • o 1 := by
    rw [Fin.sum_univ_one, hline, add_sub_cancel_right]
  have hnorm : N.vecNorm (o 0) ≤ γ + Ch.T * (b - 1) := by
    rw [h0]
    have h := vecNorm_sub_sum_smul_le (k := 1) (N := N) (T := Ch.T) (B := b - 1)
      (c := fun _ => y.2.2.2) (wbar := fun _ => o 1) (fun _ => Ch.opNorm_le _ hyC)
      hacc.isAffOpening.2 fun _ => hfr.2.1
    rwa [one_mul] at h
  exact ⟨hfr, ho0, hnorm, (laneAccEq_iff_lin bE rt pos lay (cs.priv P) inst (o 0)).mpr heq⟩

end

def Good (seed : List UInt8) (s : Statement seed) (o : Openings) : Prop :=
  let X := s.1.lane seed
  LaneValid (negaCoeffRep Q 64) X.idx Fq2.basis (negaRingTwist Q 64) (binEquiv 19)
    (X.lay.span.toLayout Q) 2 X.dk.cs.toSpec X.dk.cs.pubSet (X.dk.cs.pubVals s.2.fresh.2)
    ((toLaneAcc X.idx X.bits s.2.running).toLin Fq2.basis (negaRingTwist Q 64)) (o 0) (o 1)

noncomputable def witness (o : Openings) : Opening (2^19) :=
  .inl (fun j => RqC.ofRq (o 0 j), fun j => RqC.ofRq (o 1 j))

variable {seed : List UInt8} {s : Statement seed} (x : Certificate seed s)

theorem interpolated :
    openingPair seed s x.prover (direct x.pre x.c x.d) = candidate x := by
  have diff : x.c ≠ x.d := fun eq => x.distinct (congrArg Subtype.val eq)
  unfold openingPair
  rw [(direct_pair seed s x.prover x.pre x.c x.d diff x.first x.second).2]
  rfl

set_option maxRecDepth 3000 in
theorem valid (ok : Good seed s (candidate x)) :
    validPair seed s x.prover (direct x.pre x.c x.d) := by
  let X := s.1.lane seed
  have line := (on_line x x.c.val (by simp)).2
  have opens := mulVec_laneExtract (unit x) x.first x.second
  unfold validPair
  rw [interpolated]
  exact valid_of_line (negaCoeffRep Q 64) (negaCtTwist (Fq2 Q 2) 64) X.idx Fq2.basis
    (negaRingTwist Q 64) (binEquiv 19) (X.lay.span.toLayout Q) X.bits negaNorm_norm_le_iff
    (b := 2) (by decide) le_rfl Params.nega64ChallengeSet (X.key.map RqC.toRq)
    X.dk.cs.toSpec X.dk.cs.pubSet (X.dk.cs.pubVals s.2.fresh.2) (toLaneAcc X.idx X.bits s.2.running)
    (fun i => RqC.toRq (s.2.fresh.1 i)) x.prover (o := candidate x)
    (y := (x.pre.1,x.pre.2.1,x.pre.2.2,x.c.val)) (γ := v1LaneGamma (s.2.folds+1))
    opens.1 opens.2 x.c.property x.first line ok

theorem recovered_candidate (cap : s.2.folds < 64) (ok : Good seed s (candidate x)) :
    recovered seed s (openingEncoding.encode (witness (candidate x))) := by
  have claim := valid_pair_recovered seed s x.prover cap _ (valid x ok)
  unfold pairEvidence at claim
  rw [interpolated] at claim
  exact claim

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint

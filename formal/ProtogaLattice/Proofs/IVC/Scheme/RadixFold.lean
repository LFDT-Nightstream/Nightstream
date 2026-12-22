import ProtogaLattice.Proofs.IVC.Scheme.RadixProver

/-! # Honest lane folds with independent post-sum-check challenges -/

namespace ProtogaLattice.Exec.RadixSeven

open scoped Matrix

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}
variable [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

local notation "bF" => (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))

local notation "crT" => negaCoeffRep q N

local notation "ctwT" => negaCtTwist (Fq2 q r) N

local notation "rtT" => negaRingTwist q N

theorem laneInitAcc_valid (L : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N)) :
    LaneAccRel bF rtT (binEquiv ℓ₁) (L.span.toLayoutBase 7 q) (negaNorm q N) (A.map RqC.toRq)
      (cs.toSpec.priv cs.pubSet) 0
      (toLaneAcc idx bits (laneInitAcc : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N))
      fun j => RqC.toRq ((0 : Fin (2 ^ ℓ₁) → RqC q N) j) := by
  have h : toLaneAcc idx bits (laneInitAcc : LaneAccC (RqC q N) (Fq2 q r) κ ℓ₀ ℓ₁ s ℓ₂ t N) =
      ⟨0, 0, stackCf bits (laneCfOf idx 0 0 0) 0, 0, 0, 0, 0⟩ := by
    simp only [toLaneAcc, laneInitAcc, Pi.zero_apply, RqC.toRq_zero]
    rfl
  have hw : (fun j => RqC.toRq ((0 : Fin (2 ^ ℓ₁) → RqC q N) j)) = 0 :=
    funext fun _ => RqC.toRq_zero
  rw [h, hw]
  exact laneAccRel_zero bF rtT (binEquiv ℓ₁) _ (negaNorm q N) _ _ 0 0 _

omit [Fact (NonSquare q r)] in
theorem freshRelLane_of_honest (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s) (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (RqC q N))
    (x : Fin (cs.w + cs.w) → Fin q) {b : ℕ} {w : Fin (2 ^ ℓ₁) → RqC q N}
    (hw : ∀ j, RqC.infNorm (w j) ≤ b - 1) (hsat : cs.satC (pubZC lay cs x w) = true) :
    CCSFreshRelLane crT (negaNorm q N) (A.map RqC.toRq) (lay.span.toLayoutBase 7 q) cs.toSpec
      cs.pubSet (cs.pubVals x) (b - 1) (fun i => RqC.toRq ((A *ᵥ w) i))
      fun j => RqC.toRq (w j) := by
  refine ⟨funext fun i => ?_, (negaNorm q N).vecNorm_le_iff.mpr fun j => ?_, ?_⟩
  · rw [← RqC.toRq_commit, RqC.commit_eq_mulVec]
  · rw [negaNorm_norm, ← RqC.infNorm_eq_negaInfNorm]
    exact hw j
  · rw [← toZ_pubZC]
    exact (FqCCS.satC_iff cs _).mp hsat
theorem toLaneAcc_laneOut_honest (hM : N ≤ M) (xof : LaneHash q r N κ ℓ₀ ℓ₁ s ℓ₂ t) (b : ℕ)
    (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (cs : FqCCS q (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
    (st : LaneStatement q r N κ ℓ₀ ℓ₁ s ℓ₂ t cs.w) (w0 w1 : Fin (2 ^ ℓ₁) → RqC q N)
    (σ δ αF c : RqC q N) :
    let π := laneFsProof xof b cs.degree idx bits st
      (laneHonestClaimsC b lay idx bits cs st.state st.acc w0 w1)
    let ch := { laneChallenges xof st π with σ, δ, αF, c }
    toLaneAcc idx bits (laneOut idx bits st ch π) =
      laneStepOut crT ctwT idx bF rtT bits (toLaneAcc idx bits st.acc)
        (fun i => RqC.toRq (st.fresh i))
        (laneStepHonest crT ctwT idx bF rtT (binEquiv ℓ₁) (lay.span.toLayoutBase 7 q) bits b cs.toSpec
          cs.pubSet (cs.pubVals st.state) (toLaneAcc idx bits st.acc)
          (fun i => RqC.toRq (st.fresh i)) (fun i => RqC.toRq (w0 i)) fun i => RqC.toRq (w1 i))
        (stackTuple ch) := by
  intro π ch
  obtain ⟨-, -, -, -, hY1, hY0, hF⟩ := laneFsProof_spec xof b cs.degree idx bits st
    (laneHonestClaimsC b lay idx bits cs st.state st.acc w0 w1)
  have hspec := toSpec_laneHonestC hM b lay idx bits cs st.state st.acc w0 w1
  rw [toLaneAcc_laneOut hM idx bits st ch π (fun _ => 0) fun i => RqC.toRq (w0 i)]
  set fe := laneHonest crT ctwT idx bF rtT (binEquiv ℓ₁) (lay.span.toLayoutBase 7 q) bits b cs.toSpec
    cs.pubSet (cs.pubVals st.state) (toLaneAcc idx bits st.acc) (fun i => RqC.toRq (w0 i))
    fun i => RqC.toRq (w1 i)
  have hY1' : (fun c => RqC.toRq (π.Y1 c)) = fe.Y1 ch.α ch.βlo ch.γ ch.ρ ch.lam := by
    rw [← hspec, hY1]
    rfl
  have hY0' : (fun c => RqC.toRq (π.Y0 c)) = fe.Y0 ch.α ch.βlo ch.γ ch.ρ ch.lam := by
    rw [← hspec, hY0]
    rfl
  have hF0 : (fun i => RqC.toRq (π.F i)) = 0 := funext fun i => by
    rw [hF]
    exact RqC.toRq_zero
  set G := laneMult crT ctwT idx bF bits ((toLaneAcc idx bits st.acc).toLin bF rtT) ch.βlo ch.ρ
    ch.lam
  obtain ⟨hFz, hGz⟩ := hfoldHonest_lane_eq_zero bF rtT (binEquiv ℓ₁) (lay.span.toLayoutBase 7 q)
    (cs.toSpec.priv cs.pubSet) ch.ρ G (toLaneAcc idx bits st.acc).cm
    (fun i => RqC.toRq (st.fresh i)) (toLaneAcc idx bits st.acc).u (RqC.toRq ch.σ)
    (fe.Y0 ch.α ch.βlo ch.γ ch.ρ ch.lam) (fe.Y1 ch.α ch.βlo ch.γ ch.ρ ch.lam)
    (fun i => RqC.toRq (w0 i)) (fun i => RqC.toRq (w1 i))
    ((laneStackRows_eq_zero_iff bF rtT (binEquiv ℓ₁) (lay.span.toLayoutBase 7 q)
      (cs.toSpec.priv cs.pubSet) _ G 1 _ _).mpr rfl)
    ((laneStackRows_eq_zero_iff bF rtT (binEquiv ℓ₁) (lay.span.toLayoutBase 7 q)
      (cs.toSpec.priv cs.pubSet) _ G _ _ _).mpr rfl)
    (RqC.toRq ch.δ) (RqC.toRq ch.αF)
  simp only [laneStepOut, StackProof.toSpec, laneStepHonest, laneFoldInput, stackTuple]
  rw [hY1', hY0', hF0, hFz, hGz]

end ProtogaLattice.Exec.RadixSeven

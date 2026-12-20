import ProtogaLattice.Proofs.Compression.Batch.Fold
import ProtogaLattice.Proofs.Compression.Batch.Fresh
import ProtogaLattice.Proofs.Compression.Batch.Trace

/-! # Exact carried-point and commitment equations for each folded accumulator -/

namespace ProtogaLattice.RoK.Batch

open Math Protocols Relations Exec Exec.IVC Matrix

abbrev RunningIndex (κ N : ℕ) := (Fin κ × Fin N) ⊕ Fin N

noncomputable section

variable {q r N M κ n l e s p t : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
  [NeZero N] (X : LaneIVC q r N M κ n l e s p t)
  (a : X.types.Running) (u v : Fin (2^l) → NegaQ q N)

local notation "bF" => (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))
local notation "row" => laneStackRow bF (negaRingTwist q N) (binEquiv l)
  (X.lay.span.toLayout q) (X.dk.cs.toSpec.priv X.dk.cs.pubSet)

def residual : NegaQ q N :=
  let b := toLaneAcc X.idx X.bits a
  (∑ j : Fin 2, pow b.β j * row b.r b.G j b.u b.Y u) - b.e

theorem residual_affine (z : ZMod q) :
    residual X a (u + z • v) = residual X a u + z • (residual X a v - residual X a 0) := by
  let b := toLaneAcc X.idx X.bits a
  let c := algebraMap (ZMod q) (NegaQ q N) z
  have along (j : Fin 2) (k : NegaQ q N) (w : Fin (2^l) → NegaQ q N) :
      row b.r b.G j b.u b.Y (w + k • v) =
        row b.r b.G j b.u b.Y w + k * row b.r b.G j 0 0 v := by
    simpa only [mul_zero,add_zero,smul_zero] using laneStackRow_add_smul bF
      (negaRingTwist q N) (binEquiv l) (X.lay.span.toLayout q)
      (X.dk.cs.toSpec.priv X.dk.cs.pubSet) b.r b.G j k b.u 0 b.Y 0 w v
  let d := ∑ j : Fin 2, pow b.β j * row b.r b.G j 0 0 v
  have eq (k : NegaQ q N) (w : Fin (2^l) → NegaQ q N) :
      residual X a (w + k • v) = residual X a w + k*d := by
    unfold residual
    dsimp only
    simp only [← show b = toLaneAcc X.idx X.bits a from rfl,along,mul_add,
      Finset.sum_add_distrib,d,Finset.mul_sum,mul_left_comm k]
    abel
  have diff : residual X a v - residual X a 0 = d := by
    simpa only [zero_add,one_smul,one_mul,add_sub_cancel_left] using
      congrArg (· - residual X a 0) (eq 1 0)
  rw [diff,← algebraMap_smul (NegaQ q N),Algebra.smul_def z d]
  exact eq c u

def runningEq : RunningIndex κ N → ZMod q
  | .inl (i,j) => Nega.cf (ZMod q) N ((X.key.map RqC.toRq *ᵥ u) i) j -
      Nega.cf (ZMod q) N ((toLaneAcc X.idx X.bits a).cm i) j
  | .inr j => Nega.cf (ZMod q) N (residual X a u) j

theorem running_degree (i : RunningIndex κ N) :
    HasDegree 7 fun z : ZMod q => runningEq X a (u + z • v) i := by
  rcases i with ⟨i,j⟩|j
  · exact ((commitment_degree _ u v i j).sub (.const _)).mono (by decide)
  · simp only [runningEq,residual_affine]
    exact (coefficient_degree _ _ _).mono (by decide)

theorem running_iff (γ : ℕ) :
    (∀ i, runningEq X a u i = 0) ∧ (negaNorm q N).vecNorm u ≤ γ ↔
      laneDecide X.lay X.idx X.bits X.dk.cs X.key γ a (fun j => RqC.ofRq (u j)) = true := by
  rw [laneDecide_iff]
  simp only [RqC.toRq_ofRq,LaneAccRel]
  constructor
  · rintro ⟨h,norm⟩
    refine ⟨funext fun i => (Nega.cf (ZMod q) N).injective (funext fun j =>
      sub_eq_zero.mp (h (.inl (i,j)))),norm,sub_eq_zero.mp ?_⟩
    change residual X a u = 0
    apply (Nega.cf (ZMod q) N).injective
    rw [map_zero]
    exact funext fun j => h (.inr j)
  · rintro ⟨commit,norm,sat⟩
    have he : residual X a u = 0 := sub_eq_zero.mpr sat
    refine ⟨?_,norm⟩
    rintro (⟨i,j⟩|j)
    · simp only [runningEq,commit,sub_self]
    · simp only [runningEq,he,map_zero,Pi.zero_apply]

def weight (H : Trace X.types) (j : ℕ) : NegaQ q N :=
  let b := H.after (Fin.ofNat 64 j)
  RqC.toRq (laneChallenges X.xof ⟨X.pp,j,b.running,b.fresh.1,b.fresh.2⟩
    (H.proof (Fin.ofNat 64 (j+1)))).c

omit [Fact (NonSquare q r)] in
theorem weight_bound (H : Trace X.types) (h5 : 5 ≤ q) (j : ℕ) :
    (negaNorm q N).opNorm (weight X H j) ≤ N*2 :=
  negaOpNorm_le_of_mem (toRq_sampleChallenge_mem h5 _)

end

end ProtogaLattice.RoK.Batch

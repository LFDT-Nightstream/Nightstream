import ProtogaLattice.Proofs.History.Recovery.Base.Residual

/-! # Comparing a short fresh opening to the accepted folded witness before division -/

namespace ProtogaLattice.Exec.IVC.CheckpointBaseComparison
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame CheckpointBaseOpening Matrix
attribute [local instance] Circuit.fact_nonSquare_v1
variable (a : Application) (seed : List UInt8) (f : FoldClaim (a.lane seed).types)
local notation "c" => LaneIVC.foldChallenge (a.lane seed) f
local notation "N" => negaNorm Params.v1Modulus 64
set_option maxRecDepth 8000

def difference (w : (a.lane seed).types.FreshWitness) :=
  f.witness - (challenge (a.lane seed) f) • w

theorem short_or_kernel (w : (a.lane seed).types.FreshWitness)
    (accept : f.Accepted (a.scheme seed) (a.relation seed)) (initial : f.running.cm = 0)
    (opened : (a.lane seed).key *ᵥ w = f.fresh.1) (short : ∀ j, RqC.infNorm (w j) ≤ 1) :
    f.witness = c • w ∨ f.Extracted (a.relation seed) (.inr (difference a seed f w)) := by
  by_cases eqn : f.witness = c • w
  · exact Or.inl eqn
  right
  let W := fun j => RqC.toRq (f.witness j)
  let v := fun j => RqC.toRq (w j)
  let x := RqC.toRq c
  let A := (a.lane seed).key.map RqC.toRq
  have repr : (fun j => RqC.toRq (difference a seed f w j)) = W - x • v := by
    funext j
    exact (RqC.toRq_sub ..).trans (congrArg (_ - ·) (RqC.toRq_mul ..))
  change IsMSISSolution N A Params.v1.chainMSIS _
  rw [repr]
  obtain ⟨aff,bounded⟩ := HistoryFoldCollision.bounded_leaf a seed f accept
  have kernel : A *ᵥ W = x • (A *ᵥ v) := by
    rw [initial] at aff
    have vk : A *ᵥ v = fun i => RqC.toRq (f.fresh.1 i) := by
      funext i
      rw [← RqC.toRq_commit, RqC.commit_eq_mulVec, opened]
    rw [vk]
    refine aff.trans ?_
    funext i
    simp only [Pi.add_apply,Pi.zero_apply,RqC.toRq_zero,zero_add]
    rfl
  refine ⟨?_,by rw [mulVec_sub,mulVec_smul,kernel,sub_self],?_⟩
  · intro zero
    apply eqn
    funext j
    apply RqC.toRq_injective
    exact (congrFun (sub_eq_zero.mp zero) j).trans (RqC.toRq_mul ..).symm
  · have norm : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1 := (negaNorm Params.v1Modulus 64).vecNorm_le_iff.mpr (fun j => by
      simpa only [v,negaNorm_norm,← RqC.infNorm_eq_negaInfNorm] using short j)
    have scaled := vecNorm_smul_le_of_opNorm_le (Params.nega64ChallengeSet.opNorm_le _ (challenge_mem a seed f)) v
    exact ((negaNorm Params.v1Modulus 64).vecNorm_sub_le _ _).trans ((Nat.add_le_add bounded (scaled.trans (Nat.mul_le_mul_left _ norm))).trans (by decide))

theorem mismatch (w : (a.lane seed).types.FreshWitness)
    (accept : f.Accepted (a.scheme seed) (a.relation seed)) (initial : f.running.cm = 0)
    (opened : (a.lane seed).key *ᵥ w = f.fresh.1) (short : ∀ j, RqC.infNorm (w j) ≤ 1)
    (nz : RqC.toRq c ≠ 0) (different : recover a seed f ≠ w) :
    f.Extracted (a.relation seed) (.inr (difference a seed f w)) := by
  rcases short_or_kernel a seed f w accept initial opened short with line | report
  · exfalso
    apply different
    change Lane.AkitaTerminalPower.challengeInverse c • f.witness = w
    rw [line,smul_smul,mul_comm,CheckpointBaseOpening.inverse a seed f nz,one_smul]
  · exact report

end ProtogaLattice.Exec.IVC.CheckpointBaseComparison

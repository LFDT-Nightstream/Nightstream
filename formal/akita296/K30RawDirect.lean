import K30RawSolver

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.K30.Raw

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

theorem zero_mem : 0 ∈ Params.nega64ChallengeSet.C := by
  rw [Params.nega64ChallengeSet_C, mem_negaChallenges_iff (by decide)]
  intro j
  simp

theorem one_mem : 1 ∈ Params.nega64ChallengeSet.C := by
  rw [Params.nega64ChallengeSet_C, mem_negaChallenges_iff (by decide)]
  intro j
  simp only [Nega.cf_one]
  split <;> decide

theorem distinct_challenges : (0 : NegaQ Params.v1Modulus 64) ≠ 1 := by
  intro eq
  have h := congrArg (fun c => Nega.cf (ZMod Params.v1Modulus) 64 c 0) eq
  simp [Nega.cf_one] at h

theorem challenge_bound : Params.nega64ChallengeSet.T = 128 := rfl

attribute [local irreducible] Params.nega64ChallengeSet

variable (a : Application) (seed : List UInt8) (i : Input a seed)

theorem good_zero_running (ready : Ready a seed i) (running : i.pre.running.cm = 0)
    (nz : (actual a seed i).c ≠ 0) :
    Good a seed i.pre (actual a seed i, ⟨0, 0⟩) := by
  refine ⟨ready.1, ⟨zero_mem, ?_, ?_⟩, nz⟩
  · exact (negaNorm Params.v1Modulus 64).vecNorm_le_iff.mpr fun j => by
      simp [(negaNorm Params.v1Modulus 64).norm_zero]
  simp only [running, Matrix.mulVec_zero, Pi.zero_apply, RqC.toRq_zero, zero_smul, add_zero]
  rfl

theorem good_zero_fresh (ready : Ready a seed i) (fresh : i.pre.fresh.1 = 0) :
    Good a seed i.pre (⟨0, i.z⟩, ⟨1, i.z⟩) := by
  have image := ready.1.2.2
  have zero : (fun j => RqC.toRq (i.pre.fresh.1 j)) = 0 := by
    rw [fresh]
    exact funext fun _ => RqC.toRq_zero
  rw [zero, smul_zero, add_zero] at image
  refine ⟨⟨zero_mem, ready.1.2.1, ?_⟩, ⟨one_mem, ready.1.2.1, ?_⟩, distinct_challenges⟩ <;>
    rw [zero, smul_zero, add_zero] <;> exact image

noncomputable def direct (reply : Option Pair) : Option Pair := by
  classical
  exact if i.pre.running.cm = 0 ∧ (actual a seed i).c ≠ 0 then some (actual a seed i, ⟨0, 0⟩)
    else if i.pre.fresh.1 = 0 then some (⟨0, i.z⟩, ⟨1, i.z⟩)
    else reply

theorem direct_gap_iff (reply : Option Pair) :
    Gap a seed i (direct a seed i reply) ↔ Gap a seed i reply ∧
      ¬ (i.pre.running.cm = 0 ∧ (actual a seed i).c ≠ 0) ∧ i.pre.fresh.1 ≠ 0 := by
  unfold direct
  split
  · rename_i h
    exact ⟨fun g => (g.2 ⟨_, rfl, good_zero_running a seed i g.1 h.1 h.2⟩).elim,
      fun g => (g.2.1 h).elim⟩
  · rename_i h
    split
    · rename_i z
      exact ⟨fun g => (g.2 ⟨_, rfl, good_zero_fresh a seed i g.1 z⟩).elim,
        fun g => (g.2.2 z).elim⟩
    · rename_i z
      exact ⟨fun g => ⟨g, h, z⟩, And.left⟩

def ShortFresh (pre : Prefix a seed) (v : Unmix.Vector) : Prop :=
  (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1 ∧
  ((a.lane seed).key.map RqC.toRq) *ᵥ v = fun j => RqC.toRq (pre.fresh.1 j)

noncomputable def fromFresh (v : Unmix.Vector) : Pair := by
  classical
  exact (actual a seed i, if (actual a seed i).c = 0 then ⟨1, i.z + v⟩
    else ⟨0, i.z - (actual a seed i).c • v⟩)

theorem good_fromFresh (v : Unmix.Vector) (ready : Ready a seed i)
    (short : ShortFresh a seed i.pre v) : Good a seed i.pre (fromFresh a seed i v) := by
  have image := ready.1.2.2
  change ((a.lane seed).key.map RqC.toRq) *ᵥ i.z = _ at image
  unfold fromFresh
  split
  · rename_i zero
    rw [zero, zero_smul, add_zero] at image
    refine ⟨ready.1, ⟨one_mem, (vecNorm_add_le _ _).trans
      ((Nat.add_le_add ready.2 short.1).trans (by decide)), ?_⟩, zero.trans_ne distinct_challenges⟩
    simp only [Matrix.mulVec_add, image, short.2, one_smul]
  · rename_i nz
    have scale := vecNorm_smul_le_of_opNorm_le
      (Params.nega64ChallengeSet.opNorm_le _ ready.1.1) v
    have bounded := scale.trans (Nat.mul_le_mul_left _ short.1)
    rw [challenge_bound] at bounded
    refine ⟨ready.1, ⟨zero_mem, ((negaNorm Params.v1Modulus 64).vecNorm_sub_le _ _).trans
      ((Nat.add_le_add ready.2 bounded).trans (by decide)), ?_⟩, nz⟩
    simp only [Matrix.mulVec_sub, Matrix.mulVec_smul, image, short.2, add_sub_cancel_right,
      zero_smul, add_zero]

noncomputable def extend (reply : Option Unmix.Vector) : Option Pair :=
  direct a seed i (reply.map (fromFresh a seed i))

theorem extend_gap (reply : Option Unmix.Vector) (gap : Gap a seed i (extend a seed i reply)) :
    Ready a seed i ∧ ¬ (i.pre.running.cm = 0 ∧ (actual a seed i).c ≠ 0) ∧
      i.pre.fresh.1 ≠ 0 ∧ ¬ ∃ v, reply = some v ∧ ShortFresh a seed i.pre v := by
  obtain ⟨⟨ready, miss⟩, running, fresh⟩ := (direct_gap_iff a seed i _).mp gap
  refine ⟨ready, running, fresh, ?_⟩
  rintro ⟨v, rfl, short⟩
  exact miss ⟨_, rfl, good_fromFresh a seed i v ready short⟩

#audit_axioms ProtogaLattice.Akita.K30.Raw.zero_mem
#audit_axioms ProtogaLattice.Akita.K30.Raw.one_mem
#audit_axioms ProtogaLattice.Akita.K30.Raw.distinct_challenges
#audit_axioms ProtogaLattice.Akita.K30.Raw.challenge_bound
#audit_axioms ProtogaLattice.Akita.K30.Raw.good_zero_running
#audit_axioms ProtogaLattice.Akita.K30.Raw.good_zero_fresh
#audit_axioms ProtogaLattice.Akita.K30.Raw.direct
#audit_axioms ProtogaLattice.Akita.K30.Raw.direct_gap_iff
#audit_axioms ProtogaLattice.Akita.K30.Raw.ShortFresh
#audit_axioms ProtogaLattice.Akita.K30.Raw.fromFresh
#audit_axioms ProtogaLattice.Akita.K30.Raw.good_fromFresh
#audit_axioms ProtogaLattice.Akita.K30.Raw.extend
#audit_axioms ProtogaLattice.Akita.K30.Raw.extend_gap

end ProtogaLattice.Akita.K30.Raw

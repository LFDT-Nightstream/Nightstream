import K30RawDirect
import ProtogaLattice.Proofs.IVC.Scheme.Complete

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.K30.Change.Rom.Start

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

variable (a : Application) (seed : List UInt8) (ω : Fin (a.lane seed).ww → Fin Params.v1Modulus)

def ps : LaneIVC.ProverState (a.lane seed) :=
  (a.lane seed).proveStep (v1LaneLayout a.room seed a.block a.spans) 0 0
    ((a.lane seed).startState 0) ω

def acc : (a.lane seed).types.Running :=
  ((a.lane seed).fold (ps a seed ω)).2.acc

def pre : Raw.Prefix a seed :=
  ⟨0, (ps a seed ω).run.acc, (ps a seed ω).fresh, ((a.lane seed).fold (ps a seed ω)).1⟩

noncomputable def witness : Unmix.Vector :=
  fun j => RqC.toRq ((ps a seed ω).w j)

variable (spans : a.block.FitsSpans a.spans) (valid : (a.lane seed).valid 0 ω)

include spans valid in
theorem honest : LaneIVC.Honest Params.nega64ChallengeSet 0 1 (ps a seed ω) :=
  LaneIVC.proveStep_zero_honest (X := a.lane seed) (le_refl 2) Params.nega64ChallengeSet
    (v1LaneLayout a.room seed a.block a.spans)
    (Circuit.laneFprime_v1_encodes a.room seed a.block a.spans a.fits spans).2.2 0 ω valid

include spans valid in
theorem short : Raw.ShortFresh a seed (pre a seed ω) (witness a seed ω) := by
  have h := honest a seed ω spans valid
  refine ⟨(negaNorm Params.v1Modulus 64).vecNorm_le_iff.mpr fun j => ?_, ?_⟩
  · rw [negaNorm_norm, witness, ← RqC.infNorm_eq_negaInfNorm]
    exact h.norm j
  · change ((a.lane seed).key.map RqC.toRq) *ᵥ (fun j => RqC.toRq ((ps a seed ω).w j)) =
      fun j => RqC.toRq ((ps a seed ω).fresh.1 j)
    funext j
    rw [← RqC.toRq_commit, RqC.commit_eq_mulVec, h.fresh]

private theorem challenge_mem : ∀ x ∈ negaChallenges Params.v1Modulus 64 2,
    x ∈ Params.nega64ChallengeSet.C := by
  rw [Params.nega64ChallengeSet_C]
  exact fun _ h => h

include spans valid in
theorem verify :
    (a.scheme seed).verify (a.scheme seed).key 0 (ps a seed ω).run.acc (ps a seed ω).fresh
      ((a.lane seed).fold (ps a seed ω)).1 = some (acc a seed ω) :=
  (LaneIVC.fold_honest (X := a.lane seed) (by decide) (by decide) le_rfl (le_refl 2)
    Params.nega64ChallengeSet challenge_mem 0 (honest a seed ω spans valid) le_rfl
    (by change 1 ≤ 64; decide)).1

variable (ω' : Fin (a.lane seed).ww → Fin Params.v1Modulus)

def second : LaneIVC.ProverState (a.lane seed) :=
  (a.lane seed).proveStep (v1LaneLayout a.room seed a.block a.spans) 0 1 (ps a seed ω) ω'

theorem second_acc : (second a seed ω ω').run.acc = acc a seed ω := rfl

include spans valid in
theorem second_honest (next : (a.lane seed).valid (ps a seed ω).zi ω') :
    LaneIVC.Honest Params.nega64ChallengeSet 0 2 (second a seed ω ω') :=
  LaneIVC.proveStep_honest (X := a.lane seed) (by decide) (by decide) le_rfl (le_refl 2)
    Params.nega64ChallengeSet challenge_mem (by change 64 < Params.v1Modulus; decide)
    (v1LaneLayout a.room seed a.block a.spans)
    (Circuit.laneFprime_v1_encodes a.room seed a.block a.spans a.fits spans).2.2 0
    (honest a seed ω spans valid) le_rfl (by change 1 < 64; decide) ω' next

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Start.ps
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Start.acc
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Start.pre
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Start.witness
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Start.honest
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Start.short
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Start.verify
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Start.second
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Start.second_acc
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Start.second_honest

end ProtogaLattice.Akita.K30.Change.Rom.Start

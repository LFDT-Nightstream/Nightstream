import K30RomGate
import K30FreshHonest

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom.Gate

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC Classical
open scoped Matrix BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 Fresh.pointSpace

noncomputable section

variable (a : Application) (seed : List UInt8) (ω ω' : Advice a seed)
  {Root Proof Link : Type} (P : Fresh.PCS.Commitment Root Proof Link) (scope : Fresh.Scope)

local notation "s₂" => Start.second a seed ω ω'
local notation "C" => Fresh.scopedTest (Fresh.PCS.test P) scope

def terminal : (a.lane seed).types.Running := ((a.lane seed).fold s₂).2.acc

def opening : Unmix.Vector := fun j => RqC.toRq ((s₂).w j)

def honest (h : Table Root Proof Link) : Extra a seed Root Proof Link :=
  ⟨(s₂).fresh, Point.round a seed ((a.lane seed).fold s₂).1,
    Fresh.honest C (Fresh.key a seed) (opening a seed ω ω') h⟩

def probes (h : Table Root Proof Link) : ℕ :=
  Fresh.Search.probes (Fresh.trial C (Fresh.key a seed) (opening a seed ω ω')) h

private theorem short (ok : LaneIVC.Honest Params.nega64ChallengeSet 0 2 s₂) :
    Fresh.Short a seed (Fresh.target a seed (s₂).fresh) (opening a seed ω ω') := by
  refine ⟨(negaNorm Params.v1Modulus 64).vecNorm_le_iff.mpr fun j => ?_, ?_⟩
  · rw [negaNorm_norm, opening, ← RqC.infNorm_eq_negaInfNorm]
    exact ok.norm j
  · unfold Fresh.key opening Fresh.target
    funext j
    rw [← RqC.toRq_commit, RqC.commit_eq_mulVec, ok.fresh]

private theorem pin (ok : LaneIVC.Honest Params.nega64ChallengeSet 0 2 s₂)
    (h : Table Root Proof Link) :
    (terminal a seed ω ω').r 0 =
      Frame.value a seed 1 (latest a seed ω (honest a seed ω ω' P scope h)) := by
  have mem : ∀ x ∈ negaChallenges Params.v1Modulus 64 2,
      x ∈ Params.nega64ChallengeSet.C := by
    rw [Params.nega64ChallengeSet_C]
    exact fun _ hx => hx
  have verified := Point.verified a seed 1 (s₂).run.acc (s₂).fresh ((a.lane seed).fold s₂).1
    (terminal a seed ω ω') (LaneIVC.fold_honest (X := a.lane seed) (by decide) (by decide)
      le_rfl (le_refl 2) Params.nega64ChallengeSet mem 0 ok (by decide) (by change 2 ≤ 64; decide)).1
  rw [Start.second_acc] at verified
  unfold Frame.value latest honest
  dsimp only
  exact verified

variable [Finite Root] [Finite Proof] [Finite Link]

theorem complete (spans : a.block.FitsSpans a.spans) (valid : (a.lane seed).valid 0 ω)
    (next : (a.lane seed).valid (Start.ps a seed ω).zi ω') :
    (𝔼 h, if check a seed ω P scope h (terminal a seed ω ω') (honest a seed ω ω' P scope h)
      then (0 : ℝ) else 1) ≤ 1 / 2 ^ 28 := by
  have ok := Start.second_honest a seed ω spans valid ω' next
  obtain ⟨small, eq⟩ := short a seed ω ω' ok
  have bound := Fresh.honest_complete C (Fresh.key a seed) (opening a seed ω ω') small
  refine le_trans (le_of_eq ?_) bound
  refine Finset.expect_congr (congrArg (@Finset.univ _) (Subsingleton.elim _ _)) ?_
  intro h _
  simp only [check, register a seed ω spans valid, pin a seed ω ω' P scope ok h, true_and]
  rw [eq]
  rfl

theorem honest_cost :
    (𝔼 h, (probes a seed ω ω' P scope h : ℝ)) ≤ 2 ^ 24 ∧
    (∀ h, probes a seed ω ω' P scope h ≤ 2 ^ 29) := by
  have bound := Fresh.honest_cost C (Fresh.key a seed) (opening a seed ω ω')
  refine ⟨le_trans (le_of_eq ?_) bound.1, bound.2⟩
  exact Finset.expect_congr (congrArg (@Finset.univ _) (Subsingleton.elim _ _)) fun _ _ => rfl

end
end ProtogaLattice.Akita.K30.Change.Rom.Gate

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.terminal
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.opening
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.honest
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.probes
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.complete
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Gate.honest_cost

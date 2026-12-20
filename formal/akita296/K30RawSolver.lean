import K30Raw

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.K30.Raw

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Exec.IVC.AdaptiveFoldGame.HistoryFoldCollision
open Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.nega64ChallengeSet

variable (a : Application) (seed : List UInt8) (pre : Prefix a seed) (r : Pair)

def Kernel (d : Unmix.Vector) : Prop :=
  IsMSISSolution (negaNorm Params.v1Modulus 64) ((a.lane seed).key.map RqC.toRq)
    Params.v1.chainMSIS d

theorem unit (good : Good a seed pre r) : IsUnit (r.1.c - r.2.c) :=
  Params.nega64ChallengeSet.isUnit_sub _ good.1.1 _ good.2.1.1 good.2.2

theorem line_or_kernel (p : Point) (good : Good a seed pre r) (valid : Valid a seed pre p) :
    delta r p = 0 ∨ Kernel a seed (delta r p) := by
  rcases three_openings Params.nega64ChallengeSet ((a.lane seed).key.map RqC.toRq) 16384
    good.1.1 good.2.1.1 valid.1 good.1.2.2 good.2.1.2.2 valid.2.2
    good.1.2.1 good.2.1.2.1 valid.2.1 with zero | ⟨nz, ker, bound⟩
  · exact .inl zero
  · exact .inr ⟨nz, ker, bound.trans radius⟩

theorem line (p : Point) (good : Good a seed pre r) (zero : delta r p = 0) :
    p.z = (openings r).1 + p.c • (openings r).2 :=
  (on_line _ _ p.c r.1.z r.2.z p.z (unit a seed pre r good)).mp zero

theorem binding (s : Pair) (good : Good a seed pre r) (other : Good a seed pre s) :
    openings r = openings s ∨ Kernel a seed (delta r s.1) ∨ Kernel a seed (delta r s.2) := by
  rcases line_or_kernel a seed pre r s.1 good other.1 with left | ker
  · rcases line_or_kernel a seed pre r s.2 good other.2.1 with right | ker
    · have hx := line a seed pre r s.1 good left
      have hy := line a seed pre r s.2 good right
      have hv : (openings s).2 = (openings r).2 := by
        change Ring.inverse (s.1.c - s.2.c) • (s.1.z - s.2.z) = _
        rw [hx, hy, add_sub_add_left_eq_sub, ← sub_smul, smul_smul,
          Ring.inverse_mul_cancel _ (unit a seed pre s other), one_smul]
      left
      refine Prod.ext ?_ hv.symm
      change (openings r).1 = s.1.z - s.1.c • (openings s).2
      rw [hv, hx, add_sub_cancel_right]
    · exact .inr (.inr ker)
  · exact .inr (.inl ker)

variable (f : FoldClaim (a.lane seed).types)

theorem ready_of_accepted (accepted : f.Accepted (a.scheme seed) (a.relation seed)) :
    Ready a seed (input a seed f) := by
  obtain ⟨eqn, small⟩ := accepted_leaf a seed f accepted
  have norm : (negaNorm Params.v1Modulus 64).vecNorm (input a seed f).z ≤ 16256 := by
    refine small.trans ?_
    change 8192 + (64 - (f.folds + 1)) * 128 ≤ 16256
    omega
  refine ⟨⟨challenge_mem a seed f, norm.trans (by decide), ?_⟩, norm⟩
  simp only [Fin.sum_univ_one, Fin.cons_zero, Fin.cons_succ] at eqn
  exact eqn

noncomputable def solve (pull : Project a seed) : Walk.Solver (a.lane seed).types := by
  classical
  exact fun g =>
    let i := input a seed g
    match pull i with
    | none => none
    | some pair =>
      if Good a seed i.pre pair then
        let d := delta pair (actual a seed i)
        if d = 0 then some (asOpening (openings pair))
        else some (.inr (fun j => RqC.ofRq (d j)))
      else none

theorem classify (pull : Project a seed) (accepted : f.Accepted (a.scheme seed) (a.relation seed))
    (miss : ∀ ans, solve a seed pull f = some ans → ¬ f.Extracted (a.relation seed) ans) :
    Gap a seed (input a seed f) (pull (input a seed f)) ∨
      ∃ r, pull (input a seed f) = some r ∧ Root a seed («prefix» a seed f) r := by
  have ready := ready_of_accepted a seed f accepted
  let i := input a seed f
  by_cases success : ∃ r, pull i = some r ∧ Good a seed i.pre r
  · obtain ⟨pair, reply, good⟩ := success
    rcases line_or_kernel a seed i.pre pair (actual a seed i) good ready.1 with zero | ker
    · have opens : Unmix.Opens a seed f (openings pair).2 :=
        (interpolate_open _ (unit a seed i.pre pair good) good.1.2.2 good.2.1.2.2).2
      have eqn := line a seed i.pre pair (actual a seed i) good zero
      have same : Unmix.pair a seed f (openings pair).2 = openings pair := by
        refine Prod.ext ?_ rfl
        change (actual a seed i).z - (actual a seed i).c • (openings pair).2 = _
        rw [eqn, add_sub_cancel_right]
      have failed := miss (asOpening (openings pair)) (by
        simp only [solve, show input a seed f = i from rfl, reply, ite_eq_left good, ite_eq_left zero])
      have hit := Unmix.extract a seed f _ accepted opens
      unfold Unmix.Hit at hit
      rw [same] at hit
      exact .inr ⟨pair, reply, good, hit.resolve_left failed⟩
    · let d := delta pair (actual a seed i)
      refine False.elim (miss (.inr (fun j => RqC.ofRq (d j))) ?_ ?_)
      · simp only [solve, show input a seed f = i from rfl, reply, ite_eq_left good, ite_eq_right ker.1, d]
      · change IsMSISSolution _ _ Params.v1.chainMSIS (fun j => RqC.toRq (RqC.ofRq (d j)))
        simp only [RqC.toRq_ofRq]
        exact ker
  · exact .inl ⟨ready, success⟩

#audit_axioms ProtogaLattice.Akita.K30.Raw.Kernel
#audit_axioms ProtogaLattice.Akita.K30.Raw.unit
#audit_axioms ProtogaLattice.Akita.K30.Raw.line_or_kernel
#audit_axioms ProtogaLattice.Akita.K30.Raw.line
#audit_axioms ProtogaLattice.Akita.K30.Raw.binding
#audit_axioms ProtogaLattice.Akita.K30.Raw.ready_of_accepted
#audit_axioms ProtogaLattice.Akita.K30.Raw.solve
#audit_axioms ProtogaLattice.Akita.K30.Raw.classify

end ProtogaLattice.Akita.K30.Raw

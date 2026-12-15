import K30FreshAttach

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

attribute [local instance] cubeOrder pointSpace
attribute [local irreducible] Application.lane

namespace Lane
open ChangeLane

variable {Root Proof Link K : Type} {m : ℕ} [Field K] {r : Change.Programs}
    (D : Setup Root Proof Link K m) (b : Model r Root Proof Link (D.acc 0)) (c : Fin 4)
    (s : Seed)
    (f : BaseFold r c s) (v : Unmix.Vector)

variable [DecidableEq K]

def lifted (h : H Root Proof Link) : Prop :=
  ∀ (a : Curve.State K m) (M : Randomness K m), Curve.accepts (D.oracle M h) a →
    let g := attach D b c s f v a
    ∃ z, g.run h (D.oracle M h) = some z ∧ project D b c s z = f ∧ z.running.2 = a ∧
      z.folded.2 ≠ none ∧ z.Accepted (verifier D b c s) (relationsAt D b c s h M) ∧
      read D b c s (g.queries h (D.oracle M h)) z = v

theorem lift_of_round_trip (h : H Root Proof Link) (valid : baseAccepted r c s f)
    (same : key (app r s c) (List.ofFn s) *ᵥ v = baseImage r c s f)
    (round : Local.roundTrip D (b.pcs s c) (s, c) (key (app r s c) (List.ofFn s)) v h) :
    lifted D b c s f v h := by
  intro a M ok
  obtain ⟨u, out, image, prior, accept, recovered⟩ := round a M ok
  have target := image.trans same
  obtain ⟨result, log⟩ := attach_run D b c s f v a h M
  refine ⟨extend D b c s f u, ?_, project_extend D b c s f u, prior, ?_,
    extend_accepted D b c s f h M valid u target accept, ?_⟩
  · rw [result, out]
    rfl
  · change u.next ≠ none
    have step := accept.1.2
    intro empty
    rw [empty] at step
    unfold Compact.update at step
    split_ifs at step
    simp [Compact.output] at step
  · rw [log]
    rw [target] at recovered
    exact recovered

theorem lift_bound [Finite Root] [Finite Proof] [Finite Link]
    (small : m ≤ 3 * 2 ^ 16) (valid : baseAccepted r c s f)
    (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1)
    (same : key (app r s c) (List.ofFn s) *ᵥ v = baseImage r c s f) :
    chance (fun h => ¬ lifted D b c s f v h) ≤ 5 / 2 ^ 28 := by
  refine le_trans (chance_mono ?_)
    (Local.round_trip D (b.pcs s c) (s, c) (key (app r s c) (List.ofFn s)) v small short)
  exact fun h failed round => failed (lift_of_round_trip D b c s f v h valid same round)

end Lane

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.lifted
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.lift_of_round_trip
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.lift_bound

import K30FreshLoss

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

attribute [local instance] cubeOrder
attribute [local instance] pointSpace

namespace Lane

open ChangeLane

variable {Root Proof Link K : Type} {m : ℕ} [Field K] {r : Change.Programs}
    (D : Setup Root Proof Link K m) (b : Model r Root Proof Link (D.acc 0)) (c : Fin 4)

variable (s : Seed) (k : Fin 2)

abbrev Query (Root Proof Link K : Type) (m : ℕ) :=
  Point (PCS.Tag Root Link) (Proof × Proof) ⊕ Wire K m

abbrev Fold := FoldClaim (types b.register s c)

def project (f : Fold D b c s) : FoldClaim (Change.Fold.LaneTypes r c s) :=
  original (D.acc 0) (scopedTest (PCS.test (b.pcs s c)) (s, c)) (app r s c) (List.ofFn s) f

def recover [DecidableEq K] (xs : List (Query Root Proof Link K m)) (f : Fold D b c s) :
    Unmix.Vector :=
  (base D b c s).recover (D.log xs) f

variable (t : Producer D b c s) (h : H Root Proof Link) (M : Randomness K m)

theorem position (f : Fold D b c s) (hit : (trial D b c s t h M).reached 2 k.val h f) :
    (∃ z, t.run h (D.oracle M h) = some z ∧ z.1.steps = 3) ∧
      f.folds = k.val ∧ f.proof.2.1.root.1 = (s, c) := by
  have valid := (trial D b c s t h M).reached_accepted 2 k.val h f hit
  obtain ⟨_, adm, _⟩ := accepted_split _ _ _ _ _ _ _ _ valid.2.2
  refine ⟨?_, valid.1, receipt_scope (PCS.test (b.pcs s c)) (s, c) _ _ _ adm⟩
  obtain ⟨z, output, _⟩ := hit
  let z' : Path (types b.register s c) := z
  have out : admitted D b c s (t.run h (D.oracle M h)) = some z' :=
    (original_output D b c s t h M).symm.trans output
  rw [admitted, Option.filter_eq_some_iff] at out
  exact ⟨z', out.1, eq_of_beq out.2⟩

theorem opens [DecidableEq K] (f : Fold D b c s)
    (hit : (trial D b c s t h M).reached 2 k.val h f)
    (outside : ¬ (trial D b c s t h M).failure 2 k.val h) :
    let g := project D b c s f
    let v := recover D b c s (t.queries h (D.oracle M h)) f
    let a := app r s c
    let seed := List.ofFn s
    let i := Raw.input a seed g
    g.Accepted (a.scheme seed) (a.relation seed) ∧
      Raw.ShortFresh a seed i.pre v ∧ Raw.Good a seed i.pre (Raw.fromFresh a seed i v) := by
  have good := ((trial D b c s t h M).outside 2 k.val h f hit outside).2
  rw [original_log D b c s t h M] at good
  exact good

theorem unique_or_msis [DecidableEq K] (f : Fold D b c s)
    (hit : (trial D b c s t h M).reached 2 k.val h f)
    (outside : ¬ (trial D b c s t h M).failure 2 k.val h) (other : Unmix.Vector)
    (valid : Raw.ShortFresh (app r s c) (List.ofFn s)
      (Raw.input (app r s c) (List.ofFn s) (project D b c s f)).pre other) :
    let v := recover D b c s (t.queries h (D.oracle M h)) f
    v = other ∨ IsMSISSolution (negaNorm Params.v1Modulus 64)
      (key (app r s c) (List.ofFn s)) 2 (v - other) := by
  have good := (trial D b c s t h M).unique_or_msis h 2 k.val f hit outside other valid
  rw [original_log D b c s t h M] at good
  exact good

end Lane

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.Query
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.Fold
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.project
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.recover
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.position
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.opens
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Lane.unique_or_msis

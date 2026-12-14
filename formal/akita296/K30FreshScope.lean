import K30FreshTrace

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open Classical

abbrev Seed := Fin 32 → UInt8
abbrev Scope := Seed × Fin 4
abbrev BoundRoot (Root : Type) := Scope × Root

variable {Root Proof : Type}

def scopedTest (C : Test Root Proof) (id : Scope) : Test (BoundRoot Root) Proof where
  commit A w := (id, C.commit A w)
  prove := C.prove
  check A V c x y p := decide (c.1 = id) && C.check A V c.2 x y p
  complete A w x := by simp [C.complete]

theorem valid_scoped (C : Test Root Proof) (id : Scope) (A : Key)
    (p : Point (BoundRoot Root) Proof) :
    valid (scopedTest C id) A p ↔ p.1.2.1 = id ∧ valid C A ((p.1.1, p.1.2.2), p.2) := by
  simp only [valid, scopedTest, Bool.and_eq_true, decide_eq_true_eq, point, values]

theorem receipt_scope (C : Test Root Proof) (id : Scope) (A : Key) (V : Image)
    (r : Receipt (BoundRoot Root) Proof) (ok : admissible (scopedTest C id) A V r) :
    r.root.1 = id :=
  ((valid_scoped C id A (points V r 0)).mp (ok.2 0).1).1

theorem scope_rejects (C C' : Test Root Proof) (id id' : Scope) (ne : id ≠ id')
    (A A' : Key) (V V' : Image) (r : Receipt (BoundRoot Root) Proof)
    (ok : admissible (scopedTest C id) A V r) :
    ¬ admissible (scopedTest C' id') A' V' r := by
  intro ok'
  exact ne ((receipt_scope _ _ _ _ _ ok).symm.trans (receipt_scope _ _ _ _ _ ok'))

theorem ticket_scope (C : Test Root Proof) (id : Scope) (A : Key) (V : Image)
    (r : Receipt (BoundRoot Root) Proof) (ok : admissible (scopedTest C id) A V r)
    (p : Point (BoundRoot Root) Proof) (hp : p ∈ keys V r) :
    p.1.2.1 = id ∧ p.1.1 = V := by
  obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hp
  exact ⟨receipt_scope C id A V r ok, rfl⟩

theorem rekey_disjoint (C C' : Test Root Proof) (id id' : Scope) (A A' : Key)
    (V V' : Image) (r r' : Receipt (BoundRoot Root) Proof)
    (ok : admissible (scopedTest C id) A V r)
    (ok' : admissible (scopedTest C' id') A' V' r')
    (ne : id ≠ id' ∨ V ≠ V') : List.Disjoint (keys V r) (keys V' r') := by
  intro p hp hp'
  have t := ticket_scope C id A V r ok p hp
  have t' := ticket_scope C' id' A' V' r' ok' p hp'
  exact ne.elim (fun e => e (t.1.symm.trans t'.1)) (fun e => e (t.2.symm.trans t'.2))

theorem direct_requires_oracle (p : Point Root Proof) :
    ¬ DeferredUpdate (direct Root Proof) := by
  intro static
  have same := congrFun (congrFun (congrFun (static (fun _ => 0) (fun _ => 1)) ()) [p]) ()
  simp [direct] at same

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.scopedTest
#audit_axioms ProtogaLattice.Akita.K30.Fresh.valid_scoped
#audit_axioms ProtogaLattice.Akita.K30.Fresh.receipt_scope
#audit_axioms ProtogaLattice.Akita.K30.Fresh.scope_rejects
#audit_axioms ProtogaLattice.Akita.K30.Fresh.ticket_scope
#audit_axioms ProtogaLattice.Akita.K30.Fresh.rekey_disjoint
#audit_axioms ProtogaLattice.Akita.K30.Fresh.direct_requires_oracle

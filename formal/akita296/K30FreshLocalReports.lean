import K30FreshLocal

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

namespace Local

open Lane

variable {Root Proof Link K : Type} {m : ℕ} [Field K] (D : Setup Root Proof Link K m)

variable (P : Pcs Root Proof Link) (id : Scope) (A : Key) (t : Algorithm D)
    (h : H Root Proof Link) (M : Randomness K m)

def output : Packet D := t.run h (D.oracle M h)

def packetLog : Transcript Root Proof Link K m := t.queries h (D.oracle M h)

def rare : Prop :=
  Fresh.rare (scopedTest (PCS.test P) id) A (t.record D.decode feature h M) (request D) h

def miss (opener : Extractor Root Proof Link K m) : Prop :=
  ∃ p, output D t h M = some p ∧ accepts D P id A p (D.oracle M h) ∧
    ¬ solves A p.image (opener (packetLog D t h M) p.image p.receipt)

def fixed : Prop :=
  ∃ p, output D t h M = some p ∧ fixedConflict D p (D.oracle M h)

def agreement : Prop :=
  ∃ p, output D t h M = some p ∧ agreementAt D p (D.oracle M h)

variable [DecidableEq K]

def evidence (p : Presentation D) :=
  Fresh.record (scopedTest (PCS.test P) id) A (D.log (packetLog D t h M)) p.image p.receipt

def reported (bad : Header (PCS.Tag Root Link) → Finset (PCS.Input Root Proof Link) → Prop) :
    Prop :=
  ∃ p, output D t h M = some p ∧
    let e := evidence D P id A t h M p
    bad e.1 e.2

def doubleAnswer := reported D P id A t h M (PCS.duplicates P)
def rebind := reported D P id A t h M (PCS.altered P)
def linear := reported D P id A t h M (fun g s => PCS.mismatch P g s A)

theorem recorded :
    let y := t.record D.decode feature h M
    y.run h = output D t h M ∧ y.queries h = D.log (packetLog D t h M) :=
  ⟨observed_run _ _ h, (observed_queries _ _ h).trans (D.transcript M t h)⟩

theorem classify (bad : miss D P id A t h M (extract D P id A)) :
    fixed D t h M ∨ agreement D t h M ∨ rare D P id A t h M ∨
      doubleAnswer D P id A t h M ∨ rebind D P id A t h M ∨ linear D P id A t h M := by
  obtain ⟨p, emitted, ok, failure⟩ := bad
  rcases verify D P id A p h M ok with collision | agree | ⟨_, hit⟩
  · exact .inl ⟨p, emitted, collision⟩
  · exact .inr (.inl ⟨p, emitted, agree⟩)
  right
  right
  let y := t.record D.decode feature h M
  let C := scopedTest (PCS.test P) id
  have seen : request D (y.run h) = some (p.image, p.receipt) :=
    congrArg (request D) ((recorded D t h M).1.trans emitted)
  have log : y.queries h = D.log (packetLog D t h M) := (recorded D t h M).2
  have fail : missing C A y (request D) h := by
    refine ⟨p.image, p.receipt, seen, ok.1.1, hit, ?_⟩
    rw [log]
    exact failure
  have rep : report C A y (request D) h = some (evidence D P id A t h M p) := by
    rw [report, seen, log]
    rfl
  have found : let e := evidence D P id A t h M p
      Fresh.rare C A y (request D) h ∨ ambiguous C A e.1 e.2 ∨ inconsistent C A e.1 e.2 := by
    rcases Fresh.classify C A y (request D) h fail with lucky | ⟨d, hd, amb⟩ | ⟨d, hd, inc⟩
    · exact .inl lucky
    · obtain rfl := Option.some.inj (rep.symm.trans hd)
      exact .inr (.inl amb)
    · obtain rfl := Option.some.inj (rep.symm.trans hd)
      exact .inr (.inr inc)
  rcases found with lucky | trouble
  · exact .inl lucky
  right
  rcases PCS.evidence P _ _ id _ trouble with two | altered | clash
  · exact .inl ⟨p, emitted, two⟩
  · exact .inr (.inl ⟨p, emitted, altered⟩)
  · exact .inr (.inr ⟨p, emitted, clash⟩)

end Local

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.output
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.packetLog
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.rare
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.miss
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.fixed
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.agreement
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.evidence
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.reported
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.doubleAnswer
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.rebind
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.linear
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.recorded
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Local.classify

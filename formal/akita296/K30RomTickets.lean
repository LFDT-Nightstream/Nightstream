import K30FreshEvidence
import K30FreshRisk

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom.Tickets

open Fresh

noncomputable section

variable {Root Proof Link : Type} (P : PCS.Commitment Root Proof Link) (scope : Scope) (A : Key)
  (h : Oracle (PCS.Tag Root Link) (Proof × Proof)) (log : List (PCS.Input Root Proof Link))
  (V : Image) (receipt : Receipt (PCS.Tag Root Link) (Proof × Proof))

def evidence : Evidence (PCS.Tag Root Link) (Proof × Proof) :=
  record (scopedTest (PCS.test P) scope) A log V receipt

def sparse : Prop :=
  admissible (scopedTest (PCS.test P) scope) A V receipt ∧ paid h V receipt ∧
    (evidence P scope A log V receipt).2.card < 3 * Width

theorem solve_or_report (adm : admissible (scopedTest (PCS.test P) scope) A V receipt)
    (ok : paid h V receipt) :
    solves A V (opener (scopedTest (PCS.test P) scope) A log V receipt) ∨
    sparse P scope A h log V receipt ∨
    let e := evidence P scope A log V receipt
    PCS.duplicates P e.1 e.2 ∨ PCS.altered P e.1 e.2 ∨ PCS.mismatch P e.1 e.2 A := by
  rcases lt_or_ge (evidence P scope A log V receipt).2.card (3 * Width) with small | large
  · exact .inr (.inl ⟨adm, ok, small⟩)
  have result := extract_or_report (scopedTest (PCS.test P) scope) A (V, receipt.root)
    (log ++ keys V receipt) large
  rcases or_assoc.mpr result with bad | success
  · exact .inr (.inr (PCS.evidence P _ _ scope A bad))
  · exact .inl success

theorem sparse_le [Finite Root] [Finite Proof] [Finite Link] {Out : Type}
    (p : Program (PCS.Tag Root Link) (Proof × Proof) Out)
    (select : Out → Request (PCS.Tag Root Link) (Proof × Proof))
    {q : ℕ} (bounded : p.QueryBound q) (budget : q + 16 ≤ 2 ^ 40) :
    chance (fun h => sparse P scope A h (p.queries h)
      (select (p.run h)).1 (select (p.run h)).2) ≤ 1 / 2 ^ 26 := by
  let C := scopedTest (PCS.test P) scope
  refine le_trans (chance_mono ?_) (rare_le C A p (fun o => some (select o)) bounded budget)
  rintro h ⟨adm, ok, small⟩
  exact rare_of_small C A p (fun o => some (select o)) h _ _ rfl adm ok small

end
end ProtogaLattice.Akita.K30.Change.Rom.Tickets

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Tickets.evidence
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Tickets.sparse
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Tickets.solve_or_report
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Tickets.sparse_le

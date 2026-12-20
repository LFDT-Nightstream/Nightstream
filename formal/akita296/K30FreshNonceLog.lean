import K30FreshNonceLink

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
attribute [local irreducible] Fresh.encode

namespace Nonce

open Lane NightstreamFPrime.Spec.RandomOracle

variable {Root Proof Link K : Type} {m : ℕ} [Field K]
    (D : Setup Root Proof (Value × Link) K m)
    (P : Local.Pcs Root Proof Link) (id : Scope) (A : Key)

variable (v : Unmix.Vector) (n : Value) (h : H Root Proof (Value × Link))
    (prior : Curve.State K m) (M : Randomness K m)

abbrev Log (Root Proof Link K : Type) (m : ℕ) :=
  Local.Transcript Root Proof (Value × Link) K m

theorem other (k : Value) (ne : n ≠ k) :
    clean tag (Local.packetLog D (Local.prove D (wrap P n) id A v prior) h M) k := by
  intro x hx
  rw [Local.ticket_log] at hx
  rw [entries D P id A v n h x hx]
  exact ne

variable [DecidableEq K]

theorem read_on (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1)
    (ok : Local.enough D (wrap P n) id A v h)
    (xs ys : Log Root Proof Link K m) (before : clean tag xs n) (after : clean tag ys n) :
    let t := Local.prove D (wrap P n) id A v prior
    let log := xs ++ Local.packetLog D t h M ++ ys
    Local.recover D (wrap P 0) id A log (A *ᵥ v) (Local.receipt (wrap P n) id A v h) = v := by
  let C := scopedTest (PCS.test (wrap P n)) id
  let V := A *ᵥ v
  let r := Local.receipt (wrap P n) id A v h
  let t := Local.prove D (wrap P n) id A v prior
  let log := xs ++ Local.packetLog D t h M ++ ys
  have eq : (Fresh.record C A (log.filterMap Sum.getLeft?) V r).2 =
      (Fresh.record C A ((Local.ticketRun D (wrap P n) id A v).queries h) V r).2 := by
    ext x
    simp only [Fresh.record, mem_collect, log, t, List.filterMap_append,
      Local.ticket_log, List.mem_append]
    by_cases key : x.1 = (V, r.root)
    · have idn : tag x = n := by
        unfold tag
        rw [key]
        rfl
      have left : x ∉ xs.filterMap Sum.getLeft? := fun hx => before x hx idn
      have right : x ∉ ys.filterMap Sum.getLeft? := fun hx => after x hx idn
      simp only [left, right, false_or, or_false]
    · simp only [key, and_false]
  dsimp only
  rw [← fixed_reader D P id A n]
  apply Local.use_candidate D (wrap P n) id A v _ _ _ ⟨short, rfl⟩
  rw [Local.candidate, Fresh.opener, eq]
  exact Direct.chosen C A v short _ _ h (Local.ticket_output D (wrap P n) id A v h)
    (Local.ticket_entries D (wrap P n) id A v h) ok.1 ok.2

attribute [local irreducible] Fresh.honest Tree.gather

def retained (xs : Log Root Proof Link K m) : Prop :=
  ∀ (a : Curve.State K m) (N : Randomness K m) (ys : Log Root Proof Link K m),
    Curve.accepts (D.oracle N h) a → clean tag ys n →
    let t := Local.prove D (wrap P n) id A v a
    let log := xs ++ Local.packetLog D t h N ++ ys
    ∃ u, Local.output D t h N = some u ∧ u.image = A *ᵥ v ∧ u.prior = a ∧
      u.next ≠ none ∧ Local.accepts D (wrap P 0) id A u (D.oracle N h) ∧
      Local.recover D (wrap P 0) id A log u.image u.receipt = v

theorem retain (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1)
    (ok : Local.enough D (wrap P n) id A v h)
    (xs : Log Root Proof Link K m) (before : clean tag xs n) : retained D P id A v n h xs := by
  intro a N ys old after
  refine ⟨Local.proof D (wrap P n) id A v a h N, Local.run .., ?_, ?_, ?_,
    (fixed_check D P id A n _ _).mp (Local.accepts_proof D _ id A v a h N short old ok.1), ?_⟩
  · simp only [Local.proof, Local.assemble]
  · simp only [Local.proof, Local.assemble]
  · simp only [Local.proof, Local.assemble, Compact.output, ne_eq, reduceCtorEq, not_false_eq_true]
  · simp only [Local.proof, Local.assemble]
    exact read_on D P id A v n h a N short ok xs ys before after

end Nonce

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.Log
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.other
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.read_on
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.retained
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.retain

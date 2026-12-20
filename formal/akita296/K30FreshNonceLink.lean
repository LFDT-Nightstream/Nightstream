import K30FreshNonceTape
import K30FreshRoundTrip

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

def wrap (n : Value) : Local.Pcs Root Proof (Value × Link) where
  commit := P.commit
  prove := P.prove
  verify := P.verify
  complete := P.complete
  link L w := (n, P.link L w)
  verifyMap L root a proof := P.verifyMap L root a proof.2
  completeMap := P.completeMap

def tag (p : PCS.Input Root Proof (Value × Link)) : Value := p.1.2.2.2.2.1

theorem fixed_check (n : Value) (u : Local.Presentation D) (V : Wire K m → K) :
    Local.accepts D (wrap P n) id A u V ↔ Local.accepts D (wrap P 0) id A u V := Iff.rfl

theorem fixed_reader [DecidableEq K] (n : Value) :
    Local.recover D (wrap P n) id A = Local.recover D (wrap P 0) id A := rfl

variable (v : Unmix.Vector) (n : Value)

theorem entries (h : H Root Proof (Value × Link)) (x : PCS.Input Root Proof (Value × Link))
    (seen : x ∈ (Local.ticketRun D (wrap P n) id A v).queries h) :
    tag x = n := by
  obtain ⟨i, j, rfl⟩ := Local.ticket_entries D (wrap P n) id A v h x seen
  rfl

theorem submitted_tag (h : H Root Proof (Value × Link)) (x : PCS.Input Root Proof (Value × Link))
    (seen : x ∈ ((Local.ticketRun D (wrap P n) id A v).thenQueries
      (submitted ∘ Local.request D)).queries h) : tag x = n := by
  rw [OracleComp.queries_thenQueries, Function.comp_apply, Local.ticket_output, submitted] at seen
  rcases List.mem_append.mp seen with before | after
  · exact entries D P id A v n h x before
  obtain ⟨i, rfl⟩ := List.mem_ofFn.mp after
  rfl

private theorem rare_congr {X Y Out : Type} (C : Test X Y)
    (p : OracleComp (Point X Y) Ticket Out) (h g : Oracle X Y)
    (same : ∀ a ∈ p.queries h, h a = g a) :
    Ticket.Rare (eligible C A) Prod.fst p h ↔ Ticket.Rare (eligible C A) Prod.fst p g := by
  have order := queries_eq p h g same
  unfold Ticket.Rare Ticket.queried
  rw [order]
  refine exists_congr fun y => and_congr Iff.rfl ?_
  refine iff_of_eq (congrArg (fun s : Finset (Point X Y) => 16 ≤ s.card)
    (Finset.filter_congr ?_))
  intro x hx
  simp only [Finset.mem_filter, List.mem_toFinset] at hx
  rw [same x hx.1]

theorem stable (h g : H Root Proof (Value × Link)) (same : ∀ x, tag x = n → h x = g x)
    (good : Local.enough D (wrap P n) id A v h) :
    Local.enough D (wrap P n) id A v g := by
  refine ⟨?_, ?_⟩
  · rintro ⟨i, bad⟩
    apply good.1
    exact ⟨i, fun j => by rw [same _ rfl]; exact bad j⟩
  · exact fun bad => good.2 ((rare_congr A _ _ h g
      (fun x seen => same x (submitted_tag D P id A v n h x seen))).mpr bad)

end Nonce

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.wrap
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.tag
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.fixed_check
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.fixed_reader
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.entries
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.submitted_tag
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.stable

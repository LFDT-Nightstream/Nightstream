import K30Receipt

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1300000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Registry

open Exec Exec.IVC Exec.IVC.Lane.RecursiveFold
open Fresh24 Fresh24.Transaction
open Exec.IVC.HeterogeneousCreate (Run)
open Mixed (original input Prover Coins)
open Fin.CommRing
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

variable {a : Program} {Wire : Type} (r : Registry a Wire) (s : Supply)
  (p : Prover a Wire) (t : Coins a Wire)

noncomputable section

def Accepted := (r.protocol s).Verify s p t

def Statement (w : Wire) : Prop :=
  ∃ cs, r.claims w = some cs ∧ ∃ ok : r.Valid cs,
    (a.atClaims (r.signals cs ok)).TrueClaim r.tx

def Receipt : Prop :=
  let out := original p t
  let f := r.protocol s
  f.Openings s p t ∧ ∃ cs, r.claims (input out) = some cs ∧ ∃ ok : r.Valid cs,
    ExecutesCreate r.tx (r.endpoints cs) fun boundary =>
      ∀ c, let run := (a.atClaims (r.signals cs ok)).lane c
           let header : run.Submission :=
             ⟨(f.headers out c).terminal, (f.headers out c).slots⟩
           let witnesses := f.witnesses s p t c
           run.Public header ∧ run.Fresh header witnesses ∧
           (run.history witnesses 0).length = a.prior c + 1 ∧
           Pieces.Execution (run.data 0) (run.history witnesses 0) ∧
           RunEndpoints (run.data 0) (run.history witnesses 0) boundary c

theorem statement_iff (accepted : r.Accepted s p t) :
    r.Statement (input (original p t)) ↔
      ((r.protocol s).program (original p t)).TrueClaim r.tx := by
  constructor
  · rintro ⟨cs, found, ok, valid⟩
    rw [r.program s _ cs found ok]
    exact valid
  · intro valid
    obtain ⟨cs, found, ok⟩ := (r.read_iff _).mp accepted.1.1
    rw [r.program s _ cs found ok] at valid
    exact ⟨cs, found, ok, valid⟩

private theorem signals_eq (cs : Claims) (found : r.claims (input (original p t)) = some cs)
    (ok : r.Valid cs) :
    ((r.protocol s).read (input (original p t))).getD a.checked = r.signals cs ok := by
  change (r.read _).getD a.checked = _
  rw [read, found, Option.bind_some, dite_eq_left ok]
  rfl

theorem receipt_iff (accepted : r.Accepted s p t) :
    r.Receipt s p t ↔ (r.protocol s).Recovered s p t := by
  obtain ⟨cs, found, ok⟩ := (r.read_iff _).mp accepted.1.1
  have eq := r.signals_eq s p t cs found ok
  have endpoints := r.endpoints_eq cs ok
  let f := r.protocol s
  let out := original p t
  let actual := a.atClaims (r.signals cs ok)
  refine and_congr_right fun _ => ?_
  have recv : (f.program out).Recovered (f.submitted out) (f.witnesses s p t) (f.transaction out) ↔
      actual.Recovered
      (fun c => ⟨(f.headers out c).terminal, (f.headers out c).slots⟩)
      (f.witnesses s p t) r.tx := by
    let success (signals : a.Signals) := (a.atClaims signals).Recovered
      (fun c => ⟨(f.headers out c).terminal, (f.headers out c).slots⟩)
      (f.witnesses s p t) r.tx
    exact iff_of_eq (congrArg success eq)
  rw [recv]
  unfold Program.Recovered ExecutesCreate
  rw [show actual.endpoints = _ from endpoints]
  constructor
  · rintro ⟨other, same, valid, hits, boundary⟩
    have : other = cs := Option.some.inj (same.symm.trans found)
    subst other
    refine ⟨fun c => ⟨⟨(hits c).1, (hits c).2.1, ?_⟩, (hits c).2.2.2.2⟩, boundary⟩
    intro j
    have : j = 0 := Subsingleton.elim _ _
    subst j
    exact ⟨(hits c).2.2.1, (hits c).2.2.2.1⟩
  · rintro ⟨hits, boundary⟩
    exact ⟨cs, found, ok, fun c => ⟨(hits c).1.1, (hits c).1.2.1,
      ((hits c).1.2.2 0).1, ((hits c).1.2.2 0).2, (hits c).2⟩, boundary⟩

def Forgery := r.Accepted s p t ∧ ¬ r.Statement (input (original p t))

def Failure := r.Accepted s p t ∧ ¬ r.Receipt s p t

theorem forgery_iff : r.Forgery s p t ↔ (r.protocol s).FalseAcceptance s p t :=
  and_congr_right fun accepted => not_congr (r.statement_iff s p t accepted)

theorem failure_iff : r.Failure s p t ↔ (r.protocol s).Missed s p t :=
  and_congr_right fun accepted => not_congr (r.receipt_iff s p t accepted)

theorem malformed (c : Fin 3) (cs : Claims) (found : r.claims (input (original p t)) = some cs)
    (bad : (cs c).steps.toNat ≠ a.prior c + 1 ∨
      (cs c).z0 ≠ Run.wireDigest (r.initial c) (a.run c).startWords ∨
      (cs c).zn ≠ Run.wireDigest (cs c).finalState (cs c).finalWords ∨
      (((r.protocol s).headers (original p t) c).terminal 0).zn ≠ (cs c).zn ∨
      check r.tx (r.endpoints cs) = false) :
    ¬ r.Accepted s p t := by
  intro accepted
  obtain ⟨other, same, valid, _, _, final, good⟩ := r.boundary s _ accepted.1
  have : other = cs := Option.some.inj (same.symm.trans found)
  subst other
  rcases bad with h | h | h | h | h
  · exact h (valid c).1
  · exact h (valid c).2.2.2.1
  · exact h (valid c).2.2.2.2.1
  · exact h (final c)
  · exact Bool.false_ne_true (h.symm.trans good)

end
end ProtogaLattice.Akita.K30.Registry

#audit_axioms ProtogaLattice.Akita.K30.Registry.statement_iff
#audit_axioms ProtogaLattice.Akita.K30.Registry.receipt_iff
#audit_axioms ProtogaLattice.Akita.K30.Registry.forgery_iff
#audit_axioms ProtogaLattice.Akita.K30.Registry.failure_iff
#audit_axioms ProtogaLattice.Akita.K30.Registry.malformed

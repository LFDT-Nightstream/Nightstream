import K30Registration
import W24CreateWire

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30

open Exec Exec.IVC Exec.IVC.Lane.RecursiveFold
open Exec.IVC.HeterogeneousCreate (Run)
open Fresh24 Fresh24.Transaction
open Exec.Memory (fieldModulus)
open Fin.CommRing
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

abbrev Claims := Fin 3 → PieceWire.Claim fieldModulus

structure Registry (a : Program) (Wire : Type) where
  tx : Create
  initial : Fin 3 → List (Fin fieldModulus)
  claims : Wire → Option Claims
  decoder : ∀ c i, Decoder ((a.lane c).batch i) ((a.admitted c).row i) Wire

namespace Registry

variable {a : Program} {Wire : Type} (r : Registry a Wire)

noncomputable def Valid (cs : Claims) : Prop :=
  ∀ c, (cs c).steps.toNat = a.prior c + 1 ∧
    PieceWire.ClaimChecks Run.wireDigest ((a.run c).wireStart a.seed (r.initial c)) (cs c)

local instance (s : PieceWire.Start Root fieldModulus) (c : PieceWire.Claim fieldModulus) :
    Decidable (PieceWire.ClaimChecks Run.wireDigest s c) := by
  unfold PieceWire.ClaimChecks
  infer_instance

noncomputable instance validDecidable (cs : Claims) : Decidable (r.Valid cs) := by
  unfold Valid
  infer_instance

noncomputable def signals (cs : Claims) (ok : r.Valid cs) : a.Signals :=
  fun c => (a.run c).ofWire a.seed (r.initial c) (cs c) (ok c).2 (ok c).1

noncomputable def read (w : Wire) : Option a.Signals :=
  (r.claims w).bind fun cs => if ok : r.Valid cs then some (r.signals cs ok) else none

theorem read_iff (w : Wire) :
    (r.read w).isSome ↔ ∃ cs, r.claims w = some cs ∧ r.Valid cs := by
  unfold read
  cases r.claims w with
  | none => simp
  | some cs => by_cases ok : r.Valid cs <;> simp [ok]

noncomputable def protocol (s : Supply) : Mixed a Wire where
  route c := {formats := fun i => (r.decoder c i).format s, transaction := fun _ => r.tx}
  read := r.read

noncomputable def endpoints (cs : Claims) : Endpoints where
  initial := r.initial
  final c := (cs c).finalState

theorem endpoints_eq (cs : Claims) (ok : r.Valid cs) :
    (a.atClaims (r.signals cs ok)).endpoints = r.endpoints cs := by
  unfold Program.endpoints endpoints
  congr 1
  · funext c
    exact Run.readState (ok c).2.1
  · funext c
    exact Run.readState (ok c).2.2.1

variable (s : Supply) (out : Mixed.Output a Wire)

theorem program (cs : Claims) (found : r.claims (Mixed.input out) = some cs)
    (ok : r.Valid cs) :
    ((r.protocol s).program out) = a.atClaims (r.signals cs ok) := by
  change a.atClaims ((r.read _).getD a.checked) = _
  rw [read, found, Option.bind_some, dite_eq_left ok]
  rfl

theorem boundary (accepted : (r.protocol s).Pre out) :
    ∃ cs, r.claims (Mixed.input out) = some cs ∧ r.Valid cs ∧
      ((r.protocol s).program out).endpoints = r.endpoints cs ∧
      (∀ c, (((r.protocol s).headers out c).terminal 0).z0 =
        Run.wireDigest (r.initial c) (a.run c).startWords) ∧
      (∀ c, (((r.protocol s).headers out c).terminal 0).zn = (cs c).zn) ∧
      check r.tx (r.endpoints cs) = true := by
  obtain ⟨cs, found, ok⟩ := (r.read_iff _).mp accepted.1
  have eq := r.program s out cs found ok
  have endpoints := congrArg Program.endpoints eq |>.trans (r.endpoints_eq cs ok)
  have sig (c : Fin 3) : ((r.protocol s).program out).checked c = r.signals cs ok c := by
    change ((r.read _).getD a.checked) c = _
    rw [read, found, Option.bind_some, dite_eq_left ok]
    rfl
  refine ⟨cs, found, ok, endpoints, ?_, ?_, endpoints ▸ accepted.2.2⟩
  · intro c
    have start := (accepted.2.1 c 0).1
    change (((r.protocol s).headers out c).terminal 0).z0 =
      (((r.protocol s).program out).checked c).start at start
    rw [sig] at start
    exact start.trans (ok c).2.2.2.1
  · intro c
    have last := (accepted.2.1 c 0).2.1
    change (((r.protocol s).headers out c).terminal 0).zn =
      (((r.protocol s).program out).checked c).final at last
    rw [sig] at last
    exact last

end Registry
end ProtogaLattice.Akita.K30

#audit_axioms ProtogaLattice.Akita.K30.Registry.read_iff
#audit_axioms ProtogaLattice.Akita.K30.Registry.endpoints_eq
#audit_axioms ProtogaLattice.Akita.K30.Registry.program
#audit_axioms ProtogaLattice.Akita.K30.Registry.boundary

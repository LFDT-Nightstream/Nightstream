import W22Ledger
import W22SelectedReceipt

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Ledger

open Exec Exec.IVC.Lane Exec.IVC.Lane.Live
open Fresh24.Transaction (Create ExecutesCreate Endpoints)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
attribute [local instance] Circuit.fact_nonSquare_v1

open Exec.IVC.Lane.JointHistory (RunSpec)
open W22.Public (lane)
attribute [local irreducible] JointHistory.RunSpec.block

abbrev Job := Σ e, RunSpec e
abbrev Output (R : Registry) := ∀ c, (R.run c).Output
abbrev Histories (R : Registry) := ∀ c, List (R.run c).Witness

section Transport

variable {a b : Job} (same : a = b)

def transferOutput (o : a.2.Output) : b.2.Output := same ▸ o

def transferTrace (w : List a.2.Witness) : List b.2.Witness := same ▸ w

theorem transfer_initial (same : a = b) : List.ofFn b.2.initial = List.ofFn a.2.initial := by
  cases same
  rfl

theorem transfer_final (o : a.2.Output) :
    List.ofFn (transferOutput same o).final = List.ofFn o.final := by
  cases same
  rfl

theorem transfer_length (w : List a.2.Witness) : (transferTrace same w).length = w.length := by
  cases same
  rfl

theorem transfer_steps {o : a.2.Output} {w : List a.2.Witness} {n : ℕ}
    (ok : (a.2.statement n o).Executes (a.2.trace w)) :
    (b.2.statement n (transferOutput same o)).Executes (b.2.trace (transferTrace same w)) := by
  cases same
  exact ok

end Transport

variable (R : Registry) (r : LiveSchedule)

def endpoints (o : Output R) : Endpoints :=
  ⟨fun c => List.ofFn (R.run c).initial, fun c => List.ofFn (o c).final⟩

def Realizes (o : Output R) (w : Histories R) : Prop :=
  r.counts = List.ofFn (fun c => (w c).length) ∧
  ExecutesCreate R.tx (endpoints R o) fun _ =>
    ∀ c, ((R.run c).statement (w c).length (o c)).Executes ((R.run c).trace (w c))

variable (a : Seed)

noncomputable def directOutput (o : W22.Public.Output (R.direct a)) : Output R :=
  fun c => transferOutput (R.programs a c) (o (lane (R.direct a) (R.shape a) c))

noncomputable def directTrace (w : W22.Public.Histories (R.direct a)) : Histories R :=
  fun c => transferTrace (R.programs a c) (w (lane (R.direct a) (R.shape a) c))

theorem direct_endpoints (o : W22.Public.Output (R.direct a)) :
    endpoints R (directOutput R a o) = W22.Public.endpoints (R.direct a) (R.shape a) o := by
  unfold endpoints W22.Public.endpoints
  exact congrArg₂ Endpoints.mk (funext fun c => transfer_initial (R.programs a c))
    (funext fun c => transfer_final (R.programs a c) _)

theorem direct_realizes (registered : Registered R r none)
    (o : W22.Public.Output (R.direct a)) (w : W22.Public.Histories (R.direct a))
    (ok : W22.Public.Realizes (R.direct a) (R.shape a) R.tx o w) :
    Realizes R r (directOutput R a o) (directTrace R a w) := by
  have len (c : Fin 3) : (directTrace R a w c).length = 1 :=
    (transfer_length (R.programs a c) _).trans (ok.1 c).2.2.1
  refine ⟨registered.1.trans (congrArg List.ofFn (funext fun c => (len c).symm)), ?_, ?_⟩
  · intro c
    rw [len c]
    exact transfer_steps (R.programs a c) (ok.1 c).2.2.2
  · rw [direct_endpoints]
    exact ok.2

theorem folded_realizes (v : Folded) (registered : Registered R r (some v))
    (o : K30.Joint.PublicState (deploy R a v)) (w : K30.Joint.Histories (deploy R a v))
    (ok : K30.Joint.Realizes (deploy R a v) o w) :
    Realizes R r o.output w := by
  have len (c : Fin 3) : (w c).length = steps (some v) c :=
    (ok.2.1 c).2.2.1.trans (ok.1 c).1
  refine ⟨registered.1.trans (congrArg List.ofFn (funext fun c => (len c).symm)), ?_, ok.2.2⟩
  intro c
  erw [(ok.2.1 c).2.2.1]
  exact (ok.2.1 c).2.2.2

end ProtogaLattice.Akita.Automatic.Ledger

#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.transfer_initial
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.transfer_final
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.transfer_length
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.transfer_steps
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.direct_endpoints
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.direct_realizes
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.folded_realizes

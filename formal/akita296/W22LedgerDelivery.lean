import W22LedgerExecution
import W22Automatic

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 600000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Ledger

open Exec Exec.IVC.Lane Exec.IVC.Lane.Live
open Fresh24.Transaction (Create ExecutesCreate Endpoints)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader)
attribute [local instance] Circuit.fact_nonSquare_v1

attribute [local irreducible] JointHistory.RunSpec.block
attribute [local instance] K30.fieldAlgebra K30.quadratic

noncomputable section

variable (R : Registry) (r : LiveSchedule) {bytes : ℕ} {Tape : Type}
  (parse : Reader (Body bytes)) (p : Family R bytes Tape) (pad : Padding R bytes)
  (P : Programs R bytes Tape) (x : Schedule R P)
  (a : Seed) (s : Supply) (z : Tape) (b : Bank R a bytes)

def output : ∀ i, Proof R a bytes i → Output R
  | none => fun q => directOutput R a q.output
  | some _ => fun q => q.state.output

def original : Output R :=
  let q := submitted R p a s z b
  output R a q.1 q.2

def history : Tag → Histories R
  | none =>
    directTrace R a (W22.Public.histories (R.direct a) (R.shape a)
      parse s (arm R p pad a b none s z) (b none))
  | some v =>
    K30.Joint.histories (deploy R a v) parse (arm R p pad a b (some v))
      (plan R p P a b v x) s z (b (some v))

theorem selected_realizes (i : Tag) (registered : Registered R r i)
    (got : Receipt R parse p pad P x a s z b i) :
    Realizes R r (output R a i ((arm R p pad a b i s z).run (oracle R a b i)))
      (history R parse p pad P x a s z b i) := by
  cases i with
  | none => exact direct_realizes R r a registered _ _ got.2
  | some v => exact folded_realizes R r a v registered _ _ got.2

def verify (m : Metadata) (q : Answer R a bytes) (o : Tables R a bytes) : Prop :=
  Admits R r q.1 m ∧ Automatic.verify R parse a s q o

def accepted : Event R bytes Tape := fun t u y v =>
  ∃ m, verify R r parse t u m (submitted R p t u y v) (oracle R t v)

def Delivered : Prop :=
  let i := chosen R p a s z b
  Receipt R parse p pad P x a s z b i ∧
    Realizes R r (original R p a s z b) (history R parse p pad P x a s z b i)

def failure : Event R bytes Tape := fun t u y v =>
  accepted R r parse p t u y v ∧ ¬Delivered R r parse p pad P x t u y v

def forgery : Event R bytes Tape := fun t u y v =>
  accepted R r parse p t u y v ∧ ¬∃ w, Realizes R r (original R p t u y v) w

theorem false_implies_failure (bad : forgery R r parse p a s z b) :
    failure R r parse p pad P x a s z b :=
  ⟨bad.1, fun got => bad.2 ⟨_, got.2⟩⟩

theorem failure_implies (bad : failure R r parse p pad P x a s z b) :
    Automatic.failure R parse p pad P x a s z b := by
  obtain ⟨⟨_, reg, ok⟩, missing⟩ := bad
  refine ⟨ok, fun got => missing ⟨got, ?_⟩⟩
  have recovered := selected_realizes R r parse p pad P x a s z b (chosen R p a s z b) reg.1 got
  rw [show (arm R p pad a b (chosen R p a s z b) s z).run
    (oracle R a b (chosen R p a s z b)) = (submitted R p a s z b).2 from
    result R p pad a s z b] at recovered
  exact recovered

end

end ProtogaLattice.Akita.Automatic.Ledger

#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.selected_realizes
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.false_implies_failure
#audit_axioms ProtogaLattice.Akita.Automatic.Ledger.failure_implies

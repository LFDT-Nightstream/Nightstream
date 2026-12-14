import W22Dispatch

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic

open Exec
open K30 (queries retries)
open K30.Joint (Deployment)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader Address)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (R : Registry) {bytes : ℕ} {Tape : Type} (parse : Reader (Body bytes))
  (p : Family R bytes Tape) (pad : Padding R bytes)

def Budget : Prop := ∀ r s z, (p r s z).QueryBound queries

variable (r : Seed) (s : Supply) (z : Tape) (b : Bank R r bytes)

abbrev oracle := Choice.tables (read R r bytes) b

def submitted := (p r s z).run (oracle R r b)

def chosen := (submitted R p r s z b).1

def arm (i : Tag) : Supply → Tape → Arm R r bytes i :=
  fun a y => (p r a y).localProver (read R r bytes) (pad r) i b

theorem arm_bound (budget : Budget R p) (i : Tag) :
    (arm R p pad r b i s z).QueryBound queries :=
  (budget r s z).project i (oracle R r b) (Choice.castOut (pad r) i)

theorem selected (i : Tag) (o : Proof R r bytes i)
    (h : submitted R p r s z b = ⟨i, o⟩) :
    (arm R p pad r b i s z).run (oracle R r b i) = o :=
  (p r s z).selected (read R r bytes) (pad r) i b o h

theorem result :
    let a := submitted R p r s z b
    (arm R p pad r b a.1 s z).run (oracle R r b a.1) = a.2 :=
  selected R p pad r s z b _ _ rfl

def verifyAt : ∀ i, Proof R r bytes i → (Key R r bytes i → Reply R r bytes i) → Prop
  | none => W22.Public.verify (R.direct r) (R.shape r) R.tx parse s
  | some v => K30.Joint.Public.verify (deploy R r v) parse s

def verify (a : Answer R r bytes) (o : Tables R r bytes) : Prop :=
  verifyAt R parse r s a.1 a.2 (o a.1)

def Statement : ∀ i, Proof R r bytes i → Prop
  | none => fun x => W22.Public.Statement (R.direct r) (R.shape r) R.tx x.output
  | some v => fun x => K30.Joint.Statement (deploy R r v) x.state

def accepted : Event R bytes Tape := fun a t y u =>
  verify R parse a t (submitted R p a t y u) (oracle R a u)

def forgery : Event R bytes Tape := fun a t y u =>
  let o := submitted R p a t y u
  accepted R parse p a t y u ∧ ¬Statement R a o.1 o.2

theorem verify_selected :
    let i := chosen R p r s z b
    accepted R parse p r s z b ↔
      verifyAt R parse r s i ((arm R p pad r b i s z).run (oracle R r b i)) (oracle R r b i) := by
  unfold chosen
  dsimp only
  rw [result]
  rfl

theorem forgery_selected :
    let i := chosen R p r s z b
    forgery R parse p r s z b ↔
      verifyAt R parse r s i ((arm R p pad r b i s z).run (oracle R r b i)) (oracle R r b i) ∧
      ¬Statement R r i ((arm R p pad r b i s z).run (oracle R r b i)) := by
  unfold chosen
  dsimp only
  rw [result]
  rfl

end
end ProtogaLattice.Akita.Automatic

#audit_axioms ProtogaLattice.Akita.Automatic.arm_bound
#audit_axioms ProtogaLattice.Akita.Automatic.selected
#audit_axioms ProtogaLattice.Akita.Automatic.result
#audit_axioms ProtogaLattice.Akita.Automatic.verify_selected
#audit_axioms ProtogaLattice.Akita.Automatic.forgery_selected

import K30Admission
import K30Format

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30

open Exec Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold
open NightstreamFPrime.Spec.Compression.Akita
open Bundle.Application (probability)
open Fresh24.Transaction (Create)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
local notation "E" => Fq2 Memory.fieldModulus 2
local notation "Slot" => Replay.CodeSlot E
local instance : Fact (Nat.Prime NightstreamFPrime.Spec.fieldModulus) :=
  ⟨NightstreamFPrime.Spec.FieldPrime.fieldModulus_natPrime⟩
attribute [local instance] fieldAlgebra quadratic

noncomputable section
variable {e k : ℕ} {r : Registration e k} (h : Admitted r)

def Admitted.plan (i : r.Index) : Manifest (r.batch i) (h.row i) := by
  cases i with
  | none =>
    exact manifest (r.run ⟨0, h.arity.1⟩).colFits r.seed (fun c => (r.run c).block)
      (fun c => (r.run c).spans) (lengths r) (fun _ => RunProof.stateLink)
      (h.legal none) (h.selected none)
  | some i =>
    let id (j : Fin (r.size i)) := (r.address.symm ⟨i, j⟩).1
    exact manifest (r.run ⟨0, h.arity.1⟩).colFits r.seed (fun j => (r.run (id j)).block)
      (fun j => (r.run (id j)).spans) (fun _ => 1) (fun _ => packing)
      (h.legal (some i)) (h.selected (some i))

theorem Admitted.plan_steps (i : r.Index) : (h.plan i).steps = batchSteps r i := by
  cases i <;> rfl

def previous (headers : ∀ i, r.Headers i) (x : r.Item) : r.Proof x.1 :=
  let m : ∀ y : r.Address, r.Proof (r.address.symm y).1 :=
    fun y => headers (some y.1) y.2
  Equiv.piCongrLeft (fun item : r.Item => r.Proof item.1) r.address.symm m x

theorem previous_order (headers : ∀ i, r.Headers i) (y : r.Address) :
    previous headers (r.address.symm y) = headers (some y.1) y.2 := by
  exact Equiv.piCongrLeft_apply_apply (fun x : r.Item => r.Proof x.1) r.address.symm
    (fun j => headers (some j.1) j.2) y

def join (headers : ∀ i, r.Headers i) : r.Submission where
  terminal := headers none
  slots c j := previous headers ⟨c,j⟩

theorem order (headers : ∀ i, r.Headers i) (i : r.Index) :
    headers i = r.submitted (join headers) i := by
  cases i with
  | none => rfl
  | some i =>
    funext j
    exact (previous_order headers ⟨i,j⟩).symm

structure Route (Wire : Type) where
  formats : ∀ i, Format (r.batch i) (h.row i) Wire
  transaction : Wire → Create

namespace Route

variable {Wire : Type} {h} (f : Route h Wire) (s : Supply)

def packet (i : r.Index) := (f.formats i).packet (h.plan i)

def headers (out : r.Index → ℕ → Wire) (i : r.Index) : r.Headers i :=
  (f.formats i).names (out i 0)

def app : Bundle.Application r Wire Coord Slot maxStages retries where
  accept i := (f.packet i).Accepted s
  names i w := (f.formats i).names (w 0)
  witnesses i := (f.formats i).witnesses (h.plan i) s
  msis i := (f.packet i).Hit s
  submission out := join (f.headers out)
  tx out := f.transaction (out none 0)

theorem verified [Finite Wire] {q : ℕ} (limit : q ≤ queries) : (f.app s).Local q := by
  intro i v bounded
  exact (f.formats i).bound (h.plan i) s v bounded limit

abbrev Prover (r : Registration e k) (Wire : Type) :=
  Bundle.Joint r.Index Wire Coord Slot maxStages
abbrev Coins (r : Registration e k) (Wire : Type) :=
  Bundle.Sample r.Index Wire Coord Slot maxStages retries

variable (p : Prover r Wire) (coins : Coins r Wire)

def Verify : Prop :=
  let out := Bundle.Application.output p coins
  let submitted := join (f.headers out)
  r.Public submitted ∧ claimCount (fun c => (submitted.terminal c).steps) ≤ 32 ∧
    ∀ i, (f.packet i).Accepted s (out i) (coins i).1

theorem accepted_iff : (f.app s).accepted p coins ↔ f.Verify s p coins := by
  constructor
  · rintro ⟨pub, count, accepted⟩
    exact ⟨pub, count, fun i => (accepted i).1⟩
  · rintro ⟨pub, count, accepted⟩
    exact ⟨pub, count, fun i => ⟨accepted i, order (f.headers _) i⟩⟩

end Route
end
end ProtogaLattice.Akita.K30

#audit_axioms ProtogaLattice.Akita.K30.Admitted.plan_steps
#audit_axioms ProtogaLattice.Akita.K30.previous_order
#audit_axioms ProtogaLattice.Akita.K30.order
#audit_axioms ProtogaLattice.Akita.K30.Route.verified
#audit_axioms ProtogaLattice.Akita.K30.Route.accepted_iff

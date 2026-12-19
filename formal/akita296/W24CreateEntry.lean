import W24CreateClaims
import W24CreateInputs

set_option autoImplicit false
set_option maxRecDepth 16384

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire

open Exec.IVC
open Exec.IVC.HeterogeneousCreate (Run)
open Exec.Memory (F fieldModulus)

def Valid (l : Ledger) (cs : Fin 3 → PieceWire.Claim fieldModulus) : Prop :=
  ∀ i, (cs i).steps.toNat = 1 ∧ PieceWire.ClaimChecks Run.wireDigest (l.start i) (cs i)

/-- A verifier address includes the checked run claims and the twelve input
words the prover supplies in the kind-17 proof. -/
structure Entry (l : Ledger) where
  claims : Fin 3 → PieceWire.Claim fieldModulus
  inputs : Inputs
  valid : Valid l claims

namespace Entry

variable {l : Ledger}

private abbrev Fields (width : ℕ) :=
  UInt32 × UInt64 × Root × Root × (Fin width → F) × (Fin 42 → F)

private def fields (e : Entry l) (i : Fin 3) : Fields (l.start i).width :=
  let c := e.claims i
  (c.steps, c.segments, c.z0, c.zn, (fun j => c.finalState.getD j.val 0), c.finalWords)

private def restore {n : ℕ} (x : Fields n) : PieceWire.Claim fieldModulus :=
  ⟨x.1, x.2.1, x.2.2.1, x.2.2.2.1, List.ofFn x.2.2.2.2.1, x.2.2.2.2.2⟩

private theorem restore_fields (e : Entry l) (i : Fin 3) : restore (e.fields i) = e.claims i := by
  simp only [restore, fields, Run.readState (e.valid i).2.2.1]

instance : Finite (Entry l) := by
  apply Finite.of_injective (fun e : Entry l => (e.fields, e.inputs))
  intro x y same
  have claims : x.claims = y.claims := by
    funext i
    rw [← restore_fields x i, ← restore_fields y i, (Prod.mk.inj same).1]
  have inputs := (Prod.mk.inj same).2
  cases x
  cases y
  congr

theorem eq {x y : Entry l} (c : x.claims = y.claims) (u : x.inputs = y.inputs) : x = y := by
  cases x
  cases y
  congr

end Entry

def Ready (l : Ledger) : Prop :=
  ∀ i, let r := l.start i
    r.initial.length = r.width ∧ r.blockSteps = r.segmentSteps ∧
      1 ≤ r.maxSegments ∧ r.segmentSteps < fieldModulus

variable {l : Ledger}

private def padding (h : Ready l) (i : Fin 3) : PieceWire.Claim fieldModulus :=
  let r := l.start i
  let carry : Fin 42 → F := fun j =>
    if j = 0 then 1 else if j = 1 then ⟨r.segmentSteps, (h i).2.2.2⟩ else 0
  ⟨1, 1, Run.wireDigest r.initial r.initialCarry, Run.wireDigest r.initial carry, r.initial, carry⟩

def Ready.fallback (h : Ready l) : Entry l where
  claims := padding h
  inputs := fun _ _ => 0
  valid i := by
    obtain ⟨width, steps, cap, _⟩ := h i
    refine ⟨rfl, width, width, rfl, rfl, rfl, le_rfl, cap, ?_, rfl⟩
    change 1 * (l.start i).blockSteps = 1 * (l.start i).segmentSteps
    rw [steps]

end ProtogaLattice.Akita.Fresh24.Transaction.Wire

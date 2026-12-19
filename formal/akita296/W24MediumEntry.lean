import W24CreateClaims

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

open Exec.IVC
open Exec.IVC.HeterogeneousCreate (Run)
open Exec.Memory (F fieldModulus)

def steps : Fin 3 → ℕ := ![2, 2, 1]

def Valid (l : Ledger) (cs : Fin 3 → PieceWire.Claim fieldModulus) : Prop :=
  ∀ i, (cs i).steps.toNat = steps i ∧ PieceWire.ClaimChecks Run.wireDigest (l.start i) (cs i)

instance (l : Ledger) (cs : Fin 3 → PieceWire.Claim fieldModulus) : Decidable (Valid l cs) := by
  unfold Valid PieceWire.ClaimChecks
  infer_instance

structure Entry (l : Ledger) where
  claims : Fin 3 → PieceWire.Claim fieldModulus
  midpoints : Fin 2 → Root
  inputs : Fin 5 → Root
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

theorem eq {x y : Entry l} (c : x.claims = y.claims) (m : x.midpoints = y.midpoints)
    (u : x.inputs = y.inputs) : x = y := by
  cases x
  cases y
  congr

instance : Finite (Entry l) := by
  apply Finite.of_injective (fun e : Entry l => (e.fields, e.midpoints, e.inputs))
  intro x y same
  obtain ⟨states, rest⟩ := Prod.mk.inj same
  obtain ⟨midpoints, inputs⟩ := Prod.mk.inj rest
  refine eq ?_ midpoints inputs
  funext i
  rw [← restore_fields x i, ← restore_fields y i, states]

end Entry

def Ready (l : Ledger) : Prop :=
  ∀ i, let r := l.start i
    r.initial.length = r.width ∧ steps i * r.blockSteps = r.segmentSteps ∧
      1 ≤ r.maxSegments ∧ r.segmentSteps < fieldModulus

variable {l : Ledger}

variable {cs : Fin 3 → PieceWire.Claim fieldModulus}

theorem Valid.claim_segments (h : Valid l cs) (ready : Ready l) (i : Fin 3)
    (pos : 0 < (l.start i).segmentSteps) : (cs i).segments.toNat = 1 := by
  obtain ⟨_, _, _, _, _, _, _, count, _⟩ := (h i).2
  rw [(h i).1, (ready i).2.1] at count
  apply Nat.eq_of_mul_eq_mul_right pos
  rw [one_mul, ← count]

theorem Valid.segment_count (h : Valid l cs) (ready : Ready l)
    (pos : ∀ i, 0 < (l.start i).segmentSteps) : ∑ i, (cs i).segments.toNat = 3 := by
  simp [fun i => h.claim_segments ready i (pos i)]

private theorem steps_word (i : Fin 3) : (UInt32.ofNat (steps i)).toNat = steps i := by
  fin_cases i <;> rfl

private def padding (h : Ready l) (i : Fin 3) : PieceWire.Claim fieldModulus :=
  let r := l.start i
  let carry : Fin 42 → F := fun j =>
    if j = 0 then 1 else if j = 1 then ⟨r.segmentSteps, (h i).2.2.2⟩ else 0
  ⟨UInt32.ofNat (steps i), 1, Run.wireDigest r.initial r.initialCarry, Run.wireDigest r.initial carry,
    r.initial, carry⟩

def Ready.fallback (h : Ready l) : Entry l where
  claims := padding h
  midpoints := fun _ _ => 0
  inputs := fun _ _ => 0
  valid i := by
    obtain ⟨width, size, cap, _⟩ := h i
    refine ⟨steps_word i, width, width, rfl, rfl, rfl, le_rfl, cap, ?_, rfl⟩
    change (UInt32.ofNat (steps i)).toNat * (l.start i).blockSteps = 1 * (l.start i).segmentSteps
    rw [steps_word, size, one_mul]

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Valid.claim_segments
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Valid.segment_count
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Ready.fallback

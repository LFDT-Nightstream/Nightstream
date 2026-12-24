import ProtogaLattice.Implementation.Compression.Argument.Final
import ProtogaLattice.Proofs.Compression.Verifier.Complete
import ProtogaLattice.Implementation.Folding.Lane.Computation.Compress

/-!
# From lane witnesses to the main verifier equation

The inputs are the lane cube, a layout of disjoint slices and witnesses within the stated
bounds. The prover derives the commitments, counts and inverse columns. The
lane verifier computes its matrix term by the existing pass over the rows.
-/

namespace ProtogaLattice.Compression.Verifier.MainLane

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane.CompressedArgument
open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1

local notation "q" => ProtogaLattice.Params.v1Modulus

def Apart (s t : Slice) : Prop :=
  s.offset + 2 ^ s.vars ≤ t.offset ∨ t.offset + 2 ^ t.vars ≤ s.offset

theorem place_apart {s t : Slice} (apart : Apart s t) (f : ℕ → Base) {i : ℕ}
    (inside : i < 2 ^ s.vars) : t.place f (s.offset + i) = 0 := by
  unfold Apart at apart
  rw [Slice.place, ite_eq_right (by omega)]

/-- Physical layout of a batch of lane claims. Only claims with a lookup use count slices. -/
structure Packed {n : ℕ} (layout : Compress.Layout n) (vars : ℕ)
    (bound : Fin n → ℕ) (table : Fin n → Bool) : Prop where
  size : ∀ c, (layout.witness c).vars = vars
  witness : ∀ c, (layout.witness c).Fits layout.witnessVars
  counts : ∀ c, table c = true → (layout.counts c).Fits layout.witnessVars
  capacity : ∀ c, table c = true → 2 * bound c + 1 ≤ 2 ^ (layout.counts c).vars
  span : ∀ c, table c = true → (layout.witness c).Fits layout.spanVars
  span_le : layout.spanVars ≤ layout.witnessVars
  separate : ∀ c d, d ≠ c → Apart (layout.witness c) (layout.witness d)
  across : ∀ c d, table d = true → Apart (layout.witness c) (layout.counts d)
  unique : ∀ c d, d ≠ c → table c = true → table d = true →
    Apart (layout.counts c) (layout.counts d)

variable {P : Params Base E}

/-- Histogram of the witness cells on one slice, indexed by the table code. -/
def histogram (s : Shape) (cells : ℕ → Base) (v : ℕ) : Base :=
  if v < 2 * s.bound + 1 then
    ((Finset.range (2 ^ s.witness.vars)).filter fun y => cells y = tableValue s.bound v).card
  else 0

def pack (P : Params Base E) (cells : Fin P.claims → ℕ → Base) (i : ℕ) : Base :=
  (∑ c, (P.shape c).witness.place (cells c) i) +
    ∑ c, if (P.shape c).lookup then
      (P.shape c).counts.place (histogram (P.shape c) (cells c)) i else 0

/-- Store one inverse column per challenge. Cells outside the lookup slices stay zero. -/
def inverses (P : Params Base E) (W : ℕ → Base) (τ : Fin P.lookups → Base) (i : ℕ) : Base :=
  let span := 2 ^ P.spanVars
  let row := i % span
  if h : i / span < P.lookups then
    if ∃ c, (P.shape c).lookup = true ∧ (P.shape c).witness.offset ≤ row ∧
        row < (P.shape c).witness.offset + 2 ^ (P.shape c).witness.vars then
      1 / (τ ⟨i / span, h⟩ - W row)
    else 0
  else 0

theorem inverses_honest (wf : WellFormed P) (W : ℕ → Base) (τ : Fin P.lookups → Base) :
    HonestInverses P W (inverses P W τ) τ := by
  intro c tab k y hy
  let i := (P.shape c).witness.offset + y
  have small : i < 2 ^ P.spanVars := by
    have := (wf.span_fit c tab).1
    unfold i
    omega
  unfold inverseOf inverses
  dsimp only
  rw [add_assoc, Nat.add_comm _ i, Nat.add_mul_div_right _ _ (by positivity), Nat.div_eq_of_lt small,
    zero_add, dite_eq_left k.isLt, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt small]
  exact ite_eq_left ⟨c, tab, Nat.le_add_right .., Nat.add_lt_add_left hy _⟩

theorem tables_distinct (small : ∀ c, (P.shape c).lookup = true →
    2 * (P.shape c).bound < q) : TablesDistinct P := by
  intro c tab i j hi hj same
  have lt := small c tab
  have cast : (i : Base) = j := sub_left_inj.mp same
  have h := congrArg ZMod.val cast
  rw [ZMod.val_natCast_of_lt (by omega), ZMod.val_natCast_of_lt (by omega)] at h
  exact h

/-- Lane data before constructing `Compress.Lane.honestValues`. The commitment is computed
from the key and each witness. -/
structure Batch (κ ℓ₀ ℓ₁ ℓz s n : ℕ) where
  key : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀))
  lanes : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)
  cs : Fin n → FieldCCS Base (ℓ₀ + ℓ₁) ℓz s
  bound : Fin n → ℕ
  table : Fin n → Bool
  lookups : ℕ
  rowVars : ℕ
  layout : Compress.Layout n
  point : Fin n → Fin (ℓ₀ + ℓ₁) → E
  slack : Fin n → NegaQ q (2 ^ ℓ₀)
  witness : Fin n → Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)

namespace Batch

variable {κ ℓ₀ ℓ₁ ℓz s n : ℕ} (B : Batch κ ℓ₀ ℓ₁ ℓz s n)

noncomputable def params : Params Base E :=
  Compress.Lane.params B.key B.lanes B.cs B.bound B.table B.lookups B.rowVars B.layout

noncomputable def statement : Statement B.params := fun c =>
  Compress.Lane.honestValues (B.lanes c) (B.cs c) (B.key.mulVec (B.witness c))
    (B.point c) (B.slack c) (B.witness c)

noncomputable def verifier (columnVars zeros : ℕ) : VerifierData B.params :=
  Compress.Lane.laneVerifier B.key B.lanes B.cs B.bound B.table B.lookups B.rowVars B.layout
    columnVars zeros

noncomputable def W : ℕ → Base := pack B.params fun c => Compress.witnessCell (B.witness c)

variable (packed : Packed B.layout (ℓ₀ + ℓ₁) B.bound B.table)
include packed

theorem wellFormed : WellFormed B.params := by
  refine ⟨packed.witness, packed.counts, ?_, fun _ => Nat.zero_le _, packed.capacity,
    fun c tab => (packed.span c tab).2, packed.span_le⟩
  intro c
  change Fin n at c
  change 2 ^ ℓ₀ * 2 ^ ℓ₁ ≤ 2 ^ (B.layout.witness c).vars
  rw [packed.size, pow_add]

theorem shaped : Shaped B.params B.statement := by
  constructor <;> intro c <;> change Fin n at c
  · change ℓ₀ ≤ (B.layout.witness c).vars
    rw [packed.size]
    omega
  · change (B.layout.witness c).vars ≤ (List.ofFn (B.point c)).length
    rw [packed.size, List.length_ofFn]
  · change 2 ^ ℓ₁ ≤ 2 ^ ((B.layout.witness c).vars - ℓ₀)
    rw [packed.size, Nat.add_sub_cancel_left]

theorem witness_cell (c : Fin n) (y : ℕ) (hy : y < 2 ^ (B.layout.witness c).vars) :
    B.W ((B.layout.witness c).offset + y) = Compress.witnessCell (B.witness c) y := by
  unfold W pack
  change Fin B.params.claims at c
  rw [Finset.sum_eq_single_of_mem c (Finset.mem_univ c), Finset.sum_eq_zero, add_zero]
  · change (B.layout.witness c).place _ _ = _
    simp [Slice.place, hy]
  · intro d _
    split
    · rename_i tab
      exact place_apart (packed.across c d tab) _ hy
    · rfl
  · exact fun d _ ne => place_apart (packed.separate c d ne) _ hy

theorem counts_honest : HonestCounts B.params B.W := by
  intro c tab v hv
  have inside : v < 2 ^ (B.layout.counts c).vars := lt_of_lt_of_le hv (packed.capacity c tab)
  have hist : histogram (B.params.shape c) (Compress.witnessCell (B.witness c)) v =
      ((Finset.range (2 ^ (B.params.shape c).witness.vars)).filter fun y =>
        B.W ((B.params.shape c).witness.offset + y) = tableValue (B.params.shape c).bound v).card := by
    rw [histogram, ite_eq_left hv]
    congr 2
    refine Finset.filter_congr fun y hy => ?_
    rw [show B.W ((B.params.shape c).witness.offset + y) = _ from
      B.witness_cell packed c y (Finset.mem_range.mp hy)]
  rw [← hist]
  unfold W pack
  rw [Finset.sum_eq_zero, zero_add, Finset.sum_eq_single_of_mem c (Finset.mem_univ c),
    ite_eq_left tab]
  · change (B.layout.counts c).place _ ((B.layout.counts c).offset + v) = _
    simp [Slice.place, inside]
  · intro d _ ne
    split
    · rename_i ok
      exact place_apart (packed.unique c d ne tab ok) _ inside
    · rfl
  · intro d _
    exact place_apart (Or.symm (packed.across d c tab)) _ inside

theorem relation (norm : ∀ d, B.table d = true →
    (negaNorm q (2 ^ ℓ₀)).vecNorm (B.witness d) ≤ B.bound d) :
    Relation B.params B.statement B.W :=
  Compress.Lane.claims_complete B.key B.lanes B.cs B.bound B.table B.lookups B.rowVars B.layout
    (fun c => B.key.mulVec (B.witness c)) B.point B.slack B.witness B.W
    (B.wellFormed packed).blocks_fit (fun _ => rfl) norm (B.witness_cell packed)

end Batch
end ProtogaLattice.Compression.Verifier.MainLane

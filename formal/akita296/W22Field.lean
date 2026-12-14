import W22FieldSchedule
import W22SparseWork

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.W22.Native.FieldDraw
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Fresh24.W24Link.FieldCoupling (vector vector_get)
open scoped BigOperators
open Work (bits)

noncomputable section

abbrev BytesFor (k : ℕ) := Bytes 8 × Bytes (poolBytes (2 * width k))
abbrev Answer (E : Type) := Option Coord → CodeSlot E

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]

private theorem injective {n : ℕ} (b b' : ByteArray) (out out' : Array Ext)
    (h : decodePool b n = some out) (h' : decodePool b' n = some out')
    (eq : vector n out = (vector n out' : Fin n → E)) : out = out' := by
  obtain ⟨size, canonical⟩ := decodePool_canonical h
  obtain ⟨size', canonical'⟩ := decodePool_canonical h'
  refine Array.ext (size.trans size'.symm) fun i hi hi' => ?_
  have atIndex := congrFun eq ⟨i, size ▸ hi⟩
  rw [vector_get _ size, vector_get _ size'] at atIndex
  exact into_injective (canonical _ (Array.getElem_mem hi)).1 (canonical _ (Array.getElem_mem hi)).2
    (canonical' _ (Array.getElem_mem hi')).1 (canonical' _ (Array.getElem_mem hi')).2 atIndex

variable [Fintype E]

abbrev Draw (n : ℕ) (reply : Answer E) (out : Array Ext) :=
  Fresh24.W24Link.FieldCoupling.Draw n reply out

def Reads (k : ℕ) (reply : Answer E) (bytes : BytesFor k) : Prop :=
  ∀ out, worked (Bytes.array bytes.1) (bits k) = true →
    decodePool (Bytes.array bytes.2) (width k) = some out →
      reply none ∈ Extract.workZeros (CodeSlot E) (bits k) ∧ Draw (width k) reply out

private theorem coupled (E : Type) [Field E] [Algebra Zq E] [Degree2 E] [Fintype E]
    (g n : ℕ) (small : g ≤ 64) (fits : n ≤ Fintype.card Coord) :
    ∃ φ : Answer E × (Bytes 8 × Bytes (poolBytes (2 * n))) → Bytes 8 × Bytes (poolBytes (2 * n)),
      (∀ y, Nat.card {x // φ x = y} = Fintype.card (Answer E)) ∧
      ∀ reply u out, worked (Bytes.array (φ (reply, u)).1) g = true →
        decodePool (Bytes.array (φ (reply, u)).2) n = some out →
        reply none ∈ Extract.workZeros (CodeSlot E) g ∧ Draw n reply out := by
  by_cases one : n = 1
  · subst n
    simpa only [Draw, Fresh24.W24Link.FieldCoupling.Draw, ite_true] using stage_field_one (E := E) (Coord := Coord) small
  · have size : Fintype.card (Fin n → E) = NightstreamFPrime.Spec.fieldModulus ^ (2 * n) := by
      rw [Fintype.card_fun, Fintype.card_fin, Key20.card_field, pow_mul]
    have fair := Extract.exists_fair_fields (E := E) (Slot := CodeSlot E) fits
    simpa only [Draw, Fresh24.W24Link.FieldCoupling.Draw, ite_eq_right one] using
      stage_field small n size fair (vector n) (injective (E := E))

variable (E) (k : ℕ) (lo : 71 ≤ k) (hi : k < 507) (field : IsField k)

theorem stage (_lo : 71 ≤ k) (_hi : k < 507) (_field : IsField k) :
    ∃ φ : Answer E × BytesFor k → BytesFor k,
      (∀ y, Nat.card {x // φ x = y} = Fintype.card (Answer E)) ∧
      ∀ reply u, Reads k reply (φ (reply, u)) := by
  exact coupled E (bits k) (width k) (Work.bits_le k) (bounds k).2

def emit := (stage E k lo hi field).choose

theorem fibres (y : BytesFor k) :
    Nat.card {x // emit E k lo hi field x = y} = Fintype.card (Answer E) :=
  (stage E k lo hi field).choose_spec.1 y

theorem reads (reply : Answer E) (u : BytesFor k) :
    Reads k reply (emit E k lo hi field (reply, u)) :=
  (stage E k lo hi field).choose_spec.2 reply u

theorem uniform (f : BytesFor k → ℝ) :
    (𝔼 x, f (emit E k lo hi field x)) = 𝔼 y, f y :=
  expect_fibres _ (fibres E k lo hi field) f

abbrev FieldStage := {i : Fin 436 // IsField (71 + i.val)}

def position (i : FieldStage) := 71 + i.val.val

theorem starts (i : FieldStage) : 71 ≤ position i := Nat.le_add_right _ _
theorem ends (i : FieldStage) : position i < 507 := Nat.add_lt_add_left i.val.isLt 71

theorem uniformAll (f : ((i : FieldStage) → BytesFor (position i)) → ℝ) :
    (𝔼 x : (i : FieldStage) → Answer E × BytesFor (position i),
      f (fun i => emit E (position i) (starts i) (ends i) i.property (x i))) = 𝔼 y, f y :=
  expect_coupled (fun i : FieldStage => emit E (position i) (starts i) (ends i) i.property)
    (fun i => fibres E (position i) (starts i) (ends i) i.property) f

#audit_axioms ProtogaLattice.Akita.W22.Native.FieldDraw.stage
#audit_axioms ProtogaLattice.Akita.W22.Native.FieldDraw.fibres
#audit_axioms ProtogaLattice.Akita.W22.Native.FieldDraw.reads
#audit_axioms ProtogaLattice.Akita.W22.Native.FieldDraw.uniform
#audit_axioms ProtogaLattice.Akita.W22.Native.FieldDraw.starts
#audit_axioms ProtogaLattice.Akita.W22.Native.FieldDraw.ends
#audit_axioms ProtogaLattice.Akita.W22.Native.FieldDraw.uniformAll

end
end ProtogaLattice.Akita.W22.Native.FieldDraw

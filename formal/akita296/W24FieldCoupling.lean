import W24FieldCouplingSchedule

set_option autoImplicit false
set_option maxRecDepth 8192
namespace ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open scoped BigOperators
open Work (bits)

noncomputable section

abbrev BytesFor (k : ℕ) := Bytes 8 × Bytes (poolBytes (2 * width k))
abbrev Answer (E : Type) := Option Coord → CodeSlot E

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]

def vector (n : ℕ) (out : Array Ext) : Fin n → E :=
  listFn n (out.toList.map Ext.into)

theorem vector_get {n : ℕ} (out : Array Ext) (size : out.size = n) (i : Fin n) :
    vector n out i = (out[i.val]'(size.symm ▸ i.isLt)).into (E := E) := by
  have h : i.val < out.size := size.symm ▸ i.isLt
  simp [vector, listFn, List.getD_eq_getElem?_getD, h]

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

def Draw (n : ℕ) (reply : Answer E) (out : Array Ext) : Prop :=
  if n = 1 then Extract.sample (Coord → CodeSlot E) E (Extract.view reply) = (out[0]!).into
  else Extract.sample (Coord → CodeSlot E) (Fin n → E) (Extract.view reply) = vector n out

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
    simpa only [Draw, ite_true] using stage_field_one (E := E) (Coord := Coord) small
  · have size : Fintype.card (Fin n → E) = NightstreamFPrime.Spec.fieldModulus ^ (2 * n) := by
      rw [Fintype.card_fun, Fintype.card_fin, Key20.card_field, pow_mul]
    have fair := Extract.exists_fair_fields (E := E) (Slot := CodeSlot E) fits
    simpa only [Draw, ite_eq_right one] using
      stage_field small n size fair (vector n) (injective (E := E))

variable (E) (k : ℕ) (lo : 75 ≤ k) (hi : k < 568) (field : IsField k)

include lo hi in
theorem stage (_field : IsField k) :
    ∃ φ : Answer E × BytesFor k → BytesFor k,
      (∀ y, Nat.card {x // φ x = y} = Fintype.card (Answer E)) ∧
      ∀ reply u, Reads k reply (φ (reply, u)) := by
  obtain ⟨i, eq⟩ := Work.Law.covered k lo hi
  have small := Work.Law.bits_le i
  rw [eq] at small
  exact coupled E (bits k) (width k) small (bounds k).2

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

abbrev FieldStage := {i : Work.Law.Stage // IsField (Work.Law.stage i)}

def position (i : FieldStage) := Work.Law.stage i.val

theorem starts (i : FieldStage) : 75 ≤ position i := Nat.le_add_right _ _
theorem ends (i : FieldStage) : position i < 568 := Nat.add_lt_add_left i.val.isLt 75

theorem uniformAll (f : ((i : FieldStage) → BytesFor (position i)) → ℝ) :
    (𝔼 x : (i : FieldStage) → Answer E × BytesFor (position i),
      f (fun i => emit E (position i) (starts i) (ends i) i.property (x i))) = 𝔼 y, f y :=
  expect_coupled (fun i : FieldStage => emit E (position i) (starts i) (ends i) i.property)
    (fun i => fibres E (position i) (starts i) (ends i) i.property) f

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling.fibres
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling.reads
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling.uniformAll
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling.vector_get
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling.stage
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling.uniform

end
end ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling

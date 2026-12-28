import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCompactOutput

/-!
# The final output on the wire: the items that the count of elements leaves out

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 12.
`CompactShape.elements` counts the elements of `ℤ_q` of the game's messages outside the two
tables. A verifier also receives items that are no message of the game. The wire format of the
compressed proof (`crates/protogalattice/src/lifecycle/compressed/codec.rs`, read by the size
probe at commit a4b07cc8, `direct_close_size_probe.md`, section A and "The direct close") has
a header of 5 bytes, the count of the main rounds in 8 bytes, each committed table's value at
the main sum-check's point, an element of the opening field, and the opening's length in 8
bytes. The commitments with their lengths and the opening are Akita's part, a parameter of
the totals.

* `CompactFrame`, `CompactWire`: **the items outside the game's messages**, and the output
  outside Akita's part.
* `CompactShape.frameBytes`, `CompactShape.wireBytes`: their bytes at 8 bytes an element.
* `CompactWire.card_le`: **the output outside Akita's part fits `wireBytes` bytes**, for a base
  field of at most `2^64` elements.
* `CompactShape.wireBytes_eq`, `CompactShape.frameBytes_one`, `CompactShape.frameBytes_two`:
  37 bytes of frame with one committed group and 53 with two.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

/-- **The wire items outside the game's messages**: the header, each committed table's value
at the main sum-check's point, the opening's length, and the count of the main rounds. -/
structure CompactFrame (E : Type) (s : CompactShape) where
  header : Fin 5 → Fin 256
  values : Fin s.commitments → E
  openingLength : Fin 8 → Fin 256
  mainCount : Fin 8 → Fin 256

/-- **The final output outside Akita's commitments and opening**, as the verifier receives
it. -/
structure CompactWire (Z E : Type) (s : CompactShape) where
  frame : CompactFrame E s
  outside : CompactOutside Z E s

/-- **The bytes of the frame**, with 16 for an element of the opening field. -/
def CompactShape.frameBytes (s : CompactShape) : ℕ :=
  5 + 16 * s.commitments + 8 + 8

/-- **The bytes outside Akita's part**: 8 for each counted element, and the frame. -/
def CompactShape.wireBytes (s : CompactShape) : ℕ :=
  s.elements * 8 + s.frameBytes

/-- The frame as a product of its fields. -/
def CompactFrame.fields {E : Type} {s : CompactShape} :
    CompactFrame E s ≃
      (Fin 5 → Fin 256) × (Fin s.commitments → E) × (Fin 8 → Fin 256) × (Fin 8 → Fin 256) where
  toFun o := (o.header, o.values, o.openingLength, o.mainCount)
  invFun p := ⟨p.1, p.2.1, p.2.2.1, p.2.2.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

/-- The output outside Akita's part as the pair of its frame and the game's messages. -/
def CompactWire.fields {Z E : Type} {s : CompactShape} :
    CompactWire Z E s ≃ CompactFrame E s × CompactOutside Z E s where
  toFun o := (o.frame, o.outside)
  invFun p := ⟨p.1, p.2⟩
  left_inv _ := rfl
  right_inv _ := rfl

noncomputable instance {E : Type} [Fintype E] (s : CompactShape) :
    Fintype (CompactFrame E s) := by
  classical
  exact Fintype.ofEquiv _ CompactFrame.fields.symm

noncomputable instance {Z E : Type} [Fintype Z] [Fintype E] (s : CompactShape) :
    Fintype (CompactWire Z E s) := by
  classical
  exact Fintype.ofEquiv _ CompactWire.fields.symm

/-- **The count of the frames**: `256^21` times the opening field's size for each committed
table's value. -/
theorem CompactFrame.card {E : Type} [Fintype E] (s : CompactShape) :
    Fintype.card (CompactFrame E s) = 256 ^ 21 * Fintype.card E ^ s.commitments := by
  classical
  rw [Fintype.card_congr CompactFrame.fields]
  simp only [Fintype.card_prod, Fintype.card_fun, Fintype.card_fin]
  ring

/-- **The output outside Akita's part fits `wireBytes` bytes**: with an opening field of
`|Z|^2` elements and a base field of at most `2^64`, the outputs number at most
`256 ^ wireBytes`. -/
theorem CompactWire.card_le {Z E : Type} [Fintype Z] [Fintype E] (s : CompactShape)
    (hE : Fintype.card E = Fintype.card Z ^ 2) (hZ : Fintype.card Z ≤ 256 ^ 8) :
    Fintype.card (CompactWire Z E s) ≤ 256 ^ s.wireBytes := by
  classical
  rw [Fintype.card_congr CompactWire.fields, Fintype.card_prod, CompactFrame.card,
    CompactOutside.card s hE, hE]
  have frame : (Fintype.card Z ^ 2) ^ s.commitments ≤ 256 ^ (16 * s.commitments) :=
    calc (Fintype.card Z ^ 2) ^ s.commitments = Fintype.card Z ^ (2 * s.commitments) :=
          (pow_mul _ _ _).symm
      _ ≤ (256 ^ 8) ^ (2 * s.commitments) := Nat.pow_le_pow_left hZ _
      _ = 256 ^ (16 * s.commitments) := by rw [← pow_mul, ← mul_assoc]; rfl
  have outside : Fintype.card Z ^ s.elements ≤ 256 ^ (s.elements * 8) :=
    calc Fintype.card Z ^ s.elements ≤ (256 ^ 8) ^ s.elements := Nat.pow_le_pow_left hZ _
      _ = 256 ^ (s.elements * 8) := by rw [← pow_mul, mul_comm]
  calc 256 ^ 21 * (Fintype.card Z ^ 2) ^ s.commitments * Fintype.card Z ^ s.elements
      ≤ 256 ^ 21 * 256 ^ (16 * s.commitments) * 256 ^ (s.elements * 8) :=
        Nat.mul_le_mul (Nat.mul_le_mul_left _ frame) outside
    _ = 256 ^ s.wireBytes := by
        rw [← pow_add, ← pow_add]
        congr 1
        simp only [CompactShape.wireBytes, CompactShape.frameBytes]
        ring

/-- **The frame is 37 bytes with one committed group.** -/
theorem CompactShape.frameBytes_one (s : CompactShape) (none : s.accumulators = 0) :
    s.frameBytes = 37 := by
  simp [CompactShape.frameBytes, CompactShape.commitments, none]

/-- **The frame is 53 bytes with two committed groups.** -/
theorem CompactShape.frameBytes_two (s : CompactShape) (some : s.accumulators ≠ 0) :
    s.frameBytes = 53 := by
  simp [CompactShape.frameBytes, CompactShape.commitments, some]

/-- **The bytes outside Akita's part** are the count's and 37 with one committed group, 53
with two. -/
theorem CompactShape.wireBytes_eq (s : CompactShape) :
    (s.accumulators = 0 → s.wireBytes = s.elements * 8 + 37) ∧
      (s.accumulators ≠ 0 → s.wireBytes = s.elements * 8 + 53) :=
  ⟨fun none => by rw [CompactShape.wireBytes, s.frameBytes_one none],
    fun some => by rw [CompactShape.wireBytes, s.frameBytes_two some]⟩

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

import ProtogaLattice.Implementation.Nebula.Circuit.StepRefinement

/-!
# Field encodings of typed slots

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Ported from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Lifecycle/Nebula/HonestWitness.lean`
(Apache-2.0; see `NOTICE`). Only the names and the imports differ.

Owns the field words that an honest prover writes for typed values: a Boolean as a bit, a number
as its low bits, the field inverse, and the bits of an operation or scan slot, with their decodings.
-/

namespace ProtogaLattice.Exec.Memory

open ProtogaLattice.Protocols.Memory
open Fin.CommRing


/-- A Boolean as a field bit. -/
def bitWord (b : Bool) : F := if b then 1 else 0

theorem bitWord_isBit (b : Bool) : IsBit (bitWord b) := by
  cases b
  · exact Or.inl rfl
  · exact Or.inr rfl

theorem toBool_bitWord (b : Bool) : toBool (bitWord b) = b := by
  cases b
  · exact StepWitness.toBool_zero
  · exact StepWitness.toBool_one

/-- The low `n` bits of `x`, little-endian. -/
def natBits (n x : ℕ) : Fin n → F := fun k => bitWord (x.testBit k)

theorem ofFn_natBits (n x : ℕ) : List.ofFn (natBits n x) = (bitsLE n x).map bitWord := by
  apply List.ext_getElem (by simp [bitsLE])
  intro k _ _
  simp [natBits, bitsLE]

theorem bitWord_bits {l : List Bool} : ∀ x ∈ l.map bitWord, IsBit x := by
  intro x member
  obtain ⟨b, -, rfl⟩ := List.mem_map.mp member
  exact bitWord_isBit b

theorem map_toBool_bitWord (l : List Bool) : (l.map bitWord).map toBool = l := by
  simp [List.map_map, Function.comp_def, toBool_bitWord]

theorem bitsNat_natBits {n x : ℕ} (small : x < 2 ^ n) : bitsNat (natBits n x) = x :=
  bitsLE_injective (bitsNat_lt _) small (by
    rw [bitsLE_bitsNat, ofFn_natBits, map_toBool_bitWord])

theorem bitsWord_natBits {n x : ℕ} (small : x < 2 ^ n) : bitsWord (natBits n x) = natWord x := by
  have bits : ∀ k, IsBit (natBits n x k) := fun _ => bitWord_isBit _
  rw [bitsWord_eq bits, bitsNat_natBits small]

/-- The field inverse, `0` at `0`. -/
def fieldInverse (x : F) : F := @Inv.inv (ZMod fieldModulus) _ x

theorem mul_fieldInverse {x : F} (nonzero : x ≠ 0) : x * fieldInverse x = 1 := by
  let : Fact (Nat.Prime fieldModulus) := ⟨Params.v1_prime⟩
  have key : ∀ y : ZMod fieldModulus, y ≠ 0 → y * y⁻¹ = 1 := fun _ h => mul_inv_cancel₀ h
  exact key x nonzero

/-- The bits of a typed operation slot, with O4 difference bits `diff`. -/
def encodeOp (p : Geometry) (s : OpSlot) (diff : ℕ) : OpSlotBits p :=
  ⟨bitWord s.pad, bitWord s.isWrite, bitWord s.isRam, natBits p.addrWidth s.addr, natBits 32 s.vr,
    natBits 32 s.vw, natBits p.wTs s.rt, natBits p.wTs diff⟩

/-- The bits of a typed scan slot. -/
def encodeScan (p : Geometry) (c : ScanSlot) : ScanSlotBits p :=
  ⟨natBits 32 c.value, natBits p.wTs c.stamp⟩

theorem lane_encodeOp (p : Geometry) (s : OpSlot) (diff : ℕ) :
    (encodeOp p s diff).lane = (s.bits p).map bitWord := by
  simp only [OpSlotBits.lane, encodeOp, OpSlot.bits, ofFn_natBits, List.map_append,
    List.map_cons, List.cons_append, List.nil_append]

theorem lane_encodeScan (p : Geometry) (c : ScanSlot) :
    (encodeScan p c).lane = (c.bits p).map bitWord := by
  simp only [ScanSlotBits.lane, encodeScan, ScanSlot.bits, ofFn_natBits, List.map_append]

theorem decode_encodeOp {p : Geometry} {s : OpSlot} (fits : s.Fits p) (diff : ℕ) :
    (encodeOp p s diff).decode = s := by
  obtain ⟨addr, vr, vw, rt⟩ := fits
  simp only [OpSlotBits.decode, encodeOp, toBool_bitWord, bitsNat_natBits addr,
    bitsNat_natBits vr, bitsNat_natBits vw, bitsNat_natBits rt]

theorem decode_encodeScan {p : Geometry} {c : ScanSlot} (fits : c.Fits p) :
    (encodeScan p c).decode = c := by
  obtain ⟨value, stamp⟩ := fits
  simp only [ScanSlotBits.decode, encodeScan, bitsNat_natBits value, bitsNat_natBits stamp]

end ProtogaLattice.Exec.Memory

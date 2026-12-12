import ProtogaLattice.Proofs.Nebula.Memory.Unified
import ProtogaLattice.Spec.Parameters.Modulus

/-!
# Decoded slot constraints for exact memory

DR-038. Once the bit lanes have been decoded, multiplication by a flag gates a
field equality. The unused high address bits pack to the quotient by the bank size.
-/

namespace ProtogaLattice.Protocols.Memory.Unified

open ProtogaLattice.Params

variable {p : Geometry} {s : OpSlot} {prior gap : ℕ}

structure GeometryBounds (p : Geometry) : Prop where
  stamp : 2^p.wTs ≤ 2^31
  address : 2^p.addrWidth ≤ 2^30
  room : p.bOps < 2^p.wTs

theorem automaticWasmBounds {romBits ramBits slots : ℕ}
    (rom : romBits ≤ 13) (ram : ramBits ≤ 10) (positive : 0 < slots) (ports : slots ≤ 4096)
    (scan n steps : ℕ) :
    let p : Geometry := ⟨romBits, ramBits, slots.log2 + 1, slots, scan, n, steps⟩
    GeometryBounds p ∧ p.FitsWord v1Modulus := by
  have width : slots.log2 + 1 ≤ 13 :=
    (Nat.log2_lt positive.ne').mpr (by omega)
  refine ⟨⟨Nat.pow_le_pow_right (by decide) (width.trans (by decide)), ?_, Nat.lt_log2_self⟩, ?_⟩
  · exact Nat.pow_le_pow_right (by decide) (max_le (rom.trans (by decide)) (ram.trans (by decide)))
  · have cells := Nat.add_le_add (Nat.pow_le_pow_right (n := 2) (by decide) rom)
      (Nat.pow_le_pow_right (n := 2) (by decide) ram)
    exact (Nat.mul_le_mul cells (Nat.pow_le_pow_right (n := 2) (by decide)
      (Nat.add_le_add_left width 32))).trans (by decide)

def padSum (s : OpSlot) (gap : ℕ) :=
  s.isRam.toNat + s.isWrite.toNat + s.addr + s.vr + s.rt + gap

structure Guards (p : Geometry) (prior : ℕ) (s : OpSlot) (gap : ℕ) : Prop where
  bits : s.Fits p
  gapBits : gap < 2^p.wTs
  pad : s.pad = true → padSum s gap % v1Modulus = 0
  read : s.isWrite = false → s.vw % v1Modulus = s.vr % v1Modulus
  write : s.isWrite = true → s.isRam = true
  rom : s.isRam = false → (s.addr / p.romSize) % v1Modulus = 0
  ram : s.isRam = true → (s.addr / p.ramSize) % v1Modulus = 0
  stamp : (if s.pad then 0 else prior) % v1Modulus = (s.rt + gap) % v1Modulus

theorem guards_iff (bounds : GeometryBounds p) (count : prior < 2^p.wTs) :
    (∃ gap, Guards p prior s gap) ↔
      s.Fits p ∧ s.Rows p ∧ (s.pad = false → s.rt ≤ prior) := by
  have q : v1Modulus = 18446744073709551557 := rfl
  obtain ⟨ts,addr,-⟩ := bounds
  constructor
  · rintro ⟨d, fits, small, pad, read, write, rom, ram, stamp⟩
    obtain ⟨ha,hr,hw,ht⟩ := fits
    have range (b : ℕ) (hb : 0 < b) (h : s.addr / b % v1Modulus = 0) : s.addr < b := by
      have le := Nat.div_le_self s.addr b
      rw [Nat.mod_eq_of_lt (by omega)] at h
      exact (Nat.div_lt_iff_lt_mul hb).mp (show s.addr / b < 1 by omega) |>.trans_le (by simp)
    have keep : s.isWrite = false → s.vw = s.vr := by
      intro hs
      simpa only [Nat.mod_eq_of_lt (show s.vw < v1Modulus by omega),
        Nat.mod_eq_of_lt (show s.vr < v1Modulus by omega)] using read hs
    refine ⟨⟨ha,hr,hw,ht⟩, ⟨keep, write, fun h => range _ (Nat.two_pow_pos _) (rom h),
      fun h => range _ (Nat.two_pow_pos _) (ram h), ?_⟩, ?_⟩
    · intro h
      specialize pad h
      have bankBit : s.isRam.toNat ≤ 1 := by cases s.isRam <;> decide
      have storeBit : s.isWrite.toNat ≤ 1 := by cases s.isWrite <;> decide
      rw [Nat.mod_eq_of_lt (show padSum s d < v1Modulus by unfold padSum; omega)] at pad
      unfold padSum at pad
      cases s with
      | mk inactive store bank a r w t =>
        change inactive = true at h
        subst inactive
        cases store <;> cases bank <;> simp [OpSlot.padSlot] at pad keep ⊢
        omega
    · intro h
      rw [h, ite_eq_right (by decide : ¬false = true), Nat.mod_eq_of_lt (show prior < v1Modulus by omega),
        Nat.mod_eq_of_lt (show s.rt + d < v1Modulus by omega)] at stamp
      omega
  · rintro ⟨fits, rows, older⟩
    let d := if s.pad then 0 else prior - s.rt
    refine ⟨d, fits, ?_, ?_, fun h => congrArg (· % v1Modulus) (rows.readKeeps h),
      rows.noRomWrite, ?_, ?_, ?_⟩
    · unfold d
      split <;> omega
    · intro h
      have eq := rows.padZero h
      subst s
      rfl
    · intro h
      rw [Nat.div_eq_of_lt (rows.romRange h), Nat.zero_mod]
    · intro h
      rw [Nat.div_eq_of_lt (rows.ramRange h), Nat.zero_mod]
    · cases h : s.pad with
      | true =>
        have eq := rows.padZero h
        subst s
        rfl
      | false => simp [d, h, Nat.add_sub_of_le (older h)]

def SlotRows (p : Geometry) : ℕ → List OpSlot → Prop
  | _, [] => True
  | k, x :: xs => (∃ d, Guards p k x d) ∧ SlotRows p (if x.pad then k else k+1) xs

theorem slotRows_iff (bounds : GeometryBounds p) {slots : List OpSlot}
    (count : prior + slots.length < 2^p.wTs) :
    SlotRows p prior slots ↔
      (∀ x ∈ slots, x.Fits p ∧ x.Rows p) ∧
      ∀ o ∈ activeOps prior slots, o.rt < o.wt := by
  induction slots generalizing prior with
  | nil => simp [SlotRows, activeOps]
  | cons x xs ih =>
    rw [List.length_cons] at count
    rw [SlotRows, guards_iff bounds (by omega : prior < 2^p.wTs), ih (by split <;> omega)]
    cases pad : x.pad <;> simp [activeOps, OpSlot.port, pad, and_assoc, and_left_comm,
      and_comm]

theorem step_facts {σ : Type} {app : Transition σ} {w : Step σ}
    (bounds : GeometryBounds p) (width : w.slots.length = p.bOps)
    (application : app w.input w.ports w.output)
    (initial : ∀ i < p.cells, (w.before.memory i).value < 2^32)
    (final : w.after.memory.Fits p)
    (slots : SlotRows p 0 w.slots) :
    StepFacts p app w := by
  have room : 0 + w.slots.length < 2^p.wTs := by rw [Nat.zero_add, width]; exact bounds.room
  obtain ⟨rows,fresh⟩ := (slotRows_iff bounds room).mp slots
  have small (o : MemOp) (ho : o ∈ activeOps 0 w.slots) :
      (o.write p).Small p ∧ (o.read p).Small p := by
    obtain ⟨s,hs,port,-,-,hi⟩ := mem_activeOps ho
    have valid := port_valid (rows _ hs).2 (rows _ hs).1 port
    have lt := Nat.lt_of_le_of_lt (hi.trans (Nat.add_le_add_left (List.length_filterMap_le _ _) 0)) room
    exact ⟨⟨lt, valid.globalIndex_lt, valid.2.2.1⟩,
      ⟨(fresh _ ho).trans lt, valid.globalIndex_lt, valid.2.1⟩⟩
  refine ⟨width, application, rows, fresh, ?_⟩
  intro t ht
  rcases Multiset.mem_add.mp ht with h | h
  · rcases List.mem_append.mp (Multiset.mem_coe.mp h) with cell | op
    · obtain ⟨i, hi, rfl⟩ := List.mem_map.mp cell
      have lt := List.mem_range.mp hi
      exact ⟨Nat.two_pow_pos _, lt, initial i lt⟩
    · obtain ⟨o, ho, rfl⟩ := List.mem_map.mp op
      exact (small _ ho).1
  · rcases List.mem_append.mp (Multiset.mem_coe.mp h) with op | cell
    · obtain ⟨o, ho, rfl⟩ := List.mem_map.mp op
      exact (small _ ho).2
    · obtain ⟨i, hi, rfl⟩ := List.mem_map.mp cell
      have lt := List.mem_range.mp hi
      exact ⟨(final i lt).2, lt, (final i lt).1⟩

theorem rows_hold {K σ : Type} [Field K] {app : Transition σ} {w : Step σ}
    (bounds : GeometryBounds p) (width : w.slots.length = p.bOps)
    (application : app w.input w.ports w.output)
    (initial : ∀ i < p.cells, (w.before.memory i).value < 2^32)
    (final : w.after.memory.Fits p)
    (slots : SlotRows p 0 w.slots)
    (wiring : Network (source K p w.before w.slots) (target K p w.after w.slots)) :
    Holds K p app w :=
  ⟨step_facts bounds width application initial final slots, wiring⟩

theorem covered_rows_hold {K σ : Type} [Field K] {app : Transition σ} {w : Step σ}
    (bounds : GeometryBounds p) (width : w.slots.length = p.bOps)
    (application : app w.input w.ports w.output)
    (initial : ∀ i < p.cells, (w.before.memory i).value < 2^32)
    (final : w.after.memory.Fits p)
    (slots : SlotRows p 0 w.slots)
    (wiring : Covers K p w)
    (rom : ∀ i < p.romSize, (w.after.memory i).value = (w.before.memory i).value) :
    Covered K p app w :=
  ⟨step_facts bounds width application initial final slots, wiring, rom⟩

theorem holds_iff_rows {K σ : Type} [Field K] {app : Transition σ} {w : Step σ}
    (bounds : GeometryBounds p) :
    Holds K p app w ↔
      w.slots.length = p.bOps ∧ app w.input w.ports w.output ∧
      (∀ i < p.cells, (w.before.memory i).value < 2^32) ∧ w.after.memory.Fits p ∧
      SlotRows p 0 w.slots ∧
      Network (source K p w.before w.slots) (target K p w.after w.slots) := by
  constructor
  · intro h
    have room : 0 + w.slots.length < 2^p.wTs := by rw [Nat.zero_add, h.width]; exact bounds.room
    refine ⟨h.width, h.application, ?_, ?_, (slotRows_iff bounds room).mpr ⟨h.rows,h.fresh⟩,
      h.wiring⟩
    · intro i hi
      have mem : (0, i, (w.before.memory i).value) ∈ inputs p w.before w.slots :=
        List.mem_append_left _ (List.mem_map.mpr ⟨i, List.mem_range.mpr hi, rfl⟩)
      exact (h.ranges _ (Multiset.mem_add.mpr (.inl (Multiset.mem_coe.mpr mem)))).2.2
    · intro i hi
      have mem : ((w.after.memory i).stamp, i, (w.after.memory i).value) ∈
          targets p w.after w.slots :=
        List.mem_append_right _ (List.mem_map.mpr ⟨i, List.mem_range.mpr hi, rfl⟩)
      have small := h.ranges _ (Multiset.mem_add.mpr (.inr (Multiset.mem_coe.mpr mem)))
      exact ⟨small.2.2, small.1⟩
  · rintro ⟨width, app, initial, final, slots, wiring⟩
    exact rows_hold bounds width app initial final slots wiring

end ProtogaLattice.Protocols.Memory.Unified

import ProtogaLattice.Implementation.Nebula.Circuit.JointSlots
import ProtogaLattice.Implementation.Nebula.Circuit.JointRouting

/-!
# Ordered ports and packed records

DR-038. The counter before a slot gives the stamp of its predecessor plus the gap
for an active slot. The two wire lists include every padding zero.
-/

namespace ProtogaLattice.Exec.Memory.Joint

open ProtogaLattice.Protocols.Memory Unified
open Fin.CommRing

local notation "K" => ZMod fieldModulus

variable {p : Geometry}

def record (p : Geometry) (address stamp value : Expr) : Expr :=
  value + Expr.const (natWord (2^32)) * stamp + Expr.const (natWord (2^(32+p.wTs))) * address

theorem record_value {address stamp value : Expr} {v : Env} {g t x : ℕ}
    (a : address.eval v = natWord g) (s : stamp.eval v = natWord t) (b : value.eval v = natWord x) :
    evalZ v (record p address stamp value) = ((Tuple.word p (t,g,x) : ℕ) : K) := by
  simp only [evalZ, record, Expr.eval_hadd, Expr.eval_hmul, a, s, b]
  change toZ (natWord x + natWord (2^32) * natWord t + natWord (2^(32+p.wTs)) * natWord g) = _
  rw [← natWord_mul, ← natWord_mul, ← natWord_add, ← natWord_add]
  exact toZ_ofNat _

def advance (k : ℕ) (s : OpSlot) := if s.pad then k else k+1

def portWord (p : Geometry) (write : Bool) (k : ℕ) (s : OpSlot) : K :=
  match s.port with
  | none => 0
  | some a => (((if write then MemOp.write p else MemOp.read p) ⟨a,s.rt,k+1⟩).word p : K)

namespace SlotForm

def packed (s : SlotForm p) (write : Bool) : Expr :=
  let addr := Expr.bits s.address + s.ram * Expr.const (natWord p.romSize)
  let stamp := if write then Expr.bits s.stamp + Expr.bits s.gap + (1 - s.pad) else Expr.bits s.stamp
  record p addr stamp (if write then Expr.bits s.write else Expr.bits s.read)

theorem step_count {v : Env} {s : SlotForm p} {prior : Expr} {k : ℕ}
    (start : prior.eval v = natWord k) (ok : ValidSlot p k (s.values v)) :
    (prior + (1 - s.pad)).eval v = natWord (advance k (s.values v).decode) := by
  have bit : IsBit (s.pad.eval v) := (lane_bits ok.bits).1
  rw [Expr.eval_hadd, Expr.eval_sub, Expr.eval_one, start]
  change _ = natWord (if toBool (s.pad.eval v) then k else k+1)
  rcases bit with h | h <;> simp [h, StepWitness.toBool_zero, StepWitness.toBool_one, natWord_add,
    natWord_one]

theorem packed_value {k : ℕ} {s : SlotForm p} {v : Env} (write : Bool)
    (bounds : GeometryBounds p) (small : k < 2^p.wTs) (ok : ValidSlot p k (s.values v)) :
    evalZ v (s.packed write) = portWord p write k (s.values v).decode := by
  let b := s.values v
  let x := b.decode
  obtain ⟨pb,_,rb,ab,vr,vw,rt⟩ := lane_bits ok.bits
  have addr : (Expr.bits s.address + s.ram * Expr.const (natWord p.romSize)).eval v =
      natWord (if x.isRam then p.romSize + x.addr else x.addr) := by
    rw [Expr.eval_hadd, Expr.eval_hmul, Expr.eval_bits]
    change bitsWord b.addr + b.isRam * natWord p.romSize =
      natWord (if toBool b.isRam then p.romSize + bitsNat b.addr else bitsNat b.addr)
    rw [bitsWord_eq ab]
    rcases (show IsBit b.isRam from rb) with h | h <;>
      simp [h, StepWitness.toBool_zero, StepWitness.toBool_one, natWord_add, add_comm] <;> rfl
  have readStamp : (Expr.bits s.stamp).eval v = natWord x.rt := by
    rw [Expr.eval_bits]
    exact bitsWord_eq rt
  have readValue : (Expr.bits s.read).eval v = natWord x.vr := by
    rw [Expr.eval_bits]
    exact bitsWord_eq vr
  have writeValue : (Expr.bits s.write).eval v = natWord x.vw := by
    rw [Expr.eval_bits]
    exact bitsWord_eq vw
  have writeStamp : (Expr.bits s.stamp + Expr.bits s.gap + (1 - s.pad)).eval v =
      natWord (if x.pad then 0 else k+1) := by
    have eq := ((equations_iff ok.bits ok.gap k).mpr ok.guards).2.2.2.2.2
    rw [Expr.eval_hadd, Expr.eval_hadd, Expr.eval_bits, Expr.eval_bits, Expr.eval_sub, Expr.eval_one]
    change bitsWord b.rt + bitsWord b.diff + (1 - b.pad) =
      natWord (if toBool b.pad then 0 else k+1)
    rw [← eq]
    rcases (show IsBit b.pad from pb) with h | h <;>
      simp [b] at h <;> simp [b,h,StepWitness.toBool_zero,StepWitness.toBool_one,natWord_zero,
        natWord_one,natWord_add]
  change _ = portWord p write k x
  have clear : x.pad = true → x = OpSlot.padSlot :=
    ((guards_iff bounds small).mp ⟨_,ok.guards⟩).2.1.padZero
  cases write
  · rw [packed, ite_eq_right (by decide : ¬false = true), ite_eq_right (by decide : ¬false = true),
      record_value addr readStamp readValue]
    by_cases h : x.pad = true
    · rw [clear h]; simp [portWord, OpSlot.port, OpSlot.padSlot, Tuple.word]
    · simp [portWord, OpSlot.port, h, MemOp.read, PortAccess.globalIndex]
  · simp only [packed, ite_true]
    rw [record_value addr writeStamp writeValue]
    by_cases h : x.pad = true
    · rw [clear h]; simp [portWord, OpSlot.port, OpSlot.padSlot, Tuple.word]
    · simp [portWord, OpSlot.port, h, MemOp.write, PortAccess.globalIndex]

end SlotForm

abbrev Access (p : Geometry) := OpSlotBits p × F
abbrev AccessForm (p : Geometry) := SlotForm p × Expr

def accessValues (env : Env) (x : AccessForm p) : Access p :=
  (x.1.values env, x.2.eval env)

def slots (xs : List (Access p)) : List OpSlot := xs.map fun x => x.1.decode

def Checked (p : Geometry) : ℕ → List (Access p) → Prop
  | _, [] => True
  | k, x :: xs => x.2 = natWord k ∧ ValidSlot p k x.1 ∧ Checked p (advance k x.1.decode) xs

def operationRows : Expr → List (AccessForm p) → List Expr
  | _, [] => []
  | prev, x :: xs => (x.2 - prev) :: (x.1.checks x.2 ++ operationRows (x.2 + (1 - x.1.pad)) xs)

theorem operationRows_iff (xs : List (AccessForm p)) (v : Env) {prev : Expr} {k : ℕ}
    (start : prev.eval v = natWord k) :
    ConstraintsHold v (operationRows prev xs) ↔ Checked p k (xs.map (accessValues v)) := by
  induction xs generalizing k prev with
  | nil => simp [operationRows, ConstraintsHold, Checked]
  | cons x xs ih =>
    rw [operationRows, Waksman.holds_cons, eval_sub_eq_zero, start, hold_append,
      List.map_cons, Checked]
    refine and_congr_right fun count => ?_
    rw [SlotForm.checks_iff x.1 v x.2 k count]
    exact and_congr_right fun ok => ih (SlotForm.step_count count ok)

theorem Checked.slotRows {xs : List (Access p)} {k : ℕ} (c : Checked p k xs) :
    SlotRows p k (slots xs) := by
  induction xs generalizing k with
  | nil => trivial
  | cons x xs ih =>
    obtain ⟨_,h,t⟩ := c
    exact ⟨⟨_,h.guards⟩,ih t⟩

theorem Checked.wellFormed {xs : List (Access p)} {k : ℕ} (c : Checked p k xs)
    (bounds : GeometryBounds p) (small : k + xs.length < 2^p.wTs) :
    ∀ x ∈ xs, x.1.WellFormed := by
  induction xs generalizing k with
  | nil => simp
  | cons x xs ih =>
    rw [List.length_cons] at small
    obtain ⟨_,h,t⟩ := c
    exact List.forall_mem_cons.mpr
      ⟨h.wellFormed bounds (by omega), ih t (by unfold advance; split <;> omega)⟩

theorem encode_slots {ss : List OpSlot} {k : ℕ} (h : SlotRows p k ss) :
    ∃ xs : List (Access p), slots xs = ss ∧ Checked p k xs := by
  induction ss generalizing k with
  | nil => exact ⟨[],rfl,trivial⟩
  | cons s ss ih =>
    obtain ⟨⟨d,g⟩,rest⟩ := h
    obtain ⟨xs,hxs,t⟩ := ih rest
    refine ⟨(encodeOp p s d, natWord k)::xs, ?_, rfl, encode_valid g, ?_⟩
    · simp [slots,decode_encodeOp g.bits,← hxs]
    · change Checked p (advance k (encodeOp p s d).decode) xs
      rw [decode_encodeOp g.bits]
      exact t

theorem operation_values {xs : List (AccessForm p)} {v : Env} {k : ℕ} (write : Bool)
    (bounds : GeometryBounds p) (small : k + xs.length < 2^p.wTs)
    (ok : Checked p k (xs.map (accessValues v))) :
    (xs.map fun x => x.1.packed write).map (evalZ v) =
      wireWords K p (if write then MemOp.write p else MemOp.read p) k
        (slots (xs.map (accessValues v))) := by
  induction xs generalizing k with
  | nil => rfl
  | cons x xs ih =>
    rw [List.length_cons] at small
    rw [List.map_cons, Checked] at ok
    obtain ⟨_,ok,rest⟩ := ok
    have rem := ih (k := advance k (accessValues v x).1.decode)
      (by unfold advance; split <;> omega) rest
    rw [List.map_cons, List.map_cons, SlotForm.packed_value write bounds (by omega : k < _) ok, rem]
    change portWord p write k (accessValues v x).1.decode :: _ = _
    simp only [slots, List.map_cons, wireWords, portWord, advance]
    cases h : (accessValues v x).1.decode.pad <;> simp [OpSlot.port,h]

end ProtogaLattice.Exec.Memory.Joint

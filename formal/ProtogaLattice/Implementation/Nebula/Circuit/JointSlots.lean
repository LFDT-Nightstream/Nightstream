import ProtogaLattice.Implementation.Nebula.Circuit.BlockProgram
import ProtogaLattice.Proofs.Nebula.Circuit.Encodings
import ProtogaLattice.Proofs.Nebula.Memory.JointRows

/-!
# Joint memory slot equations

DR-038. The field equations for padding, reads, stores, bank bounds and local timestamps
are equivalent to the decoded guards on bit inputs.

`padSlot_tail` is adapted from SuperNeo at `4630ccf`,
`NightstreamFPrime/Lifecycle/Nebula/HonestRows.lean` (Apache-2.0, see `NOTICE`).
-/

namespace ProtogaLattice.Exec.Memory.Joint

open ProtogaLattice.Protocols.Memory Unified
open Fin.CommRing

variable {p : Geometry}

theorem chunk_drop_div (l : List Bool) (r : ℕ) :
    chunkValue (l.drop r) = chunkValue l / 2^r := by
  induction r generalizing l with
  | zero => simp
  | succ r ih =>
    cases l with
    | nil => simp [chunkValue]
    | cons b l =>
      have half : (b.toNat + 2 * chunkValue l) / 2 = chunkValue l := by
        cases b <;> simp [Nat.add_mul_div_left]
      rw [List.drop_succ_cons, ih, chunkValue, pow_succ', ← Nat.div_div_eq_div_mul, half]

theorem chunk_high {n : ℕ} {v : Fin n → F} (bits : ∀ k, IsBit (v k)) (r : ℕ) :
    chunkWord ((List.ofFn v).drop r) = natWord (bitsNat v / 2^r) := by
  rw [chunkWord_eq, List.map_drop, chunk_drop_div]
  · rfl
  · intro x hx
    obtain ⟨i,rfl⟩ := List.mem_ofFn.mp (List.mem_of_mem_drop hx)
    exact bits i

theorem bitWord_toBool {x : F} (h : IsBit x) : bitWord (toBool x) = x := by
  rcases h with rfl | rfl <;> rfl

theorem canonical_bits {n : ℕ} {v : Fin n → F} (h : ∀ k, IsBit (v k)) :
    natBits n (bitsNat v) = v := by
  apply List.ofFn_injective
  rw [ofFn_natBits, bitsLE_bitsNat]
  simp [Function.comp_def, List.map_ofFn, bitWord_toBool, h]

structure ValidSlot (p : Geometry) (prior : ℕ) (s : OpSlotBits p) : Prop where
  bits : ∀ x ∈ s.lane, IsBit x
  gap : ∀ k, IsBit (s.diff k)
  guards : Guards p prior s.decode (bitsNat s.diff)

theorem lane_bits {s : OpSlotBits p} (bits : ∀ x ∈ s.lane, IsBit x) :
    IsBit s.pad ∧ IsBit s.isWrite ∧ IsBit s.isRam ∧
    (∀ k, IsBit (s.addr k)) ∧ (∀ k, IsBit (s.vr k)) ∧
    (∀ k, IsBit (s.vw k)) ∧ (∀ k, IsBit (s.rt k)) := by
  simp only [OpSlotBits.lane, List.mem_append, List.mem_cons, List.mem_ofFn] at bits
  refine ⟨bits _ (by simp), bits _ (by simp), bits _ (by simp), fun k => bits _ ?_,
    fun k => bits _ ?_, fun k => bits _ ?_, fun k => bits _ ?_⟩ <;> simp

private theorem padSlot_tail (p : Geometry) : ∀ b ∈ (OpSlot.padSlot.bits p).tail, b = false := by
  intro b member
  simp only [OpSlot.padSlot, OpSlot.bits, bitsLE, Nat.zero_testBit, List.cons_append,
    List.tail_cons, List.mem_cons, List.mem_append, List.mem_map, List.mem_range] at member
  aesop

theorem ValidSlot.wellFormed {prior : ℕ} {s : OpSlotBits p} (v : ValidSlot p prior s)
    (bounds : GeometryBounds p) (small : prior < 2^p.wTs) : s.WellFormed := by
  obtain ⟨_,store,_,_,r,w,_⟩ := lane_bits v.bits
  have rows := ((guards_iff bounds small).mp ⟨_,v.guards⟩).2.1
  refine ⟨v.bits, ?_, ?_⟩
  · intro pad x hx
    have clear := rows.padZero (StepWitness.toBool_true.mpr pad)
    have eq := s.decode_bits
    rw [clear] at eq
    have mem : toBool x ∈ (OpSlot.padSlot.bits p).tail := by
      rw [eq, ← List.map_tail]
      exact List.mem_map_of_mem hx
    exact (StepWitness.toBool_false (v.bits x (List.mem_of_mem_tail hx))).mp
      (padSlot_tail p _ mem)
  · rcases store with h | h
    · have keep : bitsNat s.vw = bitsNat s.vr :=
        rows.readKeeps ((StepWitness.toBool_false (Or.inl h)).mpr h)
      rw [bitsWord_eq r, bitsWord_eq w, keep, sub_self, mul_zero]
    · rw [h, sub_self, zero_mul]

structure SlotForm (p : Geometry) where
  pad : Expr
  store : Expr
  ram : Expr
  address : Fin p.addrWidth → Expr
  read : Fin 32 → Expr
  write : Fin 32 → Expr
  stamp : Fin p.wTs → Expr
  gap : Fin p.wTs → Expr

namespace SlotForm

def values (s : SlotForm p) (v : Env) : OpSlotBits p :=
  ⟨s.pad.eval v, s.store.eval v, s.ram.eval v, Expr.eval v ∘ s.address, Expr.eval v ∘ s.read,
    Expr.eval v ∘ s.write, Expr.eval v ∘ s.stamp, Expr.eval v ∘ s.gap⟩

def lane (s : SlotForm p) : List Expr :=
  [s.pad, s.store, s.ram] ++ List.ofFn s.address ++ List.ofFn s.read ++
    List.ofFn s.write ++ List.ofFn s.stamp

def checks (s : SlotForm p) (prior : Expr) : List Expr :=
  s.lane.map bitRow ++ (List.ofFn s.gap).map bitRow ++
    [s.pad * (s.ram + s.store + Expr.bits s.address + Expr.bits s.read +
       Expr.bits s.stamp + Expr.bits s.gap),
     (1 - s.store) * (Expr.bits s.write - Expr.bits s.read),
     s.store * (1 - s.ram),
     (1 - s.ram) * Expr.chunk ((List.ofFn s.address).drop p.r),
     s.ram * Expr.chunk ((List.ofFn s.address).drop p.μ),
     (1 - s.pad) * prior - (Expr.bits s.stamp + Expr.bits s.gap)]

def guardEquations (s : OpSlotBits p) (prior : F) : Prop :=
  s.pad * (s.isRam + s.isWrite + bitsWord s.addr + bitsWord s.vr + bitsWord s.rt +
      bitsWord s.diff) = 0 ∧
  (1 - s.isWrite) * (bitsWord s.vw - bitsWord s.vr) = 0 ∧
  s.isWrite * (1 - s.isRam) = 0 ∧
  (1 - s.isRam) * chunkWord ((List.ofFn s.addr).drop p.r) = 0 ∧
  s.isRam * chunkWord ((List.ofFn s.addr).drop p.μ) = 0 ∧
  (1 - s.pad) * prior = bitsWord s.rt + bitsWord s.diff

theorem checks_equations (s : SlotForm p) (v : Env) (prior : Expr) :
    ConstraintsHold v (s.checks prior) ↔ (∀ x ∈ (s.values v).lane, IsBit x) ∧
      (∀ k, IsBit ((s.values v).diff k)) ∧ guardEquations (s.values v) (prior.eval v) := by
  rw [checks, hold_append, hold_append, hold_bits, hold_bits, and_assoc]
  have laneEq : s.lane.map (Expr.eval v) = (s.values v).lane := by
    simp [lane, OpSlotBits.lane, values, List.map_ofFn]
  rw [laneEq, List.map_ofFn, List.forall_mem_ofFn_iff]
  simp only [ConstraintsHold, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true,
    and_true, Expr.eval_hmul, Expr.eval_hadd, Expr.eval_sub, Expr.eval_bits, Expr.eval_one,
    Expr.eval_chunk, List.map_drop, List.map_ofFn]
  simp only [guardEquations, values, Function.comp_def, sub_eq_zero]

theorem gate_true {x y : F} (h : IsBit x) :
    x * y = 0 ↔ (toBool x = true → y = 0) := by
  rcases h with rfl | rfl <;> simp [StepWitness.toBool_zero, StepWitness.toBool_one]

theorem gate_false {x y : F} (h : IsBit x) :
    (1-x) * y = 0 ↔ (toBool x = false → y = 0) := by
  rcases h with rfl | rfl <;> simp [StepWitness.toBool_zero, StepWitness.toBool_one]

theorem equations_iff {s : OpSlotBits p} (bits : ∀ x ∈ s.lane, IsBit x)
    (gap : ∀ k, IsBit (s.diff k)) (prior : ℕ) :
    guardEquations s (natWord prior) ↔ Guards p prior s.decode (bitsNat s.diff) := by
  obtain ⟨pad,store,ram,addr,vr,vw,rt⟩ := lane_bits bits
  have padEq : s.isRam + s.isWrite + bitsWord s.addr + bitsWord s.vr + bitsWord s.rt +
      bitsWord s.diff = natWord (padSum s.decode (bitsNat s.diff)) := by
    simp only [padSum, OpSlotBits.decode, natWord_add, natWord_toBool ram,
      natWord_toBool store, bitsWord_eq addr, bitsWord_eq vr, bitsWord_eq rt, bitsWord_eq gap]
  have mult : (1 - s.pad) * natWord prior = natWord (if s.decode.pad then 0 else prior) := by
    rcases pad with h | h <;> simp [OpSlotBits.decode, h, StepWitness.toBool_zero,
      StepWitness.toBool_one, natWord_zero]
  rw [guardEquations, padEq, gate_true pad, gate_false store, gate_true store, gate_false ram,
    gate_true ram, chunk_high addr, chunk_high addr, mult, bitsWord_eq rt, bitsWord_eq gap,
    ← natWord_add, bitsWord_eq vw, bitsWord_eq vr, sub_eq_zero, sub_eq_zero, eq_comm (a := (1:F)),
    ← StepWitness.toBool_true]
  have eq (a b : ℕ) : natWord a = natWord b ↔ a % fieldModulus = b % fieldModulus :=
    Fin.ext_iff
  have zero (a : ℕ) : natWord a = 0 ↔ a % fieldModulus = 0 := Fin.ext_iff
  simp only [zero, eq]
  exact ⟨fun ⟨a,b,c,d,e,f⟩ => ⟨s.decode_fits,bitsNat_lt _,a,b,c,d,e,f⟩,
    fun h => ⟨h.pad,h.read,h.write,h.rom,h.ram,h.stamp⟩⟩

theorem checks_iff (s : SlotForm p) (v : Env) (a : Expr) (k : ℕ) (count : a.eval v = natWord k) :
    ConstraintsHold v (s.checks a) ↔ ValidSlot p k (s.values v) := by
  rw [checks_equations,count]
  exact ⟨fun ⟨bits,gap,eq⟩ => ⟨bits,gap,(equations_iff bits gap _).mp eq⟩,
    fun h => ⟨h.bits,h.gap,(equations_iff h.bits h.gap _).mpr h.guards⟩⟩

end SlotForm

theorem encode_valid {s : OpSlot} {k d : ℕ} (g : Guards p k s d) :
    ValidSlot p k (encodeOp p s d) := by
  refine ⟨by rw [lane_encodeOp]; exact bitWord_bits, fun _ => bitWord_isBit _, ?_⟩
  rw [decode_encodeOp g.bits]
  change Guards p k s (bitsNat (natBits p.wTs d))
  rwa [bitsNat_natBits g.gapBits]

end ProtogaLattice.Exec.Memory.Joint

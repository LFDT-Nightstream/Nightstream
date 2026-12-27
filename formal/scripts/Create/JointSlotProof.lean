import scripts.Create.Joint
import tests.Meta.AxiomAudit
import ProtogaLattice.Implementation.Nebula.Circuit.JointOperations

namespace CreateHistory.JointCircuit.Slot

open ProtogaLattice.Exec Circuit Memory Memory.Joint
open ProtogaLattice.Protocols.Memory Unified
open Fin.CommRing

variable {p : Geometry}

theorem switch_iff (a b x : Linear) (z : Memory.Env) :
    let (u, v) := JointProgram.switchGuard a b x
    let y := JointProgram.switchOther a b x
    (Row.zeroProduct u v).Holds z ↔
      (x.eval z = a.eval z ∧ y.eval z = b.eval z) ∨
      (x.eval z = b.eval z ∧ y.eval z = a.eval z) := by
  let _ : Fact fieldModulus.Prime := ⟨ProtogaLattice.Params.v1_prime⟩
  simp only [JointProgram.switchGuard, JointProgram.switchOther, Row.zeroProduct_holds,
    Lin.eval_sub, Lin.eval_add, sub_eq_zero]
  constructor
  · rintro (h | h) <;> simp [h]
  · rintro (⟨h, _⟩ | ⟨h, _⟩)
    · exact Or.inl h
    · exact Or.inr h

#audit_axioms CreateHistory.JointCircuit.Slot.switch_iff

def values (s : Slot p) (z : Memory.Env) : OpSlotBits p :=
  ⟨1 - z s.active, z s.store, z s.ram, z ∘ s.address, z ∘ s.read,
    z ∘ s.write, z ∘ s.stamp, z ∘ s.gap⟩

theorem eval_chunk (z : Memory.Env) (xs : List ℕ) :
    (chunk xs).eval z = chunkWord (xs.map z) := by
  induction xs with
  | nil => simp [chunk, chunkWord]
  | cons x xs ih => simp [chunk, chunkWord, ih]

theorem guards_iff (s : Slot p) (z : Memory.Env) (prior : Linear) :
    RowsHold z (s.guards prior) ↔ SlotForm.guardEquations (s.values z) (prior.eval z) := by
  have sub (x y : JointProgram.Expr) : x - y = .sub x y := rfl
  have add (x y : JointProgram.Expr) : x + y = .add x y := rfl
  simp only [guards, JointProgram.operation, add, sub, List.map_cons, List.map_nil,
    lowerExpr, wires, rowsHold_cons, rowsHold_nil, and_true, Row.product_holds,
    Lin.eval_ofConst, Lin.eval_zero, Lin.eval_var, Lin.eval_sub, Lin.eval_add,
    eval_chunk, SlotForm.guardEquations, values, bitsWord, List.map_ofFn, List.map_drop,
    sub_sub_cancel]

private theorem bit_complement (x : F) : IsBit (1 - x) ↔ IsBit x := by
  have flip (y : F) (h : IsBit y) : IsBit (1 - y) := by
    rcases h with rfl | rfl <;> simp [IsBit]
  exact ⟨fun h => by simpa using flip _ h, flip x⟩

private theorem bitRows (z : Memory.Env) (xs : List ℕ) :
    RowsHold z (xs.map fun i => Row.bit (Lin.var i)) ↔ ∀ i ∈ xs, IsBit (z i) := by
  let _ : Fact fieldModulus.Prime := ⟨ProtogaLattice.Params.v1_prime⟩
  simp [RowsHold, Row.bit_holds, IsBit]

theorem rows_iff (s : Slot p) (z : Memory.Env) (prior : Linear) (k : ℕ)
    (count : prior.eval z = natWord k) :
    RowsHold z (s.rows prior) ↔ ValidSlot p k (s.values z) := by
  have bits : (∀ i ∈ s.lane ++ List.ofFn s.gap, IsBit (z i)) ↔
      (∀ x ∈ (s.values z).lane, IsBit x) ∧ (∀ j, IsBit ((s.values z).diff j)) := by
    simp only [lane, OpSlotBits.lane, values, List.forall_mem_append, List.forall_mem_cons,
      List.forall_mem_ofFn_iff, bit_complement, Function.comp_apply]
    simp
  rw [rows, rowsHold_append, bitRows, bits, guards_iff, count]
  exact ⟨fun ⟨⟨b,g⟩,h⟩ => ⟨b,g,(SlotForm.equations_iff b g k).mp h⟩,
    fun h => ⟨⟨h.bits,h.gap⟩, (SlotForm.equations_iff h.bits h.gap k).mpr h.guards⟩⟩

theorem honest (s : Slot p) (z : Memory.Env) (prior : Linear) {k d : ℕ} {op : OpSlot}
    (count : prior.eval z = natWord k) (encoded : s.values z = encodeOp p op d)
    (legal : Guards p k op d) : RowsHold z (s.rows prior) := by
  rw [rows_iff s z prior k count, encoded]
  exact encode_valid legal

def writeSlot (base : ℕ) (z : Memory.Env) (op : OpSlotBits p) : Memory.Env :=
  fun j => if j = base then 1 - op.pad
    else if base < j ∧ j < base + Words.opWords p then op.word (j - base)
    else z j

theorem written_values (base : ℕ) (z : Memory.Env) (op : OpSlotBits p) :
    (columns p base).values (writeSlot base z op) = op := by
  cases op
  simp only [values, columns, Function.comp_def, writeSlot, OpSlotBits.mk.injEq,
    Words.opWords, Geometry.opWidth, ↓reduceIte, sub_sub_cancel]
  refine ⟨trivial, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals
    try funext i
    simp (disch := omega) only [OpSlotBits.word, Geometry.opWidth, ite_eq_left, ite_eq_right,
      dite_eq_left, dite_eq_right]
  case mk.refine_7 =>
    rename_i i
    have off : base + 3 + p.addrWidth + 64 + p.wTs + i.val - base -
        (3 + p.addrWidth + 64 + p.wTs) = i.val := by omega
    simp [off, i.isLt]
  all_goals
    congr 1
    apply Fin.ext
    dsimp only
    omega

theorem honest_assignment (base : ℕ) (z : Memory.Env) (prior : Linear) {k : ℕ} {op : OpSlot}
    (count : prior.eval z = natWord k)
    (outside : ∀ t ∈ prior.terms, t.1 < base ∨ base + Words.opWords p ≤ t.1)
    (fits : op.Fits p) (ok : op.Rows p) (older : op.pad = false → op.rt ≤ k)
    (bounds : GeometryBounds p) (small : k < 2^p.wTs) :
    ∃ z' : Memory.Env, (∀ j, j < base ∨ base + Words.opWords p ≤ j → z' j = z j) ∧
      ((columns p base).values z').decode = op ∧
      RowsHold z' ((columns p base).rows prior) := by
  obtain ⟨d, legal⟩ := (Unified.guards_iff bounds small).mpr ⟨fits, ok, older⟩
  let z' := writeSlot base z (encodeOp p op d)
  have same (j : ℕ) (h : j < base ∨ base + Words.opWords p ≤ j) : z' j = z j := by
    have pos := Words.opWords_pos (p := p)
    simp only [z', writeSlot]
    split_ifs <;> first | omega | rfl
  refine ⟨z', same, ?_, honest _ z' prior ?_ (written_values _ _ _) legal⟩
  · rw [show z' = writeSlot base z (encodeOp p op d) from rfl, written_values, decode_encodeOp fits]
  · rw [← count]
    unfold Lin.eval
    congr 2
    exact List.map_congr_left fun t ht => by rw [same t.1 (outside t ht)]

def logical (s : Slot p) : SlotForm p :=
  ⟨1 - .var s.active, .var s.store, .var s.ram, Memory.Expr.var ∘ s.address,
    Memory.Expr.var ∘ s.read, Memory.Expr.var ∘ s.write, Memory.Expr.var ∘ s.stamp,
    Memory.Expr.var ∘ s.gap⟩

theorem logical_values (s : Slot p) (z : Memory.Env) :
    s.logical.values z = s.values z := by
  simp only [logical, SlotForm.values, Memory.Expr.eval_sub, Memory.Expr.eval_one,
    Memory.Expr.eval_var, values]
  rfl

theorem next_count (s : Slot p) (z : Memory.Env) (prior : Linear) {k : ℕ}
    (count : prior.eval z = natWord k) (ok : RowsHold z (s.rows prior)) :
    (prior + Lin.var s.active).eval z = natWord (advance k (s.values z).decode) := by
  have valid := (rows_iff s z prior k count).mp ok
  rw [← s.logical_values z] at valid ⊢
  have step := SlotForm.step_count (prior := .const (prior.eval z)) (v := z) count valid
  simpa only [logical, Memory.Expr.eval_hadd, Memory.Expr.eval_const, Memory.Expr.eval_sub,
    Memory.Expr.eval_one, Memory.Expr.eval_var, Lin.eval_add, Lin.eval_var, sub_sub_cancel] using step

theorem record_eval (s : Slot p) (z : Memory.Env) (write : Bool) :
    (s.record (if write then JointProgram.source else JointProgram.target)).eval z =
      (s.logical.packed write).eval z := by
  have add (x y : JointProgram.Expr) : x + y = .add x y := rfl
  cases write <;>
    simp only [record, JointProgram.source, JointProgram.target, add, lowerExpr, wires,
      SlotForm.packed, logical, Joint.record, Bool.false_eq_true, ↓reduceIte,
      Lin.eval_add, Lin.eval_var, Lin.eval_smul, eval_chunk, List.map_ofFn,
      Memory.Expr.eval_hadd, Memory.Expr.eval_hmul, Memory.Expr.eval_const,
      Memory.Expr.eval_sub, Memory.Expr.eval_one, Memory.Expr.eval_bits,
      Memory.Expr.eval_var, bitsWord, Function.comp_def,
      sub_sub_cancel] <;> ring

theorem packed_value (s : Slot p) (z : Memory.Env) (prior : Linear) {k : ℕ} (write : Bool)
    (bounds : GeometryBounds p) (small : k < 2^p.wTs) (count : prior.eval z = natWord k)
    (ok : RowsHold z (s.rows prior)) :
    toZ ((s.record (if write then JointProgram.source else JointProgram.target)).eval z) =
      portWord p write k (s.values z).decode := by
  have valid := (rows_iff s z prior k count).mp ok
  rw [record_eval, ← s.logical_values z]
  rw [← s.logical_values z] at valid
  exact SlotForm.packed_value write bounds small valid

end CreateHistory.JointCircuit.Slot

#audit_axioms CreateHistory.JointCircuit.Slot.rows_iff
#audit_axioms CreateHistory.JointCircuit.Slot.honest
#audit_axioms CreateHistory.JointCircuit.Slot.honest_assignment
#audit_axioms CreateHistory.JointCircuit.Slot.next_count
#audit_axioms CreateHistory.JointCircuit.Slot.packed_value
#audit_axioms CreateHistory.JointCircuit.Term.fill_eval
#audit_axioms CreateHistory.JointCircuit.registerTemplate_eq

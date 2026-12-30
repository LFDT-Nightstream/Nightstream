import BindingModel

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.MemoryTrace
open ProtogaLattice.Exec.Circuit

namespace JointBridge.Ports

open private Pin Line Equation Values gate writes fired dataFits encodes flags witness from BindingModel

private def weightedBits (first : Nat) (weight : Memory.F) : Nat → Line
  | 0 => 0
  | n + 1 => Lin.smul weight (.var first) + weightedBits (first + 1) (weight * 2) n

private def chunk (first width : Nat) : Line := weightedBits first 1 width

private def addressChecks (first remaining high : Nat) : List Nat → List Column → List Line
  | w :: ws, c :: cs =>
    (.var c - chunk first w) :: addressChecks (first + w) (remaining - w) high ws cs
  | _, _ => [chunk first remaining - .ofConst (Memory.natWord high)]

private def valueChecks (j : Nat) (p : Pin) : List Line :=
  let read := chunk (112 * j + 16) 32
  let write := chunk (112 * j + 48) 32
  let value : Line := .var p.2.valueColumn
  match p.2.portKind with
  | .read => [value - read]
  | .write none => [value - write]
  | .write (some prior) => [value - write, .var prior - read]

private def payload (r : Region) (j : Nat) (p : Pin) : List Equation :=
  let address := addressChecks (112 * j + 3) 13 (r.base / r.size) r.widths p.2.addressColumns
  (address ++ valueChecks j p).map fun d => Row.product (.var (gate p)) d 0

private def validPayload (r : Region) (p : Pin) : Bool :=
  decide (p.2.addressColumns.length = r.widths.length ∧ r.widths.sum < 13 ∧
    r.base % r.size = 0 ∧ r.base + r.size ≤ 2^13)

private theorem weightedBits_eval (z : Values) (first : Nat) (weight : Memory.F) (n : Nat) :
    (weightedBits first weight n).eval z =
      weight * Memory.bitsWord (fun k : Fin n => z (first + k.val)) := by
  induction n generalizing first weight with
  | zero => simp [weightedBits, Memory.bitsWord, Memory.chunkWord]
  | succ n ih =>
    simp only [weightedBits, Lin.eval_add, Lin.eval_smul, Lin.eval_var, ih,
      Memory.bitsWord, List.ofFn_succ, Memory.chunkWord, Fin.val_zero, Nat.add_zero, Fin.val_succ,
      mul_add, mul_assoc]
    simp only [Nat.add_assoc, Nat.add_comm 1]

private theorem chunk_eval {z : Values} {first n x : Nat}
    (encoded : ∀ k : Fin n, z (first + k.val) = Memory.natBits n x k)
    (fits : x < 2^n) :
    (chunk first n).eval z = Memory.natWord x := by
  rw [chunk, weightedBits_eval, one_mul, funext encoded, Memory.bitsWord_natBits fits]

private theorem bitSlice {z : Values} {first n x : Nat}
    (encoded : ∀ k : Fin n, z (first + k.val) = Memory.natBits n x k)
    {w : Nat} (le : w ≤ n) :
    (chunk first w).eval z = Memory.natWord (x % 2^w) := by
  refine chunk_eval (fun k => ?_) (Nat.mod_lt _ (Nat.two_pow_pos _))
  rw [encoded ⟨k.val, lt_of_lt_of_le k.isLt le⟩]
  simp [Memory.natBits, Nat.testBit_mod_two_pow, k.isLt]

private theorem bitTail {z : Values} {first n x : Nat}
    (encoded : ∀ k : Fin n, z (first + k.val) = Memory.natBits n x k)
    (w : Nat) (k : Fin (n - w)) :
    z (first + w + k.val) = Memory.natBits (n - w) (x / 2^w) k := by
  rw [Nat.add_assoc, encoded ⟨w + k.val, by omega⟩]
  simp [Memory.natBits, Nat.testBit_div_two_pow, Nat.add_comm w]

private theorem value_eq_iff {z : Values} {x : Nat} (c : Column)
    (bound : x < Memory.fieldModulus) :
    z c = Memory.natWord x ↔ (x : Int) = witness z c := by
  change z c = Memory.natWord x ↔ (x : Int) = ((z c).val : Int)
  rw [Fin.ext_iff, Memory.natWord_val bound, Int.ofNat_inj, eq_comm]

private theorem packed_cons_iff {x v w tail : Nat} :
    v = x % 2^w ∧ x / 2^w = tail ↔ v < 2^w ∧ x = v + 2^w * tail := by
  constructor
  · rintro ⟨rfl, rfl⟩
    exact ⟨Nat.mod_lt _ (Nat.two_pow_pos _), (Nat.mod_add_div _ _).symm⟩
  · rintro ⟨small, rfl⟩
    rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt small,
      Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt small]
    simp

private theorem below_field {x n : Nat} (fits : x < 2^n) (small : n ≤ 32) :
    x < Memory.fieldModulus :=
  lt_trans (lt_of_lt_of_le fits (Nat.pow_le_pow_right (by decide) small)) (by decide)

private theorem addressChecks_iff {z : Values} {first n x high : Nat}
    (ws : List Nat) (cs : List Column) (size : cs.length = ws.length)
    (room : ws.sum < n) (width : n ≤ 13) (fits : x < 2^n) (bound : high < Memory.fieldModulus)
    (encoded : ∀ k : Fin n, z (first + k.val) = Memory.natBits n x k) :
    (∀ d ∈ addressChecks first n high ws cs, d.eval z = 0) ↔
      List.Forall₂ (fun v w => 0 ≤ v ∧ v < 2^w) (cs.map (witness z)) ws ∧
      x = 2^ws.sum * high + packParts ws (cs.map (witness z)) := by
  induction ws generalizing first n x cs with
  | nil =>
    have empty := List.eq_nil_of_length_eq_zero size
    subst cs
    simp [addressChecks, chunk_eval encoded fits, sub_eq_zero, packParts]
    exact ⟨Memory.natWord_injective (below_field fits (by omega)) bound, congrArg Memory.natWord⟩
  | cons w ws ih =>
    cases cs with
    | nil => simp at size
    | cons c cs =>
      simp only [List.length_cons, Nat.succ.injEq] at size
      rw [List.sum_cons] at room
      have rest : x / 2^w < 2^(n - w) := by
        rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), ← Nat.pow_add, Nat.sub_add_cancel (by omega)]
        exact fits
      have low := below_field (Nat.mod_lt x (Nat.two_pow_pos w)) (by omega)
      have tail := ih cs size (by omega) (by omega) rest (bitTail encoded w)
      rw [addressChecks, List.forall_mem_cons, Lin.eval_sub, Lin.eval_var, sub_eq_zero,
        bitSlice encoded (show w ≤ n by omega), Fin.ext_iff, Memory.natWord_val low, tail,
        List.map_cons, List.forall₂_cons, List.sum_cons, Nat.pow_add, packParts]
      have part : ((witness z).entries c).val = ((z c).val : Int) := rfl
      rw [part, Int.toNat_natCast]
      have inRange : (0 ≤ ((z c).val : Int) ∧ ((z c).val : Int) < 2^w) ↔ (z c).val < 2^w := by
        rw [and_iff_right (Int.natCast_nonneg _)]
        exact_mod_cast Iff.rfl
      rw [inRange, and_left_comm, packed_cons_iff, @and_comm _ (List.Forall₂ _ _ _),
        and_assoc, Nat.mul_add, ← Nat.mul_assoc, Nat.add_left_comm (z c).val]

private theorem address_iff {z : Values} {r : Region} {p : Pin} {x j : Nat}
    (shape : validPayload r p = true)
    (encoded : ∀ k : Fin 13, z (112 * j + 3 + k.val) = Memory.natBits 13 x k)
    (fits : x < 2^13) :
    (∀ d ∈ addressChecks (112 * j + 3) 13 (r.base / r.size) r.widths p.2.addressColumns,
      d.eval z = 0) ↔
      r.Fits (p.2.addressColumns.map (witness z)) ∧
      x = r.addr (p.2.addressColumns.map (witness z)) := by
  obtain ⟨size, room, aligned, space⟩ := of_decide_eq_true shape
  have high : r.base / r.size < Memory.fieldModulus :=
    lt_of_le_of_lt (le_trans (Nat.div_le_self _ _) (le_trans (Nat.le_add_right _ _) space)) (by decide)
  have base : 2^r.widths.sum * (r.base / r.size) = r.base :=
    Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero aligned)
  rw [addressChecks_iff _ _ size room le_rfl fits high encoded, base]
  rfl

private theorem payload_iff {cat : List MemorySpec} {b : Binding} {r : Region} {j : Nat}
    {p : Pin} {z : Values} {op : Option PortAccess}
    (shape : validPayload r p = true) (bit : z (gate p) = 0 ∨ z (gate p) = 1)
    (encoded : encodes z j op) (selected : fired z p = true → ∃ a, op = some a ∧ flags cat p a)
    (region : b.region p.1 = some r) (whenGate : p.2.activation = .when (gate p)) :
    RowsHold z (payload r j p) ↔
      (∀ e ∈ portEvent p.1 (witness z) p.2, b.InRange e.memory e.address ∧
        ∃ a, op = some a ∧ b.Binds cat e a) := by
  simp only [payload, RowsHold, List.forall_mem_map, Row.product_holds, Lin.eval_var, Lin.eval_zero]
  rcases bit with off | on
  · have inactive : active (witness z) p.2.activation = false := by
      rw [whenGate]
      change (((z (gate p)).val : Int) == 1) = false
      rw [off]
      rfl
    simp [off, portEvent, inactive]
  obtain ⟨a, rfl, write, ram⟩ := selected (by simp [fired, on])
  have enabled : active (witness z) p.2.activation = true := by
    rw [whenGate]
    change (((z (gate p)).val : Int) == 1) = true
    rw [on]
    rfl
  obtain ⟨-, -, -, address, readBits, writeBits, small⟩ := encoded
  obtain ⟨addrSmall, readSmall, writeSmall⟩ := small a rfl
  simp only [Memory.Joint.publicSlot] at address readBits writeBits
  have read := chunk_eval readBits readSmall
  have written := chunk_eval writeBits writeSmall
  rw [List.forall_mem_append]
  simp only [on, one_mul, address_iff shape address addrSmall, portEvent, enabled, ite_true]
  have readEq := fun c => value_eq_iff (z := z) c (below_field readSmall le_rfl)
  have writeEq := fun c => value_eq_iff (z := z) c (below_field writeSmall le_rfl)
  cases kind : p.2.portKind
  case' write prior => cases prior
  all_goals
    simp [valueChecks, kind, read, written, sub_eq_zero, readEq, writeEq,
      Event.memory, Event.address, Binding.Binds, Binding.At, Binding.InRange, region, ram, write,
      writes, and_assoc]

#print axioms payload_iff

end JointBridge.Ports

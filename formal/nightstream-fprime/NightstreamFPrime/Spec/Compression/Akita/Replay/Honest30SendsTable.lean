import NightstreamFPrime.Spec.Compression.Akita.Replay.HonestSends
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Back

/-! The slots of the paths of the levels of a row of `key30.aks` on the skeleton (Akita revision
`d50f700`; ePrint 2026/1983, revision of 2026-11-23, Figure 4 and Section 10.3; `pathAt30` of
`Replay/Path30.lean`, `extRow30` and `cellIndex30` of `Replay/Honest30Bytes.lean`).

- `extKind`: the form of the elements of `.exts key` in `extRow30`, from the key and the folds.
- `sends30 r ℓ`: the slots of `pathAt30 … ℓ` (`pathSlots` with the fold `fold30 r ℓ` and the
  part `after30 r ℓ`), from the stage `first30 ℓ`.
- `writer30`, `opFits30`, `slotFits30`: the check of one slot on the skeleton of `layout30 r`.
  The first operation that writes the key of the slot is its reading operation (`.exts` with the
  count of the slot and the form `extKind` of the slot, or `.integer`), in the stage of the slot;
  its cell is the index of the slot; and no other operation before `last30 r ℓ` writes the key.
- `sendsChecked30 r ℓ`: the check of each slot of the level, with the rounds of the fold and of
  the part after it positive. `sends30_w26_0` to `sends30_w27_6` are the kernel computations, and
  `sendsChecked30_of` joins them.
- `slotPass` and `sendsChecked30_of_pass`: the check of the slots on the index of the skeleton
  (`Replay/OpTable.lean`). `stageAt_works` and `stageAt_of_pass`: the stage of an operation from the
  works of the index. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

open Replayer

/-- The form of the elements of the reading operation `.exts key` in `extRow30`: a vector for a
round of the range proof and for the claims of the children, a plain round for the other rounds,
the pair of `tensor.partials`, the first element of the pair for `norm.virtual_evaluations`, the
second element for `range.image` of a level on the Euclidean route, and one element else. -/
def extKind (folds : List Fold) (key : Key) : Kind :=
  if key.site.endsWith ".round" then
    if key.site.startsWith "range." then .listed else .plain
  else if key.site.endsWith ".children" then .listed
  else if key.site = "tensor.partials" then .pair
  else if key.site = "norm.virtual_evaluations" then .left
  else if key.site = "range.image" ∧
      ((folds[key.level]?).map Fold.euclidean).getD false = true then .right
  else .single

/-- The slots of the path `pathAt30` of the level `ℓ` of `layout30 r` from the stage
`first30 ℓ`. -/
def sends30 (r : Key30.Row) (ℓ : Fin 7) : List Slot :=
  pathSlots ℓ (fold30 r ℓ).euclidean (fold30 r ℓ).compressed (fold30 r ℓ).vars (fold30 r ℓ)
    ((productStages (fold30 r ℓ).logBasis).map (·.1)).zipIdx (afterSlots ℓ (after30 r ℓ))
    (first30 ℓ)

/-- The index of the first operation of the skeleton of `layout30 r` that writes the key. -/
def writer30 (r : Key30.Row) (key : Key) : ℕ :=
  (skeleton (layout30 r 0 0)).findIdx fun op => decide (key ∈ op.writes)

/-- The check of the reading operation of the slot: `.exts` of its key and its count, with at
least one element (two for a pair) and the form of the slot, or `.integer` of its key for the
kind `.integer`. -/
def opFits30 (r : Key30.Row) (x : Slot) : Option Op → Bool
  | some (.exts key count) => decide (key = x.key) && decide (count = x.count) &&
      decide (1 ≤ count) && decide (x.kind = .pair → 2 ≤ count) && decide (x.kind ≠ .integer) &&
      decide (extKind (layout30 r 0 0).folds x.key = x.kind)
  | some (.integer key) => decide (key = x.key) && decide (x.kind = .integer)
  | _ => false

/-- The check of one slot of the level `ℓ` on the skeleton of `layout30 r`: the first operation
that writes its key is its reading operation in the stage of the slot, the cell of the key is the
index of the slot, and no operation after it and before `last30 r ℓ` writes the key. -/
def slotFits30 (r : Key30.Row) (ℓ : Fin 7) (x : Slot) : Bool :=
  opFits30 r x (skeleton (layout30 r 0 0))[writer30 r x.key]? &&
    decide (stageAt (skeleton (layout30 r 0 0)) (writer30 r x.key) = x.stage) &&
    decide (cellIndex30 x.key = x.index) && decide (x.index < 4) &&
    frees ((skeleton (layout30 r 0 0)).zipIdx.take (writer30 r x.key)) [x.key] [] &&
    heldOn (layout30 r 0 0) (writer30 r x.key + 1) (last30 r ℓ) [x.key]

/-- The check of the slots of the level `ℓ`, with the rounds of its fold and of the part after
the fold positive. -/
def sendsChecked30 (r : Key30.Row) (ℓ : Fin 7) : Bool :=
  decide (0 < (fold30 r ℓ).vars) && decide (0 < (after30 r ℓ).rounds) &&
    (sends30 r ℓ).all (slotFits30 r ℓ)

section Table

/-- The works of a script grow. -/
theorem OpTable.works_sorted (ops : List Op) : (OpTable.of ops).works.Pairwise (· < ·) := by
  have all : (ops.zipIdx.map (·.2)).Pairwise (· < ·) := by
    rw [List.zipIdx_map_snd]
    exact List.pairwise_lt_range'
  exact all.sublist (List.filter_sublist.map _)

/-- The stage of an operation is the count of the works before it in the table. -/
theorem stageAt_works (ops : List Op) (c : ℕ) :
    stageAt ops c = ((OpTable.of ops).works.filter fun w => decide (w < c)).length := by
  unfold stageAt
  rw [← OpTable.works_of, List.filter_map, List.length_map, List.filter_filter]
  have split : ops.zipIdx.filter (fun x => ((fun w => decide (w < c)) ∘ (·.2)) x && isWork x.1) =
      (ops.zipIdx.take c).filter fun x => isWork x.1 := by
    rw [take_zipIdx, List.filter_filter]
    simp only [Nat.zero_add, Function.comp_def, Bool.and_comm]
  rw [split]
  have firsts : (ops.zipIdx.take c).map (·.1) = ops.take c := by
    rw [List.map_take, List.zipIdx_map_fst]
  rw [← firsts, List.filter_map, List.length_map]
  rfl

/-- The operation `c` is in the stage `k`: it is after the work `k - 1` and not after the work `k`.
The check reads the works `W` from the work `a`. -/
def stagePass (W : List ℕ) (a c k : ℕ) : Bool :=
  Nat.blt a k && match (W.drop a)[k - 1 - a]?, (W.drop a)[k - a]? with
    | some u, some v => Nat.blt u c && Nat.ble c v
    | _, _ => false

theorem stageAt_of_pass {ops : List Op} {a c k : ℕ}
    (pass : stagePass (OpTable.of ops).works a c k = true) : stageAt ops c = k := by
  have sorted := OpTable.works_sorted ops
  rw [stageAt_works]
  generalize (OpTable.of ops).works = W at pass sorted
  unfold stagePass at pass
  rw [Bool.and_eq_true, Nat.blt_eq, List.getElem?_drop, List.getElem?_drop,
    show a + (k - 1 - a) = k - 1 + (a + 1 - k) by omega,
    show a + (k - a) = k + (a - k) by omega] at pass
  obtain ⟨after, pass⟩ := pass
  rw [show k - 1 + (a + 1 - k) = k - 1 by omega, show k + (a - k) = k by omega] at pass
  split at pass
  · rename_i u v before here
    rw [Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq] at pass
    obtain ⟨lt, le⟩ := pass
    obtain ⟨_, before⟩ := List.getElem?_eq_some_iff.mp before
    obtain ⟨inside, here⟩ := List.getElem?_eq_some_iff.mp here
    have order := List.pairwise_iff_getElem.mp sorted
    have front : (W.take k).filter (fun w => decide (w < c)) = W.take k := by
      rw [List.filter_eq_self]
      intro w listed
      obtain ⟨i, small, rfl⟩ := List.mem_take_iff_getElem.mp listed
      refine decide_eq_true ?_
      rcases Nat.lt_or_ge i (k - 1) with early | ge
      · have grows := order i (k - 1) (by omega) (by omega) early
        omega
      · have same : i = k - 1 := by omega
        subst same
        omega
    have back : (W.drop k).filter (fun w => decide (w < c)) = [] := by
      rw [List.filter_eq_nil_iff]
      intro w listed
      obtain ⟨i, small, rfl⟩ := List.mem_drop_iff_getElem.mp listed
      rw [decide_eq_true_eq]
      rcases Nat.eq_zero_or_pos i with rfl | positive
      · simp only [Nat.add_zero] at *
        omega
      · have grows := order k (k + i) inside (by omega) (by omega)
        omega
    rw [← List.take_append_drop k W, List.filter_append, front, back, List.append_nil,
      List.length_take]
    omega
  · cases pass

/-- The check `opFits30` of the slot on the write of its key. -/
def kindPass (folds : List Fold) (x : Slot) (e : WriteEntry) : Bool :=
  (Nat.beq e.kind 2 && (decide (e.count = x.count) && (decide (1 ≤ e.count) &&
    (decide (x.kind = .pair → 2 ≤ e.count) && (decide (x.kind ≠ .integer) &&
      decide (extKind folds x.key = x.kind)))))) || (Nat.beq e.kind 4 && decide (x.kind = .integer))

/-- The check `slotFits30` of the slot on the table `t`, with the works from the work `a` and for
the last state before the operation `last`. -/
def slotPass (t : OpTable) (folds : List Fold) (a last : ℕ) (x : Slot) : Bool :=
  match t.entries x.key 0 last with
  | [e] => kindPass folds x e && (stagePass t.works a e.at_ x.stage &&
      (decide (cellIndex30 x.key = x.index) && (decide (x.index < 4) &&
        ((t.entries x.key 0 e.at_).isEmpty && (t.entries x.key (e.at_ + 1) last).isEmpty))))
  | _ => false

/-- The operation of an entry of the table. -/
theorem OpTable.entry_op {ops : List Op} {key : Key} {d c : ℕ} {e : WriteEntry}
    (inside : e ∈ (OpTable.of ops).entries key d c) : ∃ op, ops[e.at_]? = some op ∧
      key ∈ op.writes ∧ e.kind = op.kind ∧ e.count = op.count ∧ d ≤ e.at_ ∧ e.at_ < c := by
  rw [OpTable.entries_of, slice_zipIdx, List.mem_filterMap] at inside
  obtain ⟨x, listed, at_⟩ := inside
  obtain ⟨listed, between⟩ := List.mem_filter.mp listed
  unfold entryAt at at_
  split at at_
  · rename_i writes
    cases at_
    rw [Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at between
    exact ⟨x.1, List.mem_zipIdx_iff_getElem?.mp listed, writes, rfl, rfl, between⟩
  · cases at_

theorem writer30_eq {r : Key30.Row} {key : Key} {c : ℕ} {op : Op}
    (free : frees ((skeleton (layout30 r 0 0)).zipIdx.take c) [key] [] = true)
    (at_ : (skeleton (layout30 r 0 0))[c]? = some op) (writes : key ∈ op.writes) :
    writer30 r key = c := by
  unfold writer30
  obtain ⟨long, same⟩ := List.getElem?_eq_some_iff.mp at_
  rw [List.findIdx_eq long]
  refine ⟨decide_eq_true (same ▸ writes), fun j early => ?_⟩
  rw [decide_eq_false_iff_not]
  intro other
  have quiet := frees_writes free List.mem_cons_self ((skeleton (layout30 r 0 0))[j], j) (by
    rw [take_zipIdx, List.mem_filter]
    exact ⟨List.mem_zipIdx_iff_getElem?.mpr (List.getElem?_eq_getElem _),
      decide_eq_true (by omega)⟩)
  exact quiet other

theorem slotFits30_of_pass {r : Key30.Row} {t : OpTable} {ℓ : Fin 7} {a last : ℕ} {x : Slot}
    (table : OpTable.of (skeleton (layout30 r 0 0)) = t) (end_ : last30 r ℓ = last)
    (pass : slotPass t (layout30 r 0 0).folds a last x = true) : slotFits30 r ℓ x = true := by
  subst table end_
  unfold slotPass at pass
  split at pass
  · rename_i e entries
    simp only [Bool.and_eq_true] at pass
    obtain ⟨kind, stage, cell, small, first, held⟩ := pass
    obtain ⟨op, at_, writes, kindOf, countOf, -, lt⟩ :=
      OpTable.entry_op (entries ▸ List.mem_cons_self : e ∈ _)
    have free : frees ((skeleton (layout30 r 0 0)).zipIdx.take e.at_) [x.key] [] = true := by
      rw [OpTable.frees_take_table]
      unfold OpTable.frees
      rw [List.all_cons, first]
      rfl
    have fits : opFits30 r x (some op) = true := by
      unfold kindPass at kind
      rw [kindOf, countOf, Bool.or_eq_true] at kind
      rcases kind with exts | integer
      · cases op with
        | exts k n =>
            obtain rfl : x.key = k := List.mem_singleton.mp writes
            simp only [Bool.and_eq_true] at exts
            obtain ⟨-, count, positive, pair, number, form⟩ := exts
            simp only [opFits30, Bool.and_eq_true]
            exact ⟨⟨⟨⟨⟨decide_eq_true trivial, count⟩, positive⟩, pair⟩, number⟩, form⟩
        | _ => exact (Bool.false_ne_true exts).elim
      · cases op with
        | integer k =>
            obtain rfl : x.key = k := List.mem_singleton.mp writes
            rw [Bool.and_eq_true] at integer
            simp only [opFits30, Bool.and_eq_true]
            exact ⟨decide_eq_true trivial, integer.2⟩
        | _ => exact (Bool.false_ne_true integer).elim
    unfold slotFits30
    rw [writer30_eq free at_ writes, at_, fits, stageAt_of_pass stage, cell, small, free,
      heldOn_table rfl]
    unfold OpTable.held OpTable.frees
    rw [List.all_cons, held, show Nat.ble (e.at_ + 1) (last30 r ℓ) = true by
      rw [Nat.ble_eq]
      exact lt, decide_eq_true rfl]
    rfl
  · cases pass

/-- The check of the slots of a level on the table gives `sendsChecked30`. -/
theorem sendsChecked30_of_pass {r : Key30.Row} {t : OpTable} {ℓ : Fin 7} {last : ℕ}
    (table : OpTable.of (skeleton (layout30 r 0 0)) = t)
    (pass : (Nat.beq (last30 r ℓ) last && (decide (0 < (fold30 r ℓ).vars) &&
      (decide (0 < (after30 r ℓ).rounds) && (sends30 r ℓ).all (slotPass t (layout30 r 0 0).folds
        (first30 ℓ - 1) last)))) = true) : sendsChecked30 r ℓ = true := by
  simp only [Bool.and_eq_true, Nat.beq_eq] at pass
  obtain ⟨end_, vars, rounds, slots⟩ := pass
  unfold sendsChecked30
  rw [vars, rounds, Bool.true_and, Bool.true_and, List.all_eq_true]
  exact fun x listed => slotFits30_of_pass table end_ (List.all_eq_true.mp slots x listed)

end Table

theorem sends30_w26_0 : sendsChecked30 Key30.w26 0 = true :=
  sendsChecked30_of_pass (last := 527) table30_w26 (by decide +kernel)

theorem sends30_w26_1 : sendsChecked30 Key30.w26 1 = true :=
  sendsChecked30_of_pass (last := 747) table30_w26 (by decide +kernel)

theorem sends30_w26_2 : sendsChecked30 Key30.w26 2 = true :=
  sendsChecked30_of_pass (last := 949) table30_w26 (by decide +kernel)

theorem sends30_w26_3 : sendsChecked30 Key30.w26 3 = true :=
  sendsChecked30_of_pass (last := 1204) table30_w26 (by decide +kernel)

theorem sends30_w26_4 : sendsChecked30 Key30.w26 4 = true :=
  sendsChecked30_of_pass (last := 1509) table30_w26 (by decide +kernel)

theorem sends30_w26_5 : sendsChecked30 Key30.w26 5 = true :=
  sendsChecked30_of_pass (last := 1812) table30_w26 (by decide +kernel)

theorem sends30_w26_6 : sendsChecked30 Key30.w26 6 = true :=
  sendsChecked30_of_pass (last := 1877) table30_w26 (by decide +kernel)

theorem sends30_w27_0 : sendsChecked30 Key30.w27 0 = true :=
  sendsChecked30_of_pass (last := 527) table30_w27 (by decide +kernel)

theorem sends30_w27_1 : sendsChecked30 Key30.w27 1 = true :=
  sendsChecked30_of_pass (last := 747) table30_w27 (by decide +kernel)

theorem sends30_w27_2 : sendsChecked30 Key30.w27 2 = true :=
  sendsChecked30_of_pass (last := 949) table30_w27 (by decide +kernel)

theorem sends30_w27_3 : sendsChecked30 Key30.w27 3 = true :=
  sendsChecked30_of_pass (last := 1204) table30_w27 (by decide +kernel)

theorem sends30_w27_4 : sendsChecked30 Key30.w27 4 = true :=
  sendsChecked30_of_pass (last := 1509) table30_w27 (by decide +kernel)

theorem sends30_w27_5 : sendsChecked30 Key30.w27 5 = true :=
  sendsChecked30_of_pass (last := 1812) table30_w27 (by decide +kernel)

theorem sends30_w27_6 : sendsChecked30 Key30.w27 6 = true :=
  sendsChecked30_of_pass (last := 1877) table30_w27 (by decide +kernel)

theorem sendsChecked30_of {r : Key30.Row} (member : r ∈ Key30.rows) (ℓ : Fin 7) :
    sendsChecked30 r ℓ = true := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · match ℓ with
    | 0 => exact sends30_w26_0
    | 1 => exact sends30_w26_1
    | 2 => exact sends30_w26_2
    | 3 => exact sends30_w26_3
    | 4 => exact sends30_w26_4
    | 5 => exact sends30_w26_5
    | 6 => exact sends30_w26_6
  · match ℓ with
    | 0 => exact sends30_w27_0
    | 1 => exact sends30_w27_1
    | 2 => exact sends30_w27_2
    | 3 => exact sends30_w27_3
    | 4 => exact sends30_w27_4
    | 5 => exact sends30_w27_5
    | 6 => exact sends30_w27_6

end NightstreamFPrime.Spec.Compression.Akita.Replay

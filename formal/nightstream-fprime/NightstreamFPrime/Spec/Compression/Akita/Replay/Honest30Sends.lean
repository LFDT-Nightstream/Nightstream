import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30SendsTable
import NightstreamFPrime.Spec.Compression.Akita.Replay.Honest30Reads

/-! The messages of the paths of the levels of a row of `key30.aks` on the bytes of given wire
messages (Akita revision `d50f700`; ePrint 2026/1983, revision of 2026-11-23, Figure 2, Figure 4
and Section 10.3).

- `rowOf`, `extRow30_kind`: `extRow30` is `rowOf` of the form `extKind` of the key.
  `read_cellAt30`, `cell_message_nat`: the reader of the cells and the number of a cell.
- `plain30 r ℓ`: the plain rounds of `sends30 r ℓ` (stage, index, count).
- `back30`: on the bytes `bytesOf30` of the wire messages `wires`, after a run with no stop
  before `limitAt K`, each slot of `sends30 r ℓ` has `Slot.Back` on the last state of the level
  (`last30 r ℓ`), for wire messages that are `wires` up to the stage `K`. Also after a later stop.
- `fit_pathAt30`: with `Slot.Back` for each slot, each message of `pathAt30 … ℓ` from the stage
  `first30 ℓ` has `HonestOk`.
- `Summed30At`, `Summed30`: the plain sum-check rounds of the levels. For each plain round of the
  path at a stage up to `k`, the round polynomial `p` of the wire message has `p(0) + p(1)` of the
  round polynomial `m` of the path; `m(0) + m(1)` is the claim of the round of the code
  (`plainPoly_check`). The bytes do not send the coefficient 1 of a plain round, so this is a
  condition of the honest prover: its checks pass on its own path.
- `sent30`: on these bytes, with `Summed30At`, each message of the path of the level `ℓ` after its
  draw `j ≤ k - first30 ℓ` is the message of `Extract.Page.read` at its index in the wire message
  `first30 ℓ + j`: the hypothesis `sentℓ` of `presentsAt30Upto_of`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression.Akita

open Replayer

section Rows

/-- The message of the type `ℕ` of a cell is its number. -/
theorem cell_message_nat {E : Type} {width cap : ℕ} (cell : Extract.Cell E width cap) :
    cell.message ℕ = (cell.2 : ℕ) := by
  unfold Extract.Cell.message
  rw [dite_eq_left rfl]
  rfl

variable {E : Type} [Field E]

/-- The elements of `extRow30` for each form of message, from the cell of the move. -/
noncomputable def rowOf (kind : Kind) (cell : Extract.Cell E 8 3029804899) (count : ℕ) :
    ℕ → E :=
  match kind with
  | .listed => fun i => if h : i < count then cell.message (Fin count → E) ⟨i, h⟩ else 0
  | .plain => fun i => if h : i < count then
      cell.message (Fin (count + 1) → E) ⟨if i = 0 then 0 else i + 1, by split <;> omega⟩ else 0
  | .pair => fun i => if i = 0 then (cell.message (E × E)).1 else (cell.message (E × E)).2
  | .left => fun _ => (cell.message (E × E)).1
  | .right => fun _ => (cell.message (E × E)).2
  | .single | .integer => fun _ => cell.message E

theorem listFn_map_range {D : ℕ} (f : ℕ → E) :
    listFn D ((List.range D).map f) = fun j : Fin D => f j := by
  funext j
  show ((List.range D).map f).getD j 0 = f j
  rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range j.isLt]
  rfl

theorem headD_getD (l : List E) : l.headD 0 = l.getD 0 0 := by
  cases l <;> rfl

theorem tail_getD (l : List E) (j : ℕ) : l.tail.getD j 0 = l.getD (j + 1) 0 := by
  cases l <;> simp

/-- The elements of a plain round of a cell agree with the coefficients of the cell at each index
other than 1. -/
theorem plainCells_row {count : ℕ} (positive : 1 ≤ count) (cell : Extract.Cell E 8 3029804899) :
    plainCells ((List.range count).map (rowOf Kind.plain cell count))
      (cell.message (Fin (count + 1) → E)) := by
  have getD_map : ∀ (j : ℕ) (hj : j < count),
      ((List.range count).map (rowOf Kind.plain cell count)).getD j 0 =
        cell.message (Fin (count + 1) → E) ⟨if j = 0 then 0 else j + 1, by split <;> omega⟩ := by
    intro j hj
    rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hj]
    show (if h : j < count then _ else 0) = _
    rw [dite_eq_left hj]
  intro y hy
  obtain ⟨_ | _ | y, hy'⟩ := y
  · show _ = ((List.range count).map (rowOf Kind.plain cell count)).headD 0
    rw [headD_getD, getD_map 0 positive]
    rfl
  · exact absurd rfl hy
  · show _ = ((List.range count).map (rowOf Kind.plain cell count)).tail.getD y 0
    rw [tail_getD, getD_map (y + 1) (by omega)]
    rfl

variable [Algebra Zq E] {r : Key30.Row} {pub : Public}

/-- `extRow30` is `rowOf` of the form `extKind` of the key, on the cell of the key. -/
theorem extRow30_kind (wire : Key30.Wire r E) (key : Key) (count : ℕ) :
    extRow30 r pub wire key count =
      rowOf (extKind pub.layout.folds key) (cellAt30 r wire (cellIndex30 key)) count := by
  unfold extRow30 extKind
  dsimp only
  split_ifs <;> rfl

/-- The reader of the cells reads the cell `i < 4` of a wire message. -/
theorem read_cellAt30 {M : Type} [Nonempty M] (wire : Key30.Wire r E) {i : ℕ} (inside : i < 4) :
    Extract.Page.read.message M wire i = (cellAt30 r wire i).message M := by
  show (if h : i < 4 then (wire.cells ⟨i, h⟩).message M else Classical.arbitrary M) = _
  rw [dite_eq_left inside]
  unfold cellAt30
  rw [dite_eq_left inside]

variable [Degree2 E]

/-- The elements of `exts30` map back to the elements `extRow30` under `Ext.into`. -/
theorem into_exts30_getD (wire : Key30.Wire r E) (key : Key) {count j : ℕ} (inside : j < count) :
    (((exts30 r pub wire key count).getD j Ext.zero).into : E) = extRow30 r pub wire key count j := by
  unfold exts30
  rw [Array.getD_eq_getD_getElem?, Array.getElem?_eq_getElem (by rw [Array.size_ofFn]; exact inside),
    Array.getElem_ofFn, Option.getD_some, into_extOf]

end Rows

theorem erase_integer {op : Op} {key : Key} (same : op.erase = .integer key) :
    op = .integer key := by
  cases op <;> first | (cases same; rfl) | cases same

/-- The plain rounds of the path of the level `ℓ`: a slot of `sends30 r ℓ` of the kind `.plain`
at the stage `k` and the index `i` with `n` elements, whose round polynomial has `n + 1`
coefficients. -/
def plain30 (r : Key30.Row) (ℓ : Fin 7) (k i n : ℕ) : Prop :=
  ∃ x ∈ sends30 r ℓ, x.kind = .plain ∧ x.stage = k ∧ x.index = i ∧ x.count = n

section Back

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row} (member : r ∈ Key30.rows)
  {pub : Public} {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
  (scripted : script pub.layout pub.plan = .ok pub.ops) {wires : ℕ → Key30.Wire r E}
  {work respond : ℕ → ℕ} (fit : Fit30 r pub wires work respond)

local notation "placedProof" =>
  encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0
    (bytesOf30 r pub wires work respond)))

local notation "placedMsgs" =>
  List.toArray (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond))

local notation "ranTo" k =>
  Prod.fst (runFrom pub placedProof placedMsgs
    (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k)) (channelStart pub)) = Except.ok ()

include layout scripted fit

/-- On the bytes `bytesOf30` of the wire messages `wires`, after a run with no stop before
`limitAt K`, a slot of `sends30 r ℓ` with its check has `Slot.Back` on the last state of the level,
for the wire messages `wire` that are `wires` up to the stage `K`: its reading operation stored the
elements `exts30` (or the number) of the cell of the wire message of its stage, and no later
operation before `last30 r ℓ` writes its key. -/
theorem back30 {K : ℕ} (ran : ranTo K) {wire : ℕ → Key30.Wire r E}
    (wired : ∀ j ≤ K, wire j = wires j) {ℓ : Fin 7} {x : Slot} (listed : x ∈ sends30 r ℓ)
    (checked : slotFits30 r ℓ x = true) :
    x.Back Extract.Page.read wire E (plain30 r ℓ)
      (stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ)) K := by
  obtain ⟨stage, index, key, count, kind⟩ := x
  intro k i hk hi le
  dsimp only at hk hi
  subst hk hi
  have erased := erased30 layout scripted
  simp only [slotFits30, Bool.and_eq_true, decide_eq_true_eq] at checked
  generalize writer30 r key = c at checked
  obtain ⟨⟨⟨⟨⟨opFit, staged⟩, indexed⟩, small⟩, fresh⟩, held⟩ := checked
  have stageOf : stageAt pub.ops.toList c = k := by
    rw [← stageAt_erase, erased]
    exact staged
  have free := frees_writes (joined_frees_take erased c [key] [] fresh) List.mem_cons_self
  unfold heldOn at held
  obtain ⟨before, free'⟩ := Bool.and_eq_true_iff.mp held
  have kept := stateBefore_held pub placedProof placedMsgs pub.ops (of_decide_eq_true before)
    (frees_writes (joined_frees erased (last30 r ℓ) (c + 1) [key] [] free') List.mem_cons_self)
  have ranK := ranTo_mono pub placedProof placedMsgs le ran
  rw [wired k le]
  unfold opFits30 at opFit
  split at opFit
  next key₀ count₀ found =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at opFit
    obtain ⟨⟨⟨⟨⟨same, counted⟩, positive⟩, paired⟩, notInteger⟩, kinded⟩ := opFit
    subst key₀ count₀
    have mapped : (pub.ops.toList.map Op.erase)[c]? = some (.exts key count) := by
      rw [erased]
      exact found
    rw [List.getElem?_map, Array.getElem?_toList] at mapped
    obtain ⟨op, at_, erasedOp⟩ := Option.map_eq_some_iff.mp mapped
    obtain rfl : op = .exts key count := erase_exts erasedOp
    have limit := read_limitAt pub.ops.toList (c := c) (by rw [Array.getElem?_toList]; exact at_)
    rw [stageOf] at limit
    have ran' := runFrom_take_ok pub _ _ _ (c + 1) _ ranK
    rw [List.take_take, Nat.min_eq_left limit] at ran'
    have stored := recorded_bytesOf30 fit at_ ran'
    rw [stageOf, recorded_fresh pub placedProof placedMsgs pub.ops free, Array.empty_append]
      at stored
    have recorded := kept.1.trans stored
    have kindOf : extKind pub.layout.folds key = kind := by
      rw [layout, folds30]
      exact kinded
    have rows : (exts30 r pub (wires k) key count).toList.map (Ext.into (E := E)) =
        (List.range count).map (rowOf kind (cellAt30 r (wires k) i) count) := by
      rw [into_exts30, extRow30_kind, kindOf, indexed]
    have first : ((firstIn (stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ))
        key).into : E) = rowOf kind (cellAt30 r (wires k) i) count 0 := by
      unfold firstIn
      rw [recorded, exts30, Array.getElem?_eq_getElem (by rw [Array.size_ofFn]; omega),
        Array.getElem_ofFn, Option.getD_some, into_extOf, extRow30_kind, kindOf, indexed]
    cases kind with
    | listed =>
        show Extract.Page.read.message (Fin count → E) (wires k) i =
          listFn count ((recordedIn (stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ))
            key).toList.map (Ext.into (E := E)))
        rw [recorded, rows, read_cellAt30 _ small, listFn_map_range]
        funext j
        show _ = (if h : (j : ℕ) < count then
          (cellAt30 r (wires k) i).message (Fin count → E) ⟨j, h⟩ else 0)
        rw [dite_eq_left j.isLt]
    | plain =>
        show plain30 r ℓ k i count ∧
          plainCells ((recordedIn (stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ))
            key).toList.map (Ext.into (E := E)))
            (Extract.Page.read.message (Fin (count + 1) → E) (wires k) i)
        refine ⟨⟨_, listed, rfl, rfl, rfl, rfl⟩, ?_⟩
        rw [recorded, rows, read_cellAt30 _ small]
        exact plainCells_row positive _
    | single =>
        show Extract.Page.read.message E (wires k) i =
          ((firstIn (stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ)) key).into : E)
        rw [first, read_cellAt30 _ small]
        rfl
    | pair =>
        show Extract.Page.read.message (E × E) (wires k) i =
          ((((recordedIn (stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ)) key).getD 0
            Ext.zero).into : E),
          (((recordedIn (stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ)) key).getD 1
            Ext.zero).into : E))
        rw [recorded, into_exts30_getD (wires k) key (j := 0) (by omega),
          into_exts30_getD (wires k) key (j := 1) (paired rfl), extRow30_kind, kindOf, indexed,
          read_cellAt30 _ small]
        rfl
    | left =>
        show (Extract.Page.read.message (E × E) (wires k) i).1 =
          ((firstIn (stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ)) key).into : E)
        rw [first, read_cellAt30 _ small]
        rfl
    | right =>
        show (Extract.Page.read.message (E × E) (wires k) i).2 =
          ((firstIn (stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ)) key).into : E)
        rw [first, read_cellAt30 _ small]
        rfl
    | integer => exact absurd rfl notInteger
  next key₀ found =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at opFit
    obtain ⟨same, integral⟩ := opFit
    subst key₀ integral
    have mapped : (pub.ops.toList.map Op.erase)[c]? = some (.integer key) := by
      rw [erased]
      exact found
    rw [List.getElem?_map, Array.getElem?_toList] at mapped
    obtain ⟨op, at_, erasedOp⟩ := Option.map_eq_some_iff.mp mapped
    obtain rfl : op = .integer key := erase_integer erasedOp
    have limit := read_limitAt pub.ops.toList (c := c) (by rw [Array.getElem?_toList]; exact at_)
    rw [stageOf] at limit
    have ran' := runFrom_take_ok pub _ _ _ (c + 1) _ ranK
    rw [List.take_take, Nat.min_eq_left limit] at ran'
    have cored := congrArg Core.integers (core_bytesOf30 fit at_ rfl ran')
    have entry := congrFun cored key
    simp only [core, store, datum30, Function.update_self] at entry
    rw [stageOf, indexed] at entry
    show Extract.Page.read.message ℕ (wires k) i =
      ((stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ)).integers.get? key).getD 0
    rw [kept.2.2.1, entry, Option.getD_some, read_cellAt30 _ small, cell_message_nat]
  next => cases opFit

end Back

section Fit

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row} (pub : Public)

/-- With `Slot.Back` for each slot of `sends30 r ℓ` on the state `s`, each message of the path
`pathAt30 … ℓ` on `s` from the stage `first30 ℓ` has `HonestOk`, up to the stage `K`. -/
theorem fit_pathAt30 {Wire : Type} (read : Extract.Reader Wire) (wire : ℕ → Wire)
    (plain : ℕ → ℕ → ℕ → Prop) (s : Replayer) {K : ℕ} (member : r ∈ Key30.rows) (ℓ : Fin 7)
    (facts : ∀ x ∈ sends30 r ℓ, x.Back read wire E plain s K) :
    Sends (HonestOk read wire E plain) K (pathAt30 E pub s r ℓ) (first30 ℓ) 0 := by
  have checked := sendsChecked30_of member ℓ
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true, Bool.and_eq_true] at checked
  obtain ⟨⟨positive, rounds⟩, -⟩ := checked
  exact fit_pathAt s pub ℓ (fold30 r ℓ) _ _ _ _ _ (of_decide_eq_true positive)
    (fun base le facts => fit_after s ℓ (after30 r ℓ) (of_decide_eq_true rounds) base le facts)
    (first30 ℓ) facts

end Fit

section Summed

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row}

/-- The plain sum-check rounds of the level `ℓ` up to the stage `k`: for each plain round of
`plain30 r ℓ` at a stage `first30 ℓ + j ≤ k`, whose move in the path `pathAt30 … ℓ` on the last
state of the level is the round polynomial `m` (the polynomial that the code builds from its claim
and the message, `plainPoly`), the round polynomial `p` of the wire message `wires` of the stage
has `p(0) + p(1) = m(0) + m(1)`, the claim of the round of the code (`plainPoly_check`). -/
def Summed30At (pub : Public) (proof : ByteArray) (messages : Array Message)
    (wires : ℕ → Key30.Wire r E) (k : ℕ) (ℓ : Fin 7) : Prop :=
  ∀ j ≤ k - first30 ℓ, ∀ (i n : ℕ) (m : Fin (n + 1) → E), plain30 r ℓ (first30 ℓ + j) i n →
    (Extract.segments (pathAt30 E pub (stateBefore pub proof messages pub.ops (last30 r ℓ)) r ℓ)
      j)[i]? = some (Move.recv m) →
      Summed (Extract.Page.read.message (Fin (n + 1) → E) (wires (first30 ℓ + j)) i) m

/-- The plain sum-check rounds of each level whose first stage is at most `k`. -/
def Summed30 (pub : Public) (proof : ByteArray) (messages : Array Message)
    (wires : ℕ → Key30.Wire r E) (k : ℕ) : Prop :=
  ∀ ℓ : Fin 7, first30 ℓ ≤ k → Summed30At pub proof messages wires k ℓ

/-- The guard of `Summed30At`: wire messages whose messages are the messages of the path of the
level (the conclusion of `sent30`) have `Summed30At`. So `Summed30At` asks nothing more than the
messages of the path at the plain rounds. -/
theorem summed30At_of_sent {pub : Public} {proof : ByteArray} {messages : Array Message}
    {wires : ℕ → Key30.Wire r E} {k : ℕ} {ℓ : Fin 7}
    (sent : ∀ j ≤ k - first30 ℓ, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments (pathAt30 E pub (stateBefore pub proof messages pub.ops (last30 r ℓ)) r ℓ)
        j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (wires (first30 ℓ + j)) i = m) :
    Summed30At pub proof messages wires k ℓ := fun j below i n m _ found => by
  unfold Summed
  rw [sent j below i _ m found inferInstance]

end Summed

section Sent

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {r : Key30.Row} (member : r ∈ Key30.rows)
  {pub : Public} {zMax rice : ℕ} (layout : pub.layout = layout30 r zMax rice)
  (scripted : script pub.layout pub.plan = .ok pub.ops) {wires : ℕ → Key30.Wire r E}
  {work respond : ℕ → ℕ} (fit : Fit30 r pub wires work respond)

local notation "placedProof" =>
  encodeProof pub.ops (List.toArray (Encode.place pub.ops.toList 0
    (bytesOf30 r pub wires work respond)))

local notation "placedMsgs" =>
  List.toArray (Encode.place pub.ops.toList 0 (bytesOf30 r pub wires work respond))

local notation "ranTo" k =>
  Prod.fst (runFrom pub placedProof placedMsgs
    (pub.ops.zipIdx.toList.take (limitAt pub.ops.toList k)) (channelStart pub)) = Except.ok ()

include member layout scripted fit

/-- On the bytes `bytesOf30` of the wire messages `wires`, after a run with no stop before
`limitAt K`, with the plain rounds `Summed30At` of the level `ℓ`, each message of the path
`pathAt30 … ℓ` on the last state of the level after its draw `j ≤ K - first30 ℓ` is the message of
`Extract.Page.read` at its index in the wire message `first30 ℓ + j`, for wire messages `wire`
that are `wires` up to the stage `K`. This is the hypothesis `sentℓ` of `presentsAt30Upto_of`. -/
theorem sent30 {K : ℕ} (ran : ranTo K) {wire : ℕ → Key30.Wire r E}
    (wired : ∀ j ≤ K, wire j = wires j) (ℓ : Fin 7)
    (summed : Summed30At pub placedProof placedMsgs wires K ℓ) (early : first30 ℓ ≤ K) :
    ∀ j ≤ K - first30 ℓ, ∀ (i : ℕ) (M : Type) (m : M),
      (Extract.segments (pathAt30 E pub (stateBefore pub placedProof placedMsgs pub.ops
        (last30 r ℓ)) r ℓ) j)[i]? = some (Move.recv m) → ∀ nonempty : Nonempty M,
        @Extract.Reader.message _ Extract.Page.read M nonempty (wire (first30 ℓ + j)) i = m := by
  intro j below i M m found nonempty
  have checked := sendsChecked30_of member ℓ
  unfold sendsChecked30 at checked
  rw [Bool.and_eq_true] at checked
  have fits := fit_pathAt30 pub Extract.Page.read wire (plain30 r ℓ)
    (stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ)) (K := K) member ℓ
    fun x listed => back30 layout scripted fit ran wired listed
      (List.all_eq_true.mp checked.2 x listed)
  have sums : Sends (SumOk Extract.Page.read wire E (plain30 r ℓ)) K
      (pathAt30 E pub (stateBefore pub placedProof placedMsgs pub.ops (last30 r ℓ)) r ℓ)
      (first30 ℓ) 0 :=
    sends_of_segments early fun j' le i' mv found' n marked m' same => by
      subst same
      have reached := summed j' (by omega) i' n m' marked found'
      rwa [wired _ le]
  have honest := Sends.mp (P := SumOk Extract.Page.read wire E (plain30 r ℓ))
    (Q := EqOk Extract.Page.read wire) fits sums
  exact Sends.segments honest j (by omega) i (Move.recv m) found M m rfl nonempty

end Sent

end NightstreamFPrime.Spec.Compression.Akita.Replay

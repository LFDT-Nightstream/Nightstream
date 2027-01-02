import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccSetup
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.PointTable

/-!
# The accumulators read from the cells of any table

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 21.

`firstCells` and `pointCells` write the accumulators of a first message into cells. Here the
other direction: `cellEntry` reads an accumulator from the cells of a table `T`, any table,
and `cellEntries` reads the accumulators of the kinds that the message declares present, each
with the `η` that the message sends in the clear. `firstMarked` and `pointMarked` mark the
cells that are read: every cell of a present kind's message, coefficients and points, the
first `36` cells of its block of `µ` and `x`, and the first `D` cells of its block of the
root. The other cells of the two runs hold nothing of an accumulator.

* `toZ_coord_cellK`, `toZ_coord_zero`: a coordinate of the element in four cells is its cell.
* `cellEntry`, `cellEntries`: **the accumulators read from a table.**
* `firstMarked`, `pointMarked`, `freeCell`: **the cells read.**
* `vecCell_marked`, `headCell_marked`, `rootCell_marked`, `pointCell_marked`,
  `cellEntries_marked`: **the accumulators are read from the marked cells alone.**
* `firstCells_free`, `pointCells_free`: **the cells of the accumulators read from `T` are
  `T`'s cells where marked, and zero elsewhere.**
* `cellEntry_honest`, `cellEntries_honest`: **the accumulators read from a table that holds a
  first message's cells are that message's.**
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh

local notation "Q" => Params.v1Modulus

variable {r D m ν ℓz : ℕ}

/-- **A coordinate of the element of `F_{q^4}` in four cells is its cell.** -/
theorem toZ_coord_cellK (W : ℕ → ZMod Q) (addr : Fin 4 → ℕ) (b : Fin 4) :
    toZ ((cellK (r := r) W addr).coord b) = W (addr b) := by
  rw [← Fq4.basis_repr]
  unfold cellK
  rw [Module.Basis.repr_sum_self]

theorem toZ_coord_zero (b : Fin 4) : toZ ((0 : Fq4 Q r).coord b) = 0 := by
  rw [← Fq4.basis_repr, map_zero]
  rfl

theorem kindIndex_kindAt_lt {i : ℕ} (small : i < 2) : kindIndex (kindAt i) = i := by
  interval_cases i <;> rfl

/-- **The accumulator of a kind read from the cells of the table `T`**, with the `η` given:
the root in the kind's cells of the root, `α` and `τ` in its cells of the points, `µ` and `x`
in its cells of the head, and the message and its coefficients in their cells. -/
noncomputable def cellEntry (ℓz a fbase qbase : ℕ) {D m ν : ℕ} (T : ℕ → ZMod Q)
    (kind : CircuitKind) (η : Fq4 Q r) : AccEntry r D m ν ℓz :=
  (⟨fun o => T (rootCell ℓz a fbase kind o.val),
      { α := fun i => cellK T (pointCell qbase m ν kind i.val)
        μ := cellK T (headCell ℓz a fbase kind 0)
        τ := fun i => cellK T (pointCell qbase m ν kind (ν + i.val))
        x := fun j => cellK T (headCell ℓz a fbase kind (j.val + 1))
        η := η }⟩,
    fun i => cellK T (vecCell ℓz fbase 0 kind i.val),
    fun i => cellK T (vecCell ℓz fbase 1 kind i.val))

/-- **The accumulators read from the table `T`**: one for each kind with an `η`. -/
noncomputable def cellEntries (ℓz a fbase qbase : ℕ) {D m ν : ℕ}
    (present : CircuitKind → Option (Fq4 Q r)) (T : ℕ → ZMod Q) (kind : CircuitKind) :
    Option (AccEntry r D m ν ℓz) :=
  (present kind).map (cellEntry ℓz a fbase qbase T kind)

/-- **The cells of the first table that are read**, by their number from `fbase`: every cell
of a present kind's message and coefficients, the first `36` cells of its `µ` and `x`, and
the first `D` cells of its root. -/
def firstMarked (ℓz a D : ℕ) (present : CircuitKind → Bool) (y : ℕ) : Bool :=
  if y < 2 * a * (4 * 2 ^ ℓz) then present (kindAt (y / (4 * 2 ^ ℓz) / 2))
  else
    present (kindAt ((y - 2 * a * (4 * 2 ^ ℓz)) / 64 / 2)) &&
      if (y - 2 * a * (4 * 2 ^ ℓz)) / 64 % 2 = 0 then
        decide ((y - 2 * a * (4 * 2 ^ ℓz)) % 64 < 36)
      else decide ((y - 2 * a * (4 * 2 ^ ℓz)) % 64 < D)

/-- **The cells of the points that are read**, by their number from `qbase`: every cell of a
hosted present kind. -/
def pointMarked (a m ν : ℕ) (present : CircuitKind → Bool) (y : ℕ) : Bool :=
  decide (kindIndex (kindAt (y / pointWidth m ν)) < a) && present (kindAt (y / pointWidth m ν))

variable {a fbase qbase : ℕ}

/-- **The first table's cells of the accumulators read from `T` are `T`'s cells where
marked, and zero elsewhere.** -/
theorem firstCells_free (few : a ≤ 2) (present : CircuitKind → Option (Fq4 Q r))
    (T : ℕ → ZMod Q) {y : ℕ} (inside : y < firstWidth ℓz a) :
    firstCells a (hostedFirst a
        (cellEntries (D := D) (m := m) (ν := ν) ℓz a fbase qbase present T)) y =
      if firstMarked ℓz a D (fun kind => (present kind).isSome) y then T (fbase + y) else 0 := by
  unfold firstCells firstMarked
  by_cases early : y < 2 * a * (4 * 2 ^ ℓz)
  · rw [ite_eq_left early, ite_eq_left early]
    have width : 0 < 4 * 2 ^ ℓz := by positivity
    have block : y / (4 * 2 ^ ℓz) < 2 * a := (Nat.div_lt_iff_lt_mul width).mpr early
    have index : kindIndex (kindAt (y / (4 * 2 ^ ℓz) / 2)) = y / (4 * 2 ^ ℓz) / 2 :=
      kindIndex_kindAt_lt (by omega)
    have split : y % (4 * 2 ^ ℓz) + y / (4 * 2 ^ ℓz) * (4 * 2 ^ ℓz) = y := Nat.mod_add_div' y _
    have offset : y % (4 * 2 ^ ℓz) < 4 * 2 ^ ℓz := Nat.mod_lt _ width
    rw [hostedFirst, ite_eq_left (by rw [index]; omega)]
    unfold cellEntries
    beta_reduce
    cases present (kindAt (y / (4 * 2 ^ ℓz) / 2)) with
    | none => simp
    | some η =>
      have element : y % (4 * 2 ^ ℓz) / 4 < 2 ^ ℓz := by omega
      have blockOf : ∀ which, which = y / (4 * 2 ^ ℓz) % 2 →
          vecCell ℓz fbase which (kindAt (y / (4 * 2 ^ ℓz) / 2)) (y % (4 * 2 ^ ℓz) / 4)
            ⟨y % (4 * 2 ^ ℓz) % 4, Nat.mod_lt _ (by norm_num)⟩ = fbase + y := by
        intro which parity
        unfold vecCell
        rw [index, show 2 * (y / (4 * 2 ^ ℓz) / 2) + which = y / (4 * 2 ^ ℓz) by omega]
        dsimp only
        omega
      simp only [Option.map_some, Option.getD_some, Option.isSome_some, ite_true, cellOf, vecAt,
        cellEntry]
      by_cases parity : y / (4 * 2 ^ ℓz) % 2 = 0
      · rw [ite_eq_left parity, dite_eq_left element, toZ_coord_cellK, blockOf 0 parity.symm]
      · rw [ite_eq_right parity, dite_eq_left element, toZ_coord_cellK, blockOf 1 (by omega)]
  · rw [ite_eq_right early, ite_eq_right early]
    have late : y - 2 * a * (4 * 2 ^ ℓz) < 2 * a * 64 := by
      unfold firstWidth at inside
      omega
    generalize spot : y - 2 * a * (4 * 2 ^ ℓz) = z at late ⊢
    have place : y = 2 * a * (4 * 2 ^ ℓz) + z := by omega
    have index : kindIndex (kindAt (z / 64 / 2)) = z / 64 / 2 := kindIndex_kindAt_lt (by omega)
    rw [hostedFirst, ite_eq_left (by rw [index]; omega)]
    unfold cellEntries
    beta_reduce
    cases present (kindAt (z / 64 / 2)) with
    | none => simp
    | some η =>
      simp only [Option.map_some, Option.getD_some, Option.isSome_some, Bool.true_and]
      by_cases parity : z / 64 % 2 = 0
      · rw [ite_eq_left parity, ite_eq_left parity]
        unfold cellOf headAt cellEntry
        dsimp only
        by_cases head : z % 64 < 36
        · rw [decide_eq_true head, ite_eq_left rfl]
          by_cases zero : z % 64 / 4 = 0
          · rw [ite_eq_left zero, toZ_coord_cellK]
            unfold headCell
            rw [index]
            exact congrArg T (by simp only; omega)
          · rw [ite_eq_right zero, dite_eq_left (by omega), toZ_coord_cellK]
            unfold headCell
            rw [index]
            exact congrArg T (by simp only; omega)
        · have past : ¬z % 64 / 4 = 0 := by omega
          have out : ¬z % 64 / 4 - 1 < 4 + 4 := by omega
          rw [decide_eq_false head, ite_eq_right past, dite_eq_right out, toZ_coord_zero]
          rfl
      · rw [ite_eq_right parity, ite_eq_right parity]
        unfold rootElem cellEntry
        dsimp only
        by_cases root : z % 64 < D
        · rw [dite_eq_left root, decide_eq_true root, ite_eq_left rfl]
          unfold rootCell
          rw [index]
          exact congrArg T (by omega)
        · rw [dite_eq_right root, decide_eq_false root, ite_eq_right (by simp)]

/-- **The points' cells of the accumulators read from `T` are `T`'s cells where marked, and
zero elsewhere.** -/
theorem pointCells_free (present : CircuitKind → Option (Fq4 Q r)) (T : ℕ → ZMod Q) {y : ℕ}
    (inside : y < 2 * pointWidth m ν) :
    pointCells (hostedFirst a
        (cellEntries (D := D) (m := m) (ν := ν) ℓz a fbase qbase present T)) y =
      if pointMarked a m ν (fun kind => (present kind).isSome) y then T (qbase + y) else 0 := by
  unfold pointCells pointMarked
  have width : 0 < pointWidth m ν := by omega
  have block : y / pointWidth m ν < 2 := (Nat.div_lt_iff_lt_mul width).mpr inside
  have index : kindIndex (kindAt (y / pointWidth m ν)) = y / pointWidth m ν :=
    kindIndex_kindAt_lt block
  have split : y % pointWidth m ν + y / pointWidth m ν * pointWidth m ν = y :=
    Nat.mod_add_div' y _
  have offset : y % pointWidth m ν < pointWidth m ν := Nat.mod_lt _ width
  by_cases hosted : kindIndex (kindAt (y / pointWidth m ν)) < a
  · rw [hostedFirst, ite_eq_left hosted, decide_eq_true hosted, Bool.true_and]
    unfold cellEntries
    beta_reduce
    cases present (kindAt (y / pointWidth m ν)) with
    | none => simp
    | some η =>
      have cellAt : ∀ i, i = y % pointWidth m ν / 4 →
          pointCell qbase m ν (kindAt (y / pointWidth m ν)) i
            ⟨y % pointWidth m ν % 4, Nat.mod_lt _ (by norm_num)⟩ = qbase + y := by
        intro i element
        unfold pointCell
        rw [index, element]
        dsimp only
        omega
      simp only [Option.map_some, Option.getD_some, Option.isSome_some, ite_true, cellOf, pointAt,
        cellEntry]
      unfold pointWidth at offset
      by_cases alpha : y % pointWidth m ν / 4 < ν
      · rw [dite_eq_left alpha, toZ_coord_cellK, cellAt _ rfl]
      · rw [dite_eq_right alpha, dite_eq_left (by unfold pointWidth at alpha ⊢; omega), toZ_coord_cellK,
          cellAt _ (by omega)]
  · rw [hostedFirst, ite_eq_right hosted, decide_eq_false hosted, Bool.false_and]
    rfl

/-- **The cells of the two runs that are read**: the marked cells of the first table from
`fbase` and of the points from `qbase`. -/
def freeCell (a fbase qbase m ν ℓz D : ℕ) (present : CircuitKind → Bool) (x : ℕ) : Bool :=
  if fbase ≤ x ∧ x < fbase + firstWidth ℓz a then firstMarked ℓz a D present (x - fbase)
  else if qbase ≤ x ∧ x < qbase + 2 * pointWidth m ν then pointMarked a m ν present (x - qbase)
  else false

variable {present : CircuitKind → Bool} {kind : CircuitKind}

/-- A cell of a hosted kind's message or coefficients is read when the kind is present. -/
theorem vecCell_marked (hosted : kindIndex kind < a) {which : ℕ} (small : which < 2)
    (i : Fin (2 ^ ℓz)) (b : Fin 4) :
    freeCell a fbase qbase m ν ℓz D present (vecCell ℓz fbase which kind i.val b) =
      present kind := by
  have inBlock : 4 * i.val + b.val < 4 * 2 ^ ℓz := by
    have := i.isLt
    have := b.isLt
    omega
  have early : (4 * i.val + b.val) + (2 * kindIndex kind + which) * (4 * 2 ^ ℓz) <
      2 * a * (4 * 2 ^ ℓz) :=
    calc (4 * i.val + b.val) + (2 * kindIndex kind + which) * (4 * 2 ^ ℓz)
        < 4 * 2 ^ ℓz + (2 * kindIndex kind + which) * (4 * 2 ^ ℓz) := by omega
      _ = (2 * kindIndex kind + which + 1) * (4 * 2 ^ ℓz) := by ring
      _ ≤ 2 * a * (4 * 2 ^ ℓz) := Nat.mul_le_mul_right _ (by omega)
  obtain ⟨block, -⟩ := block_split (s := 2 * kindIndex kind + which) inBlock
  have half : (2 * kindIndex kind + which) / 2 = kindIndex kind := by omega
  unfold freeCell vecCell
  rw [ite_eq_left ⟨Nat.le_add_right _ _, by unfold firstWidth; omega⟩, Nat.add_sub_cancel_left]
  unfold firstMarked
  rw [ite_eq_left early, block, half, kindAt_kindIndex]

/-- A cell of a hosted kind's `µ` or `x` is read when the kind is present. -/
theorem headCell_marked (hosted : kindIndex kind < a) {i : ℕ} (small : i < 9) (b : Fin 4) :
    freeCell a fbase qbase m ν ℓz D present (headCell ℓz a fbase kind i b) = present kind := by
  have inBlock : 4 * i + b.val < 36 := by
    have := b.isLt
    omega
  have place := headCell_inside (ℓz := ℓz) (fbase := fbase) hosted
    (show 4 * i + b.val < 64 by omega) 0 (by norm_num)
  obtain ⟨block, offset⟩ := block_split (F := 64) (s := 2 * kindIndex kind + 0)
    (show 4 * i + b.val < 64 by omega)
  have half : (2 * kindIndex kind + 0) / 2 = kindIndex kind := by omega
  have parity : (2 * kindIndex kind + 0) % 2 = 0 := by omega
  unfold freeCell headCell
  rw [show 2 * kindIndex kind * 64 = (2 * kindIndex kind + 0) * 64 by ring, ite_eq_left place,
    Nat.add_sub_cancel_left]
  unfold firstMarked
  rw [ite_eq_right (by omega), Nat.add_sub_cancel_left, block, offset, half, parity,
    kindAt_kindIndex, ite_eq_left rfl, decide_eq_true inBlock, Bool.and_true]

/-- A cell of a hosted kind's root is read when the kind is present. -/
theorem rootCell_marked (hosted : kindIndex kind < a) (wide : D ≤ 64) (o : Fin D) :
    freeCell a fbase qbase m ν ℓz D present (rootCell ℓz a fbase kind o.val) = present kind := by
  have inBlock : o.val < 64 := Nat.lt_of_lt_of_le o.isLt wide
  have place := headCell_inside (ℓz := ℓz) (fbase := fbase) hosted inBlock 1 (by norm_num)
  obtain ⟨block, offset⟩ := block_split (F := 64) (s := 2 * kindIndex kind + 1) inBlock
  have half : (2 * kindIndex kind + 1) / 2 = kindIndex kind := by omega
  have parity : (2 * kindIndex kind + 1) % 2 = 1 := by omega
  unfold freeCell rootCell
  rw [ite_eq_left place, Nat.add_sub_cancel_left]
  unfold firstMarked
  rw [ite_eq_right (by omega), Nat.add_sub_cancel_left, block, offset, half, parity,
    kindAt_kindIndex, ite_eq_right (by norm_num), decide_eq_true o.isLt, Bool.and_true]

/-- A cell of a hosted kind's points is read when the kind is present, for points apart from
the first table. -/
theorem pointCell_marked (hosted : kindIndex kind < a)
    (apart : qbase + 2 * pointWidth m ν ≤ fbase ∨ fbase + firstWidth ℓz a ≤ qbase) {i : ℕ}
    (small : i < ν + m) (b : Fin 4) :
    freeCell a fbase qbase m ν ℓz D present (pointCell qbase m ν kind i b) = present kind := by
  have place := pointCell_inside (qbase := qbase) kind small b
  have inBlock : 4 * i + b.val < pointWidth m ν := by
    have := b.isLt
    unfold pointWidth
    omega
  obtain ⟨block, -⟩ := block_split (s := kindIndex kind) inBlock
  unfold freeCell
  rw [ite_eq_right (by omega), ite_eq_left place]
  unfold pointCell pointMarked
  rw [Nat.add_sub_cancel_left, block, kindAt_kindIndex, decide_eq_true hosted, Bool.true_and]

theorem cellK_same {T T' : ℕ → ZMod Q} {addr : Fin 4 → ℕ} (same : ∀ b, T (addr b) = T' (addr b)) :
    cellK (r := r) T addr = cellK T' addr := by
  unfold cellK
  exact Finset.sum_congr rfl fun b _ => by rw [same b]

/-- **The accumulators read from a table are read from its marked cells alone.** Two tables
that agree at every marked cell give the same accumulators, when each present kind is hosted,
a root fits its block and the points are apart from the first table. -/
theorem cellEntries_marked (options : CircuitKind → Option (Fq4 Q r)) {T T' : ℕ → ZMod Q}
    (hosted : ∀ kind, (options kind).isSome → kindIndex kind < a) (wide : D ≤ 64)
    (apart : qbase + 2 * pointWidth m ν ≤ fbase ∨ fbase + firstWidth ℓz a ≤ qbase)
    (same : ∀ x, freeCell a fbase qbase m ν ℓz D (fun kind => (options kind).isSome) x = true →
      T x = T' x) :
    cellEntries (D := D) (m := m) (ν := ν) ℓz a fbase qbase options T =
      cellEntries ℓz a fbase qbase options T' := by
  funext kind
  unfold cellEntries
  cases entry : options kind with
  | none => rfl
  | some η =>
    have host := hosted kind (by rw [entry]; rfl)
    have here : (fun kind => (options kind).isSome) kind = true := by
      beta_reduce
      rw [entry]
      rfl
    have vec : ∀ which < 2, ∀ i : Fin (2 ^ ℓz),
        cellK (r := r) T (vecCell ℓz fbase which kind i.val) =
          cellK T' (vecCell ℓz fbase which kind i.val) :=
      fun which small i => cellK_same fun b =>
        same _ ((vecCell_marked host small i b).trans here)
    have head : ∀ i < 9, cellK (r := r) T (headCell ℓz a fbase kind i) =
        cellK T' (headCell ℓz a fbase kind i) :=
      fun i small => cellK_same fun b => same _ ((headCell_marked host small b).trans here)
    have point : ∀ i < ν + m, cellK (r := r) T (pointCell qbase m ν kind i) =
        cellK T' (pointCell qbase m ν kind i) :=
      fun i small => cellK_same fun b =>
        same _ ((pointCell_marked host apart small b).trans here)
    have root : ∀ o : Fin D, T (rootCell ℓz a fbase kind o.val) =
        T' (rootCell ℓz a fbase kind o.val) :=
      fun o => same _ ((rootCell_marked host wide o).trans here)
    rw [Option.map_some, Option.map_some]
    unfold cellEntry
    rw [funext root, head 0 (by norm_num), funext (vec 0 (by norm_num)),
      funext (vec 1 (by norm_num)),
      funext fun i : Fin ν => point i.val (Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right _ _)),
      funext fun i : Fin m => point (ν + i.val) (Nat.add_lt_add_left i.isLt _),
      funext fun j : Fin (4 + 4) => head (j.val + 1) (by have := j.isLt; omega)]

/-- **The accumulator read from a table that holds an accumulator's cells is that
accumulator.** The table holds the coordinates of `t`'s message, coefficients, `µ`, `x`, `α`
and `τ` on their cells and `t`'s root on its cells. -/
theorem cellEntry_honest (T : ℕ → ZMod Q) (kind : CircuitKind) (t : AccEntry r D m ν ℓz)
    (vec : ∀ which < 2, ∀ (i : Fin (2 ^ ℓz)) (b : Fin 4),
      T (vecCell ℓz fbase which kind i.val b) =
        toZ (((if which = 0 then t.2.1 else t.2.2) i).coord b))
    (mu : ∀ b, T (headCell ℓz a fbase kind 0 b) = toZ (t.1.claim.μ.coord b))
    (xs : ∀ (j : Fin (4 + 4)) (b : Fin 4),
      T (headCell ℓz a fbase kind (j.val + 1) b) = toZ ((t.1.claim.x j).coord b))
    (root : ∀ o : Fin D, T (rootCell ℓz a fbase kind o.val) = t.1.root o)
    (alpha : ∀ (i : Fin ν) (b : Fin 4),
      T (pointCell qbase m ν kind i.val b) = toZ ((t.1.claim.α i).coord b))
    (tau : ∀ (i : Fin m) (b : Fin 4),
      T (pointCell qbase m ν kind (ν + i.val) b) = toZ ((t.1.claim.τ i).coord b)) :
    cellEntry ℓz a fbase qbase T kind t.1.claim.η = t := by
  obtain ⟨⟨rt, ⟨α, μ, τ, x, η⟩⟩, w, c⟩ := t
  unfold cellEntry
  refine Prod.ext (congrArg₂ AccInstance.mk (funext root) ?_) (Prod.ext ?_ ?_)
  · have points : (fun i : Fin ν => cellK (r := r) T (pointCell qbase m ν kind i.val)) = α :=
      funext fun i => cellK_coords _ _ _ (alpha i)
    have head : cellK (r := r) T (headCell ℓz a fbase kind 0) = μ := cellK_coords _ _ _ mu
    have rows : (fun i : Fin m => cellK (r := r) T (pointCell qbase m ν kind (ν + i.val))) = τ :=
      funext fun i => cellK_coords _ _ _ (tau i)
    have inputs : (fun j : Fin (4 + 4) =>
        cellK (r := r) T (headCell ℓz a fbase kind (j.val + 1))) = x :=
      funext fun j => cellK_coords _ _ _ (xs j)
    dsimp only
    rw [points, head, rows, inputs]
  · exact funext fun i => cellK_coords _ _ _ (vec 0 (by norm_num) i)
  · exact funext fun i => cellK_coords _ _ _ (vec 1 (by norm_num) i)

/-- **The accumulators read from the table of a first message, with its `η`s, are the
message's**, when the points are apart from the first table, a root fits its block and each
accumulator of the message is of a hosted kind. The cells outside the two runs are any
table's. -/
theorem cellEntries_honest (first : CircuitKind → Option (AccEntry r D m ν ℓz))
    (W : ℕ → ZMod Q) (wide : D ≤ 64)
    (apart : qbase + 2 * pointWidth m ν ≤ fbase ∨ fbase + firstWidth ℓz a ≤ qbase)
    (hosted : ∀ kind, (first kind).isSome → kindIndex kind < a) :
    cellEntries ℓz a fbase qbase (fun kind => (first kind).map fun t => t.1.claim.η)
      (accTable a fbase first (pointTable qbase first W)) = first := by
  funext kind
  unfold cellEntries
  beta_reduce
  cases entry : first kind with
  | none => rfl
  | some t =>
    have host := hosted kind (by rw [entry]; rfl)
    exact congrArg some (cellEntry_honest _ kind t
      (fun which small i b => accTable_vec _ host entry small i b)
      (fun b => accTable_mu _ host entry b) (fun j b => accTable_x _ host entry j b)
      (fun o => accTable_root _ host entry wide o)
      (fun i b => by
        rw [accTable_point W entry apart (Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right _ _)) b,
          pointAt_alpha])
      (fun i b => by
        rw [accTable_point W entry apart (Nat.add_lt_add_left i.isLt _) b, pointAt_tau]))

end ProtogaLattice.Exec.Circuit.TwoSlotStep

import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccTable

/-!
# The cells of an accumulator's points in the packed table

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 10. A register
that keeps an accumulator's points `α` and `τ` committed reads them from cells of the packed
table. For the kind of index `k` they are the `4 (ν + m)` cells from
`qbase + k · 4 (ν + m)`, an element of `K = F_{q^4}` on four cells: the `ν` elements of `α`,
then the `m` elements of `τ`.

The table with the points (`pointTable`) is the first message's points on those cells and the
main message's table elsewhere, so the cells hold the points of the committed first message
and are not the prover's to choose.

* `pointCell`, `pointWidth`: **the cells.**
* `pointAt`, `pointCells`, `pointTable`: **the table.**
* `pointAt_alpha`, `pointAt_tau`, `pointAt_past`: the points by number.
* `pointTable_cell`, `pointTable_outside`: what the cells hold.
* `cellK_alpha`, `cellK_tau`: the elements of `K` in those cells.
* `accTable_point`: the first table over a table with the points keeps the points' cells, for
  a block of points that is apart from the first table's cells.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh

local notation "Q" => Params.v1Modulus

variable {r D m ν ℓz : ℕ}

/-- The cells of one kind's points: `ν` elements of `α` and `m` of `τ`. -/
def pointWidth (m ν : ℕ) : ℕ :=
  4 * (ν + m)

/-- **A cell of a kind's points**: element `i` is `α i` below `ν` and `τ (i - ν)` from `ν`. -/
def pointCell (qbase m ν : ℕ) (kind : CircuitKind) (i : ℕ) (b : Fin 4) : ℕ :=
  qbase + ((4 * i + b.val) + kindIndex kind * pointWidth m ν)

/-- An instance's points by number: `α`, then `τ`, zero past their end. -/
def pointAt (inst : AccInstance (Fin D → ZMod Q) (Fq4 Q r) m (4 + 4) ν) (i : ℕ) : Fq4 Q r :=
  if h : i < ν then inst.claim.α ⟨i, h⟩
  else if h : i - ν < m then inst.claim.τ ⟨i - ν, h⟩ else 0

/-- **The points' cells of the first message**, by their number from `qbase`. -/
def pointCells (first : CircuitKind → Option (AccEntry r D m ν ℓz)) (y : ℕ) : ZMod Q :=
  ((first (kindAt (y / pointWidth m ν))).map fun t =>
    cellOf (pointAt t.1) (y % pointWidth m ν)).getD 0

/-- **The table with the points**: the first message's points on their cells, and `W`
elsewhere. -/
def pointTable (qbase : ℕ) (first : CircuitKind → Option (AccEntry r D m ν ℓz))
    (W : ℕ → ZMod Q) (x : ℕ) : ZMod Q :=
  if qbase ≤ x ∧ x < qbase + 2 * pointWidth m ν then pointCells first (x - qbase) else W x

variable {qbase : ℕ} {first : CircuitKind → Option (AccEntry r D m ν ℓz)} {kind : CircuitKind}
  {t : AccEntry r D m ν ℓz}

theorem pointTable_outside (W : ℕ → ZMod Q) {x : ℕ}
    (outside : x < qbase ∨ qbase + 2 * pointWidth m ν ≤ x) :
    pointTable qbase first W x = W x :=
  ite_eq_right fun inside => by omega

theorem pointCell_inside (kind : CircuitKind) {i : ℕ} (small : i < ν + m) (b : Fin 4) :
    qbase ≤ pointCell qbase m ν kind i b ∧
      pointCell qbase m ν kind i b < qbase + 2 * pointWidth m ν := by
  have index := kindIndex_lt_two kind
  have coordinate := b.isLt
  have next : (kindIndex kind + 1) * pointWidth m ν ≤ 2 * pointWidth m ν :=
    Nat.mul_le_mul_right _ (by omega)
  unfold pointCell pointWidth at *
  constructor
  · omega
  · have element : 4 * i + b.val < 4 * (ν + m) := by omega
    calc qbase + (4 * i + b.val + kindIndex kind * (4 * (ν + m)))
        < qbase + (4 * (ν + m) + kindIndex kind * (4 * (ν + m))) :=
          Nat.add_lt_add_left (Nat.add_lt_add_right element _) _
      _ = qbase + (kindIndex kind + 1) * (4 * (ν + m)) := by ring
      _ ≤ qbase + 2 * (4 * (ν + m)) := Nat.add_le_add_left next _

/-- **A cell of a kind's points holds the coordinate of the first message's point.** -/
theorem pointTable_cell (W : ℕ → ZMod Q) (entry : first kind = some t) {i : ℕ}
    (small : i < ν + m) (b : Fin 4) :
    pointTable qbase first W (pointCell qbase m ν kind i b) = toZ ((pointAt t.1 i).coord b) := by
  have place := pointCell_inside (qbase := qbase) kind small b
  have inBlock : 4 * i + b.val < pointWidth m ν := by
    have := b.isLt
    unfold pointWidth
    omega
  obtain ⟨block, offset⟩ := block_split (s := kindIndex kind) inBlock
  unfold pointTable
  rw [ite_eq_left place]
  unfold pointCell pointCells
  rw [Nat.add_sub_cancel_left, block, offset, kindAt_kindIndex, entry]
  exact cellOf_at _ i b

theorem pointAt_alpha (inst : AccInstance (Fin D → ZMod Q) (Fq4 Q r) m (4 + 4) ν) (i : Fin ν) :
    pointAt inst i.val = inst.claim.α i :=
  dite_eq_left i.isLt

theorem pointAt_tau (inst : AccInstance (Fin D → ZMod Q) (Fq4 Q r) m (4 + 4) ν) (i : Fin m) :
    pointAt inst (ν + i.val) = inst.claim.τ i := by
  unfold pointAt
  rw [dite_eq_right (Nat.not_lt.mpr (Nat.le_add_right _ _)),
    dite_eq_left (by rw [Nat.add_sub_cancel_left]; exact i.isLt)]
  exact congrArg inst.claim.τ (Fin.ext (Nat.add_sub_cancel_left ..))

theorem pointAt_past (inst : AccInstance (Fin D → ZMod Q) (Fq4 Q r) m (4 + 4) ν) {i : ℕ}
    (past : ν + m ≤ i) : pointAt inst i = 0 := by
  unfold pointAt
  rw [dite_eq_right (by omega), dite_eq_right (by omega)]

/-- **The four cells of an element of a kind's `α` hold it.** -/
theorem cellK_alpha (W : ℕ → ZMod Q) (entry : first kind = some t) (i : Fin ν) :
    cellK (pointTable qbase first W) (pointCell qbase m ν kind i.val) = t.1.claim.α i :=
  cellK_coords _ _ _ fun b => by
    rw [pointTable_cell W entry (Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right _ _)) b,
      pointAt_alpha]

/-- **The four cells of an element of a kind's `τ` hold it.** -/
theorem cellK_tau (W : ℕ → ZMod Q) (entry : first kind = some t) (i : Fin m) :
    cellK (pointTable qbase first W) (pointCell qbase m ν kind (ν + i.val)) = t.1.claim.τ i :=
  cellK_coords _ _ _ fun b => by
    rw [pointTable_cell W entry (Nat.add_lt_add_left i.isLt _) b, pointAt_tau]

/-- **The first table over a table with the points keeps a cell that is not the first
table's.** -/
theorem accTable_apart {a fbase : ℕ} (W : ℕ → ZMod Q) {x : ℕ}
    (apart : x < fbase ∨ fbase + firstWidth ℓz a ≤ x) :
    accTable a fbase first W x = W x :=
  ite_eq_right fun inside => by omega

/-- **The first table over the table with the points holds a point's coordinate on its
cell**, for a block of points that is apart from the first table's cells. -/
theorem accTable_point {a fbase : ℕ} (W : ℕ → ZMod Q) (entry : first kind = some t)
    (apart : qbase + 2 * pointWidth m ν ≤ fbase ∨ fbase + firstWidth ℓz a ≤ qbase) {i : ℕ}
    (small : i < ν + m) (b : Fin 4) :
    accTable a fbase first (pointTable qbase first W) (pointCell qbase m ν kind i b) =
      toZ ((pointAt t.1 i).coord b) := by
  have place := pointCell_inside (qbase := qbase) kind small b
  rw [accTable_apart _ (by omega)]
  exact pointTable_cell W entry small b

end ProtogaLattice.Exec.Circuit.TwoSlotStep

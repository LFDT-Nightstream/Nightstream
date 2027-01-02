import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccForms
import ProtogaLattice.Spec.Accumulation.Hash.Relation
import ProtogaLattice.Spec.Folding.TwoSlot.Schedule
import ProtogaLattice.Spec.Parameters.Profile

/-!
# The first table of the register: where an accumulator's cells lie

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12. The first
message of a run with a hash accumulator holds, for each kind that has one, the accumulator's
instance, its message `w` and the coefficients `c` of the message's interpolant. In the packed
table they are cells of `ℤ_q` from `fbase` on, an element of `K = F_{q^4}` on four cells:

* for the kind of index `k`, `w` on the `4 · 2^ℓz` cells from `2 k · 4 · 2^ℓz` and `c` on the
  next `4 · 2^ℓz`;
* after the `2 a` blocks of the `a` kinds that the register hosts, for the kind of index `k`,
  `µ` and the eight elements of `x` on the 36 cells from `2 k · 64`, and the root on the cells
  from `(2 k + 1) · 64`.

The table that the argument opens (`accTable`) is the first message on those cells and the main
message's table elsewhere.

* `kindIndex`, `kindAt`: the kinds in the order light, refresh.
* `AccEntry`: an accumulator's instance, message and coefficients.
* `vecCell`, `headCell`, `rootCell`: **the cells.**
* `firstCells`, `accTable`: **the table.**
* `accTable_vec`, `accTable_mu`, `accTable_x`, `accTable_root`, `accTable_outside`: what the
  cells hold.
* `cellK_vec`, `cellK_mu`, `cellK_x`: the elements of `K` in those cells.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh

local notation "Q" => Params.v1Modulus

/-- The index of a kind: the light kind is `0` and the refresh kind is `1`. -/
def kindIndex : CircuitKind → ℕ
  | .light => 0
  | .refresh => 1

/-- The kind of an index. -/
def kindAt (i : ℕ) : CircuitKind :=
  if i = 0 then .light else .refresh

theorem kindAt_kindIndex (kind : CircuitKind) : kindAt (kindIndex kind) = kind := by
  cases kind <;> rfl

theorem kindIndex_lt_two (kind : CircuitKind) : kindIndex kind < 2 := by
  cases kind <;> decide

variable {r D m ν : ℕ}

/-- **An accumulator in the first message**: its instance, its message and the coefficients of
the message's interpolant. -/
abbrev AccEntry (r D m ν ℓz : ℕ) : Type :=
  AccInstance (Fin D → ZMod Q) (Fq4 Q r) m (4 + 4) ν × (Fin (2 ^ ℓz) → Fq4 Q r) ×
    (Fin (2 ^ ℓz) → Fq4 Q r)

/-- A vector of `2^ℓz` elements by number, zero past its end. -/
def vecAt {ℓz : ℕ} (v : Fin (2 ^ ℓz) → Fq4 Q r) (i : ℕ) : Fq4 Q r :=
  if h : i < 2 ^ ℓz then v ⟨i, h⟩ else 0

/-- An instance's `µ` and `x` by number: `µ` at `0` and `x j` at `j + 1`. -/
def headAt (inst : AccInstance (Fin D → ZMod Q) (Fq4 Q r) m (4 + 4) ν) (i : ℕ) : Fq4 Q r :=
  if i = 0 then inst.claim.μ else if h : i - 1 < 4 + 4 then inst.claim.x ⟨i - 1, h⟩ else 0

/-- An instance's root by number, zero past its end. -/
def rootElem (inst : AccInstance (Fin D → ZMod Q) (Fq4 Q r) m (4 + 4) ν) (o : ℕ) : ZMod Q :=
  if h : o < D then inst.root ⟨o, h⟩ else 0

/-- Cell `o` of a list of elements of `K`, four cells an element. -/
def cellOf (v : ℕ → Fq4 Q r) (o : ℕ) : ZMod Q :=
  toZ ((v (o / 4)).coord ⟨o % 4, Nat.mod_lt _ (by norm_num)⟩)

theorem cellOf_at (v : ℕ → Fq4 Q r) (i : ℕ) (b : Fin 4) :
    cellOf v (4 * i + b.val) = toZ ((v i).coord b) := by
  have element : (4 * i + b.val) / 4 = i := by have := b.isLt; omega
  have coordinate : (⟨(4 * i + b.val) % 4, Nat.mod_lt _ (by norm_num)⟩ : Fin 4) = b :=
    Fin.ext (by have := b.isLt; simp only; omega)
  rw [cellOf, element, coordinate]

variable (ℓz a fbase : ℕ)

/-- **A cell of a kind's message (`which = 0`) or coefficients (`which = 1`)**: coordinate `b`
of element `i`. -/
def vecCell (which : ℕ) (kind : CircuitKind) (i : ℕ) (b : Fin 4) : ℕ :=
  fbase + ((4 * i + b.val) + (2 * kindIndex kind + which) * (4 * 2 ^ ℓz))

/-- **A cell of a kind's `µ` (element `0`) or `x` (element `j + 1`).** -/
def headCell (kind : CircuitKind) (i : ℕ) (b : Fin 4) : ℕ :=
  fbase + (2 * a * (4 * 2 ^ ℓz) + ((4 * i + b.val) + 2 * kindIndex kind * 64))

/-- **A cell of a kind's root.** -/
def rootCell (kind : CircuitKind) (o : ℕ) : ℕ :=
  fbase + (2 * a * (4 * 2 ^ ℓz) + (o + (2 * kindIndex kind + 1) * 64))

/-- The cells of the first table: `2 a` blocks of `4 · 2^ℓz` and `2 a` of `64`. -/
def firstWidth : ℕ :=
  2 * a * (4 * 2 ^ ℓz) + 2 * a * 64

variable {ℓz}

/-- **The first message's cells**, by their number from `fbase`. -/
def firstCells (first : CircuitKind → Option (AccEntry r D m ν ℓz)) (y : ℕ) : ZMod Q :=
  if y < 2 * a * (4 * 2 ^ ℓz) then
    ((first (kindAt (y / (4 * 2 ^ ℓz) / 2))).map fun t =>
      cellOf (vecAt (if y / (4 * 2 ^ ℓz) % 2 = 0 then t.2.1 else t.2.2)) (y % (4 * 2 ^ ℓz))).getD 0
  else
    ((first (kindAt ((y - 2 * a * (4 * 2 ^ ℓz)) / 64 / 2))).map fun t =>
      if (y - 2 * a * (4 * 2 ^ ℓz)) / 64 % 2 = 0 then
        cellOf (headAt t.1) ((y - 2 * a * (4 * 2 ^ ℓz)) % 64)
      else rootElem t.1 ((y - 2 * a * (4 * 2 ^ ℓz)) % 64)).getD 0

/-- **The table that the argument opens**: the first message's cells from `fbase`, and the
main message's table elsewhere. -/
def accTable (first : CircuitKind → Option (AccEntry r D m ν ℓz)) (W : ℕ → ZMod Q) (x : ℕ) :
    ZMod Q :=
  if fbase ≤ x ∧ x < fbase + firstWidth ℓz a then firstCells a first (x - fbase) else W x

variable {a fbase}

/-- Below `fbase` the table is the main message's. -/
theorem accTable_outside (first : CircuitKind → Option (AccEntry r D m ν ℓz)) (W : ℕ → ZMod Q)
    {x : ℕ} (below : x < fbase) : accTable a fbase first W x = W x :=
  ite_eq_right fun inside => absurd inside.1 (Nat.not_le.mpr below)

theorem block_split {F s o : ℕ} (inside : o < F) : (o + s * F) / F = s ∧ (o + s * F) % F = o := by
  have positive : 0 < F := Nat.zero_lt_of_lt inside
  exact ⟨by rw [Nat.add_mul_div_right _ _ positive, Nat.div_eq_of_lt inside, zero_add],
    by rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt inside]⟩

variable {first : CircuitKind → Option (AccEntry r D m ν ℓz)} {kind : CircuitKind}
  {t : AccEntry r D m ν ℓz}

/-- **A cell of a hosted kind's message or coefficients holds its coordinate.** -/
theorem accTable_vec (W : ℕ → ZMod Q) (hosted : kindIndex kind < a) (entry : first kind = some t)
    {which : ℕ} (small : which < 2) (i : Fin (2 ^ ℓz)) (b : Fin 4) :
    accTable a fbase first W (vecCell ℓz fbase which kind i.val b) =
      toZ (((if which = 0 then t.2.1 else t.2.2) i).coord b) := by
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
  obtain ⟨block, offset⟩ := block_split (s := 2 * kindIndex kind + which) inBlock
  have half : (2 * kindIndex kind + which) / 2 = kindIndex kind := by omega
  have parity : (2 * kindIndex kind + which) % 2 = which := by omega
  have value : vecAt (if which = 0 then t.2.1 else t.2.2) i.val =
      (if which = 0 then t.2.1 else t.2.2) i := dite_eq_left i.isLt
  unfold accTable vecCell
  rw [ite_eq_left ⟨Nat.le_add_right _ _, by unfold firstWidth; omega⟩, Nat.add_sub_cancel_left]
  unfold firstCells
  rw [ite_eq_left early, block, offset, half, parity, kindAt_kindIndex, entry, Option.map_some,
    Option.getD_some, cellOf_at, value]

theorem headCell_inside (hosted : kindIndex kind < a) {o : ℕ} (small : o < 64) (parity : ℕ)
    (bit : parity < 2) :
    fbase ≤ fbase + (2 * a * (4 * 2 ^ ℓz) + (o + (2 * kindIndex kind + parity) * 64)) ∧
      fbase + (2 * a * (4 * 2 ^ ℓz) + (o + (2 * kindIndex kind + parity) * 64)) <
        fbase + firstWidth ℓz a := by
  unfold firstWidth
  omega

/-- A cell of the small blocks is past the `2 a` large ones. -/
theorem firstCells_late (entry : first kind = some t) {o : ℕ}
    (small : o < 64) {parity : ℕ} (bit : parity < 2) :
    firstCells a first (2 * a * (4 * 2 ^ ℓz) + (o + (2 * kindIndex kind + parity) * 64)) =
      if parity = 0 then cellOf (headAt t.1) o else rootElem t.1 o := by
  obtain ⟨block, offset⟩ := block_split (s := 2 * kindIndex kind + parity) small
  have half : (2 * kindIndex kind + parity) / 2 = kindIndex kind := by omega
  have mod : (2 * kindIndex kind + parity) % 2 = parity := by omega
  unfold firstCells
  rw [ite_eq_right (by omega), Nat.add_sub_cancel_left, block, offset, half, mod,
    kindAt_kindIndex, entry, Option.map_some, Option.getD_some]

/-- **A cell of a hosted kind's `µ` or `x` holds its coordinate.** -/
theorem accTable_head (W : ℕ → ZMod Q) (hosted : kindIndex kind < a) (entry : first kind = some t)
    {i : ℕ} (small : i < 9) (b : Fin 4) :
    accTable a fbase first W (headCell ℓz a fbase kind i b) = toZ ((headAt t.1 i).coord b) := by
  have inBlock : 4 * i + b.val < 64 := by
    have := b.isLt
    omega
  have place := headCell_inside (ℓz := ℓz) (fbase := fbase) hosted inBlock 0 (by norm_num)
  unfold accTable headCell
  rw [show 2 * kindIndex kind * 64 = (2 * kindIndex kind + 0) * 64 by ring, ite_eq_left place,
    Nat.add_sub_cancel_left, firstCells_late entry inBlock (by norm_num), ite_eq_left rfl,
    cellOf_at]

/-- **A cell of a hosted kind's `µ`.** -/
theorem accTable_mu (W : ℕ → ZMod Q) (hosted : kindIndex kind < a) (entry : first kind = some t)
    (b : Fin 4) :
    accTable a fbase first W (headCell ℓz a fbase kind 0 b) = toZ (t.1.claim.μ.coord b) :=
  accTable_head W hosted entry (by norm_num) b

/-- **A cell of a hosted kind's `x`.** -/
theorem accTable_x (W : ℕ → ZMod Q) (hosted : kindIndex kind < a) (entry : first kind = some t)
    (j : Fin (4 + 4)) (b : Fin 4) :
    accTable a fbase first W (headCell ℓz a fbase kind (j.val + 1) b) =
      toZ ((t.1.claim.x j).coord b) := by
  rw [accTable_head W hosted entry (by have := j.isLt; omega) b]
  unfold headAt
  rw [ite_eq_right (Nat.succ_ne_zero _), dite_eq_left (by have := j.isLt; omega)]
  rfl

/-- **A cell of a hosted kind's root.** -/
theorem accTable_root (W : ℕ → ZMod Q) (hosted : kindIndex kind < a) (entry : first kind = some t)
    (wide : D ≤ 64) (o : Fin D) :
    accTable a fbase first W (rootCell ℓz a fbase kind o.val) = t.1.root o := by
  have inBlock : o.val < 64 := Nat.lt_of_lt_of_le o.isLt wide
  have place := headCell_inside (ℓz := ℓz) (fbase := fbase) hosted inBlock 1 (by norm_num)
  unfold accTable rootCell
  rw [ite_eq_left place, Nat.add_sub_cancel_left,
    firstCells_late entry inBlock (by norm_num), ite_eq_right (by norm_num)]
  exact dite_eq_left o.isLt

/-- **The four cells of a hosted kind's message or coefficients hold the element.** -/
theorem cellK_vec (W : ℕ → ZMod Q) (hosted : kindIndex kind < a) (entry : first kind = some t)
    {which : ℕ} (small : which < 2) (i : Fin (2 ^ ℓz)) :
    cellK (accTable a fbase first W) (vecCell ℓz fbase which kind i.val) =
      (if which = 0 then t.2.1 else t.2.2) i :=
  cellK_coords _ _ _ (accTable_vec W hosted entry small i)

/-- **The four cells of a hosted kind's `µ` hold it.** -/
theorem cellK_mu (W : ℕ → ZMod Q) (hosted : kindIndex kind < a) (entry : first kind = some t) :
    cellK (accTable a fbase first W) (headCell ℓz a fbase kind 0) = t.1.claim.μ :=
  cellK_coords _ _ _ (accTable_mu W hosted entry)

/-- **The four cells of an element of a hosted kind's `x` hold it.** -/
theorem cellK_x (W : ℕ → ZMod Q) (hosted : kindIndex kind < a) (entry : first kind = some t)
    (j : Fin (4 + 4)) :
    cellK (accTable a fbase first W) (headCell ℓz a fbase kind (j.val + 1)) = t.1.claim.x j :=
  cellK_coords _ _ _ (accTable_x W hosted entry j)

end ProtogaLattice.Exec.Circuit.TwoSlotStep

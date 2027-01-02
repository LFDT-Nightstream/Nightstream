import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccSetupClears
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HonestCells

/-!
# The honest prover's cells of the register past the first refresh

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12.

`accSetup_clears` takes a table whose closing-lane input cells open, whose added rows hold and
whose step slots hold satisfied steps or zeros. This file builds the cells of that table from
the parts of a clear claim with hash accumulators and a draw of the positions: the cells of
`honestEnv`, and for each kind the accumulator's root, `µ` and `x`, each query's leaf and the
children along each query's path, and each query's position.

* `at1`, `at2`, `at4`: a table of values by number, zero past its end.
* `KindCells`, `KindCells.cell`: **a kind's accumulator columns**, by their number in the
  kind's block.
* `posFill`: **the positions' cells**, by their number from the first.
* `accEnv`: **the closing lane's input columns and the positions' cells of a claim.**
* `accEnv_root`, `accEnv_mu`, `accEnv_x`, `accEnv_leaf`, `accEnv_kid`, `accEnv_pos`,
  `accEnv_base`: what each cell holds.
* `slotBlock_below`: a slot's block ends before `count` slots of each stride end.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Math
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.RoK ProtogaLattice.RoK.Code
open ProtogaLattice.RoK.HashTree ProtogaLattice.Compression ProtogaLattice.Compression.Lib
open ProtogaLattice.Compression.Game
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

/-! ## Tables by number -/

section ByNumber

variable {α : Type} [Zero α] {n m k l : ℕ}

/-- A table's value by number, zero past its end. -/
def at1 (v : Fin n → α) (i : ℕ) : α :=
  if h : i < n then v ⟨i, h⟩ else 0

/-- A table's value by two numbers, zero past its end. -/
def at2 (v : Fin n → Fin m → α) (i j : ℕ) : α :=
  if h : i < n ∧ j < m then v ⟨i, h.1⟩ ⟨j, h.2⟩ else 0

/-- A table's value by four numbers, zero past its end. -/
def at4 (v : Fin n → Fin m → Fin k → Fin l → α) (i j a b : ℕ) : α :=
  if h : (i < n ∧ j < m) ∧ a < k ∧ b < l then v ⟨i, h.1.1⟩ ⟨j, h.1.2⟩ ⟨a, h.2.1⟩ ⟨b, h.2.2⟩
  else 0

theorem at1_val (v : Fin n → α) (i : Fin n) : at1 v i.val = v i :=
  dite_eq_left i.isLt

theorem at2_val (v : Fin n → Fin m → α) (i : Fin n) (j : Fin m) : at2 v i.val j.val = v i j :=
  dite_eq_left ⟨i.isLt, j.isLt⟩

theorem at4_val (v : Fin n → Fin m → Fin k → Fin l → α) (i : Fin n) (j : Fin m) (a : Fin k)
    (b : Fin l) : at4 v i.val j.val a.val b.val = v i j a b :=
  dite_eq_left ⟨⟨i.isLt, j.isLt⟩, a.isLt, b.isLt⟩

/-- The block and the offset of a cell in consecutive blocks of `F` cells. -/
theorem cell_split {F s o : ℕ} (inside : o < F) : (s * F + o) / F = s ∧ (s * F + o) % F = o := by
  rw [Nat.add_comm]
  exact block_split inside

end ByNumber

/-! ## A kind's accumulator columns -/

section Kind

variable (T : SpongeTree (ZMod Q) 4) (h tq : ℕ)

/-- **A kind's accumulator columns**: the root, `µ` and `x` on four coordinates each, each
query's leaf and the children of each node of each query's path. -/
structure KindCells where
  root : Fin T.digest → ZMod Q
  mu : Fin 4 → Fin Q
  x : Fin (4 + 4) → Fin 4 → Fin Q
  leaf : Fin tq → Fin T.width → ZMod Q
  kid : Fin tq → Fin h → Fin T.arity → Fin T.digest → ZMod Q

variable {T h tq}

/-- **A kind's accumulator column by its number** past the kind's bits and public inputs. -/
def KindCells.cell (d : KindCells T h tq) (y : ℕ) : Fin Q :=
  if y < T.digest then ofZ (at1 d.root y)
  else if y < T.digest + 4 then at1 d.mu (y - T.digest)
  else if y < T.digest + 4 + 8 * 4 then
    at2 d.x ((y - (T.digest + 4)) / 4) ((y - (T.digest + 4)) % 4)
  else if y < T.digest + 4 + 8 * 4 + tq * T.width then
    ofZ (at2 d.leaf ((y - (T.digest + 4 + 8 * 4)) / T.width)
      ((y - (T.digest + 4 + 8 * 4)) % T.width))
  else
    ofZ (at4 d.kid
      ((y - (T.digest + 4 + 8 * 4 + tq * T.width)) / (h * (T.arity * T.digest)))
      ((y - (T.digest + 4 + 8 * 4 + tq * T.width)) % (h * (T.arity * T.digest)) /
        (T.arity * T.digest))
      ((y - (T.digest + 4 + 8 * 4 + tq * T.width)) % (h * (T.arity * T.digest)) %
        (T.arity * T.digest) / T.digest)
      ((y - (T.digest + 4 + 8 * 4 + tq * T.width)) % (h * (T.arity * T.digest)) %
        (T.arity * T.digest) % T.digest))

theorem KindCells.cell_root (d : KindCells T h tq) (i : Fin T.digest) :
    d.cell i.val = ofZ (d.root i) := by
  unfold KindCells.cell
  rw [ite_eq_left i.isLt, at1_val]

theorem KindCells.cell_mu (d : KindCells T h tq) (b : Fin 4) :
    d.cell (T.digest + b.val) = d.mu b := by
  have small := b.isLt
  unfold KindCells.cell
  rw [ite_eq_right (by omega), ite_eq_left (by omega), Nat.add_sub_cancel_left, at1_val]

theorem KindCells.cell_x (d : KindCells T h tq) (j : Fin (4 + 4)) (b : Fin 4) :
    d.cell (T.digest + 4 + (j.val * 4 + b.val)) = d.x j b := by
  have small := b.isLt
  have place := j.isLt
  unfold KindCells.cell
  rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega), Nat.add_sub_cancel_left,
    (cell_split small).1, (cell_split small).2, at2_val]

theorem KindCells.cell_leaf (d : KindCells T h tq) (k : Fin tq) (i : Fin T.width) :
    d.cell (T.digest + 4 + 8 * 4 + (k.val * T.width + i.val)) = ofZ (d.leaf k i) := by
  have inside := index_lt k.isLt i.isLt
  unfold KindCells.cell
  rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
    Nat.add_sub_cancel_left, (cell_split i.isLt).1, (cell_split i.isLt).2, at2_val]

theorem KindCells.cell_kid (d : KindCells T h tq) (k : Fin tq) (l : Fin h) (j : Fin T.arity)
    (c : Fin T.digest) :
    d.cell (T.digest + 4 + 8 * 4 + tq * T.width + (k.val * (h * (T.arity * T.digest)) +
      (l.val * (T.arity * T.digest) + (j.val * T.digest + c.val)))) = ofZ (d.kid k l j c) := by
  have child := index_lt j.isLt c.isLt
  have node := index_lt l.isLt child
  unfold KindCells.cell
  rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
    Nat.add_sub_cancel_left, (cell_split node).1, (cell_split node).2, (cell_split child).1,
    (cell_split child).2, (cell_split c.isLt).1, (cell_split c.isLt).2, at4_val]

end Kind

/-- **The positions' cells by their number**: `pq` cells a kind, the light kind's first. -/
def posFill (pq : ℕ) (places : CircuitKind → ℕ → Fin Q) (y : ℕ) : Fin Q :=
  places (kindAt (y / pq)) (y % pq)

theorem posFill_at {pq : ℕ} (places : CircuitKind → ℕ → Fin Q) (kind : CircuitKind) {k : ℕ}
    (query : k < pq) : posFill pq places (kindIndex kind * pq + k) = places kind k := by
  unfold posFill
  rw [(cell_split query).1, (cell_split query).2, kindAt_kindIndex]

/-! ## The columns of a claim with hash accumulators -/

section Cells

variable (r κ ℓ₀ ℓ₁ ℓ₂ t : ℕ) (T : SpongeTree (ZMod Q) 4) (hw cap h tq : ℕ)
  (hash : Fin 4 → Fin Q) (prev : CircuitKind)
  (accs : Slots (LaneAccC (RqC Q 64) (Fq2 Q r) κ ℓ₀ ℓ₁ 4 ℓ₂ t 64)) (side : RState Q)
  (pubs : CircuitKind → List (Fin (4 + 4) → ZMod Q)) (last : Fin (4 + 4) → ZMod Q)
  (cells : CircuitKind → KindCells T h tq) (pos : ℕ → Fin Q) (pbase : ℕ)

/-- **The closing lane's input columns and the positions' cells of a claim with hash
accumulators**: the columns of `honestEnv`, each kind's accumulator columns `cells`, and from
`pbase` the cells `pos`. -/
def accEnv : Env Q := fun c =>
  if pbase ≤ c then pos (c - pbase)
  else if closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 + cap + cap * 8 ≤ c ∧
      c < closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 + closeKindBlock T cap h tq then
    (cells .light).cell (c - (closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 + cap + cap * 8))
  else if closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 + closeKindBlock T cap h tq + cap + cap * 8 ≤ c ∧
      c < closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 + closeKindBlock T cap h tq +
        closeKindBlock T cap h tq then
    (cells .refresh).cell
      (c - (closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 + closeKindBlock T cap h tq + cap + cap * 8))
  else honestEnv r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq hash prev accs side pubs last c

variable {r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq hash prev accs side pubs last cells pos pbase}

/-- **A cell of the positions.** -/
theorem accEnv_pos (y : ℕ) :
    accEnv r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq hash prev accs side pubs last cells pos pbase
      (pbase + y) = pos y := by
  unfold accEnv
  rw [ite_eq_left (Nat.le_add_right _ _), Nat.add_sub_cancel_left]

/-- **A column outside both kinds' accumulator columns** holds what `honestEnv` holds. -/
theorem accEnv_base {c : ℕ} (below : c < pbase)
    (light : c < closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 + cap + cap * 8 ∨
      closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 + closeKindBlock T cap h tq ≤ c)
    (refresh : c < closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 + closeKindBlock T cap h tq + cap +
        cap * 8 ∨
      closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 + closeKindBlock T cap h tq +
        closeKindBlock T cap h tq ≤ c) :
    accEnv r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq hash prev accs side pubs last cells pos pbase c =
      honestEnv r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq hash prev accs side pubs last c := by
  unfold accEnv
  rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega)]

/-- **A kind's accumulator column** holds the kind's cell. -/
theorem accEnv_kind (inputs : closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq ≤ pbase)
    (kind : CircuitKind) {y : ℕ} (inside : cap + cap * 8 + y < closeKindBlock T cap h tq) :
    accEnv r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq hash prev accs side pubs last cells pos pbase
        (closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq kind + cap + cap * 8 + y) =
      (cells kind).cell y := by
  have wide : closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 + closeKindBlock T cap h tq +
      closeKindBlock T cap h tq + 17 ≤ pbase := inputs
  unfold accEnv closeKindBase
  cases kind <;> dsimp only
  · rw [ite_eq_right (by omega), ite_eq_left (by omega)]
    exact congrArg _ (by omega)
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega)]
    exact congrArg _ (by omega)

variable (inputs : closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq ≤ pbase)
include inputs

/-- **A cell of a kind's root.** -/
theorem accEnv_root (kind : CircuitKind) (i : Fin T.digest) :
    accEnv r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq hash prev accs side pubs last cells pos pbase
        (closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq kind + cap + cap * 8 + i.val) =
      ofZ ((cells kind).root i) := by
  have place := i.isLt
  rw [accEnv_kind inputs kind (by unfold closeKindBlock; omega), KindCells.cell_root]

/-- **A cell of a kind's `µ`.** -/
theorem accEnv_mu (kind : CircuitKind) (b : Fin 4) :
    accEnv r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq hash prev accs side pubs last cells pos pbase
        (closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq kind + cap + cap * 8 + T.digest + b.val) =
      (cells kind).mu b := by
  have place := b.isLt
  rw [Nat.add_assoc _ T.digest, accEnv_kind inputs kind (by unfold closeKindBlock; omega),
    KindCells.cell_mu]

/-- **A cell of a kind's `x`.** -/
theorem accEnv_x (kind : CircuitKind) (j : Fin (4 + 4)) (b : Fin 4) :
    accEnv r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq hash prev accs side pubs last cells pos pbase
        (closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq kind + cap + cap * 8 + T.digest + 4 +
          (j.val * 4 + b.val)) = (cells kind).x j b := by
  have place := b.isLt
  have element := j.isLt
  rw [show closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq kind + cap + cap * 8 + T.digest + 4 +
      (j.val * 4 + b.val) = closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq kind + cap + cap * 8 +
        (T.digest + 4 + (j.val * 4 + b.val)) by omega,
    accEnv_kind inputs kind (by unfold closeKindBlock; omega), KindCells.cell_x]

/-- **A cell of a query's leaf.** -/
theorem accEnv_leaf (kind : CircuitKind) (k : Fin tq) (i : Fin T.width) :
    accEnv r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq hash prev accs side pubs last cells pos pbase
        (closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq kind + cap + cap * 8 + T.digest + 4 + 8 * 4 +
          (k.val * T.width + i.val)) = ofZ ((cells kind).leaf k i) := by
  have place := index_lt k.isLt i.isLt
  rw [show closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq kind + cap + cap * 8 + T.digest + 4 + 8 * 4 +
      (k.val * T.width + i.val) = closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq kind + cap + cap * 8 +
        (T.digest + 4 + 8 * 4 + (k.val * T.width + i.val)) by omega,
    accEnv_kind inputs kind (by unfold closeKindBlock; omega), KindCells.cell_leaf]

/-- **A cell of a child on a query's path.** -/
theorem accEnv_kid (kind : CircuitKind) (k : Fin tq) (l : Fin h) (j : Fin T.arity)
    (c : Fin T.digest) :
    accEnv r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq hash prev accs side pubs last cells pos pbase
        (closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq kind + cap + cap * 8 + T.digest + 4 + 8 * 4 +
          tq * T.width + (k.val * (h * (T.arity * T.digest)) +
            (l.val * (T.arity * T.digest) + (j.val * T.digest + c.val)))) =
      ofZ ((cells kind).kid k l j c) := by
  have place := index_lt k.isLt (index_lt l.isLt (index_lt j.isLt c.isLt))
  rw [show closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq kind + cap + cap * 8 + T.digest + 4 + 8 * 4 +
      tq * T.width + (k.val * (h * (T.arity * T.digest)) +
        (l.val * (T.arity * T.digest) + (j.val * T.digest + c.val))) =
      closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq kind + cap + cap * 8 +
        (T.digest + 4 + 8 * 4 + tq * T.width + (k.val * (h * (T.arity * T.digest)) +
          (l.val * (T.arity * T.digest) + (j.val * T.digest + c.val)))) by omega,
    accEnv_kind inputs kind (by unfold closeKindBlock; omega), KindCells.cell_kid]

end Cells

/-- A slot's block ends before `count` slots of each stride end. -/
theorem slotBlock_below {ℓz base stride count : ℕ} (positive : 0 < stride) (kind : CircuitKind)
    {s : ℕ} (real : s < count) (c : Fin (2 ^ ℓz)) :
    slotBlock ℓz base stride kind s c < base + stride * count * 2 ^ ℓz := by
  have place : (stride * s + match kind with
      | .light => 0
      | .refresh => stride - 1) < stride * count := by
    have next : stride * s + stride ≤ stride * count := by
      rw [← Nat.mul_succ]
      exact Nat.mul_le_mul_left _ real
    cases kind <;> simp only <;> omega
  exact Nat.add_lt_add_left (index_lt place c.isLt) base

end ProtogaLattice.Exec.Circuit.TwoSlotStep

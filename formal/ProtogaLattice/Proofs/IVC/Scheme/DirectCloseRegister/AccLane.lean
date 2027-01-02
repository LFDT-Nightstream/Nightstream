import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccDecode
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.Setup
import ProtogaLattice.Proofs.Compression.Fresh.Direct.AccRegisterBatch
import ProtogaLattice.Proofs.Accumulation.Hash.CloseConsistency

/-!
# The register of the direct close with a hash accumulator: the batch and its binding

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12. The batch of
a view of a run past its first refresh, and what a table that clears it decodes to.

**The table.** The packed table is the first message's cells from `fbase` (`accTable`) and the
main message's cells elsewhere. Every lane reads the one table.

**The batch** (`accBatch`), a function of the verifier's view:

* members `0` and `1`: each kind's shared step lane, `cap + 1` slots a kind;
* member `2`: the closing lane's rows with a path for each of `pq` positions of each kind,
  and the rows `accRows`:
  * a row for each position's cell, that fixes it to the drawn position;
  * for each kind with an accumulator in the view, a row for each of the lane's columns of
    the root, `µ` and `x`, that equates it with the first message's cell;
* member `3`: for each kind with an accumulator, the two coordinates over `F_{q^2}` of the
  check on its two tables (`jointAccepts`), which is one linear form of the table's cells.

* `constRow`, `eqRow`, `positionRows`, `tieRows`, `accRows`: the rows added to the lane.
* `accPublic`, `accLane`: the closing lane of a view.
* `JointIndex`, `jointAddr`, `jointCoef`, `jointWeight`, `jointRow`, `accJoint`: the linear form
  of the check on the two tables, and `jointAccepts_of_form`.
* `accBatch`, `accWeights`, `AccSizes`: the batch, its weights and what the layout needs.
* `accLane_cells`: a cleared lane has `CloseCellsOpen` and its added rows.
* `acc_binds`: **binding.** A table that clears the batch of a view decodes to a main table
  with `LaneChecked`, `PathsOpenAt` on Poseidon2 and `JointAcceptedAt`.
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

/-! ## Rows that fix or equate cells -/

/-- The row that holds exactly when column `c` is the constant `v`. -/
def constRow (c : ℕ) (v : Fin Q) : Row Q :=
  ⟨Lin.var c, Lin.ofConst 1, Lin.ofConst v, Lin.ofConst 0⟩

/-- The row that holds exactly when columns `c` and `c'` are equal. -/
def eqRow (c c' : ℕ) : Row Q :=
  ⟨Lin.var c, Lin.ofConst 1, Lin.var c', Lin.ofConst 0⟩

open Fin.CommRing in
theorem constRow_holds {c : ℕ} {v : Fin Q} {env : Env Q} (holds : (constRow c v).Holds env) :
    env c = v := by
  have row : env c * 1 + 0 ^ 7 = v := by
    simpa only [Row.Holds, constRow, Lin.eval_var, Lin.eval_ofConst] using holds
  linear_combination row

open Fin.CommRing in
theorem eqRow_holds {c c' : ℕ} {env : Env Q} (holds : (eqRow c c').Holds env) :
    env c = env c' := by
  have row : env c * 1 + 0 ^ 7 = env c' := by
    simpa only [Row.Holds, eqRow, Lin.eval_var, Lin.eval_ofConst] using holds
  linear_combination row

open Fin.CommRing in
theorem constRow_of {c : ℕ} {v : Fin Q} {env : Env Q} (cell : env c = v) :
    (constRow c v).Holds env := by
  have row : env c * 1 + 0 ^ 7 = v := by linear_combination cell
  simpa only [Row.Holds, constRow, Lin.eval_var, Lin.eval_ofConst] using row

open Fin.CommRing in
theorem eqRow_of {c c' : ℕ} {env : Env Q} (cell : env c = env c') :
    (eqRow c c').Holds env := by
  have row : env c * 1 + 0 ^ 7 = env c' := by linear_combination cell
  simpa only [Row.Holds, eqRow, Lin.eval_var, Lin.eval_ofConst] using row

/-- Four columns that hold the coordinates of `y` hold `y`. -/
theorem kAt_coords {r : ℕ} (env : Env Q) (c : Fin 4 → ℕ) (y : Fq4 Q r)
    (cells : ∀ b, env (c b) = y.coord b) : CloseCells.kAt env c = y := by
  unfold CloseCells.kAt
  rw [cells 0, cells 1, cells 2, cells 3]
  rfl

theorem coord_kAt {r : ℕ} (env : Env Q) (c : Fin 4 → ℕ) (b : Fin 4) :
    (CloseCells.kAt (r := r) env c).coord b = env (c b) := by
  fin_cases b <;> rfl

/-- A cell of a hosted kind's message or coefficients is a cell of the first table. -/
theorem vecCell_lt {ℓz a fbase : ℕ} {kind : CircuitKind} (hosted : kindIndex kind < a)
    {which : ℕ} (small : which < 2) (i : Fin (2 ^ ℓz)) (b : Fin 4) :
    vecCell ℓz fbase which kind i.val b < fbase + firstWidth ℓz a := by
  have next : (2 * kindIndex kind + which + 1) * (4 * 2 ^ ℓz) ≤ 2 * a * (4 * 2 ^ ℓz) :=
    Nat.mul_le_mul_right _ (by omega)
  have element : 4 * i.val + b.val < 4 * 2 ^ ℓz := by
    have := i.isLt
    have := b.isLt
    omega
  calc vecCell ℓz fbase which kind i.val b
      < fbase + (4 * 2 ^ ℓz + (2 * kindIndex kind + which) * (4 * 2 ^ ℓz)) :=
        Nat.add_lt_add_left (Nat.add_lt_add_right element _) _
    _ = fbase + (2 * kindIndex kind + which + 1) * (4 * 2 ^ ℓz) := by ring
    _ ≤ fbase + 2 * a * (4 * 2 ^ ℓz) := Nat.add_le_add_left next _
    _ ≤ fbase + firstWidth ℓz a := Nat.add_le_add_left (Nat.le_add_right _ _) _

/-! ## The check on the two tables as one linear form -/

section Joint

variable {K E : Type} [Field K] [Field E] [Algebra E K] {κ ν t : ℕ}

/-- **The index of the terms of the check on the two tables**: the coefficients, the message,
`µ`, and the opened symbols. -/
abbrev JointIndex (κ t : ℕ) : Type :=
  (Fin (2 ^ κ) ⊕ Fin (2 ^ κ)) ⊕ (Unit ⊕ Fin t)

/-- **The coefficient of each term**: the batched forms on the coefficients, minus the
equality weights on the message, minus the batching challenge's powers on `µ` and the
symbols. -/
noncomputable def jointCoef (g : K) (α : Fin ν → K) (pos : Fin t → Fin ν → Bool)
    (ρ : Fin κ → E) (γ : E) : JointIndex κ t → K :=
  Sum.elim
    (Sum.elim (fun m => batchWeights (algebraMap E K γ) (jointForms g α pos (embedPoint ρ)) m)
      fun m => -eqVal (cube ((binEquiv κ).symm m)) (embedPoint ρ))
    (Sum.elim (fun _ => -algebraMap E K γ) fun k => -algebraMap E K γ ^ (k.val + 1 + 1))

/-- **A vanishing form is the check.** -/
theorem jointAccepts_of_form {g : K} {w c : Fin (2 ^ κ) → K} {α : Fin ν → K} {μ : K}
    {pos : Fin t → Fin ν → Bool} {s : Fin t → K} {ρ : Fin κ → E} {γ : E}
    (zero : (∑ m, c m * batchWeights (algebraMap E K γ) (jointForms g α pos (embedPoint ρ)) m +
        ∑ m, w m * -eqVal (cube ((binEquiv κ).symm m)) (embedPoint ρ)) +
      (μ * -algebraMap E K γ + ∑ k : Fin t, s k * -algebraMap E K γ ^ (k.val + 1 + 1)) = 0) :
    jointAccepts g w c α μ pos s ρ γ := by
  have target : mleVal (cubeWord κ w) (embedPoint (K := K) ρ) =
      ∑ m, eqVal (cube ((binEquiv κ).symm m)) (embedPoint ρ) * w m := by
    unfold mleVal
    rw [← (binEquiv κ).symm.sum_comp]
    refine Finset.sum_congr rfl fun m _ => ?_
    rw [cubeWord_apply, Equiv.apply_symm_apply]
  have message : ∑ m, w m * -eqVal (cube ((binEquiv κ).symm m)) (embedPoint (K := K) ρ) =
      -∑ m, eqVal (cube ((binEquiv κ).symm m)) (embedPoint ρ) * w m := by
    rw [← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun _ _ => by ring
  have symbols : ∑ k : Fin t, s k * -algebraMap E K γ ^ (k.val + 1 + 1) =
      -∑ k : Fin t, algebraMap E K γ ^ (k.val + 1 + 1) * s k := by
    rw [← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun _ _ => by ring
  rw [message, symbols] at zero
  unfold jointAccepts batchTarget
  rw [Fin.sum_univ_succ, Fin.sum_univ_succ]
  simp only [jointTargets, Fin.cons_zero, Fin.cons_succ, Fin.val_zero, Fin.val_succ, pow_zero,
    one_mul, zero_add, pow_one]
  rw [target]
  linear_combination zero

end Joint

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)
  (cap pq : ℕ) (Ds : CircuitKind → SpotDecider (ZMod Q) 4)
  (hq : ∀ kind, (Ds kind).queries = pq)

local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐁" => stepShape X h8
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words
local notation "𝐂" => closeCells (stepShape X h8) Z.acc cap Z.accHeight pq 0
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq
local notation "𝐄" => Fq2 Q r

/-- A leaf's column is an input column of the lane. -/
theorem leafColumn_lt (kind : CircuitKind) (k : Fin pq) (b : Fin 4) :
    leafColumn X h8 Z cap pq kind k b < 𝐖 := by
  have base := closeKindBase_le (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc kind
  unfold closeKindBlock at base
  unfold leafColumn
  split_ifs with narrow
  · have cell := index_lt k.isLt narrow
    change closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 𝐁.w cap Z.accHeight pq kind + cap + cap * 8 +
      Z.acc.digest + 4 + 8 * 4 + (k.val * Z.acc.width + b.val) < _
    exact Nat.lt_of_lt_of_le (by omega) base
  · exact Nat.lt_of_lt_of_le (Nat.zero_lt_succ 16) (Nat.le_add_left _ _)

/-! ## The lane of a view -/

/-- **The closing lane's public inputs that a view fixes**: the statement, the depths that the
prover sent in the clear, `α`, `τ`, `η` of each accumulator that the view has, and the drawn
positions. -/
def accPublic (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) :
    ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq :=
  ⟨V.steps, V.z0, V.zn, V.shown, fun kind => (V.accs kind).map fun a => (a.α, a.τ, a.η),
    fun kind k => V.places kind (Fin.cast (hq kind).symm k)⟩

/-- **The rows of the positions' cells**: each query's cell is its drawn position's number. -/
def positionRows (pbase : ℕ) (places : CircuitKind → Fin pq → Fin ν → Bool)
    (kind : CircuitKind) : List (Row Q) :=
  List.ofFn fun k : Fin pq =>
    constRow (posCell pq pbase kind k.val) (Fin.ofNat Q (binEquiv ν (places kind k)).val)

variable (X h8) in
/-- **The rows that tie a kind's accumulator to the first message**: the lane's columns of the
root, `µ` and `x` are the first table's cells. -/
def tieRows (a fbase : ℕ) (kind : CircuitKind) : List (Row Q) :=
  (List.ofFn fun i : Fin Z.acc.digest => eqRow (𝐂.root kind i) (rootCell ℓz a fbase kind i.val)) ++
    ((List.ofFn fun b : Fin 4 => eqRow (𝐂.mu kind b) (headCell ℓz a fbase kind 0 b)) ++
      (List.finRange (4 + 4)).flatMap fun j => List.ofFn fun b : Fin 4 =>
        eqRow (𝐂.x kind j b) (headCell ℓz a fbase kind (j.val + 1) b))

/-- **The rows that a view adds to the closing lane.** -/
def accRows (a fbase pbase : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) : List (Row Q) :=
  (positionRows pq pbase (accPublic G Ms lays words Z S hold pq Ds hq V).places .light ++
    positionRows pq pbase (accPublic G Ms lays words Z S hold pq Ds hq V).places .refresh) ++
  ((if (V.accs .light).isSome then tieRows X h8 Z cap pq a fbase .light else []) ++
    if (V.accs .refresh).isSome then tieRows X h8 Z cap pq a fbase .refresh else [])

theorem tieRows_length (a fbase : ℕ) (kind : CircuitKind) :
    (tieRows X h8 Z cap pq a fbase kind).length = Z.acc.digest + 36 := by
  simp [tieRows]

theorem accRows_length (a fbase pbase : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) :
    (accRows G Ms lays words Z S hold cap pq Ds hq a fbase pbase V).length ≤
      2 * pq + 2 * (Z.acc.digest + 36) := by
  unfold accRows positionRows
  simp only [List.length_append, List.length_ofFn]
  have light : (if (V.accs .light).isSome then tieRows X h8 Z cap pq a fbase .light
      else []).length ≤ Z.acc.digest + 36 := by
    split_ifs
    · exact (tieRows_length Z cap pq a fbase _).le
    · exact Nat.zero_le _
  have refresh : (if (V.accs .refresh).isSome then tieRows X h8 Z cap pq a fbase .refresh
      else []).length ≤ Z.acc.digest + 36 := by
    split_ifs
    · exact (tieRows_length Z cap pq a fbase _).le
    · exact Nat.zero_le _
  omega

theorem positionRows_mem (a fbase pbase : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (kind : CircuitKind) (k : Fin pq) :
    constRow (posCell pq pbase kind k.val)
        (Fin.ofNat Q (binEquiv ν (V.places kind (Fin.cast (hq kind).symm k))).val) ∈
      accRows G Ms lays words Z S hold cap pq Ds hq a fbase pbase V := by
  refine List.mem_append_left _ ?_
  cases kind
  · exact List.mem_append_left _ (List.mem_ofFn.mpr ⟨k, rfl⟩)
  · exact List.mem_append_right _ (List.mem_ofFn.mpr ⟨k, rfl⟩)

theorem tieRows_mem (a fbase pbase : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (kind : CircuitKind) (present : (V.accs kind).isSome) {row : Row Q}
    (member : row ∈ tieRows X h8 Z cap pq a fbase kind) :
    row ∈ accRows G Ms lays words Z S hold cap pq Ds hq a fbase pbase V := by
  refine List.mem_append_right _ ?_
  cases kind
  · exact List.mem_append_left _ (by rw [ite_eq_left present]; exact member)
  · exact List.mem_append_right _ (by rw [ite_eq_left present]; exact member)

variable (hT : 0 < Z.acc.arity) (hT2 : 2 * Z.acc.arity ≤ Q)

/-- **The closing lane of a view**, column `c` at the cell `c` of the packed table, with the
rows `accRows`. -/
def accLane [mode : CloseMode Z.acc]
    (a fbase pbase : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) : RowLane Q :=
  ⟨closeRows (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq V) ++
    accRows G Ms lays words Z S hold cap pq Ds hq a fbase pbase V, id⟩

/-! ## The form of the check on a kind's two tables -/

variable (X h8) in
/-- **The four cells of each term** of the check on a kind's two tables: the coefficients and
the message in the first table, `µ` in the first table, and each symbol on the lane's leaf. -/
def jointAddr (a fbase : ℕ) (kind : CircuitKind) :
    JointIndex ℓz (Ds kind).queries → Fin 4 → ℕ :=
  Sum.elim
    (Sum.elim (fun m => vecCell ℓz fbase 1 kind m.val) fun m => vecCell ℓz fbase 0 kind m.val)
    (Sum.elim (fun _ => headCell ℓz a fbase kind 0)
      fun k => leafColumn X h8 Z cap pq kind (Fin.cast (hq kind) k))

/-- **The weight of a cell in coordinate `e` of the check on a kind's two tables**, zero for a
kind with no accumulator in the view. -/
noncomputable def jointWeight (a fbase : ℕ) (g : Fq4 Q r) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (kind : CircuitKind) (e : Fin 2) (x : ℕ) : 𝐄 :=
  (V.accs kind).elim 0 fun acc =>
    formWeight ((Fq4.towerBasis (q := Q) (r := r)).coord e)
      (jointAddr X h8 Z cap pq Ds hq a fbase kind)
      (jointCoef g acc.α (V.places kind) V.point V.batch) x

/-- **The linear claims' weights on row `i`**: the light kind's check on row `0` and the
refresh kind's on row `1`. -/
noncomputable def jointRow (a fbase : ℕ) (g : Fq4 Q r) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (e : Fin 2) (i x : ℕ) : 𝐄 :=
  (if i = 0 then jointWeight G Ms lays words Z S hold cap pq Ds hq a fbase g V .light e x else 0) +
    if i = 1 then jointWeight G Ms lays words Z S hold cap pq Ds hq a fbase g V .refresh e x
    else 0

theorem jointRow_kind (a fbase : ℕ) (g : Fq4 Q r) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (e : Fin 2) (kind : CircuitKind) (x : ℕ) :
    jointRow G Ms lays words Z S hold cap pq Ds hq a fbase g V e (kindIndex kind) x =
      jointWeight G Ms lays words Z S hold cap pq Ds hq a fbase g V kind e x := by
  cases kind <;> simp [jointRow, kindIndex]

/-- **The weights of the member of linear claims**: the two coordinates of the checks. -/
noncomputable def accJoint (a fbase : ℕ) (g : Fq4 Q r) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) :
    Fin 4 → ℕ → ℕ → 𝐄 :=
  ![jointRow G Ms lays words Z S hold cap pq Ds hq a fbase g V 0,
    jointRow G Ms lays words Z S hold cap pq Ds hq a fbase g V 1, 0, 0]

/-! ## The batch of a view -/

/-- **The batch of a view**: the kinds' shared step lanes, the closing lane with the clear
check, and the member of linear claims. -/
noncomputable def accBatch [mode : CloseMode Z.acc] (a fbase pbase base index : ℕ)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) : DirectBatch 𝐄 8 4 :=
  AccRegister.batch (fun kind => (𝐗).cs kind) (fun _ => cap + 1)
    (stepRead X h8 Z cap pq base 2)
    (accLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V) index
    (RegisterClear G Ms lays words Z S hold Ds V)

/-- **The weights of the batch of a view.** -/
noncomputable def accWeights [mode : CloseMode Z.acc] (a fbase pbase base : ℕ) (g : Fq4 Q r)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) : Fin 8 → Fin 4 → ℕ → ℕ → 𝐄 :=
  AccRegister.weights (fun kind => (𝐗).cs kind) (fun _ => cap + 1)
    (stepRead X h8 Z cap pq base 2)
    (accLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V)
    (accJoint G Ms lays words Z S hold cap pq Ds hq a fbase g V)

/-- **What the layout needs of the sizes**, for a table of `2^wVars` cells with the first
table's cells from `fbase`, the positions' cells from `pbase`, the step slots from `base` and
`index` index variables.

* `inputs`, `positions`, `first`, `blocks`: the closing lane's input columns, the positions'
  cells, the first table's cells and the `cap + 1` slots of each kind are cells of the table.
* `slots`: the `cap + 1` slots are rows of the batch.
* `rows`: the closing lane's rows and the rows that a view adds are rows of the batch, at
  every public input.
* `joint`: the batch has the two rows of the linear claims.
* `places`, `depth`: the lane's places are within the scheme's cap, which is below `q`.
* `digest`: a root is within its block of the first table. -/
structure AccSizes [mode : CloseMode Z.acc] (a wVars fbase pbase base index : ℕ) : Prop where
  inputs : 𝐖 ≤ 2 ^ wVars
  positions : pbase + 2 * pq ≤ 2 ^ wVars
  first : fbase + firstWidth ℓz a ≤ 2 ^ wVars
  blocks : base + 2 * (cap + 1) * 2 ^ ℓz ≤ 2 ^ wVars
  slots : (cap + 1) * 2 ^ (ℓ₀ + ℓ₁) ≤ 2 ^ (ℓ₀ + ℓ₁ + index)
  rows : ∀ P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq,
    (closeRows (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key P).length +
      (2 * pq + 2 * (Z.acc.digest + 36)) ≤ 2 ^ (ℓ₀ + ℓ₁ + index)
  joint : 2 ≤ 2 ^ (ℓ₀ + ℓ₁ + index)
  places : cap ≤ (𝐗).cap
  depth : (𝐗).cap < Q
  digest : Z.acc.digest ≤ 64

variable {cap pq Ds hq} {hT hT2}

/-- **A cleared closing lane has its checks and its added rows.** When the residuals of the
member `2` vanish on a table of cells of `ℤ_q`, at a view with the clear check, the closing
lane's checks hold of the values in the table's cells (`CloseCellsOpen`), and every row of
`accRows` holds. -/
theorem accLane_cells [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (g : Fq4 Q r) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (clear : RegisterClear G Ms lays words Z S hold Ds V) (W : ℕ → ZMod Q)
    (cleared :
      ∀ i < 2 ^ (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
          V).n,
        (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).residual
          ((accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).ccs (2 : Fin 4))
          ((accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).columns wVars (fun x => algebraMap (ZMod Q) 𝐄 (W x))
            (accWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V))
          i = 0) :
    CloseCellsOpen G Ms lays words Z S hold cap pq
        (accPublic G Ms lays words Z S hold pq Ds hq V)
        ((accLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V).env wVars W) ∧
      RowsHold ((accLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V).env wVars W)
        (accRows G Ms lays words Z S hold cap pq Ds hq a fbase pbase V) := by
  have fits : (accLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V).rows.length ≤
      2 ^ (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index V).n := by
    refine Nat.le_trans ?_ (sizes.rows (accPublic G Ms lays words Z S hold pq Ds hq V))
    change List.length (_ ++ _) ≤ _
    rw [List.length_append]
    exact Nat.add_le_add_left (accRows_length G Ms lays words Z S hold cap pq Ds hq _ _ _ V) _
  have rowsHold :
      RowsHold ((accLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V).env wVars W)
        (accLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V).rows :=
    ((accLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V).member_cleared_iff
      (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index V)
      (accWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V)
      (2 : Fin 4) id (AccRegister.rows_ccs _ _ _ _ _ _) (AccRegister.rows_known _ _ _ _ _ _)
      (AccRegister.rows_weights _ _ _ _ _ _ _) fits wVars W).mp cleared
  exact ⟨(closeRegisterOpens_iff G Ms lays words Z S hold cap pq hX hc hQ hleaves _ clear.2.1
    (fun slot => Nat.lt_of_le_of_lt (clear.2.2 slot) sizes.depth) _).mp
      (closeRows_sound 𝐁 𝐓 Z.acc hT hT2 hX hν hQ hleaves (𝐑).scheme.key _
        fun row member => rowsHold row (List.mem_append_left _ member)),
    fun row member => rowsHold row (List.mem_append_right _ member)⟩

/-- The four cells of a leaf hold the opened symbol, in a table that has the lane's input
columns. -/
theorem cellK_leaf {wVars : ℕ} (inputs : 𝐖 ≤ 2 ^ wVars) (W : ℕ → ZMod Q) (kind : CircuitKind)
    (k : Fin pq) :
    cellK W (leafColumn X h8 Z cap pq kind k) =
      accSymbol X h8 Z cap pq (tableEnv wVars W) kind k :=
  cellK_coords _ _ _ fun b => by
    unfold accSymbol
    rw [coord_kAt]
    change W _ = toZ (if _ < 2 ^ wVars then ofZ (W _) else 0)
    rw [ite_eq_left (Nat.lt_of_lt_of_le (leafColumn_lt Z cap pq kind k b) inputs), toZ_ofZ]

/-- **Binding.** A table of cells of `ℤ_q`, the first table's cells from `fbase` and the main
message's elsewhere, clears the batch of a view whose accumulators are those of the first
table, and every kind with an accumulator is hosted. Then the first table and the main table
that the cells decode to have `LaneChecked`, each accumulator's paths open its root on
Poseidon2 at the view's positions (`PathsOpenAt`, or their shape alone in the ideal mode:
`AccPathsBound`), and the check on each accumulator's two
tables holds (`JointAcceptedAt`).

The clear check gives the step count and the depths. The closing lane gives `CloseCellsOpen`
and the added rows (`accLane_cells`): a tie row makes the lane's root, `µ` and `x` those of
the first table, so the accumulator digest that the lane opens is the first table's instance's,
and a position row makes the decoded path the lane's path to the drawn position. Each kind's
shared step lane gives the system of every slot whose gate holds `1`. The member of linear
claims gives both coordinates of the check on the two tables, on the first table's cells and
the lane's leaves. -/
theorem acc_binds [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem) (g : Fq4 Q r)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz))
    (accs : ∀ kind, V.accs kind =
      (first kind).map fun f => ⟨f.1.claim.α, f.1.claim.τ, f.1.claim.η⟩)
    (hosted : ∀ kind, (first kind).isSome → kindIndex kind < a)
    (W : ℕ → ZMod Q)
    (cleared : ∀ j,
      (∀ i < 2 ^ (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
          V).n,
        (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).residual
          ((accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).lane j)
          ((accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).columns wVars (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x))
            (accWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V))
          i = 0) ∧
      ∀ i < 2 ^ (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
          V).n,
        (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).residual
          ((accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).ccs j)
          ((accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).columns wVars (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x))
            (accWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V))
          i = 0) :
    LaneChecked (⟨⟨V.steps, V.z0, V.zn, first⟩, V.point,
        accBody G Ms lays words Z S hold cap pq Ds hq base 2 pbase V.shown
          (tableEnv wVars (accTable a fbase first W)) (accTable a fbase first W),
        V.batch⟩ : (𝐑).CloseTranscript Ds 𝐄) ∧
      AccPathsBound G Ms lays words Z S hold Ds V.places (⟨⟨V.steps, V.z0, V.zn, first⟩, V.point,
        accBody G Ms lays words Z S hold cap pq Ds hq base 2 pbase V.shown
          (tableEnv wVars (accTable a fbase first W)) (accTable a fbase first W),
        V.batch⟩ : (𝐑).CloseTranscript Ds 𝐄) ∧
      JointAcceptedAt g V.places (⟨⟨V.steps, V.z0, V.zn, first⟩, V.point,
        accBody G Ms lays words Z S hold cap pq Ds hq base 2 pbase V.shown
          (tableEnv wVars (accTable a fbase first W)) (accTable a fbase first W),
        V.batch⟩ : (𝐑).CloseTranscript Ds 𝐄) := by
  have clear : RegisterClear G Ms lays words Z S hold Ds V :=
    AccRegister.clear_of_cleared _ _ _ _ _ _ _ (cleared (2 : Fin 4)).1
  have lane : CloseCellsOpen G Ms lays words Z S hold cap pq
        (accPublic G Ms lays words Z S hold pq Ds hq V)
        (tableEnv wVars (accTable a fbase first W)) ∧
      RowsHold (tableEnv wVars (accTable a fbase first W))
        (accRows G Ms lays words Z S hold cap pq Ds hq a fbase pbase V) :=
    accLane_cells G Ms lays words Z S hold sizes hX hc hν hQ hleaves g V clear
      (accTable a fbase first W) (cleared (2 : Fin 4)).2
  obtain ⟨opens, added⟩ := lane
  obtain ⟨positive, below, within⟩ := clear
  have cell : ∀ {c : ℕ}, c < 2 ^ wVars →
      tableEnv wVars (accTable a fbase first W) c = ofZ (accTable a fbase first W c) :=
    fun inside => ite_eq_left inside
  have below' := fun kind =>
    closeCells_below (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc kind
  have inside : ∀ {c : ℕ}, c < 𝐖 → c < 2 ^ wVars := fun input =>
    Nat.lt_of_lt_of_le input sizes.inputs
  have small : 2 ^ ν < Q := Nat.lt_of_le_of_lt hleaves hQ
  have routed : ∀ kind, ∀ s < cap + 1,
      (stepGate X h8 Z cap pq kind s).elim 1 (accTable a fbase first W) = 1 →
      ((𝐗).cs kind).toSystem.Sat
        (fun c => accTable a fbase first W (stepCell X h8 Z cap pq kind s c))
        (slotWit (accTable a fbase first W) (stepRead X h8 Z cap pq base 2 kind) s) :=
    fun kind s real =>
    sat_routed (C := (𝐗).cs kind)
      (AccRegister.hosts (fun kind => (𝐗).cs kind) (fun _ => cap + 1)
        (stepRead X h8 Z cap pq base 2)
        (accLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V)
        (accJoint G Ms lays words Z S hold cap pq Ds hq a fbase g V) index
        (RegisterClear G Ms lays words Z S hold Ds V) kind) h8
      (fun s _ x held => by
        obtain rfl := Option.some.inj held
        split_ifs
        · exact inside ((below' kind).1 _)
        · exact inside (below' kind).2.2.1)
      (fun s real c => slotBlock_lt (by norm_num) sizes.blocks kind real c)
      (fun s _ c => by
        unfold stepCell
        split_ifs
        · exact inside ((below' kind).2.1 _ _)
        · exact inside ((below' kind).2.2.2.1 _)) (accTable a fbase first W) sizes.slots
      (cleared (AccRegister.member kind)).2 s real
  have present : ∀ kind f, first kind = some f → (V.accs kind).isSome ∧ kindIndex kind < a :=
    fun kind f entry => ⟨by rw [accs kind, entry]; rfl, hosted kind (by rw [entry]; rfl)⟩
  have tied : ∀ kind f, first kind = some f → ∀ {row : Row Q},
      row ∈ tieRows X h8 Z cap pq a fbase kind →
        row.Holds (tableEnv wVars (accTable a fbase first W)) :=
    fun kind f entry row member =>
      added row (tieRows_mem G Ms lays words Z S hold cap pq Ds hq a fbase pbase V kind
        (present kind f entry).1 member)
  have roots : ∀ kind f, first kind = some f →
      𝐂.rootAt (tableEnv wVars (accTable a fbase first W)) kind = f.1.root :=
    fun kind f entry => funext fun i => by
      have row := eqRow_holds (tied kind f entry
        (List.mem_append_left _ (List.mem_ofFn.mpr ⟨i, rfl⟩)))
      have place : rootCell ℓz a fbase kind i.val < fbase + firstWidth ℓz a :=
        (headCell_inside (ℓz := ℓz) (fbase := fbase) (present kind f entry).2
          (Nat.lt_of_lt_of_le i.isLt sizes.digest) 1 (by norm_num)).2
      change toZ (tableEnv wVars (accTable a fbase first W) (𝐂.root kind i)) = _
      rw [row, cell (Nat.lt_of_lt_of_le place sizes.first), toZ_ofZ]
      exact accTable_root W (present kind f entry).2 entry sizes.digest i
  have mus : ∀ kind f, first kind = some f →
      𝐂.muAt (tableEnv wVars (accTable a fbase first W)) kind = f.1.claim.μ :=
    fun kind f entry => kAt_coords _ _ _ fun b => by
      have row := eqRow_holds (tied kind f entry (List.mem_append_right _
        (List.mem_append_left _ (List.mem_ofFn.mpr ⟨b, rfl⟩))))
      have place : headCell ℓz a fbase kind 0 b < fbase + firstWidth ℓz a :=
        (headCell_inside (ℓz := ℓz) (fbase := fbase) (present kind f entry).2
          (o := 4 * 0 + b.val) (by have := b.isLt; omega) 0 (by norm_num)).2
      rw [row, cell (Nat.lt_of_lt_of_le place sizes.first),
        accTable_mu W (present kind f entry).2 entry b, ofZ_toZ]
  have xs : ∀ kind f, first kind = some f →
      𝐂.xAt (tableEnv wVars (accTable a fbase first W)) kind = f.1.claim.x :=
    fun kind f entry => funext fun j => kAt_coords _ _ _ fun b => by
      have row := eqRow_holds (tied kind f entry (List.mem_append_right _
        (List.mem_append_right _ (List.mem_flatMap.mpr
          ⟨j, List.mem_finRange j, List.mem_ofFn.mpr ⟨b, rfl⟩⟩))))
      have place : headCell ℓz a fbase kind (j.val + 1) b < fbase + firstWidth ℓz a :=
        (headCell_inside (ℓz := ℓz) (fbase := fbase) (present kind f entry).2
          (o := 4 * (j.val + 1) + b.val) (by have := b.isLt; have := j.isLt; omega) 0
          (by norm_num)).2
      rw [row, cell (Nat.lt_of_lt_of_le place sizes.first),
        accTable_x W (present kind f entry).2 entry j b, ofZ_toZ]
  have shownEq : ∀ kind, (accPublic G Ms lays words Z S hold pq Ds hq V).shown kind =
      (first kind).map fun f => (f.1.claim.α, f.1.claim.τ, f.1.claim.η) := fun kind => by
    change (V.accs kind).map _ = _
    rw [accs kind, Option.map_map]
    rfl
  refine ⟨accChecked G Ms lays words Z S hold cap pq Ds hq base 2 pbase
    (accPublic G Ms lays words Z S hold pq Ds hq V) (tableEnv wVars (accTable a fbase first W))
    (accTable a fbase first W) sizes.places opens first shownEq (fun kind f entry => ?_) positive below within
    (fun kind j live => ?_) (fun kind live => ?_) V.point V.batch,
    accPathsOpen G Ms lays words Z S hold cap pq Ds hq base 2 pbase hc hleaves
      (accPublic G Ms lays words Z S hold pq Ds hq V)
      (tableEnv wVars (accTable a fbase first W)) (accTable a fbase first W) opens V.places
      (fun kind j => congrArg (V.places kind) (Fin.ext rfl)) (fun kind j => ?_) first roots
      V.steps V.z0 V.zn V.shown V.point V.batch, fun kind acc w c entry => ?_⟩
  · rw [shownEq kind, entry]
    unfold closeInstance
    rw [roots kind f entry, mus kind f entry, xs kind f entry]
    rfl
  · have gate : (stepGate X h8 Z cap pq kind j.val).elim 1 (accTable a fbase first W) = 1 := by
      change accTable a fbase first W
        (if h : j.val < cap then 𝐂.live kind ⟨j.val, h⟩ else 𝐂.last kind) = 1
      rw [dite_eq_left j.isLt]
      exact one_of_cell (cell (inside ((below' kind).1 _))) live
    have sat := routed kind j.val (Nat.lt_succ_of_lt j.isLt) gate
    rw [hS]
    refine (congrArg (fun x => ((𝐗).cs kind).toSystem.Sat x _) (funext fun c => ?_)).mp sat
    change accTable a fbase first W
      (if h : j.val < cap then 𝐂.pub kind ⟨j.val, h⟩ c else 𝐂.lastPub kind c) = toZ _
    rw [dite_eq_left j.isLt]
    exact (toZ_ofZ _).symm.trans (congrArg toZ (cell (inside ((below' kind).2.1 j c))).symm)
  · have gate : (stepGate X h8 Z cap pq kind cap).elim 1 (accTable a fbase first W) = 1 := by
      change accTable a fbase first W
        (if h : cap < cap then 𝐂.live kind ⟨cap, h⟩ else 𝐂.last kind) = 1
      rw [dite_eq_right (lt_irrefl cap)]
      exact one_of_cell (cell (inside (below' kind).2.2.1)) live
    have sat := routed kind cap (Nat.lt_succ_self cap) gate
    rw [hS]
    refine (congrArg (fun x => ((𝐗).cs kind).toSystem.Sat x _) (funext fun c => ?_)).mp sat
    change accTable a fbase first W
      (if h : cap < cap then 𝐂.pub kind ⟨cap, h⟩ c else 𝐂.lastPub kind c) = toZ _
    rw [dite_eq_right (lt_irrefl cap)]
    exact (toZ_ofZ _).symm.trans (congrArg toZ (cell (inside ((below' kind).2.2.2.1 c))).symm)
  · have row : tableEnv wVars (accTable a fbase first W) (posCell pq pbase kind j.val) =
        Fin.ofNat Q (binEquiv ν
          (V.places kind (Fin.cast (hq kind).symm (Fin.cast (hq kind) j)))).val :=
      constRow_holds (added _ (positionRows_mem G Ms lays words Z S hold cap pq Ds hq
        a fbase pbase V kind (Fin.cast (hq kind) j)))
    have same : V.places kind (Fin.cast (hq kind).symm (Fin.cast (hq kind) j)) =
        V.places kind j := congrArg (V.places kind) (Fin.ext rfl)
    rw [same] at row
    change placeAt ν (tableEnv wVars (accTable a fbase first W) (posCell pq pbase kind j.val)) = _
    rw [row]
    exact placeAt_const small _
  · have entry' : first kind = some (acc, w, c) := entry
    obtain ⟨-, hostedKind⟩ := present kind _ entry'
    have view : V.accs kind = some ⟨acc.claim.α, acc.claim.τ, acc.claim.η⟩ := by
      rw [accs kind, entry']
      rfl
    have rowLt : kindIndex kind < 2 ^ (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a
        fbase pbase base index V).n :=
      Nat.lt_of_lt_of_le (kindIndex_lt_two kind) sizes.joint
    have addrs : ∀ j b, jointAddr X h8 Z cap pq Ds hq a fbase kind j b < 2 ^ wVars := by
      rintro ((m | m) | (_ | k)) b
      · exact Nat.lt_of_lt_of_le (vecCell_lt hostedKind (by norm_num) m b) sizes.first
      · exact Nat.lt_of_lt_of_le (vecCell_lt hostedKind (by norm_num) m b) sizes.first
      · exact Nat.lt_of_lt_of_le (headCell_inside (ℓz := ℓz) (fbase := fbase) hostedKind
          (o := 4 * 0 + b.val) (by have := b.isLt; omega) 0 (by norm_num)).2 sizes.first
      · exact inside (leafColumn_lt Z cap pq kind _ b)
    have coordinate : ∀ e : Fin 2,
        (Fq4.towerBasis (q := Q) (r := r)).coord e
          (∑ j, cellK (accTable a fbase first W) (jointAddr X h8 Z cap pq Ds hq a fbase kind j) *
            jointCoef g acc.claim.α (V.places kind) V.point V.batch j) = 0 := by
      intro e
      rw [← cubeSum_formWeight _ _ _ wVars _ addrs]
      have weight : ∀ x, formWeight ((Fq4.towerBasis (q := Q) (r := r)).coord e)
          (jointAddr X h8 Z cap pq Ds hq a fbase kind)
          (jointCoef g acc.claim.α (V.places kind) V.point V.batch) x =
          jointRow G Ms lays words Z S hold cap pq Ds hq a fbase g V e (kindIndex kind) x :=
        fun x => by
          rw [jointRow_kind]
          unfold jointWeight
          rw [view]
          rfl
      simp only [weight]
      fin_cases e
      · exact (AccRegister.linear_lane _ _ _ _ _ _ _ wVars _ (kindIndex kind)).symm.trans
          ((cleared (3 : Fin 4)).1 _ rowLt)
      · exact (AccRegister.linear_ccs _ _ _ _ _ _ _ wVars _ (kindIndex kind)).symm.trans
          ((cleared (3 : Fin 4)).2 _ rowLt)
    have zero := (Module.Basis.forall_coord_eq_zero_iff _).mp coordinate
    rw [Fintype.sum_sum_type, Fintype.sum_sum_type, Fintype.sum_sum_type] at zero
    simp only [jointAddr, jointCoef, Sum.elim_inl, Sum.elim_inr, Finset.univ_unique,
      Finset.sum_singleton, cellK_vec W hostedKind entry' (by norm_num : 0 < 2),
      cellK_vec W hostedKind entry' (by norm_num : 1 < 2), cellK_mu W hostedKind entry',
      cellK_leaf Z sizes.inputs] at zero
    exact jointAccepts_of_form zero

end ProtogaLattice.Exec.Circuit.TwoSlotStep

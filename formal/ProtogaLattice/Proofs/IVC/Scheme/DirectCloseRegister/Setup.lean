import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.Decode
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.CloseLaneFit
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedClaimComplete
import ProtogaLattice.Foundations.Field.Fq4.Tower

/-!
# The register of the direct close for a run with no hash accumulator: the setup

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 11. A setup
`VariantR.DirectCloseCoin` of the game with drawn positions, for the variant `rVariant` and
challenges in `F_{q^2}`, whose first message holds the statement alone. It is the register of a
run before its first refresh: no kind has a hash accumulator, so there is no first table, no
path and no joint claim, and the closing lane has no opening.

**The messages.** The first message is the step count, `z_0` and `z_n`. The main message is
both slots' depths, sent in the clear, and the packed table of `2^wVars` cells of `ℤ_q`.

**The batch** (`Register.batch`), a function of the verifier's view:

* members `0` and `1`: each kind's shared step lane (`stepRead`). The light kind has `cap + 1`
  slots. The refresh kind has `cap + 1` slots in the register of both kinds and none in the
  register of the light kind alone;
* member `2`: the closing lane's rows at the public inputs that the view fixes
  (`registerPublic`), column `c` at the cell `c`. In the register of the light kind alone the
  lane has `cap + 1` rows more (`lightOnlyRows`): the kind that ran last is the light kind, and
  no place of the refresh kind holds a step. So no step of the refresh kind is left unchecked;
* the clear check `RegisterClear` of the view: the step count is positive and below `q`, and
  both depths are within the scheme's cap. These are the checks of the clear final verifier
  that belong to no lane. A view that fails them has a batch that no table clears.

**What is decoded.** `registerBody` at the closing lane's columns of the table.

* `registerStride`, `registerCount`, `zeroRow`, `lightOnlyRows`: the two registers.
* `RegisterSizes`: what the layout needs of the sizes.
* `registerPublic`, `RegisterClear`, `registerLane`, `registerBatch`, `registerWeights`: the
  batch of a view.
* `registerLane_env`, `registerLane_cells`: an input column of the closing lane is its cell,
  and a cleared lane has `CloseCellsOpen` and its added rows.
* `register_binds`: **binding.** A table that clears the batch of a view with no accumulator
  decodes to a main table with `LaneChecked`.
* `tableEnv`, `registerBundle_exists`: the lane's columns in a table, and each kind's bundled
  sum with its true rounds.
* `registerNamed`: the named values that the message holds: those of the lanes with slots.
* `registerSetup`: **the setup**, on every permutation: it has no opening to bind.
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

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)
  (cap : ℕ) (Ds : CircuitKind → SpotDecider (ZMod Q) 4)

local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐁" => stepShape X h8
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words
local notation "𝐂" => closeCells (stepShape X h8) Z.acc cap Z.accHeight 0 0
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight 0
local notation "𝐄" => Fq2 Q r

/-! ## The batch of a view -/

/-- The stride of the step slots: `2` in the register of both kinds and `1` in the register of
the light kind alone. -/
def registerStride (both : Bool) : ℕ :=
  if both then 2 else 1

/-- **The slots of a kind's shared step lane**: `cap + 1` for the light kind, and for the
refresh kind `cap + 1` in the register of both kinds and none otherwise. -/
def registerCount (cap : ℕ) (both : Bool) : CircuitKind → ℕ
  | .light => cap + 1
  | .refresh => if both then cap + 1 else 0

/-- The row that holds exactly when column `c` is `0`. -/
def zeroRow (c : ℕ) : Row Q :=
  ⟨Lin.var c, Lin.ofConst 1, Lin.ofConst 0, Lin.ofConst 0⟩

open Fin.CommRing in
theorem zeroRow_holds {c : ℕ} {env : Env Q} (holds : (zeroRow c).Holds env) : env c = 0 := by
  have row : env c * 1 + 0 ^ 7 = 0 := by
    simpa only [Row.Holds, zeroRow, Lin.eval_var, Lin.eval_ofConst] using holds
  linear_combination row

variable (X h8) in
/-- **The rows of the register of the light kind alone**: the bit of the kind that ran last is
`0`, and the bit of every place of the refresh kind is `0`. -/
def lightOnlyRows : List (Row Q) :=
  zeroRow 𝐁.w :: List.ofFn fun j : Fin cap => zeroRow (𝐂.live .refresh j)

/-- **The closing lane's public inputs that a view fixes**: the statement, the depths that the
prover sent in the clear, and `α`, `τ`, `η` of each accumulator that the view has. The lane of
this register has no opening, so there is no position. -/
def registerPublic (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) :
    ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν 0 :=
  ⟨V.steps, V.z0, V.zn, V.shown, fun kind => (V.accs kind).map fun a => (a.α, a.τ, a.η),
    fun _ k => k.elim0⟩

/-- **The clear check of a view**: a positive step count below `q` and both depths within the
scheme's cap. -/
def RegisterClear (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) : Prop :=
  0 < V.steps ∧ V.steps < Q ∧ ∀ slot, V.shown.get slot ≤ (𝐗).cap

noncomputable instance (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) :
    Decidable (RegisterClear G Ms lays words Z S hold Ds V) :=
  Classical.dec _

variable (hT : 0 < Z.acc.arity) (hT2 : 2 * Z.acc.arity ≤ Q) (both : Bool)

/-- **The closing lane of a view**, column `c` at the cell `c` of the packed table, with the
rows `lightOnlyRows` in the register of the light kind alone. -/
def registerLane (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) : RowLane Q :=
  ⟨closeRows (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key
      (registerPublic G Ms lays words Z S hold Ds V) ++
    if both then [] else lightOnlyRows X h8 Z cap, id⟩

/-- **The batch of a view**: the kinds' shared step lanes, the closing lane, and the clear
check. -/
noncomputable def registerBatch (base index : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) :
    DirectBatch 𝐄 3 4 :=
  Register.batch (fun kind => (𝐗).cs kind) (registerCount cap both)
    (stepRead X h8 Z cap 0 base (registerStride both))
    (registerLane G Ms lays words Z S hold cap Ds hT hT2 both V) index
    (RegisterClear G Ms lays words Z S hold Ds V)

/-- **The weights of the batch of a view.** -/
noncomputable def registerWeights (base : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) :
    Fin 3 → Fin 4 → ℕ → ℕ → 𝐄 :=
  Register.weights (fun kind => (𝐗).cs kind) (registerCount cap both)
    (stepRead X h8 Z cap 0 base (registerStride both))
    (registerLane G Ms lays words Z S hold cap Ds hT hT2 both V)

/-- **What the layout needs of the sizes**, for a table of `2^wVars` cells with the step slots
from `base` and `index` index variables.

* `inputs`: the closing lane's input columns are cells of the table.
* `blocks`: the `cap + 1` slots of each kind that has slots are cells of the table.
* `slots`: the `cap + 1` slots are rows of the batch.
* `rows`: the closing lane's rows, and the `cap + 1` rows of the register of the light kind
  alone, are rows of the batch, at every public input.
* `places`, `depth`: the lane's places are within the scheme's cap, which is below `q`. -/
structure RegisterSizes (wVars base index : ℕ) : Prop where
  inputs : 𝐖 ≤ 2 ^ wVars
  blocks : base + registerStride both * (cap + 1) * 2 ^ ℓz ≤ 2 ^ wVars
  slots : (cap + 1) * 2 ^ (ℓ₀ + ℓ₁) ≤ 2 ^ (ℓ₀ + ℓ₁ + index)
  rows : ∀ P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν 0,
    (closeRows (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key P).length +
      (cap + 1) ≤ 2 ^ (ℓ₀ + ℓ₁ + index)
  places : cap ≤ (𝐗).cap
  depth : (𝐗).cap < Q

variable {cap}

/-- A slot's block is inside a table that holds `count` slots of each stride from `base`. -/
theorem slotBlock_lt {base stride count wVars : ℕ} (positive : 0 < stride)
    (inside : base + stride * count * 2 ^ ℓz ≤ 2 ^ wVars) (kind : CircuitKind) {s : ℕ}
    (real : s < count) (c : Fin (2 ^ ℓz)) : slotBlock ℓz base stride kind s c < 2 ^ wVars := by
  have place : (stride * s + match kind with
      | .light => 0
      | .refresh => stride - 1) < stride * count := by
    have next : stride * s + stride ≤ stride * count := by
      rw [← Nat.mul_succ]
      exact Nat.mul_le_mul_left _ real
    cases kind <;> simp only <;> omega
  exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left (index_lt place c.isLt) base) inside

variable {Ds} {hT hT2} {both}

/-- **An input column of the closing lane is its cell.** -/
theorem registerLane_env {wVars : ℕ} (inputs : 𝐖 ≤ 2 ^ wVars)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (W : ℕ → ZMod Q) {c : ℕ} (input : c < 𝐖) :
    (registerLane G Ms lays words Z S hold cap Ds hT hT2 both V).env wVars W c = ofZ (W c) :=
  ite_eq_left (Nat.lt_of_lt_of_le input inputs)

/-- A cell whose column holds `1` holds `1`. -/
theorem one_of_cell {a : Fin Q} {x : ZMod Q} (cell : a = ofZ x) (one : a = 1) : x = 1 :=
  (toZ_ofZ x).symm.trans ((congrArg toZ (cell.symm.trans one)).trans toZ_one)

/-- **A cleared closing lane has its checks and its added rows.** When the residuals of the
member `2` vanish on a table of cells of `ℤ_q`, at a view with the clear check, the closing
lane's checks hold of the values in the table's cells (`CloseCellsOpen`), and in the register
of the light kind alone every row of `lightOnlyRows` holds. -/
theorem registerLane_cells {wVars base index : ℕ}
    (sizes : RegisterSizes G Ms lays words Z S hold cap hT hT2 both wVars base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (clear : RegisterClear G Ms lays words Z S hold Ds V) (W : ℕ → ZMod Q)
    (cleared :
      ∀ i < 2 ^ (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).n,
        (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).residual
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).ccs
            (2 : Fin 3))
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).columns wVars
            (fun x => algebraMap (ZMod Q) 𝐄 (W x))
            (registerWeights G Ms lays words Z S hold cap Ds hT hT2 both base V)) i = 0) :
    CloseCellsOpen G Ms lays words Z S hold cap 0 (registerPublic G Ms lays words Z S hold Ds V)
        ((registerLane G Ms lays words Z S hold cap Ds hT hT2 both V).env wVars W) ∧
      (both = false → RowsHold
        ((registerLane G Ms lays words Z S hold cap Ds hT hT2 both V).env wVars W)
        (lightOnlyRows X h8 Z cap)) := by
  have fits : (registerLane G Ms lays words Z S hold cap Ds hT hT2 both V).rows.length ≤
      2 ^ (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).n := by
    refine Nat.le_trans ?_ (sizes.rows (registerPublic G Ms lays words Z S hold Ds V))
    change List.length (_ ++ _) ≤ _
    rw [List.length_append]
    refine Nat.add_le_add_left ?_ _
    cases both
    · exact Nat.le_of_eq (by simp [lightOnlyRows])
    · exact Nat.zero_le _
  have rowsHold : RowsHold ((registerLane G Ms lays words Z S hold cap Ds hT hT2 both V).env wVars W)
      (registerLane G Ms lays words Z S hold cap Ds hT hT2 both V).rows :=
    ((registerLane G Ms lays words Z S hold cap Ds hT hT2 both V).member_cleared_iff
      (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V)
      (registerWeights G Ms lays words Z S hold cap Ds hT hT2 both base V) (2 : Fin 3) id
      (Register.rows_ccs _ _ _ _ _ _) (Register.rows_known _ _ _ _ _ _)
      (Register.rows_weights _ _ _ _ _ _) fits wVars W).mp cleared
  refine ⟨(closeRegisterOpens_iff G Ms lays words Z S hold cap 0 hX hc hQ hleaves _ clear.2.1
    (fun slot => Nat.lt_of_le_of_lt (clear.2.2 slot) sizes.depth) _).mp
      (closeRows_sound 𝐁 𝐓 Z.acc hT hT2 hX hν hQ hleaves (𝐑).scheme.key _
        fun row member => rowsHold row (List.mem_append_left _ member)), fun single row member => ?_⟩
  subst single
  exact rowsHold row (List.mem_append_right _ member)

/-- **Binding.** A table of cells of `ℤ_q` that clears the batch of a view with no accumulator
decodes to a main table with `LaneChecked`, at the view's statement: the clear check gives the
step count and the depths, the closing lane gives `CloseCellsOpen` (`registerLane_cells`), and
each kind's shared step lane gives the system of every slot whose gate holds `1`
(`SharedLane.sat_routed`). In the register of the light kind alone the lane's added rows say
that no slot of the refresh kind has its gate at `1`. -/
theorem register_binds {wVars base index : ℕ}
    (sizes : RegisterSizes G Ms lays words Z S hold cap hT hT2 both wVars base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (absent : ∀ kind, V.accs kind = none)
    (W : ℕ → ZMod Q)
    (cleared : ∀ j,
      (∀ i < 2 ^ (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).n,
        (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).residual
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).lane j)
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).columns wVars
            (fun x => algebraMap (ZMod Q) 𝐄 (W x))
            (registerWeights G Ms lays words Z S hold cap Ds hT hT2 both base V)) i = 0) ∧
      ∀ i < 2 ^ (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).n,
        (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).residual
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).ccs j)
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).columns wVars
            (fun x => algebraMap (ZMod Q) 𝐄 (W x))
            (registerWeights G Ms lays words Z S hold cap Ds hT hT2 both base V)) i = 0)
    (paths : ∀ kind, Fin (Ds kind).queries →
      List (Step ((𝐑).steps kind).acc.Digest ((𝐑).steps kind).acc.arity))
    (symbols : ∀ kind, Fin (Ds kind).queries → Fq4 Q r) (batch : 𝐄) :
    LaneChecked (⟨⟨V.steps, V.z0, V.zn, fun _ => none⟩, V.point,
      registerBody G Ms lays words Z S hold cap 0 Ds base (registerStride both) V.shown
        ((registerLane G Ms lays words Z S hold cap Ds hT hT2 both V).env wVars W) W paths
        symbols,
      batch⟩ : (𝐑).CloseTranscript Ds 𝐄) := by
  have clear : RegisterClear G Ms lays words Z S hold Ds V :=
    Register.clear_of_cleared _ _ _ _ _ _ _ (cleared (2 : Fin 3)).1
  obtain ⟨opens, added⟩ := registerLane_cells G Ms lays words Z S hold sizes hX hc hν hQ hleaves
    V clear W (cleared (2 : Fin 3)).2
  obtain ⟨positive, below, within⟩ := clear
  have cell := fun {c : ℕ} (input : c < 𝐖) =>
    registerLane_env G Ms lays words Z S hold (hT := hT) (hT2 := hT2) (both := both)
      sizes.inputs V W input
  have below' := fun kind =>
    closeCells_below (cap := cap) (h := Z.accHeight) (tq := 0) 𝐁 Z.acc kind
  have inside : ∀ {c : ℕ}, c < 𝐖 → c < 2 ^ wVars := fun input =>
    Nat.lt_of_lt_of_le input sizes.inputs
  have stride : 0 < registerStride both := by cases both <;> decide
  have routed : ∀ kind, registerCount cap both kind = cap + 1 → ∀ s < cap + 1,
      (stepGate X h8 Z cap 0 kind s).elim 1 W = 1 →
      ((𝐗).cs kind).toSystem.Sat (fun a => W (stepCell X h8 Z cap 0 kind s a))
        (slotWit W (stepRead X h8 Z cap 0 base (registerStride both) kind) s) :=
    fun kind full s real =>
    sat_routed (C := (𝐗).cs kind)
      (Register.hosts (fun kind => (𝐗).cs kind) (registerCount cap both)
        (stepRead X h8 Z cap 0 base (registerStride both))
        (registerLane G Ms lays words Z S hold cap Ds hT hT2 both V) index
        (RegisterClear G Ms lays words Z S hold Ds V) kind) h8
      (fun s _ x held => by
        obtain rfl := Option.some.inj held
        split_ifs
        · exact inside ((below' kind).1 _)
        · exact inside (below' kind).2.2.1)
      (fun s real c => slotBlock_lt stride sizes.blocks kind (full ▸ real) c)
      (fun s _ a => by
        unfold stepCell
        split_ifs
        · exact inside ((below' kind).2.1 _ _)
        · exact inside ((below' kind).2.2.2.1 _)) W (full ▸ sizes.slots)
      (cleared (Register.member kind)).2 s (full ▸ real)
  refine registerChecked G Ms lays words Z S hold cap 0 Ds base (registerStride both)
    (registerPublic G Ms lays words Z S hold Ds V) _ W sizes.places opens
    (fun kind => by
      change (V.accs kind).map _ = none
      rw [absent]
      rfl) positive below within (fun kind j live => ?_) (fun kind live => ?_) paths symbols
    V.point batch
  · have counted : registerCount cap both kind = cap + 1 := by
      cases kind
      · rfl
      · cases both
        · have zero := zeroRow_holds
            (added rfl _ (List.mem_cons_of_mem _ (List.mem_ofFn.mpr ⟨j, rfl⟩)))
          exact absurd (live.symm.trans zero) one_ne_zero_Q
        · rfl
    have gate : (stepGate X h8 Z cap 0 kind j.val).elim 1 W = 1 := by
      change W (if h : j.val < cap then 𝐂.live kind ⟨j.val, h⟩ else 𝐂.last kind) = 1
      rw [dite_eq_left j.isLt]
      exact one_of_cell (cell ((below' kind).1 _)) live
    have sat := routed kind counted j.val (Nat.lt_succ_of_lt j.isLt) gate
    rw [hS]
    refine (congrArg (fun x => ((𝐗).cs kind).toSystem.Sat x _) (funext fun a => ?_)).mp sat
    change W (if h : j.val < cap then 𝐂.pub kind ⟨j.val, h⟩ a else 𝐂.lastPub kind a) = toZ _
    rw [dite_eq_left j.isLt]
    exact (toZ_ofZ _).symm.trans (congrArg toZ (cell ((below' kind).2.1 j a)).symm)
  · have counted : registerCount cap both kind = cap + 1 := by
      cases kind
      · rfl
      · cases both
        · have previous := zeroRow_holds (added rfl _ List.mem_cons_self)
          have bits := closeLast_bits Z cap 0 opens.1.2.2.1 opens.2.2.1 .refresh
          rw [previous, kindOf_zero, ite_eq_right (by simp)] at bits
          exact absurd (live.symm.trans bits) one_ne_zero_Q
        · rfl
    have gate : (stepGate X h8 Z cap 0 kind cap).elim 1 W = 1 := by
      change W (if h : cap < cap then 𝐂.live kind ⟨cap, h⟩ else 𝐂.last kind) = 1
      rw [dite_eq_right (lt_irrefl cap)]
      exact one_of_cell (cell (below' kind).2.2.1) live
    have sat := routed kind counted cap (Nat.lt_succ_self cap) gate
    rw [hS]
    refine (congrArg (fun x => ((𝐗).cs kind).toSystem.Sat x _) (funext fun a => ?_)).mp sat
    change W (if h : cap < cap then 𝐂.pub kind ⟨cap, h⟩ a else 𝐂.lastPub kind a) = toZ _
    rw [dite_eq_right (lt_irrefl cap)]
    exact (toZ_ofZ _).symm.trans (congrArg toZ (cell ((below' kind).2.2.2.1 a)).symm)

/-! ## The setup -/

/-- **The lane's columns in a table of `2^wVars` cells**: column `c` is the cell `c`. -/
def tableEnv (wVars : ℕ) (W : ℕ → ZMod Q) : Env Q :=
  fun c => if c < 2 ^ wVars then ofZ (W c) else 0

/-- **Each kind's bundled sum has true rounds of degree 8**, and for a transcript with the
kind's accumulator it starts at the bundled sum on the accumulator's message. -/
theorem registerBundle_exists (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (T : (𝐑).CloseTranscript Ds 𝐄)
    (kind : CircuitKind) :
    ∃ (truth : List (Fq4 Q r) → Fq4 Q r) (round : List (Fq4 Q r) → Polynomial (Fq4 Q r)),
      RoundTruth 8 (ℓ₀ + ℓ₁) truth round ∧
      ∀ a w c, T.opening.first kind = some (a, w, c) →
        truth [] = ((𝐑).steps kind).step.system.bundle a.claim.τ a.claim.x w := by
  rcases held : T.opening.first kind with _ | ⟨a, w, c⟩
  · exact ⟨_, _, RoundTruth.zero 8 _, fun _ _ _ h => by cases h⟩
  · obtain ⟨truth, round, rounds, start, -⟩ :=
      ((𝐗).cs kind).bundle_roundTruth (K := Fq4 Q r) a.claim.τ a.claim.x w
    refine ⟨truth, round, rounds.mono (Nat.succ_le_succ (long kind)), fun a' w' c' h => ?_⟩
    obtain ⟨rfl, rfl, rfl⟩ : a = a' ∧ w = w' ∧ c = c' := by
      simpa using Option.some.inj h
    rw [start]
    exact congrArg (fun system => system.bundle a.claim.τ a.claim.x w) (hS kind).symm

/-- The lanes whose named values the message holds: all three, or the light kind's and the
closing lane's in the register of the light kind alone. -/
def registerSent : Bool → ℕ
  | true => 3
  | false => 2

/-- **The named values that a message holds.** In the register of the light kind alone the
refresh kind's lane has no slot, its columns are zero, and its values are not sent. -/
def registerNamed : (both : Bool) → (Fin (registerSent both) → Fin 4 → 𝐄) → Fin 3 → Fin 4 → 𝐄
  | true, msg => msg
  | false, msg => fun c e => ![msg (0 : Fin 2) e, 0, msg (1 : Fin 2) e] c

variable [DecidableEq (Fq4 Q r)]

/-- **The setup of the game with drawn positions for a run with no hash accumulator**, on any
permutation `O`. The first message is the statement and the main message is both depths and
the packed table. The batch of a view is `registerBatch`. A round's message is the quotient by
the round's equality factor, 7 elements, and every named value is a lane's column at the
sum-check's point. The setup has no first table, so `bundle_end` and the conclusions of
`binds` on the paths and on the joint claim have nothing to say, and `binds` is
`register_binds`. -/
noncomputable def registerSetup {rt wVars base index : ℕ}
    (sizes : RegisterSizes G Ms lays words Z S hold cap hT hT2 both wVars base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (coords : ℕ)
    (coord : Fin coords → Fq4 Q r →ₗ[𝐄] 𝐄)
    (faithful : ∀ x : Fq4 Q r, (∀ i, coord i x = 0) → x = 0) (two : (2 : 𝐄) ≠ 0)
    (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4) :
    (𝐑).DirectCloseCoin Ds (Slots ℕ) O 𝐄 where
  First := ℕ × (𝐑).types.State × (𝐑).types.State
  Main := Slots ℕ × (ℕ → ZMod Q)
  opening f := ⟨f.1, f.2.1, f.2.2, fun _ => none⟩
  word _ _ _ := 0
  body _ m := registerBody G Ms lays words Z S hold cap 0 Ds base (registerStride both) m.1
    (tableEnv wVars m.2) m.2 (fun _ _ => []) fun _ _ => 0
  shown _ m := m.1
  table _ m x := algebraMap (ZMod Q) 𝐄 (m.2 x)
  generator := g
  evaluates := evaluates
  coords := coords
  coord := coord
  coord_faithful := faithful
  two := two
  degree := 8
  positive := by norm_num
  bundleTruth T kind := (registerBundle_exists G Ms lays words Z S hold hS long T kind).choose
  bundleRound T kind :=
    (registerBundle_exists G Ms lays words Z S hold hS long T kind).choose_spec.choose
  bundle_rounds T kind :=
    (registerBundle_exists G Ms lays words Z S hold hS long T kind).choose_spec.choose_spec.1
  bundle_start T kind :=
    (registerBundle_exists G Ms lays words Z S hold hS long T kind).choose_spec.choose_spec.2
  wVars := wVars
  lanes := 3
  values := 4
  batch := registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index
  weights := registerWeights G Ms lays words Z S hold cap Ds hT hT2 both base
  codec _ α := RoundCodec.quotient (fun i => (List.ofFn α).getD i 0) 7
  degrees _ := Register.degree _ _ _ _ _ _ long
  fits _ := le_rfl
  rounds _ := Nat.le_add_right _ _
  forms V point c e x :=
    mle point fun i => registerWeights G Ms lays words Z S hold cap Ds hT hT2 both base V c e i x
  forms_lanes _ _ _ _ _ := rfl
  Named := Fin (registerSent both) → Fin 4 → 𝐄
  named_nonempty := ⟨0⟩
  named _ msg := registerNamed both msg
  bundleEnd _ _ _ _ := 0
  bundle_end _ _ _ _ _ _ _ _ present := by cases present
  binds pl f point m batch' rows _ := by
    refine ⟨register_binds G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS
      (CompactView.at pl ⟨f.1, f.2.1, f.2.2, fun _ => none⟩ m.1 point batch') (fun _ => rfl)
      m.2 rows _ _ batch', ?_, ?_⟩ <;>
    · intro kind a w c h
      cases h

end ProtogaLattice.Exec.Circuit.TwoSlotStep

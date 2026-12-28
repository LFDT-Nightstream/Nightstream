import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccLane
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenLane
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.PointTable

/-!
# The batch of a register that keeps each accumulator's points committed

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 11. The batch
of `accBatch` reads each accumulator's `α` and `τ` from the verifier's view: they are constants
of the closing lane's rows, and `α` is in the weights of the member of linear claims. Here no
row and no weight reads them:

* the closing lane is the lane with the points on columns (`hiddenRows`), and those columns
  are the cells of the packed table that hold the first message's points (`pointTable`);
* the member of linear claims has the check on the two tables without its evaluation claim at
  `α` (`hiddenCoef`), which a sum of the register's sum-check carries.

* `CompactView.hide`: **what the verifier reads**: the view without the points.
* `lane_binds`: a table with the closing lane's checks at an accumulator's true points, the
  added rows and the cleared step lanes has `LaneChecked` and the paths, for any rows of the
  closing lane and any weights of the linear claims.
* `hiddenForms`, `hiddenCoef`, `jointAccepts_of_hidden`: **the check on the two tables without
  the evaluation claim**, which with the evaluation claim is the check.
* `hiddenLane`, `hiddenJoint`, `hiddenBatch`, `hiddenWeights`, `HiddenSizes`: **the batch.**
* `hiddenLane_cells`, `revealed_shown`: the cleared lane has its checks at the points that the
  cells hold, and they are the first message's.
* `hidden_binds`: **binding**: a table that clears the batch at the view without the points
  has `LaneChecked`, the paths, and the check on each accumulator's two tables once its
  evaluation claim holds.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {Shown E : Type}

/-- **The view without the points**: each accumulator's `α` and `τ` are replaced by zeros, and
its `η` is kept. -/
def CompactView.hide (V : R.CompactView Ds Shown E) : R.CompactView Ds Shown E :=
  { V with accs := fun kind => (V.accs kind).map fun shown => ⟨fun _ => 0, fun _ => 0, shown.η⟩ }

omit [NeZero q] in
theorem CompactView.hide_isSome (V : R.CompactView Ds Shown E) (kind : CircuitKind) :
    (V.hide.accs kind).isSome = (V.accs kind).isSome :=
  Option.isSome_map ..

omit [NeZero q] in
/-- **Two views with the same statement, depths, positions, challenges and `η`s are the same
view without the points.** -/
theorem CompactView.hide_eq {V V' : R.CompactView Ds Shown E} (steps : V.steps = V'.steps)
    (z0 : V.z0 = V'.z0) (zn : V.zn = V'.zn) (shown : V.shown = V'.shown)
    (places : V.places = V'.places) (point : V.point = V'.point) (batch : V.batch = V'.batch)
    (etas : ∀ kind, (V.accs kind).map (·.η) = (V'.accs kind).map (·.η)) : V.hide = V'.hide := by
  obtain ⟨_, _, _, accs, _, _, _, _⟩ := V
  obtain ⟨_, _, _, accs', _, _, _, _⟩ := V'
  simp only at steps z0 zn shown places point batch etas
  subst steps z0 zn shown places point batch
  unfold CompactView.hide
  simp only [CompactView.mk.injEq, true_and, and_true]
  funext kind
  have eta := etas kind
  revert eta
  rcases accs kind with _ | a <;> rcases accs' kind with _ | a' <;> intro eta
  · rfl
  · simp at eta
  · simp at eta
  · simp only [Option.map_some, Option.some.injEq] at eta ⊢
    rw [eta]

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Math
open ProtogaLattice.Protocols.HashAccumulation
open ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.RoK ProtogaLattice.RoK.Code
open ProtogaLattice.RoK.HashTree ProtogaLattice.Compression ProtogaLattice.Compression.Lib
open ProtogaLattice.Compression.Game
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

/-! ## The check on the two tables without the evaluation claim -/

section Joint

variable {K E : Type} [Field K] [Field E] [Algebra E K] {κ ν t : ℕ}

/-- **The forms of the check without the evaluation claim**: the opening of `w` at `ρ`, the
zero form in place of the evaluation at `α`, and the symbols. -/
def hiddenForms (g : K) (pos : Fin t → Fin ν → Bool) (ρ : Fin κ → K) :
    Fin (t + 1 + 1) → Fin (2 ^ κ) → K :=
  Fin.cons (fun m => powerWeight g ρ m)
    (Fin.cons (fun _ => 0) fun i m => (g ^ (binEquiv ν (pos i) : ℕ)) ^ (m : ℕ))

/-- **The coefficient of each term without the evaluation claim**: `jointCoef` with the zero
form in place of the evaluation at `α` and no term in `µ`. -/
noncomputable def hiddenCoef (g : K) (pos : Fin t → Fin ν → Bool) (ρ : Fin κ → E) (γ : E) :
    JointIndex κ t → K :=
  Sum.elim
    (Sum.elim (fun m => batchWeights (algebraMap E K γ) (hiddenForms g pos (embedPoint ρ)) m)
      fun m => -eqVal (cube ((binEquiv κ).symm m)) (embedPoint ρ))
    (Sum.elim (fun _ => 0) fun k => -algebraMap E K γ ^ (k.val + 1 + 1))

/-- **The form without the evaluation claim and the evaluation claim are the check.** -/
theorem jointAccepts_of_hidden {g : K} {w c : Fin (2 ^ κ) → K} {α : Fin ν → K} {μ : K}
    {pos : Fin t → Fin ν → Bool} {s : Fin t → K} {ρ : Fin κ → E} {γ : E}
    (zero : (∑ m, c m * batchWeights (algebraMap E K γ) (hiddenForms g pos (embedPoint ρ)) m +
        ∑ m, w m * -eqVal (cube ((binEquiv κ).symm m)) (embedPoint ρ)) +
      (μ * 0 + ∑ k : Fin t, s k * -algebraMap E K γ ^ (k.val + 1 + 1)) = 0)
    (evaluation : ∑ m, c m * powerWeight g α m = μ) :
    jointAccepts g w c α μ pos s ρ γ := by
  refine jointAccepts_of_form ?_
  have forms : ∀ m, batchWeights (algebraMap E K γ) (jointForms g α pos (embedPoint ρ)) m =
      batchWeights (algebraMap E K γ) (hiddenForms g pos (embedPoint ρ)) m +
        algebraMap E K γ * powerWeight g α m := fun m => by
    unfold batchWeights
    rw [Fin.sum_univ_succ, Fin.sum_univ_succ,
      Fin.sum_univ_succ (f := fun i => algebraMap E K γ ^ (i : ℕ) * hiddenForms g pos _ i m),
      Fin.sum_univ_succ (f := fun i : Fin (t + 1) =>
        algebraMap E K γ ^ (i.succ : ℕ) * hiddenForms g pos _ i.succ m)]
    simp only [jointForms, hiddenForms, Fin.cons_zero, Fin.cons_succ, Fin.val_zero, Fin.val_succ]
    ring
  have claim : ∑ m, c m * (algebraMap E K γ * powerWeight g α m) = algebraMap E K γ * μ := by
    rw [← evaluation, Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by ring
  simp only [forms, mul_add, Finset.sum_add_distrib]
  rw [claim]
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

variable {cap pq Ds hq} in
/-- **Binding for any rows of the closing lane and any weights of the linear claims.** A table
of cells of `ℤ_q`, the first table's cells from `fbase`, has the closing lane's checks
(`CloseCellsOpen`) at public inputs whose accumulators are the first table's, the rows that a
view adds (`accRows`), and each kind's shared step lane cleared. Then the first table and the
main table that the cells decode to have `LaneChecked`, and each accumulator's paths are bound
(`AccPathsBound`). -/
theorem lane_binds [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (inputs : 𝐖 ≤ 2 ^ wVars) (firstIn : fbase + firstWidth ℓz a ≤ 2 ^ wVars)
    (blocks : base + 2 * (cap + 1) * 2 ^ ℓz ≤ 2 ^ wVars)
    (slots : (cap + 1) * 2 ^ (ℓ₀ + ℓ₁) ≤ 2 ^ (ℓ₀ + ℓ₁ + index))
    (places : cap ≤ (𝐗).cap) (digest : Z.acc.digest ≤ 64) (hc : TowerCoords Z)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem) (L : RowLane Q) (J : Fin 4 → ℕ → ℕ → 𝐄)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz))
    (present : ∀ kind, (first kind).isSome → (V.accs kind).isSome ∧ kindIndex kind < a)
    (shown : CircuitKind →
      Option ((Fin ν → Fq4 Q r) × (Fin (ℓ₀ + ℓ₁) → Fq4 Q r) × Fq4 Q r))
    (shownEq : ∀ kind, shown kind =
      (first kind).map fun f => (f.1.claim.α, f.1.claim.τ, f.1.claim.η))
    (W : ℕ → ZMod Q) (clear : RegisterClear G Ms lays words Z S hold Ds V)
    (opens : CloseCellsOpen G Ms lays words Z S hold cap pq
      (⟨V.steps, V.z0, V.zn, V.shown, shown,
        fun kind k => V.places kind (Fin.cast (hq kind).symm k)⟩ :
          ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq)
      (tableEnv wVars (accTable a fbase first W)))
    (added : RowsHold (tableEnv wVars (accTable a fbase first W))
      (accRows G Ms lays words Z S hold cap pq Ds hq a fbase pbase V))
    (steps : ∀ kind, ∀ i < 2 ^ (AccRegister.batch (E := 𝐄) (fun kind => (𝐗).cs kind)
          (fun _ => cap + 1) (stepRead X h8 Z cap pq base 2) L index
          (RegisterClear G Ms lays words Z S hold Ds V)).n,
        (AccRegister.batch (E := 𝐄) (fun kind => (𝐗).cs kind) (fun _ => cap + 1)
            (stepRead X h8 Z cap pq base 2) L index
            (RegisterClear G Ms lays words Z S hold Ds V)).residual
          ((AccRegister.batch (E := 𝐄) (fun kind => (𝐗).cs kind) (fun _ => cap + 1)
            (stepRead X h8 Z cap pq base 2) L index
            (RegisterClear G Ms lays words Z S hold Ds V)).ccs (AccRegister.member kind))
          ((AccRegister.batch (E := 𝐄) (fun kind => (𝐗).cs kind) (fun _ => cap + 1)
            (stepRead X h8 Z cap pq base 2) L index
            (RegisterClear G Ms lays words Z S hold Ds V)).columns wVars
            (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x))
            (AccRegister.weights (fun kind => (𝐗).cs kind) (fun _ => cap + 1)
              (stepRead X h8 Z cap pq base 2) L J)) i = 0) :
    LaneChecked (⟨⟨V.steps, V.z0, V.zn, first⟩, V.point,
        accBody G Ms lays words Z S hold cap pq Ds hq base 2 pbase V.shown
          (tableEnv wVars (accTable a fbase first W)) (accTable a fbase first W),
        V.batch⟩ : (𝐑).CloseTranscript Ds 𝐄) ∧
      AccPathsBound G Ms lays words Z S hold Ds V.places (⟨⟨V.steps, V.z0, V.zn, first⟩, V.point,
        accBody G Ms lays words Z S hold cap pq Ds hq base 2 pbase V.shown
          (tableEnv wVars (accTable a fbase first W)) (accTable a fbase first W),
        V.batch⟩ : (𝐑).CloseTranscript Ds 𝐄) := by
  obtain ⟨positive, below, within⟩ := clear
  have cell : ∀ {c : ℕ}, c < 2 ^ wVars →
      tableEnv wVars (accTable a fbase first W) c = ofZ (accTable a fbase first W c) :=
    fun inside => ite_eq_left inside
  have below' := fun kind =>
    closeCells_below (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc kind
  have inside : ∀ {c : ℕ}, c < 𝐖 → c < 2 ^ wVars := fun input =>
    Nat.lt_of_lt_of_le input inputs
  have small : 2 ^ ν < Q := Nat.lt_of_le_of_lt hleaves hQ
  have routed : ∀ kind, ∀ s < cap + 1,
      (stepGate X h8 Z cap pq kind s).elim 1 (accTable a fbase first W) = 1 →
      ((𝐗).cs kind).toSystem.Sat
        (fun c => accTable a fbase first W (stepCell X h8 Z cap pq kind s c))
        (slotWit (accTable a fbase first W) (stepRead X h8 Z cap pq base 2 kind) s) :=
    fun kind s real =>
    sat_routed (C := (𝐗).cs kind)
      (AccRegister.hosts (fun kind => (𝐗).cs kind) (fun _ => cap + 1)
        (stepRead X h8 Z cap pq base 2) L J index
        (RegisterClear G Ms lays words Z S hold Ds V) kind) h8
      (fun s _ x held => by
        obtain rfl := Option.some.inj held
        split_ifs
        · exact inside ((below' kind).1 _)
        · exact inside (below' kind).2.2.1)
      (fun s real c => slotBlock_lt (by norm_num) blocks kind real c)
      (fun s _ c => by
        unfold stepCell
        split_ifs
        · exact inside ((below' kind).2.1 _ _)
        · exact inside ((below' kind).2.2.2.1 _)) (accTable a fbase first W) slots
      (steps kind) s real
  have present' : ∀ kind f, first kind = some f → (V.accs kind).isSome ∧ kindIndex kind < a :=
    fun kind f entry => present kind (by rw [entry]; rfl)
  have tied : ∀ kind f, first kind = some f → ∀ {row : Row Q},
      row ∈ tieRows X h8 Z cap pq a fbase kind →
        row.Holds (tableEnv wVars (accTable a fbase first W)) :=
    fun kind f entry row member =>
      added row (tieRows_mem G Ms lays words Z S hold cap pq Ds hq a fbase pbase V kind
        (present' kind f entry).1 member)
  have roots : ∀ kind f, first kind = some f →
      𝐂.rootAt (tableEnv wVars (accTable a fbase first W)) kind = f.1.root :=
    fun kind f entry => funext fun i => by
      have row := eqRow_holds (tied kind f entry
        (List.mem_append_left _ (List.mem_ofFn.mpr ⟨i, rfl⟩)))
      have place : rootCell ℓz a fbase kind i.val < fbase + firstWidth ℓz a :=
        (headCell_inside (ℓz := ℓz) (fbase := fbase) (present' kind f entry).2
          (Nat.lt_of_lt_of_le i.isLt digest) 1 (by norm_num)).2
      change toZ (tableEnv wVars (accTable a fbase first W) (𝐂.root kind i)) = _
      rw [row, cell (Nat.lt_of_lt_of_le place firstIn), toZ_ofZ]
      exact accTable_root W (present' kind f entry).2 entry digest i
  have mus : ∀ kind f, first kind = some f →
      𝐂.muAt (tableEnv wVars (accTable a fbase first W)) kind = f.1.claim.μ :=
    fun kind f entry => kAt_coords _ _ _ fun b => by
      have row := eqRow_holds (tied kind f entry (List.mem_append_right _
        (List.mem_append_left _ (List.mem_ofFn.mpr ⟨b, rfl⟩))))
      have place : headCell ℓz a fbase kind 0 b < fbase + firstWidth ℓz a :=
        (headCell_inside (ℓz := ℓz) (fbase := fbase) (present' kind f entry).2
          (o := 4 * 0 + b.val) (by have := b.isLt; omega) 0 (by norm_num)).2
      rw [row, cell (Nat.lt_of_lt_of_le place firstIn),
        accTable_mu W (present' kind f entry).2 entry b, ofZ_toZ]
  have xs : ∀ kind f, first kind = some f →
      𝐂.xAt (tableEnv wVars (accTable a fbase first W)) kind = f.1.claim.x :=
    fun kind f entry => funext fun j => kAt_coords _ _ _ fun b => by
      have row := eqRow_holds (tied kind f entry (List.mem_append_right _
        (List.mem_append_right _ (List.mem_flatMap.mpr
          ⟨j, List.mem_finRange j, List.mem_ofFn.mpr ⟨b, rfl⟩⟩))))
      have place : headCell ℓz a fbase kind (j.val + 1) b < fbase + firstWidth ℓz a :=
        (headCell_inside (ℓz := ℓz) (fbase := fbase) (present' kind f entry).2
          (o := 4 * (j.val + 1) + b.val) (by have := b.isLt; have := j.isLt; omega) 0
          (by norm_num)).2
      rw [row, cell (Nat.lt_of_lt_of_le place firstIn),
        accTable_x W (present' kind f entry).2 entry j b, ofZ_toZ]
  refine ⟨accChecked G Ms lays words Z S hold cap pq Ds hq base 2 pbase
    (⟨V.steps, V.z0, V.zn, V.shown, shown,
      fun kind k => V.places kind (Fin.cast (hq kind).symm k)⟩ :
        ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq)
    (tableEnv wVars (accTable a fbase first W))
    (accTable a fbase first W) places opens first shownEq (fun kind f entry => ?_) positive below
    within (fun kind j live => ?_) (fun kind live => ?_) V.point V.batch,
    accPathsOpen G Ms lays words Z S hold cap pq Ds hq base 2 pbase hc hleaves
      (⟨V.steps, V.z0, V.zn, V.shown, shown,
        fun kind k => V.places kind (Fin.cast (hq kind).symm k)⟩ :
          ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq)
      (tableEnv wVars (accTable a fbase first W)) (accTable a fbase first W) opens V.places
      (fun kind j => congrArg (V.places kind) (Fin.ext rfl)) (fun kind j => ?_) first roots
      V.steps V.z0 V.zn V.shown V.point V.batch⟩
  · change closeInstance X h8 Z cap pq (shown kind) _ kind = f.1
    rw [shownEq kind, entry]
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

/-! ## The batch of a view -/

theorem pointBlock_eq (m ν : ℕ) : pointBlock m ν = pointWidth m ν := by
  unfold pointBlock pointWidth
  omega

variable (hT : 0 < Z.acc.arity) (hT2 : 2 * Z.acc.arity ≤ Q)

/-- **The closing lane with the points on columns of a view**, column `c` at the cell `c` of
the packed table, with the rows `accRows`. Its rows read of the view's accumulators which are
present and their `η`. -/
def hiddenLane [mode : CloseMode Z.acc]
    (a fbase pbase : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) : RowLane Q :=
  ⟨hiddenRows Z cap pq hT hT2 (𝐑).scheme.key (accPublic G Ms lays words Z S hold pq Ds hq V) ++
    accRows G Ms lays words Z S hold cap pq Ds hq a fbase pbase V, id⟩

/-- **The weight of a cell in coordinate `e` of the check without the evaluation claim** on a
kind's two tables, zero for a kind with no accumulator in the view. -/
noncomputable def hiddenWeight (a fbase : ℕ) (g : Fq4 Q r) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (kind : CircuitKind) (e : Fin 2) (x : ℕ) : 𝐄 :=
  (V.accs kind).elim 0 fun _ =>
    formWeight ((Fq4.towerBasis (q := Q) (r := r)).coord e)
      (jointAddr X h8 Z cap pq Ds hq a fbase kind)
      (hiddenCoef g (V.places kind) V.point V.batch) x

/-- **The linear claims' weights on row `i`**: the light kind's check on row `0` and the
refresh kind's on row `1`. -/
noncomputable def hiddenJointRow (a fbase : ℕ) (g : Fq4 Q r)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (e : Fin 2) (i x : ℕ) : 𝐄 :=
  (if i = 0 then hiddenWeight G Ms lays words Z S hold cap pq Ds hq a fbase g V .light e x
    else 0) +
    if i = 1 then hiddenWeight G Ms lays words Z S hold cap pq Ds hq a fbase g V .refresh e x
    else 0

theorem hiddenJointRow_kind (a fbase : ℕ) (g : Fq4 Q r) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (e : Fin 2) (kind : CircuitKind) (x : ℕ) :
    hiddenJointRow G Ms lays words Z S hold cap pq Ds hq a fbase g V e (kindIndex kind) x =
      hiddenWeight G Ms lays words Z S hold cap pq Ds hq a fbase g V kind e x := by
  cases kind <;> simp [hiddenJointRow, kindIndex]

/-- **The weights of the member of linear claims**: the two coordinates of the checks. -/
noncomputable def hiddenJoint (a fbase : ℕ) (g : Fq4 Q r) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) :
    Fin 4 → ℕ → ℕ → 𝐄 :=
  ![hiddenJointRow G Ms lays words Z S hold cap pq Ds hq a fbase g V 0,
    hiddenJointRow G Ms lays words Z S hold cap pq Ds hq a fbase g V 1, 0, 0]

/-- **The batch of a view**: the kinds' shared step lanes, the closing lane with the points on
columns and the clear check, and the member of linear claims. -/
noncomputable def hiddenBatch [mode : CloseMode Z.acc] (a fbase pbase base index : ℕ)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) : DirectBatch 𝐄 8 4 :=
  AccRegister.batch (fun kind => (𝐗).cs kind) (fun _ => cap + 1)
    (stepRead X h8 Z cap pq base 2)
    (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V) index
    (RegisterClear G Ms lays words Z S hold Ds V)

/-- **The weights of the batch of a view.** -/
noncomputable def hiddenWeights [mode : CloseMode Z.acc] (a fbase pbase base : ℕ) (g : Fq4 Q r)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) : Fin 8 → Fin 4 → ℕ → ℕ → 𝐄 :=
  AccRegister.weights (fun kind => (𝐗).cs kind) (fun _ => cap + 1)
    (stepRead X h8 Z cap pq base 2)
    (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V)
    (hiddenJoint G Ms lays words Z S hold cap pq Ds hq a fbase g V)

/-- **What the layout needs of the sizes**, as `AccSizes`, with the points' cells after the
closing lane's input columns:

* `inputs`: the closing lane's input columns and the points' cells are cells of the table.
* `apart`: the first table's cells come after the points' cells.
* `rows`: the rows of the lane with the points on columns and the rows that a view adds are
  rows of the batch, at every public input. -/
structure HiddenSizes [mode : CloseMode Z.acc] (a wVars fbase pbase base index : ℕ) : Prop where
  inputs : 𝐖 + 2 * pointBlock (ℓ₀ + ℓ₁) ν ≤ 2 ^ wVars
  apart : 𝐖 + 2 * pointBlock (ℓ₀ + ℓ₁) ν ≤ fbase
  positions : pbase + 2 * pq ≤ 2 ^ wVars
  first : fbase + firstWidth ℓz a ≤ 2 ^ wVars
  blocks : base + 2 * (cap + 1) * 2 ^ ℓz ≤ 2 ^ wVars
  slots : (cap + 1) * 2 ^ (ℓ₀ + ℓ₁) ≤ 2 ^ (ℓ₀ + ℓ₁ + index)
  rows : ∀ P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq,
    (hiddenRows Z cap pq hT hT2 (𝐑).scheme.key P).length +
      (2 * pq + 2 * (Z.acc.digest + 36)) ≤ 2 ^ (ℓ₀ + ℓ₁ + index)
  joint : 2 ≤ 2 ^ (ℓ₀ + ℓ₁ + index)
  places : cap ≤ (𝐗).cap
  depth : (𝐗).cap < Q
  digest : Z.acc.digest ≤ 64

variable {cap pq Ds hq} {hT hT2}

/-- **A cleared closing lane with the points on columns has its checks and its added rows.**
When the residuals of the member `2` vanish on a table of cells of `ℤ_q`, at a view with the
clear check, the closing lane's checks hold at the points that the points' cells hold
(`CloseCellsOpen` at `ClosePublic.revealed`), and every row of `accRows` holds. -/
theorem hiddenLane_cells [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : HiddenSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (g : Fq4 Q r) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (clear : RegisterClear G Ms lays words Z S hold Ds V) (W : ℕ → ZMod Q)
    (cleared :
      ∀ i < 2 ^ (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base
          index V).n,
        (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).residual
          ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).ccs (2 : Fin 4))
          ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).columns wVars (fun x => algebraMap (ZMod Q) 𝐄 (W x))
            (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V))
          i = 0) :
    CloseCellsOpen G Ms lays words Z S hold cap pq
        (ClosePublic.revealed X h8 Z cap pq (accPublic G Ms lays words Z S hold pq Ds hq V)
          ((hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V).env wVars
            W))
        ((hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V).env wVars
          W) ∧
      RowsHold
        ((hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V).env wVars W)
        (accRows G Ms lays words Z S hold cap pq Ds hq a fbase pbase V) := by
  have fits :
      (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V).rows.length ≤
        2 ^ (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
          V).n := by
    refine Nat.le_trans ?_ (sizes.rows (accPublic G Ms lays words Z S hold pq Ds hq V))
    change List.length (_ ++ _) ≤ _
    rw [List.length_append]
    exact Nat.add_le_add_left (accRows_length G Ms lays words Z S hold cap pq Ds hq _ _ _ V) _
  have rowsHold :
      RowsHold
        ((hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V).env wVars W)
        (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V).rows :=
    ((hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V).member_cleared_iff
      (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index V)
      (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V)
      (2 : Fin 4) id (AccRegister.rows_ccs _ _ _ _ _ _) (AccRegister.rows_known _ _ _ _ _ _)
      (AccRegister.rows_weights _ _ _ _ _ _ _) fits wVars W).mp cleared
  exact ⟨hiddenRows_sound G Ms lays words Z S hold cap pq hT hT2 hX hc hν hQ hleaves _ clear.2.1
      (fun slot => Nat.lt_of_le_of_lt (clear.2.2 slot) sizes.depth)
      fun row member => rowsHold row (List.mem_append_left _ member),
    fun row member => rowsHold row (List.mem_append_right _ member)⟩

/-- **The points that the points' cells hold are the first message's.** At the view without
the points, the public inputs revealed from a table with the points have each accumulator's
`α`, `τ` and `η` of the first message. -/
theorem revealed_shown {a wVars fbase : ℕ}
    (inputs : 𝐖 + 2 * pointBlock (ℓ₀ + ℓ₁) ν ≤ 2 ^ wVars)
    (apart : 𝐖 + 2 * pointBlock (ℓ₀ + ℓ₁) ν ≤ fbase) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz))
    (accs : ∀ kind, V.accs kind =
      (first kind).map fun f => ⟨f.1.claim.α, f.1.claim.τ, f.1.claim.η⟩)
    (W : ℕ → ZMod Q) (kind : CircuitKind) :
    (ClosePublic.revealed X h8 Z cap pq (accPublic G Ms lays words Z S hold pq Ds hq V.hide)
        (tableEnv wVars (accTable a fbase first (pointTable 𝐖 first W)))).shown kind =
      (first kind).map fun f => (f.1.claim.α, f.1.claim.τ, f.1.claim.η) := by
  have view : (accPublic G Ms lays words Z S hold pq Ds hq V.hide).shown kind =
      (first kind).map fun f => ((fun _ => 0), (fun _ => 0), f.1.claim.η) := by
    change ((V.accs kind).map _).map _ = _
    rw [accs kind, Option.map_map, Option.map_map]
    rfl
  change ((accPublic G Ms lays words Z S hold pq Ds hq V.hide).shown kind).map _ = _
  rw [view]
  rcases entry : first kind with _ | f
  · rfl
  have apart' : 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ fbase ∨ fbase + firstWidth ℓz a ≤ 𝐖 :=
    Or.inl (pointBlock_eq (ℓ₀ + ℓ₁) ν ▸ apart)
  have cell : ∀ {c : ℕ}, c < 2 ^ wVars →
      tableEnv wVars (accTable a fbase first (pointTable 𝐖 first W)) c =
        ofZ (accTable a fbase first (pointTable 𝐖 first W) c) :=
    fun inside => ite_eq_left inside
  refine congrArg some (Prod.ext (funext fun i => ?_) (Prod.ext (funext fun i => ?_) rfl))
  · refine kAt_coords _ _ _ fun b => ?_
    have column : alphaColumn 𝐖 (ℓ₀ + ℓ₁) ν kind i.val b =
        pointCell 𝐖 (ℓ₀ + ℓ₁) ν kind i.val b := by
      unfold alphaColumn pointCell
      rw [pointBlock_eq]
      omega
    rw [cell (Nat.lt_of_lt_of_le (alphaColumn_lt _ _ _ kind i b) inputs), column,
      accTable_point W entry apart' (Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right _ _)) b,
      ofZ_toZ, pointAt_alpha]
  · refine kAt_coords _ _ _ fun b => ?_
    have column : tauColumn 𝐖 (ℓ₀ + ℓ₁) ν kind i.val b =
        pointCell 𝐖 (ℓ₀ + ℓ₁) ν kind (ν + i.val) b := by
      unfold tauColumn pointCell
      rw [pointBlock_eq]
      omega
    rw [cell (Nat.lt_of_lt_of_le (tauColumn_lt _ _ _ kind i b) inputs), column,
      accTable_point W entry apart' (Nat.add_lt_add_left i.isLt _) b, ofZ_toZ, pointAt_tau]

/-- **Binding.** A table of cells of `ℤ_q`, the points' cells after the closing lane's input
columns, the first table's cells from `fbase` and the main message's elsewhere, clears the
batch of the view without the points, where the view's accumulators are those of the first
table and every kind with an accumulator is hosted. Then the first table and the main table
that the cells decode to have `LaneChecked`, each accumulator's paths are bound
(`AccPathsBound`), and the check on an accumulator's two tables holds once its evaluation
claim `∑_m c_m · powerWeight g α m = µ` holds.

The batch reads no `α` and no `τ`: the closing lane has them on the points' cells, which hold
the first message's (`revealed_shown`), and the member of linear claims has the check without
the evaluation claim (`jointAccepts_of_hidden`). -/
theorem hidden_binds [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : HiddenSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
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
      (∀ i < 2 ^ (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
          base index V.hide).n,
        (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
            base index V.hide).residual
          ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
              base index V.hide).lane j)
          ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
              base index V.hide).columns wVars
            (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first (pointTable 𝐖 first W) x))
            (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
                base g V.hide))
          i = 0) ∧
      ∀ i < 2 ^ (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
          base index V.hide).n,
        (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
            base index V.hide).residual
          ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
              base index V.hide).ccs j)
          ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
              base index V.hide).columns wVars
            (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first (pointTable 𝐖 first W) x))
            (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
                base g V.hide))
          i = 0) :
    LaneChecked (⟨⟨V.steps, V.z0, V.zn, first⟩, V.point,
        accBody G Ms lays words Z S hold cap pq Ds hq base 2 pbase V.shown
          (tableEnv wVars (accTable a fbase first
              (pointTable 𝐖 first W))) (accTable a fbase first
              (pointTable 𝐖 first W)),
        V.batch⟩ : (𝐑).CloseTranscript Ds 𝐄) ∧
      AccPathsBound G Ms lays words Z S hold Ds V.places (⟨⟨V.steps, V.z0, V.zn, first⟩, V.point,
        accBody G Ms lays words Z S hold cap pq Ds hq base 2 pbase V.shown
          (tableEnv wVars (accTable a fbase first
              (pointTable 𝐖 first W))) (accTable a fbase first
              (pointTable 𝐖 first W)),
        V.batch⟩ : (𝐑).CloseTranscript Ds 𝐄) ∧
      ∀ kind acc w c, first kind = some (acc, w, c) →
        ∑ m, c m * powerWeight g acc.claim.α m = acc.claim.μ →
        jointAccepts g w c acc.claim.α acc.claim.μ (V.places kind)
          ((accBody G Ms lays words Z S hold cap pq Ds hq base 2 pbase V.shown
            (tableEnv wVars (accTable a fbase first
                (pointTable 𝐖 first W))) (accTable a fbase first
                (pointTable 𝐖 first W))).symbols kind) V.point V.batch := by
  have clear : RegisterClear G Ms lays words Z S hold Ds V.hide :=
    AccRegister.clear_of_cleared _ _ _ _ _ _ _ (cleared (2 : Fin 4)).1
  have lane : CloseCellsOpen G Ms lays words Z S hold cap pq
        (ClosePublic.revealed X h8 Z cap pq (accPublic G Ms lays words Z S hold pq Ds hq V.hide)
          (tableEnv wVars (accTable a fbase first (pointTable 𝐖 first W))))
        (tableEnv wVars (accTable a fbase first (pointTable 𝐖 first W))) ∧
      RowsHold (tableEnv wVars (accTable a fbase first (pointTable 𝐖 first W)))
        (accRows G Ms lays words Z S hold cap pq Ds hq a fbase pbase V.hide) :=
    hiddenLane_cells G Ms lays words Z S hold sizes hX hc hν hQ hleaves g V.hide clear
      (accTable a fbase first (pointTable 𝐖 first W)) (cleared (2 : Fin 4)).2
  obtain ⟨opens, added⟩ := lane
  have inputs : 𝐖 ≤ 2 ^ wVars := Nat.le_trans (Nat.le_add_right _ _) sizes.inputs
  have present : ∀ kind, (first kind).isSome → (V.hide.accs kind).isSome ∧ kindIndex kind < a :=
    fun kind some => ⟨by rw [CompactView.hide_isSome, accs kind, Option.isSome_map]; exact some,
      hosted kind some⟩
  have bound := lane_binds G Ms lays words Z S hold inputs sizes.first sizes.blocks sizes.slots
    sizes.places sizes.digest hc hQ hleaves hS
    (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V.hide)
    (hiddenJoint G Ms lays words Z S hold cap pq Ds hq a fbase g V.hide) V.hide first present
    (ClosePublic.revealed X h8 Z cap pq (accPublic G Ms lays words Z S hold pq Ds hq V.hide)
      (tableEnv wVars (accTable a fbase first (pointTable 𝐖 first W)))).shown
    (revealed_shown G Ms lays words Z S hold sizes.inputs sizes.apart V first accs W)
    (pointTable 𝐖 first W) clear opens added fun kind => (cleared (AccRegister.member kind)).2
  refine ⟨bound.1, bound.2, fun kind acc w c entry evaluation => ?_⟩
  obtain ⟨some', hostedKind⟩ := present kind (by rw [entry]; rfl)
  obtain ⟨shownAcc, view⟩ := Option.isSome_iff_exists.mp some'
  have rowLt : kindIndex kind < 2 ^ (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a
      fbase pbase base index V.hide).n :=
    Nat.lt_of_lt_of_le (kindIndex_lt_two kind) sizes.joint
  have inside : ∀ {c : ℕ}, c < 𝐖 → c < 2 ^ wVars := fun input =>
    Nat.lt_of_lt_of_le input inputs
  have addrs : ∀ j b, jointAddr X h8 Z cap pq Ds hq a fbase kind j b < 2 ^ wVars := by
    rintro ((m | m) | (_ | k)) b
    · exact Nat.lt_of_lt_of_le (vecCell_lt hostedKind (by norm_num) m b) sizes.first
    · exact Nat.lt_of_lt_of_le (vecCell_lt hostedKind (by norm_num) m b) sizes.first
    · exact Nat.lt_of_lt_of_le (headCell_inside (ℓz := ℓz) (fbase := fbase) hostedKind
        (o := 4 * 0 + b.val) (by have := b.isLt; omega) 0 (by norm_num)).2 sizes.first
    · exact inside (leafColumn_lt Z cap pq kind _ b)
  have coordinate : ∀ e : Fin 2,
      (Fq4.towerBasis (q := Q) (r := r)).coord e
        (∑ j, cellK (accTable a fbase first (pointTable 𝐖 first W))
            (jointAddr X h8 Z cap pq Ds hq a fbase kind j) *
          hiddenCoef g (V.places kind) V.point V.batch j) = 0 := by
    intro e
    rw [← cubeSum_formWeight _ _ _ wVars _ addrs]
    have weight : ∀ x, formWeight ((Fq4.towerBasis (q := Q) (r := r)).coord e)
        (jointAddr X h8 Z cap pq Ds hq a fbase kind)
        (hiddenCoef g (V.places kind) V.point V.batch) x =
        hiddenJointRow G Ms lays words Z S hold cap pq Ds hq a fbase g V.hide e (kindIndex kind)
          x :=
      fun x => by
        rw [hiddenJointRow_kind]
        unfold hiddenWeight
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
  simp only [jointAddr, hiddenCoef, Sum.elim_inl, Sum.elim_inr, Finset.univ_unique,
    Finset.sum_singleton, cellK_vec (pointTable 𝐖 first W) hostedKind entry (by norm_num : 0 < 2),
    cellK_vec (pointTable 𝐖 first W) hostedKind entry (by norm_num : 1 < 2),
    cellK_mu (pointTable 𝐖 first W) hostedKind entry, cellK_leaf Z inputs] at zero
  exact jointAccepts_of_hidden zero evaluation

end ProtogaLattice.Exec.Circuit.TwoSlotStep

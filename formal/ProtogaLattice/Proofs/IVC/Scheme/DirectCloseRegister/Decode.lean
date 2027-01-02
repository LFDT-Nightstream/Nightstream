import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.CloseLaneChecks
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoin
import ProtogaLattice.Proofs.Compression.Fresh.Direct.RegisterBatch

/-!
# The register of the direct close: the table's layout and what it decodes to

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 11. The packed
table of the register holds the closing lane's columns on its first cells, column `c` at the
cell `c`, and each kind's step slots after `base`. A kind's shared step lane has `cap + 1`
slots. Slot `t < cap` is gated by the closing lane's cell `live kind t` and reads its public
input at the cells `pub kind t`. Slot `cap` is the last step: it is gated by `last kind` and
reads its public input at `lastPub kind`. Every other column of a slot is a cell of the slot's
own block.

This file decodes the main table of the clear claim from such a table and proves the checks of
`VariantR.LaneChecked` for it from what the lanes show.

* `stepGate`, `stepCell`, `slotBlock`, `stepRead`: **where a slot of a kind's shared step lane
  reads.**
* `registerPending`, `registerLast`, `registerBody`: **the main table that the cells hold.**
* `registerEnv_eq`: a cell of the closing lane's input columns is the lane's column.
* `map_registerPending`, `mem_registerPending`: the decoded pending steps have the public
  inputs `pendingAt`, and each is a slot whose gate holds `1`.
* `closeLast_bits`: the bit of the last step is `1` for the kind that ran last alone.
* `registerChecked`: **binding.** When the closing lane's checks hold of the cells
  (`CloseCellsOpen`) at public inputs with no accumulator, a positive step count below `q` and
  depths within the cap, and every slot whose gate holds `1` satisfies its kind's system, the
  decoded tables have `LaneChecked`.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.RoK ProtogaLattice.RoK.HashTree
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
  (cap pq : ℕ)

local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐁" => stepShape X h8
local notation "𝐂" => closeCells (stepShape X h8) Z.acc cap Z.accHeight pq 0
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq

/-! ## Where a slot reads -/

variable (X h8) in
/-- **The gate of slot `t` of a kind's shared step lane**: the closing lane's cell `live` of
the place `t`, and the kind's bit of the last step for the slot `cap`. -/
def stepGate (kind : CircuitKind) (t : ℕ) : Option ℕ :=
  some (if h : t < cap then 𝐂.live kind ⟨t, h⟩ else 𝐂.last kind)

variable (X h8) in
/-- **The cells of the public input of slot `t`**: the closing lane's cells `pub` of the place
`t`, and the kind's cells of the last public input for the slot `cap`. -/
def stepCell (kind : CircuitKind) (t : ℕ) (a : Fin (4 + 4)) : ℕ :=
  if h : t < cap then 𝐂.pub kind ⟨t, h⟩ a else 𝐂.lastPub kind a

/-- **The block of slot `t` of a kind**: `2^ℓz` cells from `base`. With `stride = 2` the light
kind's and the refresh kind's slots alternate. With `stride = 1` the slots of one kind are
consecutive, for a register in which only the light kind has slots. -/
def slotBlock (ℓz base stride : ℕ) (kind : CircuitKind) (t : ℕ) (c : Fin (2 ^ ℓz)) : ℕ :=
  base + ((stride * t + match kind with
    | .light => 0
    | .refresh => stride - 1) * 2 ^ ℓz + c.val)

variable (X h8) in
/-- **What slot `t` of a kind's shared step lane reads.** -/
def stepRead (base stride : ℕ) (kind : CircuitKind) : ℕ → Fin (2 ^ ℓz) → Option ℕ :=
  readAt (4 + 4) (stepGate X h8 Z cap pq kind) (slotBlock ℓz base stride kind)
    (stepCell X h8 Z cap pq kind)

/-! ## The main table that the cells hold -/

variable (X h8) in
/-- **A kind's pending steps in the table `W`**: for each place whose bit is `1` on the lane's
columns `env`, the public input in the place's cells and the witness that the place's slot
reads. -/
def registerPending (base stride : ℕ) (env : Env Q) (W : ℕ → ZMod Q) (kind : CircuitKind) :
    List ((Fin (4 + 4) → ZMod Q) × (Fin (2 ^ ℓz) → ZMod Q)) :=
  ((List.ofFn fun j : Fin cap => (𝐂.liveAt env kind j,
    (𝐂.pubAt env kind j, slotWit W (stepRead X h8 Z cap pq base stride kind) j.val))).filter
      fun place => place.1 = 1).map (·.2)

variable (X h8) in
/-- **The last step in the table `W`**: the last public input in the cells of the kind that ran
last, and the witness that the slot `cap` of that kind reads. -/
def registerLast (base stride : ℕ) (env : Env Q) (W : ℕ → ZMod Q) :
    (Fin (4 + 4) → ZMod Q) × (Fin (2 ^ ℓz) → ZMod Q) :=
  (𝐂.lastPubAt env (kindOf (env 𝐁.w)),
    slotWit W (stepRead X h8 Z cap pq base stride (kindOf (env 𝐁.w))) cap)

/-- **The decoded pending steps have the public inputs `pendingAt`.** -/
theorem map_registerPending (base stride : ℕ) (env : Env Q) (W : ℕ → ZMod Q) (kind : CircuitKind) :
    (registerPending X h8 Z cap pq base stride env W kind).map Prod.fst = 𝐂.pendingAt env kind := by
  unfold registerPending CloseCells.pendingAt
  rw [List.ofFn_eq_map, List.ofFn_eq_map]
  simp only [List.filter_map, List.map_map]
  rfl

/-- **Each decoded pending step is a place whose bit is `1`.** -/
theorem mem_registerPending {base stride : ℕ} {env : Env Q} {W : ℕ → ZMod Q} {kind : CircuitKind}
    {e : (Fin (4 + 4) → ZMod Q) × (Fin (2 ^ ℓz) → ZMod Q)}
    (member : e ∈ registerPending X h8 Z cap pq base stride env W kind) :
    ∃ j : Fin cap, 𝐂.liveAt env kind j = 1 ∧
      e = (𝐂.pubAt env kind j, slotWit W (stepRead X h8 Z cap pq base stride kind) j.val) := by
  obtain ⟨place, live, rfl⟩ := List.mem_map.mp member
  obtain ⟨j, rfl⟩ := List.mem_ofFn.mp (List.mem_filter.mp live).1
  exact ⟨j, of_decide_eq_true (List.mem_filter.mp live).2, rfl⟩

/-- **The main table that the cells hold**: the running instance on the closing lane's columns
with the depths `depths`, each kind's pending steps, the last step, and the given paths and
symbols. -/
def registerBody (Ds : CircuitKind → SpotDecider (ZMod Q) 4) (base stride : ℕ) (depths : Slots ℕ)
    (env : Env Q) (W : ℕ → ZMod Q)
    (paths : ∀ kind, Fin (Ds kind).queries →
      List (Step ((𝐑).steps kind).acc.Digest ((𝐑).steps kind).acc.arity))
    (symbols : ∀ kind, Fin (Ds kind).queries → Fq4 Q r) : (𝐑).CloseBody Ds :=
  ⟨closeRunning G Ms lays words Z S hold cap pq depths env,
    registerPending X h8 Z cap pq base stride env W, registerLast X h8 Z cap pq base stride env W, paths,
    symbols⟩

/-- **The bit of the last step is `1` for the kind that ran last alone**, from the lane's
row on the two bits. -/
theorem closeLast_bits {env : Env Q} (bit : env 𝐁.w = 0 ∨ env 𝐁.w = 1)
    (sum : env (𝐂.last .light) + env 𝐁.w = 1) (kind : CircuitKind) :
    𝐂.lastAt env kind = if kind = kindOf (env 𝐁.w) then 1 else 0 := by
  rcases bit with zero | one
  · have light : env (𝐂.last .light) = 1 := by
      rw [zero, add_zero] at sum
      exact sum
    rw [zero, kindOf_zero]
    cases kind
    · exact light.trans (ite_eq_left rfl).symm
    · exact zero.trans (ite_eq_right (by simp)).symm
  · have light : env (𝐂.last .light) = 0 := by
      rw [one] at sum
      exact add_eq_right.mp sum
    rw [one, kindOf_one]
    cases kind
    · exact light.trans (ite_eq_right (by simp)).symm
    · exact one.trans (ite_eq_left rfl).symm

/-- **Binding of the decoded tables.** The closing lane's checks hold of the lane's columns
`env` at public inputs with no accumulator, a positive step count below `q` and depths within
the cap; every place whose bit is `1` satisfies its kind's system at the public input in its
cells, with the witness that its slot reads; and so does the last step's slot of a kind whose
bit of the last step is `1`. Then the statement and the decoded main table have
`LaneChecked`. -/
theorem registerChecked [CloseMode Z.acc] {E : Type} (Ds : CircuitKind → SpotDecider (ZMod Q) 4)
    (base stride : ℕ)
    (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) (env : Env Q) (W : ℕ → ZMod Q)
    (hcap : cap ≤ (rStepIVC X h8 G 𝐓 Ms lays words).cap)
    (opens : CloseCellsOpen G Ms lays words Z S hold cap pq P env)
    (absent : ∀ kind, P.shown kind = none) (positive : 0 < P.steps) (below : P.steps < Q)
    (within : ∀ slot, P.depths.get slot ≤ (rStepIVC X h8 G 𝐓 Ms lays words).cap)
    (pendingSat : ∀ kind (j : Fin cap), 𝐂.liveAt env kind j = 1 →
      (S kind).Sat (𝐂.pubAt env kind j) (slotWit W (stepRead X h8 Z cap pq base stride kind) j.val))
    (lastSat : ∀ kind, 𝐂.lastAt env kind = 1 →
      (S kind).Sat (𝐂.lastPubAt env kind) (slotWit W (stepRead X h8 Z cap pq base stride kind) cap))
    (paths : ∀ kind, Fin (Ds kind).queries →
      List (Step ((𝐑).steps kind).acc.Digest ((𝐑).steps kind).acc.arity))
    (symbols : ∀ kind, Fin (Ds kind).queries → Fq4 Q r) (point : Fin ℓz → E) (batch : E) :
    LaneChecked (⟨⟨P.steps, P.z0, P.zn, fun _ => none⟩, point,
      registerBody G Ms lays words Z S hold cap pq Ds base stride P.depths env W paths symbols,
      batch⟩ : (𝐑).CloseTranscript Ds E) := by
  obtain ⟨⟨-, -, bit, hash⟩, kinds, sum, halves⟩ := opens
  have bits := closeLast_bits Z cap pq bit sum
  have live : 𝐂.lastAt env (kindOf (env 𝐁.w)) = 1 := (bits _).trans (ite_eq_left rfl)
  refine ⟨⟨below, positive, ?_, within, ⟨fun kind => ?_, fun kind d present => ?_⟩,
    fun kind e member => ?_⟩, fun kind => ?_⟩
  · refine Eq.trans (funext fun j => ?_) hash.symm
    change ofZ (toZ (env (𝐂.lastPub (kindOf (env 𝐁.w)) (Fin.natAdd 4 j)))) = _
    rw [ofZ_toZ]
    exact (halves _ j).resolve_left fun zero => one_ne_zero_Q (live.symm.trans zero)
  · refine Eq.trans (congrArg (chainDigest (𝐑).pendHash)
      (map_registerPending Z cap pq base stride env W kind)) ((kinds kind).1.2.trans ?_)
    cases kind <;> rfl
  · have flag := (kinds kind).2.2.1 (absent kind)
    have none : haccVal (𝐂.sideAt env kind) = none := ite_eq_left flag
    have held : haccVal (𝐂.sideAt env kind) = some d := by
      cases kind <;> exact present
    exact absurd (none.symm.trans held) (by simp)
  · rcases List.mem_append.mp member with pending | last
    · obtain ⟨j, gate, rfl⟩ := mem_registerPending Z cap pq pending
      exact pendingSat kind j gate
    · have last' : e ∈ (if kind = kindOf (env 𝐁.w) then
          [registerLast X h8 Z cap pq base stride env W] else []) := last
      split_ifs at last' with same
      · subst same
        obtain rfl := List.mem_singleton.mp last'
        exact lastSat _ live
      · exact absurd last' List.not_mem_nil
  · refine Nat.le_trans (Nat.le_of_eq ?_) ((length_pendingAt_le 𝐂 env kind).trans hcap)
    exact (List.length_map (f := Prod.fst)).symm.trans
      (congrArg List.length (map_registerPending Z cap pq base stride env W kind))

end ProtogaLattice.Exec.Circuit.TwoSlotStep

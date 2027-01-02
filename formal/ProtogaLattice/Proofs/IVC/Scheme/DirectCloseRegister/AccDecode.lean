import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.Decode
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccTable

/-!
# The register of the direct close with a hash accumulator: what the table decodes to

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12. With a hash
accumulator the main table of the clear claim holds, beside the running instance and the
uncertified steps, a path and an opened symbol for each drawn position. They are decoded from
the closing lane's columns: the symbol from the lane's leaf cells, and the path from the lane's
columns of the children along the position that a cell of the table holds. The register has a
row that fixes that cell to the drawn position, so the decoded table does not depend on the
verifier's view.

* `posCell`, `placeAt`, `placeAt_const`: the cell of a position and the position it holds.
* `leafColumn`, `accSymbol`, `accSymbol_coords`: **the opened symbol**, whose coordinates are
  the lane's leaf.
* `accPath`, `accBody`: **the main table that the cells hold.**
* `accChecked`: **binding of the lane's checks.** `CloseCellsOpen` at public inputs that show
  `α`, `τ` and `η` of each accumulator of a first table, with the lane's root, `µ` and `x` those
  of the first table's instance, gives `LaneChecked`.
* `accPathsOpen`: **binding of the paths.** `CloseCellsOpen` with the lane's roots those of the
  first table, and the position cells at the drawn positions, gives `PathsOpenAt` on Poseidon2.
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

/-! ## The positions, the symbols and the paths on the lane's columns -/

/-- **The cell of the position of query `k` of a kind**, from `pbase`. -/
def posCell (pbase : ℕ) (kind : CircuitKind) (k : ℕ) : ℕ :=
  pbase + (kindIndex kind * pq + k)

/-- **The position that a column's value names**: its residue below `2^ν`. -/
def placeAt (ν : ℕ) (v : Fin Q) : Fin ν → Bool :=
  (binEquiv ν).symm ⟨v.val % 2 ^ ν, Nat.mod_lt _ (Nat.two_pow_pos ν)⟩

/-- A column that holds a position's number names that position. -/
theorem placeAt_const (small : 2 ^ ν < Q) (place : Fin ν → Bool) :
    placeAt ν (Fin.ofNat Q (binEquiv ν place).val) = place := by
  refine (Equiv.symm_apply_eq _).mpr (Fin.ext ?_)
  have below := (binEquiv ν place).isLt
  change (Fin.ofNat Q (binEquiv ν place).val).val % 2 ^ ν = _
  rw [Fin.val_ofNat, Nat.mod_eq_of_lt (below.trans small), Nat.mod_eq_of_lt below]

variable (X h8) in
/-- A column of the leaf of query `k` of a kind, on the four coordinates. -/
def leafColumn (kind : CircuitKind) (k : Fin pq) (b : Fin 4) : ℕ :=
  if h : b.val < Z.acc.width then 𝐂.leaf kind k ⟨b.val, h⟩ else 0

variable (X h8) in
/-- **The opened symbol of query `k` of a kind**: the element of `K` on the lane's leaf
cells. -/
def accSymbol (env : Env Q) (kind : CircuitKind) (k : Fin pq) : Fq4 Q r :=
  CloseCells.kAt env (leafColumn X h8 Z cap pq kind k)

/-- **The opened symbol's coordinates are the lane's leaf.** -/
theorem accSymbol_coords (hc : TowerCoords Z) (env : Env Q) (kind : CircuitKind) (k : Fin pq) :
    Z.coords (accSymbol X h8 Z cap pq env kind k) = 𝐂.leafAt env kind k := by
  funext i
  rw [hc.coords_apply]
  have column : ∀ b : Fin 4, b.val = i.val →
      env (leafColumn X h8 Z cap pq kind k b) = env (𝐂.leaf kind k i) := fun b same => by
    unfold leafColumn
    rw [dite_eq_left (lt_of_eq_of_lt same i.isLt)]
    exact congrArg (fun j => env (𝐂.leaf kind k j)) (Fin.ext same)
  obtain ⟨i, hi⟩ := i
  have four : i < 4 := hc.width ▸ hi
  interval_cases i
  · exact congrArg toZ (column 0 rfl)
  · exact congrArg toZ (column 1 rfl)
  · exact congrArg toZ (column 2 rfl)
  · exact congrArg toZ (column 3 rfl)

variable (Ds : CircuitKind → SpotDecider (ZMod Q) 4) (hq : ∀ kind, (Ds kind).queries = pq)
  (base stride pbase : ℕ)

variable (X h8) in
/-- **The path of query `j` of a kind**: the lane's children along the position that the
query's position cell holds. -/
def accPath (env : Env Q) (kind : CircuitKind) (j : Fin (Ds kind).queries) :
    List (Step (Fin Z.acc.digest → ZMod Q) Z.acc.arity) :=
  closePath X h8 Z cap pq env kind (Fin.cast (hq kind) j)
    (placeAt ν (env (posCell pq pbase kind j.val)))

/-- **The main table that the cells hold**: `registerBody` with each query's path and opened
symbol on the lane's columns. -/
def accBody (depths : Slots ℕ) (env : Env Q) (W : ℕ → ZMod Q) : (𝐑).CloseBody Ds :=
  registerBody G Ms lays words Z S hold cap pq Ds base stride depths env W
    (fun kind j => accPath X h8 Z cap pq Ds hq pbase env kind j)
    (fun kind j => accSymbol X h8 Z cap pq env kind (Fin.cast (hq kind) j))

/-! ## Binding -/

/-- **Binding of the lane's checks, with a first table.** The closing lane's checks hold of the
lane's columns `env` at public inputs that show `α`, `τ` and `η` of each accumulator of the
first table `first`; the lane's root, `µ` and `x` of a kind with an accumulator are those of
its instance; the step count is positive and below `q` and the depths are within the cap; and
every slot whose gate holds `1` satisfies its kind's system. Then the statement, the first
table and the decoded main table have `LaneChecked`. -/
theorem accChecked [CloseMode Z.acc] {E : Type}
    (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) (env : Env Q) (W : ℕ → ZMod Q)
    (hcap : cap ≤ (rStepIVC X h8 G 𝐓 Ms lays words).cap)
    (opens : CloseCellsOpen G Ms lays words Z S hold cap pq P env)
    (first : ∀ kind, Option ((𝐑).Acc kind × (Fin (2 ^ ℓz) → Fq4 Q r) × (Fin (2 ^ ℓz) → Fq4 Q r)))
    (shown : ∀ kind, P.shown kind =
      (first kind).map fun f => (f.1.claim.α, f.1.claim.τ, f.1.claim.η))
    (instance_eq : ∀ kind f, first kind = some f →
      closeInstance X h8 Z cap pq (P.shown kind) env kind = f.1)
    (positive : 0 < P.steps) (below : P.steps < Q)
    (within : ∀ slot, P.depths.get slot ≤ (rStepIVC X h8 G 𝐓 Ms lays words).cap)
    (pendingSat : ∀ kind (j : Fin cap), 𝐂.liveAt env kind j = 1 →
      (S kind).Sat (𝐂.pubAt env kind j) (slotWit W (stepRead X h8 Z cap pq base stride kind) j.val))
    (lastSat : ∀ kind, 𝐂.lastAt env kind = 1 →
      (S kind).Sat (𝐂.lastPubAt env kind) (slotWit W (stepRead X h8 Z cap pq base stride kind) cap))
    (point : Fin ℓz → E) (batch : E) :
    LaneChecked (⟨⟨P.steps, P.z0, P.zn, first⟩, point,
      accBody G Ms lays words Z S hold cap pq Ds hq base stride pbase P.depths env W,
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
  · have held : haccVal (𝐂.sideAt env kind) = some d := by
      cases kind <;> exact present
    rcases entry : first kind with _ | f
    · have absent : P.shown kind = none := by rw [shown, entry]; rfl
      have none : haccVal (𝐂.sideAt env kind) = none := ite_eq_left ((kinds kind).2.2.1 absent)
      exact absurd (none.symm.trans held) (by simp)
    · refine ⟨f.1, ⟨f.2.1, fun j => accPath X h8 Z cap pq Ds hq pbase env kind j⟩, ?_, ?_⟩
      · change (first kind).map _ = _
        rw [entry]
        rfl
      · rw [← instance_eq kind f entry]
        exact (kinds kind).2.1 d held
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

/-- **What the register binds of the paths, in the lane's mode**: `PathsOpenAt` on Poseidon2 in
the deployed mode, and `PathsShapedAt` in the ideal mode, whose lane holds no hash of a tree. -/
@[reducible] def AccPathsBound [mode : CloseMode Z.acc] {E : Type}
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (T : (𝐑).CloseTranscript Ds E) : Prop :=
  match mode.hashed with
  | true => PathsOpenAt (Duplex.poseidonZ Q) pl T
  | false => PathsShapedAt pl T

/-- **Binding of the paths.** The closing lane's checks hold of the lane's columns at public
inputs whose positions are `pl`; each query's position cell holds its position's number; and
the lane's root of a kind with an accumulator is its instance's. Then each accumulator's
decoded paths have the tree's height, open the decoded symbols' leaves under the accumulator's
root on Poseidon2, and run to the positions `pl`. -/
theorem accPathsOpen [mode : CloseMode Z.acc] {E : Type} (hc : TowerCoords Z)
    (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) (env : Env Q) (W : ℕ → ZMod Q)
    (opens : CloseCellsOpen G Ms lays words Z S hold cap pq P env)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)
    (places : ∀ kind j, P.places kind (Fin.cast (hq kind) j) = pl kind j)
    (cells : ∀ kind j, placeAt ν (env (posCell pq pbase kind j.val)) = pl kind j)
    (first : ∀ kind, Option ((𝐑).Acc kind × (Fin (2 ^ ℓz) → Fq4 Q r) × (Fin (2 ^ ℓz) → Fq4 Q r)))
    (roots : ∀ kind f, first kind = some f → 𝐂.rootAt env kind = f.1.root)
    (steps : ℕ) (z0 zn : (𝐑).types.State) (depths : Slots ℕ) (point : Fin ℓz → E) (batch : E) :
    AccPathsBound G Ms lays words Z S hold Ds pl (⟨⟨steps, z0, zn, first⟩, point,
      accBody G Ms lays words Z S hold cap pq Ds hq base stride pbase depths env W,
      batch⟩ : (𝐑).CloseTranscript Ds E) := by
  have path : ∀ kind j, accPath X h8 Z cap pq Ds hq pbase env kind j =
      closePath X h8 Z cap pq env kind (Fin.cast (hq kind) j) (pl kind j) := fun kind j => by
    unfold accPath
    rw [cells kind j]
  have length : ∀ kind j,
      (accPath X h8 Z cap pq Ds hq pbase env kind j).length = Z.accHeight := fun kind j => by
    rw [path kind j]
    exact closePath_length (X := X) (h8 := h8) Z cap pq hleaves env kind _ _
  have run : ∀ kind j, (accPath X h8 Z cap pq Ds hq pbase env kind j).map Prod.fst =
      digits Z.acc.arity Z.accHeight (binEquiv ν (pl kind j)) := fun kind j => by
    rw [path kind j]
    exact closePath_digits (X := X) (h8 := h8) Z cap pq hleaves env kind _ _
  obtain ⟨_ | _⟩ := mode
  · exact fun kind a w c _ => ⟨length kind, run kind⟩
  intro kind a w c entry
  have path := path kind
  refine ⟨fun j => ?_, fun j => ?_, fun j => ?_⟩
  · have length := closePath_length (X := X) (h8 := h8) Z cap pq hleaves env kind (Fin.cast (hq kind) j) (pl kind j)
    rw [← path j] at length
    exact length
  · have verified := (opens.2.1 kind).2.2.2 (Fin.cast (hq kind) j)
    rw [places kind j, roots kind _ entry, ← accSymbol_coords Z cap pq hc env kind,
      ← path j] at verified
    exact verified
  · have digits := closePath_digits (X := X) (h8 := h8) Z cap pq hleaves env kind (Fin.cast (hq kind) j) (pl kind j)
    rw [← path j] at digits
    exact digits

end ProtogaLattice.Exec.Circuit.TwoSlotStep

import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccSetupComplete
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.SetupClears

/-!
# The register's completeness with a hash accumulator: a table whose cells open clears the batch

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12.

`acc_binds` goes from a cleared batch to the checks of the decoded table. Here is the converse
at the level of the cells: a table whose input cells of the closing lane open, whose added
rows hold, whose step slots hold satisfied steps or zeros, and whose first table and leaves
have the check on each accumulator's two tables, is completed, on the closing lane's own
columns alone, to a table that clears the batch.

* `jointForm_of_accepts`: the check on the two tables makes its linear form vanish.
* `closeHead_below`, `accRows_cells`, `accStepRead_outside`: the cells that the added rows and
  the step lanes read are none of the closing lane's own columns.
* `acc_clears`: **completeness of the register.**
* `accSetup_clears`: the setup's main message that clears the register, at every batching
  challenge, when each accumulator's two tables have the claim `JointClaim`.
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

section Joint

variable {K E : Type} [Field K] [Field E] [Algebra E K] {κ ν t : ℕ}

/-- **The check makes the form vanish**: the converse of `jointAccepts_of_form`. -/
theorem jointForm_of_accepts {g : K} {w c : Fin (2 ^ κ) → K} {α : Fin ν → K} {μ : K}
    {pos : Fin t → Fin ν → Bool} {s : Fin t → K} {ρ : Fin κ → E} {γ : E}
    (accepts : jointAccepts g w c α μ pos s ρ γ) :
    (∑ m, c m * batchWeights (algebraMap E K γ) (jointForms g α pos (embedPoint ρ)) m +
        ∑ m, w m * -eqVal (cube ((binEquiv κ).symm m)) (embedPoint ρ)) +
      (μ * -algebraMap E K γ + ∑ k : Fin t, s k * -algebraMap E K γ ^ (k.val + 1 + 1)) = 0 := by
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
  rw [message, symbols]
  unfold jointAccepts batchTarget at accepts
  rw [Fin.sum_univ_succ, Fin.sum_univ_succ] at accepts
  simp only [jointTargets, Fin.cons_zero, Fin.cons_succ, Fin.val_zero, Fin.val_succ, pow_zero,
    one_mul, zero_add, pow_one] at accepts
  rw [target] at accepts
  linear_combination accepts

end Joint

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)
  {cap pq : ℕ} {Ds : CircuitKind → SpotDecider (ZMod Q) 4}
  {hq : ∀ kind, (Ds kind).queries = pq}

local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words
local notation "𝐄" => Fq2 Q r
local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐁" => stepShape X h8
local notation "𝐂" => closeCells (stepShape X h8) Z.acc cap Z.accHeight pq 0
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq

/-- The lane's columns of a kind's root, `µ` and `x` are input columns. -/
theorem closeHead_below (kind : CircuitKind) :
    (∀ i, 𝐂.root kind i < 𝐖) ∧ (∀ b, 𝐂.mu kind b < 𝐖) ∧ ∀ j b, 𝐂.x kind j b < 𝐖 := by
  have base := closeKindBase_le (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc kind
  unfold closeKindBlock at base
  refine ⟨fun i => ?_, fun b => ?_, fun j b => ?_⟩
  · have := i.isLt
    change closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 𝐁.w cap Z.accHeight pq kind + cap + cap * 8 +
      i.val < _
    exact Nat.lt_of_lt_of_le (by omega) base
  · have := b.isLt
    change closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 𝐁.w cap Z.accHeight pq kind + cap + cap * 8 +
      Z.acc.digest + b.val < _
    exact Nat.lt_of_lt_of_le (by omega) base
  · have := b.isLt
    have := j.isLt
    change closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 𝐁.w cap Z.accHeight pq kind + cap + cap * 8 +
      Z.acc.digest + 4 + (j.val * 4 + b.val) < _
    exact Nat.lt_of_lt_of_le (by omega) base

/-- **The cells of the rows that a view adds**: a row fixes a cell from `pbase` on, or equates
an input column of the lane with a cell from `fbase` on. -/
theorem accRows_cells (a fbase pbase : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) {row : Row Q}
    (member : row ∈ accRows G Ms lays words Z S hold cap pq Ds hq a fbase pbase V) :
    (∃ c v, row = constRow c v ∧ pbase ≤ c) ∨
      ∃ c c', row = eqRow c c' ∧ c < 𝐖 ∧ fbase ≤ c' := by
  have tie : ∀ kind, row ∈ tieRows X h8 Z cap pq a fbase kind →
      ∃ c c', row = eqRow c c' ∧ c < 𝐖 ∧ fbase ≤ c' := fun kind member => by
    have below := closeHead_below (X := X) (h8 := h8) Z (cap := cap) (pq := pq) kind
    rcases List.mem_append.mp member with root | rest
    · obtain ⟨i, rfl⟩ := List.mem_ofFn.mp root
      exact ⟨_, _, rfl, below.1 i, Nat.le_add_right _ _⟩
    · rcases List.mem_append.mp rest with mu | xs
      · obtain ⟨b, rfl⟩ := List.mem_ofFn.mp mu
        exact ⟨_, _, rfl, below.2.1 b, Nat.le_add_right _ _⟩
      · obtain ⟨j, -, cell⟩ := List.mem_flatMap.mp xs
        obtain ⟨b, rfl⟩ := List.mem_ofFn.mp cell
        exact ⟨_, _, rfl, below.2.2 j b, Nat.le_add_right _ _⟩
  rcases List.mem_append.mp member with positions | ties
  · refine Or.inl ?_
    rcases List.mem_append.mp positions with light | refresh
    · obtain ⟨k, rfl⟩ := List.mem_ofFn.mp light
      exact ⟨_, _, rfl, Nat.le_add_right _ _⟩
    · obtain ⟨k, rfl⟩ := List.mem_ofFn.mp refresh
      exact ⟨_, _, rfl, Nat.le_add_right _ _⟩
  · refine Or.inr ?_
    rcases List.mem_append.mp ties with light | refresh
    · split_ifs at light
      · exact tie .light light
      · cases light
    · split_ifs at refresh
      · exact tie .refresh refresh
      · cases refresh

/-- **A shared step lane reads no column of the closing lane's own**: each cell that a slot
reads is an input column of the closing lane or a cell from `base` on. -/
theorem accStepRead_outside (base stride : ℕ) (kind : CircuitKind) (s : ℕ) (c : Fin (2 ^ ℓz))
    {x : ℕ} (held : stepRead X h8 Z cap pq base stride kind s c = some x) : x < 𝐖 ∨ base ≤ x := by
  have below := closeCells_below (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc kind
  unfold stepRead readAt at held
  split_ifs at held
  · obtain rfl := Option.some.inj held
    refine Or.inl ?_
    split_ifs
    · exact below.1 _
    · exact below.2.2.1
  · obtain rfl := Option.some.inj held
    refine Or.inl ?_
    unfold stepCell
    split_ifs
    · exact below.2.1 _ _
    · exact below.2.2.2.1 _
  · obtain rfl := Option.some.inj held
    exact Or.inr (Nat.le_add_right _ _)

theorem jointRow_other (a fbase : ℕ) (g : Fq4 Q r) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (e : Fin 2) {i : ℕ} (large : 2 ≤ i) (x : ℕ) :
    jointRow G Ms lays words Z S hold cap pq Ds hq a fbase g V e i x = 0 := by
  unfold jointRow
  rw [ite_eq_right (by omega), ite_eq_right (by omega), add_zero]

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q}

/-- **Completeness of the register.** Take a view with the clear check, a first table whose
accumulators are the view's, all of hosted kinds, and a main table `W`, such that in the table
`accTable a fbase first W`

* the closing lane's input cells open (`CloseCellsOpen`) and the rows `accRows` hold: the
  positions' cells hold the drawn positions, and the lane's root, `µ` and `x` of a kind with
  an accumulator are the first table's;
* each slot of a kind's shared step lane has its gate at `1` and holds a step that satisfies
  the kind's system at the public input in its cells, or reads zeros alone;

where the closing lane's own columns end before the step slots, the positions' cells and the
first table's cells, and no term of a kind's CCS is empty. Then some main table that agrees
with `accTable a fbase first W` outside the closing lane's own columns clears the batch of the
view at every batching challenge at which each accumulator's two tables, with the symbols on
the lane's leaves, pass the check `jointAccepts`. -/
theorem acc_clears [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (g : Fq4 Q r) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (clear : RegisterClear G Ms lays words Z S hold Ds V)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz))
    (accs : ∀ kind, V.accs kind =
      (first kind).map fun f => ⟨f.1.claim.α, f.1.claim.τ, f.1.claim.η⟩)
    (hosted : ∀ kind, (first kind).isSome → kindIndex kind < a)
    (own : 𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq V) ≤ base)
    (ownP : 𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq V) ≤ pbase)
    (ownF : 𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq V) ≤ fbase)
    (terms : ∀ kind, ∀ T ∈ ((𝐗).cs kind).terms, T.2 ≠ []) (W : ℕ → ZMod Q)
    (opens : CloseCellsOpen G Ms lays words Z S hold cap pq
      (accPublic G Ms lays words Z S hold pq Ds hq V)
      (tableEnv wVars (accTable a fbase first W)))
    (added : RowsHold (tableEnv wVars (accTable a fbase first W))
      (accRows G Ms lays words Z S hold cap pq Ds hq a fbase pbase V))
    (steps : ∀ kind, ∀ s < cap + 1,
      ((stepGate X h8 Z cap pq kind s).elim 1 (accTable a fbase first W) = 1 ∧
        ((𝐗).cs kind).toSystem.Sat
          (fun c => accTable a fbase first W (stepCell X h8 Z cap pq kind s c))
          (slotWit (accTable a fbase first W) (stepRead X h8 Z cap pq base 2 kind) s)) ∨
      ∀ c, slotVal (accTable a fbase first W) (stepRead X h8 Z cap pq base 2 kind) s c = 0) :
    ∃ W' : ℕ → ZMod Q,
      (∀ x, x < 𝐖 ∨ 𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq V) ≤ x → W' x = accTable a fbase first W x) ∧
      ∀ batch' : 𝐄,
        (∀ kind entry, first kind = some entry →
          jointAccepts g entry.2.1 entry.2.2 entry.1.claim.α entry.1.claim.μ (V.places kind)
            (fun j => accSymbol X h8 Z cap pq (tableEnv wVars (accTable a fbase first W)) kind
              (Fin.cast (hq kind) j)) V.point batch') →
        ∀ j,
          (∀ i < 2 ^ (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            { V with batch := batch' }).n,
            (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            { V with batch := batch' }).residual
              ((accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            { V with batch := batch' }).lane j)
              ((accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            { V with batch := batch' }).columns wVars
                (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W' x))
                (accWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g
              { V with batch := batch' })) i = 0) ∧
          ∀ i < 2 ^ (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            { V with batch := batch' }).n,
            (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            { V with batch := batch' }).residual
              ((accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            { V with batch := batch' }).ccs j)
              ((accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            { V with batch := batch' }).columns wVars
                (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W' x))
                (accWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g
              { V with batch := batch' })) i = 0 := by
  have checked := closeRegisterFC_check (cap := cap) 𝐁 𝐓 Z.acc hT hT2 hX hν hQ hleaves
    (𝐑).scheme.key (accPublic G Ms lays words Z S hold pq Ds hq V)
  have registerOpens := (closeRegisterOpens_iff G Ms lays words Z S hold cap pq hX hc hQ hleaves
    (accPublic G Ms lays words Z S hold pq Ds hq V) clear.2.1
    (fun slot => Nat.lt_of_le_of_lt (clear.2.2 slot) sizes.depth) _).mpr opens
  have blocksEnd : base ≤ 2 ^ wVars := (Nat.le_add_right _ _).trans sizes.blocks
  obtain ⟨W₁, outside, inputs, closeHold⟩ : ∃ W₁ : ℕ → ZMod Q,
      (∀ x, (∀ c, 𝐖 ≤ c → c < 𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq V) → c ≠ x) → W₁ x = accTable a fbase first W x) ∧
      (∀ c < 𝐖, tableEnv wVars W₁ c = tableEnv wVars (accTable a fbase first W) c) ∧
      RowsHold (tableEnv wVars W₁) (closeRows (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2
        (𝐑).scheme.key (accPublic G Ms lays words Z S hold pq Ds hq V)) := rowLane_honest_table
    (closeRegisterFC (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq V)) _ (checked.assume _ le_rfl) id
    (fun c _ b _ same => same)
    (fun c inside => Nat.lt_of_lt_of_le (Nat.lt_of_lt_of_le inside own) blocksEnd)
    (accTable a fbase first W) (checked.pre _ _ le_rfl trivial registerOpens)
  have same : ∀ x, x < 𝐖 ∨ 𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq V) ≤ x → W₁ x = accTable a fbase first W x := fun x place =>
    outside x fun c low high eq => by
      rcases place with h | h <;> omega
  have fixed : accTable a fbase first W₁ = W₁ := funext fun x => by
    by_cases region : fbase ≤ x ∧ x < fbase + firstWidth ℓz a
    · have mine : accTable a fbase first W₁ x = firstCells a first (x - fbase) :=
        ite_eq_left region
      have theirs : accTable a fbase first W x = firstCells a first (x - fbase) :=
        ite_eq_left region
      exact mine.trans (theirs.symm.trans (same x (Or.inr (ownF.trans region.1))).symm)
    · exact ite_eq_right region
  have envSame : ∀ c, c < 𝐖 ∨ 𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq V) ≤ c →
      tableEnv wVars W₁ c = tableEnv wVars (accTable a fbase first W) c := fun c place => by
    unfold tableEnv
    rw [same c place]
  refine ⟨W₁, same, fun batch' joint j => ?_⟩
  rw [fixed]
  have below' := fun kind =>
    closeCells_below (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc kind
  have inside : ∀ {c : ℕ}, c < 𝐖 → c < 2 ^ wVars := fun input =>
    Nat.lt_of_lt_of_le input sizes.inputs
  have kinds : ∀ kind i,
      (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            { V with batch := batch' }).residual
          ((accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            { V with batch := batch' }).lane (AccRegister.member kind))
          ((accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            { V with batch := batch' }).columns wVars (fun x => algebraMap (ZMod Q) 𝐄 (W₁ x))
            (accWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g
              { V with batch := batch' })) i = 0 ∧
        (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            { V with batch := batch' }).residual
          ((accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            { V with batch := batch' }).ccs (AccRegister.member kind))
          ((accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            { V with batch := batch' }).columns wVars (fun x => algebraMap (ZMod Q) 𝐄 (W₁ x))
            (accWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g
              { V with batch := batch' })) i = 0 := by
    intro kind i
    have reads : ∀ s c, slotVal W₁ (stepRead X h8 Z cap pq base 2 kind) s c =
        slotVal (accTable a fbase first W) (stepRead X h8 Z cap pq base 2 kind) s c := by
      intro s c
      unfold slotVal
      rcases held : stepRead X h8 Z cap pq base 2 kind s c with _ | x
      · rfl
      · exact same x ((accStepRead_outside Z base _ kind s c held).imp id own.trans)
    refine cleared_routed (C := (𝐗).cs kind)
      (AccRegister.hosts (fun kind => (𝐗).cs kind) (fun _ => cap + 1)
        (stepRead X h8 Z cap pq base 2)
        (accLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
          { V with batch := batch' })
        (accJoint G Ms lays words Z S hold cap pq Ds hq a fbase g { V with batch := batch' })
        index (RegisterClear G Ms lays words Z S hold Ds { V with batch := batch' }) kind) h8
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
        · exact inside ((below' kind).2.2.2.1 _)) W₁ (terms kind) (fun s real => ?_) i
    rcases steps kind s real with ⟨gate, sat⟩ | idle
    · refine Or.inl ⟨?_, ?_⟩
      · have zero : (stepGate X h8 Z cap pq kind s).elim 1 W₁ =
            (stepGate X h8 Z cap pq kind s).elim 1 (accTable a fbase first W) :=
          reads s ⟨0, by positivity⟩
        exact zero.trans gate
      · have pub : (fun c => W₁ (stepCell X h8 Z cap pq kind s c)) =
            fun c => accTable a fbase first W (stepCell X h8 Z cap pq kind s c) :=
          funext fun c => same _ (Or.inl (by
            unfold stepCell
            split_ifs
            · exact (below' kind).2.1 _ _
            · exact (below' kind).2.2.2.1 _))
        have wit : slotWit W₁ (stepRead X h8 Z cap pq base 2 kind) s =
            slotWit (accTable a fbase first W) (stepRead X h8 Z cap pq base 2 kind) s :=
          funext fun c => reads s c
        exact (congrArg₂ (fun x w => ((𝐗).cs kind).toSystem.Sat x w) pub wit).mpr sat
    · exact Or.inr fun c => (reads s c).trans (idle c)
  have rowsHold : RowsHold
      ((accLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
        { V with batch := batch' }).env wVars W₁)
      (accLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
        { V with batch := batch' }).rows := by
    change RowsHold (tableEnv wVars W₁)
      (closeRows (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key
        (accPublic G Ms lays words Z S hold pq Ds hq V) ++
          accRows G Ms lays words Z S hold cap pq Ds hq a fbase pbase V)
    intro row member
    rcases List.mem_append.mp member with close | extra
    · exact closeHold row close
    · have before := added row extra
      rcases accRows_cells G Ms lays words Z S hold a fbase pbase V extra with
        ⟨c, v, rfl, far⟩ | ⟨c, c', rfl, near, far⟩
      · exact constRow_of ((envSame c (Or.inr (ownP.trans far))).trans (constRow_holds before))
      · exact eqRow_of (((envSame c (Or.inl near)).trans (eqRow_holds before)).trans
          (envSame c' (Or.inr (ownF.trans far))).symm)
  have fits : (accLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
      { V with batch := batch' }).rows.length ≤ 2 ^ (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            { V with batch := batch' }).n := by
    refine Nat.le_trans ?_ (sizes.rows (accPublic G Ms lays words Z S hold pq Ds hq V))
    change List.length (_ ++ _) ≤ _
    rw [List.length_append]
    exact Nat.add_le_add_left (accRows_length G Ms lays words Z S hold cap pq Ds hq _ _ _ V) _
  have symbols : ∀ kind k, accSymbol X h8 Z cap pq (tableEnv wVars W₁) kind k =
      accSymbol X h8 Z cap pq (tableEnv wVars (accTable a fbase first W)) kind k :=
    fun kind k => by
      unfold accSymbol CloseCells.kAt
      simp only [inputs _ (leafColumn_lt Z cap pq kind k _)]
  have weightZero : ∀ kind (e : Fin 2), cubeSum wVars (fun x => algebraMap (ZMod Q) 𝐄 (W₁ x) *
      jointWeight G Ms lays words Z S hold cap pq Ds hq a fbase g { V with batch := batch' }
        kind e x) = 0 := by
    intro kind e
    unfold jointWeight
    rcases held : first kind with _ | entry
    · have none : ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).accs kind =
          none := by
        change V.accs kind = none
        rw [accs kind, held]
        rfl
      rw [none]
      simp only [Option.elim_none, mul_zero, Lib.cubeSum_zero]
    · have hostedKind : kindIndex kind < a := hosted kind (by rw [held]; rfl)
      have some : ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).accs kind =
          some ⟨entry.1.claim.α, entry.1.claim.τ, entry.1.claim.η⟩ := by
        change V.accs kind = _
        rw [accs kind, held]
        rfl
      have addrs : ∀ j b, jointAddr X h8 Z cap pq Ds hq a fbase kind j b < 2 ^ wVars := by
        rintro ((m | m) | (_ | k)) b
        · exact Nat.lt_of_lt_of_le (vecCell_lt hostedKind (by norm_num) m b) sizes.first
        · exact Nat.lt_of_lt_of_le (vecCell_lt hostedKind (by norm_num) m b) sizes.first
        · exact Nat.lt_of_lt_of_le (headCell_inside (ℓz := ℓz) (fbase := fbase) hostedKind
            (o := 4 * 0 + b.val) (by have := b.isLt; omega) 0 (by norm_num)).2 sizes.first
        · exact inside (leafColumn_lt Z cap pq kind _ b)
      have vec : ∀ {which : ℕ} (small : which < 2) (m : Fin (2 ^ ℓz)),
          cellK W₁ (vecCell ℓz fbase which kind m.val) =
            (if which = 0 then entry.2.1 else entry.2.2) m := fun small m => by
        have value := cellK_vec (fbase := fbase) W₁ hostedKind held small m
        rwa [fixed] at value
      have mu : cellK W₁ (headCell ℓz a fbase kind 0) = entry.1.claim.μ := by
        have value := cellK_mu (fbase := fbase) W₁ hostedKind held
        rwa [fixed] at value
      have leaf : ∀ k, cellK W₁ (leafColumn X h8 Z cap pq kind k) =
          accSymbol X h8 Z cap pq (tableEnv wVars (accTable a fbase first W)) kind k :=
        fun k => (cellK_leaf Z sizes.inputs W₁ kind k).trans (symbols kind k)
      have value : ∑ j, cellK W₁ (jointAddr X h8 Z cap pq Ds hq a fbase kind j) *
          jointCoef g entry.1.claim.α (V.places kind) V.point batch' j = 0 := by
        rw [Fintype.sum_sum_type, Fintype.sum_sum_type, Fintype.sum_sum_type]
        simp only [jointAddr, jointCoef, Sum.elim_inl, Sum.elim_inr, Finset.univ_unique,
          Finset.sum_singleton, vec (by norm_num : 0 < 2), vec (by norm_num : 1 < 2), mu, leaf]
        exact jointForm_of_accepts (joint kind entry held)
      rw [some]
      change cubeSum wVars (fun x => algebraMap (ZMod Q) 𝐄 (W₁ x) *
        formWeight ((Fq4.towerBasis (q := Q) (r := r)).coord e)
          (jointAddr X h8 Z cap pq Ds hq a fbase kind)
          (jointCoef g entry.1.claim.α (V.places kind) V.point batch') x) = 0
      rw [cubeSum_formWeight _ _ _ wVars _ addrs, value, map_zero]
  have linear : ∀ (e : Fin 2) (i : ℕ), cubeSum wVars (fun x => algebraMap (ZMod Q) 𝐄 (W₁ x) *
      jointRow G Ms lays words Z S hold cap pq Ds hq a fbase g { V with batch := batch' } e i
        x) = 0 := by
    intro e i
    rcases Nat.lt_or_ge i 2 with small | large
    · obtain ⟨kind, rfl⟩ : ∃ kind, i = kindIndex kind := by
        interval_cases i
        · exact ⟨.light, rfl⟩
        · exact ⟨.refresh, rfl⟩
      simp only [jointRow_kind]
      exact weightZero kind e
    · simp only [jointRow_other G Ms lays words Z S hold a fbase g _ e large, mul_zero,
        Lib.cubeSum_zero]
  change Fin 4 at j
  fin_cases j
  · exact ⟨fun i _ => (kinds .light i).1, fun i _ => (kinds .light i).2⟩
  · exact ⟨fun i _ => (kinds .refresh i).1, fun i _ => (kinds .refresh i).2⟩
  · exact ⟨fun i _ => AccRegister.lane_cleared _ _ _ _ _ _ clear _ _ (by decide) i,
      ((accLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
          { V with batch := batch' }).member_cleared_iff
        (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            { V with batch := batch' })
        (accWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g
              { V with batch := batch' }) (2 : Fin 4) id
        (AccRegister.rows_ccs _ _ _ _ _ _) (AccRegister.rows_known _ _ _ _ _ _)
        (AccRegister.rows_weights _ _ _ _ _ _ _) fits wVars W₁).mpr rowsHold⟩
  · exact ⟨fun i _ => (AccRegister.linear_lane _ _ _ _ _ _ _ wVars _ i).trans (linear 0 i),
      fun i _ => (AccRegister.linear_ccs _ _ _ _ _ _ _ wVars _ i).trans (linear 1 i)⟩

/-- **The setup's main message that clears the register.** At a first message, depths, any
positions and any two challenges, a table as in `acc_clears` at that view, in which each
hosted accumulator's two tables with the symbols on the lane's leaves have the claim
`JointClaim`, is completed to a main message that clears the batch of the setup at every
batching challenge. -/
theorem accSetup_clears [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)
    (f : (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
      long g evaluates two).First) (point : Fin ℓz → 𝐄) (depths : Slots ℕ) (batch : 𝐄)
    (clear : RegisterClear G Ms lays words Z S hold Ds
      (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ depths point batch))
    (own : 𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ depths point batch)) ≤ base)
    (ownP : 𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ depths point batch)) ≤ pbase)
    (ownF : 𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ depths point batch)) ≤ fbase)
    (terms : ∀ kind, ∀ T ∈ ((𝐗).cs kind).terms, T.2 ≠ []) (W : ℕ → ZMod Q)
    (opens : CloseCellsOpen G Ms lays words Z S hold cap pq
      (accPublic G Ms lays words Z S hold pq Ds hq
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ depths point batch))
      (tableEnv wVars (accTable a fbase (hostedFirst a f.2.2.2.1) W)))
    (added : RowsHold (tableEnv wVars (accTable a fbase (hostedFirst a f.2.2.2.1) W))
      (accRows G Ms lays words Z S hold cap pq Ds hq a fbase pbase
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ depths point batch)))
    (steps : ∀ kind, ∀ s < cap + 1,
      ((stepGate X h8 Z cap pq kind s).elim 1 (accTable a fbase (hostedFirst a f.2.2.2.1) W) = 1 ∧
        ((𝐗).cs kind).toSystem.Sat
          (fun c => (accTable a fbase (hostedFirst a f.2.2.2.1) W) (stepCell X h8 Z cap pq kind s c))
          (slotWit (accTable a fbase (hostedFirst a f.2.2.2.1) W) (stepRead X h8 Z cap pq base 2 kind) s)) ∨
      ∀ c, slotVal (accTable a fbase (hostedFirst a f.2.2.2.1) W) (stepRead X h8 Z cap pq base 2 kind) s c = 0)
    (joint : ∀ kind entry, hostedFirst a f.2.2.2.1 kind = some entry →
      JointClaim g ((𝐑).steps kind).step.code entry.2.1 entry.2.2 entry.1.claim.α
        entry.1.claim.μ (pl kind)
        fun j => accSymbol X h8 Z cap pq (tableEnv wVars (accTable a fbase (hostedFirst a f.2.2.2.1) W)) kind (Fin.cast (hq kind) j)) :
    ∃ W' : ℕ → ZMod Q,
      (∀ x, x < 𝐖 ∨ 𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ depths point batch)) ≤ x → W' x = (accTable a fbase (hostedFirst a f.2.2.2.1) W) x) ∧
      ∀ batch', (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ
        hleaves hS long g evaluates two).Clears pl f point (depths, W') batch' := by
  obtain ⟨W', same, cleared⟩ := acc_clears G Ms lays words Z S hold sizes hX hc hν hQ hleaves g
    (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ depths point batch) clear
    (hostedFirst a f.2.2.2.1) (fun _ => rfl) (hostedFirst_hosted a f.2.2.2.1) own ownP ownF terms
    W opens added steps
  exact ⟨W', same, fun batch' => cleared batch' fun kind entry held =>
    jointAccepts_of_claim (evaluates kind) (joint kind entry held) point batch'⟩

end ProtogaLattice.Exec.Circuit.TwoSlotStep

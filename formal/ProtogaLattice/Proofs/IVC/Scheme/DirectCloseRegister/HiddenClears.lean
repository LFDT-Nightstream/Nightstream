import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenWidth
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenCells
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccSetupClears
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenBatch

/-!
# A table whose cells open clears the batch that reads no point

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 14.
`hidden_binds` goes from a cleared batch to the checks of the decoded table. Here is the
converse at the level of the cells, as `acc_clears` for the batch that reads the points: a
table with the first message's points on their cells, whose input cells of the closing lane
open at those points, whose added rows hold, whose step slots hold satisfied steps or zeros,
and whose first table and leaves have the check on each accumulator's two tables, is
completed, on the own columns of the lane with the points on columns alone, to a table that
clears the batch.

* `hiddenForm_of_accepts`: the check on the two tables and the evaluation claim make the form
  without the evaluation claim vanish.
* `accRows_hide`: the rows that a view adds are those of the view without the points.
* `hidden_clears`: **completeness of the batch that reads no point.**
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

/-- **The check and the evaluation claim make the form without the evaluation claim vanish**:
the converse of `jointAccepts_of_hidden`. -/
theorem hiddenForm_of_accepts {g : K} {w c : Fin (2 ^ κ) → K} {α : Fin ν → K} {μ : K}
    {pos : Fin t → Fin ν → Bool} {s : Fin t → K} {ρ : Fin κ → E} {γ : E}
    (accepts : jointAccepts g w c α μ pos s ρ γ)
    (evaluation : ∑ m, c m * powerWeight g α m = μ) :
    (∑ m, c m * batchWeights (algebraMap E K γ) (hiddenForms g pos (embedPoint ρ)) m +
        ∑ m, w m * -eqVal (cube ((binEquiv κ).symm m)) (embedPoint ρ)) +
      (μ * 0 + ∑ k : Fin t, s k * -algebraMap E K γ ^ (k.val + 1 + 1)) = 0 := by
  have zero := jointForm_of_accepts accepts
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
  simp only [forms, mul_add, Finset.sum_add_distrib] at zero
  rw [claim] at zero
  linear_combination zero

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
local notation "𝐇" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq +
  2 * pointBlock (ℓ₀ + ℓ₁) ν

/-- **The rows that a view adds are those of the view without the points.** -/
theorem accRows_hide (a fbase pbase : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) :
    accRows G Ms lays words Z S hold cap pq Ds hq a fbase pbase V.hide =
      accRows G Ms lays words Z S hold cap pq Ds hq a fbase pbase V := by
  unfold accRows
  rw [CompactView.hide_isSome, CompactView.hide_isSome]
  rfl

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q}

/-- **Completeness of the batch that reads no point.** Take a view with the clear check, a
first table whose accumulators are the view's, all of hosted kinds, and a main table `W`, such
that in the table `accTable a fbase first (pointTable 𝐖 first W)`, which has the first
message's points on the cells after the closing lane's input columns,

* the closing lane's input cells open at the view (`CloseCellsOpen`) and the rows `accRows`
  hold;
* each slot of a kind's shared step lane has its gate at `1` and holds a step that satisfies
  the kind's system at the public input in its cells, or reads zeros alone;

where the own columns of the lane with the points on columns end before the step slots, the
positions' cells and the first table's cells, and no term of a kind's CCS is empty. Then some
table that agrees with that table outside those own columns clears the batch of the view
without the points at every batching challenge at which each accumulator's two tables, with
the symbols on the lane's leaves, pass the check `jointAccepts` and have the evaluation
claim. -/
theorem hidden_clears [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : HiddenSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (g : Fq4 Q r) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (clear : RegisterClear G Ms lays words Z S hold Ds V)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz))
    (accs : ∀ kind, V.accs kind =
      (first kind).map fun f => ⟨f.1.claim.α, f.1.claim.τ, f.1.claim.η⟩)
    (hosted : ∀ kind, (first kind).isSome → kindIndex kind < a)
    (own : 𝐇 + hiddenWidth Z cap pq hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq V.hide) ≤ base)
    (ownP : 𝐇 + hiddenWidth Z cap pq hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq V.hide) ≤ pbase)
    (ownF : 𝐇 + hiddenWidth Z cap pq hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq V.hide) ≤ fbase)
    (terms : ∀ kind, ∀ T ∈ ((𝐗).cs kind).terms, T.2 ≠ []) (W : ℕ → ZMod Q)
    (opens : CloseCellsOpen G Ms lays words Z S hold cap pq
      (accPublic G Ms lays words Z S hold pq Ds hq V)
      (tableEnv wVars (accTable a fbase first (pointTable 𝐖 first W))))
    (added : RowsHold (tableEnv wVars (accTable a fbase first (pointTable 𝐖 first W)))
      (accRows G Ms lays words Z S hold cap pq Ds hq a fbase pbase V))
    (steps : ∀ kind, ∀ s < cap + 1,
      ((stepGate X h8 Z cap pq kind s).elim 1 (accTable a fbase first (pointTable 𝐖 first W)) =
          1 ∧
        ((𝐗).cs kind).toSystem.Sat
          (fun c => accTable a fbase first (pointTable 𝐖 first W)
            (stepCell X h8 Z cap pq kind s c))
          (slotWit (accTable a fbase first (pointTable 𝐖 first W))
            (stepRead X h8 Z cap pq base 2 kind) s)) ∨
      ∀ c, slotVal (accTable a fbase first (pointTable 𝐖 first W))
        (stepRead X h8 Z cap pq base 2 kind) s c = 0) :
    ∃ W' : ℕ → ZMod Q,
      (∀ x, x < 𝐇 ∨ 𝐇 + hiddenWidth Z cap pq hT hT2 (𝐑).scheme.key
          (accPublic G Ms lays words Z S hold pq Ds hq V.hide) ≤ x →
        W' x = accTable a fbase first (pointTable 𝐖 first W) x) ∧
      ∀ batch' : 𝐄,
        (∀ kind entry, first kind = some entry →
          jointAccepts g entry.2.1 entry.2.2 entry.1.claim.α entry.1.claim.μ (V.places kind)
              (fun j => accSymbol X h8 Z cap pq
                (tableEnv wVars (accTable a fbase first (pointTable 𝐖 first W))) kind
                (Fin.cast (hq kind) j)) V.point batch' ∧
            ∑ n, entry.2.2 n * powerWeight g entry.1.claim.α n = entry.1.claim.μ) →
        ∀ j,
          (∀ i < 2 ^ (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base
              index ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide).n,
            (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
                ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide).residual
              ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
                ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide).lane j)
              ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
                ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide).columns wVars
                (fun x => algebraMap (ZMod Q) 𝐄 (W' x))
                (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g
                  ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide)) i = 0) ∧
          ∀ i < 2 ^ (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base
              index ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide).n,
            (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
                ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide).residual
              ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
                ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide).ccs j)
              ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
                ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide).columns wVars
                (fun x => algebraMap (ZMod Q) 𝐄 (W' x))
                (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g
                  ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide)) i = 0 := by
  have wide : 𝐖 ≤ 𝐇 := Nat.le_add_right _ _
  have inputsW : 𝐖 ≤ 2 ^ wVars := wide.trans sizes.inputs
  have checked := hiddenRegisterFC_check (X := X) (h8 := h8) Z cap pq hT hT2 hX hν hQ hleaves
    (𝐑).scheme.key (accPublic G Ms lays words Z S hold pq Ds hq V.hide)
  have shownEq : (fun kind => (ClosePublic.revealed X h8 Z cap pq
      (accPublic G Ms lays words Z S hold pq Ds hq V.hide)
      (tableEnv wVars (accTable a fbase first (pointTable 𝐖 first W)))).shown kind) =
      fun kind => (accPublic G Ms lays words Z S hold pq Ds hq V).shown kind :=
    funext fun kind => by
      refine (revealed_shown G Ms lays words Z S hold sizes.inputs sizes.apart V first accs W
        kind).trans ?_
      change _ = (V.accs kind).map _
      rw [accs kind, Option.map_map]
      rfl
  have revealed : ClosePublic.revealed X h8 Z cap pq
      (accPublic G Ms lays words Z S hold pq Ds hq V.hide)
      (tableEnv wVars (accTable a fbase first (pointTable 𝐖 first W))) =
      accPublic G Ms lays words Z S hold pq Ds hq V :=
    congrArg (fun sh => (⟨V.steps, V.z0, V.zn, V.shown, sh,
      fun kind k => V.places kind (Fin.cast (hq kind).symm k)⟩ :
        ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq)) shownEq
  have registerOpens : HiddenRegisterOpens Z cap pq (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq V.hide)
      (tableEnv wVars (accTable a fbase first (pointTable 𝐖 first W))) :=
    (hiddenRegisterOpens_iff G Ms lays words Z S hold cap pq hX hc hQ hleaves
      (accPublic G Ms lays words Z S hold pq Ds hq V.hide) clear.2.1
      (fun slot => Nat.lt_of_le_of_lt (clear.2.2 slot) sizes.depth) _).mpr (by
        rw [revealed]
        exact opens)
  have blocksEnd : base ≤ 2 ^ wVars := (Nat.le_add_right _ _).trans sizes.blocks
  obtain ⟨W₁, outside, inputs, closeHold⟩ : ∃ W₁ : ℕ → ZMod Q,
      (∀ x, (∀ c, 𝐇 ≤ c → c < 𝐇 + hiddenWidth Z cap pq hT hT2 (𝐑).scheme.key
          (accPublic G Ms lays words Z S hold pq Ds hq V.hide) → c ≠ x) →
        W₁ x = accTable a fbase first (pointTable 𝐖 first W) x) ∧
      (∀ c < 𝐇, tableEnv wVars W₁ c =
        tableEnv wVars (accTable a fbase first (pointTable 𝐖 first W)) c) ∧
      RowsHold (tableEnv wVars W₁) (hiddenRows Z cap pq hT hT2 (𝐑).scheme.key
        (accPublic G Ms lays words Z S hold pq Ds hq V.hide)) := rowLane_honest_table
    (hiddenRegisterFC Z cap pq hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq V.hide)) _ (checked.assume _ le_rfl) id
    (fun c _ b _ same => same)
    (fun c inside => Nat.lt_of_lt_of_le (Nat.lt_of_lt_of_le inside own) blocksEnd)
    (accTable a fbase first (pointTable 𝐖 first W))
    (checked.pre _ _ le_rfl trivial registerOpens)
  have same : ∀ x, x < 𝐇 ∨ 𝐇 + hiddenWidth Z cap pq hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq V.hide) ≤ x →
      W₁ x = accTable a fbase first (pointTable 𝐖 first W) x := fun x place =>
    outside x fun c low high eq => by
      rcases place with h | h <;> omega
  have envSame : ∀ c, c < 𝐇 ∨ 𝐇 + hiddenWidth Z cap pq hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq V.hide) ≤ c →
      tableEnv wVars W₁ c =
        tableEnv wVars (accTable a fbase first (pointTable 𝐖 first W)) c := fun c place => by
    unfold tableEnv
    rw [same c place]
  refine ⟨W₁, same, fun batch' joint j => ?_⟩
  have below' := fun kind =>
    closeCells_below (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc kind
  have inside : ∀ {c : ℕ}, c < 𝐖 → c < 2 ^ wVars := fun input =>
    Nat.lt_of_lt_of_le input inputsW
  have kinds : ∀ kind i,
      (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide).residual
          ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide).lane
              (AccRegister.member kind))
          ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide).columns wVars
            (fun x => algebraMap (ZMod Q) 𝐄 (W₁ x))
            (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g
              ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide)) i = 0 ∧
        (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide).residual
          ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide).ccs
              (AccRegister.member kind))
          ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide).columns wVars
            (fun x => algebraMap (ZMod Q) 𝐄 (W₁ x))
            (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g
              ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide)) i = 0 := by
    intro kind i
    have reads : ∀ s c, slotVal W₁ (stepRead X h8 Z cap pq base 2 kind) s c =
        slotVal (accTable a fbase first (pointTable 𝐖 first W))
          (stepRead X h8 Z cap pq base 2 kind) s c := by
      intro s c
      unfold slotVal
      rcases held : stepRead X h8 Z cap pq base 2 kind s c with _ | x
      · rfl
      · exact same x ((accStepRead_outside Z base _ kind s c held).imp
          (fun low => Nat.lt_of_lt_of_le low wide) own.trans)
    refine cleared_routed (C := (𝐗).cs kind)
      (AccRegister.hosts (fun kind => (𝐗).cs kind) (fun _ => cap + 1)
        (stepRead X h8 Z cap pq base 2)
        (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
          ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide)
        (hiddenJoint G Ms lays words Z S hold cap pq Ds hq a fbase g
          ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide)
        index (RegisterClear G Ms lays words Z S hold Ds
          ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide) kind) h8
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
            (stepGate X h8 Z cap pq kind s).elim 1
              (accTable a fbase first (pointTable 𝐖 first W)) :=
          reads s ⟨0, by positivity⟩
        exact zero.trans gate
      · have pub : (fun c => W₁ (stepCell X h8 Z cap pq kind s c)) =
            fun c => accTable a fbase first (pointTable 𝐖 first W)
              (stepCell X h8 Z cap pq kind s c) :=
          funext fun c => same _ (Or.inl (Nat.lt_of_lt_of_le (by
            unfold stepCell
            split_ifs
            · exact (below' kind).2.1 _ _
            · exact (below' kind).2.2.2.1 _) wide))
        have wit : slotWit W₁ (stepRead X h8 Z cap pq base 2 kind) s =
            slotWit (accTable a fbase first (pointTable 𝐖 first W))
              (stepRead X h8 Z cap pq base 2 kind) s :=
          funext fun c => reads s c
        exact (congrArg₂ (fun x w => ((𝐗).cs kind).toSystem.Sat x w) pub wit).mpr sat
    · exact Or.inr fun c => (reads s c).trans (idle c)
  have rowsHold : RowsHold
      ((hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
        ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide).env wVars W₁)
      (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
        ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide).rows := by
    change RowsHold (tableEnv wVars W₁)
      (hiddenRows Z cap pq hT hT2 (𝐑).scheme.key
        (accPublic G Ms lays words Z S hold pq Ds hq V.hide) ++
          accRows G Ms lays words Z S hold cap pq Ds hq a fbase pbase V.hide)
    rw [accRows_hide]
    intro row member
    rcases List.mem_append.mp member with close | extra
    · exact closeHold row close
    · have before := added row extra
      rcases accRows_cells G Ms lays words Z S hold a fbase pbase V extra with
        ⟨c, v, rfl, far⟩ | ⟨c, c', rfl, near, far⟩
      · exact constRow_of ((envSame c (Or.inr (ownP.trans far))).trans (constRow_holds before))
      · exact eqRow_of (((envSame c (Or.inl (Nat.lt_of_lt_of_le near wide))).trans
          (eqRow_holds before)).trans (envSame c' (Or.inr (ownF.trans far))).symm)
  have fits : (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
      ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide).rows.length ≤
      2 ^ (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
        ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide).n := by
    refine Nat.le_trans ?_ (sizes.rows (accPublic G Ms lays words Z S hold pq Ds hq V.hide))
    change List.length (_ ++ _) ≤ _
    rw [List.length_append]
    exact Nat.add_le_add_left (accRows_length G Ms lays words Z S hold cap pq Ds hq _ _ _ _) _
  have symbols : ∀ kind k, accSymbol X h8 Z cap pq (tableEnv wVars W₁) kind k =
      accSymbol X h8 Z cap pq
        (tableEnv wVars (accTable a fbase first (pointTable 𝐖 first W))) kind k :=
    fun kind k => by
      unfold accSymbol CloseCells.kAt
      simp only [inputs _ (Nat.lt_of_lt_of_le (leafColumn_lt Z cap pq kind k _) wide)]
  have weightZero : ∀ kind (e : Fin 2), cubeSum wVars (fun x => algebraMap (ZMod Q) 𝐄 (W₁ x) *
      hiddenWeight G Ms lays words Z S hold cap pq Ds hq a fbase g
        ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide kind e x) = 0 := by
    intro kind e
    unfold hiddenWeight
    rcases held : first kind with _ | entry
    · have none : (({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide).accs
          kind = none := by
        change (V.accs kind).map _ = none
        rw [accs kind, held]
        rfl
      rw [none]
      simp only [Option.elim_none, mul_zero, Lib.cubeSum_zero]
    · have hostedKind : kindIndex kind < a := hosted kind (by rw [held]; rfl)
      have some : (({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide).accs
          kind = some ⟨fun _ => 0, fun _ => 0, entry.1.claim.η⟩ := by
        change (V.accs kind).map _ = _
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
            (if which = 0 then entry.2.1 else entry.2.2) m := fun small m =>
        (cellK_congr fun b => same _ (Or.inr (ownF.trans (by
          unfold vecCell
          exact Nat.le_add_right _ _)))).trans
          (cellK_vec (fbase := fbase) (pointTable 𝐖 first W) hostedKind held small m)
      have mu : cellK W₁ (headCell ℓz a fbase kind 0) = entry.1.claim.μ :=
        (cellK_congr fun b => same _ (Or.inr (ownF.trans (by
          unfold headCell
          exact Nat.le_add_right _ _)))).trans
          (cellK_mu (fbase := fbase) (pointTable 𝐖 first W) hostedKind held)
      have leaf : ∀ k, cellK W₁ (leafColumn X h8 Z cap pq kind k) =
          accSymbol X h8 Z cap pq
            (tableEnv wVars (accTable a fbase first (pointTable 𝐖 first W))) kind k :=
        fun k => (cellK_leaf Z inputsW W₁ kind k).trans (symbols kind k)
      have value : ∑ j, cellK W₁ (jointAddr X h8 Z cap pq Ds hq a fbase kind j) *
          hiddenCoef g (V.places kind) V.point batch' j = 0 := by
        rw [Fintype.sum_sum_type, Fintype.sum_sum_type, Fintype.sum_sum_type]
        simp only [jointAddr, hiddenCoef, Sum.elim_inl, Sum.elim_inr, Finset.univ_unique,
          Finset.sum_singleton, vec (by norm_num : 0 < 2), vec (by norm_num : 1 < 2), mu, leaf]
        exact hiddenForm_of_accepts (joint kind entry held).1 (joint kind entry held).2
      rw [some]
      change cubeSum wVars (fun x => algebraMap (ZMod Q) 𝐄 (W₁ x) *
        formWeight ((Fq4.towerBasis (q := Q) (r := r)).coord e)
          (jointAddr X h8 Z cap pq Ds hq a fbase kind)
          (hiddenCoef g (V.places kind) V.point batch') x) = 0
      rw [cubeSum_formWeight _ _ _ wVars _ addrs, value, map_zero]
  have linear : ∀ (e : Fin 2) (i : ℕ), cubeSum wVars (fun x => algebraMap (ZMod Q) 𝐄 (W₁ x) *
      hiddenJointRow G Ms lays words Z S hold cap pq Ds hq a fbase g
        ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide e i x) = 0 := by
    intro e i
    rcases Nat.lt_or_ge i 2 with small | large
    · obtain ⟨kind, rfl⟩ : ∃ kind, i = kindIndex kind := by
        interval_cases i
        · exact ⟨.light, rfl⟩
        · exact ⟨.refresh, rfl⟩
      simp only [hiddenJointRow_kind]
      exact weightZero kind e
    · have other : ∀ x, hiddenJointRow G Ms lays words Z S hold cap pq Ds hq a fbase g
          ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide e i x = 0 :=
        fun x => by
          unfold hiddenJointRow
          rw [ite_eq_right (by omega), ite_eq_right (by omega), add_zero]
      simp only [other, mul_zero, Lib.cubeSum_zero]
  change Fin 4 at j
  fin_cases j
  · exact ⟨fun i _ => (kinds .light i).1, fun i _ => (kinds .light i).2⟩
  · exact ⟨fun i _ => (kinds .refresh i).1, fun i _ => (kinds .refresh i).2⟩
  · exact ⟨fun i _ => AccRegister.lane_cleared _ _ _ _ _ _ clear _ _ (by decide) i,
      ((hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
          ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide).member_cleared_iff
        (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
          ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide)
        (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g
          ({ V with batch := batch' } : (𝐑).CompactView Ds (Slots ℕ) 𝐄).hide) (2 : Fin 4) id
        (AccRegister.rows_ccs _ _ _ _ _ _) (AccRegister.rows_known _ _ _ _ _ _)
        (AccRegister.rows_weights _ _ _ _ _ _ _) fits wVars W₁).mpr rowsHold⟩
  · exact ⟨fun i _ => (AccRegister.linear_lane _ _ _ _ _ _ _ wVars _ i).trans (linear 0 i),
      fun i _ => (AccRegister.linear_ccs _ _ _ _ _ _ _ wVars _ i).trans (linear 1 i)⟩

end ProtogaLattice.Exec.Circuit.TwoSlotStep

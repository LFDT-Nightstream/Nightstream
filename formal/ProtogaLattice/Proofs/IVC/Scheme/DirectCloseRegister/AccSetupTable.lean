import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccSetup
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinRelabel

/-!
# The setup for a run past its first refresh reads its table below `2^wVars` alone

Decision record: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`, section 1.

The main message of `accSetup` holds a table on `ℕ`. The lane's columns are its first `2^wVars`
cells (`tableEnv`), the step slots and the cells of their public inputs are below `2^wVars`
(`AccSizes`), and the argument's sums run over `2^wVars` cells. So the game does not tell a
table from its first `2^wVars` cells.

* `accTable_cut`: the opened table of a cut main table is the opened table, below `2^wVars`.
* `accSetup_reads`: **the map that cuts the main table at `2^wVars` keeps the body, the depths
  and the table below `2^wVars`** (`DirectCloseCoin.Reads`).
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
  {cap pq : ℕ} {Ds : CircuitKind → SpotDecider (ZMod Q) 4}
  {hq : ∀ kind, (Ds kind).queries = pq}

local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words
local notation "𝐄" => Fq2 Q r
local notation "𝐁" => stepShape X h8
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q}

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- **The opened table of a cut main table is the opened table, below `2^wVars`.** -/
theorem accTable_cut {D m : ℕ} (a fbase wVars : ℕ)
    (first : CircuitKind → Option (AccEntry r D m ν ℓz)) (W : ℕ → ZMod Q) {x : ℕ}
    (below : x < 2 ^ wVars) :
    accTable a fbase first (cutTable wVars W) x = accTable a fbase first W x := by
  unfold accTable
  rw [cutTable_below W below]

private theorem stepRead_below [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (kind : CircuitKind) {s : ℕ} (real : s < cap + 1) (c : Fin (2 ^ ℓz)) {x : ℕ}
    (held : stepRead X h8 Z cap pq base 2 kind s c = some x) : x < 2 ^ wVars := by
  have below := closeCells_below (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc kind
  have inside : ∀ {y : ℕ}, y < 𝐖 → y < 2 ^ wVars := fun input =>
    Nat.lt_of_lt_of_le input sizes.inputs
  unfold stepRead readAt at held
  split_ifs at held
  · obtain rfl := Option.some.inj held
    split_ifs
    · exact inside (below.1 _)
    · exact inside below.2.2.1
  · obtain rfl := Option.some.inj held
    unfold stepCell
    split_ifs
    · exact inside (below.2.1 _ _)
    · exact inside (below.2.2.2.1 _)
  · obtain rfl := Option.some.inj held
    exact slotBlock_lt (by norm_num) sizes.blocks kind real c

private theorem slotWit_cut [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz)) (W : ℕ → ZMod Q)
    (kind : CircuitKind) {s : ℕ} (real : s < cap + 1) :
    slotWit (accTable a fbase first (cutTable wVars W)) (stepRead X h8 Z cap pq base 2 kind) s =
      slotWit (accTable a fbase first W) (stepRead X h8 Z cap pq base 2 kind) s := by
  funext c
  unfold slotWit slotVal
  rcases held : stepRead X h8 Z cap pq base 2 kind s c with _ | x
  · rfl
  · exact accTable_cut a fbase wVars first W
      (stepRead_below G Ms lays words Z S hold sizes kind real c held)

/-- **The map that cuts the main table at `2^wVars` keeps what the game reads**: the body, the
depths, and the opened table below `2^wVars`. So the game of `accSetup` after a main message
is the game after the message with its table cut (`DirectCloseCoin.Reads.after`). -/
theorem accSetup_reads [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0) :
    (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).Reads fun _ m => (m.1, cutTable wVars m.2) := by
  refine ⟨fun f m => ?_, fun _ _ => rfl, fun f m x below => ?_⟩
  · have env : tableEnv wVars (accTable a fbase (hostedFirst a f.2.2.2.1)
          (cutTable wVars m.2)) =
        tableEnv wVars (accTable a fbase (hostedFirst a f.2.2.2.1) m.2) := funext fun c => by
      unfold tableEnv
      split_ifs with below
      · rw [accTable_cut a fbase wVars _ m.2 below]
      · rfl
    show accBody G Ms lays words Z S hold cap pq Ds hq base 2 pbase m.1 _ _ =
      accBody G Ms lays words Z S hold cap pq Ds hq base 2 pbase m.1 _ _
    rw [env]
    unfold accBody registerBody
    have pending : registerPending X h8 Z cap pq base 2
          (tableEnv wVars (accTable a fbase (hostedFirst a f.2.2.2.1) m.2))
          (accTable a fbase (hostedFirst a f.2.2.2.1) (cutTable wVars m.2)) =
        registerPending X h8 Z cap pq base 2
          (tableEnv wVars (accTable a fbase (hostedFirst a f.2.2.2.1) m.2))
          (accTable a fbase (hostedFirst a f.2.2.2.1) m.2) := funext fun kind => by
      unfold registerPending
      congr 3
      funext j
      rw [slotWit_cut G Ms lays words Z S hold sizes _ m.2 kind
        (Nat.lt_succ_of_lt j.isLt)]
    have last : registerLast X h8 Z cap pq base 2
          (tableEnv wVars (accTable a fbase (hostedFirst a f.2.2.2.1) m.2))
          (accTable a fbase (hostedFirst a f.2.2.2.1) (cutTable wVars m.2)) =
        registerLast X h8 Z cap pq base 2
          (tableEnv wVars (accTable a fbase (hostedFirst a f.2.2.2.1) m.2))
          (accTable a fbase (hostedFirst a f.2.2.2.1) m.2) := by
      unfold registerLast
      rw [slotWit_cut G Ms lays words Z S hold sizes _ m.2 _ (Nat.lt_succ_self cap)]
    rw [pending, last]
  · exact congrArg (algebraMap (ZMod Q) 𝐄)
      (accTable_cut a fbase wVars (hostedFirst a f.2.2.2.1) m.2 below)

end ProtogaLattice.Exec.Circuit.TwoSlotStep

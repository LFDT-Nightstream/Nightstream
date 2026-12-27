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

* members `0` and `1`: each kind's shared step lane of `cap + 1` slots (`stepRead`);
* member `2`: the closing lane's rows at the public inputs that the view fixes
  (`registerPublic`), column `c` at the cell `c`;
* the clear check `RegisterClear` of the view: the step count is positive and below `q`, and
  both depths are within the scheme's cap. These are the checks of the clear final verifier
  that belong to no lane. A view that fails them has a batch that no table clears.

**What is decoded.** `registerBody` at the closing lane's columns of the table.

* `RegisterSizes`: what the layout needs of the sizes.
* `registerPublic`, `RegisterClear`, `registerLane`, `registerBatch`, `registerWeights`: the
  batch of a view.
* `registerLane_env`: an input column of the closing lane is its cell.
* `register_binds`: **binding.** A table that clears the batch of a view with no accumulator
  decodes to a main table with `LaneChecked`.
* `tableEnv`, `registerBundle_exists`: the lane's columns in a table, and each kind's bundled
  sum with its true rounds.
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

variable (hT : 0 < Z.acc.arity) (hT2 : 2 * Z.acc.arity ≤ Q)

/-- **The closing lane of a view**, column `c` at the cell `c` of the packed table. -/
def registerLane (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) : RowLane Q :=
  closeLane (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key
    (registerPublic G Ms lays words Z S hold Ds V) id

/-- **The batch of a view**: both kinds' shared step lanes of `cap + 1` slots, the closing
lane, and the clear check. -/
noncomputable def registerBatch (base index : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) :
    DirectBatch 𝐄 3 4 :=
  Register.batch (fun kind => (𝐗).cs kind) (cap + 1) (stepRead X h8 Z cap 0 base)
    (registerLane G Ms lays words Z S hold cap Ds hT hT2 V) index
    (RegisterClear G Ms lays words Z S hold Ds V)

/-- **The weights of the batch of a view.** -/
noncomputable def registerWeights (base : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) :
    Fin 3 → Fin 4 → ℕ → ℕ → 𝐄 :=
  Register.weights (fun kind => (𝐗).cs kind) (cap + 1) (stepRead X h8 Z cap 0 base)
    (registerLane G Ms lays words Z S hold cap Ds hT hT2 V)

/-- **What the layout needs of the sizes**, for a table of `2^wVars` cells with the step slots
from `base` and `index` index variables.

* `inputs`: the closing lane's input columns are cells of the table.
* `blocks`: both kinds' `cap + 1` slots are cells of the table.
* `slots`: the `cap + 1` slots are rows of the batch.
* `rows`: the closing lane's rows are rows of the batch, at every public input.
* `places`, `depth`: the lane's places are within the scheme's cap, which is below `q`. -/
structure RegisterSizes (wVars base index : ℕ) : Prop where
  inputs : 𝐖 ≤ 2 ^ wVars
  blocks : base + 2 * (cap + 1) * 2 ^ ℓz ≤ 2 ^ wVars
  slots : (cap + 1) * 2 ^ (ℓ₀ + ℓ₁) ≤ 2 ^ (ℓ₀ + ℓ₁ + index)
  rows : ∀ P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν 0,
    (closeRows (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key P).length ≤
      2 ^ (ℓ₀ + ℓ₁ + index)
  places : cap ≤ (𝐗).cap
  depth : (𝐗).cap < Q

variable {cap}

/-- A slot's block is inside a table that holds both kinds' `count` slots from `base`. -/
theorem slotBlock_lt {base count wVars : ℕ} (inside : base + 2 * count * 2 ^ ℓz ≤ 2 ^ wVars)
    (kind : CircuitKind) {s : ℕ} (real : s < count) (c : Fin (2 ^ ℓz)) :
    slotBlock ℓz base kind s c < 2 ^ wVars := by
  have place : (2 * s + match kind with
      | .light => 0
      | .refresh => 1) < 2 * count := by
    cases kind <;> simp only <;> omega
  exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left (index_lt place c.isLt) base) inside

variable {Ds} {hT hT2}

/-- **An input column of the closing lane is its cell.** -/
theorem registerLane_env {wVars : ℕ} (inputs : 𝐖 ≤ 2 ^ wVars)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (W : ℕ → ZMod Q) {c : ℕ} (input : c < 𝐖) :
    (registerLane G Ms lays words Z S hold cap Ds hT hT2 V).env wVars W c = ofZ (W c) :=
  ite_eq_left (Nat.lt_of_lt_of_le input inputs)

/-- A cell whose column holds `1` holds `1`. -/
theorem one_of_cell {a : Fin Q} {x : ZMod Q} (cell : a = ofZ x) (one : a = 1) : x = 1 :=
  (toZ_ofZ x).symm.trans ((congrArg toZ (cell.symm.trans one)).trans toZ_one)

/-- **Binding.** A table of cells of `ℤ_q` that clears the batch of a view with no accumulator
decodes to a main table with `LaneChecked`, at the view's statement: the clear check gives the
step count and the depths, the closing lane gives `CloseCellsOpen` (`closeLane_cells`), and
each kind's shared step lane gives the system of every slot whose gate holds `1`
(`SharedLane.sat_routed`). -/
theorem register_binds {wVars base index : ℕ}
    (sizes : RegisterSizes G Ms lays words Z S hold cap hT hT2 wVars base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (absent : ∀ kind, V.accs kind = none)
    (W : ℕ → ZMod Q)
    (cleared : ∀ j,
      (∀ i < 2 ^ (registerBatch G Ms lays words Z S hold cap Ds hT hT2 base index V).n,
        (registerBatch G Ms lays words Z S hold cap Ds hT hT2 base index V).residual
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 base index V).lane j)
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 base index V).columns wVars
            (fun x => algebraMap (ZMod Q) 𝐄 (W x))
            (registerWeights G Ms lays words Z S hold cap Ds hT hT2 base V)) i = 0) ∧
      ∀ i < 2 ^ (registerBatch G Ms lays words Z S hold cap Ds hT hT2 base index V).n,
        (registerBatch G Ms lays words Z S hold cap Ds hT hT2 base index V).residual
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 base index V).ccs j)
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 base index V).columns wVars
            (fun x => algebraMap (ZMod Q) 𝐄 (W x))
            (registerWeights G Ms lays words Z S hold cap Ds hT hT2 base V)) i = 0)
    (paths : ∀ kind, Fin (Ds kind).queries →
      List (Step ((𝐑).steps kind).acc.Digest ((𝐑).steps kind).acc.arity))
    (symbols : ∀ kind, Fin (Ds kind).queries → Fq4 Q r) (batch : 𝐄) :
    LaneChecked (⟨⟨V.steps, V.z0, V.zn, fun _ => none⟩, V.point,
      registerBody G Ms lays words Z S hold cap 0 Ds base V.shown
        ((registerLane G Ms lays words Z S hold cap Ds hT hT2 V).env wVars W) W paths symbols,
      batch⟩ : (𝐑).CloseTranscript Ds 𝐄) := by
  obtain ⟨positive, below, within⟩ : RegisterClear G Ms lays words Z S hold Ds V :=
    Register.clear_of_cleared _ _ _ _ _ _ _ (cleared (2 : Fin 3)).1
  have opens := closeLane_cells G Ms lays words Z S hold hT hT2 hX hc hν hQ hleaves
    (registerPublic G Ms lays words Z S hold Ds V) below
    (fun slot => Nat.lt_of_le_of_lt (within slot) sizes.depth) id
    (registerBatch G Ms lays words Z S hold cap Ds hT hT2 base index V)
    (registerWeights G Ms lays words Z S hold cap Ds hT hT2 base V) (2 : Fin 3) id
    (Register.rows_ccs _ _ _ _ _ _) (Register.rows_known _ _ _ _ _ _)
    (Register.rows_weights _ _ _ _ _ _) (sizes.rows _) wVars W (cleared (2 : Fin 3)).2
  have cell := fun {c : ℕ} (input : c < 𝐖) =>
    registerLane_env G Ms lays words Z S hold (hT := hT) (hT2 := hT2) sizes.inputs V W input
  have below' := fun kind => closeCells_below (cap := cap) (h := Z.accHeight) (tq := 0) 𝐁 Z.acc kind
  have inside : ∀ {c : ℕ}, c < 𝐖 → c < 2 ^ wVars := fun input =>
    Nat.lt_of_lt_of_le input sizes.inputs
  have routed : ∀ kind, ∀ s < cap + 1, (stepGate X h8 Z cap 0 kind s).elim 1 W = 1 →
      ((𝐗).cs kind).toSystem.Sat (fun a => W (stepCell X h8 Z cap 0 kind s a))
        (slotWit W (stepRead X h8 Z cap 0 base kind) s) := fun kind =>
    sat_routed (C := (𝐗).cs kind)
      (Register.hosts (fun kind => (𝐗).cs kind) (cap + 1) (stepRead X h8 Z cap 0 base)
        (registerLane G Ms lays words Z S hold cap Ds hT hT2 V) index
        (RegisterClear G Ms lays words Z S hold Ds V) kind) h8
      (fun s _ x held => by
        obtain rfl := Option.some.inj held
        split_ifs
        · exact inside ((below' kind).1 _)
        · exact inside (below' kind).2.2.1)
      (fun s real c => slotBlock_lt sizes.blocks kind real c)
      (fun s _ a => by
        unfold stepCell
        split_ifs
        · exact inside ((below' kind).2.1 _ _)
        · exact inside ((below' kind).2.2.2.1 _)) W sizes.slots
      (cleared (Register.member kind)).2
  refine registerChecked G Ms lays words Z S hold cap 0 Ds base
    (registerPublic G Ms lays words Z S hold Ds V) _ W sizes.places opens
    (fun kind => by
      change (V.accs kind).map _ = none
      rw [absent]
      rfl) positive below within (fun kind j live => ?_) (fun kind live => ?_) paths symbols
    V.point batch
  · have gate : (stepGate X h8 Z cap 0 kind j.val).elim 1 W = 1 := by
      change W (if h : j.val < cap then 𝐂.live kind ⟨j.val, h⟩ else 𝐂.last kind) = 1
      rw [dite_eq_left j.isLt]
      exact one_of_cell (cell ((below' kind).1 _)) live
    have sat := routed kind j.val (Nat.lt_succ_of_lt j.isLt) gate
    rw [hS]
    refine (congrArg (fun x => ((𝐗).cs kind).toSystem.Sat x _) (funext fun a => ?_)).mp sat
    change W (if h : j.val < cap then 𝐂.pub kind ⟨j.val, h⟩ a else 𝐂.lastPub kind a) = toZ _
    rw [dite_eq_left j.isLt]
    exact (toZ_ofZ _).symm.trans (congrArg toZ (cell ((below' kind).2.1 j a)).symm)
  · have gate : (stepGate X h8 Z cap 0 kind cap).elim 1 W = 1 := by
      change W (if h : cap < cap then 𝐂.live kind ⟨cap, h⟩ else 𝐂.last kind) = 1
      rw [dite_eq_right (lt_irrefl cap)]
      exact one_of_cell (cell (below' kind).2.2.1) live
    have sat := routed kind cap (Nat.lt_succ_self cap) gate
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

variable [DecidableEq (Fq4 Q r)]

/-- **The setup of the game with drawn positions for a run with no hash accumulator**, on any
permutation `O`. The first message is the statement and the main message is both depths and
the packed table. The batch of a view is `registerBatch`, its rounds are encoded with the
linear coefficient left out, and every named value is a lane's column at the sum-check's
point. The setup has no first table, so `bundle_end` and the conclusions of `binds` on the
paths and on the joint claim have nothing to say, and `binds` is `register_binds`. -/
noncomputable def registerSetup {rt wVars base index : ℕ}
    (sizes : RegisterSizes G Ms lays words Z S hold cap hT hT2 wVars base index)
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
  body _ m := registerBody G Ms lays words Z S hold cap 0 Ds base m.1 (tableEnv wVars m.2) m.2
    (fun _ _ => []) fun _ _ => 0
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
  batch := registerBatch G Ms lays words Z S hold cap Ds hT hT2 base index
  weights := registerWeights G Ms lays words Z S hold cap Ds hT hT2 base
  codec _ _ := RoundCodec.derived 7
  degrees _ := Register.degree _ _ _ _ _ _ long
  fits _ := le_rfl
  rounds _ := Nat.le_add_right _ _
  forms V point c e x :=
    mle point fun i => registerWeights G Ms lays words Z S hold cap Ds hT hT2 base V c e i x
  forms_lanes _ _ _ _ _ := rfl
  Named := Fin 3 → Fin 4 → 𝐄
  named_nonempty := ⟨0⟩
  named _ msg := msg
  bundleEnd _ _ _ _ := 0
  bundle_end _ _ _ _ _ _ _ _ present := by cases present
  binds pl f point m batch' rows _ := by
    refine ⟨register_binds G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS
      (CompactView.at pl ⟨f.1, f.2.1, f.2.2, fun _ => none⟩ m.1 point batch') (fun _ => rfl)
      m.2 rows _ _ batch', ?_, ?_⟩ <;>
    · intro kind a w c h
      cases h

end ProtogaLattice.Exec.Circuit.TwoSlotStep

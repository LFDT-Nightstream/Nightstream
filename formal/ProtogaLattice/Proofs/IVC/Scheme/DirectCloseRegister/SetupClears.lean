import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.SetupComplete

/-!
# The register's completeness: a table whose cells open clears the batch

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 11.

`register_binds` goes from a cleared batch to the checks of the decoded table. Here is the
converse at the level of the cells: a table whose input cells of the closing lane open and
whose step slots hold satisfied steps or zeros is completed, on the closing lane's own columns
alone, to a table that clears the batch.

* `zeroRow_holds_iff`: the row `zeroRow c` holds exactly when column `c` is `0`.
* `stepRead_outside`: a shared step lane reads the closing lane's input columns and cells from
  `base` on, and none of the closing lane's own columns.
* `register_clears`: **completeness of the register.**
* `registerSetup_clears`: the setup's main message that clears the register, at every
  batching challenge.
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
  {cap : ℕ} {Ds : CircuitKind → SpotDecider (ZMod Q) 4}

local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words
local notation "𝐄" => Fq2 Q r
local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐁" => stepShape X h8
local notation "𝐂" => closeCells (stepShape X h8) Z.acc cap Z.accHeight 0 0
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight 0

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q} {both : Bool}

open Fin.CommRing in
/-- The row `zeroRow c` holds exactly when column `c` is `0`. -/
theorem zeroRow_holds_iff {c : ℕ} {env : Env Q} : (zeroRow c).Holds env ↔ env c = 0 := by
  refine ⟨zeroRow_holds, fun zero => ?_⟩
  have row : env c * 1 + 0 ^ 7 = 0 := by rw [zero]; ring
  simpa only [Row.Holds, zeroRow, Lin.eval_var, Lin.eval_ofConst] using row

/-- **A shared step lane reads no column of the closing lane's own**: each cell that a slot
reads is an input column of the closing lane or a cell from `base` on. -/
theorem stepRead_outside (base stride : ℕ) (kind : CircuitKind) (s : ℕ) (c : Fin (2 ^ ℓz))
    {x : ℕ} (held : stepRead X h8 Z cap 0 base stride kind s c = some x) : x < 𝐖 ∨ base ≤ x := by
  have below := closeCells_below (cap := cap) (h := Z.accHeight) (tq := 0) 𝐁 Z.acc kind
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

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q} {both : Bool}

/-- **Completeness of the register.** Take a view with the clear check and a table `W` of
cells of `ℤ_q` in which

* the closing lane's input cells open (`CloseCellsOpen`), and in the register of the light
  kind alone the rows `lightOnlyRows` hold;
* each slot of a kind's shared step lane has its gate at `1` and holds a step that satisfies
  the kind's system at the public input in its cells, or reads zeros alone;

where the closing lane's columns end before the step slots and no term of a kind's CCS is
empty. Then some table that agrees with `W` on the closing lane's input columns and from
`base` on clears the batch of the view. -/
theorem register_clears {wVars base index : ℕ}
    (sizes : RegisterSizes G Ms lays words Z S hold cap hT hT2 both wVars base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (clear : RegisterClear G Ms lays words Z S hold Ds V)
    (own : 𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key
      (registerPublic G Ms lays words Z S hold Ds V) ≤ base)
    (terms : ∀ kind, ∀ T ∈ ((𝐗).cs kind).terms, T.2 ≠ []) (W : ℕ → ZMod Q)
    (opens : CloseCellsOpen G Ms lays words Z S hold cap 0
      (registerPublic G Ms lays words Z S hold Ds V) (tableEnv wVars W))
    (single : both = false → RowsHold (tableEnv wVars W) (lightOnlyRows X h8 Z cap))
    (steps : ∀ kind, ∀ s < registerCount cap both kind,
      ((stepGate X h8 Z cap 0 kind s).elim 1 W = 1 ∧
        ((𝐗).cs kind).toSystem.Sat (fun a => W (stepCell X h8 Z cap 0 kind s a))
          (slotWit W (stepRead X h8 Z cap 0 base (registerStride both) kind) s)) ∨
      ∀ c, slotVal W (stepRead X h8 Z cap 0 base (registerStride both) kind) s c = 0) :
    ∃ W' : ℕ → ZMod Q, (∀ x, x < 𝐖 ∨ base ≤ x → W' x = W x) ∧ ∀ j,
      (∀ i < 2 ^ (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).n,
        (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).residual
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).lane j)
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).columns wVars
            (fun x => algebraMap (ZMod Q) 𝐄 (W' x))
            (registerWeights G Ms lays words Z S hold cap Ds hT hT2 both base V)) i = 0) ∧
      ∀ i < 2 ^ (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).n,
        (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).residual
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).ccs j)
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).columns wVars
            (fun x => algebraMap (ZMod Q) 𝐄 (W' x))
            (registerWeights G Ms lays words Z S hold cap Ds hT hT2 both base V)) i = 0 := by
  have checked := closeRegisterFC_check (cap := cap) 𝐁 𝐓 Z.acc hT hT2 hX hν hQ hleaves
    (𝐑).scheme.key (registerPublic G Ms lays words Z S hold Ds V)
  have registerOpens := (closeRegisterOpens_iff G Ms lays words Z S hold cap 0 hX hc hQ hleaves
    (registerPublic G Ms lays words Z S hold Ds V) clear.2.1
    (fun slot => Nat.lt_of_le_of_lt (clear.2.2 slot) sizes.depth) _).mpr opens
  have blocksEnd : base ≤ 2 ^ wVars := (Nat.le_add_right _ _).trans sizes.blocks
  obtain ⟨W', outside, inputs, closeHold⟩ : ∃ W' : ℕ → ZMod Q,
      (∀ x, (∀ a, 𝐖 ≤ a → a < 𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2
        (𝐑).scheme.key (registerPublic G Ms lays words Z S hold Ds V) → a ≠ x) → W' x = W x) ∧
      (∀ a < 𝐖, tableEnv wVars W' a = tableEnv wVars W a) ∧
      RowsHold (tableEnv wVars W') (closeRows (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2
        (𝐑).scheme.key (registerPublic G Ms lays words Z S hold Ds V)) := rowLane_honest_table
    (closeRegisterFC (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key
      (registerPublic G Ms lays words Z S hold Ds V)) _ (checked.assume _ le_rfl) id
    (fun a _ b _ same => same)
    (fun a inside => Nat.lt_of_lt_of_le (Nat.lt_of_lt_of_le inside own) blocksEnd) W
    (checked.pre _ _ le_rfl trivial registerOpens)
  have same : ∀ x, x < 𝐖 ∨ base ≤ x → W' x = W x := fun x place =>
    outside x fun a low high eq => by
      rcases place with h | h <;> omega
  refine ⟨W', same, fun j => ?_⟩
  have below' := fun kind =>
    closeCells_below (cap := cap) (h := Z.accHeight) (tq := 0) 𝐁 Z.acc kind
  have inside : ∀ {c : ℕ}, c < 𝐖 → c < 2 ^ wVars := fun input =>
    Nat.lt_of_lt_of_le input sizes.inputs
  have stride : 0 < registerStride both := by cases both <;> decide
  have counted : ∀ kind, registerCount cap both kind ≤ cap + 1 := fun kind => by
    cases kind
    · exact le_rfl
    · cases both
      · exact Nat.zero_le _
      · exact le_rfl
  have kinds : ∀ kind i,
      (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).residual
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).lane
            (Register.member kind))
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).columns wVars
            (fun x => algebraMap (ZMod Q) 𝐄 (W' x))
            (registerWeights G Ms lays words Z S hold cap Ds hT hT2 both base V)) i = 0 ∧
        (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).residual
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).ccs
            (Register.member kind))
          ((registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).columns wVars
            (fun x => algebraMap (ZMod Q) 𝐄 (W' x))
            (registerWeights G Ms lays words Z S hold cap Ds hT hT2 both base V)) i = 0 := by
    intro kind i
    have reads : ∀ s c, slotVal W' (stepRead X h8 Z cap 0 base (registerStride both) kind) s c =
        slotVal W (stepRead X h8 Z cap 0 base (registerStride both) kind) s c := by
      intro s c
      unfold slotVal
      rcases held : stepRead X h8 Z cap 0 base (registerStride both) kind s c with _ | x
      · rfl
      · exact same x (stepRead_outside Z base _ kind s c held)
    refine cleared_routed (C := (𝐗).cs kind)
      (Register.hosts (fun kind => (𝐗).cs kind) (registerCount cap both)
        (stepRead X h8 Z cap 0 base (registerStride both))
        (registerLane G Ms lays words Z S hold cap Ds hT hT2 both V) index
        (RegisterClear G Ms lays words Z S hold Ds V) kind) h8
      (fun s _ x held => by
        obtain rfl := Option.some.inj held
        split_ifs
        · exact inside ((below' kind).1 _)
        · exact inside (below' kind).2.2.1)
      (fun s real c => slotBlock_lt stride sizes.blocks kind
        (Nat.lt_of_lt_of_le real (counted kind)) c)
      (fun s _ a => by
        unfold stepCell
        split_ifs
        · exact inside ((below' kind).2.1 _ _)
        · exact inside ((below' kind).2.2.2.1 _)) W' (terms kind) (fun s real => ?_) i
    rcases steps kind s real with ⟨gate, sat⟩ | idle
    · refine Or.inl ⟨?_, ?_⟩
      · have zero : (stepGate X h8 Z cap 0 kind s).elim 1 W' =
            (stepGate X h8 Z cap 0 kind s).elim 1 W := reads s ⟨0, by positivity⟩
        exact zero.trans gate
      · have pub : (fun a => W' (stepCell X h8 Z cap 0 kind s a)) =
            fun a => W (stepCell X h8 Z cap 0 kind s a) := funext fun a => same _ (Or.inl (by
          unfold stepCell
          split_ifs
          · exact (below' kind).2.1 _ _
          · exact (below' kind).2.2.2.1 _))
        have wit : slotWit W' (stepRead X h8 Z cap 0 base (registerStride both) kind) s =
            slotWit W (stepRead X h8 Z cap 0 base (registerStride both) kind) s :=
          funext fun c => reads s c
        exact (congrArg₂ (fun x w => ((𝐗).cs kind).toSystem.Sat x w) pub wit).mpr sat
    · exact Or.inr fun c => (reads s c).trans (idle c)
  have rowsHold : RowsHold
      ((registerLane G Ms lays words Z S hold cap Ds hT hT2 both V).env wVars W')
      (registerLane G Ms lays words Z S hold cap Ds hT hT2 both V).rows := by
    change RowsHold (tableEnv wVars W')
      (closeRows (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key
        (registerPublic G Ms lays words Z S hold Ds V) ++
          if both then [] else lightOnlyRows X h8 Z cap)
    intro row member
    rcases List.mem_append.mp member with close | added
    · exact closeHold row close
    · cases both
      · have before := single rfl row added
        have input : ∃ c, c < 𝐖 ∧ row = zeroRow c := by
          rcases List.mem_cons.mp added with first | later
          · refine ⟨_, ?_, first⟩
            change 4 < closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight 0
            unfold closeInputWidth closeLastBase closeSideBase
            omega
          · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp later
            exact ⟨_, (below' .refresh).1 j, rfl⟩
        obtain ⟨c, low, rfl⟩ := input
        exact zeroRow_holds_iff.mpr ((inputs c low).trans (zeroRow_holds_iff.mp before))
      · cases added
  have fits : (registerLane G Ms lays words Z S hold cap Ds hT hT2 both V).rows.length ≤
      2 ^ (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V).n := by
    refine Nat.le_trans ?_ (sizes.rows (registerPublic G Ms lays words Z S hold Ds V))
    change List.length (_ ++ _) ≤ _
    rw [List.length_append]
    refine Nat.add_le_add_left ?_ _
    cases both
    · exact Nat.le_of_eq (by simp [lightOnlyRows])
    · exact Nat.zero_le _
  change Fin 3 at j
  fin_cases j
  · exact ⟨fun i _ => (kinds .light i).1, fun i _ => (kinds .light i).2⟩
  · exact ⟨fun i _ => (kinds .refresh i).1, fun i _ => (kinds .refresh i).2⟩
  · exact ⟨fun i _ => Register.lane_cleared _ _ _ _ _ _ clear _ _ i,
      ((registerLane G Ms lays words Z S hold cap Ds hT hT2 both V).member_cleared_iff
        (registerBatch G Ms lays words Z S hold cap Ds hT hT2 both base index V)
        (registerWeights G Ms lays words Z S hold cap Ds hT hT2 both base V) (2 : Fin 3) id
        (Register.rows_ccs _ _ _ _ _ _) (Register.rows_known _ _ _ _ _ _)
        (Register.rows_weights _ _ _ _ _ _) fits wVars W').mpr rowsHold⟩

/-- **The setup's main message that clears the register.** At a first message, depths, any
positions and any two challenges, a table as in `register_clears` at that view is completed to
a table whose main message clears the batch of the setup at every batching challenge. -/
theorem registerSetup_clears
    {rt wVars base index : ℕ}
    (sizes : RegisterSizes G Ms lays words Z S hold cap hT hT2 both wVars base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (coords : ℕ)
    (coord : Fin coords → Fq4 Q r →ₗ[𝐄] 𝐄)
    (faithful : ∀ x : Fq4 Q r, (∀ i, coord i x = 0) → x = 0) (two : (2 : 𝐄) ≠ 0)
    (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)
    (f : ℕ × (𝐑).types.State × (𝐑).types.State) (point : Fin ℓz → 𝐄) (depths : Slots ℕ)
    (batch : 𝐄)
    (clear : RegisterClear G Ms lays words Z S hold Ds
      (CompactView.at pl ⟨f.1, f.2.1, f.2.2, fun _ => none⟩ depths point batch))
    (own : 𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key
      (registerPublic G Ms lays words Z S hold Ds
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2, fun _ => none⟩ depths point batch)) ≤ base)
    (terms : ∀ kind, ∀ T ∈ ((𝐗).cs kind).terms, T.2 ≠ []) (W : ℕ → ZMod Q)
    (opens : CloseCellsOpen G Ms lays words Z S hold cap 0
      (registerPublic G Ms lays words Z S hold Ds
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2, fun _ => none⟩ depths point batch))
      (tableEnv wVars W))
    (single : both = false → RowsHold (tableEnv wVars W) (lightOnlyRows X h8 Z cap))
    (steps : ∀ kind, ∀ s < registerCount cap both kind,
      ((stepGate X h8 Z cap 0 kind s).elim 1 W = 1 ∧
        ((𝐗).cs kind).toSystem.Sat (fun a => W (stepCell X h8 Z cap 0 kind s a))
          (slotWit W (stepRead X h8 Z cap 0 base (registerStride both) kind) s)) ∨
      ∀ c, slotVal W (stepRead X h8 Z cap 0 base (registerStride both) kind) s c = 0) :
    ∃ W' : ℕ → ZMod Q, (∀ x, x < 𝐖 ∨ base ≤ x → W' x = W x) ∧ ∀ batch',
      (registerSetup G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS long g
        evaluates coords coord faithful two O).Clears pl f point (depths, W') batch' := by
  obtain ⟨W', same, cleared⟩ := register_clears G Ms lays words Z S hold sizes hX hc hν hQ
    hleaves _ clear own terms W opens single steps
  exact ⟨W', same, fun _ => cleared⟩

end ProtogaLattice.Exec.Circuit.TwoSlotStep

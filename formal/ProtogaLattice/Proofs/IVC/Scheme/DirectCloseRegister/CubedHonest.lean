import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.CubedSetup
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HonestClaim
import ProtogaLattice.Proofs.Compression.Fresh.Direct.RegisterCubeCells

/-!
# The honest prover of the register with cube members

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 10.
`registerReduced_clears` takes a table that clears the setup's batch and holds the cubes. Here
that table is built from a clear claim: the honest table of `registerSetup_honest_table` with
the cubes written in the cells of the sparse layout `Register.cubeCell`, which are cells of
`ℤ_q`. The weights of the cube lanes are `cubeAt` of the layout.

The layout's cells start at `cubeBase`, past the closing lane's columns. They end inside the
table, and they are before the step slots or past the `cap + 1` slots of each kind.

* `registerLane_depends`, `registerLane_rows_le`: the closing lane's rows depend on its
  columns, and they are at most its rows at a public input and `cap + 1`.
* `stepRead_hosted`: a hosted slot reads the closing lane's input columns and its block.
* `registerReduced_honest_clears`: **the honest main message with the cubes written clears
  the second register** at each draw.
* `registerReduced_complete`: **completeness of the second game.** It accepts, with
  probability 1, a claim with no hash accumulator that the clear final verifier accepts and
  that fits the register.
-/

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

attribute [local semireducible] Row.DependsBelow in
/-- **The closing lane's rows depend on its input columns and its own.** -/
theorem registerLane_depends (hX : X.sponge = Duplex.v1) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) :
    ∀ row ∈ (registerLane G Ms lays words Z S hold cap Ds hT hT2 both V).rows,
      row.DependsBelow (𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2
        (𝐑).scheme.key (registerPublic G Ms lays words Z S hold Ds V)) := by
  intro row member
  have checked := closeRegisterFC_check (cap := cap) 𝐁 𝐓 Z.acc hT hT2 hX hν hQ hleaves
    (𝐑).scheme.key (registerPublic G Ms lays words Z S hold Ds V)
  have listed : row ∈ closeRows (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2
      (𝐑).scheme.key (registerPublic G Ms lays words Z S hold Ds V) ++
        if both then [] else lightOnlyRows X h8 Z cap := member
  rcases List.mem_append.mp listed with close | added
  · exact (closeRegisterFC (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key
      (registerPublic G Ms lays words Z S hold Ds V)).rows_depend _ (checked.assume _ le_rfl)
      row close
  · cases both
    · have below := closeCells_below (cap := cap) (h := Z.accHeight) (tq := 0) 𝐁 Z.acc .refresh
      have input : ∃ c, c < 𝐖 ∧ row = zeroRow c := by
        rcases List.mem_cons.mp added with first | later
        · refine ⟨_, ?_, first⟩
          change 4 < closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight 0
          unfold closeInputWidth closeLastBase closeSideBase
          omega
        · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp later
          exact ⟨_, below.1 j, rfl⟩
      obtain ⟨c, low, rfl⟩ := input
      exact ⟨Lin.dependsBelow_var (Nat.lt_of_lt_of_le low (Nat.le_add_right _ _)),
        Lin.dependsBelow_ofConst _ _, Lin.dependsBelow_ofConst _ _,
        Lin.dependsBelow_ofConst _ _⟩
    · cases added

/-- **The closing lane has at most its rows at a public input and `cap + 1` more.** -/
theorem registerLane_rows_le (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) :
    (registerLane G Ms lays words Z S hold cap Ds hT hT2 both V).rows.length ≤
      (closeRows (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key
        (registerPublic G Ms lays words Z S hold Ds V)).length + (cap + 1) := by
  change List.length (_ ++ _) ≤ _
  rw [List.length_append]
  refine Nat.add_le_add_left ?_ _
  cases both
  · exact Nat.le_of_eq (by simp [lightOnlyRows])
  · exact Nat.zero_le _

/-- **A hosted slot reads the closing lane's input columns and its own block**, which is
inside the `cap + 1` slots from `base`. -/
theorem stepRead_hosted (base : ℕ) (kind : CircuitKind) {s : ℕ}
    (real : s < registerCount cap both kind) (c : Fin (2 ^ ℓz)) {x : ℕ}
    (held : stepRead X h8 Z cap 0 base (registerStride both) kind s c = some x) :
    x < 𝐖 ∨ base ≤ x ∧ x < base + registerStride both * (cap + 1) * 2 ^ ℓz := by
  have below := closeCells_below (cap := cap) (h := Z.accHeight) (tq := 0) 𝐁 Z.acc kind
  have slots : both = true ∨ kind = .light := by
    cases kind
    · exact Or.inr rfl
    · cases both
      · exact absurd real (Nat.not_lt_zero _)
      · exact Or.inl rfl
  have within : s ≤ cap := by
    cases kind
    · exact Nat.lt_succ_iff.mp real
    · cases both
      · exact absurd real (Nat.not_lt_zero _)
      · exact Nat.lt_succ_iff.mp real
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
    exact Or.inr (slotBlock_hosted ℓz base slots within c)

variable [DecidableEq (Fq4 Q r)]

omit [DecidableEq (Fq4 Q r)] in
/-- **The honest prover's main message with the cubes written clears the second register.**
Take a claim as in `registerSetup_honest_clears`, a bound `rows` on the closing lane's rows,
and cube cells from `cubeBase` that are past the closing lane's columns, inside the table,
and before the step slots or past the `cap + 1` slots of each kind. Then at each draw the
prover has a main message, both depths and a table of cells of `ℤ_q`, that clears the second
register with the layout's weights at every batching challenge, with a transcript that has
true bundled claims and whose clear claim is the claim with each step's witness as its slot
reads it. -/
theorem registerReduced_honest_clears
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
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3)
    (own : ∀ P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν 0,
      𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key P ≤ base)
    (terms : ∀ kind, ∀ T ∈ ((𝐗).cs kind).terms, T.2 ≠ [])
    (claim : (𝐑).DirectCloseClaim Ds) {p : DirectCloseProof (𝐑).types (𝐑).shape
      (SpotOpenings (𝐑).steps Ds)} (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts Ds O claim)
    (fits : ClaimFits G Ms lays words Z S hold cap both claim)
    (rows cubeBase : ℕ)
    (lane : ∀ P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν 0,
      (closeRows (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key P).length +
        (cap + 1) ≤ rows)
    (past : ∀ P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν 0,
      𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key P ≤
        cubeBase)
    (inside : cubeBase + Register.cubeCount (fun kind => (𝐗).cs kind) (registerCount cap both)
      rows ≤ 2 ^ wVars)
    (apart : cubeBase + Register.cubeCount (fun kind => (𝐗).cs kind) (registerCount cap both)
        rows ≤ base ∨
      base + registerStride both * (cap + 1) * 2 ^ ℓz ≤ cubeBase) :
    let setup := registerSetup G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS
      long g evaluates coords coord faithful two O
    let reduced := registerReduced G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS
      long g evaluates coords coord faithful two O short
      (cubeAt (Register.cubeCell (fun kind => (𝐗).cs kind) (registerCount cap both) rows
        cubeBase))
    ∀ (x : SpotCoins Ds) (point : Fin ℓz → 𝐄), ∃ m, ∀ batch,
      reduced.Clears ((𝐑).placesAt Ds x.lists) (claim.steps, claim.z0, claim.zn) point m
          batch ∧
        Bundled (setup.transcript (claim.steps, claim.z0, claim.zn) point m batch) ∧
        (setup.transcript (claim.steps, claim.z0, claim.zn) point m batch).claim =
          routedClaim G Ms lays words Z S hold claim := by
  intro setup reduced x point
  obtain ⟨depths, W, cleared, claimOf⟩ := registerSetup_honest_table G Ms lays words Z S hold
    sizes hX hc hν hQ hleaves hS long g evaluates coords coord faithful two O own terms claim
    proof accepts fits x point
  let V := setup.view ((𝐑).placesAt Ds x.lists) (claim.steps, claim.z0, claim.zn) point
    (depths, W) 0
  let L := registerLane G Ms lays words Z S hold cap Ds hT hT2 both V
  let W' := Register.cubeTable (fun kind => (𝐗).cs kind) (registerCount cap both)
    (stepRead X h8 Z cap 0 base (registerStride both)) L index
    (RegisterClear G Ms lays words Z S hold Ds V) rows cubeBase wVars W
  have depends := registerLane_depends G Ms lays words Z S hold (cap := cap) (hT := hT)
    (hT2 := hT2) (both := both) hX hν hQ hleaves V
  have few : L.rows.length ≤ rows :=
    (registerLane_rows_le G Ms lays words Z S hold V).trans (lane _)
  have unread : ∀ kind, ∀ s < registerCount cap both kind, ∀ c y,
      stepRead X h8 Z cap 0 base (registerStride both) kind s c = some y →
        y < cubeBase ∨ cubeBase + Register.cubeCount (fun kind => (𝐗).cs kind)
          (registerCount cap both) rows ≤ y := fun kind s real c y held => by
    rcases stepRead_hosted Z base kind real c held with low | ⟨from_, upto⟩
    · exact Or.inl (Nat.lt_of_lt_of_le low ((Nat.le_add_right _ _).trans (past
        (registerPublic G Ms lays words Z S hold Ds V))))
    · rcases apart with gap | beyond
      · exact Or.inr (gap.trans from_)
      · exact Or.inl (Nat.lt_of_lt_of_le upto beyond)
  have agrees : ∀ c, c < 𝐖 ∨ base ≤ c ∧ c < base + registerStride both * (cap + 1) * 2 ^ ℓz →
      W' c = W c := fun c place =>
    Register.cubeTable_outside _ _ _ _ _ _ rows cubeBase wVars W (by
      rcases place with low | ⟨from_, upto⟩
      · exact Or.inl (Nat.lt_of_lt_of_le low ((Nat.le_add_right _ _).trans (past
          (registerPublic G Ms lays words Z S hold Ds V))))
      · rcases apart with gap | beyond
        · exact Or.inr (gap.trans from_)
        · exact Or.inl (Nat.lt_of_lt_of_le upto beyond))
  refine ⟨(depths, W'), fun batch => ⟨?_, ?_, claimOf W' agrees batch⟩⟩
  · refine registerReduced_clears G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS long g
      evaluates coords coord faithful two O short _ _ _ point (depths, W') batch ?_ ?_
    · exact Register.cubeTable_cleared (E := 𝐄) (fun kind => (𝐗).cs kind)
        (registerCount cap both) (stepRead X h8 Z cap 0 base (registerStride both)) L index
        (RegisterClear G Ms lays words Z S hold Ds V) (fun _ => rfl) depends (past _) wVars
        unread W (cleared batch)
    · intro t i _
      exact Register.cubeTable_cubes (E := 𝐄) (fun kind => (𝐗).cs kind)
        (registerCount cap both) (stepRead X h8 Z cap 0 base (registerStride both)) L index
        (RegisterClear G Ms lays words Z S hold Ds V) few (fun _ => rfl) depends (past _)
        wVars inside unread W t i
  · intro kind a w c h
    cases h

/-- **Completeness of the second game on the constructed setup.** Take a claim with a final
proof and no hash accumulator that the clear final verifier accepts on `O` and that fits the
register, and cube cells as in `registerReduced_honest_clears`. Then the game of the second
register with the layout's weights accepts with probability 1, under the strategy `ensuring`,
and the clear claim of the accepted transcript is the claim with each step's witness as its
slot reads it. -/
theorem registerReduced_complete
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
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3)
    (own : ∀ P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν 0,
      𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key P ≤ base)
    (terms : ∀ kind, ∀ T ∈ ((𝐗).cs kind).terms, T.2 ≠ [])
    (claim : (𝐑).DirectCloseClaim Ds) {p : DirectCloseProof (𝐑).types (𝐑).shape
      (SpotOpenings (𝐑).steps Ds)} (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts Ds O claim)
    (fits : ClaimFits G Ms lays words Z S hold cap both claim)
    (rows cubeBase : ℕ)
    (lane : ∀ P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν 0,
      (closeRows (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key P).length +
        (cap + 1) ≤ rows)
    (past : ∀ P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν 0,
      𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key P ≤
        cubeBase)
    (inside : cubeBase + Register.cubeCount (fun kind => (𝐗).cs kind) (registerCount cap both)
      rows ≤ 2 ^ wVars)
    (apart : cubeBase + Register.cubeCount (fun kind => (𝐗).cs kind) (registerCount cap both)
        rows ≤ base ∨
      base + registerStride both * (cap + 1) * 2 ^ ℓz ≤ cubeBase) :
    prob (ensuring fun res => ∃ T, res = some T ∧
          T.close.claim = routedClaim G Ms lays words Z S hold claim)
        (registerReduced G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS
      long g evaluates coords coord faithful two O short
      (cubeAt (Register.cubeCell (fun kind => (𝐗).cs kind) (registerCount cap both) rows
        cubeBase))).game
        (fun res => ∃ T, res = some T ∧
          T.close.claim = routedClaim G Ms lays words Z S hold claim) = 1 :=
  DirectCloseCoin.Reduced.game_complete_prob _
    (registerReduced_lossless G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS
      long g evaluates coords coord faithful two O short _)
    (claim.steps, claim.z0, claim.zn) (fun T => T.claim = _)
    (registerReduced_honest_clears G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS long g
      evaluates coords coord faithful two O short own terms claim proof accepts fits rows
      cubeBase lane past inside apart)

end ProtogaLattice.Exec.Circuit.TwoSlotStep

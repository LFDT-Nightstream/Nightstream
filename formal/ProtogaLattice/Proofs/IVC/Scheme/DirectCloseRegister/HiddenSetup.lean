import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenEnds
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSided

/-!
# The register that keeps each accumulator's points committed

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 11. The
register of degree 4 past the first refresh sends each accumulator's `α` and `τ` in the clear,
204 elements of `ℤ_q` an accumulator. Here they stay in the committed table.

* `pointSetup`: **the setup**: `accSetup` whose packed table has the first message's points on
  the cells from the end of the closing lane's input columns (`pointTable`). Its first and
  main messages are `accSetup`'s.
* `hiddenTruth`, `hiddenRound`, `hiddenClaimed`, `hiddenEnd`: the four sums, two for each
  kind: the bundled sum, claimed at `η`, and the evaluation claim, claimed at zero.
* `HiddenNamed`, `hiddenNamed`: the message of named values.
* `hiddenRegister`: **the register** (`DirectCloseCoin.Sided`), of degree 4. Every field that
  the verifier reads is a function of the view without the points (`CompactView.hide`).
* `hiddenRegister_blind`: **the verifier reads no point**: two views that differ in `α` and `τ`
  alone have the same batch, weights, forms, named values, claimed values and ends.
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
  (cap pq : ℕ) (Ds : CircuitKind → SpotDecider (ZMod Q) 4)
  (hq : ∀ kind, (Ds kind).queries = pq)

local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐁" => stepShape X h8
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words
local notation "𝐂" => closeCells (stepShape X h8) Z.acc cap Z.accHeight pq 0
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq
local notation "𝐄" => Fq2 Q r

variable {cap pq Ds hq} {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q}

/-- **The setup of the register that keeps the points committed**, on Poseidon2, hosting the
hash accumulators of the kinds of index below `a`. It is `accSetup` with one change: the
packed table holds each accumulator's `α` and `τ` on the cells from the end of the closing
lane's input columns. The first message, the main message, the opening and the body are those
of `accSetup` on that table. -/
noncomputable def pointSetup [mode : CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0) :
    (𝐑).DirectCloseCoin Ds (Slots ℕ) (Duplex.poseidonZ Q) 𝐄
      (AccPathsBound G Ms lays words Z S hold Ds) where
  First := ℕ × (𝐑).types.State × (𝐑).types.State ×
    (CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz)) ×
    (CircuitKind → (Fin ν → Bool) → Fq4 Q r)
  Main := Slots ℕ × (ℕ → ZMod Q)
  opening f := ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩
  word f := f.2.2.2.2
  body f m := accBody G Ms lays words Z S hold cap pq Ds hq base 2 pbase m.1
    (tableEnv wVars (accTable a fbase (hostedFirst a f.2.2.2.1) (pointTable 𝐖 (hostedFirst a
        f.2.2.2.1) m.2)))
    (accTable a fbase (hostedFirst a f.2.2.2.1) (pointTable 𝐖 (hostedFirst a f.2.2.2.1) m.2))
  shown _ m := m.1
  table f m x := algebraMap (ZMod Q) 𝐄 (accTable a fbase (hostedFirst a f.2.2.2.1) (pointTable 𝐖
      (hostedFirst a f.2.2.2.1) m.2) x)
  generator := g
  evaluates := evaluates
  coords := 2
  coord i := (Fq4.towerBasis (q := Q) (r := r)).coord i
  coord_faithful _ zero := (Module.Basis.forall_coord_eq_zero_iff _).mp zero
  two := two
  degree := 8
  positive := by norm_num
  bundleTruth T kind := (accBundle_exists G Ms lays words Z S hold Ds hS long T kind).choose
  bundleRound T kind :=
    (accBundle_exists G Ms lays words Z S hold Ds hS long T kind).choose_spec.choose
  bundle_rounds T kind :=
    (accBundle_exists G Ms lays words Z S hold Ds hS long T kind).choose_spec.choose_spec.1
  bundle_start T kind acc w c held :=
    ((accBundle_exists G Ms lays words Z S hold Ds hS long T kind).choose_spec.choose_spec.2
      acc w c held).1
  wVars := wVars
  lanes := 8
  values := 4
  batch := accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
  weights := accWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g
  codec _ _ := RoundCodec.derived 7
  degrees _ := AccRegister.degree _ _ _ _ _ _ long
  fits _ := le_rfl
  rounds _ := Nat.le_add_right _ _
  forms := accForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g
  forms_lanes V point j e x :=
    accForms_run G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index g V point
      j e x
  Named := AccNamed r a
  named_nonempty := ⟨0⟩
  named _ msg := accNamed msg
  bundleEnd := accBundleEnd G Ms lays words Z S hold Ds
  bundle_end pl f point m batch' kind at' length present := by
    obtain ⟨entry, held⟩ := Option.isSome_iff_exists.mp present
    have hosted := hostedFirst_hosted a f.2.2.2.1 kind present
    have long' : ℓ₀ + ℓ₁ ≤ at'.length := length ▸ Nat.le_add_right _ _
    refine (((accBundle_exists G Ms lays words Z S hold Ds hS long _
      kind).choose_spec.choose_spec.2 entry.1 entry.2.1 entry.2.2 held).2
        (embed (at'.take (ℓ₀ + ℓ₁))) ?_).trans ?_
    · rw [embed_length, List.length_take]
      exact Nat.min_eq_left long'
    · exact accBundleEnd_eq G Ms lays words Z S hold sizes.first g _
        (hostedFirst a f.2.2.2.1) (fun _ => rfl) (pointTable 𝐖 (hostedFirst a f.2.2.2.1) m.2) kind
            hosted entry held at' long'
  binds pl f point m batch' rows _ :=
    acc_binds G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS g
      (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch')
      (hostedFirst a f.2.2.2.1) (fun _ => rfl) (hostedFirst_hosted a f.2.2.2.1) (pointTable 𝐖
          (hostedFirst a f.2.2.2.1) m.2) rows

variable (cap pq Ds hq) (hT hT2)

/-- **The four sums**: each kind's bundled sum, then each kind's evaluation claim. -/
noncomputable def hiddenTruth (a wVars fbase lo hi tbase : ℕ) (g : Fq4 Q r)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz)) (W : ℕ → ZMod Q) :
    Fin (2 + 2) → List (Fq4 Q r) → Fq4 Q r :=
  Fin.append
    (fun k : Fin 2 => hiddenBundleTruth G Ms lays words Z 𝐖 a wVars fbase lo hi tbase g ycube
      first W (kindAt k.val))
    (fun k : Fin 2 => hiddenEvalTruth 𝐖 (ℓ₀ + ℓ₁) ν ℓz a wVars fbase lo hi tbase g first W
      (kindAt k.val))

/-- **The true round polynomials of the four sums.** -/
noncomputable def hiddenRound (a wVars fbase lo hi tbase : ℕ) (g : Fq4 Q r)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz)) (W : ℕ → ZMod Q) :
    Fin (2 + 2) → List (Fq4 Q r) → Polynomial (Fq4 Q r) :=
  Fin.append
    (fun k : Fin 2 => hiddenBundleRound G Ms lays words Z 𝐖 a wVars fbase lo hi tbase g ycube
      first W (kindAt k.val))
    (fun k : Fin 2 => hiddenEvalRound 𝐖 (ℓ₀ + ℓ₁) ν ℓz a wVars fbase lo hi tbase g first W
      (kindAt k.val))

/-- **The claimed values of the four sums**: each accumulator's `η`, and zero for each
evaluation claim. -/
def hiddenClaimed (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) : Fin (2 + 2) → Fq4 Q r :=
  Fin.append (fun k : Fin 2 => (V.accs (kindAt k.val)).elim 0 fun shown => shown.η) fun _ => 0

/-- **What the four sums end in**, of the named values. -/
noncomputable def hiddenEnd (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (i : Fin (2 + 2))
    (at' : List 𝐄) (named : Fin (8 + (3 + 2) + (2 + (3 + 3))) → Fin 4 → 𝐄) : Fq4 Q r :=
  Fin.append
    (fun k : Fin 2 => hiddenBundleEnd G Ms lays words Z S hold Ds V (kindAt k.val) at' named)
    (fun k : Fin 2 => hiddenEvalEnd G Ms lays words Z S hold Ds V (kindAt k.val) named) i

/-- **The named values that a message holds**: those of the setup past the first refresh, one
of each cube lane and four of each hosted kind's tower lane, four of each tie lane, and four
of each of a hosted kind's three lanes that name the tables of its sums. -/
abbrev HiddenNamed (r a : ℕ) : Type :=
  AccNamed r a × ((Fin 3 → Fq2 Q r) × (Fin a → Fin 4 → Fq2 Q r)) ×
    ((Fin 2 → Fin 4 → Fq2 Q r) × (Fin a → Fin 3 → Fin 4 → Fq2 Q r))

/-- A hosted kind's table lanes in the message, zero for a kind that is not hosted. -/
def leafNamed {a : ℕ} (msg : Fin a → Fin 3 → Fin 4 → Fq2 Q r) (kind : CircuitKind) (t : Fin 3)
    (e : Fin 4) : Fq2 Q r :=
  if hosted : kindIndex kind < a then msg ⟨kindIndex kind, hosted⟩ t e else 0

/-- **The named values of a message**, lane by lane. -/
def hiddenNamed {a : ℕ} (msg : HiddenNamed r a) :
    Fin (8 + (3 + 2) + (2 + (3 + 3))) → Fin 4 → Fq2 Q r :=
  Fin.append
    (Fin.append (accNamed msg.1)
      (Fin.append (fun t (e : Fin 4) => if e = 0 then msg.2.1.1 t else 0)
        fun k (e : Fin 4) => if hosted : k.val < a then msg.2.1.2 ⟨k.val, hosted⟩ e else 0))
    (Fin.append msg.2.2.1 (Fin.append (leafNamed msg.2.2.2 .light) (leafNamed msg.2.2.2 .refresh)))

variable {cap pq Ds hq} {hT hT2}

/-- **The register that keeps each accumulator's points committed**: the batch of degree 4
with the trees of the points, and four sums in its one sum-check. A table that clears the batch
and whose sums start at their claimed values has the lanes' checks, the paths, the check on
each accumulator's two tables and the bundled claims, as `accSetup` binds them. -/
noncomputable def hiddenRegister [mode : CloseMode Z.acc]
    {a wVars fbase pbase base index lo hi tbase : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hidden : HiddenSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (trees : TreeSizes (ℓ₀ + ℓ₁) ν wVars index lo hi tbase)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) :
    (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long
      g evaluates two).Sided where
  lanes := 8 + (3 + 2) + (2 + (3 + 3))
  values := 4
  degree := 3 + 1
  positive := by norm_num
  batch V := hiddenFull G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index lo hi
      tbase V.hide
  weights V := fullWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi
      tbase g cube ycube V.hide
  codec _ _ := RoundCodec.derived 3
  degrees V := hiddenFull_degree G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base
      index lo hi tbase short V.hide
  fits _ := le_rfl
  rounds _ := Nat.le_add_right _ _
  forms V := fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi tbase
      g cube ycube V.hide
  forms_lanes V point j e x :=
    fullForms_lanes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index lo hi
        tbase g cube ycube V.hide point j e x
  Named := HiddenNamed r a
  named_nonempty := ⟨0⟩
  named _ msg := hiddenNamed msg
  claims := 2 + 2
  claimed V := hiddenClaimed G Ms lays words Z S hold Ds V.hide
  sideTruth _ f _ m _ := hiddenTruth G Ms lays words Z cap pq a wVars fbase lo hi tbase g ycube
    (hostedFirst a f.2.2.2.1) (pointTable 𝐖 (hostedFirst a f.2.2.2.1) m.2)
  sideRound _ f _ m _ := hiddenRound G Ms lays words Z cap pq a wVars fbase lo hi tbase g ycube
    (hostedFirst a f.2.2.2.1) (pointTable 𝐖 (hostedFirst a f.2.2.2.1) m.2)
  side_rounds pl f point m batch' i := by
    induction i using Fin.addCases with
    | left k =>
      simp only [hiddenTruth, hiddenRound, Fin.append_left]
      exact hiddenBundle_rounds G Ms lays words Z short 𝐖 a wVars fbase lo hi tbase trees.split g
        ycube _ _ _
    | right k =>
      simp only [hiddenTruth, hiddenRound, Fin.append_right]
      exact hiddenEval_rounds 𝐖 ℓz a wVars fbase lo hi tbase trees.split g _ _ _
  sideEnd V := hiddenEnd G Ms lays words Z S hold Ds V.hide
  side_end pl f point m batch' i at' length := by
    have long' : ℓ₀ + ℓ₁ ≤ at'.length := length ▸ Nat.le_add_right _ _
    induction i using Fin.addCases with
    | left k =>
      simp only [hiddenTruth, hiddenEnd, Fin.append_left]
      exact hiddenBundle_ends G Ms lays words Z S hold hidden.first trees.split g cube ycube
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch')
        (hostedFirst a f.2.2.2.1) (fun _ => rfl) (hostedFirst_hosted a f.2.2.2.1)
        (pointTable 𝐖 (hostedFirst a f.2.2.2.1) m.2) (kindAt k.val) at' long'
    | right k =>
      simp only [hiddenTruth, hiddenEnd, Fin.append_right]
      exact hiddenEval_ends G Ms lays words Z S hold trees.split g cube ycube
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch')
        (hostedFirst a f.2.2.2.1) (fun _ => rfl) (hostedFirst_hosted a f.2.2.2.1)
        (pointTable 𝐖 (hostedFirst a f.2.2.2.1) m.2) (kindAt k.val) at' long'
  binds pl f point m batch' cleared _ starts := by
    have apart : 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ fbase := by
      rw [← pointBlock_eq]
      exact hidden.apart
    have inputs : 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ 2 ^ wVars := by
      rw [← pointBlock_eq]
      exact hidden.inputs
    have hosted := hostedFirst_hosted a f.2.2.2.1
    have whole : HiddenCleared G Ms lays words Z S hold cap pq Ds hq hT hT2 a wVars fbase pbase
        base index lo hi tbase g cube ycube
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch').hide
        (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase (hostedFirst a f.2.2.2.1)
          (pointTable 𝐖 (hostedFirst a f.2.2.2.1) m.2) x)) := cleared
    obtain ⟨lanes, paths, joint⟩ := hidden_binds G Ms lays words Z S hold hidden hX hc hν hQ
      hleaves hS g (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point
          batch')
      (hostedFirst a f.2.2.2.1) (fun _ => rfl) hosted m.2
      (hiddenFull_base G Ms lays words Z S hold whole)
    have tied := hiddenFull_tied G Ms lays words Z S hold trees inputs whole
    refine ⟨lanes, paths, fun kind acc w c held => joint kind acc w c held ?_,
      fun kind acc w c held => ?_⟩
    · have present : (hostedFirst a f.2.2.2.1 kind).isSome :=
        Option.isSome_iff_exists.mpr ⟨_, held⟩
      have start := starts (Fin.natAdd 2 ⟨kindIndex kind, kindIndex_lt_two kind⟩)
      simp only [hiddenTruth, hiddenClaimed, Fin.append_right, kindAt_kindIndex] at start
      have value := hiddenEval_starts trees hidden.first (Or.inl apart) g m.2 (hosted kind present)
        held tied
      exact sub_eq_zero.mp (value.symm.trans start)
    · have present : (hostedFirst a f.2.2.2.1 kind).isSome :=
        Option.isSome_iff_exists.mpr ⟨_, held⟩
      have start := starts (Fin.castAdd 2 ⟨kindIndex kind, kindIndex_lt_two kind⟩)
      simp only [hiddenTruth, hiddenClaimed, Fin.append_left, kindAt_kindIndex] at start
      have towers : ∀ i < 2 ^ (ℓ₀ + ℓ₁), TowerHeld G Ms lays words Z S hold a wVars fbase
          (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch').hide
              ycube
          (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase (hostedFirst a f.2.2.2.1)
            (pointTable 𝐖 (hostedFirst a f.2.2.2.1) m.2) x)) kind i := fun i small => by
        have at_kind : TowerHeld G Ms lays words Z S hold a wVars fbase
            (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point
                batch').hide ycube
            (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase (hostedFirst a f.2.2.2.1)
              (pointTable 𝐖 (hostedFirst a f.2.2.2.1) m.2) x))
            (kindAt (kindIndex kind)) i :=
          hiddenFull_towers G Ms lays words Z S hold whole
            ⟨kindIndex kind, kindIndex_lt_two kind⟩ i
            (lt_of_lt_of_le small (Nat.pow_le_pow_right two_pos (Nat.le_add_right _ _)))
        rwa [kindAt_kindIndex] at at_kind
      have value := hiddenBundle_starts G Ms lays words Z S hold trees hidden.first apart g
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch')
        (hostedFirst a f.2.2.2.1) (fun _ => rfl) m.2 kind (hosted kind present) (acc, w, c) held
        ycube towers tied
      refine (congrArg (fun system => system.bundle acc.claim.τ acc.claim.x w) (hS kind)).trans ?_
      refine value.symm.trans (start.trans ?_)
      change (((CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point
          batch').accs kind).map _).elim 0 _ = _
      change (((hostedFirst a f.2.2.2.1 kind).map _).map _).elim 0 _ = _
      have first : hostedFirst a f.2.2.2.1 kind = some (acc, w, c) := held
      rw [first]
      rfl

/-- **The verifier reads no point.** For two views that are the same without their points,
the register has the same batch, weights, forms, named values, claimed values and ends. Two
views with the same statement, depths, positions, challenges and `η`s are such
(`CompactView.hide_eq`). -/
theorem hiddenRegister_blind [mode : CloseMode Z.acc]
    {a wVars fbase pbase base index lo hi tbase : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hidden : HiddenSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (trees : TreeSizes (ℓ₀ + ℓ₁) ν wVars index lo hi tbase)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) (V V' : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (same : V.hide = V'.hide) :
    let D := hiddenRegister G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX
      hc hν hQ hleaves hS long g evaluates two short cube ycube
    D.batch V = D.batch V' ∧ D.weights V = D.weights V' ∧ D.forms V = D.forms V' ∧
      D.named V = D.named V' ∧ D.claimed V = D.claimed V' ∧ D.sideEnd V = D.sideEnd V' := by
  intro D
  refine ⟨?_, ?_, ?_, rfl, ?_, ?_⟩
  · exact congrArg (hiddenFull G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base
        index lo hi tbase) same
  · exact congrArg (fullWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo
        hi tbase g cube ycube) same
  · exact congrArg (fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi
        tbase g cube ycube) same
  · exact congrArg (hiddenClaimed G Ms lays words Z S hold Ds) same
  · exact congrArg (hiddenEnd G Ms lays words Z S hold Ds) same

end ProtogaLattice.Exec.Circuit.TwoSlotStep

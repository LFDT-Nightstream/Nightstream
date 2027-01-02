import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenSolvedMoved
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.FreeCells
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseFree

/-!
# The setup with committed points on a first message that carries any table

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 21.

A first message of `pointSetup` holds accumulators, and its committed table is their cells.
`TableFirst` is a first message that holds a table of cells of `ℤ_q`, any table, with what is
sent in the clear: the statement, the kinds present with each one's `η`, and the declared
words. `pointFree` reads the setup's first message from it (`cellEntries`): each present
kind's root, `α`, `τ`, `µ`, `x`, message and coefficients are the contents of that kind's
cells of the table. It is a `Groups.Free` of `pointGroups`, so `Solved.freeGame` of
`hiddenSolved` is a game whose first committed table is any table.

* `TableFirst`: **the first message with a table.**
* `pointFree`: **the setup's first message read from it.**
* `pointFree_table_free`: **every table of cells of `ℤ_q` is the first table of a first
  message**, with any statement, kinds, `η`s and words.
* `pointFree_cells_early`: a cell that is read is a cell of `earlyCell`.
* `pointFree_decode_marked`: the setup's first message is read from the marked cells alone.
* `pointFree_decode_honest`: **a table that holds a first message's cells on the marked cells,
  and anything elsewhere, is read as that message.**
* `pointFree_word`: **the declared words are read by no table, no cell and no opening.**
* `hiddenSolved_free_word`: **the verifier's argument does not read them.**
* `hiddenSolved_free_moved_complete_on`: **completeness of the moved register's game on a
  first message with a table**, for any content of the cells that are not read.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Math
open ProtogaLattice.Protocols.HashAccumulation
    ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.RoK ProtogaLattice.RoK.Code
open ProtogaLattice.RoK.HashTree ProtogaLattice.Compression ProtogaLattice.Compression.Lib
open ProtogaLattice.Compression.Game
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

/-- **A first message that holds a table.** `table` is the table committed with the message:
any table of cells of `ℤ_q`. The statement `steps`, `z0`, `zn`, the kinds present with each
one's `η`, and the declared words are sent beside it. -/
structure TableFirst (State : Type) (r ν : ℕ) where
  steps : ℕ
  z0 : State
  zn : State
  present : CircuitKind → Option (Fq4 Q r)
  word : CircuitKind → (Fin ν → Bool) → Fq4 Q r
  table : ℕ → ZMod Q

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
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq
local notation "𝐇" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq +
  2 * pointBlock (ℓ₀ + ℓ₁) ν

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q}

/-- **The setup's first message read from a first message with a table.** The accumulators
are those in the cells of the table (`cellEntries`), for the kinds present, and the cells
read are `freeCell`. The table committed with the message is the image of its table, at every
cell. -/
noncomputable def pointFree [mode : CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (few : a ≤ 2) :
    (pointGroups G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long
      g evaluates two).Free where
  First := TableFirst (𝐑).types.State r ν
  decode f := (f.steps, f.z0, f.zn, cellEntries ℓz a fbase 𝐖 f.present f.table, f.word)
  cells f := freeCell a fbase 𝐖 (ℓ₀ + ℓ₁) ν ℓz Z.acc.digest fun kind => (f.present kind).isSome
  table f x := algebraMap (ZMod Q) 𝐄 (f.table x)
  reads f m x := by
    change algebraMap (ZMod Q) 𝐄 (accTable a fbase
      (hostedFirst a (cellEntries ℓz a fbase 𝐖 f.present f.table))
      (pointTable 𝐖 (hostedFirst a (cellEntries ℓz a fbase 𝐖 f.present f.table)) m.2) x) =
      if freeCell a fbase 𝐖 (ℓ₀ + ℓ₁) ν ℓz Z.acc.digest (fun kind => (f.present kind).isSome) x
        then algebraMap (ZMod Q) 𝐄 (f.table x)
        else if earlyCell a fbase 𝐖 (ℓ₀ + ℓ₁) ν ℓz x then 0 else algebraMap (ZMod Q) 𝐄 (m.2 x)
    unfold freeCell accTable pointTable earlyCell
    by_cases first : fbase ≤ x ∧ x < fbase + firstWidth ℓz a
    · rw [ite_eq_left first, ite_eq_left first, firstCells_free few _ _ (by omega),
        show fbase + (x - fbase) = x by omega]
      by_cases marked : firstMarked ℓz a Z.acc.digest (fun kind => (f.present kind).isSome)
          (x - fbase) = true
      · rw [ite_eq_left marked, ite_eq_left marked]
      · rw [ite_eq_right marked, ite_eq_right marked, ite_eq_left (by simp [first]), map_zero]
    · rw [ite_eq_right first, ite_eq_right first]
      by_cases points : 𝐖 ≤ x ∧ x < 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν
      · rw [ite_eq_left points, ite_eq_left points, pointCells_free _ _ (by omega),
          show 𝐖 + (x - 𝐖) = x by omega]
        by_cases marked : pointMarked a (ℓ₀ + ℓ₁) ν (fun kind => (f.present kind).isSome)
            (x - 𝐖) = true
        · rw [ite_eq_left marked, ite_eq_left marked]
        · rw [ite_eq_right marked, ite_eq_right marked, ite_eq_left (by simp [points]), map_zero]
      · rw [ite_eq_right points, ite_eq_right points]
        simp [first, points]

/-- **Every table of cells of `ℤ_q` is the first table of a first message**, with any
statement, any kinds present with any `η`s, and any declared words. -/
theorem pointFree_table_free [mode : CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (few : a ≤ 2)
    (steps : ℕ) (z0 zn : (𝐑).types.State) (present : CircuitKind → Option (Fq4 Q r))
    (word : CircuitKind → (Fin ν → Bool) → Fq4 Q r) (W : ℕ → ZMod Q) :
    ∃ f : TableFirst (𝐑).types.State r ν,
      f.steps = steps ∧ f.z0 = z0 ∧ f.zn = zn ∧ f.present = present ∧ f.word = word ∧
      (pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two few).table f = fun x => algebraMap (ZMod Q) 𝐄 (W x) :=
  ⟨⟨steps, z0, zn, present, word, W⟩, rfl, rfl, rfl, rfl, rfl, rfl⟩

/-- **A cell that is read is a cell that the setup reads from the first message.** -/
theorem pointFree_cells_early [mode : CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (few : a ≤ 2)
    (f : TableFirst (𝐑).types.State r ν) {x : ℕ}
    (read : (pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two few).cells f x = true) :
    (pointGroups G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long
      g evaluates two).early x = true := by
  change freeCell a fbase 𝐖 (ℓ₀ + ℓ₁) ν ℓz Z.acc.digest (fun kind => (f.present kind).isSome) x =
    true at read
  change earlyCell a fbase 𝐖 (ℓ₀ + ℓ₁) ν ℓz x = true
  unfold freeCell at read
  unfold earlyCell
  by_cases first : fbase ≤ x ∧ x < fbase + firstWidth ℓz a
  · simp [first]
  · rw [ite_eq_right first] at read
    by_cases points : 𝐖 ≤ x ∧ x < 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν
    · simp [points]
    · rw [ite_eq_right points] at read
      cases read

/-- **The setup's first message is read from the marked cells alone.** Two first messages
with one statement, the same kinds and `η`s and the same words, whose tables agree at every
cell that is read, give the setup one first message, when each present kind is hosted and the
first table comes after the points. -/
theorem pointFree_decode_marked [mode : CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (few : a ≤ 2)
    (before : 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ fbase)
    (f : TableFirst (𝐑).types.State r ν) (T : ℕ → ZMod Q)
    (hosted : ∀ kind, (f.present kind).isSome → kindIndex kind < a)
    (same : ∀ x, (pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two few).cells f x = true → f.table x = T x) :
    (pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two few).decode f =
      (pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two few).decode { f with table := T } := by
  change (f.steps, f.z0, f.zn, cellEntries ℓz a fbase 𝐖 f.present f.table, f.word) =
    (f.steps, f.z0, f.zn, cellEntries ℓz a fbase 𝐖 f.present T, f.word)
  rw [cellEntries_marked f.present hosted sizes.digest (Or.inl before) same]

/-- **A table that holds a first message's cells on the cells that are read, and anything
elsewhere, is read as that message.** `first` holds accumulators of hosted kinds. `T` agrees
at each cell that is read with the table of `first`'s cells. Then the first message with the
table `T`, `first`'s kinds and `η`s, is read as the setup's first message with `first`. -/
theorem pointFree_decode_honest [mode : CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (few : a ≤ 2)
    (before : 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ fbase)
    (steps : ℕ) (z0 zn : (𝐑).types.State)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz))
    (word : CircuitKind → (Fin ν → Bool) → Fq4 Q r) (W T : ℕ → ZMod Q)
    (hosted : ∀ kind, (first kind).isSome → kindIndex kind < a)
    (same : ∀ x, freeCell a fbase 𝐖 (ℓ₀ + ℓ₁) ν ℓz Z.acc.digest
        (fun kind => (first kind).isSome) x = true →
      T x = accTable a fbase first (pointTable 𝐖 first W) x) :
    (pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two few).decode
        ⟨steps, z0, zn, fun kind => (first kind).map fun t => t.1.claim.η, word, T⟩ =
      (steps, z0, zn, first, word) := by
  have some : (fun kind => ((first kind).map fun t => t.1.claim.η).isSome) =
      fun kind => (first kind).isSome := funext fun kind => Option.isSome_map
  change (steps, z0, zn,
    cellEntries ℓz a fbase 𝐖 (fun kind => (first kind).map fun t => t.1.claim.η) T, word) = _
  rw [cellEntries_marked (T' := accTable a fbase first (pointTable 𝐖 first W)) _
      (fun kind present => hosted kind (by rwa [Option.isSome_map] at present)) sizes.digest
      (Or.inl before) (fun x read => same x (by rwa [some] at read)),
    cellEntries_honest first W sizes.digest (Or.inl before) hosted]

/-- **The declared words are read by no table, no cell and no opening.** A first message with
other words has the same committed table, the same cells read and the same opening, and gives
the setup the same table and the same body with every main message. The setup's words are the
declared ones. -/
theorem pointFree_word [mode : CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (few : a ≤ 2)
    (f : TableFirst (𝐑).types.State r ν) (word : CircuitKind → (Fin ν → Bool) → Fq4 Q r) :
    (pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two few).table { f with word := word } =
        (pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two few).table f ∧
      (pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two few).cells { f with word := word } =
        (pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two few).cells f ∧
      (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).opening ((pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two few).decode { f with word := word }) =
        (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).opening ((pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two few).decode f) ∧
      (∀ m, (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).table ((pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two few).decode { f with word := word }) m =
          (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).table ((pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two few).decode f) m ∧
        (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).body ((pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two few).decode { f with word := word }) m =
          (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).body ((pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two few).decode f) m) ∧
      (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).word ((pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two few).decode { f with word := word }) = word :=
  ⟨rfl, rfl, rfl, fun _ => ⟨rfl, rfl⟩, rfl⟩


/-- **The verifier's argument does not read the declared words.** At a first message with
other words, the argument of `hiddenSolved` on a first message with a table is the same game:
the same messages, draws, bad sets and checks. -/
theorem hiddenSolved_free_word [mode : CloseMode Z.acc]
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
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) (few : a ≤ 2)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : TableFirst (𝐑).types.State r ν)
    (word : CircuitKind → (Fin ν → Bool) → Fq4 Q r) (point : Fin ℓz → 𝐄)
    (m : Slots ℕ × (ℕ → ZMod Q)) (batch : 𝐄) :
    (hiddenSolved G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν hQ
        hleaves hS long g evaluates two short cube ycube few).freeArgument
        (pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
          long g evaluates two few) pl { f with word := word } point m batch =
      (hiddenSolved G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν hQ
        hleaves hS long g evaluates two short cube ycube few).freeArgument
        (pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
          long g evaluates two few) pl f point m batch :=
  rfl

variable [DecidableEq (Fq4 Q r)]

/-- **Completeness of the game of the moved register on a first message with a table, on a
permutation `O`.** Under the hypotheses of `hiddenSolved_moved_complete_on`, let `T` be any
table of cells of `ℤ_q` that holds, at each cell that is read, the cell of the honest first
message's accumulators. At the other cells `T` is anything. `region` is any set of cells
that holds the cells read, and the committed table is `T` on it. After the first message that
holds `T`, the statement, the kinds of the final proof's accumulators with their `η`s, and
the honest words, the prover is accepted at every challenge by the game of `hiddenSolved` on
the moved setup, with the transcript of `hiddenSolved_moved_complete_on`. -/
theorem hiddenSolved_free_moved_complete_on [CloseMode Z.acc]
    {a wVars fbase pbase base index lo hi tbase rows cubeBase : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hidden : HiddenSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (trees : TreeSizes (ℓ₀ + ℓ₁) ν wVars index lo hi tbase)
    (map : CellMap G Ms lays words Z cap pq a wVars fbase pbase base lo hi tbase rows cubeBase)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (cubed : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (few : a ≤ 2)
    (nodes : Function.Injective fun j : Fin (2 ^ ℓz) => g ^ j.val)
    (own : ∀ P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq,
      𝐇 + hiddenWidth Z cap pq hT hT2 (𝐑).scheme.key P ≤ pbase)
    (lane : ∀ V : (𝐑).CompactView Ds (Slots ℕ) 𝐄,
      (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V).rows.length ≤
        rows)
    (queries : pbase + 2 * pq ≤ base) (blocks : base + 2 * (cap + 1) * 2 ^ ℓz ≤ fbase)
    (terms : ∀ kind, ∀ T ∈ ((𝐗).cs kind).terms, T.2 ≠ [])
    (σ : Equiv.Perm ℕ) (within : ∀ x, σ x < 2 ^ wVars ↔ x < 2 ^ wVars)
    (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4)
    (same : CloseMode.Hashed Z.acc (O = Duplex.poseidonZ Q))
    (claim : (𝐑).DirectCloseClaim Ds) {p : DirectCloseProof (𝐑).types (𝐑).shape
      (SpotOpenings (𝐑).steps Ds)} (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts Ds (O) claim)
    (fits : AccClaimFitsOn G Ms lays words Z S hold cap a O claim) (region : ℕ → Bool)
    (covers : ∀ f x, ((pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν
      hQ hleaves hS long g evaluates two few).moved σ within).cells f x = true → region x = true)
    (T : ℕ → ZMod Q)
    (held : ∀ x, freeCell a fbase 𝐖 (ℓ₀ + ℓ₁) ν ℓz Z.acc.digest
        (fun kind => (accEntries G Ms lays words Z S hold g p.close kind).isSome) x = true →
      T x = accTable a fbase (accEntries G Ms lays words Z S hold g p.close)
        (pointTable 𝐖 (accEntries G Ms lays words Z S hold g p.close) 0) x) :
    CanEnsure (((hiddenSolved G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees
      hX hc hν hQ hleaves hS long g evaluates two cubed
      (cubeAt (Register.cubeCell (fun kind => (𝐗).cs kind) (fun _ => cap + 1) rows cubeBase))
      (hiddenCube G Ms lays words Z cap rows cubeBase) few).moved σ within).freeAfter
        (((pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
          long g evaluates two few).moved σ within).within region covers)
        (⟨claim.steps, claim.z0, claim.zn,
          fun kind => (accEntries G Ms lays words Z S hold g p.close kind).map fun t =>
            t.1.claim.η,
          accWords G Ms lays words Z S hold p.close, T⟩ : TableFirst (𝐑).types.State r ν))
        fun res =>
        ∃ T, res = some T ∧
      T.close.claim = routedClaim G Ms lays words Z S hold
        (coinClaim G Ms lays words Z S hold O T.coins.lists claim) ∧
      T.word = accWords G Ms lays words Z S hold p.close ∧
      (𝐑).DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧
      SpotChecked T ∧ PathsHashOn O T.close ∧
      ∀ O', AccOpensOn G Ms lays words Z S hold O O' p.close → PathsHashOn O' T.close := by
  have before : 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ fbase := pointBlock_eq (ℓ₀ + ℓ₁) ν ▸ hidden.apart
  have decoded : (((pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ
      hleaves hS long g evaluates two few).moved σ within).within region covers).decode
        ⟨claim.steps, claim.z0, claim.zn,
          fun kind => (accEntries G Ms lays words Z S hold g p.close kind).map fun t =>
            t.1.claim.η,
          accWords G Ms lays words Z S hold p.close, T⟩ =
      (claim.steps, claim.z0, claim.zn, accEntries G Ms lays words Z S hold g p.close,
        accWords G Ms lays words Z S hold p.close) :=
    pointFree_decode_honest G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX
    hc hν hQ hleaves hS long g evaluates two few before claim.steps claim.z0 claim.zn
    (accEntries G Ms lays words Z S hold g p.close) (accWords G Ms lays words Z S hold p.close) 0
    T (fun kind present => by
      by_contra out
      rw [accEntries, (fits p proof).2.1 kind out] at present
      cases present) held
  refine (DirectCloseCoin.Solved.free_moved_after_complete_coins
    (D := hiddenSolved G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν
      hQ hleaves hS long g evaluates two cubed
      (cubeAt (Register.cubeCell (fun kind => (𝐗).cs kind) (fun _ => cap + 1) rows cubeBase))
      (hiddenCube G Ms lays words Z cap rows cubeBase) few)
    (hiddenSolved_lossless G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX
      hc hν hQ hleaves hS long g evaluates two cubed _ _ few)
    (((pointFree G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long
      g evaluates two few).moved σ within).within region covers)
    (⟨claim.steps, claim.z0, claim.zn,
      fun kind => (accEntries G Ms lays words Z S hold g p.close kind).map fun t => t.1.claim.η,
      accWords G Ms lays words Z S hold p.close, T⟩ : TableFirst (𝐑).types.State r ν)
    (fun T => T.close.claim = routedClaim G Ms lays words Z S hold
        (coinClaim G Ms lays words Z S hold O T.coins.lists claim) ∧
      T.word = accWords G Ms lays words Z S hold p.close ∧
      (𝐑).DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧
      SpotChecked T ∧ PathsHashOn O T.close ∧
      ∀ O', AccOpensOn G Ms lays words Z S hold O O' p.close → PathsHashOn O' T.close)
    ?_ :)
  rw [decoded]
  intro x point
  obtain ⟨m, each⟩ := hiddenRegister_honest_at_on G Ms lays words Z S hold sizes hidden trees map
      hX hc hν hQ
    hleaves hS long g evaluates two cubed nodes own lane queries blocks terms O same
    claim proof accepts fits ((𝐑).placesAt Ds x.lists) point
  refine ⟨m, fun batch => ⟨(hiddenSolved_clears G Ms lays words Z S hold sizes hidden trees hX hc
    hν hQ hleaves hS long g evaluates two cubed _ _ few _ _ point m batch).mpr (each batch).1,
    (each batch).2.1, (each batch).2.2.1, rfl, ?_, ?_,
    (each batch).2.2.2.1, (each batch).2.2.2.2⟩⟩
  · exact (each batch).2.2.1.symm ▸ coinClaim_relaxed G Ms lays words Z S hold hleaves hS _ claim
      accepts (fun p' held => (fits p' held).2.2) x.lists
  · intro kind inst w c entry far
    have word := accWords_entry G Ms lays words Z S hold g p.close a kind entry
    have same : accWords G Ms lays words Z S hold p.close kind =
        ((𝐑).steps kind).step.code.encode w := word
    change _ < hammingDist (accWords G Ms lays words Z S hold p.close kind) _ at far
    rw [same, hammingDist_self] at far
    exact absurd far (Nat.not_lt_zero _)

end ProtogaLattice.Exec.Circuit.TwoSlotStep

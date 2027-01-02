import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccCubedSide
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccSetupComplete

/-!
# The second register past the first refresh: one sum-check of degree 4

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 8. The
extension `accCubes` of the setup past the first refresh, with the sums `accCubedTruth` of the
bundled claims, is a second register `DirectCloseCoin.Reduced` on the setup's two tables. Its
batch has rows of degree at most 3 and each bundled sum has rounds of degree at most 4, so the
one sum-check has degree 4 and a round's message is 4 elements where the setup's is 8.

* `towerColumn`, `TowerHeld`: a tower member's columns on a table, and that its two rows
  vanish at a row.
* `accSide`: **the sums of the bundled claims**, with the encoding of 4 elements a round.
* `accReduced`: **the second register.**
* `accReduced_lossless`: **its encodings lose nothing.**
* `accReduced_clears`: a table that clears the setup's batch and holds the cubes clears the
  second register.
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

/-- **Value `e` of a kind's tower member at row `i`** on the table `T`: its known part and the
table against its weights. -/
noncomputable def towerColumn (a wVars fbase : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) (T : ℕ → 𝐄) (kind : CircuitKind) (e : Fin 4)
    (i : ℕ) : 𝐄 :=
  towerKnown G Ms lays words Z S hold Ds a V kind (some e) i +
    cubeSum wVars fun x => T x * towerWeights G Ms lays words Z S hold Ds a fbase V ycube kind e i x

/-- **A kind's tower member holds its cube at row `i`**: its two rows vanish, so the value
`Y_i` of its columns `2` and `3` is the cube of the value `D_i` of its columns `0` and `1`. -/
def TowerHeld (a wVars fbase : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) (T : ℕ → 𝐄) (kind : CircuitKind) (i : ℕ) : Prop :=
  towerColumn G Ms lays words Z S hold a wVars fbase V ycube T kind 2 i -
      (towerColumn G Ms lays words Z S hold a wVars fbase V ycube T kind 0 i ^ 3 +
        3 * Fq2.root * (towerColumn G Ms lays words Z S hold a wVars fbase V ycube T kind 0 i *
          towerColumn G Ms lays words Z S hold a wVars fbase V ycube T kind 1 i ^ 2)) = 0 ∧
    towerColumn G Ms lays words Z S hold a wVars fbase V ycube T kind 3 i -
      (3 * (towerColumn G Ms lays words Z S hold a wVars fbase V ycube T kind 0 i ^ 2 *
          towerColumn G Ms lays words Z S hold a wVars fbase V ycube T kind 1 i) +
        Fq2.root * towerColumn G Ms lays words Z S hold a wVars fbase V ycube T kind 1 i ^ 3) = 0

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q}

/-- **A table that clears the extended batch holds each tower member's cube** at every row. -/
theorem accCubes_towerHeld
    [mode : CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)
    (f : (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).First) (point : Fin ℓz → 𝐄)
    (m : (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).Main) (batch' : 𝐄)
    (cleared : ∀ j, (∀ i < 2 ^ ((accCubes G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two short cube ycube).batch ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch')).n,
        ((accCubes G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two short cube ycube).batch ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch')).residual
          (((accCubes G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two short cube ycube).batch ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch')).lane j)
          (((accCubes G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two short cube ycube).batch ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch')).columns wVars ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).table f m)
            ((accCubes G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two short cube ycube).weights ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch'))) i = 0) ∧
      ∀ i < 2 ^ ((accCubes G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two short cube ycube).batch ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch')).n,
        ((accCubes G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two short cube ycube).batch ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch')).residual
          (((accCubes G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two short cube ycube).batch ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch')).ccs j)
          (((accCubes G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two short cube ycube).batch ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch')).columns wVars ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).table f m)
            ((accCubes G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two short cube ycube).weights ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch'))) i = 0)
    (k : Fin 2) (i : ℕ) (row : i < 2 ^ (ℓ₀ + ℓ₁ + index)) :
    TowerHeld G Ms lays words Z S hold a wVars fbase
      ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch') ycube
      ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).table f m) (kindAt k.val) i :=
  AccRegister.towerCubes_held (fun kind => (𝐗).cs kind) (fun _ => cap + 1)
    (stepRead X h8 Z cap pq base 2)
    (accLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
      ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch')) index
    (RegisterClear G Ms lays words Z S hold Ds
      ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch')) Fq2.root
    (fun k => towerKnown G Ms lays words Z S hold Ds a
      ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch') (kindAt k.val)) (3 + 1) wVars
    ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).table f m)
    ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).weights ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch'))
    (cubeCells cube)
    (fun k => towerWeights G Ms lays words Z S hold Ds a fbase
      ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch') ycube (kindAt k.val)) k i
    ((cleared (Fin.natAdd 4 (Fin.natAdd 3 k))).1 i row)
    ((cleared (Fin.natAdd 4 (Fin.natAdd 3 k))).2 i row)

/-- **The sums of the bundled claims past the first refresh**: each hosted kind's bundled sum
with its committed cubes, whose rounds have degree 4, with the encoding of 4 elements a
round. -/
noncomputable def accSide
    [mode : CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) :
    (accCubes G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two short cube ycube).Side :=
  DirectCloseCoin.Extra.Side.derived _
    (fun _ f _ m _ kind =>
      accCubedTruth G Ms lays words Z a wVars fbase ycube (hostedFirst a f.2.2.2.1) m.2 kind)
    (fun _ f _ m _ kind =>
      accCubedRound G Ms lays words Z a wVars fbase ycube (hostedFirst a f.2.2.2.1) m.2 kind)
    (fun _ f _ m _ kind =>
      accCubed_rounds G Ms lays words Z short a wVars fbase ycube (hostedFirst a f.2.2.2.1) m.2
        kind)
    (fun V kind at' named => accCubedEnd G Ms lays words Z S hold V kind at' named)
    (fun pl f point m batch' kind at' length present => by
      obtain ⟨entry', held⟩ := Option.isSome_iff_exists.mp present
      have hosted := hostedFirst_hosted a f.2.2.2.1 kind present
      have long' : ℓ₀ + ℓ₁ ≤ at'.length := length ▸ Nat.le_add_right _ _
      exact accCubed_ends G Ms lays words Z S hold sizes.first g
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch')
        (hostedFirst a f.2.2.2.1) (fun _ => rfl) m.2 kind hosted entry' held at' long' cube
        ycube)
    (fun pl f point m batch' cleared kind acc w c held => by
      have present : (hostedFirst a f.2.2.2.1 kind).isSome :=
        Option.isSome_iff_exists.mpr ⟨_, held⟩
      have hosted := hostedFirst_hosted a f.2.2.2.1 kind present
      have towers : ∀ i, i < 2 ^ (ℓ₀ + ℓ₁) → TowerHeld G Ms lays words Z S hold a wVars fbase
          (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch')
          ycube (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase (hostedFirst a f.2.2.2.1) m.2 x))
          kind i := fun i small => by
        have at_kind : TowerHeld G Ms lays words Z S hold a wVars fbase
            (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch')
            ycube
            (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase (hostedFirst a f.2.2.2.1) m.2 x))
            (kindAt (kindIndex kind)) i :=
          accCubes_towerHeld G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ
            hleaves hS long g evaluates two short cube ycube pl f point m batch' cleared
            ⟨kindIndex kind, kindIndex_lt_two kind⟩ i
            (lt_of_lt_of_le small (Nat.pow_le_pow_right two_pos (Nat.le_add_right _ _)))
        rwa [kindAt_kindIndex] at at_kind
      refine Eq.trans ?_ (congrArg (fun system => system.bundle acc.claim.τ acc.claim.x w)
        (hS kind).symm)
      exact accCubed_starts G Ms lays words Z S hold sizes.first
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch')
        (hostedFirst a f.2.2.2.1) (fun _ => rfl) m.2 kind hosted (acc, w, c) held ycube
        (towerColumn G Ms lays words Z S hold a wVars fbase
          (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch')
          ycube (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase (hostedFirst a f.2.2.2.1) m.2 x))
          kind)
        (fun _ _ => rfl) (fun i small => (towers i small).1) fun i small => (towers i small).2)

/-- **The second register past the first refresh**: the batch with cube and tower members,
and one sum-check of degree 4 whose round sends 4 elements. -/
noncomputable def accReduced
    [mode : CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) :
    (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).Reduced :=
  (accCubes G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two short cube ycube).reduced
    (accSide G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two short cube ycube)

/-- **The second register's encodings lose nothing**: a message of 4 elements holds each true
round polynomial of the batch and the sums, and the messages of named values hold the table's
true values. -/
theorem accReduced_lossless
    [mode : CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) :
    (accReduced G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two short cube ycube).Lossless :=
  DirectCloseCoin.Extra.derived_lossless _ _ (fun _ _ => rfl)
    (accSetup_lossless G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves
      hS long g evaluates two)
    (accCubes_names G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two short cube ycube)

/-- **A table that clears the setup's batch and holds the cubes clears the second register.**
The cubes are held when, at every row of the batch, the table against the weights `cube t` is
the cube of value `3` of member `t`, and each tower member holds its cube. -/
theorem accReduced_clears
    [mode : CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)
    (f : (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).First) (point : Fin ℓz → 𝐄)
    (m : (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).Main) (batch' : 𝐄)
    (cleared : (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).Clears pl f point m batch')
    (cubes : ∀ (t : Fin 3) (i : ℕ), i < 2 ^ (ℓ₀ + ℓ₁ + index) →
      (cubeSum wVars fun z => (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).table f m z * cube t i z) =
        (accBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
          ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch')).columns wVars
          ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).table f m)
          (accWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g
            ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch'))
          ((Fin.castLE (by norm_num) t : Fin 4), some 3) i ^ 3)
    (towers : ∀ (k : Fin 2) (i : ℕ), i < 2 ^ (ℓ₀ + ℓ₁ + index) →
      TowerHeld G Ms lays words Z S hold a wVars fbase
        ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch') ycube
        ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).table f m) (kindAt k.val) i) :
    (accReduced G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two short cube ycube).Clears pl f point m batch' :=
  DirectCloseCoin.Extra.reduced_clears _ _ pl f point m batch' cleared fun t i row =>
    AccRegister.towerCubes_new_held (fun kind => (𝐗).cs kind) (fun _ => cap + 1)
      (stepRead X h8 Z cap pq base 2)
      (accLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
        ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch')) index
      (RegisterClear G Ms lays words Z S hold Ds
        ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch')) Fq2.root
      (fun k => towerKnown G Ms lays words Z S hold Ds a
        ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch') (kindAt k.val)) (3 + 1) wVars
      ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).table f m)
      ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).weights ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch'))
      (cubeCells cube)
      (fun k => towerWeights G Ms lays words Z S hold Ds a fbase
        ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch') ycube (kindAt k.val)) i
      (fun t => cubes t i row) (fun k => towers k i row) t

end ProtogaLattice.Exec.Circuit.TwoSlotStep

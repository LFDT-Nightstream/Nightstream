import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccHonestClaim
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinIdeal

/-!
# The setup of the ideal closing lane

Decision record: `paper/decisions/DR-048-ideal-closing-lane.md`.

`accSetupIdeal` is `accSetup` with the closing lane in its ideal mode (`CloseMode.ideal`): the
lane's openings are the positions' digits alone, and no row is a hash of an accumulator's tree.
Every other row, the layout, the messages and the tables are those of `accSetup`. The final
verifier of its game checks each opened path's hashes on the permutation in the clear
(`PathsHashOn`).

* `accSetupIdeal_shape`: **the register binds with no permutation** (`BindsShape`).
* `accSetupIdeal_lossless`: the encodings lose nothing.
* `accSetupIdeal_complete`: **the game is not degenerate at any function.** For a claim that
  the clear final verifier accepts on `O`, the game accepts at every challenge, on a transcript
  whose paths hash on `O` and that has the relaxed final predicate on `O`. The honest cells are
  built with `O`, and the batch that they clear does not depend on `O`. It is not completeness
  over a sampled permutation: the cells are a function of `O`, and one prover that computes
  them by counted queries is not built in this file. The accepted transcript's paths hash on
  every function on which the honest paths on `O` open (`AccOpensOn`), which is what such a
  prover needs.
* `accSetup_gives_ideal`: **the deployed register at Poseidon2.** A table that clears the
  deployed batch has the ideal lane's conclusions and the clear check on Poseidon2. The
  converse, from a table of the ideal lane whose paths hash on Poseidon2 to a table of the
  deployed lane, is not proved.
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
  {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q}

local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words
local notation "𝐄" => Fq2 Q r
local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐁" => stepShape X h8
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq

/-- **The ideal lane's register binds with no permutation.** A table that clears the batch of
`accSetupIdeal` has the lanes' checks, paths of the tree's height that run to the view's
positions, and the check on each accumulator's two tables. -/
theorem accSetupIdeal_shape {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes (mode := .ideal) G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase
      base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0) :
    (accSetupIdeal G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
      long g evaluates two).BindsShape :=
  DirectCloseCoin.bindsShape_of_shaped _

/-- **The ideal setup's encodings lose nothing.** -/
theorem accSetupIdeal_lossless {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes (mode := .ideal) G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase
      base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0) :
    (accSetupIdeal G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
      long g evaluates two).Lossless :=
  letI : CloseMode Z.acc := .ideal
  accSetup_lossless G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc
    hν hQ hleaves hS long g evaluates two

/-- **The ideal lane's game is not degenerate at any function `O`.** Take a claim with a final
proof that the clear final verifier accepts on `O` and that fits the register on `O`
(`AccClaimFitsOn`), a generator whose first `2^ℓz` powers are distinct, and a layout in which
the ideal lane's columns end before the positions' cells, the positions' cells before the step
slots and the step slots before the first table. Then the prover has a message at each move
with which the game of `accSetupIdeal` accepts at every challenge. The clear claim of the
accepted transcript is the claim with the honest openings on `O` at the drawn elements, the
declared words are the codewords of the accumulators' messages, the clear claim has the relaxed
final predicate on `O` at the drawn elements, the transcript is spot-checked, and its paths
hash on `O`, which is the clear check of the ideal lane's final verifier. The paths also hash
on every function `O'` on which the honest paths on `O` open (`AccOpensOn`), so the prover
built with `O` passes the clear check on `O'`.

The setup and its game are the same for every `O`. The prover's cells depend on `O`: its paths
are the honest paths in the tree on `O`. So this is not completeness over a sampled
permutation, which would be one prover that computes those cells by counted queries and is
accepted on every permutation. That prover is not built in this file. -/
theorem accSetupIdeal_complete [DecidableEq (Fq4 Q r)] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes (mode := .ideal) G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase
      base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (nodes : Function.Injective fun j : Fin (2 ^ ℓz) => g ^ j.val)
    (own : ∀ P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq,
      𝐖 + closeWidth (mode := .ideal) (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2
        (𝐑).scheme.key P ≤ pbase)
    (queries : pbase + 2 * pq ≤ base) (blocks : base + 2 * (cap + 1) * 2 ^ ℓz ≤ fbase)
    (terms : ∀ kind, ∀ T ∈ ((𝐗).cs kind).terms, T.2 ≠ [])
    (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4)
    (claim : (𝐑).DirectCloseClaim Ds) {p : DirectCloseProof (𝐑).types (𝐑).shape
      (SpotOpenings (𝐑).steps Ds)} (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts Ds O claim)
    (fits : AccClaimFitsOn G Ms lays words Z S hold cap a O claim) :
    CanEnsure (accSetupIdeal G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ
        hleaves hS long g evaluates two).game fun res => ∃ T, res = some T ∧
      T.close.claim = routedClaim G Ms lays words Z S hold
        (coinClaim G Ms lays words Z S hold O T.coins.lists claim) ∧
      T.word = accWords G Ms lays words Z S hold p.close ∧
      (𝐑).DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧
      SpotChecked T ∧ PathsHashOn O T.close ∧
      ∀ O', AccOpensOn G Ms lays words Z S hold O O' p.close → PathsHashOn O' T.close :=
  letI : CloseMode Z.acc := .ideal
  accSetup_complete_on G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS long
    g evaluates two nodes own queries blocks terms O trivial claim proof accepts fits

/-- **The deployed register at Poseidon2.** A table that clears the batch of the deployed
`accSetup` and whose named message agrees with it has the conclusions of the ideal lane's
binding and the clear check of the paths on Poseidon2. It is one direction for one table. That
a table of the ideal lane whose paths hash on Poseidon2 completes to a table of the deployed
lane is not proved, so the two games are not shown to accept the same provers. On another
function the deployed rows say nothing of the paths' hashes, and the deployed register does
not bind there. -/
theorem accSetup_gives_ideal {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    {pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool}
    {f : (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
      long g evaluates two).First} {point : Fin ℓz → 𝐄}
    {m : (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
      long g evaluates two).Main} {batch' : 𝐄}
    (clears : (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves
      hS long g evaluates two).ClearsNamed pl f point m batch') :
    let setup := accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves
      hS long g evaluates two
    (LaneChecked (⟨setup.opening f, point, setup.body f m, batch'⟩ :
        (𝐑).CloseTranscript Ds 𝐄) ∧
      PathsShapedAt pl (⟨setup.opening f, point, setup.body f m, batch'⟩ :
        (𝐑).CloseTranscript Ds 𝐄) ∧
      JointAcceptedAt setup.generator pl (⟨setup.opening f, point, setup.body f m, batch'⟩ :
        (𝐑).CloseTranscript Ds 𝐄)) ∧
    PathsHashOn (Duplex.poseidonZ Q) (⟨setup.opening f, point, setup.body f m, batch'⟩ :
      (𝐑).CloseTranscript Ds 𝐄) :=
  DirectCloseCoin.deployed_gives_ideal _ clears

end ProtogaLattice.Exec.Circuit.TwoSlotStep

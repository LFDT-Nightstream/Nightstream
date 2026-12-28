import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccHonestClaim
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccSetupComplete
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinPlan

/-!
# The honest prover's messages on the register past the first refresh

Decision record: `paper/decisions/DR-050-final-composition.md`, section 9.

`accSetup_complete_on` says that the prover of a claim that the clear final verifier
accepts has a message at each move of the game of `accSetup`. Here each message is named,
and the plan of the game is an object (`Game.Plan`).

* The first message is the statement with `accEntries` and `accWords`, as in
  `accSetup_complete_on`.
* The round message is the true round polynomial of the batch and the side claim without
  its linear coefficient (`RoundCodec.derivedSend`), and the named message is
  `accNamedOf` of the table's true named values (`accSends`).
* The main message is `accMain`. It is the one message that this file takes by choice:
  `accSetup_honest_clears_on` proves that a main message exists that clears the register
  at the drawn positions, and `accMain` is `Classical.choose` of that statement. The
  message of that proof is the claim's depths with the table `accHonestMain` at the
  positions, completed on the closing lane's own columns, and the completion comes from
  `accSetup_clears`, which is an existence statement (`AccSetupClears.lean`).

The definitions that these messages are built on use choice of their own. `accSetup`
defines the true values and the round polynomials of the bundled claims by `Exists.choose`
of `accBundle_exists`, and the round messages of the side claim are read from them. The
final proof that the first message is read from is an argument here.

* `accSends`: **the round messages and the named values.**
* `accMain`: **the main message, by choice from `accSetup_honest_clears_on`.**
* `accPlan`: **the plan of the game on the setup past the first refresh**, with the event
  of `accSetup_complete_on`.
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
local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐁" => stepShape X h8
local notation "𝐂" => closeCells (stepShape X h8) Z.acc cap Z.accHeight pq 0
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q}

/-- **The round messages and the named values of the setup past the first refresh.** The
round message is the true round polynomial of the batch and the side claim without its
linear coefficient. The named message is `accNamedOf` of the table's true named values. -/
noncomputable def accSends [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0) :
    (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).Sends where
  send pl f point m batch' ζ α γ β mix at' := RoundCodec.derivedSend 7
    (((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).batch ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch')).rounds
        (((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).batch ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch')).columns (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).wVars ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).table f m)
          ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).weights ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch'))) α γ β at' +
      Polynomial.C mix * padRound ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).toCompact.side ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).transcript f point m batch') ζ).rounds
        ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).batch ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch')).n
        ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).toCompact.side ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).transcript f point m batch') ζ).truth
        ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).toCompact.side ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).transcript f point m batch') ζ).round at')
  name pl f point m batch' at' := accNamedOf a fun c e => cubeSum (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).wVars fun x =>
    (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).table f m x * (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).forms ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).view pl f point m batch') at' c e x
  encodes pl f point m batch' ζ α γ β mix at' inside :=
    derived_decode_rounds (d := 7) (AccRegister.degree _ _ _ _ _ _ long) le_rfl
      (DirectCloseCompact.side_truth (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).toCompact _ ζ) _ α γ β mix at' inside
  names pl f point m batch' at' := by
    refine accNamed_of a _ ⟨?_, ?_⟩ ?_
    · change cubeSum wVars (fun x => _ * mle at' fun _ => (0 : 𝐄)) = 0
      simp only [mle_const, mul_zero, Lib.cubeSum_zero]
    · change cubeSum wVars (fun x => _ * mle at' fun _ => (0 : 𝐄)) = 0
      simp only [mle_const, mul_zero, Lib.cubeSum_zero]
    · intro kind e l unhosted
      have zero : ∀ x, accForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g
          (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch') at'
          (bundleLane kind e) l x = 0 := fun x => by
        rw [accForms_bundle]
        exact ite_eq_right unhosted
      change cubeSum wVars (fun x => _ * accForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a
        fbase pbase base g
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch') at'
        (bundleLane kind e) l x) = 0
      simp only [zero, mul_zero, Lib.cubeSum_zero]

/-- **The main message, by choice.** `accSetup_honest_clears_on` proves that at the drawn
positions and the consistency point a main message exists that clears the batch at every
batching challenge. `accMain` is `Classical.choose` of that statement, and no formula for
it is given here. -/
noncomputable def accMain [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (nodes : Function.Injective fun j : Fin (2 ^ ℓz) => g ^ j.val)
    (own : ∀ P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq,
      𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key P ≤ pbase)
    (queries : pbase + 2 * pq ≤ base) (blocks : base + 2 * (cap + 1) * 2 ^ ℓz ≤ fbase)
    (terms : ∀ kind, ∀ T ∈ ((𝐗).cs kind).terms, T.2 ≠ [])
    (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4)
    (same : CloseMode.Hashed Z.acc (O = Duplex.poseidonZ Q))
    (claim : (𝐑).DirectCloseClaim Ds) {p : DirectCloseProof (𝐑).types (𝐑).shape
      (SpotOpenings (𝐑).steps Ds)} (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts Ds (O) claim)
    (fits : AccClaimFitsOn G Ms lays words Z S hold cap a O claim)
    (x : SpotCoins Ds) (point : Fin ℓz → 𝐄) :
    (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).Main :=
  Classical.choose (accSetup_honest_clears_on G Ms lays words Z S hold (hq := hq) sizes hX hc hν hQ hleaves hS
    long g evaluates two nodes own queries blocks terms O same claim proof accepts fits x point)

variable [DecidableEq (Fq4 Q r)]

/-- **The plan of the game on the setup past the first refresh, on a permutation `O`.** For
a claim as in `accSetup_complete_on`, the prover sends the statement with `accEntries` and
`accWords`, at the drawn positions and the consistency point the main message `accMain`,
and then the round messages and the named values of `accSends`. Every end of the plan is an
accepted transcript with the event of `accSetup_complete_on`. -/
noncomputable def accPlan [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (nodes : Function.Injective fun j : Fin (2 ^ ℓz) => g ^ j.val)
    (own : ∀ P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq,
      𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key P ≤ pbase)
    (queries : pbase + 2 * pq ≤ base) (blocks : base + 2 * (cap + 1) * 2 ^ ℓz ≤ fbase)
    (terms : ∀ kind, ∀ T ∈ ((𝐗).cs kind).terms, T.2 ≠ [])
    (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4)
    (same : CloseMode.Hashed Z.acc (O = Duplex.poseidonZ Q))
    (claim : (𝐑).DirectCloseClaim Ds) {p : DirectCloseProof (𝐑).types (𝐑).shape
      (SpotOpenings (𝐑).steps Ds)} (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts Ds (O) claim)
    (fits : AccClaimFitsOn G Ms lays words Z S hold cap a O claim) :
    Plan (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).game fun res => ∃ T, res = some T ∧
      T.close.claim = routedClaim G Ms lays words Z S hold
        (coinClaim G Ms lays words Z S hold O T.coins.lists claim) ∧
      T.word = accWords G Ms lays words Z S hold p.close ∧
      (𝐑).DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧
      SpotChecked T ∧ PathsHashOn O T.close ∧
      ∀ O', AccOpensOn G Ms lays words Z S hold O O' p.close → PathsHashOn O' T.close :=
  DirectCloseCoin.coinsPlan
    (accSends G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two)
    (claim.steps, claim.z0, claim.zn, accEntries G Ms lays words Z S hold g p.close,
      accWords G Ms lays words Z S hold p.close)
    (fun T => T.close.claim = routedClaim G Ms lays words Z S hold
        (coinClaim G Ms lays words Z S hold O T.coins.lists claim) ∧
      T.word = accWords G Ms lays words Z S hold p.close ∧
      (𝐑).DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧
      SpotChecked T ∧ PathsHashOn O T.close ∧
      ∀ O', AccOpensOn G Ms lays words Z S hold O O' p.close → PathsHashOn O' T.close)
    (accMain G Ms lays words Z S hold (hq := hq) sizes hX hc hν hQ hleaves hS
    long g evaluates two nodes own queries blocks terms O same claim proof accepts fits)
    fun x point batch => by
      have each := Classical.choose_spec (accSetup_honest_clears_on G Ms lays words Z S hold (hq := hq) sizes hX hc hν hQ hleaves hS
    long g evaluates two nodes own queries blocks terms O same claim proof accepts fits x point)
      refine ⟨(each batch).1, (each batch).2.1, (each batch).2.2.1, rfl, ?_, ?_,
        (each batch).2.2.2.1, (each batch).2.2.2.2⟩
      · exact (each batch).2.2.1.symm ▸ coinClaim_relaxed G Ms lays words Z S hold hleaves hS _
          claim accepts (fun p' held => (fits p' held).2.2) x.lists
      · intro kind inst w c entry far
        have word := accWords_entry G Ms lays words Z S hold g p.close a kind entry
        have same : accWords G Ms lays words Z S hold p.close kind =
            ((𝐑).steps kind).step.code.encode w := word
        change _ < hammingDist (accWords G Ms lays words Z S hold p.close kind) _ at far
        rw [same, hammingDist_self] at far
        exact absurd far (Nat.not_lt_zero _)

end ProtogaLattice.Exec.Circuit.TwoSlotStep

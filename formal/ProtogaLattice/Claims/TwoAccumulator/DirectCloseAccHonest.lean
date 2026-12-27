import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccHonestClaim
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccHonestRun

/-! # Two-slot IVC, variant R: the honest prover of the direct close past the first refresh -/

namespace ProtogaLattice.Claims.TwoAccumulator

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.Circuit
open ProtogaLattice.Exec.Circuit.TwoSlotStep
open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Math
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.RoK ProtogaLattice.RoK.Code
open ProtogaLattice.RoK.HashTree ProtogaLattice.Compression ProtogaLattice.Compression.Lib
open ProtogaLattice.Compression.Game
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

section Register

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Params.v1Modulus r)] [Fact (TowerNonSquare Params.v1Modulus r)]
  {X : LaneTwoSlotIVC Params.v1Modulus r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Params.v1Modulus) (Fq4 Params.v1Modulus r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Params.v1Modulus) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)
  {cap pq : ℕ} {Ds : CircuitKind → SpotDecider (ZMod Params.v1Modulus) 4}
  {hq : ∀ kind, (Ds kind).queries = pq}

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Params.v1Modulus}

/-- DR-045, section 12: the honest main message clears the register past the first refresh at
each draw. Take a claim with a final proof that the clear final verifier accepts on Poseidon2
and that fits the register (`AccClaimFits`): at most `cap` pending steps a kind, accumulators
of hosted kinds alone, and each accumulator's root the commitment on Poseidon2 to the codeword
of its message. Take a generator whose first `2^ℓz` powers are distinct and a layout whose
closing lane's own columns end before the positions' cells, the positions' cells before the
step slots and the step slots before the first table. The first message is the statement, each
accumulator with its message and the coefficients of the message's interpolant (`accEntries`),
and the codeword of each message as the declared word (`accWords`). At each draw of the
elements and the consistency point there is a main message that clears the batch at every
batching challenge, with true bundled claims, and the clear claim of the transcript is the
claim with the honest paths at the drawn positions and each step's witness as its slot reads
it. A kind with no accumulator has the tree of the zero word in its columns, with the honest
paths in it. The claim's own paths are not read. No table is among the hypotheses. -/
theorem direct_close_acc_honest_clears [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Params.v1Modulus) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).toSystem)
    (long : ∀ kind, ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).longest ≤ 7) (g : Fq4 Params.v1Modulus r)
    (evaluates : ∀ kind, EvaluatesOn g ((rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).steps kind).step.code) (two : (2 : (Fq2 Params.v1Modulus r)) ≠ 0)
    (nodes : Function.Injective fun j : Fin (2 ^ ℓz) => g ^ j.val)
    (own : ∀ P : ClosePublic (Fq4 Params.v1Modulus r) (stepShape X h8).zw (ℓ₀ + ℓ₁) ν pq,
      closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq +
        closeWidth (cap := cap) (h := Z.accHeight) (stepShape X h8)
          (rConsts X (CompiledStep.accLen Z)) Z.acc hT hT2 (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).scheme.key P ≤ pbase)
    (queries : pbase + 2 * pq ≤ base) (blocks : base + 2 * (cap + 1) * 2 ^ ℓz ≤ fbase)
    (terms : ∀ kind, ∀ T ∈ ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).terms, T.2 ≠ [])
    (claim : (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).DirectCloseClaim Ds) {p : DirectCloseProof (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).types (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).shape
      (SpotOpenings (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).steps Ds)} (proof : claim.proof = some p)
    (accepts : (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).DirectCloseAccepts Ds (Duplex.poseidonZ Params.v1Modulus) claim)
    (fits : AccClaimFits G Ms lays words Z S hold cap a claim) :
    ∀ (x : SpotCoins Ds) (point : Fin ℓz → (Fq2 Params.v1Modulus r)), ∃ m, ∀ batch,
      (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
      long g evaluates two).Clears ((rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).placesAt Ds x.lists) (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch ∧
        Bundled ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
      long g evaluates two).transcript (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch) ∧
        ((accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
      long g evaluates two).transcript (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch).claim =
          routedClaim G Ms lays words Z S hold
            (coinClaim G Ms lays words Z S hold (Duplex.poseidonZ Params.v1Modulus) x.lists claim) :=
  accSetup_honest_clears G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS long g evaluates
    two nodes own queries blocks terms claim proof accepts fits

/-- DR-045, section 12: completeness of the game on the setup past the first refresh, with no
assumed table. Under the hypotheses of `direct_close_acc_honest_clears` the game of `accSetup`
accepts with probability 1 under the strategy `ensuring`. The clear claim of the accepted
transcript is the claim with the honest paths at the drawn elements and each step's witness as
its slot reads it, the declared words are the codewords of the accumulators' messages, the
clear claim has the relaxed final predicate `DirectCloseRelaxed` at the drawn elements, and
the transcript is spot-checked: the declared word is the codeword itself, so no drawn position
is asked to differ. -/
theorem direct_close_acc_setup_complete [CloseMode Z.acc] [DecidableEq (Fq4 Params.v1Modulus r)] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Params.v1Modulus) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).toSystem)
    (long : ∀ kind, ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).longest ≤ 7) (g : Fq4 Params.v1Modulus r)
    (evaluates : ∀ kind, EvaluatesOn g ((rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).steps kind).step.code) (two : (2 : (Fq2 Params.v1Modulus r)) ≠ 0)
    (nodes : Function.Injective fun j : Fin (2 ^ ℓz) => g ^ j.val)
    (own : ∀ P : ClosePublic (Fq4 Params.v1Modulus r) (stepShape X h8).zw (ℓ₀ + ℓ₁) ν pq,
      closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq +
        closeWidth (cap := cap) (h := Z.accHeight) (stepShape X h8)
          (rConsts X (CompiledStep.accLen Z)) Z.acc hT hT2 (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).scheme.key P ≤ pbase)
    (queries : pbase + 2 * pq ≤ base) (blocks : base + 2 * (cap + 1) * 2 ^ ℓz ≤ fbase)
    (terms : ∀ kind, ∀ T ∈ ((rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words).cs kind).terms, T.2 ≠ [])
    (claim : (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).DirectCloseClaim Ds) {p : DirectCloseProof (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).types (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).shape
      (SpotOpenings (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).steps Ds)} (proof : claim.proof = some p)
    (accepts : (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).DirectCloseAccepts Ds (Duplex.poseidonZ Params.v1Modulus) claim)
    (fits : AccClaimFits G Ms lays words Z S hold cap a claim) :
    prob (ensuring (fun res => ∃ T, res = some T ∧
          T.close.claim = routedClaim G Ms lays words Z S hold
            (coinClaim G Ms lays words Z S hold (Duplex.poseidonZ Params.v1Modulus) T.coins.lists claim) ∧
          T.word = accWords G Ms lays words Z S hold p.close ∧
          (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).DirectCloseRelaxed Ds (Duplex.poseidonZ Params.v1Modulus) T.coins.lists T.close.claim ∧
          SpotChecked T))
        (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
      long g evaluates two).game
        (fun res => ∃ T, res = some T ∧
          T.close.claim = routedClaim G Ms lays words Z S hold
            (coinClaim G Ms lays words Z S hold (Duplex.poseidonZ Params.v1Modulus) T.coins.lists claim) ∧
          T.word = accWords G Ms lays words Z S hold p.close ∧
          (rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold).DirectCloseRelaxed Ds (Duplex.poseidonZ Params.v1Modulus) T.coins.lists T.close.claim ∧
          SpotChecked T) = 1 :=
  accSetup_complete G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS long g evaluates two
    nodes own queries blocks terms claim proof accepts fits

end Register

section Run

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} [Fact (NonSquare q r)] [NeZero N]
  {H : TwoSlot.Prover X.shape} {G : R.Certifier}
  {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {lay : (∀ k, R.Cert k) → ∀ kind, R.Layout kind} {D : ∀ k, R.Cert k}
  {Good : ∀ k, R.Cert k → Prop} {lat : ∀ kind, X.Layout kind}

/-- DR-045, section 12: the honest final proof of any run is one that the register past the
first refresh reads. Under the hypotheses of `directCompleteWith_of_correct`, with step codes
that are the base code extended, the final proof `proveDirectWith` of a run on the schedule of
`1 ≤ n < q` steps has at most `cap` pending steps a kind, each accumulator's root the
commitment on `O` to the codeword of its opening's message, no accumulator of the refresh kind
when `n ≤ (cap + 1) * (cap + 2)`, and every step as its slot reads it. It has an accumulator
of the light kind when `cap + 2 ≤ n` and one of the refresh kind when
`(cap + 1) * (cap + 2) < n`. -/
theorem direct_close_honest_acc (hb : 2 ≤ X.b) (hsys : X.Compiles R.steps)
    (hG : G.Correct R O C₀)
    (hcode : ∀ kind, (R.steps kind).step.code = (C₀.extend K).onCube)
    (hwidth : ∀ kind, (R.steps kind).fresh.width = X.cap + 1)
    (hlay : ∀ kind, R.StepCompleteWith kind (fun C => lay C kind) Good)
    (hgood : ∀ k C, R.Verified O k C → Good k C) (hD : ∀ k, Good k (D k))
    (correct : H.Correct X.config (Params.TwoSlot.limit X.K) (X.opens (X.b - 1) 0 lat) 0)
    (z0 : X.shape.State) (ω : X.shape.Witness)
    (ωs : List X.shape.Witness) (valid : R.ScheduledRun base z0 (ω :: ωs))
    (short : (ω :: ωs).length < q) :
    ∃ p, R.proveDirectWith Ds H G lay D O z0 (ω :: ωs) = some p ∧
      (∀ kind, (p.close.pending kind).length ≤ X.cap) ∧
      (∀ kind inst opening, p.close.acc kind = some (inst, opening) →
        inst.root = treeCommit (R.steps kind).acc O (R.steps kind).accHeight
          (R.steps kind).coords ((R.steps kind).step.code.encode opening.msg)) ∧
      ((ω :: ωs).length ≤ (X.cap + 1) * (X.cap + 2) → p.close.acc .refresh = none) ∧
      (∀ kind, (p.close.pending kind).map Exec.Circuit.TwoSlotStep.routedStep =
        p.close.pending kind) ∧
      Exec.Circuit.TwoSlotStep.routedStep p.close.last = p.close.last ∧
      (X.cap + 2 ≤ (ω :: ωs).length → p.close.acc .light ≠ none) ∧
      ((X.cap + 1) * (X.cap + 2) < (ω :: ωs).length → p.close.acc .refresh ≠ none) :=
  R.directAccWith_of_correct hb hsys hG hcode hwidth hlay hgood hD correct z0 ω ωs valid short

end Run

end ProtogaLattice.Claims.TwoAccumulator

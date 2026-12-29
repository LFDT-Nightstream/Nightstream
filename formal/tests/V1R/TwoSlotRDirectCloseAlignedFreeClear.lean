import tests.V1R.TwoSlotRDirectCloseAlignedFreeRegister
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseArguedHidden
import tests.Meta.AxiomAudit

/-!
# Variant R past the first refresh: the output of a play on any first table is a function of
the clear part of the committed form, the messages and the values of the committed tables

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 22.

Section 21 counts the output `rAlignedFreeWire` of a play of the game on any first table. The
committed form of section 17 sends, of the first message, a commitment and the clear part
without the points (`VariantR.Blind`). Here the two are tied: the output is a function of
that clear part, the depths, the argument's messages and the values of the two committed
tables at the main sum-check's point.

* `hidden_clear_blind`: a clear part that the committed protocol of `Argued.hidden` sends is
  the first message's `Seen.blind`.
* `rAlignedFreeWire_of_clear`: **two plays with the same clear part, depths, messages and
  values of the committed tables have one output.**
* `rAlignedFreeWire_of_committed`: the same from one clear part of the first message in the
  committed protocol of the register on any first table.

What still differs between the committed form and the output. The output holds the step
count and the depths in `ℤ_q` and each `η` as four elements of `ℤ_q`; the clear part holds
the step count as a natural number and each `η` as one element of the extension. The
commitments `commit₁` and `commit₂` of the committed form are functions of the whole
messages, any functions, and the output holds no commitment: section 21 counts the output
outside Akita's part, and the commitments and their openings are Akita's.
-/

namespace ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeClear

open Finset Equiv ProtogaLattice ProtogaLattice.Math ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.HashTree ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccumulationStepR
  ProtogaLattice.Tests.TwoSlotRInstance ProtogaLattice.Tests.TwoSlotRSteps
  ProtogaLattice.Tests.TwoSlotRRun ProtogaLattice.Tests.TwoSlotRIdeal
  ProtogaLattice.Tests.TwoSlotRTen ProtogaLattice.Tests.TwoSlotRIdealRun
  ProtogaLattice.Tests.TwoSlotRTransferPremises
  ProtogaLattice.Tests.TwoSlotRDirectClose ProtogaLattice.Tests.TwoSlotRDirectCloseTransfer
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompression
  ProtogaLattice.Tests.TwoSlotRDirectCloseCompact
  ProtogaLattice.Tests.TwoSlotRDirectCloseCoin
  ProtogaLattice.Tests.TwoSlotRSharedLane ProtogaLattice.Tests.AccVerifierR
  ProtogaLattice.Tests.TwoSlotRDirectCloseSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseAccSetup
  ProtogaLattice.Tests.TwoSlotRDirectCloseCubed
  ProtogaLattice.Tests.TwoSlotRDirectCloseHidden
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenCells
  ProtogaLattice.Tests.TwoSlotRCubeCount ProtogaLattice.Tests.TwoSlotRBlockFit
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenShared
  ProtogaLattice.Tests.TwoSlotRDirectCloseAligned
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedShared
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSplit
  ProtogaLattice.Tests.TwoSlotRDirectCloseHiddenSolved
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedSolved
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedGroups
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFree
  ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeRegister
  ProtogaLattice.Compression.Lib
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1
attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus

section Clear

open ProtogaLattice.RoK.Code

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type} [Field E] [Algebra E K]
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Fintype E] [DecidableEq E]
  {Shown : Type} {O : RoK.Block (ZMod q) rt cp → RoK.Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  {S : R.DirectCloseCoin Ds Shown O E Paths} {A : S.Argued}
  {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]

/-- **A clear part that the committed protocol of `Argued.hidden` sends is the first
message's clear part without the points.** Two first messages with one clear part in the
protocol, where the protocol sends one, have the same `Seen.blind`. The protocol sends none
for a step count that is not below `q`. -/
theorem hidden_clear_blind (blind : A.Blind) (sized : Shown → Prop)
    (commit₁ : Key → Option S.First → Com₁) (commit₂ : Key → Option S.Main → Com₂)
    (argue : Key → Com₁ → Com₂ → (DirectCloseCoin.Argued.hidden blind).FineView → Game Bool)
    (f f' : S.First)
    (same : ((DirectCloseCoin.Argued.hidden blind).fine sized commit₁ commit₂ argue).clear
        (some f) =
      ((DirectCloseCoin.Argued.hidden blind).fine sized commit₁ commit₂ argue).clear (some f'))
    (sent : ((DirectCloseCoin.Argued.hidden blind).fine sized commit₁ commit₂ argue).clear
        (some f) ≠ none) :
    (S.opening f).seen.blind = (S.opening f').seen.blind := by
  change sizedPart _ (S.opening f).seen.blind = sizedPart _ (S.opening f').seen.blind at same
  change sizedPart _ (S.opening f).seen.blind ≠ none at sent
  unfold sizedPart at same sent
  split at same
  · split at same
    · exact congrArg Subtype.val (Option.some.inj same)
    · cases same
  · rename_i out
    exact absurd (dite_eq_right out) sent

end Clear

section Scheme

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (Ms : CircuitKind → SideGadget) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
  (words : Slots (List ℕ)) (tags : List ℕ)

local notation "𝐑" => rScheme children hK params seed circuits B T Ms lays words
local notation "𝐆" => rFolds children hK params seed circuits B
local notation "𝐒" => rSystems children hK params seed circuits B T Ms lays words
local notation "𝐙" => rVerifierStep T
set_option quotPrecheck false in
local notation "𝐖" => closeInputWidth 2 17 6 20 3 1 (rVerifierStep T).acc 4 64 16 134

local notation "𝐄" => Fq2 Q 2

/-- **The output outside Akita's part is a function of the clear part of the committed form,
the argument's messages and the values of the two committed tables.** Two plays of the game
on a map have one output at one frame where they have

* the same clear part without the points of the first message (`Seen.blind`: the step count,
  the two states and the `η` of each accumulator held), which is the clear part of the first
  message in the committed protocol of `Argued.hidden`;
* the same depths, the clear part of the main message;
* the same messages of the two phases, the same element between them, the same message of
  values and the same messages of the main sum-check;
* the same values `alignedValues` of the two committed tables at the main sum-check's point.

`rAlignedFreeWire_keeps` is the converse, with the step count and the depths in `ℤ_q`. The
committed tables enter the output through their values at one point alone, and the declared
words and the challenges do not enter it. -/
theorem rAlignedFreeWire_of_clear (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (frame : (Fin 5 → Fin 256) × (Fin 8 → Fin 256) × (Fin 8 → Fin 256))
    (play play' : (rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).FreePlay (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube))
    (clear : ((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play.first)).seen.blind =
      ((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play'.first)).seen.blind)
    (shown : (rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).shown ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play.first) play.main =
      (rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).shown ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play'.first) play'.main)
    (rounds : rAlignedFreeRounds children hK params seed circuits B T Ms lays words tags μ s host cube ycube play = rAlignedFreeRounds children hK params seed circuits B T Ms lays words tags μ s host cube ycube play')
    (hint : play.run.hint = play'.run.hint) (sent : play.run.sent = play'.run.sent)
    (main : play.run.main.msgs = play'.run.main.msgs)
    (values : alignedValues μ ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).table play.first) ((rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).groups.main play.main)
        ((List.ofFn play.run.main.coins).take μ.blockVars)
        ((List.ofFn play.run.main.coins).drop μ.blockVars) =
      alignedValues μ ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).table play'.first) ((rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).groups.main play'.main)
        ((List.ofFn play'.run.main.coins).take μ.blockVars)
        ((List.ofFn play'.run.main.coins).drop μ.blockVars)) :
    rAlignedFreeWire children hK params seed circuits B T Ms lays words tags μ s host cube ycube frame play = rAlignedFreeWire children hK params seed circuits B T Ms lays words tags μ s host cube ycube frame play' := by
  have etas : ∀ kind,
      (((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play.first)).first kind).map (fun entry => entry.1.claim.η) =
        (((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play'.first)).first kind).map
          (fun entry => entry.1.claim.η) := fun kind => by
    have same := congrFun (congrArg Blind.etas clear) kind
    simp only [Seen.blind, CloseOpening.seen, Option.map_map] at same
    exact same
  have coords : ∀ kind,
      etaCoords (((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play.first)).first kind) =
        etaCoords (((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play'.first)).first kind) := fun kind => by
    have same := etas kind
    cases one : ((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play.first)).first kind <;>
      cases other : ((rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).opening ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play'.first)).first kind <;>
      rw [one, other] at same
    · cases same
    · cases same
    · exact congrArg Fq4.coordEquiv (Option.some.inj same)
  refine Prod.ext (funext fun i => ?_) ?_
  · have same := congrArg Option.isSome (etas (kindAt i))
    rwa [Option.isSome_map, Option.isSome_map] at same
  · simp only [rAlignedFreeWire, AlignedWire.mk.injEq]
    refine ⟨trivial, values, trivial, trivial, ?_⟩
    refine (SplitOutside.mk.injEq ..).mpr ?_
    exact ⟨congrArg (fun c : (𝐑).Blind => (c.steps : ZMod Q)) clear, congrArg Blind.z0 clear,
      congrArg Blind.zn clear, funext fun i => by rw [shown],
      funext fun i => coords (kindAt i), congrArg Prod.fst rounds, hint,
      congrArg Prod.snd rounds, congrArg _ sent, main⟩

/-- **The output of a play is a function of what the committed form sends in the clear, the
argument's messages and the values of the two committed tables.** In the committed protocol
of the register on any first table with the clear part without the points
(`Argued.hidden`), two plays whose first messages have one clear part that the protocol
sends, with the same depths, the same messages and the same values of the committed tables,
have one output at one frame. -/
theorem rAlignedFreeWire_of_committed (μ : AlignedMap) (s : AccShape) (host : Hosts μ s)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (blind : (rAlignedFreeSolved children hK params seed circuits B T Ms lays words tags μ s host cube ycube).argued.Blind) {Key Com₁ Com₂ : Type}
    [Nonempty Com₁] [Nonempty Com₂] (sized : _ → Prop)
    (commit₁ : Key → Option (rAlignedFreeSetup children hK params seed circuits B T Ms lays words tags μ s host cube ycube).First → Com₁)
    (commit₂ : Key → Option (rAlignedFreeSetup children hK params seed circuits B T Ms lays words tags μ s host cube ycube).Main → Com₂)
    (argue : Key → Com₁ → Com₂ → (DirectCloseCoin.Argued.hidden blind).FineView → Game Bool)
    (frame : (Fin 5 → Fin 256) × (Fin 8 → Fin 256) × (Fin 8 → Fin 256))
    (play play' : (rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).FreePlay (rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube))
    (first : ((DirectCloseCoin.Argued.hidden blind).fine sized commit₁ commit₂ argue).clear
        (some play.first) =
      ((DirectCloseCoin.Argued.hidden blind).fine sized commit₁ commit₂ argue).clear
        (some play'.first))
    (sent₁ : ((DirectCloseCoin.Argued.hidden blind).fine sized commit₁ commit₂ argue).clear
        (some play.first) ≠ none)
    (shown : (rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).shown ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play.first) play.main =
      (rAlignedSetup children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host)).shown ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).decode play'.first) play'.main)
    (rounds : rAlignedFreeRounds children hK params seed circuits B T Ms lays words tags μ s host cube ycube play = rAlignedFreeRounds children hK params seed circuits B T Ms lays words tags μ s host cube ycube play')
    (hint : play.run.hint = play'.run.hint) (sent : play.run.sent = play'.run.sent)
    (main : play.run.main.msgs = play'.run.main.msgs)
    (values : alignedValues μ ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).table play.first) ((rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).groups.main play.main)
        ((List.ofFn play.run.main.coins).take μ.blockVars)
        ((List.ofFn play.run.main.coins).drop μ.blockVars) =
      alignedValues μ ((rAlignedFree children hK params seed circuits B T Ms lays words tags μ s host cube ycube).table play'.first) ((rAlignedSolved children hK params seed circuits B T Ms lays words tags s (alignedMap_bases μ s host) cube ycube).groups.main play'.main)
        ((List.ofFn play'.run.main.coins).take μ.blockVars)
        ((List.ofFn play'.run.main.coins).drop μ.blockVars)) :
    rAlignedFreeWire children hK params seed circuits B T Ms lays words tags μ s host cube ycube frame play = rAlignedFreeWire children hK params seed circuits B T Ms lays words tags μ s host cube ycube frame play' :=
  rAlignedFreeWire_of_clear children hK params seed circuits B T Ms lays words tags μ s host cube ycube frame play play'
    (hidden_clear_blind blind sized commit₁ commit₂ argue play.first play'.first first sent₁)
    shown rounds hint sent main values

end Scheme

end ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeClear

#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeClear.rAlignedFreeWire_of_clear
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeClear.hidden_clear_blind
#audit_axioms ProtogaLattice.Tests.TwoSlotRDirectCloseAlignedFreeClear.rAlignedFreeWire_of_committed

import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenTable
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccHonestClaim

/-!
# The honest prover of the register that keeps each accumulator's points committed

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 12.

`hiddenRegister` is accepted on a table that clears its batch of 17 members
(`Sided.game_complete`). Here that table is built from a claim with hash accumulators that the
clear final verifier accepts: the honest main table of `accSetup_honest_at_on` with the points
on their cells, completed on the lane's own columns (`hidden_clears`), with the cubes and the
trees written on a cell map (`hiddenTable`, `hidden_written`). The weights of the cube lanes
and of the tower members are those of the map. No table is among the hypotheses.

* `evaluation_of_claim`: the claim on the two tables gives the evaluation claim on the
  coefficients.
* `Sided.game_complete_coins`: **the register's game accepts a prover whose table clears the
  register**, with a property of the accepted transcript and the drawn elements.
* `hiddenTable_fixed`: the honest table has the first table and the points.
* `hiddenRegister_honest_at_on`: **the honest main message clears the register and every sum
  starts at its claimed value**, at any positions.
* `hiddenRegister_complete_on`, `hiddenRegister_complete`: **completeness.** The game accepts
  with probability 1.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.Exec

/-- **The claim on the two tables gives the evaluation claim on the coefficients.** -/
theorem evaluation_of_claim {K : Type*} [Field K] {κ ν t : ℕ} {g : K}
    {C : LinearCode K (2 ^ κ) ν} {w c : Fin (2 ^ κ) → K} {α : Fin ν → K} {μ : K}
    {pos : Fin t → Fin ν → Bool} {s : Fin t → K} (hC : EvaluatesOn g C)
    (h : JointClaim g C w c α μ pos s) : ∑ m, c m * powerWeight g α m = μ := by
  obtain ⟨rfl, hμ, -⟩ := h
  exact (mleVal_encode_sysMessage hC c α).symm.trans hμ

end ProtogaLattice.Protocols.HashAccumulation

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type}
  [Field E] [Algebra E K] [Fintype E] [DecidableEq E] [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K]

namespace DirectCloseCoin.Sided

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  {S : R.DirectCloseCoin Ds Shown O E Paths} (D : S.Sided)

/-- **The register's game accepts a prover whose table clears the register, on a transcript
with a property of the drawn elements.** The prover names the first message `f`. At each draw
`x` of the positions and each consistency point it has a main message whose table clears the
batch at every batching challenge, with every sum at its claimed value and a property `Good` of
the two tables, the draw `x` and the declared words. Then the game accepts at every challenge
and the accepted transcript has `Good`. -/
theorem game_complete_coins (lossless : D.Lossless) (f : S.First)
    (Good : R.CoinTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      D.Clears (R.placesAt Ds x.lists) f point m batch ∧
        D.Starts (R.placesAt Ds x.lists) f point m batch ∧
        Good ⟨S.transcript f point m batch, x, S.word f⟩) :
    CanEnsure D.game fun res => ∃ T, res = some T ∧ Good T := by
  refine ⟨some f, fun x point => ?_⟩
  obtain ⟨m, each⟩ := honest x point
  refine ⟨some m, fun batch => ?_⟩
  obtain ⟨cleared, starts, good⟩ := each batch
  refine (D.argument_complete lossless _ f point m batch cleared starts).bind _ ?_
  rintro _ rfl
  exact ⟨_, rfl, good⟩

end DirectCloseCoin.Sided

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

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
local notation "𝐇" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq +
  2 * pointBlock (ℓ₀ + ℓ₁) ν

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q}

/-- **The honest table has the first table and the points**, when the table it is written on
has them. -/
theorem hiddenTable_fixed [CloseMode Z.acc]
    {a wVars fbase pbase base index lo hi tbase rows cubeBase : ℕ}
    (hidden : HiddenSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (map : CellMap G Ms lays words Z cap pq a wVars fbase pbase base lo hi tbase rows cubeBase)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz)) (W : ℕ → ZMod Q)
    (fixed : ∀ x, accTable a fbase first (pointTable 𝐖 first W) x = W x) (x : ℕ) :
    accTable a fbase first (pointTable 𝐖 first
        (hiddenTable G Ms lays words Z S hold cap pq Ds hq hT hT2 a wVars fbase pbase base index
          lo hi tbase rows cubeBase V first W)) x =
      hiddenTable G Ms lays words Z S hold cap pq Ds hq hT hT2 a wVars fbase pbase base index lo
        hi tbase rows cubeBase V first W x := by
  have apart := hidden.apart
  have firstEnd := map.first
  rw [pointBlock_eq] at apart
  by_cases low : x < tbase
  · rw [hiddenTable_below G Ms lays words Z S hold map V first W low, ← fixed x]
    unfold accTable pointTable
    rw [hiddenTable_below G Ms lays words Z S hold map V first W low]
  · rw [accTable_apart _ (by omega)]
    exact pointTable_outside _ (by omega)

/-- **The honest prover's main message clears the register that keeps the points committed,
at any positions, on a permutation `O`.** Take a claim with a final proof that the clear final
verifier accepts on `O` and that fits the register on `O` (`AccClaimFitsOn`), a generator
whose first `2^ℓz` powers are distinct, a layout in which the lane's columns end before the
positions' cells, the positions' cells before the step slots and the step slots before the
first table, and a cell map (`CellMap`) for a lane of at most `rows` rows. The register's cube
lanes weigh the cells `Register.cubeCell` and its tower members weigh `hiddenCube`. Then at
any positions `pl` and any consistency point the prover whose first message is `accEntries`
with the words `accWords` has a main message whose table clears the batch of 17 members at
every batching challenge, with every sum at its claimed value, a transcript whose clear claim
is the claim with the honest paths on `O` at `pl` and each step's witness as its slot reads it,
and whose paths hash on `O` to the opened symbols, and on every function on which the honest
paths on `O` open (`AccOpensOn`). The main table is `hiddenTable`. -/
theorem hiddenRegister_honest_at_on [CloseMode Z.acc]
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
    (cubed : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3)
    (nodes : Function.Injective fun j : Fin (2 ^ ℓz) => g ^ j.val)
    (own : ∀ P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq,
      𝐇 + hiddenWidth Z cap pq hT hT2 (𝐑).scheme.key P ≤ pbase)
    (lane : ∀ V : (𝐑).CompactView Ds (Slots ℕ) 𝐄,
      (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V).rows.length ≤
        rows)
    (queries : pbase + 2 * pq ≤ base) (blocks : base + 2 * (cap + 1) * 2 ^ ℓz ≤ fbase)
    (terms : ∀ kind, ∀ T ∈ ((𝐗).cs kind).terms, T.2 ≠ [])
    (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4)
    (same : CloseMode.Hashed Z.acc (O = Duplex.poseidonZ Q))
    (claim : (𝐑).DirectCloseClaim Ds) {p : DirectCloseProof (𝐑).types (𝐑).shape
      (SpotOpenings (𝐑).steps Ds)} (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts Ds (O) claim)
    (fits : AccClaimFitsOn G Ms lays words Z S hold cap a O claim)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (point : Fin ℓz → 𝐄) :
    let setup := pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ
        hleaves
      hS long g evaluates two
    let D := hiddenRegister G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX
        hc hν
      hQ hleaves hS long g evaluates two cubed
      (cubeAt (Register.cubeCell (fun kind => (𝐗).cs kind) (fun _ => cap + 1) rows cubeBase))
      (hiddenCube G Ms lays words Z cap rows cubeBase)
    ∃ m, ∀ batch,
      D.Clears pl (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch ∧
        D.Starts pl (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch ∧
        (setup.transcript (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch).claim =
          routedClaim G Ms lays words Z S hold
            (placedClaim G Ms lays words Z S hold (O) pl claim) ∧
        PathsHashOn O (setup.transcript (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch) ∧
        ∀ O', AccOpensOn G Ms lays words Z S hold O O' p.close →
          PathsHashOn O' (setup.transcript (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch) := by
  obtain ⟨n, z0, zn, held⟩ := claim
  obtain rfl : held = some p := proof
  obtain ⟨U, ⟨pending, last, acc⟩⟩ := p
  obtain ⟨short, hosted, rooted⟩ : (∀ kind, (pending kind).length ≤ cap) ∧
      (∀ kind, ¬kindIndex kind < a → acc kind = none) ∧
      ∀ kind inst opening, acc kind = some (inst, opening) →
        inst.root = treeCommit Z.acc (O) Z.accHeight Z.coords
          (((𝐑).steps kind).step.code.encode opening.msg) := fits _ rfl
  obtain ⟨⟨below, positive, out, within, opens, sat⟩, rest⟩ :=
    ((𝐑).directCloseAccepts_iff_at Ds (O) _).mp accepts
  have spot : ∀ kind inst opening, acc kind = some (inst, opening) →
      ((𝐑).steps kind).SpotAcceptsAt (Ds kind) (O) inst opening
        (((𝐑).steps kind).spotSqueezeOn (Ds kind) (O) inst opening.msg) :=
    (rest _ rfl).1
  have accOpens : ∀ kind d, U.2.hacc.get kind = some d →
      ∃ inst opening, acc kind = some (inst, opening) ∧ (𝐑).accHash kind inst = d := opens.acc
  intro setup D
  have small : 2 ^ ν < Q := lt_of_le_of_lt hleaves hQ
  have points : 𝐇 ≤ pbase := (Nat.le_add_right _ _).trans
    (own ⟨n, z0, zn, U.1.schedule.depths, fun _ => none, fun _ _ _ => false⟩)
  have inputs : 𝐖 ≤ pbase := (Nat.le_add_right _ _).trans points
  have positionsEnd := map.positions
  have firstEnd := map.first
  have outside : ∀ (T : ℕ → ZMod Q) y, y < 𝐖 ∨ (pbase ≤ y ∧ y < fbase) →
      pointTable 𝐖 (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩)) T
          y = T y :=
    fun T y range => pointTable_outside T (by
      rw [← pointBlock_eq]
      omega)
  have room : base ≤ 2 ^ wVars := by
    have first := sizes.first
    omega
  have holds : ∀ kind inst opening, acc kind = some (inst, opening) →
      mleVal (((𝐑).steps kind).step.code.encode opening.msg) inst.claim.α = inst.claim.μ ∧
        ((𝐑).steps kind).step.system.bundle inst.claim.τ inst.claim.x opening.msg =
          inst.claim.η :=
    fun kind inst opening present =>
      (Claim.holds_encode_iff _ _ _ _).mp (spot kind inst opening present).2.2.2
  have entryOf : ∀ kind inst opening, acc kind = some (inst, opening) →
      hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩) kind =
        some (inst, opening.msg, interpolant g opening.msg) := by
    intro kind inst opening present
    have hostedKind : kindIndex kind < a := by
      by_contra far
      rw [hosted kind far] at present
      cases present
    unfold hostedFirst
    rw [ite_eq_left hostedKind]
    change (acc kind).map _ = _
    rw [present]
    rfl
  have noneOf : ∀ kind, acc kind = none →
      hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩) kind = none := by
    intro kind absent
    unfold hostedFirst
    split_ifs
    · change (acc kind).map _ = _
      rw [absent]
      rfl
    · rfl
  have wordOf : ∀ kind inst opening, acc kind = some (inst, opening) →
      accWords G Ms lays words Z S hold ⟨pending, last, acc⟩ kind =
        ((𝐑).steps kind).step.code.encode opening.msg := by
    intro kind inst opening present
    change ((acc kind).map _).getD 0 = _
    rw [present]
    rfl
  have cellsOf : ∀ kind inst opening, acc kind = some (inst, opening) →
      claimCells G Ms lays words Z S hold (O) ⟨pending, last, acc⟩
          (fun kind k => pl kind (Fin.cast (hq kind).symm k)) kind =
        spotKind Z (O) (((𝐑).steps kind).step.code.encode opening.msg)
          inst.claim.μ inst.claim.x (fun k => pl kind (Fin.cast (hq kind).symm k)) := by
    intro kind inst opening present
    unfold claimCells
    rw [wordOf kind inst opening present]
    change spotKind Z _ _ (((acc kind).map _).getD 0) (((acc kind).map _).getD 0) _ = _
    rw [present]
    rfl
  have readsOf : ∀ V : ℕ → ZMod Q,
      (∀ y, y < 𝐖 ∨ (pbase ≤ y ∧ y < fbase) → V y =
        accHonestMain G Ms lays words Z S hold cap (O) base pbase n z0 zn
          ⟨U, ⟨pending, last, acc⟩⟩ (fun kind k => pl kind (Fin.cast (hq kind).symm k)) y) →
      AccReads X h8 Z cap pq wVars base pbase
        (accTable a fbase
          (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩)) V)
        ((𝐑).scheme.hash ⟨(𝐑).scheme.key, n, z0, zn, U⟩) U.1.schedule.previous U.1.slots U.2
        pending last
        (claimCells G Ms lays words Z S hold (O) ⟨pending, last, acc⟩
          fun kind k => pl kind (Fin.cast (hq kind).symm k))
        (fun kind k => pl kind (Fin.cast (hq kind).symm k)) :=
    fun V same => accHonest_reads Z _ _ _ _ pending last _ _ inputs queries room blocks
      fun y range => by
        rw [accTable_outside _ _ (by omega)]
        exact same y range
  have reads := readsOf (pointTable 𝐖 (hostedFirst a (accEntries G Ms lays words Z S hold g
      ⟨pending, last, acc⟩))
    (accHonestMain G Ms lays words Z S hold cap (O) base pbase n z0 zn
      ⟨U, ⟨pending, last, acc⟩⟩ fun kind k => pl kind (Fin.cast (hq kind).symm k))) fun y range
          => outside _ y range
  have sats : ∀ kind, ∀ e ∈ pending kind ++
      (if kind = U.1.schedule.previous then [last] else []),
      ((𝐗).cs kind).toSystem.Sat e.1 e.2 := fun kind e member => by
    have satisfied : (S kind).Sat e.1 e.2 := sat kind e member
    rw [hS] at satisfied
    exact satisfied
  have shownOf : ∀ kind inst opening, acc kind = some (inst, opening) →
      ((hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩) kind).map
        fun f => (⟨f.1.claim.α, f.1.claim.τ, f.1.claim.η⟩ : AccShown (Fq4 Q r) (ℓ₀ + ℓ₁) ν)).map
          (fun s => (s.α, s.τ, s.η)) = some (inst.claim.α, inst.claim.τ, inst.claim.η) := by
    intro kind inst opening present
    rw [entryOf kind inst opening present]
    rfl
  have joint : ∀ kind entry, hostedFirst a (accEntries G Ms lays words Z S hold g
      ⟨pending, last, acc⟩) kind = some entry →
      JointClaim g ((𝐑).steps kind).step.code entry.2.1 entry.2.2 entry.1.claim.α
        entry.1.claim.μ (pl kind) (fun j => accSymbol X h8 Z cap pq (tableEnv wVars
          (accTable a fbase (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last,
              acc⟩))
            (pointTable 𝐖 (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last,
                acc⟩))
              (accHonestMain G Ms lays words Z S hold cap (O) base pbase n z0 zn
      ⟨U, ⟨pending, last, acc⟩⟩ fun kind k => pl kind (Fin.cast (hq kind).symm k))))) kind
          (Fin.cast (hq kind) j)) :=
    fun kind entry present => by
      rcases some : acc kind with _ | ⟨inst, opening⟩
      · exact absurd ((noneOf kind some).symm.trans present) (by simp)
      · obtain rfl : (inst, opening.msg, interpolant g opening.msg) = entry :=
          Option.some.inj ((entryOf kind inst opening some).symm.trans present)
        refine ⟨(sysMessage_interpolant g nodes _).symm, (holds kind inst opening some).1,
          fun j => ?_⟩
        refine Eq.trans ?_ (accReads_spotSymbol Z hc reads kind rfl (Fin.cast (hq kind) j)).symm
        rw [wordOf kind inst opening some]
        rfl
  obtain ⟨W', same, cleared⟩ := hidden_clears G Ms lays words Z S hold (hq := hq) hidden hX hc
    hν hQ hleaves g (CompactView.at pl ⟨n, z0, zn,
      hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩)⟩
      U.1.schedule.depths point 0)
    ⟨positive, below, within⟩ (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending,
        last, acc⟩))
    (fun _ => rfl) (hostedFirst_hosted a _) ((own _).trans (by omega)) (own _)
    ((own _).trans (by omega)) terms
    (accHonestMain G Ms lays words Z S hold cap (O) base pbase n z0 zn
      ⟨U, ⟨pending, last, acc⟩⟩ fun kind k => pl kind (Fin.cast (hq kind).symm k))
    (accReads_opens G Ms lays words Z S hold reads short out opens.pending _ _
      (fun kind digest present => by
        obtain ⟨inst, opening, some, hashed⟩ := accOpens kind digest present
        have shape := cellsOf kind inst opening some
        refine Eq.trans (congrArg ((𝐑).accHash kind) ?_) hashed
        refine Eq.trans (congrArg (fun shown => closeInstance X h8 Z cap pq shown _ kind)
          (shownOf kind inst opening some)) ?_
        exact accReads_instance Z reads kind inst
          (by rw [shape]; exact (rooted kind inst opening some).symm)
          (fun b => by rw [shape]; rfl) (fun j b => by rw [shape]; rfl))
      (fun kind none => by
        rcases digest : U.2.hacc.get kind with _ | d
        · rfl
        · obtain ⟨inst, opening, some, -⟩ := accOpens kind d digest
          have shown := shownOf kind inst opening some
          exact absurd (none.symm.trans shown) (by simp))
      (fun kind k => same.imp fun e => by
        subst e
        exact accReads_spotVerifies Z hleaves reads kind rfl k))
    (accRows_hold G Ms lays words Z S hold a fbase pbase _ _
      (fun kind k => reads.position kind k)
      (fun kind present => by
        rcases some : acc kind with _ | ⟨inst, opening⟩
        · have absent := noneOf kind some
          have gone : (hostedFirst a (accEntries G Ms lays words Z S hold g
              ⟨pending, last, acc⟩) kind).isSome = false := by
            rw [absent]
            rfl
          have shown : (hostedFirst a (accEntries G Ms lays words Z S hold g
              ⟨pending, last, acc⟩) kind).isSome = true := by
            have mapped : ((hostedFirst a (accEntries G Ms lays words Z S hold g
                ⟨pending, last, acc⟩) kind).map fun f =>
                  (⟨f.1.claim.α, f.1.claim.τ, f.1.claim.η⟩ :
                    AccShown (Fq4 Q r) (ℓ₀ + ℓ₁) ν)).isSome = true := present
            rwa [Option.isSome_map] at mapped
          exact absurd (gone.symm.trans shown) (by simp)
        · have entry := entryOf kind inst opening some
          have shape := cellsOf kind inst opening some
          have hostedKind : kindIndex kind < a := by
            by_contra far
            rw [hosted kind far] at some
            cases some
          refine ⟨fun i => ?_, fun b => ?_, fun j b => ?_⟩
          · refine (reads.root kind i).trans (Eq.trans ?_
              ((congrArg ofZ (accTable_root _ hostedKind entry sizes.digest i)).symm.trans
                (tableEnv_cell _ (Nat.lt_of_lt_of_le (headCell_inside (ℓz := ℓz)
                  (fbase := fbase) hostedKind (o := i.val)
                  (lt_of_lt_of_le i.isLt sizes.digest) 1 (by norm_num)).2 sizes.first)).symm))
            rw [shape]
            exact congrArg ofZ (congrFun (rooted kind inst opening some).symm i)
          · refine (reads.mu kind b).trans (Eq.trans ?_
              ((congrArg ofZ (accTable_mu _ hostedKind entry b)).symm.trans
                (tableEnv_cell _ (Nat.lt_of_lt_of_le (headCell_inside (ℓz := ℓz)
                  (fbase := fbase) hostedKind (o := 4 * 0 + b.val)
                  (by have := b.isLt; omega) 0 (by norm_num)).2 sizes.first)).symm))
            rw [shape, ofZ_toZ]
            rfl
          · refine (reads.x kind j b).trans (Eq.trans ?_
              ((congrArg ofZ (accTable_x _ hostedKind entry j b)).symm.trans
                (tableEnv_cell _ (Nat.lt_of_lt_of_le (headCell_inside (ℓz := ℓz)
                  (fbase := fbase) hostedKind (o := 4 * (j.val + 1) + b.val)
                  (by have := b.isLt; have := j.isLt; omega) 0 (by norm_num)).2
                  sizes.first)).symm))
            rw [shape, ofZ_toZ]
            rfl))
    (accReads_slots G Ms lays words Z reads short sats)
  obtain ⟨T, tableT⟩ : ∃ T : ℕ → ZMod Q, T = hiddenTable G Ms lays words Z S hold cap pq Ds hq hT
      hT2 a wVars fbase pbase base index lo hi tbase rows cubeBase
      (CompactView.at pl ⟨n, z0, zn,
      hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩)⟩
      U.1.schedule.depths point 0).hide
      (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩)) W' := ⟨_, rfl⟩
  have belowT : ∀ y, y < tbase → T y = W' y := fun y low => by
    rw [tableT]
    exact hiddenTable_below G Ms lays words Z S hold map _ _ W' low
  have fixedW : ∀ x, accTable a fbase (hostedFirst a (accEntries G Ms lays words Z S hold g
      ⟨pending, last, acc⟩))
      (pointTable 𝐖 (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩))
          W') x = W' x :=
    fun x => by
      have apart := hidden.apart
      rw [pointBlock_eq] at apart
      by_cases inFirst : fbase ≤ x ∧ x < fbase + firstWidth ℓz a
      · rw [same x (Or.inr ((own _).trans (by omega)))]
        exact (ite_eq_left inFirst).trans (ite_eq_left inFirst).symm
      · rw [accTable_apart _ (by omega)]
        by_cases inPoints : 𝐖 ≤ x ∧ x < 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν
        · rw [same x (Or.inl (by
            rw [pointBlock_eq]
            exact inPoints.2)), accTable_apart _ (by omega)]
          exact (ite_eq_left inPoints).trans (ite_eq_left inPoints).symm
        · exact pointTable_outside _ (by omega)
  have fixedT : ∀ x, accTable a fbase (hostedFirst a (accEntries G Ms lays words Z S hold g
      ⟨pending, last, acc⟩))
      (pointTable 𝐖 (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩))
          T) x = T x :=
    fun x => by
      rw [tableT]
      exact hiddenTable_fixed G Ms lays words Z S hold hidden map _ _ W' fixedW x
  have reads' := readsOf (pointTable 𝐖 (hostedFirst a (accEntries G Ms lays words Z S hold g
      ⟨pending, last, acc⟩)) T)
    fun y range => by
      rw [outside _ y range, belowT y (by omega),
        same y (range.imp (fun low => Nat.lt_of_lt_of_le low (Nat.le_add_right _ _))
          fun far => (own _).trans far.1), accTable_outside _ _ (by omega)]
      exact outside _ y range
  have claims : ∀ kind inst w c, hostedFirst a (accEntries G Ms lays words Z S hold g
      ⟨pending, last, acc⟩) kind = some (inst, w, c) →
      ((𝐗).cs kind).toSystem.bundle inst.claim.τ inst.claim.x w = inst.claim.η ∧
        ∑ n, c n * powerWeight g inst.claim.α n = inst.claim.μ :=
    fun kind inst w c present => ⟨by
      rcases some : acc kind with _ | ⟨inst', opening⟩
      · exact absurd ((noneOf kind some).symm.trans present) (by simp)
      · obtain ⟨rfl, tail⟩ := Prod.mk.inj
          (Option.some.inj ((entryOf kind inst' opening some).symm.trans present))
        obtain ⟨rfl, -⟩ := Prod.mk.inj tail
        have bundled := (holds kind _ opening some).2
        change (S kind).bundle _ _ _ = _ at bundled
        rw [hS] at bundled
        exact bundled,
      evaluation_of_claim (evaluates kind) (joint kind (inst, w, c) present)⟩
  refine ⟨(U.1.schedule.depths, T), fun batch => ?_⟩
  have whole : HiddenCleared G Ms lays words Z S hold cap pq Ds hq hT hT2 a wVars fbase pbase base
      index lo hi tbase g
      (cubeAt (Register.cubeCell (fun kind => (𝐗).cs kind) (fun _ => cap + 1) rows cubeBase))
      (hiddenCube G Ms lays words Z cap rows cubeBase)
      (CompactView.at pl ⟨n, z0, zn,
        hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩)⟩
        U.1.schedule.depths point batch).hide
      (fun x => algebraMap (ZMod Q) 𝐄 (T x)) := by
    rw [tableT]
    exact hidden_written G Ms lays words Z S hold hidden trees map hX hν hQ hleaves g _
      (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩))
      (fun kind => (CompactView.hide_isSome _ kind).trans (Option.isSome_map ..))
      (fun kind some => hostedFirst_hosted a _ kind (by
        rw [CompactView.hide_isSome] at some
        exact (Option.isSome_map ..).symm.trans some))
      ((own _).trans (by omega)) (lane _) W'
      (fun x => by
        by_cases inFirst : fbase ≤ x ∧ x < fbase + firstWidth ℓz a
        · refine Eq.trans ?_ (fixedW x)
          exact (ite_eq_left inFirst).trans (ite_eq_left inFirst).symm
        · exact accTable_apart _ (by omega))
      (cleared batch fun kind entry held =>
        ⟨jointAccepts_of_claim (evaluates kind) (joint kind entry held) point batch,
          evaluation_of_claim (evaluates kind) (joint kind entry held)⟩)
  have clearedT : D.Clears pl (n, z0, zn, accEntries G Ms lays words Z S hold g
      ⟨pending, last, acc⟩, accWords G Ms lays words Z S hold ⟨pending, last, acc⟩) point
      (U.1.schedule.depths, T) batch := by
    change HiddenCleared G Ms lays words Z S hold cap pq Ds hq hT hT2 a wVars fbase pbase base
      index lo hi tbase g _ _
      (CompactView.at pl ⟨n, z0, zn,
        hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩)⟩
        U.1.schedule.depths point batch).hide
      (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase
        (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩))
        (pointTable 𝐖 (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last,
            acc⟩)) T) x))
    rw [show (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase
        (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩))
        (pointTable 𝐖 (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last,
            acc⟩)) T) x)) =
      fun x => algebraMap (ZMod Q) 𝐄 (T x) from funext fun x => congrArg _ (fixedT x)]
    exact whole
  refine ⟨clearedT, hiddenRegister_starts G Ms lays words Z S hold sizes hidden trees hX hc hν hQ
    hleaves hS long g evaluates two cubed _ _ pl _ point _ batch clearedT claims, ?_, ?_, ?_⟩
  · have body : setup.body (n, z0, zn, accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩,
        accWords G Ms lays words Z S hold ⟨pending, last, acc⟩) (U.1.schedule.depths, T) =
        ⟨U, fun kind => (pending kind).map routedStep, routedStep last, _, _⟩ :=
      accReads_body G Ms lays words Z S hold (Ds := Ds) reads' short _ _
    change (⟨setup.opening _, point, setup.body _ _, batch⟩ :
      (𝐑).CloseTranscript Ds 𝐄).claim = _
    rw [body]
    refine congrArg (fun accs => (⟨n, z0, zn, some ⟨U, ⟨fun kind => (pending kind).map routedStep,
      routedStep last, accs⟩⟩⟩ : (𝐑).DirectCloseClaim Ds)) (funext fun kind => ?_)
    change (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩)
      kind).map _ = (acc kind).map _
    rcases some : acc kind with _ | ⟨inst, opening⟩
    · rw [noneOf kind some]
      rfl
    · rw [entryOf kind inst opening some]
      refine congrArg (fun paths => Option.some (inst,
        (⟨opening.msg, paths⟩ : ((𝐑).steps kind).SpotOpening (Ds kind)))) (funext fun j => ?_)
      have position : tableEnv wVars (accTable a fbase
          (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩))
          (pointTable 𝐖 (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last,
              acc⟩)) T))
          (posCell pq pbase kind j.val) = Fin.ofNat Q (binEquiv ν (pl kind j)).val :=
        reads'.position kind (Fin.cast (hq kind) j)
      change closePath X h8 Z cap pq _ kind (Fin.cast (hq kind) j) (placeAt ν _) = _
      rw [position, placeAt_const small]
      refine Eq.trans (accReads_spotPath Z hleaves reads' kind rfl (Fin.cast (hq kind) j)) ?_
      rw [wordOf kind inst opening some]
      rfl
  · intro kind inst w c present j
    rcases some : acc kind with _ | ⟨inst', opening⟩
    · exact absurd ((noneOf kind some).symm.trans present) (by simp)
    · obtain ⟨rfl, -⟩ := Prod.mk.inj
        (Option.some.inj ((entryOf kind inst' opening some).symm.trans present))
      have position : tableEnv wVars (accTable a fbase
          (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩))
          (pointTable 𝐖 (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last,
              acc⟩)) T))
          (posCell pq pbase kind j.val) = Fin.ofNat Q (binEquiv ν (pl kind j)).val :=
        reads'.position kind (Fin.cast (hq kind) j)
      have verified := accReads_spotVerifies Z hleaves reads' kind rfl (Fin.cast (hq kind) j)
      have back : pl kind (Fin.cast (hq kind).symm (Fin.cast (hq kind) j)) = pl kind j :=
        congrArg (pl kind) (Fin.ext rfl)
      have rootAt : 𝐂.rootAt (tableEnv wVars (accTable a fbase
          (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩))
          (pointTable 𝐖 (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last,
              acc⟩)) T)))
          kind = inst'.root := by
        funext i
        change toZ (tableEnv wVars _ (𝐂.root kind i)) = _
        rw [reads'.root, toZ_ofZ, cellsOf kind inst' opening some,
          rooted kind inst' opening some]
        rfl
      rw [back, rootAt, ← accSymbol_coords Z cap pq hc _ kind] at verified
      change Z.acc.VerifiesOn O inst'.root
        (Z.coords (accSymbol X h8 Z cap pq _ kind (Fin.cast (hq kind) j)))
        (closePath X h8 Z cap pq _ kind (Fin.cast (hq kind) j) (placeAt ν _))
      rw [position, placeAt_const small]
      exact verified
  · intro O' opened kind inst w c present j
    rcases some : acc kind with _ | ⟨inst', opening⟩
    · exact absurd ((noneOf kind some).symm.trans present) (by simp)
    · obtain ⟨rfl, -⟩ := Prod.mk.inj
        (Option.some.inj ((entryOf kind inst' opening some).symm.trans present))
      have position : tableEnv wVars (accTable a fbase
          (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩))
          (pointTable 𝐖 (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last,
              acc⟩)) T))
          (posCell pq pbase kind j.val) = Fin.ofNat Q (binEquiv ν (pl kind j)).val :=
        reads'.position kind (Fin.cast (hq kind) j)
      have back : pl kind (Fin.cast (hq kind).symm (Fin.cast (hq kind) j)) = pl kind j :=
        congrArg (pl kind) (Fin.ext rfl)
      have path := accReads_spotPath Z hleaves reads' kind rfl (Fin.cast (hq kind) j)
      have symbol := accReads_spotSymbol Z hc reads' kind rfl (Fin.cast (hq kind) j)
      have honest := opened kind inst' opening some (binEquiv ν (pl kind j))
      rw [cubeWord_symm_apply, Equiv.symm_apply_apply, ← wordOf kind inst' opening some,
        ← back, ← symbol, ← path] at honest
      change Z.acc.VerifiesOn O' inst'.root
        (Z.coords (accSymbol X h8 Z cap pq _ kind (Fin.cast (hq kind) j)))
        (closePath X h8 Z cap pq _ kind (Fin.cast (hq kind) j) (placeAt ν _))
      rw [position, placeAt_const small, ← back]
      exact honest

variable [DecidableEq (Fq4 Q r)]

/-- **Completeness of the game of the register that keeps the points committed, on a
permutation `O`.** Under the hypotheses of `hiddenRegister_honest_at_on` the prover has a
message at each move with which the game of `hiddenRegister` accepts at every challenge. The
clear claim of the accepted transcript is the claim with the honest openings on `O` at the
drawn elements and each step's witness as its slot reads it, the declared words are the
codewords of the accumulators' messages, the clear claim has the relaxed final predicate on
`O` at the drawn elements, the transcript is spot-checked, and its paths hash on `O`, and on
every function on which the honest paths on `O` open. No table is assumed. -/
theorem hiddenRegister_complete_on [CloseMode Z.acc]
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
    (cubed : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3)
    (nodes : Function.Injective fun j : Fin (2 ^ ℓz) => g ^ j.val)
    (own : ∀ P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq,
      𝐇 + hiddenWidth Z cap pq hT hT2 (𝐑).scheme.key P ≤ pbase)
    (lane : ∀ V : (𝐑).CompactView Ds (Slots ℕ) 𝐄,
      (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V).rows.length ≤
        rows)
    (queries : pbase + 2 * pq ≤ base) (blocks : base + 2 * (cap + 1) * 2 ^ ℓz ≤ fbase)
    (terms : ∀ kind, ∀ T ∈ ((𝐗).cs kind).terms, T.2 ≠ [])
    (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4)
    (same : CloseMode.Hashed Z.acc (O = Duplex.poseidonZ Q))
    (claim : (𝐑).DirectCloseClaim Ds) {p : DirectCloseProof (𝐑).types (𝐑).shape
      (SpotOpenings (𝐑).steps Ds)} (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts Ds (O) claim)
    (fits : AccClaimFitsOn G Ms lays words Z S hold cap a O claim) :
    CanEnsure (hiddenRegister G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees
        hX hc hν
      hQ hleaves hS long g evaluates two cubed
      (cubeAt (Register.cubeCell (fun kind => (𝐗).cs kind) (fun _ => cap + 1) rows cubeBase))
      (hiddenCube G Ms lays words Z cap rows cubeBase)).game fun res => ∃ T, res = some T ∧
      T.close.claim = routedClaim G Ms lays words Z S hold
        (coinClaim G Ms lays words Z S hold O T.coins.lists claim) ∧
      T.word = accWords G Ms lays words Z S hold p.close ∧
      (𝐑).DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧
      SpotChecked T ∧ PathsHashOn O T.close ∧
      ∀ O', AccOpensOn G Ms lays words Z S hold O O' p.close → PathsHashOn O' T.close := by
  refine DirectCloseCoin.Sided.game_complete_coins _
    (hiddenRegister_lossless G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX
      hc hν hQ hleaves hS long g evaluates two cubed _ _)
    (claim.steps, claim.z0, claim.zn, accEntries G Ms lays words Z S hold g p.close,
      accWords G Ms lays words Z S hold p.close)
    (fun T => T.close.claim = routedClaim G Ms lays words Z S hold
        (coinClaim G Ms lays words Z S hold O T.coins.lists claim) ∧
      T.word = accWords G Ms lays words Z S hold p.close ∧
      (𝐑).DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧
      SpotChecked T ∧ PathsHashOn O T.close ∧
      ∀ O', AccOpensOn G Ms lays words Z S hold O O' p.close → PathsHashOn O' T.close)
    fun x point => ?_
  obtain ⟨m, each⟩ := hiddenRegister_honest_at_on G Ms lays words Z S hold sizes hidden trees map
      hX hc hν hQ
    hleaves hS long g evaluates two cubed nodes own lane queries blocks terms O same
    claim proof accepts fits ((𝐑).placesAt Ds x.lists) point
  refine ⟨m, fun batch => ⟨(each batch).1, (each batch).2.1, (each batch).2.2.1, rfl, ?_, ?_,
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

/-- **Completeness of the game of the register that keeps the points committed.** Take a claim
with a final proof that the clear final verifier accepts on Poseidon2 and that fits the
register (`AccClaimFits`), and the layout and the cell map of `hiddenRegister_honest_at_on`.
Then the game of `hiddenRegister`, with the cube lanes' weights on the cells
`Register.cubeCell` and the tower members' weights `hiddenCube`, accepts with probability 1,
under the strategy `ensuring`. The clear claim of the accepted transcript is the claim with
the honest openings at the drawn elements and each step's witness as its slot reads it, the
declared words are the codewords of the accumulators' messages, the clear claim has the
relaxed final predicate at the drawn elements, and the transcript is spot-checked. -/
theorem hiddenRegister_complete [CloseMode Z.acc]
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
    (cubed : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3)
    (nodes : Function.Injective fun j : Fin (2 ^ ℓz) => g ^ j.val)
    (own : ∀ P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq,
      𝐇 + hiddenWidth Z cap pq hT hT2 (𝐑).scheme.key P ≤ pbase)
    (lane : ∀ V : (𝐑).CompactView Ds (Slots ℕ) 𝐄,
      (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V).rows.length ≤
        rows)
    (queries : pbase + 2 * pq ≤ base) (blocks : base + 2 * (cap + 1) * 2 ^ ℓz ≤ fbase)
    (terms : ∀ kind, ∀ T ∈ ((𝐗).cs kind).terms, T.2 ≠ [])
    (claim : (𝐑).DirectCloseClaim Ds) {p : DirectCloseProof (𝐑).types (𝐑).shape
      (SpotOpenings (𝐑).steps Ds)} (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts Ds (Duplex.poseidonZ Q) claim)
    (fits : AccClaimFits G Ms lays words Z S hold cap a claim) :
    prob (ensuring fun res => ∃ T, res = some T ∧
          T.close.claim = routedClaim G Ms lays words Z S hold
            (coinClaim G Ms lays words Z S hold (Duplex.poseidonZ Q) T.coins.lists claim) ∧
          T.word = accWords G Ms lays words Z S hold p.close ∧
          (𝐑).DirectCloseRelaxed Ds (Duplex.poseidonZ Q) T.coins.lists T.close.claim ∧
          SpotChecked T)
        (hiddenRegister G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν
      hQ hleaves hS long g evaluates two cubed
      (cubeAt (Register.cubeCell (fun kind => (𝐗).cs kind) (fun _ => cap + 1) rows cubeBase))
      (hiddenCube G Ms lays words Z cap rows cubeBase)).game
        (fun res => ∃ T, res = some T ∧
          T.close.claim = routedClaim G Ms lays words Z S hold
            (coinClaim G Ms lays words Z S hold (Duplex.poseidonZ Q) T.coins.lists claim) ∧
          T.word = accWords G Ms lays words Z S hold p.close ∧
          (𝐑).DirectCloseRelaxed Ds (Duplex.poseidonZ Q) T.coins.lists T.close.claim ∧
          SpotChecked T) = 1 :=
  ((hiddenRegister_complete_on G Ms lays words Z S hold sizes hidden trees map hX hc hν hQ
    hleaves hS long g evaluates two cubed nodes own lane queries blocks terms (Duplex.poseidonZ
        Q) (.of rfl)
    claim proof accepts fits).mono fun _ ⟨T, e, claimed, word, relaxed, spot, _⟩ =>
      ⟨T, e, claimed, word, relaxed, spot⟩).prob_one

end ProtogaLattice.Exec.Circuit.TwoSlotStep

import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccHonestOpens
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinComplete

/-!
# The honest prover of the register past the first refresh

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12.

`accSetup_clears` takes, at each draw of the positions, a table with the lane's checks, the
added rows, satisfied slots and each accumulator's `JointClaim`. Here that table is built from
a claim with hash accumulators that the clear final verifier accepts on Poseidon2, at any
positions, so completeness of the game of `accSetup` has no table among its hypotheses.

The game draws the positions after the first message, so the prover opens at positions that
its first message did not fix. It can because it holds each accumulator's message: the leaves
of the accumulator's tree are the symbols of the message's codeword, and the root of the
accumulator is the commitment to that codeword (`AccClaimFits`). The clear claim's own paths,
at the positions of the clear decider's sponge, are not read.

* `DirectCloseCoin.game_complete_coins`: **the game accepts a prover whose table clears the
  register**, with a property of the accepted transcript and the drawn elements.
* `accEntries`, `accWords`: **the honest first message**: each accumulator with its message
  and the coefficients of the message's interpolant, and the message's codeword as the word
  declared under its root.
* `placedClaim`, `coinClaim`: **the claim with each accumulator's honest paths** at given
  positions, and at the positions that drawn elements name.
* `spotKind`, `claimCells`, `accHonestMain`: **the honest main table** at given positions.
* `AccClaimFits`: **what the register asks of a claim**: at most `cap` pending steps a kind,
  accumulators of hosted kinds alone, and each accumulator's root the commitment to the
  codeword of its message.
* `accSetup_honest_at`: **the honest main message clears the batch** at any positions.
* `accSetup_honest_clears`: the same at each draw of the game.
* `coinClaim_relaxed`: the claim with the honest paths at any elements has the relaxed final
  predicate there.
* `routedClaim_coinClaim`: that claim is as its slots read it when the claim's steps are.
* `AccClaimFitsOn`, `accSetup_honest_at_on`, `accSetup_honest_clears_on`,
  `accSetup_complete_on`: the same on a permutation `O`, which is Poseidon2 in the deployed mode
  and any function in the ideal mode of the lane, with the clear check of the paths on `O`
  (`PathsHashOn`).
* `AccOpensOn`, `accOpensOn_self`: the honest paths on `O` open on `O'`. The accepted
  transcript's paths hash on every such `O'`, so the prover built with `O` is accepted on `O'`.
* `accSetup_complete`: **completeness.** The game of `accSetup` accepts with probability 1,
  on a transcript whose clear claim is `routedClaim` of `coinClaim` at the drawn elements,
  whose declared words are the codewords, and that has `DirectCloseRelaxed` and
  `SpotChecked`.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type}
  [Field E] [Algebra E K] [Fintype E] [DecidableEq E] [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K]

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  (S : R.DirectCloseCoin Ds Shown O E Paths)

/-- **The game accepts a prover whose table clears the register, on a transcript with a
property of the drawn elements.** The prover names the first message `f`. At each draw `x` of
the positions and each consistency point it has a main message whose table clears the batch at
every batching challenge, with true bundled claims and a property `Good` of the two tables, the
draw `x` and the declared words. Then the game accepts at every challenge and the accepted
transcript has `Good`. -/
theorem game_complete_coins (lossless : S.Lossless) (f : S.First)
    (Good : R.CoinTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      S.Clears (R.placesAt Ds x.lists) f point m batch ∧
        Bundled (S.transcript f point m batch) ∧
        Good ⟨S.transcript f point m batch, x, S.word f⟩) :
    CanEnsure S.game fun res => ∃ T, res = some T ∧ Good T := by
  refine ⟨some f, fun x point => ?_⟩
  obtain ⟨m, each⟩ := honest x point
  refine ⟨some m, fun batch => ?_⟩
  obtain ⟨cleared, bundled, good⟩ := each batch
  refine (S.argument_complete lossless _ f point m batch cleared bundled).bind _ ?_
  rintro _ rfl
  exact ⟨_, rfl, good⟩

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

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

/-! ## The honest first message -/

/-- **The honest first message's accumulators**: each accumulator of the final proof with its
message and the coefficients of the message's interpolant on the nodes `g^j`. -/
noncomputable def accEntries (g : Fq4 Q r) (f : (𝐑).DirectClose Ds) (kind : CircuitKind) :
    Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz) :=
  (f.acc kind).map fun aW => (aW.1, aW.2.msg, interpolant g aW.2.msg)

/-- **The word that the honest first message declares under each root**: the codeword of the
accumulator's message, and zero for a kind with no accumulator. -/
def accWords (f : (𝐑).DirectClose Ds) (kind : CircuitKind) : (Fin ν → Bool) → Fq4 Q r :=
  ((f.acc kind).map fun aW => ((𝐑).steps kind).step.code.encode aW.2.msg).getD 0

/-! ## The claim with the honest paths -/

/-- **The claim with each accumulator's honest paths at the positions `pl`**: each
accumulator keeps its instance and its message, and its paths are the honest paths to `pl` in
the tree of the message's codeword on `O`. -/
def placedClaim {rt : ℕ} (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (claim : (𝐑).DirectCloseClaim Ds) :
    (𝐑).DirectCloseClaim Ds :=
  ⟨claim.steps, claim.z0, claim.zn, claim.proof.map fun p =>
    ⟨p.running, ⟨p.close.pending, p.close.last, fun kind =>
      (p.close.acc kind).map fun aW => (aW.1, ⟨aW.2.msg, fun j =>
        ((𝐑).steps kind).acc.openAt O ((𝐑).steps kind).accHeight
          (fun i => ((𝐑).steps kind).coords
            ((cubeWord ν).symm (((𝐑).steps kind).step.code.encode aW.2.msg) i))
          (binEquiv ν (pl kind j))⟩)⟩⟩⟩

/-- **The claim with each accumulator's honest opening at the positions that the elements `l`
name** (`coinOpen`). -/
def coinClaim {rt : ℕ} (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4)
    (l : CircuitKind → List (ZMod Q)) (claim : (𝐑).DirectCloseClaim Ds) :
    (𝐑).DirectCloseClaim Ds :=
  placedClaim G Ms lays words Z S hold O ((𝐑).placesAt Ds l) claim

/-- The claim at the positions of `l` has each accumulator's `coinOpen`. -/
theorem coinClaim_acc {rt : ℕ} (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4)
    (l : CircuitKind → List (ZMod Q)) (claim : (𝐑).DirectCloseClaim Ds)
    {p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps Ds)}
    (proof : claim.proof = some p) :
    coinClaim G Ms lays words Z S hold O l claim =
      ⟨claim.steps, claim.z0, claim.zn, some ⟨p.running, ⟨p.close.pending, p.close.last,
        fun kind => (p.close.acc kind).map fun aW =>
          (aW.1, ((𝐑).steps kind).coinOpen (Ds kind) O aW.2.witness (l kind))⟩⟩⟩ := by
  unfold coinClaim placedClaim
  rw [proof]
  rfl

/-! ## The honest main table -/

/-- **A kind's accumulator columns of a word**: the commitment to the word on `O` as the root,
`µ` and `x` on their coordinates, the word's symbol at each query's position as its leaf, and
the children along the honest path to that position. -/
def spotKind {rt : ℕ} (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4)
    (word : (Fin ν → Bool) → Fq4 Q r) (mu : Fq4 Q r) (x : Fin (4 + 4) → Fq4 Q r)
    (places : Fin pq → Fin ν → Bool) : KindCells Z.acc Z.accHeight pq where
  root := treeCommit Z.acc O Z.accHeight Z.coords word
  mu := mu.coord
  x j := (x j).coord
  leaf k := Z.coords (word (places k))
  kid k l j c := pathKid (Z.acc.openAt O Z.accHeight
    (fun i => Z.coords ((cubeWord ν).symm word i)) (binEquiv ν (places k))) l.val j c

/-- **Each kind's accumulator columns of a final proof**: `spotKind` of the word `accWords`
with the accumulator's `µ` and `x`, zero for a kind with no accumulator. -/
def claimCells {rt : ℕ} (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4)
    (f : (𝐑).DirectClose Ds) (places : CircuitKind → Fin pq → Fin ν → Bool)
    (kind : CircuitKind) : KindCells Z.acc Z.accHeight pq :=
  spotKind Z O (accWords G Ms lays words Z S hold f kind)
    (((f.acc kind).map fun aW => aW.1.claim.μ).getD 0)
    (((f.acc kind).map fun aW => aW.1.claim.x).getD 0) (places kind)

variable (cap) in
/-- **The honest main table at the positions `places`**: `accHonestTable` of the statement's
hash, the last running instance, the uncertified steps and each kind's accumulator columns. -/
def accHonestMain {rt : ℕ} (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4)
    (base pbase n : ℕ) (z0 zn : (𝐑).types.State)
    (p : DirectCloseProof (𝐑).types (𝐑).shape (SpotOpenings (𝐑).steps Ds))
    (places : CircuitKind → Fin pq → Fin ν → Bool) : ℕ → ZMod Q :=
  accHonestTable Z cap pq base pbase ((𝐑).scheme.hash ⟨(𝐑).scheme.key, n, z0, zn, p.running⟩)
    p.running.1.schedule.previous p.running.1.slots p.running.2 p.close.pending p.close.last
    (claimCells G Ms lays words Z S hold O p.close places) places

section Spot

variable {wVars base pbase : ℕ} {W : ℕ → ZMod Q} {hash : Fin 4 → Fin Q}
  {prev : CircuitKind} {accs : Slots (LaneAccC (RqC Q 64) (Fq2 Q r) κ ℓ₀ ℓ₁ 4 ℓ₂ t 64)}
  {side : RState Q}
  {pending : CircuitKind → List ((Fin (4 + 4) → ZMod Q) × (Fin (2 ^ ℓz) → ZMod Q))}
  {last : (Fin (4 + 4) → ZMod Q) × (Fin (2 ^ ℓz) → ZMod Q)}
  {cells : CircuitKind → KindCells Z.acc Z.accHeight pq}
  {places : CircuitKind → Fin pq → Fin ν → Bool} {rt : ℕ}
  {O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4} {word : (Fin ν → Bool) → Fq4 Q r}
  {mu : Fq4 Q r} {x : Fin (4 + 4) → Fq4 Q r}

/-- **A query's path on the lane's columns is the honest path** to its position in the tree of
the word, on a table that holds `spotKind` of the word. -/
theorem accReads_spotPath (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (reads : AccReads X h8 Z cap pq wVars base pbase W hash prev accs side pending last cells
      places) (kind : CircuitKind) (shape : cells kind = spotKind Z O word mu x (places kind))
    (k : Fin pq) :
    closePath X h8 Z cap pq (tableEnv wVars W) kind k (places kind k) =
      Z.acc.openAt O Z.accHeight (fun i => Z.coords ((cubeWord ν).symm word i))
        (binEquiv ν (places kind k)) := by
  have runs := Z.acc.map_fst_openAt O hleaves (fun i => Z.coords ((cubeWord ν).symm word i))
    (binEquiv ν (places kind k))
  have height := congrArg List.length runs
  rw [List.length_map, length_digits _ _ (lt_of_lt_of_le (Fin.isLt _) hleaves)] at height
  exact accReads_path Z reads kind k (places kind k) _ height runs fun l j c => by
    rw [shape]
    rfl

/-- **Each query's leaf opens the root along its path**, on a table that holds `spotKind` of a
word. -/
theorem accReads_spotVerifies (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (reads : AccReads X h8 Z cap pq wVars base pbase W hash prev accs side pending last cells
      places) (kind : CircuitKind) (shape : cells kind = spotKind Z O word mu x (places kind))
    (k : Fin pq) :
    Z.acc.VerifiesOn O (𝐂.rootAt (tableEnv wVars W) kind) (𝐂.leafAt (tableEnv wVars W) kind k)
      (closePath X h8 Z cap pq (tableEnv wVars W) kind k (places kind k)) := by
  have rootAt : 𝐂.rootAt (tableEnv wVars W) kind =
      Z.acc.commit O Z.accHeight fun i => Z.coords ((cubeWord ν).symm word i) := by
    funext i
    change toZ (tableEnv wVars W (𝐂.root kind i)) = _
    rw [reads.root, toZ_ofZ, shape]
    rfl
  have leafAt : 𝐂.leafAt (tableEnv wVars W) kind k =
      (fun i => Z.coords ((cubeWord ν).symm word i)) (binEquiv ν (places kind k)) := by
    funext i
    change toZ (tableEnv wVars W (𝐂.leaf kind k i)) = _
    rw [reads.leaf, toZ_ofZ, shape]
    change Z.coords (word (places kind k)) i = Z.coords _ i
    rw [cubeWord_symm_apply, Equiv.symm_apply_apply]
  rw [rootAt, leafAt, accReads_spotPath Z hleaves reads kind shape k]
  exact Z.acc.verifiesOn_openAt O hleaves _ _

/-- **A query's opened symbol is the word's symbol at its position**, on a table that holds
`spotKind` of the word. -/
theorem accReads_spotSymbol (hc : TowerCoords Z)
    (reads : AccReads X h8 Z cap pq wVars base pbase W hash prev accs side pending last cells
      places) (kind : CircuitKind) (shape : cells kind = spotKind Z O word mu x (places kind))
    (k : Fin pq) :
    accSymbol X h8 Z cap pq (tableEnv wVars W) kind k = word (places kind k) :=
  accReads_symbol Z hc reads kind k _ (by rw [shape]; rfl)

end Spot

/-! ## The honest main message clears the register -/

/-- **What the register asks of a claim with a final proof**: at most `cap` pending steps a
kind, an accumulator of hosted kinds alone, and each accumulator's root the commitment on
Poseidon2 to the codeword of its message. -/
def AccClaimFits (cap a : ℕ) (claim : (𝐑).DirectCloseClaim Ds) : Prop :=
  ∀ p, claim.proof = some p →
    (∀ kind, (p.close.pending kind).length ≤ cap) ∧
    (∀ kind, ¬kindIndex kind < a → p.close.acc kind = none) ∧
    ∀ kind inst opening, p.close.acc kind = some (inst, opening) →
      inst.root = treeCommit Z.acc (Duplex.poseidonZ Q) Z.accHeight Z.coords
        (((𝐑).steps kind).step.code.encode opening.msg)

/-- **What the register asks of a claim with a final proof, on the permutation `O`**: at most `cap` pending steps a
kind, an accumulator of hosted kinds alone, and each accumulator's root the commitment on
`O` to the codeword of its message. -/
def AccClaimFitsOn (cap a : ℕ)
    (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4) (claim : (𝐑).DirectCloseClaim Ds) : Prop :=
  ∀ p, claim.proof = some p →
    (∀ kind, (p.close.pending kind).length ≤ cap) ∧
    (∀ kind, ¬kindIndex kind < a → p.close.acc kind = none) ∧
    ∀ kind inst opening, p.close.acc kind = some (inst, opening) →
      inst.root = treeCommit Z.acc (O) Z.accHeight Z.coords
        (((𝐑).steps kind).step.code.encode opening.msg)

/-- **The honest paths on `O` of a final proof's accumulators open on `O'`**: for each
accumulator and each position, the honest path on `O` to the position in the tree of the
codeword of the accumulator's message opens the codeword's symbol there under the
accumulator's root on `O'`. -/
def AccOpensOn (O O' : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4)
    (f : (𝐑).DirectClose Ds) : Prop :=
  ∀ kind inst opening, f.acc kind = some (inst, opening) → ∀ i : Fin (2 ^ ν),
    Z.acc.VerifiesOn O' inst.root
      (Z.coords ((cubeWord ν).symm (((𝐑).steps kind).step.code.encode opening.msg) i))
      (Z.acc.openAt O Z.accHeight
        (fun i => Z.coords ((cubeWord ν).symm (((𝐑).steps kind).step.code.encode opening.msg) i))
        i)

/-- The honest paths on `O` open on `O` when each accumulator's root is the commitment on `O`
to the codeword of its message. -/
theorem accOpensOn_self (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (O : RoK.Block (ZMod Q) 12 4 → RoK.Block (ZMod Q) 12 4) (f : (𝐑).DirectClose Ds)
    (rooted : ∀ kind inst opening, f.acc kind = some (inst, opening) →
      inst.root = treeCommit Z.acc O Z.accHeight Z.coords
        (((𝐑).steps kind).step.code.encode opening.msg)) :
    AccOpensOn G Ms lays words Z S hold O O f := fun kind inst opening present i => by
  rw [rooted kind inst opening present]
  exact Z.acc.verifiesOn_openAt O hleaves _ i

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q}

/-- **The honest prover's main message clears the register, at any positions, on a permutation
`O`.** Take a claim with a final proof that the clear final verifier accepts on `O` and that
fits the register on `O` (`AccClaimFitsOn`), a generator whose first `2^ℓz` powers are
distinct, and a layout in which the closing lane's columns end before the positions' cells, the
positions' cells before the step slots and the step slots before the first table. In the
deployed mode `O` is Poseidon2, the function that the lane's rows hash on. In the ideal mode
`O` is any function: the lane holds no hash of a tree. Then at any positions `pl` and any
consistency point the prover of `accSetup` whose first message is `accEntries` with the words
`accWords` has a main message that clears the batch at every batching challenge, with a
transcript that has true bundled claims, whose clear claim is the claim with the honest paths
on `O` at `pl` and each step's witness as its slot reads it, and whose paths hash on `O` to
the opened symbols (`PathsHashOn`). The opened symbols and paths are the honest ones on `O`, so
the paths hash on every function `O'` on which the honest paths on `O` open (`AccOpensOn`). -/
theorem accSetup_honest_at_on [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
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
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (point : Fin ℓz → 𝐄) :
    let setup := accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves
      hS long g evaluates two
    ∃ m, ∀ batch,
      setup.Clears pl (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch ∧
        Bundled (setup.transcript (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch) ∧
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
  intro setup
  have small : 2 ^ ν < Q := lt_of_le_of_lt hleaves hQ
  have inputs : 𝐖 ≤ pbase := (Nat.le_add_right _ _).trans
    (own ⟨n, z0, zn, U.1.schedule.depths, fun _ => none, fun _ _ _ => false⟩)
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
  have reads := readsOf _ fun _ _ => rfl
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
  obtain ⟨W', same, cleared⟩ := accSetup_clears G Ms lays words Z S hold (hq := hq) sizes hX hc
    hν hQ hleaves hS long g evaluates two pl
    (n, z0, zn, accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩,
      accWords G Ms lays words Z S hold ⟨pending, last, acc⟩) point U.1.schedule.depths 0
    ⟨positive, below, within⟩ ((own _).trans (by omega)) (own _) ((own _).trans (by omega)) terms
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
    (fun kind entry present => by
      rcases some : acc kind with _ | ⟨inst, opening⟩
      · exact absurd ((noneOf kind some).symm.trans present) (by simp)
      · obtain rfl : (inst, opening.msg, interpolant g opening.msg) = entry :=
          Option.some.inj ((entryOf kind inst opening some).symm.trans present)
        refine ⟨(sysMessage_interpolant g nodes _).symm, (holds kind inst opening some).1,
          fun j => ?_⟩
        refine Eq.trans ?_ (accReads_spotSymbol Z hc reads kind rfl (Fin.cast (hq kind) j)).symm
        rw [wordOf kind inst opening some]
        rfl)
  have reads' := readsOf W' fun y range => by
    rw [same y (range.imp id fun far => (own _).trans far.1)]
    exact accTable_outside _ _ (by omega)
  refine ⟨(U.1.schedule.depths, W'), fun batch => ⟨cleared batch, ?_, ?_, ?_, ?_⟩⟩
  · intro kind inst w c present
    rcases some : acc kind with _ | ⟨inst', opening⟩
    · exact absurd ((noneOf kind some).symm.trans present) (by simp)
    · obtain ⟨rfl, tail⟩ := Prod.mk.inj
        (Option.some.inj ((entryOf kind inst' opening some).symm.trans present))
      obtain ⟨rfl, -⟩ := Prod.mk.inj tail
      exact (holds kind _ opening some).2
  · have body : setup.body (n, z0, zn, accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩,
        accWords G Ms lays words Z S hold ⟨pending, last, acc⟩) (U.1.schedule.depths, W') =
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
          (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩)) W')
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
          (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩)) W')
          (posCell pq pbase kind j.val) = Fin.ofNat Q (binEquiv ν (pl kind j)).val :=
        reads'.position kind (Fin.cast (hq kind) j)
      have verified := accReads_spotVerifies Z hleaves reads' kind rfl (Fin.cast (hq kind) j)
      have back : pl kind (Fin.cast (hq kind).symm (Fin.cast (hq kind) j)) = pl kind j :=
        congrArg (pl kind) (Fin.ext rfl)
      have rootAt : 𝐂.rootAt (tableEnv wVars (accTable a fbase
          (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩)) W'))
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
          (hostedFirst a (accEntries G Ms lays words Z S hold g ⟨pending, last, acc⟩)) W')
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

/-- **The honest prover's main message clears the register, at any positions.** Take a claim
with a final proof that the clear final verifier accepts on Poseidon2 and that fits the
register (`AccClaimFits`), a generator whose first `2^ℓz` powers are distinct, and a layout in
which the closing lane's columns end before the positions' cells, the positions' cells before
the step slots and the step slots before the first table. Then at any positions `pl` and any
consistency point the prover of `accSetup` whose first message is `accEntries` with the words
`accWords` has a main message that clears the batch at every batching challenge, with a
transcript that has true bundled claims and whose clear claim is the claim with the honest
paths at `pl` and each step's witness as its slot reads it. -/
theorem accSetup_honest_at [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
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
    (claim : (𝐑).DirectCloseClaim Ds) {p : DirectCloseProof (𝐑).types (𝐑).shape
      (SpotOpenings (𝐑).steps Ds)} (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts Ds (Duplex.poseidonZ Q) claim)
    (fits : AccClaimFits G Ms lays words Z S hold cap a claim)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (point : Fin ℓz → 𝐄) :
    let setup := accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves
      hS long g evaluates two
    ∃ m, ∀ batch,
      setup.Clears pl (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch ∧
        Bundled (setup.transcript (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch) ∧
        (setup.transcript (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch).claim =
          routedClaim G Ms lays words Z S hold
            (placedClaim G Ms lays words Z S hold (Duplex.poseidonZ Q) pl claim) := by
  intro setup
  obtain ⟨m, each⟩ := accSetup_honest_at_on G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS
    long g evaluates two nodes own queries blocks terms (Duplex.poseidonZ Q) (.of rfl) claim proof
    accepts fits pl point
  exact ⟨m, fun batch => ⟨(each batch).1, (each batch).2.1, (each batch).2.2.1⟩⟩

/-- **The honest prover's main message clears the register at each draw of the game, on a
function `O`.** At the positions that a draw of elements names and at any consistency point,
the prover of `accSetup_honest_at_on` has a main message that clears the batch at every
batching challenge, with true bundled claims, the clear claim of the transcript is the claim
with the honest openings on `O` at the drawn elements and each step's witness as its slot reads
it, and the transcript's paths hash on `O`, and on every function on which the honest paths on
`O` open (`AccOpensOn`). In the deployed mode `O` is Poseidon2. -/
theorem accSetup_honest_clears_on [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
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
    let setup := accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves
      hS long g evaluates two
    ∀ (x : SpotCoins Ds) (point : Fin ℓz → 𝐄), ∃ m, ∀ batch,
      setup.Clears ((𝐑).placesAt Ds x.lists) (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch ∧
        Bundled (setup.transcript (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch) ∧
        (setup.transcript (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch).claim =
          routedClaim G Ms lays words Z S hold
            (coinClaim G Ms lays words Z S hold (O) x.lists claim) ∧
        PathsHashOn O (setup.transcript (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch) ∧
        ∀ O', AccOpensOn G Ms lays words Z S hold O O' p.close →
          PathsHashOn O' (setup.transcript (claim.steps, claim.z0, claim.zn,
            accEntries G Ms lays words Z S hold g p.close,
            accWords G Ms lays words Z S hold p.close) point m batch) :=
  fun x point => accSetup_honest_at_on G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS long g
    evaluates two nodes own queries blocks terms O same claim proof accepts fits
    ((𝐑).placesAt Ds x.lists) point

/-- **The honest prover's main message clears the register at each draw of the game.** At the
positions that a draw of elements names and at any consistency point, the prover of
`accSetup_honest_at` has a main message that clears the batch at every batching challenge,
with true bundled claims, and the clear claim of the transcript is the claim with the honest
openings at the drawn elements and each step's witness as its slot reads it. -/
theorem accSetup_honest_clears [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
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
    (claim : (𝐑).DirectCloseClaim Ds) {p : DirectCloseProof (𝐑).types (𝐑).shape
      (SpotOpenings (𝐑).steps Ds)} (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts Ds (Duplex.poseidonZ Q) claim)
    (fits : AccClaimFits G Ms lays words Z S hold cap a claim) :
    let setup := accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves
      hS long g evaluates two
    ∀ (x : SpotCoins Ds) (point : Fin ℓz → 𝐄), ∃ m, ∀ batch,
      setup.Clears ((𝐑).placesAt Ds x.lists) (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch ∧
        Bundled (setup.transcript (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch) ∧
        (setup.transcript (claim.steps, claim.z0, claim.zn,
          accEntries G Ms lays words Z S hold g p.close,
          accWords G Ms lays words Z S hold p.close) point m batch).claim =
          routedClaim G Ms lays words Z S hold
            (coinClaim G Ms lays words Z S hold (Duplex.poseidonZ Q) x.lists claim) := by
  intro setup x point
  obtain ⟨m, each⟩ := accSetup_honest_clears_on G Ms lays words Z S hold sizes hX hc hν hQ hleaves
    hS long g evaluates two nodes own queries blocks terms (Duplex.poseidonZ Q) (.of rfl) claim
    proof accepts fits x point
  exact ⟨m, fun batch => ⟨(each batch).1, (each batch).2.1, (each batch).2.2.1⟩⟩

/-! ## The accepted transcript -/

/-- **The claim with the honest openings at any elements has the relaxed final predicate
there**, with each step's witness as its slot reads it: for a claim that the clear final
verifier accepts on `O` and whose accumulators' roots are the commitments on `O` to the
codewords of their messages. -/
theorem coinClaim_relaxed (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem) {rt : ℕ}
    (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4) (claim : (𝐑).DirectCloseClaim Ds)
    (accepts : (𝐑).DirectCloseAccepts Ds O claim)
    (rooted : ∀ p, claim.proof = some p → ∀ kind inst opening,
      p.close.acc kind = some (inst, opening) →
        inst.root = treeCommit Z.acc O Z.accHeight Z.coords
          (((𝐑).steps kind).step.code.encode opening.msg))
    (l : CircuitKind → List (ZMod Q)) :
    (𝐑).DirectCloseRelaxed Ds O l (routedClaim G Ms lays words Z S hold
      (coinClaim G Ms lays words Z S hold O l claim)) := by
  have routed := ((𝐑).directCloseAccepts_iff O _).mp
    (routedClaim_accepts G Ms lays words Z S hold hS O claim accepts)
  have clear := ((𝐑).directCloseAccepts_iff_at Ds O _).mp accepts
  obtain ⟨n, z0, zn, proof⟩ := claim
  rcases proof with _ | ⟨U, ⟨pending, last, acc⟩⟩
  · exact ⟨routed.1, fun p held => by cases held⟩
  · obtain ⟨⟨below, positive, out, within, opens, sat⟩, rest⟩ := routed
    have spot : ∀ kind inst opening, acc kind = some (inst, opening) →
        ((𝐑).steps kind).SpotAcceptsAt (Ds kind) O inst opening
          (((𝐑).steps kind).spotSqueezeOn (Ds kind) O inst opening.msg) := (clear.2 _ rfl).1
    have roots : ∀ kind inst opening, acc kind = some (inst, opening) →
        inst.root = treeCommit Z.acc O Z.accHeight Z.coords
          (((𝐑).steps kind).step.code.encode opening.msg) := rooted _ rfl
    have accOpens : ∀ kind d, U.2.hacc.get kind = some d →
        ∃ inst opening, acc kind = some (inst, opening) ∧ (𝐑).accHash kind inst = d := opens.acc
    refine ⟨⟨below, positive, out, within, ⟨opens.pending, fun kind d present => ?_⟩, sat⟩,
      fun p' held => ?_⟩
    · obtain ⟨inst, opening, some, hashed⟩ := accOpens kind d present
      refine ⟨inst, ((𝐑).steps kind).coinOpen (Ds kind) O opening.witness (l kind), ?_, hashed⟩
      change (acc kind).map _ = _
      rw [some]
      rfl
    · obtain rfl := Option.some.inj held
      refine ⟨fun kind inst opening present => ?_, (rest _ rfl).2⟩
      have mapped : (acc kind).map (fun aW => (aW.1,
          ((𝐑).steps kind).coinOpen (Ds kind) O aW.2.witness (l kind))) =
          Option.some (inst, opening) := present
      rcases some : acc kind with _ | ⟨inst', opening'⟩
      · rw [some] at mapped
        cases mapped
      · rw [some] at mapped
        obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj mapped)
        exact spotAcceptsAt_coinOpen (Z := (𝐑).steps kind) (D := Ds kind) hleaves
          ⟨roots kind _ opening' some, rfl, (spot kind _ opening' some).2.2.2⟩ (l kind)

/-- **The claim with the honest openings is already as its slots read it** when each pending
step and the last step of the claim is. -/
theorem routedClaim_coinClaim {rt : ℕ}
    (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4) (l : CircuitKind → List (ZMod Q))
    (claim : (𝐑).DirectCloseClaim Ds)
    (fixed : ∀ p, claim.proof = some p →
      (∀ kind, (p.close.pending kind).map routedStep = p.close.pending kind) ∧
        routedStep p.close.last = p.close.last) :
    routedClaim G Ms lays words Z S hold (coinClaim G Ms lays words Z S hold O l claim) =
      coinClaim G Ms lays words Z S hold O l claim := by
  refine routedClaim_eq G Ms lays words Z S hold _ fun placed held => ?_
  obtain ⟨n, z0, zn, proof⟩ := claim
  rcases proof with _ | p
  · cases held
  · obtain rfl := Option.some.inj held
    exact fixed p rfl

/-- The word that the honest first message declares under a root is the codeword of the
message in the first table. -/
theorem accWords_entry (g : Fq4 Q r) (f : (𝐑).DirectClose Ds) (a : ℕ) (kind : CircuitKind)
    {inst : AccInstance (Fin Z.acc.digest → ZMod Q) (Fq4 Q r) (ℓ₀ + ℓ₁) (4 + 4) ν}
    {w c : Fin (2 ^ ℓz) → Fq4 Q r}
    (entry : hostedFirst a (accEntries G Ms lays words Z S hold g f) kind = some (inst, w, c)) :
    accWords G Ms lays words Z S hold f kind = ((𝐑).steps kind).step.code.encode w := by
  unfold hostedFirst at entry
  split_ifs at entry
  have mapped : (f.acc kind).map (fun aW => (aW.1, aW.2.msg, interpolant g aW.2.msg)) =
      Option.some (inst, w, c) := entry
  change ((f.acc kind).map _).getD 0 = _
  rcases some : f.acc kind with _ | ⟨inst', opening⟩
  · rw [some] at mapped
    cases mapped
  · rw [some] at mapped
    obtain ⟨-, tail⟩ := Prod.mk.inj (Option.some.inj mapped)
    obtain ⟨rfl, -⟩ := Prod.mk.inj tail
    rfl

/-! ## Completeness -/

variable [DecidableEq (Fq4 Q r)]

/-- **Completeness of the game on the setup past the first refresh, on a permutation `O`.**
Take a claim with a final proof that the clear final verifier accepts on `O` and that fits the
register on `O` (`AccClaimFitsOn`), a generator whose first `2^ℓz` powers are distinct, and a
layout in which the closing lane's columns end before the positions' cells, the positions'
cells before the step slots and the step slots before the first table. In the deployed mode
`O` is Poseidon2. In the ideal mode `O` is any function. Then the prover has a message at each
move with which the game of `accSetup` accepts at every challenge. The clear claim of the
accepted transcript is the claim with the honest openings on `O` at the drawn elements and
each step's witness as its slot reads it, the declared words are the codewords of the
accumulators' messages, the clear claim has the relaxed final predicate on `O` at the drawn
elements, the transcript is spot-checked, and its paths hash on `O` (`PathsHashOn`), and on
every function on which the honest paths on `O` open (`AccOpensOn`).

The prover's first message is the statement, `accEntries` and `accWords`. Its main message is
the claim's depths and the table `accHonestMain` on `O` at the drawn positions, completed on
the closing lane's own columns (`accSetup_clears`). No table is assumed. -/
theorem accSetup_complete_on [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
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
    CanEnsure (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
        long g evaluates two).game fun res => ∃ T, res = some T ∧
      T.close.claim = routedClaim G Ms lays words Z S hold
        (coinClaim G Ms lays words Z S hold O T.coins.lists claim) ∧
      T.word = accWords G Ms lays words Z S hold p.close ∧
      (𝐑).DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧
      SpotChecked T ∧ PathsHashOn O T.close ∧
      ∀ O', AccOpensOn G Ms lays words Z S hold O O' p.close → PathsHashOn O' T.close := by
  refine DirectCloseCoin.game_complete_coins _
    (accSetup_lossless G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves
      hS long g evaluates two)
    (claim.steps, claim.z0, claim.zn, accEntries G Ms lays words Z S hold g p.close,
      accWords G Ms lays words Z S hold p.close)
    (fun T => T.close.claim = routedClaim G Ms lays words Z S hold
        (coinClaim G Ms lays words Z S hold O T.coins.lists claim) ∧
      T.word = accWords G Ms lays words Z S hold p.close ∧
      (𝐑).DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧
      SpotChecked T ∧ PathsHashOn O T.close ∧
      ∀ O', AccOpensOn G Ms lays words Z S hold O O' p.close → PathsHashOn O' T.close)
    fun x point => ?_
  obtain ⟨m, each⟩ := accSetup_honest_clears_on G Ms lays words Z S hold sizes hX hc hν hQ hleaves
    hS long g evaluates two nodes own queries blocks terms O same claim proof accepts fits x point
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

/-- **Completeness of the game on the setup past the first refresh.** Take a claim with a
final proof that the clear final verifier accepts on Poseidon2 and that fits the register
(`AccClaimFits`), a generator whose first `2^ℓz` powers are distinct, and a layout in which the
closing lane's columns end before the positions' cells, the positions' cells before the step
slots and the step slots before the first table. Then the game of `accSetup` accepts with
probability 1, under the strategy `ensuring`. The clear claim of the accepted transcript is the
claim with the honest openings at the drawn elements and each step's witness as its slot reads
it, the declared words are the codewords of the accumulators' messages, the clear claim has the
relaxed final predicate at the drawn elements, and the transcript is spot-checked.

The prover's first message is the statement, `accEntries` and `accWords`. Its main message is
the claim's depths and the table `accHonestMain` at the drawn positions, completed on the
closing lane's own columns (`accSetup_clears`). No table is assumed. -/
theorem accSetup_complete [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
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
        (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
          long g evaluates two).game
        (fun res => ∃ T, res = some T ∧
          T.close.claim = routedClaim G Ms lays words Z S hold
            (coinClaim G Ms lays words Z S hold (Duplex.poseidonZ Q) T.coins.lists claim) ∧
          T.word = accWords G Ms lays words Z S hold p.close ∧
          (𝐑).DirectCloseRelaxed Ds (Duplex.poseidonZ Q) T.coins.lists T.close.claim ∧
          SpotChecked T) = 1 :=
  ((accSetup_complete_on G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS long g evaluates
    two nodes own queries blocks terms (Duplex.poseidonZ Q) (.of rfl) claim proof accepts
    fits).mono fun _ ⟨T, e, claimed, word, relaxed, spot, _⟩ =>
      ⟨T, e, claimed, word, relaxed, spot⟩).prob_one

end ProtogaLattice.Exec.Circuit.TwoSlotStep

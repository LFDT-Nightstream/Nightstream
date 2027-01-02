import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolvedMoved
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SolvedPath

/-!
# Variant R: a register whose first message carries any table

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 21.

In a register `Solved` the table committed with the first message is `groups.group f`, a
function of a first message of the setup. The tables that the prover can commit are then the
images of the setup's first messages. A commitment binds any table of the block.

`Groups.Free` is a first message that holds a table `table f` of its own, any table, beside
what it sends in the clear. `decode f` is the setup's first message read from it, and
`cells f` marks the cells of the table that `decode` reads. The setup's table at `decode f` is
the first table on `cells f`, zero on the other cells of `early` and the main table elsewhere.

`Solved.freeGame` is the register's game on such a first message. Its main sum-check is
`DirectFresh.pairMainGame` on `table f` and `groups.main m`, with the weights set to zero at
the cells of `early` outside `cells f` (`Free.junk`). The verifier takes one value of the
committed table and one value of the main table. What the first table holds at a cell outside
`cells f` has weight zero in every claim. The event of knowledge and its bound are those of
`Solved.sound`: the statement is about the setup's first message `decode f`.

* `DirectCloseCoin.pull`: the setup read through a map of first messages.
* `Groups.Free`, `Free.junk`, `Free.weighted`: **the first message with a table**, the cells
  with no weight, and a weighted cell of the setup's table as a cell of the two committed
  tables with the masked weight.
* `Free.on_cells`, `Free.off_cells`: the setup's table is the first table on `cells f` and
  does not read it elsewhere.
* `Free.moved`, `Free.withLog`, `Free.within`, `Free.within_off`: on the setup with its cells
  rearranged, with a list of queries, and with the table on a region alone.
* `Free.onCells_early`: the first table's weights are the masked weights on `early`.
* `Solved.freeArgument`, `Solved.freeGame`: **the argument and the game.**
* `Solved.freeArgument_avoids`, `Solved.freeGame_avoids`, `Solved.freeGame_densityLe`,
  `Solved.free_sound`, `Solved.free_real_sound`: **knowledge**, `Q · ε`, for draws that fit as
  `split`'s do.
* `Solved.freeAfter`, `Solved.freeGame_first`: the game after a first message.
* `Solved.freeArgument_complete`, `Solved.freeAfter_complete_coins`,
  `Solved.freeGame_complete_coins`, `Solved.free_moved_after_complete_coins`,
  `Solved.free_moved_complete_coins`: **the game accepts, after the first message that holds
  the table.**
* `Solved.freeGame_order`, `Solved.game_order`: **the order of the moves.**
* `Solved.FreePlay`, `Solved.freePlay`, `Solved.freePlay_accepted`: **the moves of a path of the
  game.**
* `Solved.LastCheck`, `Solved.freeLast`, `Solved.freeLast_reads`, `Solved.freeLast_accepted`,
  `Solved.gameLast`, `Solved.gameLast_reads`, `Solved.gameLast_accepted`:
  **the last check of the main sum-check at a path's final point** takes one value of each
  aligned block's table of the first table and the main table's value.
* `Solved.FreeLogLegal`, `Solved.free_walk_anchored`, `Solved.free_restores_le_add_on`,
  `Solved.free_extraction_at_on`: **the composition on one permutation.**
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Equiv Polynomial ProtogaLattice.Math ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.RoK.PermQuery ProtogaLattice.Compression.Game.Interaction

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type}
  [Field E] [Algebra E K] [Fintype E] [DecidableEq E] [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K] {Y : Type}

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}

/-- **The setup read through a map of first messages.** Its first message is a `Φ`, and every
field is `S`'s at the first message `decode f`. -/
def pull (S : R.DirectCloseCoin Ds Shown O E Paths) {Φ : Type} (decode : Φ → S.First) :
    R.DirectCloseCoin Ds Shown O E Paths :=
  { S with
    First := Φ
    opening := fun f => S.opening (decode f)
    word := fun f => S.word (decode f)
    body := fun f => S.body (decode f)
    shown := fun f => S.shown (decode f)
    table := fun f => S.table (decode f)
    bundle_end := fun pl f => S.bundle_end pl (decode f)
    binds := fun pl f => S.binds pl (decode f) }

variable {S : R.DirectCloseCoin Ds Shown O E Paths}

namespace Groups

/-- **A first message that holds a table of its own.** `table f` is the table committed with
the first message `f`: a field of the message, so every table is the table of a message.
`decode f` is the setup's first message read from `f`, and `cells f` marks the cells of the
table that it is read from. The setup's table at `decode f` is `table f` on `cells f`, zero
on the other cells of `early`, and the main table on every other cell. -/
structure Free (Γ : S.Groups) where
  First : Type
  decode : First → S.First
  cells : First → ℕ → Bool
  table : First → ℕ → E
  reads : ∀ f m x, S.table (decode f) m x =
    if cells f x then table f x else if Γ.early x then 0 else Γ.main m x

namespace Free

variable {Γ : S.Groups} (Φ : Γ.Free)

/-- **The cells with no weight**: the cells of `early` that the setup's first message is not
read from. -/
def junk (f : Φ.First) (x : ℕ) : Bool :=
  Γ.early x && !Φ.cells f x

omit [DecidableEq K] in
/-- **A weighted cell of the setup's table is the cell of the two committed tables with the
weight set to zero on `junk`.** The first table is read at the cells of `cells f` and the main
table at the others. -/
theorem weighted (f : Φ.First) (m : S.Main) (G : ℕ → E) (x : ℕ) :
    mergeTable (Φ.cells f) (Φ.table f) (Γ.main m) x * offCells (Φ.junk f) G x =
      S.table (Φ.decode f) m x * G x := by
  rw [Φ.reads]
  unfold mergeTable offCells junk
  cases Φ.cells f x <;> cases Γ.early x <;> simp

omit [DecidableEq K] in
/-- **The weight is zero where the first table is not read**: at a cell of `junk`, and at a
cell outside `early` and outside `cells f` the first table is not the one read. -/
theorem junk_weight (f : Φ.First) (G : ℕ → E) {x : ℕ} (out : Φ.cells f x = false) :
    onCells (Φ.cells f) (offCells (Φ.junk f) G) x = 0 := by
  unfold onCells
  rw [out]
  rfl

omit [DecidableEq K] in
/-- **The setup's table at a cell of `cells f` is the first table's cell.** -/
theorem on_cells (f : Φ.First) (m : S.Main) {x : ℕ} (marked : Φ.cells f x = true) :
    S.table (Φ.decode f) m x = Φ.table f x := by
  rw [Φ.reads, marked]
  rfl

omit [DecidableEq K] in
/-- **The setup's table does not read the first table outside `cells f`**: there it is zero
on `early` and the main table's cell elsewhere. -/
theorem off_cells (f : Φ.First) (m : S.Main) {x : ℕ} (out : Φ.cells f x = false) :
    S.table (Φ.decode f) m x = offCells Γ.early (Γ.main m) x := by
  rw [Φ.reads, out]
  rfl

/-- **The first message with a table, on the setup with its cells rearranged by `σ`**: the
table and its cells read at cell `σ x`. -/
def moved (σ : Equiv.Perm ℕ) (within : ∀ x, σ x < 2 ^ S.wVars ↔ x < 2 ^ S.wVars) :
    (Γ.moved σ within).Free where
  First := Φ.First
  decode := Φ.decode
  cells f x := Φ.cells f (σ x)
  table f x := Φ.table f (σ x)
  reads f m x := Φ.reads f m (σ x)

/-- **The first message with a table and a list of queries.** -/
def withLog : Γ.withLog.Free where
  First := Φ.First × QueryLog q rt cp
  decode f := (Φ.decode f.1, f.2)
  cells f := Φ.cells f.1
  table f := Φ.table f.1
  reads f m x := Φ.reads f.1 m x

/-- **The first message whose table is the cells of a region**: the table of `Φ` on the
cells of `region` and zero outside it, for a region that holds every cell that is read. It
is the committed table when the commitment is to the region's cells alone. -/
def within (region : ℕ → Bool) (covers : ∀ f x, Φ.cells f x = true → region x = true) :
    Γ.Free where
  First := Φ.First
  decode := Φ.decode
  cells := Φ.cells
  table f := onCells region (Φ.table f)
  reads f m x := by
    rw [Φ.reads]
    unfold onCells
    cases marked : Φ.cells f x
    · rfl
    · rw [covers f x marked]
      rfl

omit [DecidableEq K] in
/-- **The table of a region is zero outside the region.** -/
theorem within_off (region : ℕ → Bool) (covers : ∀ f x, Φ.cells f x = true → region x = true)
    (f : Φ.First) {x : ℕ} (out : region x = false) : (Φ.within region covers).table f x = 0 := by
  change onCells region (Φ.table f) x = 0
  unfold onCells
  rw [out]
  rfl

omit [DecidableEq K] in
/-- **The weights of the first table are the masked weights on the cells of `early`**, when
every cell that is read is a cell of `early`: a cell of `early` that is not read has the
masked weight zero. -/
theorem onCells_early (inside : ∀ f x, Φ.cells f x = true → Γ.early x = true) (f : Φ.First)
    (G : ℕ → E) :
    onCells (Φ.cells f) (offCells (Φ.junk f) G) = onCells Γ.early (offCells (Φ.junk f) G) := by
  funext x
  unfold onCells offCells junk
  cases marked : Φ.cells f x
  · cases Γ.early x <;> simp
  · rw [inside f x marked]

omit [DecidableEq K] in
/-- **The combined weights of the first table are the combined masked weights on the cells
of `early`**, when every cell that is read is a cell of `early`. -/
theorem onCells_combined (inside : ∀ f x, Φ.cells f x = true → Γ.early x = true) (f : Φ.First)
    {k eCount : ℕ} (G : Fin k → Fin eCount → ℕ → E) (ω μ : E) :
    onCells (Φ.cells f) (combinedG (fun c e => offCells (Φ.junk f) (G c e)) ω μ) =
      onCells Γ.early (combinedG (fun c e => offCells (Φ.junk f) (G c e)) ω μ) := by
  funext x
  unfold onCells
  cases marked : Φ.cells f x
  · cases early : Γ.early x
    · rfl
    · have junk : Φ.junk f x = true := by
        unfold junk
        rw [early, marked]
        rfl
      symm
      unfold combinedG offCells
      simp only [junk, ite_true, zero_mul, Finset.sum_const_zero, Bool.false_eq_true, ite_false]
  · rw [inside f x marked]

end Free

end Groups

namespace Solved

variable (D : S.Solved) (Φ : D.groups.Free)

/-- **The register's argument on a first message with a table**: `Solved.argument` at the
decoded message, with the main sum-check on the message's table and the main table, and the
weights zero on `junk`. -/
noncomputable def freeArgument : (S.pull Φ.decode).Argument := fun pl f point m batch =>
  .draw E (D.split.base.mixBad pl (Φ.decode f) point m batch) fun ζ =>
    solvedSplitGame (D.split.base.batch (S.view pl (Φ.decode f) point m batch))
      (D.split.base.weights (S.view pl (Φ.decode f) point m batch)) (S.table (Φ.decode f) m)
      S.wVars
      (fun G v => pairMainGame S.wVars D.split.base.lanes D.split.base.values (Φ.cells f)
        (Φ.table f) (D.groups.main m) (fun c e => offCells (Φ.junk f) (G c e)) v)
      (D.split.base.codec (S.view pl (Φ.decode f) point m batch))
      (D.split.tail (S.view pl (Φ.decode f) point m batch))
      (D.split.base.side pl (Φ.decode f) point m batch ζ)
      (D.split.base.forms (S.view pl (Φ.decode f) point m batch))
      (D.split.base.finish (S.view pl (Φ.decode f) point m batch) ζ) D.free D.pivot D.Sent
      (D.sent (S.view pl (Φ.decode f) point m batch))

/-- **The game of the register on a first message with a table**: the first game's moves
around `freeArgument`. -/
noncomputable def freeGame : Game (Option (R.CoinTranscript Ds E)) :=
  (S.pull Φ.decode).gameWith (D.freeArgument Φ)

/-- **What an accepted run of the argument shows**, on a path that avoids the bad sets: what
`Solved.argument_avoids` shows, of the decoded first message. -/
theorem freeArgument_avoids (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : Φ.First)
    (point : Fin ℓz → E) (m : S.Main) (batch : E) :
    (D.freeArgument Φ pl f point m batch).Avoids fun ok => ok = true →
      LaneChecked (S.transcript (Φ.decode f) point m batch) ∧
        Paths pl (S.transcript (Φ.decode f) point m batch) ∧
        JointAcceptedAt S.generator pl (S.transcript (Φ.decode f) point m batch) ∧
        Bundled (S.transcript (Φ.decode f) point m batch) := by
  intro ζ ζgood
  refine (solvedSplitGame_avoids (D.split.base.degrees _) (D.split.base.fits _)
    (D.split.base.side_truth pl (Φ.decode f) point m batch ζ) (D.split.base.rounds _) S.two
    (D.split.base.forms_lanes _) (D.split.base.side_ends pl (Φ.decode f) point m batch ζ)
    (D.affine _ ζ) D.inside
    (fun G' v' => pairMainGame_avoids.mono fun _ shown accept c e =>
      (congrArg (Lib.cubeSum S.wVars) (funext fun x => (Φ.weighted f m (G' c e) x).symm)).trans
        (shown accept c e))).mono fun ok shown accept => ?_
  obtain ⟨rows, sideTrue⟩ := shown accept
  obtain ⟨msg, held⟩ := D.names pl (Φ.decode f) point m batch
    (List.replicate (D.split.base.batch (S.view pl (Φ.decode f) point m batch)).n 0)
  exact D.split.base.binds pl (Φ.decode f) point m batch rows
    ⟨_, msg, List.length_replicate, fun c e => (congrFun (congrFun held c) e).symm⟩
    (D.split.base.claimed_of_mix pl (Φ.decode f) point m batch ζgood sideTrue)

omit [DecidableEq K] in
/-- Each draw of the argument has density at most `ε`, when the first register's draws fit. -/
theorem freeArgument_densityLe {ε : ℝ} (fits : D.split.base.Fits ε)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : Φ.First) (point : Fin ℓz → E)
    (m : S.Main) (batch : E) : (D.freeArgument Φ pl f point m batch).DensityLe ε := by
  refine ⟨?_, fun ζ => ?_⟩
  · exact (density_zeros_le (coeffPoly_natDegree_le _)).trans fits.mix
  · exact solvedSplitGame_densityLe (D.split.base.degrees _) (D.split.base.fits _)
      D.split.base.positive (D.split.base.side_truth pl (Φ.decode f) point m batch ζ)
      (D.split.base.rounds _) (fits.shared _) fun _ _ => pairMainGame_densityLe.mono fits.main

/-- **On each path of the game that avoids the bad sets, an accepted transcript has the
relaxed predicate on `σ` at the drawn elements and is spot-checked against the declared
word**: the conclusion of `Solved.game_avoids`. -/
theorem freeGame_avoids {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) :
    (D.freeGame Φ).Avoids fun res => ∀ T, res = some T →
      R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T :=
  (S.pull Φ.decode).gameWith_avoids fun pl f point m batch =>
    (D.freeArgument_avoids Φ pl f point m batch).mono fun _ shown accept =>
      ⟨(shown accept).1, opens _ _ (shown accept).2.1, (shown accept).2.2⟩

/-- **Each draw of the game has density at most `ε`**, when the first register's draws fit. -/
theorem freeGame_densityLe {ε : ℝ} (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q)) :
    (D.freeGame Φ).DensityLe ε :=
  (S.pull Φ.decode).gameWith_densityLe fits.shell hval hlt (D.freeArgument_densityLe Φ fits)

/-- **Knowledge of the game on a first message with a table, with ideal openings.** In the
state-restoration experiment with `Q` queries, against every strategy of the prover, the
verifier accepts a transcript that does not have the relaxed predicate on `σ` at its drawn
elements, or is not spot-checked against the declared word, with probability at most `Q · ε`.
The event and the bound are those of `Solved.sound`. -/
theorem free_sound {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) {ε : ℝ} (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (st : Strategy (Option (Option (R.CoinTranscript Ds E)))) (Q : ℕ) :
    prob st (restore (D.freeGame Φ) Q [])
        (fun res => ¬ ∀ a, res = some a → ∀ T, a = some T →
          R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T) ≤ Q * ε :=
  restore_sound (D.freeGame Φ) st (fun res => ∀ T, res = some T →
      R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T) ε
    (D.freeGame_avoids Φ opens) (D.freeGame_densityLe Φ fits hval hlt) fits.shell.nonneg Q

/-- **Knowledge of the game, with Akita's openings.** Under `OpeningKnowledge` for the game
and that event with the error `εAkita`, each real prover wins with probability at most
`Q · ε + εAkita`. -/
theorem free_real_sound {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) {ε : ℝ} (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q)) {Real : Type}
    (winsOf : Real → ℝ) (Q : ℕ) (εAkita : ℝ)
    (akita : OpeningKnowledge (D.freeGame Φ) winsOf
      (fun res => ¬ ∀ a, res = some a → ∀ T, a = some T →
        R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T) Q εAkita)
    (real : Real) : winsOf real ≤ Q * ε + εAkita :=
  OpeningKnowledge.transfer akita (fun st => D.free_sound Φ opens fits hval hlt st Q) real

variable {D}

omit [DecidableEq K] in
/-- **The argument accepts a table that clears the register and whose sums start at their
claimed values**, for lossless encodings, at every challenge. -/
theorem freeArgument_complete (lossless : D.Lossless)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : Φ.First) (point : Fin ℓz → E)
    (m : S.Main) (batch : E) (cleared : D.split.base.Clears pl (Φ.decode f) point m batch)
    (starts : D.split.base.Starts pl (Φ.decode f) point m batch) :
    CanEnsure (D.freeArgument Φ pl f point m batch) fun ok => ok = true := by
  intro ζ
  have claimed : (D.split.base.side pl (Φ.decode f) point m batch ζ).claim =
      (D.split.base.side pl (Φ.decode f) point m batch ζ).truth [] := by
    unfold Sided.side
    dsimp only
    congr 1
    funext i
    rw [show embed (K := K) ([] : List E) = [] from rfl]
    exact (starts i).symm
  exact solvedSplitGame_complete (D.split.base.degrees _) (D.split.base.fits _)
    (D.split.base.side_truth pl (Φ.decode f) point m batch ζ) (D.split.base.rounds _)
    (D.split.base.forms_lanes _) (D.split.base.side_ends pl (Φ.decode f) point m batch ζ)
    (D.affine _ ζ) D.inside cleared claimed
    (fun G' _ named => pairMainGame_complete fun c e => (named c e).trans
      (congrArg (Lib.cubeSum S.wVars) (funext fun x => (Φ.weighted f m (G' c e) x).symm)))
    (fun α γ β mix at' inside => lossless.split.base.encodes pl (Φ.decode f) point m batch ζ
      α γ β mix at' (inside.trans_le (D.split.base.rounds _)))
    (lossless.split.tails pl (Φ.decode f) point m batch ζ)
    (lossless.sends pl (Φ.decode f) point m batch)

variable (D) in
/-- **The game after the first message `f`**: the positions, the consistency point, the main
message, the batching challenge and the argument. -/
noncomputable def freeAfter (f : Φ.First) : Game (Option (R.CoinTranscript Ds E)) :=
  .draw (SpotCoins Ds) (S.spotExceptions (Φ.decode f)) fun x =>
    .draw (Fin ℓz → E) (pointExceptions S.generator (S.opening (Φ.decode f))) fun point =>
      .recv (Option S.Main) fun
        | none => .pure none
        | some m =>
          .draw E (batchExceptionsAt S.generator (R.placesAt Ds x.lists) (S.opening (Φ.decode f))
              point (S.body (Φ.decode f) m)) fun batch =>
            Game.bind (D.freeArgument Φ (R.placesAt Ds x.lists) f point m batch) fun ok =>
              .pure (if ok then some ⟨S.transcript (Φ.decode f) point m batch, x,
                S.word (Φ.decode f)⟩ else none)

variable (D) in
/-- **The game is the first message and then `freeAfter`.** -/
theorem freeGame_first : D.freeGame Φ =
    .recv (Option Φ.First) fun
      | none => .pure none
      | some f => D.freeAfter Φ f := by
  unfold freeGame gameWith freeAfter
  congr 1
  funext first
  cases first
  · rfl
  dsimp only
  congr 1
  funext x
  congr 1
  funext point
  congr 1
  funext main
  cases main <;> rfl

/-- **After the first message `f`, the game accepts a prover whose table clears the register,
on a transcript with a property of the drawn elements.** `f` holds any table whose cells of
`cells f` are those of the setup's. At each draw `x` of the positions and each consistency
point the prover has a main message that clears the register at the decoded message at every
batching challenge, with every sum at its claimed value and a property `Good` of the
transcript. Then the game after `f` accepts at every challenge and the accepted transcript has
`Good`. -/
theorem freeAfter_complete_coins (lossless : D.Lossless) (f : Φ.First)
    (Good : R.CoinTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      D.split.base.Clears (R.placesAt Ds x.lists) (Φ.decode f) point m batch ∧
        D.split.base.Starts (R.placesAt Ds x.lists) (Φ.decode f) point m batch ∧
        Good ⟨S.transcript (Φ.decode f) point m batch, x, S.word (Φ.decode f)⟩) :
    CanEnsure (D.freeAfter Φ f) fun res => ∃ T, res = some T ∧ Good T := by
  intro x point
  obtain ⟨m, each⟩ := honest x point
  refine ⟨some m, fun batch => ?_⟩
  obtain ⟨cleared, starts, good⟩ := each batch
  refine (freeArgument_complete Φ lossless _ f point m batch cleared starts).bind _ ?_
  rintro _ rfl
  exact ⟨_, rfl, good⟩

/-- **The game accepts that prover**, who names the first message `f`. -/
theorem freeGame_complete_coins (lossless : D.Lossless) (f : Φ.First)
    (Good : R.CoinTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      D.split.base.Clears (R.placesAt Ds x.lists) (Φ.decode f) point m batch ∧
        D.split.base.Starts (R.placesAt Ds x.lists) (Φ.decode f) point m batch ∧
        Good ⟨S.transcript (Φ.decode f) point m batch, x, S.word (Φ.decode f)⟩) :
    CanEnsure (D.freeGame Φ) fun res => ∃ T, res = some T ∧ Good T := by
  rw [freeGame_first]
  exact ⟨some f, freeAfter_complete_coins Φ lossless f Good honest⟩

variable {σ : Equiv.Perm ℕ} {within : ∀ x, σ x < 2 ^ S.wVars ↔ x < 2 ^ S.wVars}

/-- **After the first message `f`, the moved register's game on a first message with a table
accepts a prover whose table clears the first register.** `Ψ` is any first message with a
table of the moved register: `Free.moved` of one of the first register, or that with its
table on a region. -/
theorem free_moved_after_complete_coins (lossless : D.Lossless)
    (Ψ : (D.moved σ within).groups.Free) (f : Ψ.First) (Good : R.CoinTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      D.split.base.Clears (R.placesAt Ds x.lists) (Ψ.decode f) point m batch ∧
        D.split.base.Starts (R.placesAt Ds x.lists) (Ψ.decode f) point m batch ∧
        Good ⟨S.transcript (Ψ.decode f) point m batch, x, S.word (Ψ.decode f)⟩) :
    CanEnsure ((D.moved σ within).freeAfter Ψ f) fun res => ∃ T, res = some T ∧ Good T :=
  freeAfter_complete_coins (D := D.moved σ within) Ψ (moved_lossless lossless)
    f Good fun x point => by
      obtain ⟨m, each⟩ := honest x point
      exact ⟨m, fun batch => ⟨Sided.moved_clears (each batch).1,
        Sided.moved_starts (each batch).2.1, (each batch).2.2⟩⟩

/-- **The moved register's game accepts that prover**, who names the first message `f`. -/
theorem free_moved_complete_coins (lossless : D.Lossless)
    (Ψ : (D.moved σ within).groups.Free) (f : Ψ.First) (Good : R.CoinTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      D.split.base.Clears (R.placesAt Ds x.lists) (Ψ.decode f) point m batch ∧
        D.split.base.Starts (R.placesAt Ds x.lists) (Ψ.decode f) point m batch ∧
        Good ⟨S.transcript (Ψ.decode f) point m batch, x, S.word (Ψ.decode f)⟩) :
    CanEnsure ((D.moved σ within).freeGame Ψ) fun res => ∃ T, res = some T ∧ Good T := by
  rw [freeGame_first]
  exact ⟨some f, free_moved_after_complete_coins lossless Ψ f Good honest⟩

variable (D)

/-- **The order of the moves of the game on a first message with a table.** The prover sends
the first message, which holds the first table. The verifier draws the positions, then the
consistency point. The prover sends the main message, which holds the main table. The
verifier draws the batching challenge, then the mixing challenge, and the game continues as
`solvedSplitGame` with the main sum-check on the two tables. Each table is a function of its
own message, and each bad set is a function of the moves before its draw. -/
theorem freeGame_order : D.freeGame Φ =
    .recv (Option Φ.First) fun
      | none => .pure none
      | some f => .draw (SpotCoins Ds) (S.spotExceptions (Φ.decode f)) fun x =>
        .draw (Fin ℓz → E) (pointExceptions S.generator (S.opening (Φ.decode f))) fun point =>
          .recv (Option S.Main) fun
            | none => .pure none
            | some m =>
              .draw E (batchExceptionsAt S.generator (R.placesAt Ds x.lists)
                  (S.opening (Φ.decode f)) point (S.body (Φ.decode f) m)) fun batch =>
                Game.bind
                  (.draw E (D.split.base.mixBad (R.placesAt Ds x.lists) (Φ.decode f) point m
                      batch) fun ζ =>
                    solvedSplitGame
                      (D.split.base.batch (S.view (R.placesAt Ds x.lists) (Φ.decode f) point m
                        batch))
                      (D.split.base.weights (S.view (R.placesAt Ds x.lists) (Φ.decode f) point m
                        batch))
                      (S.table (Φ.decode f) m) S.wVars
                      (fun G v => pairMainGame S.wVars D.split.base.lanes D.split.base.values
                        (Φ.cells f) (Φ.table f) (D.groups.main m)
                        (fun c e => offCells (Φ.junk f) (G c e)) v)
                      (D.split.base.codec (S.view (R.placesAt Ds x.lists) (Φ.decode f) point m
                        batch))
                      (D.split.tail (S.view (R.placesAt Ds x.lists) (Φ.decode f) point m batch))
                      (D.split.base.side (R.placesAt Ds x.lists) (Φ.decode f) point m batch ζ)
                      (D.split.base.forms (S.view (R.placesAt Ds x.lists) (Φ.decode f) point m
                        batch))
                      (D.split.base.finish (S.view (R.placesAt Ds x.lists) (Φ.decode f) point m
                        batch) ζ) D.free D.pivot D.Sent
                      (D.sent (S.view (R.placesAt Ds x.lists) (Φ.decode f) point m batch)))
                  fun ok => .pure (if ok then some ⟨S.transcript (Φ.decode f) point m batch, x,
                    S.word (Φ.decode f)⟩ else none) := by
  unfold freeGame gameWith
  congr 1
  funext first
  cases first
  · rfl
  dsimp only
  congr 1
  funext x
  congr 1
  funext point
  congr 1
  funext main
  cases main <;> rfl

/-- **The order of the moves of the register's game**: the first message, the positions, the
consistency point, the main message, the batching challenge, the mixing challenge, and then
`solvedSplitGame` with the main sum-check on the two tables `groups.group f` and
`groups.main m`. -/
theorem game_order : D.game =
    .recv (Option S.First) fun
      | none => .pure none
      | some f => .draw (SpotCoins Ds) (S.spotExceptions f) fun x =>
        .draw (Fin ℓz → E) (pointExceptions S.generator (S.opening f)) fun point =>
          .recv (Option S.Main) fun
            | none => .pure none
            | some m =>
              .draw E (batchExceptionsAt S.generator (R.placesAt Ds x.lists) (S.opening f) point
                  (S.body f m)) fun batch =>
                Game.bind
                  (.draw E (D.split.base.mixBad (R.placesAt Ds x.lists) f point m batch) fun ζ =>
                    solvedSplitGame
                      (D.split.base.batch (S.view (R.placesAt Ds x.lists) f point m batch))
                      (D.split.base.weights (S.view (R.placesAt Ds x.lists) f point m batch))
                      (S.table f m) S.wVars
                      (pairMainGame S.wVars D.split.base.lanes D.split.base.values
                        D.groups.early (D.groups.group f) (D.groups.main m))
                      (D.split.base.codec (S.view (R.placesAt Ds x.lists) f point m batch))
                      (D.split.tail (S.view (R.placesAt Ds x.lists) f point m batch))
                      (D.split.base.side (R.placesAt Ds x.lists) f point m batch ζ)
                      (D.split.base.forms (S.view (R.placesAt Ds x.lists) f point m batch))
                      (D.split.base.finish (S.view (R.placesAt Ds x.lists) f point m batch) ζ)
                      D.free D.pivot D.Sent
                      (D.sent (S.view (R.placesAt Ds x.lists) f point m batch)))
                  fun ok => .pure (if ok then some ⟨S.transcript f point m batch, x, S.word f⟩
                    else none) := by
  unfold game gameWith
  rfl

/-- **The moves of a play of the game on a first message with a table** in which the prover
sends both messages: the first message with its table, the positions, the consistency point,
the main message, the batching challenge, the mixing challenge, and the messages and
challenges of `solvedSplitGame` with those of its main sum-check. -/
structure FreePlay where
  first : Φ.First
  spots : SpotCoins Ds
  point : Fin ℓz → E
  main : S.Main
  batch : E
  mix : E
  run : SolvedRun
    (D.split.base.batch (S.view (R.placesAt Ds spots.lists) (Φ.decode first) point main batch))
    (D.split.base.codec (S.view (R.placesAt Ds spots.lists) (Φ.decode first) point main batch))
    (D.split.tail (S.view (R.placesAt Ds spots.lists) (Φ.decode first) point main batch))
    (D.split.base.side (R.placesAt Ds spots.lists) (Φ.decode first) point main batch mix).rounds
    D.Sent (PairRun E S.wVars)

/-- **The moves of a path of the game**, where the prover sends both messages. -/
noncomputable def freePlay : Path (D.freeGame Φ) → Option (D.FreePlay Φ)
  | ⟨none, _⟩ => none
  | ⟨some _, _, _, none, _⟩ => none
  | ⟨some f, x, point, some m, batch, rest⟩ =>
      let arg := (Path.unbind (D.freeArgument Φ (R.placesAt Ds x.lists) f point m batch) _
        rest).1
      some ⟨f, x, point, m, batch, arg.1, solvedRun (fun _ _ p => pairRun p) arg.2⟩

/-- **A path that ends in an accepted transcript has both messages, and the transcript is
that of its moves**: the two tables of the decoded first message and the main message, at
the play's point and batching challenge, with the play's positions and the declared word. -/
theorem freePlay_accepted (p : Path (D.freeGame Φ)) {T : R.CoinTranscript Ds E}
    (accepted : Path.result _ p = some T) :
    ∃ play, D.freePlay Φ p = some play ∧
      T = ⟨S.transcript (Φ.decode play.first) play.point play.main play.batch, play.spots,
        S.word (Φ.decode play.first)⟩ := by
  obtain ⟨first, rest⟩ := p
  cases first with
  | none => cases accepted
  | some f =>
    obtain ⟨x, point, main, rest⟩ := rest
    cases main with
    | none => cases accepted
    | some m =>
      obtain ⟨batch, rest⟩ := rest
      refine ⟨_, rfl, ?_⟩
      have ended : Path.result _ rest = some T := accepted
      rw [Path.result_unbind] at ended
      change (if _ then _ else _) = _ at ended
      split_ifs at ended
      exact (Option.some.inj ended).symm

/-- **The last check of the main sum-check of a play**: the forms that the game hands to the
main sum-check before the weights of `junk` are set to zero, the main sum-check's moves, its
final point and final claim, and whether its last check holds. -/
structure LastCheck where
  forms : Fin D.split.base.lanes → Fin D.split.base.values → ℕ → E
  run : PairRun E S.wVars
  point : List E
  claim : E
  accepts : Bool

/-- **The last check of the main sum-check of a path of the game**, where the prover sends
both messages. -/
noncomputable def freeLast : Path (D.freeGame Φ) → Option D.LastCheck
  | ⟨none, _⟩ => none
  | ⟨some _, _, _, none, _⟩ => none
  | ⟨some f, x, point, some m, batch, rest⟩ =>
      let arg := (Path.unbind (D.freeArgument Φ (R.placesAt Ds x.lists) f point m batch) _
        rest).1
      some (solvedRun (fun G _ p =>
        (⟨G, pairRun p, (pairEnd p).1, (pairEnd p).2, Path.result _ p⟩ : D.LastCheck)) arg.2).main

/-- **At the final point of a path of the game, the last check takes the value of the main
table and one value of each aligned block's table of the first table.** When the first table
is zero outside `count` aligned blocks of `2^n` cells, on a path with both messages the last
check of the main sum-check is at the point `ρ` of the main sum-check's challenges, and it is
the final claim against `(∑ c_i · t_i) · g + M(ρ) · h`: `t_i` is the value of block `i`'s
table of the play's first table at the first `n` coordinates of `ρ`, `M(ρ)` the value of the
play's main table at `ρ`, `c_i` reads no table, and `g` and `h` are the values at `ρ` of the
combined weights on the cells that are read from the first table and on the others, with the
weights zero on `junk`. -/
theorem freeLast_reads {count : ℕ} (n : ℕ) (block : Fin count → ℕ)
    (apart : Function.Injective block) (short : n ≤ S.wVars)
    (off : ∀ f x, (∀ i, x / 2 ^ n ≠ block i) → Φ.table f x = 0)
    (p : Path (D.freeGame Φ)) {play : D.FreePlay Φ} (moves : D.freePlay Φ p = some play) :
    ∃ last, D.freeLast Φ p = some last ∧ last.run = play.run.main ∧
      last.point = List.ofFn play.run.main.coins ∧ last.point.length = S.wVars ∧
      last.accepts = decide (last.claim =
        (∑ i, mle (last.point.drop n) (fun j => if j = block i then 1 else 0) *
            mle (last.point.take n) (blockTable n (block i) (Φ.table play.first))) *
            mle last.point (onCells (Φ.cells play.first) (combinedG
              (fun c e => offCells (Φ.junk play.first) (last.forms c e)) last.run.ω last.run.μ)) +
          mle last.point (D.groups.main play.main) *
            mle last.point (offCells (Φ.cells play.first) (combinedG
              (fun c e => offCells (Φ.junk play.first) (last.forms c e))
              last.run.ω last.run.μ))) := by
  obtain ⟨first, rest⟩ := p
  cases first with
  | none => cases moves
  | some f =>
    obtain ⟨x, point, main, rest⟩ := rest
    cases main with
    | none => cases moves
    | some m =>
      obtain ⟨batch, rest⟩ := rest
      cases moves
      exact ⟨_, rfl, rfl, (pairEnd_point _).1, (pairEnd_point _).2,
        pairMainGame_reads n block apart short (off f) _⟩

/-- **A path that ends in an accepted transcript passes the last check of its main
sum-check.** -/
theorem freeLast_accepted (p : Path (D.freeGame Φ)) {T : R.CoinTranscript Ds E}
    (accepted : Path.result _ p = some T) :
    ∃ last, D.freeLast Φ p = some last ∧ last.accepts = true := by
  obtain ⟨first, rest⟩ := p
  cases first with
  | none => cases accepted
  | some f =>
    obtain ⟨x, point, main, rest⟩ := rest
    cases main with
    | none => cases accepted
    | some m =>
      obtain ⟨batch, rest⟩ := rest
      refine ⟨_, rfl, ?_⟩
      have ended : Path.result _ rest = some T := accepted
      rw [Path.result_unbind] at ended
      change (if _ then _ else _) = _ at ended
      split_ifs at ended with ok
      exact (Path.result_unbind _ _ _).symm.trans ok

/-- **The last check of the main sum-check of a path of the register's game**, with the two
messages of the path, where the prover sends both. -/
noncomputable def gameLast : Path D.game → Option (S.First × S.Main × D.LastCheck)
  | ⟨none, _⟩ => none
  | ⟨some _, _, _, none, _⟩ => none
  | ⟨some f, x, point, some m, batch, rest⟩ =>
      let arg := (Path.unbind (D.argument (R.placesAt Ds x.lists) f point m batch) _ rest).1
      some (f, m, (solvedRun (fun G _ p =>
        (⟨G, pairRun p, (pairEnd p).1, (pairEnd p).2, Path.result _ p⟩ : D.LastCheck))
        arg.2).main)

/-- **At the final point of a path of the register's game, the last check takes the value of
the main table and one value of each aligned block's table of the first table**: the
statement of `freeLast_reads` for the game whose first table is `groups.group f`, with the
weights as the forms give them. -/
theorem gameLast_reads {count : ℕ} (n : ℕ) (block : Fin count → ℕ)
    (apart : Function.Injective block) (short : n ≤ S.wVars)
    (off : ∀ f x, (∀ i, x / 2 ^ n ≠ block i) → D.groups.group f x = 0)
    (p : Path D.game) {f : S.First} {m : S.Main} {last : D.LastCheck}
    (moves : D.gameLast p = some (f, m, last)) :
    last.point = List.ofFn last.run.coins ∧ last.point.length = S.wVars ∧
      last.accepts = decide (last.claim =
        (∑ i, mle (last.point.drop n) (fun j => if j = block i then 1 else 0) *
            mle (last.point.take n) (blockTable n (block i) (D.groups.group f))) *
            mle last.point (onCells D.groups.early
              (combinedG last.forms last.run.ω last.run.μ)) +
          mle last.point (D.groups.main m) *
            mle last.point (offCells D.groups.early
              (combinedG last.forms last.run.ω last.run.μ))) := by
  obtain ⟨first, rest⟩ := p
  cases first with
  | none => cases moves
  | some f =>
    obtain ⟨x, point, main, rest⟩ := rest
    cases main with
    | none => cases moves
    | some m =>
      obtain ⟨batch, rest⟩ := rest
      cases moves
      exact ⟨(pairEnd_point _).1, (pairEnd_point _).2,
        pairMainGame_reads n block apart short (off f) _⟩

/-- **A path of the register's game that ends in an accepted transcript passes the last check
of its main sum-check.** -/
theorem gameLast_accepted (p : Path D.game) {T : R.CoinTranscript Ds E}
    (accepted : Path.result _ p = some T) :
    ∃ f m last, D.gameLast p = some (f, m, last) ∧ last.accepts = true := by
  obtain ⟨first, rest⟩ := p
  cases first with
  | none => cases accepted
  | some f =>
    obtain ⟨x, point, main, rest⟩ := rest
    cases main with
    | none => cases accepted
    | some m =>
      obtain ⟨batch, rest⟩ := rest
      refine ⟨f, m, _, rfl, ?_⟩
      have ended : Path.result _ rest = some T := accepted
      rw [Path.result_unbind] at ended
      change (if _ then _ else _) = _ at ended
      split_ifs at ended with ok
      exact (Path.result_unbind _ _ _).symm.trans ok

/-- The first message of a position of the game with the list, where the position has one. -/
def freeFirstOf (p : Pos (D.withLog.freeGame Φ.withLog)) :
    Option (Φ.First × QueryLog q rt cp) :=
  match p with
  | some ⟨some first, _⟩ => some first
  | _ => none

/-- **A legal position of the game on a first message with a table, at the queries `pre`
asked so far**, as `Solved.LogLegal`: the list of its first message is a prefix of `pre`, and
each accumulator's root of the decoded opening is fixed on the list. -/
def FreeLogLegal (pre : QueryLog q rt cp) (p : Pos (D.withLog.freeGame Φ.withLog)) : Prop :=
  ∀ f log, D.freeFirstOf Φ p = some (f, log) → log <+: pre ∧
    ∀ kind a, (S.opening (Φ.decode f)).first kind = some a →
      (R.steps kind).RootFixed log a.1.root

variable {D Φ} in
/-- **A legal position's counted path ends in an anchored transcript.** -/
theorem free_walk_anchored {pre : QueryLog q rt cp}
    {draws : Log (Option (R.CoinTranscript Ds E))}
    {p : Pos (D.withLog.freeGame Φ.withLog)} {b : Option (R.CoinTranscript Ds E)}
    (legal : D.FreeLogLegal Φ pre p)
    (walked : walk draws (D.withLog.freeGame Φ.withLog) p = some b) :
    ∀ T, b = some T → WordAnchored pre T := by
  intro T hT
  match p with
  | none => simp [freeGame, gameWith, walk] at walked
  | some ⟨none, p'⟩ =>
      have : walk draws (Game.pure none) p' = some b := walked
      simp only [walk, Option.some.injEq] at this
      subst this
      cases hT
  | some ⟨some fl, p'⟩ =>
      obtain ⟨prefixed, fixed⟩ := legal fl.1 fl.2 rfl
      have ends : ∀ T, b = some T →
          T.close.opening = S.opening (Φ.decode fl.1) ∧
            T.word = wordUnder (S.opening (Φ.decode fl.1)) fl.2 :=
        walk_ends (P := fun res => ∀ T, res = some T →
            T.close.opening = S.opening (Φ.decode fl.1) ∧
              T.word = wordUnder (S.opening (Φ.decode fl.1)) fl.2)
          _ p' b (by
            intro x point
            rintro (_ | m)
            · intro T h
              cases h
            intro batch
            show (Game.bind _ _).Ends _
            rw [ends_bind]
            refine Game.Ends.of_forall (fun ok => ?_) _
            intro T h
            split_ifs at h
            obtain rfl := Option.some.inj h
            exact ⟨rfl, rfl⟩) walked
      obtain ⟨opening, word⟩ := ends T hT
      obtain ⟨rest, split⟩ := prefixed
      intro kind a w c first
      rw [opening] at first
      refine ⟨fl.2, rest, split.symm, fixed kind (a, w, c) first, ?_⟩
      rw [word, wordUnder, first]

/-- **The composition on one permutation**, with the event of `Solved.restores_le_add_on`:
any event `Fails` of a run of the state-restoration experiment of the game on a first message
with a table and a list, with `queries` restorations and legal positions, has probability at
most `queries · ε` plus the probability of `Fails` together with what the run shows: an
accepted transcript has the relaxed predicate on `σ` at its drawn elements, is spot-checked,
and declares the word under each root on the run's queries. -/
theorem free_restores_le_add_on {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) {ε : ℝ} (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    {O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp}
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    {I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y} {queries : ℕ}
    (run : Restores O' res (D.withLog.freeGame Φ.withLog) (D.FreeLogLegal Φ) [] queries [] I)
    (Fails : QueryLog q rt cp → Y → Prop) :
    prob O' I Fails ≤ queries * ε + prob O' I fun tr y => (∀ b, res y = some b →
        (∀ T, b = some T →
          R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T) ∧
        ∀ T, b = some T → WordAnchored tr T) ∧ Fails tr y :=
  run.prob_le_add _ (fun tr b => ∀ T, b = some T → WordAnchored tr T)
    (D.withLog.freeGame_avoids Φ.withLog opens)
    (D.withLog.freeGame_densityLe Φ.withLog (D.split.base.withLog_fits fits) hval hlt)
    fits.shell.nonneg (fun _ _ _ _ legal walked => free_walk_anchored legal walked) Fails

/-- **The game half on one permutation**, as `Solved.extraction_at_on`: a run with
`FreeLogLegal` positions of the game on a first message with a table and a list, on `σ`
queried forwards and backwards, has `CoinExtractionFails` with probability at most
`queries · ε` plus the probability of `AnchoredExtractionFails`. -/
theorem free_extraction_at_on {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    {I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y}
    {queries : ℕ}
    (run : Restores (answer σ) res (D.withLog.freeGame Φ.withLog) (D.FreeLogLegal Φ) [] queries
      [] I) :
    prob (answer σ) I (R.CoinExtractionFails lay C₀ ec bound res claimOf σ) ≤
      queries * ε + prob (answer σ) I (R.AnchoredExtractionFails lay C₀ ec bound res claimOf σ) :=
  (D.free_restores_le_add_on Φ opens fits hval hlt res run
    (R.CoinExtractionFails lay C₀ ec bound res claimOf σ)).trans
    (add_le_add_right (Interaction.prob_mono _ _ fun _ _ both =>
      ⟨fun T hres => ⟨((both.1 _ hres).1 T rfl).1, ((both.1 _ hres).1 T rfl).2,
        (both.1 _ hres).2 T rfl⟩, both.2⟩) _)

end Solved

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

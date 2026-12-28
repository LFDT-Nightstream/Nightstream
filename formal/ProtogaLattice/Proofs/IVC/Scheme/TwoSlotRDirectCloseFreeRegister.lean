import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseFree
import ProtogaLattice.Proofs.Compression.Fresh.Direct.PairMasked

/-!
# Variant R: the game on any first table is the game of a register

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 22.

`Solved.freeGame` is stated beside `Solved.game`, so no theorem about the game of a register
`Solved` applies to it. Here it is the game of a register. Where the cells of the first table
with no weight are a function of the verifier's view (`Free.Public`), `Free.setup` is the
setup whose first message is the message with a table and whose table is the first table on
`early` and the main table elsewhere, with every weight and form zero at the cells that are
not read. `Solved.freed` is the register on it, with the committed tables `Φ.table f` and
`groups.main m`, and its game is `Solved.freeGame` as a tree. Every theorem about a register
`Solved` is then a theorem about the game on any first table.

* `Free.Public`, `Public.weighted`, `Public.columns`: **the cells with no weight as a function
  of the view**, a weighted cell and the batch's columns of the merged table.
* `Public.moved`, `Public.within`, `Public.withLog`: on the first messages of `Free.moved`,
  `Free.within` and `Free.withLog`.
* `Free.setup`: **the setup whose table is the two committed tables.**
* `Sided.freed`, `Split.freed`, `Solved.freed`: **the register on it.**
* `Solved.freeArgument_eq`, `Solved.freeGame_eq`: **the game on any first table is the game
  of that register.**
* `Sided.freed_fits`: its draws have the first register's sizes.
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
  [DecidableEq K]

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  {S : R.DirectCloseCoin Ds Shown O E Paths}

namespace Groups.Free

variable {Γ : S.Groups} (Φ : Γ.Free)

/-- **The cells of the first table with no weight are a function of the verifier's view.**
`mask V` marks them at the view `V`, and every cell that is read is a cell of `early`. -/
structure Public where
  mask : R.CompactView Ds Shown E → ℕ → Bool
  unread : ∀ pl f point m batch,
    unreadCells Γ.early (Φ.cells f) = mask (S.view pl (Φ.decode f) point m batch)
  inside : ∀ f x, Φ.cells f x = true → Γ.early x = true

namespace Public

variable {Φ} (P : Φ.Public)

omit [DecidableEq K] in
/-- **A weighted cell of the merged table with the masked weight is the weighted cell of the
setup's table at the decoded message.** -/
theorem weighted (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : Φ.First)
    (point : Fin ℓz → E) (m : S.Main) (batch : E) (G : ℕ → E) (x : ℕ) :
    mergeTable Γ.early (Φ.table f) (Γ.main m) x *
        offCells (P.mask (S.view pl (Φ.decode f) point m batch)) G x =
      S.table (Φ.decode f) m x * G x := by
  rw [← P.unread, readTable_mul (P.inside f), Φ.reads]
  rfl

omit [DecidableEq K] in
/-- **The sums of the merged table with masked weights are those of the setup's table.** -/
theorem summed (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : Φ.First)
    (point : Fin ℓz → E) (m : S.Main) (batch : E) (G : ℕ → E) :
    (Lib.cubeSum S.wVars fun x => mergeTable Γ.early (Φ.table f) (Γ.main m) x *
        offCells (P.mask (S.view pl (Φ.decode f) point m batch)) G x) =
      Lib.cubeSum S.wVars fun x => S.table (Φ.decode f) m x * G x :=
  congrArg (Lib.cubeSum S.wVars) (funext fun x => P.weighted pl f point m batch G x)

omit [DecidableEq K] in
/-- **The batch's columns of the merged table with masked weights are those of the setup's
table at the decoded message.** -/
theorem columns {k eqs : ℕ} (B : DirectBatch E k eqs)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : Φ.First) (point : Fin ℓz → E)
    (m : S.Main) (batch : E) (A : Fin k → Fin eqs → ℕ → ℕ → E) :
    B.columns S.wVars (mergeTable Γ.early (Φ.table f) (Γ.main m))
        (fun c e i => offCells (P.mask (S.view pl (Φ.decode f) point m batch)) (A c e i)) =
      B.columns S.wVars (S.table (Φ.decode f) m) A := by
  rw [← P.unread, columns_masked B S.wVars (P.inside f)]
  exact congrArg (fun W => B.columns S.wVars W A) (funext fun x => (Φ.reads f m x).symm)

/-- On the setup with its cells rearranged by `σ`. -/
def moved (σ : Equiv.Perm ℕ) (within : ∀ x, σ x < 2 ^ S.wVars ↔ x < 2 ^ S.wVars) :
    (Φ.moved σ within).Public where
  mask V x := P.mask V (σ x)
  unread pl f point m batch := funext fun x => congrFun (P.unread pl f point m batch) (σ x)
  inside f x := P.inside f (σ x)

/-- On the first message whose table is the cells of a region. -/
def within (region : ℕ → Bool) (covers : ∀ f x, Φ.cells f x = true → region x = true) :
    (Φ.within region covers).Public where
  mask := P.mask
  unread := P.unread
  inside := P.inside

/-- On the first message with a list of queries. -/
def withLog : Φ.withLog.Public where
  mask := P.mask
  unread pl f := P.unread pl f.1
  inside f := P.inside f.1

end Public

/-- **The setup whose table is the two committed tables.** Its first message is the message
with a table, its opening, words, body and shown values are `S`'s at the decoded message, its
table is the first table on `early` and the main table elsewhere, and its weights and forms
are `S`'s set to zero at the cells of the view's mask. -/
def setup (P : Φ.Public) : R.DirectCloseCoin Ds Shown O E Paths :=
  { S.pull Φ.decode with
    table := fun f m => mergeTable Γ.early (Φ.table f) (Γ.main m)
    weights := fun V c e i => offCells (P.mask V) (S.weights V c e i)
    forms := fun V at' c e => offCells (P.mask V) (S.forms V at' c e)
    forms_lanes := fun V point j e x => by
      unfold offCells
      split
      · exact ((mle_mul_left point 0 fun _ => 0).trans (zero_mul _)).symm.trans
          (congrArg (mle point) (funext fun _ => zero_mul _))
      · exact S.forms_lanes V point j e x
    bundle_end := fun pl f point m batch' kind at' length present =>
      (S.bundle_end pl (Φ.decode f) point m batch' kind at' length present).trans
        (congrArg (S.bundleEnd (S.view pl (Φ.decode f) point m batch') kind at')
          (funext fun c => funext fun e => (P.summed pl f point m batch'
            (S.forms (S.view pl (Φ.decode f) point m batch') at' c e)).symm))
    binds := fun pl f point m batch' rows shown => by
      obtain ⟨at', msg, full, values⟩ := shown
      refine S.binds pl (Φ.decode f) point m batch' ?_ ⟨at', msg, full, fun c e =>
        (P.summed pl f point m batch'
          (S.forms (S.view pl (Φ.decode f) point m batch') at' c e)).symm.trans (values c e)⟩
      have same := P.columns (S.batch (S.view pl (Φ.decode f) point m batch')) pl f point m
        batch' (S.weights (S.view pl (Φ.decode f) point m batch'))
      exact same ▸ rows }

end Groups.Free

namespace Sided

variable (D : S.Sided) {Γ : S.Groups} (Φ : Γ.Free) (P : Φ.Public)

/-- **The register `D` on the setup whose table is the two committed tables**: its weights
and forms are `D`'s set to zero at the cells of the view's mask, and its batch, encodings,
sums and ends are `D`'s at the decoded message. -/
def freed : (Φ.setup P).Sided where
  lanes := D.lanes
  values := D.values
  degree := D.degree
  positive := D.positive
  batch := D.batch
  weights := fun V c e i => offCells (P.mask V) (D.weights V c e i)
  codec := D.codec
  degrees := D.degrees
  fits := D.fits
  rounds := D.rounds
  forms := fun V at' c e => offCells (P.mask V) (D.forms V at' c e)
  forms_lanes := fun V point j e x => by
    unfold offCells
    split
    · exact ((mle_mul_left point 0 fun _ => 0).trans (zero_mul _)).symm.trans
        (congrArg (mle point) (funext fun _ => zero_mul _))
    · exact D.forms_lanes V point j e x
  Named := D.Named
  named_nonempty := D.named_nonempty
  named := D.named
  claims := D.claims
  claimed := D.claimed
  sideTruth := fun pl f => D.sideTruth pl (Φ.decode f)
  sideRound := fun pl f => D.sideRound pl (Φ.decode f)
  side_rounds := fun pl f => D.side_rounds pl (Φ.decode f)
  sideEnd := D.sideEnd
  side_end := fun pl f point m batch' i at' length =>
    (D.side_end pl (Φ.decode f) point m batch' i at' length).trans
      (congrArg (D.sideEnd (S.view pl (Φ.decode f) point m batch') i at')
        (funext fun c => funext fun e => (P.summed pl f point m batch'
          (D.forms (S.view pl (Φ.decode f) point m batch') at' c e)).symm))
  binds := fun pl f point m batch' rows shown starts => by
    obtain ⟨at', msg, full, values⟩ := shown
    refine D.binds pl (Φ.decode f) point m batch' ?_ ⟨at', msg, full, fun c e =>
      (P.summed pl f point m batch'
        (D.forms (S.view pl (Φ.decode f) point m batch') at' c e)).symm.trans (values c e)⟩
      starts
    have same := P.columns (D.batch (S.view pl (Φ.decode f) point m batch')) pl f point m
      batch' (D.weights (S.view pl (Φ.decode f) point m batch'))
    exact same ▸ rows

variable {D Φ P}

omit [DecidableEq K] in
/-- **The draws of the register on the two committed tables have the first register's
sizes.** -/
theorem freed_fits {ε : ℝ} (fits : D.Fits ε) : (D.freed Φ P).Fits ε :=
  ⟨fits.shell, fits.mix, fits.shared, fits.main⟩

end Sided

namespace Split

variable (D : S.Split) {Γ : S.Groups} (Φ : Γ.Free) (P : Φ.Public)

/-- **The register `D` on the setup whose table is the two committed tables**, with its
encoding of the later rounds. -/
def freed : (Φ.setup P).Split :=
  ⟨D.base.freed Φ P, D.tail⟩

end Split

namespace Solved

variable (D : S.Solved) (Φ : D.groups.Free) (P : Φ.Public)

/-- **The register on any first table.** Its setup's first message is the message with a
table. The table committed with the first message is that message's table, any table, and the
table committed with the main message is `groups.main m`. The values that it leaves out, its
message and its values are `D`'s. -/
def freed : (Φ.setup P).Solved where
  split := D.split.freed Φ P
  groups :=
    { early := D.groups.early
      group := Φ.table
      main := D.groups.main
      reads := fun _ _ => rfl }
  free := D.free
  pivot := D.pivot
  inside := D.inside
  Sent := D.Sent
  sent_nonempty := D.sent_nonempty
  sent := D.sent
  affine := D.affine
  names pl f point m batch' at' := by
    obtain ⟨msg, named⟩ := D.names pl (Φ.decode f) point m batch' at'
    exact ⟨msg, named.trans (funext fun c => funext fun e => (P.summed pl f point m batch'
      (D.split.base.forms (S.view pl (Φ.decode f) point m batch') at' c e)).symm)⟩

omit [DecidableEq K] in
/-- **The argument on a first message with a table is the argument of the register on any
first table.** -/
theorem freeArgument_eq (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : Φ.First)
    (point : Fin ℓz → E) (m : S.Main) (batch : E) :
    D.freeArgument Φ pl f point m batch = (D.freed Φ P).argument pl f point m batch := by
  unfold freeArgument argument
  refine congrArg (Game.draw E _) (funext fun ζ => ?_)
  have table : S.table (Φ.decode f) m =
      readTable D.groups.early (Φ.cells f) (Φ.table f) (D.groups.main m) :=
    funext fun x => Φ.reads f m x
  rw [table]
  have masked := solvedSplitGame_masked
    (D.split.base.batch (S.view pl (Φ.decode f) point m batch)) S.wVars (P.inside f) (Φ.table f)
    (D.groups.main m) (D.split.base.weights (S.view pl (Φ.decode f) point m batch))
    (D.split.base.codec (S.view pl (Φ.decode f) point m batch))
    (D.split.tail (S.view pl (Φ.decode f) point m batch))
    (D.split.base.side pl (Φ.decode f) point m batch ζ)
    (D.split.base.forms (S.view pl (Φ.decode f) point m batch))
    (D.split.base.finish (S.view pl (Φ.decode f) point m batch) ζ) D.free D.pivot D.Sent
    (D.sent (S.view pl (Φ.decode f) point m batch))
  refine masked.trans ?_
  rw [P.unread pl f point m batch]
  rfl

/-- **The game on any first table is the game of a register**: `Solved.freeGame` and the
game of `Solved.freed` are one tree. -/
theorem freeGame_eq : D.freeGame Φ = (D.freed Φ P).game := by
  unfold freeGame game gameWith
  refine congrArg (Game.recv _) (funext fun first => ?_)
  rcases first with _ | f
  · rfl
  refine congrArg (Game.draw _ _) (funext fun x => ?_)
  refine congrArg (Game.draw _ _) (funext fun point => ?_)
  refine congrArg (Game.recv _) (funext fun main => ?_)
  rcases main with _ | m
  · rfl
  refine congrArg (Game.draw _ _) (funext fun batch => ?_)
  exact congrArg (fun g => Game.bind g _) (D.freeArgument_eq Φ P _ f point m batch)

end Solved

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

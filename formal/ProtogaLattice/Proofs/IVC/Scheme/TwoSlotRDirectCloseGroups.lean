import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseMoved
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSidedLogged
import ProtogaLattice.Proofs.Compression.Fresh.Direct.PairMain

/-!
# Variant R: the two committed tables of a setup

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 18.

A setup `DirectCloseCoin` has one table `table f m`, a function of the first message and the
main message. An opening argument has no such table. It has a group of tables committed with
the first message and a group committed with the main message, and it gives one value of each
group's table at a point. The second group's table is any table: nothing in a commitment
makes it zero at the cells that the setup reads from the first message.

`Groups` states how a setup's table is read from two such tables. `group f` is the table
committed with the first message and `main m` the table committed with the main message, each
a function of its own message alone, and `early` marks the cells that the setup reads from
the first. A register whose main sum-check is `DirectFresh.pairMainGame` on these three reads
one value of `group f` and one value of `main m`, with the weights of the cells of `early` on
the first and the weights of the other cells on the second. What `main m` holds at a cell of
`early` then has weight zero in every claim, and the prover gains nothing by writing there
after the coins.

* `DirectCloseCoin.Groups`: **the two tables and the cells read from the first.**
* `Groups.late`: a setup whose table is the main message's alone has no cell read from the
  first.
* `Groups.moved`, `Groups.withLog`: the two tables of a setup with its cells rearranged, and
  of a setup whose first message carries a list of queries.
* `Groups.table_early`, `Groups.table_late`: the setup's table does not read the main table at
  a cell of `early`, nor the first table at another cell.
-/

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

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}

/-- **The two committed tables of a setup.** `group f` is the table committed with the first
message, before the positions and the consistency point are drawn. `main m` is the table
committed with the main message, after them. `early` marks the cells that the setup's table
reads from the first, and it reads every other cell from the second. -/
structure Groups (S : R.DirectCloseCoin Ds Shown O E Paths) where
  early : ℕ → Bool
  group : S.First → ℕ → E
  main : S.Main → ℕ → E
  reads : ∀ f m, S.table f m = mergeTable early (group f) (main m)

namespace Groups

variable {S : R.DirectCloseCoin Ds Shown O E Paths}

/-- **The tables of a setup whose table is the main message's alone**: no cell is read from
the first message, and the table committed with it is zero. -/
def late (main : S.Main → ℕ → E) (same : ∀ f m, S.table f m = main m) : S.Groups where
  early _ := false
  group _ _ := 0
  main := main
  reads f m := same f m

variable (Γ : S.Groups)

/-- **The two tables of the setup with its cells rearranged by `σ`**: each table and the set
`early`, read at cell `σ x`. -/
def moved (σ : Equiv.Perm ℕ) (within : ∀ x, σ x < 2 ^ S.wVars ↔ x < 2 ^ S.wVars) :
    (S.moved σ within).Groups where
  early x := Γ.early (σ x)
  group f x := Γ.group f (σ x)
  main m x := Γ.main m (σ x)
  reads f m := funext fun x => congrFun (Γ.reads f m) (σ x)

/-- **The two tables of the setup whose first message carries a list of queries.** -/
def withLog : S.withLog.Groups where
  early := Γ.early
  group f := Γ.group f.1
  main := Γ.main
  reads f m := Γ.reads f.1 m

omit [DecidableEq K] in
/-- **The setup's table does not read the main table at a cell of `early`.** Two main
messages whose tables agree at every other cell give the setup one table. -/
theorem table_early (f : S.First) {m m' : S.Main}
    (same : ∀ x, Γ.early x = false → Γ.main m x = Γ.main m' x) : S.table f m = S.table f m' := by
  rw [Γ.reads, Γ.reads]
  exact mergeTable_early _ _ _ same

omit [DecidableEq K] in
/-- **The setup's table does not read the first table at a cell outside `early`.** -/
theorem table_late {f f' : S.First} (m : S.Main)
    (same : ∀ x, Γ.early x = true → Γ.group f x = Γ.group f' x) : S.table f m = S.table f' m := by
  rw [Γ.reads, Γ.reads]
  exact mergeTable_late _ _ _ same

end Groups

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

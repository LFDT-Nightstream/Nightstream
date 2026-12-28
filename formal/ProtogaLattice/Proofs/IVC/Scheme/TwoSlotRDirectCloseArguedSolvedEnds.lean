import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseArguedSolved
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SolvedClaimEnds

/-!
# Variant R: what the last test of a register on two committed tables reads

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 20.

The last test of `Solved.argued` reads one value of each of the two committed tables of the
register (`Groups.group`, `Groups.main`), at the point of its main sum-check. These are the
two facts that a truncation of the two tables takes of the register's argument
(`Argued.Truncation.ends`, `Argued.Truncation.test`).

* `Solved.EndSized`, `Solved.argued_ends`: **at every end of the rounds the point of the main
  sum-check has `wVars` coordinates.**
* `Solved.argued_test_congr`: **the last test is the same on two pairs of tables whose two
  committed tables agree below `2^wVars`**, table by table, at such a public result.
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

namespace DirectCloseCoin.Solved

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  {S : R.DirectCloseCoin Ds Shown O E Paths} (D : S.Solved)

/-- The point of the main sum-check of a public result has `wVars` coordinates. -/
def EndSized (o : D.argued.End) : Prop :=
  o.2.2.2.2.2.2.1.length = S.wVars

omit [DecidableEq K] in
/-- **At every end of the rounds the point of the main sum-check has `wVars` coordinates.** -/
theorem argued_ends (V : R.CompactView Ds Shown E) : (D.argued.rounds V).Ends D.EndSized := by
  intro ζ
  exact TGame.Ends.bind (fun o sized => sized)
    (publicSolvedSplitGame_ends (D.split.base.batch V) (D.split.base.weights V)
      (fun ts : S.First × S.Main => S.table ts.1 ts.2) S.wVars D.groups.early
      (fun ts => D.groups.group ts.1) (fun ts => D.groups.main ts.2) (D.split.base.codec V)
      (D.split.tail V) (ℓ₀ + ℓ₁) (D.split.base.mix ζ (D.split.base.claimed V))
      (fun ts => (D.split.base.side V.places ts.1 V.point ts.2 V.batch ζ).truth)
      (fun ts => (D.split.base.side V.places ts.1 V.point ts.2 V.batch ζ).round)
      (D.split.base.forms V) (D.split.base.finish V ζ) D.free D.pivot D.Sent (D.sent V))

omit [DecidableEq K] in
/-- **The last test is the same on two pairs of tables whose two committed tables agree below
`2^wVars`**, the table committed with the first message and the one committed with the main
message, at a public result whose point has `wVars` coordinates. -/
theorem argued_test_congr (V : R.CompactView Ds Shown E) {f f' : S.First} {m m' : S.Main}
    (first : ∀ x < 2 ^ S.wVars, D.groups.group f x = D.groups.group f' x)
    (main : ∀ x < 2 ^ S.wVars, D.groups.main m x = D.groups.main m' x) (o : D.argued.End)
    (sized : D.EndSized o) : D.argued.test V (f, m) o = D.argued.test V (f', m') o :=
  solvedTest_congr _ _ _ _ _ _ _ _ _ sized first main

end DirectCloseCoin.Solved

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

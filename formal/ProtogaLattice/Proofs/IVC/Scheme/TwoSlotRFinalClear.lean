import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRFinalAcceptAll

/-!
# Variant R: the direct close with the tables as their own commitments

Decision record: `paper/decisions/DR-050-final-composition.md`.

The commitments and the opening argument of the final verifier are parameters. This file
names the instance in which each commitment is the table itself and the opening argument
checks the opening in the clear: the two commitments are tables with the view's clear parts
that pass the argument's last test. It is not succinct and it is no candidate for the final
output. It is the instance in which the opening argument is complete and accepts only what
two tables pass, so that completeness and the verifier's check are proved of one argument.

What is proved of it and what is not. The argument is complete, and where it accepts, the
two commitments are tables that pass the last test at the view. The opening assumption at
the errors 0 and the lift at the error 0 are proved for its truncated form
(`Proofs.IVC.Scheme.TwoSlotRFinalTruncated`, `Proofs.IVC.Scheme.TwoSlotRFinalWitness`), not
in this file. At the v1 sizes an untruncated table is a function on `ℕ`, so this instance
has no codec there (`tests.V1R.TwoSlotRFinalNonVacuity`); the truncated form has one
(`tests.V1R.TwoSlotRFinalWitness`).

* `DirectCloseCoin.clearArgue`: **the opening argument that checks the tables in the
  clear.**
* `DirectCloseCoin.clearArgue_accepts_iff`: where it accepts, the commitments are tables
  with the view's clear parts that pass the last test.
* `DirectCloseCoin.fine_clear_argueComplete`: **it is complete.**
* `DirectCloseCoin.clearArgue_rejects_absent`: it rejects an absent table, so it is not the
  argument that accepts everything.
* `DirectCloseCoin.fine_clear_final_complete`: **completeness of the final verifier with
  it**, with no premise about the opening argument.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Compression.Game.Interaction

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type} [Field E] [Algebra E K]
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Fintype E] [DecidableEq E]

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  (S : R.DirectCloseCoin Ds Shown O E) {Key : Type} (sized : Shown → Prop)

/-- **The two commitments open to tables that pass the last test at the view**: they are a
first table and a main table, the view holds their clear parts, and the argument's last test
accepts the view's public result on them. -/
def ClearOpens (c₁ : Option S.First) (c₂ : Option S.Main) (v : S.FineView) : Prop :=
  ∃ f m x point p batch, c₁ = some f ∧ c₂ = some m ∧
    v = some ((S.opening f).seen, x, point, some ((S.shown f m, p), batch)) ∧
    S.argumentTest ((S.opening f).seen.view (R.placesAt Ds x.lists) (S.shown f m) point batch)
      (f, m) p = true

open Classical in
/-- **The opening argument that checks the tables in the clear.** The commitments are the
tables, and the argument has no move: it accepts exactly when they open to tables that pass
the last test at the view (`ClearOpens`). -/
noncomputable def clearArgue : Key → Option S.First → Option S.Main → S.FineView → Game Bool :=
  fun _ c₁ c₂ v => .pure (decide (S.ClearOpens c₁ c₂ v))

omit [DecidableEq K] in
/-- **Where the argument accepts, the commitments are tables that pass the last test**, and
conversely. -/
theorem clearArgue_accepts_iff (key : Key) (c₁ : Option S.First) (c₂ : Option S.Main)
    (v : S.FineView) :
    (S.clearArgue key c₁ c₂ v).CanEnsure (· = true) ↔ S.ClearOpens c₁ c₂ v := by
  classical
  exact decide_eq_true_iff

omit [DecidableEq K] in
/-- The argument rejects an absent first table: it is not the argument that accepts
everything. -/
theorem clearArgue_rejects_absent (key : Key) (c₂ : Option S.Main) (v : S.FineView) :
    ¬ (S.clearArgue key none c₂ v).CanEnsure (· = true) := fun accepted => by
  obtain ⟨f, -, -, -, -, -, absent, -⟩ := (S.clearArgue_accepts_iff key none c₂ v).mp accepted
  cases absent

/-- **The argument is complete** along the protocol whose commitments are the tables. -/
theorem fine_clear_argueComplete (key : Key) :
    (S.fine sized (fun _ f => f) (fun _ m => m) (S.clearArgue (Key := Key))).protocol.ArgueComplete
      key () () :=
  S.fine_argueComplete sized _ _ _ key fun f m x point batch p passed =>
    (S.clearArgue_accepts_iff key _ _ _).mpr ⟨f, m, x, point, p, batch, rfl, rfl, rfl, passed⟩

/-- **Completeness of the final verifier whose commitments are the tables.** If the table
game can be won with an accepted transcript in `Good` whose clear parts are within the
bounds, then on every function in place of the permutation, at every tag and every codec,
some proof string makes the compiled verifier of the committed game accept with a view that
holds the statement of a transcript in `Good`. No property of the opening argument is a
premise: its completeness is `fine_clear_argueComplete`. -/
theorem fine_clear_final_complete {F : Type} [Add F] [Zero F] {rate cap : ℕ} (key : Key)
    (tag : Fin cap → F)
    (cod : Codec F ((S.fine sized (fun _ f => f) (fun _ m => m)
      (S.clearArgue (Key := Key))).real key))
    (O' : PermQuery (Block F rate cap) → Block F rate cap)
    (Good : R.CoinTranscript Ds E → Prop)
    (within : ∀ f x point m batch, Good ⟨S.transcript f point m batch, x, S.word f⟩ →
      (S.opening f).seen.Sized ∧ sized (S.shown f m))
    (ensure : CanEnsure S.game fun res => ∃ T, res = some T ∧ Good T) :
    ∃ proof v, (S.fine sized (fun _ f => f) (fun _ m => m)
        (S.clearArgue (Key := Key))).finalResult key tag cod O' proof = some (v, true) ∧
      ∃ T, FineView.statement S v = some T.close.claim.statement ∧ Good T :=
  S.fine_final_complete sized _ _ _ key tag cod O' Good within ensure
    (S.fine_clear_argueComplete sized key)

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

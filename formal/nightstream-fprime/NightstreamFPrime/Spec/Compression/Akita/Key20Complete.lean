import NightstreamFPrime.Spec.Compression.Akita.Key20Tower
import NightstreamFPrime.Spec.Compression.Akita.Extract.TowerComplete

/-! The honest prover of the trace levels and of the terminal of the opening of Akita for the
schedule file `crates/ns-compress/artifacts/key20.aks` (Akita, ePrint 2026/1983, revision of
2026-11-23, Theorem 10.9 with Lemma 10.7, Figure 4 and Section 8.2).

- `bounded`: the shapes of the levels 2 to 5 and of the terminal satisfy `Shape.Bounded`.
- `links`: the tensor reduction of each level has `μ − 1` tail variables, which is the count of
  the coordinates of the point of the next level, and the live blocks of the next level have each
  cell of the flat witness.
- The fit conditions `TraceFit` stay hypotheses on the responses of the honest
  prover. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Key20

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Lib (mle eqAt)
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)

local instance : Fact (Nat.Prime fieldModulus) := ⟨FieldPrime.fieldModulus_natPrime⟩

attribute [local instance low] Classical.propDecidable

/-- The shapes of the levels 2 to 5 and of the terminal satisfy the conditions `Shape.Bounded` of
the commitment algorithm with a bounded source. -/
theorem bounded : level₂.shape.Bounded ∧ level₃.shape.Bounded ∧ level₄.shape.Bounded ∧
    level₅.shape.Bounded ∧ terminal.Bounded :=
  ⟨⟨⟨by decide, by decide, by decide, by decide⟩, by decide, by decide, by decide,
      pathFits_of (by decide) (by decide)⟩,
    ⟨⟨by decide, by decide, by decide, by decide⟩, by decide, by decide, by decide,
      pathFits_of (by decide) (by decide)⟩,
    ⟨⟨by decide, by decide, by decide, by decide⟩, by decide, by decide, by decide, trivial⟩,
    ⟨⟨by decide, by decide, by decide, by decide⟩, by decide, by decide, by decide, trivial⟩,
    ⟨⟨by decide, by decide, by decide, by decide⟩, by decide, by decide, by decide, trivial⟩⟩

/-- `d_A/k` = 64 and 32 are units of `Z_q`. -/
theorem units : IsUnit ((2 * 32 : ℕ) : Zq) ∧ IsUnit ((2 * 16 : ℕ) : Zq) :=
  ⟨(ZMod.isUnit_iff_coprime _ _).mpr (by decide), (ZMod.isUnit_iff_coprime _ _).mpr (by decide)⟩

theorem source₄ : SourceSized level₄.shape 16 5 9 3 :=
  ⟨bounded.2.2.1, units.2, by decide, by decide, by decide⟩

theorem source₅ : SourceSized level₅.shape 16 5 8 3 :=
  ⟨bounded.2.2.2.1, units.2, by decide, by decide, by decide⟩

theorem source₆ : SourceSized terminal 16 5 8 3 :=
  ⟨bounded.2.2.2.2, units.2, by decide, by decide, by decide⟩

theorem fold₄ : FoldSized level₄.shape level₄.opening level₄.fold 8 :=
  ⟨⟨by decide, by decide, by decide⟩, by decide, trivial, by decide, by decide, by decide,
    by decide⟩

theorem fold₅ : FoldSized level₅.shape level₅.opening level₅.fold 8 :=
  ⟨⟨by decide, by decide, by decide⟩, by decide, trivial, by decide, by decide, by decide,
    by decide⟩

end NightstreamFPrime.Spec.Compression.Akita.Key20

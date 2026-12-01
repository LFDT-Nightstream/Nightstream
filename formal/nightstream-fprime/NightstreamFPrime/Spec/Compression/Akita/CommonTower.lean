import NightstreamFPrime.Spec.Compression.Akita.Common
import NightstreamFPrime.Spec.Compression.Akita.Extract.Credit

/-! Facts for the error sum of the opening suffix of Akita (ePrint 2026/1983, revision of
2026-11-23, Corollary 10.35 (ii) and Corollary 10.49 with (206)). `Key30Tower.lean` uses them for
`key30.aks`.

- `card_field`: `|E| = q²` for the extension field of degree 2.
- `uncredited` and `sum_le_mul`: the claims do not count the work credit `2^{−g}` on the fold
  term (`decisions/akita-compression.md` (d)). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Common

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint

local instance : Fact (Nat.Prime fieldModulus) := ⟨FieldPrime.fieldModulus_natPrime⟩

attribute [local instance low] Classical.propDecidable

/-- The extension field of degree 2 has `q²` elements. -/
theorem card_field {E : Type} [Field E] [Fintype E] [Algebra Zq E] [Degree2 E] :
    Fintype.card E = fieldModulus ^ 2 := by
  rw [← Nat.card_eq_fintype_card,
    Nat.card_congr ((Degree2.coords (E := E)).toEquiv.trans (QuadraticAlgebra.equivProd 2 0)),
    Nat.card_prod, sq]
  exact congrArg₂ _ (Nat.card_zmod _) (Nat.card_zmod _)

/-- The claims do not count the work credit `2^{−g}` on the fold term
(`decisions/akita-compression.md` (d)). -/
theorem uncredited {x y : ℝ} {g : ℕ} (nonnegative : 0 ≤ x) (bound : x ≤ y) :
    1 / 2 ^ g * x ≤ y :=
  (mul_le_of_le_one_left nonnegative
    (div_le_one_of_le₀ (one_le_pow₀ one_le_two) (by positivity))).trans bound

/-- A sum of `count` numbers in `[0, p]` without the work credit is at most `count·p`. -/
theorem sum_le_mul {ι : Type} [Fintype ι] {f : ι → ℝ} {p : ℝ} {count g : ℕ}
    (card : Fintype.card ι = count) (nonnegative : ∀ b, 0 ≤ f b) (each : ∀ b, f b ≤ p) :
    1 / 2 ^ g * ∑ b, f b ≤ count * p := by
  have total := Finset.sum_le_card_nsmul Finset.univ f p fun b _ => each b
  rw [Finset.card_univ, card, nsmul_eq_mul] at total
  exact uncredited (Finset.sum_nonneg fun b _ => nonnegative b) total

end NightstreamFPrime.Spec.Compression.Akita.Common

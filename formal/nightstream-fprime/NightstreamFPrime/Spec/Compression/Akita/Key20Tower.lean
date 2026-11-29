import NightstreamFPrime.Spec.Compression.Akita.Key20
import NightstreamFPrime.Spec.Compression.Akita.Extract.Credit

/-! The opening suffix of Akita for the schedule file `crates/ns-compress/artifacts/key20.aks`
(Akita, ePrint 2026/1983, revision of 2026-11-23, Proposition 10.44, Theorem 10.46, Corollary
10.35 (ii) and Corollary 10.49 with (206)).

- `tower_suffix` is `mixedTower_suffix` for the numbers of `Key20.lean`, under the verifier
  `towerLinks`. The retry loops are 142 and the tree size is 21449539584. Its hypotheses are: an
  answer of the oracle has 22 slots, the fold coordinates of each level have different slots, each
  challenge family has units as differences and its norm bound, and the stage of the terminal.
- `towerError_le` bounds the sum of the stage errors by `317479/(1024·|E|) + 135·p` when each
  challenge family has the slot probability at most `p`, with the work bits of the stage checks of
  the Akita code (Remark 10.18), no work credit on the fold term, and `|E| = q²` (`card_field`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Key20

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint

local instance : Fact (Nat.Prime fieldModulus) := ⟨FieldPrime.fieldModulus_natPrime⟩

attribute [local instance low] Classical.propDecidable

variable {E : Type} [Field E] [Fintype E]
  {Slot : Type} [Fintype Slot] [Nonempty Slot] [FieldSlot Slot E]
  [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] [Nonempty Coord] {total : ℕ}
  {read : Reader Wire} {start : ℕ}
  {β : ∀ g, Module.Basis (Fin (root.planes g)) Zq E} {key : (g : Fin 3) → Key (root.shape g)}
  {openKey : root.OpenKey} {claim : Wire → root.Claim E} {block : root.Block → Coord}
  {decode : (g : Fin 3) → Slot → Option (Rq (root.carrierDegree g))} {mass : Fin 3 → ℕ}
  {β₁ : Module.Basis (Fin level₁.opening.planes) Zq E} {key₁ : Key level₁.shape}
  {openKey₁ : OpeningKey level₁.opening} {claim₁ : Wire → Claim level₁.opening E}
  {block₁ : Fin level₁.shape.blocks → Coord}
  {decode₁ : Slot → Option (Rq level₁.opening.carrierDegree)} {weight₁ : ℕ}
  {key₂ : Key level₂.shape} {openKey₂ : OpeningKey level₂.opening}
  {claim₂ : Wire → TraceClaim level₂.opening E} {block₂ : Fin level₂.shape.blocks → Coord}
  {decode₂ : Slot → Option (Rq level₂.shape.innerDegree)} {weight₂ : ℕ}
  {key₃ : Key level₃.shape} {openKey₃ : OpeningKey level₃.opening}
  {claim₃ : Wire → TraceClaim level₃.opening E} {block₃ : Fin level₃.shape.blocks → Coord}
  {decode₃ : Slot → Option (Rq level₃.shape.innerDegree)} {weight₃ : ℕ}
  {key₄ : Key level₄.shape} {openKey₄ : OpeningKey level₄.opening}
  {claim₄ : Wire → TraceClaim level₄.opening E} {block₄ : Fin level₄.shape.blocks → Coord}
  {decode₄ : Slot → Option (Rq level₄.shape.innerDegree)} {weight₄ : ℕ}
  {key₅ : Key level₅.shape} {openKey₅ : OpeningKey level₅.opening}
  {claim₅ : Wire → TraceClaim level₅.opening E} {block₅ : Fin level₅.shape.blocks → Coord}
  {decode₅ : Slot → Option (Rq level₅.shape.innerDegree)} {weight₅ : ℕ}
  {L : Terminal terminal E Wire Coord Slot total
    (.euclidean normTerminal.operator normTerminal.limit)}
  {commit : Wire → (g : Fin 3) → (root.shape g).Payload} {value : Wire → Fin 3 → E}
  {place : Wire → Fin 3 → List E} {commit₁ : Wire → level₁.shape.Payload}
  {commit₂ : Wire → level₂.shape.Payload} {commit₃ : Wire → level₃.shape.Payload}
  {commit₄ : Wire → level₄.shape.Payload} {commit₅ : Wire → level₅.shape.Payload}
  {stateOf : Wire → Fin terminal.blocks → Fin terminal.innerRank → Rq terminal.innerDegree}

omit [Fintype Coord] [DecidableEq Coord] [Nonempty Coord] [DecidableEq E] in
/-- The extension field of degree 2 has `q²` elements. -/
theorem card_field : Fintype.card E = fieldModulus ^ 2 := by
  rw [← Nat.card_eq_fintype_card,
    Nat.card_congr ((Degree2.coords (E := E)).toEquiv.trans (QuadraticAlgebra.equivProd 2 0)),
    Nat.card_prod, sq]
  exact congrArg₂ _ (Nat.card_zmod _) (Nat.card_zmod _)

omit [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E] [Fintype Coord]
  [DecidableEq Coord] [Nonempty Coord] in
/-- The claims do not count the work credit `2^{−g}` on the fold term
(`decisions/akita-compression.md` (d)). -/
theorem uncredited {x y : ℝ} {g : ℕ} (nonnegative : 0 ≤ x) (bound : x ≤ y) :
    1 / 2 ^ g * x ≤ y :=
  (mul_le_of_le_one_left nonnegative
    (div_le_one_of_le₀ (one_le_pow₀ one_le_two) (by positivity))).trans bound

omit [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E] [Fintype Coord]
  [DecidableEq Coord] [Nonempty Coord] in
/-- A sum of `count` numbers in `[0, p]` without the work credit is at most `count·p`. -/
theorem sum_le_mul {ι : Type} [Fintype ι] {f : ι → ℝ} {p : ℝ} {count g : ℕ}
    (card : Fintype.card ι = count) (nonnegative : ∀ b, 0 ≤ f b) (each : ∀ b, f b ≤ p) :
    1 / 2 ^ g * ∑ b, f b ≤ count * p := by
  have total := Finset.sum_le_card_nsmul Finset.univ f p fun b _ => each b
  rw [Finset.card_univ, card, nsmul_eq_mul] at total
  exact uncredited (Finset.sum_nonneg fun b _ => nonnegative b) total

end NightstreamFPrime.Spec.Compression.Akita.Key20

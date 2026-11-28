import NightstreamFPrime.Spec.Nebula.FieldFingerprint
import NightstreamFPrime.Spec.Nebula.SegmentGate

/-! Candidate for the memory test of SPEC.md section 7.3. -/

namespace NightstreamFPrime.Spec.Nebula

open scoped FieldExtensionRing
local instance : Fact (Nat.Prime fieldModulus) := ⟨FieldPrime.fieldModulus_natPrime⟩

private abbrev BaseField := ZMod fieldModulus

example {A B : Multiset Tuple} {m : ℕ} (different : A ≠ B)
    (small : ∀ τ ∈ A + B, τ.Small) (sizeA : A.card ≤ m) (sizeB : B.card ≤ m) :
    (((BadChallenges (E := K) A B) ×ˢ (BadChallenges (E := BaseField) A B)).card : ℚ≥0) /
        Fintype.card ((K × K) × (BaseField × BaseField)) ≤
      (2 * (m : ℚ≥0)) ^ 2 / (fieldModulus : ℚ≥0) ^ 3 := by
  rw [Finset.card_product, Fintype.card_prod, Nat.cast_mul, Nat.cast_mul, mul_div_mul_comm]
  refine (mul_le_mul (FieldFingerprint.field_badChallenges_frequency different small sizeA sizeB)
    (badChallenges_frequency (E := BaseField) different small sizeA sizeB) (by positivity)
    (by positivity)).trans_eq ?_
  rw [ZMod.card, Nat.cast_pow, div_mul_div_comm]
  ring

private def mixedBits : WasmSize → ℕ
  | .micro | .small => 158
  | .medium => 157
  | .large => 156

example (size : WasmSize) :
    let p := size.geometry
    let charge := p.sMax * (2 * p.maxTuples) ^ 2
    charge * 2 ^ mixedBits size ≤ fieldModulus ^ 3 ∧
      fieldModulus ^ 3 < charge * 2 ^ (mixedBits size + 1) := by
  cases size <;> decide +kernel

example (size : WasmSize) :
    let p := size.geometry
    (2 ^ 128 + 1) * (p.sMax * (2 * p.maxTuples) ^ 2) * 2 ^ 28 < fieldModulus ^ 3 := by
  cases size <;> decide +kernel

example (size : WasmSize) :
    let p := size.geometry
    let charge := p.sMax * (2 * p.maxTuples) ^ 2
    (441421355 + 1) * charge * 2 ^ 128 ≤ fieldModulus ^ 3 := by
  cases size <;> decide +kernel

example :
    let p := WasmSize.large.geometry
    fieldModulus ^ 3 < (441421356 + 1) * (p.sMax * (2 * p.maxTuples) ^ 2) * 2 ^ 128 := by
  decide +kernel

private abbrev BoundedTuple := {τ : Tuple // τ.Small}

private def tuplePoint (τ : BoundedTuple) : K :=
  let t := τ.val.1
  let g := τ.val.2.1
  let v := τ.val.2.2
  ⟨⟨g, τ.property.2.1⟩, ⟨v + 2 ^ 32 * t, by
    obtain ⟨ht, _, hv⟩ := τ.property
    dsimp [t, v, fieldModulus]
    omega⟩⟩

private theorem tuplePoint_injective : Function.Injective tuplePoint := by
  intro τ σ equal
  apply Subtype.ext
  have g := congrArg (fun k : K => k.c0.val) equal
  have packed := congrArg (fun k : K => k.c1.val) equal
  change τ.val.2.1 = σ.val.2.1 at g
  change τ.val.2.2 + 2 ^ 32 * τ.val.1 = σ.val.2.2 + 2 ^ 32 * σ.val.1 at packed
  obtain ⟨_, _, hv⟩ := τ.property
  obtain ⟨_, _, hv'⟩ := σ.property
  exact Prod.ext (by omega) (Prod.ext g (by omega))

section Points

variable {T E : Type} [CommRing E] (encode : T → E)

private noncomputable def tuplePolynomial (A : Multiset T) : Polynomial E :=
  Polynomial.ofMultiset (A.map encode)

private theorem tuplePolynomial_eval (A : Multiset T) (x : E) :
    (tuplePolynomial encode A).eval x = (A.map fun τ => x - encode τ).prod := by
  simp [tuplePolynomial, Polynomial.ofMultiset_apply, Polynomial.eval_multiset_prod,
    Multiset.map_map]

variable [IsDomain E]

private theorem tuplePolynomial_degree (A : Multiset T) :
    (tuplePolynomial encode A).natDegree = A.card := by
  rw [tuplePolynomial, Polynomial.ofMultiset_apply, Polynomial.natDegree_multiset_prod_X_sub_C_eq_card,
    Multiset.card_map]

variable [Fintype E] [DecidableEq E]

private noncomputable def matchingPoints (A B : Multiset T) : Finset E :=
  Finset.univ.filter fun x => (A.map fun τ => x - encode τ).prod =
    (B.map fun τ => x - encode τ).prod

attribute [local irreducible] matchingPoints

private theorem matchingPoints_card (inj : Function.Injective encode) {A B : Multiset T} {m : ℕ}
    (different : A ≠ B) (sizeA : A.card ≤ m) (sizeB : B.card ≤ m) :
    (matchingPoints encode A B).card ≤ m := by
  let d := tuplePolynomial encode A - tuplePolynomial encode B
  have nz : d ≠ 0 := by
    intro zero
    exact different (Multiset.map_injective inj
      (Polynomial.ofMultiset_injective E (sub_eq_zero.mp zero)))
  have subset : matchingPoints encode A B ⊆ d.roots.toFinset := by
    intro x member
    simp only [matchingPoints, Finset.mem_filter, Finset.mem_univ, true_and] at member
    rw [Multiset.mem_toFinset, Polynomial.mem_roots nz]
    change (tuplePolynomial encode A - tuplePolynomial encode B).eval x = 0
    rw [Polynomial.eval_sub, tuplePolynomial_eval, tuplePolynomial_eval, sub_eq_zero]
    exact member
  calc
    _ ≤ d.roots.toFinset.card := Finset.card_le_card subset
    _ ≤ d.roots.card := Multiset.toFinset_card_le _
    _ ≤ d.natDegree := Polynomial.card_roots' d
    _ ≤ max (tuplePolynomial encode A).natDegree (tuplePolynomial encode B).natDegree := Polynomial.natDegree_sub_le _ _
    _ ≤ m := by simpa only [tuplePolynomial_degree] using max_le sizeA sizeB

end Points

example {A B : Multiset BoundedTuple} {m : ℕ} (different : A ≠ B)
    (sizeA : A.card ≤ m) (sizeB : B.card ≤ m) :
    (((matchingPoints tuplePoint A B) ×ˢ (matchingPoints tuplePoint A B)).card : ℚ≥0) / Fintype.card (K × K) ≤
      (m : ℚ≥0) ^ 2 / (fieldModulus : ℚ≥0) ^ 4 := by
  have bound := matchingPoints_card tuplePoint tuplePoint_injective different sizeA sizeB
  rw [Finset.card_product, Fintype.card_prod, FieldExtensionRing.card_K]
  push_cast
  rw [show (fieldModulus : ℚ≥0) ^ 2 * fieldModulus ^ 2 = (fieldModulus : ℚ≥0) ^ 4 by ring, pow_two]
  apply div_le_div_of_nonneg_right _ (by positivity)
  exact_mod_cast Nat.mul_le_mul bound bound

private def tuplePointBits : WasmSize → ℕ
  | .micro | .small => 224
  | .medium => 223
  | .large => 222

example (size : WasmSize) :
    let p := size.geometry
    let charge := p.sMax * p.maxTuples ^ 2
    (charge * 2 ^ tuplePointBits size ≤ fieldModulus ^ 4 ∧
      fieldModulus ^ 4 < charge * 2 ^ (tuplePointBits size + 1)) ∧
      (2 ^ 128 + 1) * charge * 2 ^ 94 < fieldModulus ^ 4 := by
  cases size <;> decide +kernel

private abbrev GeometryTuple (p : Geometry) := Fin p.cells × Fin (2 ^ p.wTs) × Fin (2 ^ 32)

private def recordNumber {p : Geometry} (r : GeometryTuple p) :
    Fin ((p.cells * 2 ^ p.wTs) * 2 ^ 32) :=
  finProdFinEquiv (finProdFinEquiv (r.1, r.2.1), r.2.2)

example {p : Geometry} (r : GeometryTuple p) :
    (recordNumber r).val = r.2.2.val + 2 ^ 32 * (r.2.1.val + 2 ^ p.wTs * r.1.val) := rfl

private theorem fitsWord (size : WasmSize) :
    (size.geometry.cells * 2 ^ size.geometry.wTs) * 2 ^ 32 ≤ fieldModulus := by
  cases size <;> decide +kernel

private def encodeWord (E : Type) [NatCast E] {p : Geometry} (r : GeometryTuple p) : E :=
  (recordNumber r).val

private theorem encodeWord_injective (E : Type) [CommRing E] [CharP E fieldModulus] (size : WasmSize) :
    Function.Injective (encodeWord E (p := size.geometry)) := by
  intro a b equal
  have same : recordNumber a = recordNumber b := Fin.ext
    (CharP.natCast_injOn_Iio E fieldModulus ((recordNumber a).isLt.trans_le (fitsWord size))
      ((recordNumber b).isLt.trans_le (fitsWord size)) equal)
  have pair := finProdFinEquiv.injective same
  have first := finProdFinEquiv.injective (congrArg Prod.fst pair)
  cases a with | mk g tv =>
    rcases tv with ⟨t, v⟩
    rcases b with ⟨h, u, w⟩
    rcases Prod.mk.inj first with ⟨rfl, rfl⟩
    exact congrArg (fun x => (g, t, x)) (Prod.mk.inj pair).2

example {p : Geometry} (valid : p.Valid) {ts idx : ℕ} {z : StepRecords}
    (rows : StepRows p ts z) (position : idx < p.n) {τ : Tuple} (member : τ ∈ (stepMultisets p ts idx z).all) :
    ∃ r : GeometryTuple p, r.1.val = τ.2.1 ∧ r.2.1.val = τ.1 ∧ r.2.2.val = τ.2.2 := by
  obtain ⟨_, ht, hg, hv⟩ := stepMultisets_small valid rows position τ member
  exact ⟨(⟨_, hg⟩, ⟨_, ht⟩, ⟨_, hv⟩), rfl, rfl, rfl⟩

example (size : WasmSize) {A B : Multiset (GeometryTuple size.geometry)} {m : ℕ}
    (different : A ≠ B) (sizeA : A.card ≤ m) (sizeB : B.card ≤ m) :
    let base := matchingPoints (encodeWord BaseField) A B
    let ext := matchingPoints (encodeWord K) A B
    ((base ×ˢ (base ×ˢ base)).card : ℚ≥0) / Fintype.card (BaseField × BaseField × BaseField) ≤
      (m : ℚ≥0) ^ 3 / (fieldModulus : ℚ≥0) ^ 3 ∧
    ((ext ×ˢ base).card : ℚ≥0) / Fintype.card (K × BaseField) ≤
      (m : ℚ≥0) ^ 2 / (fieldModulus : ℚ≥0) ^ 3 ∧
    ((ext ×ˢ (ext ×ˢ base)).card : ℚ≥0) / Fintype.card (K × K × BaseField) ≤
      (m : ℚ≥0) ^ 3 / (fieldModulus : ℚ≥0) ^ 5 := by
  have base := matchingPoints_card (encodeWord BaseField) (encodeWord_injective BaseField size)
    different sizeA sizeB
  have ext := matchingPoints_card (encodeWord K) (encodeWord_injective K size) different sizeA sizeB
  dsimp only
  simp only [Finset.card_product, Fintype.card_prod, ZMod.card, FieldExtensionRing.card_K]
  refine ⟨?_, ?_, ?_⟩
  · rw [show fieldModulus * (fieldModulus * fieldModulus) = fieldModulus ^ 3 by ring, Nat.cast_pow]
    apply div_le_div_of_nonneg_right _ (by positivity)
    exact_mod_cast (Nat.mul_le_mul base (Nat.mul_le_mul base base)).trans_eq (by ring)
  · rw [show fieldModulus ^ 2 * fieldModulus = fieldModulus ^ 3 by ring, Nat.cast_pow]
    apply div_le_div_of_nonneg_right _ (by positivity)
    exact_mod_cast (Nat.mul_le_mul ext base).trans_eq (by ring)
  · rw [show fieldModulus ^ 2 * (fieldModulus ^ 2 * fieldModulus) = fieldModulus ^ 5 by ring, Nat.cast_pow]
    apply div_le_div_of_nonneg_right _ (by positivity)
    exact_mod_cast (Nat.mul_le_mul ext (Nat.mul_le_mul ext base)).trans_eq (by ring)

private abbrev ThreePoints := BaseField × BaseField × BaseField

private noncomputable def acceptedPoints {p : Geometry} (A B : Multiset (GeometryTuple p)) : Finset ThreePoints :=
  let base := matchingPoints (encodeWord BaseField) A B
  base ×ˢ (base ×ˢ base)

private theorem memFilter {α : Type} {P : α → Prop} {d : DecidablePred P}
    {s : Finset α} {a : α} : a ∈ @Finset.filter α P d s ↔ a ∈ s ∧ P a :=
  Finset.mem_filter

private theorem fiber_card_le {C Coins R : Type} [Fintype C] [Fintype Coins]
    (play : C × Coins → Option R) (r : R) [DecidablePred fun c => play c = some r]
    (points : Finset C) (closes : ∀ c, play c = some r → c.1 ∈ points) :
    (Finset.univ.filter fun c => play c = some r).card ≤ points.card * Fintype.card Coins := by
  refine (Finset.card_le_card (t := points ×ˢ Finset.univ) ?_).trans_eq (by simp)
  intro c mem
  exact Finset.mem_product.mpr ⟨closes c (memFilter.mp mem).2, Finset.mem_univ _⟩

attribute [local irreducible] acceptedPoints

example (size : WasmSize) {Coins Records : Type} [Fintype Coins]
    (play : ThreePoints × Coins → Option Records)
    (left right : Records → Multiset (GeometryTuple size.geometry))
    (sizes : ∀ r, (left r).card ≤ size.geometry.maxTuples ∧ (right r).card ≤ size.geometry.maxTuples)
    (closes : ∀ c r, play c = some r → c.1 ∈ acceptedPoints (left r) (right r)) :
    let bad := fun r => left r ≠ right r
    ((errors play bad).card : ℚ≥0) / Fintype.card (ThreePoints × Coins) ≤
      (size.geometry.maxTuples : ℚ≥0) ^ 3 / (fieldModulus : ℚ≥0) ^ 3 +
        ((disagreements play bad).card : ℚ≥0) /
          ((Fintype.card (ThreePoints × Coins) : ℚ≥0) * (successes play).card) := by
  classical
  let m := size.geometry.maxTuples
  have bound := retry_frequency play (fun r => left r ≠ right r)
    (bound := m ^ 3 * Fintype.card Coins) (by
      intro r neq
      have h := matchingPoints_card (encodeWord BaseField) (encodeWord_injective BaseField size)
        neq (sizes r).1 (sizes r).2
      refine (fiber_card_le play r (acceptedPoints (left r) (right r)) (fun c => closes c r)).trans ?_
      simp only [acceptedPoints, Finset.card_product]
      exact Nat.mul_le_mul_right _ ((Nat.mul_le_mul h (Nat.mul_le_mul h h)).trans_eq (by ring)))
  refine bound.trans (add_le_add ?_ le_rfl)
  simp only [ThreePoints, Fintype.card_prod, ZMod.card, Nat.cast_mul, Nat.cast_pow, m]
  rcases Nat.eq_zero_or_pos (Fintype.card Coins) with empty | pos
  · simp [empty]
  · have positive : (0 : ℚ≥0) < Fintype.card Coins := by exact_mod_cast pos
    rw [mul_div_mul_right _ _ positive.ne']
    exact le_of_eq (by ring_nf)

private def threeBaseBits : WasmSize → ℕ
  | .micro | .small => 147
  | .medium => 145
  | .large => 143

private def packedMixedBits : WasmSize → ℕ
  | .micro | .small => 160
  | .medium => 159
  | .large => 158

example (size : WasmSize) :
    let p := size.geometry
    let calls := 2 ^ 128 + 2 ^ 64 + 1
    let charge := p.sMax * p.maxTuples ^ 3
    let mixed := p.sMax * p.maxTuples ^ 2
    (charge * 2 ^ threeBaseBits size ≤ fieldModulus ^ 3 ∧
      fieldModulus ^ 3 < charge * 2 ^ (threeBaseBits size + 1)) ∧
    (mixed * 2 ^ packedMixedBits size ≤ fieldModulus ^ 3 ∧
      fieldModulus ^ 3 < mixed * 2 ^ (packedMixedBits size + 1)) ∧
    calls * charge * 2 ^ 15 < fieldModulus ^ 3 ∧
    calls * mixed * 2 ^ 30 < fieldModulus ^ 3 ∧
    fieldModulus ^ 2 < calls * p.sMax * p.maxTuples ∧
    fieldModulus ^ 2 < calls * p.sMax * p.maxTuples ^ 2 := by
  cases size <;> decide +kernel

example (size : WasmSize) :
    let p := size.geometry
    let charge := p.sMax * p.maxTuples ^ 3
    let attempts := 2 ^ 256 + 2 ^ 64 + 1
    let bits := threeBaseBits size + 128
    (charge * 2 ^ bits ≤ fieldModulus ^ 5 ∧ fieldModulus ^ 5 < charge * 2 ^ (bits + 1)) ∧
    attempts * charge * 2 ^ 15 < fieldModulus ^ 5 ∧
    2 ^ 265 * charge * 64 < fieldModulus ^ 5 ∧
    fieldModulus ^ 4 < attempts * p.sMax * p.maxTuples ∧
    fieldModulus ^ 5 < attempts * p.sMax * p.maxTuples ^ 5 := by
  cases size <;> decide +kernel

example : let p := WasmSize.large.geometry
    fieldModulus ^ 5 < 2 ^ 266 * p.sMax * p.maxTuples ^ 3 * 64 := by decide +kernel

end NightstreamFPrime.Spec.Nebula

import Mathlib.Algebra.Polynomial.Roots
import Mathlib.Algebra.CharP.Basic
import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Data.Fintype.Pi
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.GCongr
import ProtogaLattice.Spec.Nebula.Memory.Records

/-!
# The memory fingerprint and its bound

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. SuperNeo at `4630ccf`
(`formal/nightstream-fprime/NightstreamFPrime/Spec/Nebula/Fingerprint.lean`, Apache-2.0; see
`NOTICE`) hashes a tuple `(t, g, v)` with one pair over `K` as `g + η1 · (v + 2^32 · t) − η2`.
DR-033 hashes the tuple as one word `v + 2^32 · t + 2^(32 + W_ts) · g` (`Tuple.word`) with one
challenge `η` and the factor `η − word`, and takes three independent copies over `F`.

Owns the fingerprint and the first part of the fingerprint bound. The carrier `E` is any
commutative ring. Over a finite domain `K` whose characteristic is above every word
(`Geometry.FitsWord`), the products of different multisets of at most `m` tuples of the geometry
agree at most `m` challenges (`badChallenges_card`). Over `copies` independent copies, the ring
`Fin copies → K`, the fingerprint of each copy is the fingerprint over `K`, and at most `m^copies` of
the `|K|^copies` challenges make the products agree (`copiesBadChallenges_card`). It does not own
how the multisets arise (the row products) or the memory round. -/

namespace ProtogaLattice.Protocols.Memory

/-- DR-033's word of a tuple `(t, g, v)`: `v + 2^32 · t + 2^(32 + W_ts) · g`. -/
def Tuple.word (p : Geometry) (τ : Tuple) : ℕ := τ.2.2 + 2 ^ 32 * τ.1 + 2 ^ (32 + p.wTs) * τ.2.1

/-- A tuple in the geometry's ranges: `t < 2^W_ts`, `g < R + M` and `v < 2^32`. -/
def Tuple.Small (p : Geometry) (τ : Tuple) : Prop :=
  τ.1 < 2 ^ p.wTs ∧ τ.2.1 < p.cells ∧ τ.2.2 < 2 ^ 32

/-- The low part `v + 2^32 · t` of a word is below `2^(32 + W_ts)`. -/
theorem Tuple.low_lt {w t v : ℕ} (ht : t < 2 ^ w) (hv : v < 2 ^ 32) :
    v + 2 ^ 32 * t < 2 ^ (32 + w) := by
  calc v + 2 ^ 32 * t < 2 ^ 32 * (t + 1) := by rw [Nat.mul_succ]; omega
    _ ≤ 2 ^ 32 * 2 ^ w := Nat.mul_le_mul_left _ ht
    _ = 2 ^ (32 + w) := (pow_add 2 32 w).symm

/-- The word of a tuple of the geometry is below `(R + M) · 2^(32 + W_ts)`. -/
theorem Tuple.word_lt {p : Geometry} {τ : Tuple} (small : τ.Small p) :
    τ.word p < p.cells * 2 ^ (32 + p.wTs) := by
  obtain ⟨ht, hg, hv⟩ := small
  have low := Tuple.low_lt ht hv
  unfold Tuple.word
  calc τ.2.2 + 2 ^ 32 * τ.1 + 2 ^ (32 + p.wTs) * τ.2.1
      < 2 ^ (32 + p.wTs) + 2 ^ (32 + p.wTs) * τ.2.1 := by omega
    _ = 2 ^ (32 + p.wTs) * (τ.2.1 + 1) := by ring
    _ ≤ 2 ^ (32 + p.wTs) * p.cells := Nat.mul_le_mul_left _ hg
    _ = p.cells * 2 ^ (32 + p.wTs) := Nat.mul_comm _ _

/-- The word is injective on the tuples of the geometry. -/
theorem Tuple.word_injective {p : Geometry} {τ σ : Tuple} (τSmall : τ.Small p)
    (σSmall : σ.Small p) (same : τ.word p = σ.word p) : τ = σ := by
  obtain ⟨t, g, v⟩ := τ
  obtain ⟨t', g', v'⟩ := σ
  obtain ⟨ht, -, hv⟩ := τSmall
  obtain ⟨ht', -, hv'⟩ := σSmall
  unfold Tuple.word at same
  dsimp only at same ht hv ht' hv'
  have positive : 0 < 2 ^ (32 + p.wTs) := Nat.two_pow_pos _
  have low := Tuple.low_lt ht hv
  have low' := Tuple.low_lt ht' hv'
  have high : g = g' := by
    have := congrArg (· / 2 ^ (32 + p.wTs)) same
    simp only [Nat.add_mul_div_left _ _ positive, Nat.div_eq_of_lt low, Nat.div_eq_of_lt low',
      Nat.zero_add] at this
    exact this
  subst high
  have lows : v + 2 ^ 32 * t = v' + 2 ^ 32 * t' := Nat.add_right_cancel same
  have stamp : t = t' := by
    have := congrArg (· / 2 ^ 32) lows
    simp only [Nat.add_mul_div_left _ _ (Nat.two_pow_pos 32), Nat.div_eq_of_lt hv,
      Nat.div_eq_of_lt hv', Nat.zero_add] at this
    exact this
  subst stamp
  rw [Nat.add_right_cancel lows]

/-- The pad tuple is a tuple of every geometry with a cell. -/
theorem padTuple_small {p : Geometry} (positive : 0 < p.cells) : padTuple.Small p :=
  ⟨Nat.two_pow_pos _, positive, Nat.two_pow_pos _⟩

variable {E : Type} [CommRing E]

/-- DR-033's fingerprint of a tuple: `η − word`. -/
def fingerprint (p : Geometry) (η : E) (τ : Tuple) : E := η - (τ.word p : E)

/-- The fingerprint product of a multiset. -/
def product (p : Geometry) (η : E) (A : Multiset Tuple) : E := (A.map (fingerprint p η)).prod

/-- The close product equation of SuperNeo's SPEC.md section 7.5. -/
def Multisets.ProductEq (p : Geometry) (η : E) (m : Multisets) : Prop :=
  product p η m.initial * product p η m.write = product p η m.read * product p η m.final

theorem product_add (p : Geometry) (η : E) (A B : Multiset Tuple) :
    product p η (A + B) = product p η A * product p η B := by
  simp only [product, Multiset.map_add, Multiset.prod_add]

theorem productEq_iff (p : Geometry) (η : E) (m : Multisets) :
    m.ProductEq p η ↔ product p η (m.initial + m.write) = product p η (m.read + m.final) := by
  rw [Multisets.ProductEq, product_add, product_add]

/-- Completeness of the test: balanced multisets pass for every challenge. -/
theorem productEq_of_balanced (p : Geometry) (η : E) {m : Multisets} (balanced : m.Balanced) :
    m.ProductEq p η :=
  (productEq_iff p η m).mpr (congrArg (product p η) balanced)

/-! ### Independent copies: the fingerprint over `Fin copies → K` -/

section Copies

variable {K : Type} [CommRing K] {copies : ℕ}

/-- The fingerprint over `Fin copies → K` is the fingerprint of each copy. -/
theorem fingerprint_apply (p : Geometry) (η : Fin copies → K) (τ : Tuple) (c : Fin copies) :
    fingerprint p η τ c = fingerprint p (η c) τ := by
  simp [fingerprint]

/-- The product over `Fin copies → K` is the product of each copy. -/
theorem product_apply (p : Geometry) (η : Fin copies → K) (A : Multiset Tuple) (c : Fin copies) :
    product p η A c = product p (η c) A := by
  have each := map_multiset_prod (Pi.evalRingHom (fun _ : Fin copies => K) c)
    (A.map (fingerprint p η))
  simp only [Pi.evalRingHom_apply, Multiset.map_map, Function.comp_def, fingerprint_apply] at each
  exact each

/-- The close equation over `Fin copies → K` holds exactly when it holds for every copy. -/
theorem productEq_apply (p : Geometry) (η : Fin copies → K) (m : Multisets) :
    m.ProductEq p η ↔ ∀ c, m.ProductEq p (η c) := by
  simp only [Multisets.ProductEq, funext_iff, Pi.mul_apply, product_apply]

end Copies

/-! ### The bound -/

section Count

/-- The challenges on which the products of `A` and `B` agree. -/
def BadChallenges {E : Type} [CommRing E] [Fintype E] [DecidableEq E] (p : Geometry)
    (A B : Multiset Tuple) : Finset E :=
  Finset.univ.filter fun η => product p η A = product p η B

variable {K : Type} [CommRing K] [IsDomain K] [Fintype K] [DecidableEq K] {q : ℕ} [CharP K q]

omit [IsDomain K] [Fintype K] [DecidableEq K] in
/-- Different multisets of tuples of the geometry have different multisets of words in `K`, when
the words are below the characteristic. -/
theorem words_ne {p : Geometry} (fits : p.FitsWord q) {A B : Multiset Tuple} (different : A ≠ B)
    (small : ∀ τ ∈ A + B, τ.Small p) :
    A.map (fun τ => (τ.word p : K)) ≠ B.map fun τ => (τ.word p : K) := by
  intro same
  apply different
  have smallA : ∀ τ ∈ A, τ.Small p := fun τ member => small τ (Multiset.mem_add.mpr (Or.inl member))
  have smallB : ∀ τ ∈ B, τ.Small p := fun τ member => small τ (Multiset.mem_add.mpr (Or.inr member))
  have injective : Function.Injective fun τ : {τ : Tuple // τ.Small p} => (τ.1.word p : K) := by
    intro τ σ equal
    have below (ρ : {τ : Tuple // τ.Small p}) : ρ.1.word p < q :=
      lt_of_lt_of_le (Tuple.word_lt ρ.2) fits
    exact Subtype.ext (Tuple.word_injective τ.2 σ.2
      (CharP.natCast_injOn_Iio K q (below τ) (below σ) equal))
  have lift (D : Multiset Tuple) (smallD : ∀ τ ∈ D, τ.Small p) :
      (D.pmap Subtype.mk smallD).map Subtype.val = D := by
    simp [Multiset.map_pmap, Multiset.pmap_eq_map]
  have liftWord (D : Multiset Tuple) (smallD : ∀ τ ∈ D, τ.Small p) :
      (D.pmap Subtype.mk smallD).map (fun τ => (τ.1.word p : K)) =
        D.map fun τ => (τ.word p : K) := by
    simp [Multiset.map_pmap, Multiset.pmap_eq_map]
  have lifted : A.pmap Subtype.mk smallA = B.pmap Subtype.mk smallB :=
    Multiset.map_injective injective (by rw [liftWord, liftWord, same])
  rw [← lift A smallA, ← lift B smallB, lifted]

open Polynomial in
/-- The fingerprint bound for one copy, as a count: the products of different multisets of at most
`m` tuples of the geometry agree at most `m` challenges of `K`. The difference of the two monic
products is a nonzero polynomial of degree at most `m`. -/
theorem badChallenges_card {p : Geometry} (fits : p.FitsWord q) {A B : Multiset Tuple} {m : ℕ}
    (different : A ≠ B) (small : ∀ τ ∈ A + B, τ.Small p) (sizeA : Multiset.card A ≤ m)
    (sizeB : Multiset.card B ≤ m) : (BadChallenges (E := K) p A B).card ≤ m := by
  set a : Multiset K := A.map fun τ => (τ.word p : K) with ha
  set b : Multiset K := B.map fun τ => (τ.word p : K) with hb
  set P : K[X] := (a.map fun x => X - C x).prod - (b.map fun x => X - C x).prod with hP
  have nonzero : P ≠ 0 := by
    intro zero
    apply words_ne (K := K) fits different small
    have equal := congrArg roots (sub_eq_zero.mp zero)
    rwa [roots_multiset_prod_X_sub_C, roots_multiset_prod_X_sub_C] at equal
  have degree : P.natDegree ≤ m := by
    refine (natDegree_sub_le _ _).trans (max_le ?_ ?_)
    · rw [natDegree_multiset_prod_X_sub_C_eq_card, ha, Multiset.card_map]
      exact sizeA
    · rw [natDegree_multiset_prod_X_sub_C_eq_card, hb, Multiset.card_map]
      exact sizeB
  have eval (η : K) : P.eval η = product p η A - product p η B := by
    simp only [hP, ha, hb, eval_sub, eval_multiset_prod, Multiset.map_map, Function.comp_def,
      eval_X, eval_C, product]
    rfl
  have sub : BadChallenges (E := K) p A B ⊆ P.roots.toFinset := by
    intro η member
    have agree := (Finset.mem_filter.mp member).2
    rw [Multiset.mem_toFinset, mem_roots nonzero, IsRoot, eval, agree, sub_self]
  calc (BadChallenges (E := K) p A B).card ≤ P.roots.toFinset.card := Finset.card_le_card sub
    _ ≤ Multiset.card P.roots := Multiset.toFinset_card_le _
    _ ≤ P.natDegree := card_roots' P
    _ ≤ m := degree

variable {copies : ℕ}

/-- The fingerprint bound for independent copies, as a count: at most `m^copies` of the
`|K|^copies` challenges over `Fin copies → K` make the products of `A ≠ B` agree. -/
theorem copiesBadChallenges_card {p : Geometry} (fits : p.FitsWord q) {A B : Multiset Tuple}
    {m : ℕ} (different : A ≠ B) (small : ∀ τ ∈ A + B, τ.Small p) (sizeA : Multiset.card A ≤ m)
    (sizeB : Multiset.card B ≤ m) :
    (BadChallenges (E := Fin copies → K) p A B).card ≤ m ^ copies := by
  have sub : BadChallenges (E := Fin copies → K) p A B ⊆
      Fintype.piFinset fun _ => BadChallenges (E := K) p A B := by
    intro η member
    have agree := (Finset.mem_filter.mp member).2
    rw [Fintype.mem_piFinset]
    intro c
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, by rw [← product_apply, ← product_apply, agree]⟩
  calc (BadChallenges (E := Fin copies → K) p A B).card
      ≤ (Fintype.piFinset fun _ : Fin copies => BadChallenges (E := K) p A B).card :=
        Finset.card_le_card sub
    _ = (BadChallenges (E := K) p A B).card ^ copies := by
        rw [Fintype.card_piFinset, Finset.prod_const, Finset.card_univ, Fintype.card_fin]
    _ ≤ m ^ copies := Nat.pow_le_pow_left (badChallenges_card fits different small sizeA sizeB) _

/-- The fingerprint bound for independent copies, as a frequency: `ε_test ≤ (m / |K|)^copies`. -/
theorem copiesBadChallenges_frequency {p : Geometry} (fits : p.FitsWord q) {A B : Multiset Tuple}
    {m : ℕ} (different : A ≠ B) (small : ∀ τ ∈ A + B, τ.Small p) (sizeA : Multiset.card A ≤ m)
    (sizeB : Multiset.card B ≤ m) :
    ((BadChallenges (E := Fin copies → K) p A B).card : ℝ) / Fintype.card (Fin copies → K) ≤
      ((m : ℝ) / Fintype.card K) ^ copies := by
  have count : ((BadChallenges (E := Fin copies → K) p A B).card : ℝ) ≤ (m : ℝ) ^ copies := by
    exact_mod_cast copiesBadChallenges_card fits different small sizeA sizeB
  rw [Fintype.card_fun, Fintype.card_fin, Nat.cast_pow, div_pow]
  exact div_le_div_of_nonneg_right count (by positivity)

end Count

end ProtogaLattice.Protocols.Memory

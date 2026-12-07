import ProtogaLattice.Foundations.Norms.BasisDigits
import ProtogaLattice.Spec.Parameters.Ring
import ProtogaLattice.Proofs.Folding.Range.Nega
import Mathlib.Data.Int.CardIntervalMod
import tests.Meta.AxiomAudit
import tests.V1.SlackFold
import tests.V1.Corollary1

/-!
# DR-022's ring `F_q[X]/(X^64 + 1)`: norms, challenges, units, digits and the range proof

Each `def … : Prop` states a claim about `K[X]/(X^D + 1)`, or about DR-022's ring, `X^64 + 1`
over `q = 2^64 − 59` (`paper/decisions/DR-022-field-ring.md`), using Mathlib notions only:
`AdjoinRoot`, `Polynomial.cyclotomic`, `ZMod.valMinAbs`, `orderOf`, `IsSquare`, `IsUnit`, sums
and suprema over `Fin D`. The exception is the norm model:
`NegaNormLaws`, `Nega64StrongChallenges`, `Nega64HFoldComplete`, `NegaNCFoldingRangeProof` and
`StepNC` assert the existence of a `NormModel` and a `ChallengeSet`, structures whose fields are
the norm laws. Each `theorem` proves its target from the library (`Math.Nega`,
`Foundations.Norms.BasisDigits`, `Proofs.Folding.Range.Nega`, `Spec.Parameters.Modulus`, `Spec.Parameters.Ring`).

This is the paper's ring (Section 2.3). `X^64 + 1` is not a field over this `q`: `Nega64Units`
(Lemma 2 at `d' = 2`) gives the units that challenge differences need.

Shared notation: `PolyN K D` is `AdjoinRoot (X^D + 1)` over `K`, `θ` is its root, and
`elN K D c = ∑_i c_i θ^i` is the element with coefficient vector `c`. A residue `a ∈ ℤ_q` has
centred absolute value `|a.valMinAbs|`, its representative in `(−q/2, q/2]`.

* `NegaRing`: `1, θ, …, θ^{D−1}` is a basis, `θ^D = −1`, and the product's coefficients.
* `NegaExpansion`: `‖a b‖_∞ ≤ ‖a‖_1 ‖b‖_∞` for centred coefficients, with no factor 2.
* `NegaNormLaws`: a norm model with `‖x‖ = max_i |x_i|` and `‖c‖_op ≤ ∑_i |c_i|`.
* `NegaSignedDigits`: ERR-PGL-011's signed digits in this ring.
* `V1Prime`: `q = 2^64 − 59` is prime, `q ≡ 5 (mod 8)`, `q` has order 32 modulo 128, `2` is not
  a square modulo `q`, and `x ↦ x^7` is a permutation (`gcd(7, q − 1) = 1`).
* `Nega64Units`: `X^64 + 1 = Φ_128 = (X^32 − r)(X^32 + r)` with `r² = −1` and both factors
  irreducible, and every nonzero element with centred coefficients at most `B`, `2B² < q`, is a
  unit; `B = 4` covers differences of challenges.
* `AkitaRingUnits`: the same units statement for Akita's rings `X^d + 1`, every power of two `d`
  from 64 to 2048 (DR-028, unit C1).
* `Nega64StrongChallenges`: the challenge set `[−2, 2]^64` is a strong sampling set with
  `T = 128` and `|C| = 5^64`.
* `Nega64HFoldComplete`: DR-001's fold is complete over this ring with these challenges.
* `NegaConstantTermIdentity`: `ct(ĉ · a) = ∑_t c_t a_t` for `X^D + 1`, DR-003's twist.
* `NCRowSplit`: DR-003 item 3, each claim over `R_E` split into `ν` rows over `R_q`.
* `NegaNCFoldingRangeProof`: DR-003's range proof over this ring is a folding range proof,
  complete and sound.
* `StepNC`: Corollary 1 for one step at this ring with that range proof and DR-001's fold.
-/

namespace ProtogaLattice.Tests.Nega64

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols ProtogaLattice.Params ProtogaLattice.Tests.Corollary1

open scoped Matrix

universe u v

/-- `K[X]/(X^D + 1)`. -/
abbrev PolyN (K : Type u) [CommRing K] (D : ℕ) : Type u :=
  AdjoinRoot (Polynomial.X ^ D + 1 : Polynomial K)

/-- `elN K D c = ∑_i c_i θ^i`, the element of `K[X]/(X^D + 1)` with coefficients `c`. -/
noncomputable abbrev elN (K : Type u) [CommRing K] (D : ℕ) (c : Fin D → K) : PolyN K D :=
  ∑ i, c i • AdjoinRoot.root (Polynomial.X ^ D + 1 : Polynomial K) ^ (i : ℕ)

theorem elN_eq_cf_symm (K : Type u) [CommRing K] [Nontrivial K] (D : ℕ) [NeZero D] :
    elN K D = (Nega.cf K D).symm :=
  funext fun c => (Nega.cf_symm_apply c).symm

/-! ## The ring -/

/-- In `K[X]/(X^D + 1)` the powers `1, θ, …, θ^{D−1}` are a basis (`elN` is bijective) and
`θ^D = −1`. So the product of `∑_i a_i θ^i` and `∑_j b_j θ^j` has coefficient
`∑_{i+j=k} a_i b_j − ∑_{i+j=k+D} a_i b_j` at `θ^k`. -/
def NegaRing : Prop :=
  ∀ (K : Type u) [CommRing K] [Nontrivial K] (D : ℕ) [NeZero D],
    Function.Bijective (elN K D) ∧
      AdjoinRoot.root (Polynomial.X ^ D + 1 : Polynomial K) ^ D = -1 ∧
      ∀ a b : Fin D → K, elN K D a * elN K D b = elN K D fun k =>
        ∑ i : Fin D, ∑ j : Fin D, a i * b j *
          (((if (i : ℕ) + j = k then 1 else if (i : ℕ) + j = k + D then -1 else 0 : ℤ)) : K)

theorem negaRing : NegaRing.{u} := by
  intro K _ _ D _
  rw [elN_eq_cf_symm]
  refine ⟨(Nega.cf K D).symm.bijective, Nega.θ_pow_self, fun a b => ?_⟩
  apply (Nega.cf K D).injective
  funext k
  rw [Nega.cf_mul_eq_sum_negaSign]
  simp only [LinearEquiv.apply_symm_apply]
  rfl

/-- The expansion factor: over `ℤ_q`, the product of `∑_i a_i θ^i` and `∑_j b_j θ^j` has centred
coefficients at most `(∑_i |a_i|) max_j |b_j|`. -/
def NegaExpansion : Prop :=
  ∀ (q D : ℕ) [Fact (1 < q)] [NeZero D] (a b : Fin D → ZMod q),
    ∃ c : Fin D → ZMod q, elN (ZMod q) D a * elN (ZMod q) D b = elN (ZMod q) D c ∧
      ∀ k, (c k).valMinAbs.natAbs ≤
        (∑ i, (a i).valMinAbs.natAbs) * univ.sup fun j => (b j).valMinAbs.natAbs

theorem negaExpansion : NegaExpansion := by
  intro q D _ _ a b
  refine ⟨Nega.cf (ZMod q) D (elN (ZMod q) D a * elN (ZMod q) D b), ?_, fun k => ?_⟩
  · rw [elN_eq_cf_symm, LinearEquiv.symm_apply_apply]
  · have h := negaInfNorm_mul_le ((Nega.cf (ZMod q) D).symm a) ((Nega.cf (ZMod q) D).symm b)
    rw [negaOneNorm_cf_symm, negaInfNorm_cf_symm] at h
    rw [elN_eq_cf_symm]
    exact (cabs_le_negaInfNorm _ k).trans h

/-- `ℤ_q[X]/(X^D + 1)` has a norm model with `‖x‖ = max_i |x_i|` for centred coefficients and
`‖c‖_op ≤ ∑_i |c_i|`. The norm vanishes only at `0`. -/
def NegaNormLaws : Prop :=
  ∀ (q D : ℕ) [Fact (1 < q)] [NeZero D],
    ∃ M : NormModel (PolyN (ZMod q) D),
      (∀ c, M.norm (elN (ZMod q) D c) = univ.sup fun i => (c i).valMinAbs.natAbs) ∧
      (∀ c, M.opNorm (elN (ZMod q) D c) ≤ ∑ i, (c i).valMinAbs.natAbs) ∧
      (∀ x, M.norm x = 0 ↔ x = 0)

theorem negaNormLaws : NegaNormLaws := by
  intro q D _ _
  refine ⟨negaNorm q D, fun c => ?_, fun c => ?_, fun x => negaInfNorm_eq_zero⟩
  · rw [elN_eq_cf_symm, negaNorm_norm, negaInfNorm_cf_symm]
    rfl
  · rw [elN_eq_cf_symm]
    have h := negaOpNorm_le ((Nega.cf (ZMod q) D).symm c)
    rwa [negaOneNorm_cf_symm] at h

/-- ERR-PGL-011 in `ℤ_q[X]/(X^D + 1)` (Section 5.3, line 607; D.5, line 1387): if every centred
coefficient of `x = ∑_i c_i θ^i` has absolute value at most `γ` and `b^k ≥ γ + 1`, then
`x = ∑_{j<k} b^j x_j` where every `x_j` has centred coefficients of absolute value at most
`b − 1`. -/
def NegaSignedDigits : Prop :=
  ∀ (q D : ℕ) [Fact (1 < q)] [NeZero D] (γ b k : ℕ) (c : Fin D → ZMod q),
    (∀ i, (c i).valMinAbs.natAbs ≤ γ) → γ + 1 ≤ b ^ k →
    ∃ d : Fin k → Fin D → ZMod q, (∀ j i, (d j i).valMinAbs.natAbs ≤ b - 1) ∧
      elN (ZMod q) D c = ∑ j : Fin k, (b : PolyN (ZMod q) D) ^ (j : ℕ) * elN (ZMod q) D (d j)

theorem negaSignedDigits : NegaSignedDigits := by
  intro q D _ _ γ b k c hc hb
  have hx : negaInfNorm ((Nega.cf (ZMod q) D).symm c) ≤ γ := by
    rw [negaInfNorm_cf_symm]
    exact Finset.sup_le fun i _ => hc i
  obtain ⟨xs, hxs, hnorm⟩ := exists_signedDigits_basis hx hb
  refine ⟨fun j => Nega.cf (ZMod q) D (xs j), fun j i => ?_, ?_⟩
  · exact (negaInfNorm_le_iff.mp (hnorm j)) i
  · rw [elN_eq_cf_symm]
    simp only [LinearEquiv.symm_apply_apply]
    exact hxs

/-! ## The field `2^64 − 59` -/

/-- DR-022: `q = 2^64 − 59` is prime, `q ≡ 5 (mod 8)`, and `q` has order 32 modulo 128. `2` is not
a square modulo `q`, so `F_q[u]/(u² − 2)` is a field. `gcd(7, q − 1) = 1`, and `x ↦ x^7`,
Poseidon2's S-box (DR-026), is a permutation of `F_q`. -/
def V1Prime : Prop :=
  (2 ^ 64 - 59).Prime ∧ (2 ^ 64 - 59) % 8 = 5 ∧ orderOf ((2 ^ 64 - 59 : ℕ) : ZMod 128) = 32 ∧
    ¬IsSquare (2 : ZMod (2 ^ 64 - 59)) ∧ Nat.Coprime 7 (2 ^ 64 - 59 - 1) ∧
    Function.Bijective fun x : ZMod (2 ^ 64 - 59) => x ^ 7

theorem v1Prime : V1Prime := by
  rw [V1Prime, ← v1Modulus_eq]
  exact ⟨v1_prime, v1Modulus_mod_eight, orderOf_v1Modulus (e := 5) (by norm_num),
    v1_two_not_isSquare, v1_coprime_seven, v1_pow_seven_bijective⟩

/-- Over `q = 2^64 − 59`, every nonzero `∑_i c_i θ^i ∈ F_q[X]/(X^{2^{e+1}} + 1)`, `e ≥ 1`, whose
centred coefficients are at most `B`, with `2B² < q`, is a unit. -/
theorem v1Nega_elN_isUnit {e : ℕ} (he : 1 ≤ e) (B : ℕ) (c : Fin (2 ^ (e + 1)) → ZMod v1Modulus)
    (hB : 2 * B ^ 2 < v1Modulus) (hc : c ≠ 0) (hcB : ∀ i, (c i).valMinAbs.natAbs ≤ B) :
    IsUnit (elN (ZMod v1Modulus) (2 ^ (e + 1)) c) := by
  rw [elN_eq_cf_symm]
  refine v1Nega_isUnit_of_infNorm_le he hB (fun h0 => hc ?_) ?_
  · exact (Nega.cf (ZMod v1Modulus) _).symm.map_eq_zero_iff.mp h0
  · rw [negaInfNorm_cf_symm]
    exact Finset.sup_le fun i _ => hcB i

/-- Lemma 2 at `d' = 2` for `X^64 + 1` over `q = 2^64 − 59`: `X^64 + 1` is the cyclotomic polynomial
`Φ_128`, and it is `(X^32 − r)(X^32 + r)` for some `r` with `r² = −1`, both factors irreducible.
Every nonzero element whose centred coefficients are at most `B`, with `2B² < q`, is a unit; in
particular every nonzero element with centred coefficients at most `4`. -/
def Nega64Units : Prop :=
  (Polynomial.X ^ 64 + 1 : Polynomial (ZMod (2 ^ 64 - 59))) =
      Polynomial.cyclotomic 128 (ZMod (2 ^ 64 - 59)) ∧
    (∃ r : ZMod (2 ^ 64 - 59), r ^ 2 = -1 ∧
      (Polynomial.X ^ 64 + 1 : Polynomial (ZMod (2 ^ 64 - 59))) =
        (Polynomial.X ^ 32 - Polynomial.C r) * (Polynomial.X ^ 32 + Polynomial.C r) ∧
      Irreducible (Polynomial.X ^ 32 - Polynomial.C r : Polynomial (ZMod (2 ^ 64 - 59))) ∧
      Irreducible (Polynomial.X ^ 32 + Polynomial.C r : Polynomial (ZMod (2 ^ 64 - 59)))) ∧
    (∀ (B : ℕ) (c : Fin 64 → ZMod (2 ^ 64 - 59)), 2 * B ^ 2 < 2 ^ 64 - 59 → c ≠ 0 →
      (∀ i, (c i).valMinAbs.natAbs ≤ B) → IsUnit (elN (ZMod (2 ^ 64 - 59)) 64 c)) ∧
    ∀ c : Fin 64 → ZMod (2 ^ 64 - 59), c ≠ 0 → (∀ i, (c i).valMinAbs.natAbs ≤ 4) →
      IsUnit (elN (ZMod (2 ^ 64 - 59)) 64 c)

theorem nega64Units : Nega64Units := by
  rw [Nega64Units, ← v1Modulus_eq]
  have hq4 := v1Modulus_mod_four
  have hord : orderOf (v1Modulus : ZMod (2 ^ (5 + 2))) = 2 ^ 5 := orderOf_v1Modulus (by norm_num)
  have hunit : ∀ (B : ℕ) (c : Fin 64 → ZMod v1Modulus), 2 * B ^ 2 < v1Modulus → c ≠ 0 →
      (∀ i, (c i).valMinAbs.natAbs ≤ B) → IsUnit (elN (ZMod v1Modulus) 64 c) :=
    v1Nega_elN_isUnit (e := 5) (by norm_num)
  obtain ⟨r, hr⟩ := exists_sq_eq_neg_one hq4
  have hr' : (-r) ^ 2 = -1 := by rw [neg_sq, hr]
  have hplus : (Polynomial.X ^ 32 + Polynomial.C r : Polynomial (ZMod v1Modulus)) =
      Polynomial.X ^ 32 - Polynomial.C (-r) := by
    rw [Polynomial.C_neg, sub_neg_eq_add]
  refine ⟨(cyclotomic_two_pow_eq (R := ZMod v1Modulus) 6).symm,
    ⟨r, hr, ?_, irreducible_X_pow_sub_C (e := 5) hq4 hord hr, ?_⟩,
    hunit, fun c hc hcB => hunit 4 c (by norm_num [v1Modulus]) hc hcB⟩
  · rw [hplus]
    exact X_pow_add_one_eq_mul hr 32
  · rw [hplus]
    exact irreducible_X_pow_sub_C (e := 5) hq4 hord hr'

/-- DR-028, unit C1: Akita's rings `F_q[X]/(X^d + 1)` over `q = 2^64 − 59`, for every power of two
`d` from 64 to 2048. `q` has order `d/2` modulo `2d`, so `X^d + 1` has two irreducible factors.
Every nonzero element whose centred coefficients are at most `B`, with `2B² < q`, is a unit; in
particular every nonzero element with centred coefficients at most `4`. That covers each difference
of two of Akita's challenges, whose coefficients lie in `[−2, 2]`, which Akita's extractor cancels
(ePrint 2026/1983, Lemma 10.23 and Theorem 10.31). -/
def AkitaRingUnits : Prop :=
  ∀ d ∈ [64, 128, 256, 512, 1024, 2048],
    orderOf ((2 ^ 64 - 59 : ℕ) : ZMod (2 * d)) = d / 2 ∧
    (∀ (B : ℕ) (c : Fin d → ZMod (2 ^ 64 - 59)), 2 * B ^ 2 < 2 ^ 64 - 59 → c ≠ 0 →
      (∀ i, (c i).valMinAbs.natAbs ≤ B) → IsUnit (elN (ZMod (2 ^ 64 - 59)) d c)) ∧
    ∀ c : Fin d → ZMod (2 ^ 64 - 59), c ≠ 0 → (∀ i, (c i).valMinAbs.natAbs ≤ 4) →
      IsUnit (elN (ZMod (2 ^ 64 - 59)) d c)

theorem akitaRingUnits : AkitaRingUnits := by
  rw [AkitaRingUnits, ← v1Modulus_eq]
  have h : ∀ e, 1 ≤ e → ∀ d, d = 2 ^ (e + 1) →
      orderOf (v1Modulus : ZMod (2 * d)) = d / 2 ∧
      (∀ (B : ℕ) (c : Fin d → ZMod v1Modulus), 2 * B ^ 2 < v1Modulus → c ≠ 0 →
        (∀ i, (c i).valMinAbs.natAbs ≤ B) → IsUnit (elN (ZMod v1Modulus) d c)) ∧
      ∀ c : Fin d → ZMod v1Modulus, c ≠ 0 → (∀ i, (c i).valMinAbs.natAbs ≤ 4) →
        IsUnit (elN (ZMod v1Modulus) d c) := fun e he d hd => by
    subst hd
    refine ⟨?_, v1Nega_elN_isUnit he,
      fun c hc hcB => v1Nega_elN_isUnit he 4 c (by norm_num [v1Modulus]) hc hcB⟩
    rw [show 2 * 2 ^ (e + 1) = 2 ^ (e + 2) by ring,
      show 2 ^ (e + 1) / 2 = 2 ^ e by rw [pow_succ, Nat.mul_div_cancel _ two_pos]]
    exact orderOf_v1Modulus he
  intro d hd
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hd
  rcases hd with rfl | rfl | rfl | rfl | rfl | rfl
  · exact h 5 (by norm_num) _ (by norm_num)
  · exact h 6 (by norm_num) _ (by norm_num)
  · exact h 7 (by norm_num) _ (by norm_num)
  · exact h 8 (by norm_num) _ (by norm_num)
  · exact h 9 (by norm_num) _ (by norm_num)
  · exact h 10 (by norm_num) _ (by norm_num)

/-! ## Challenges -/

/-- `F_q[X]/(X^64 + 1)` over `q = 2^64 − 59` has a norm model with the centred norms,
`‖c‖_op ≤ ∑_i |c_i|`, and a strong sampling set `C = {∑_i c_i θ^i : c ∈ [−2, 2]^64}` with expansion
factor `T = 64 · 2 = 128` and `|C| = 5^64`. -/
def Nega64StrongChallenges : Prop :=
  ∃ (M : NormModel (PolyN (ZMod (2 ^ 64 - 59)) 64)) (Ch : ChallengeSet M),
    (∀ c, M.norm (elN (ZMod (2 ^ 64 - 59)) 64 c) = univ.sup fun i => (c i).valMinAbs.natAbs) ∧
    (∀ c, M.opNorm (elN (ZMod (2 ^ 64 - 59)) 64 c) ≤ ∑ i, (c i).valMinAbs.natAbs) ∧
    (∀ x, x ∈ Ch.C ↔ ∃ c : Fin 64 → ℤ, (∀ i, -2 ≤ c i ∧ c i ≤ 2) ∧
      x = elN (ZMod (2 ^ 64 - 59)) 64 fun i => (c i : ZMod (2 ^ 64 - 59))) ∧
    Ch.T = 128 ∧ Ch.C.card = 5 ^ 64

theorem nega64StrongChallenges : Nega64StrongChallenges := by
  rw [Nega64StrongChallenges, ← v1Modulus_eq]
  refine ⟨negaNorm v1Modulus 64, nega64ChallengeSet, fun c => ?_, fun c => ?_,
    fun x => ?_, nega64ChallengeSet_T, card_nega64Challenges⟩
  · rw [elN_eq_cf_symm, negaNorm_norm, negaInfNorm_cf_symm]
    rfl
  · rw [elN_eq_cf_symm]
    have h := negaOpNorm_le ((Nega.cf (ZMod v1Modulus) 64).symm c)
    rwa [negaOneNorm_cf_symm] at h
  · rw [nega64ChallengeSet_C, elN_eq_cf_symm]
    exact mem_negaChallenges_iff_cf_symm

/-! ## DR-001 completeness over this ring -/

/-- The conclusion of `HFoldComplete` (`tests/Paper/Claims.lean`, DR-001 item 5) for one ring `R`,
norm model `M` and challenge set `Ch`, copied from that target with `R`, `M` and `Ch` fixed. -/
def HFoldCompleteAt (R : Type u) [CommRing R] (M : NormModel R) (Ch : ChallengeSet M) : Prop :=
  ∀ (κ m mRP n t k d γ B : ℕ) (A : Matrix (Fin κ) (Fin m) R)
    (f : Fin n → MvPolynomial (Fin mRP ⊕ Fin m) R),
    (∀ i, (f i).totalDegree ≤ d) →
    let pw : (Fin t → R) → ℕ → R := fun β i => ∏ l : Fin t, if i.testBit l then β l else 1
    let fh : Fin n → MvPolynomial (Option (Fin mRP ⊕ Fin m)) R := fun i =>
      ∑ l ∈ range (d + 1), X none ^ (d - l) * rename some (homogeneousComponent l (f i))
    ∀ (cms : Fin (k + 1) → Fin κ → R) (xs : Fin (k + 1) → Fin mRP → R) (u : R) (β : Fin t → R)
      (e : R) (ws : Fin (k + 1) → Fin m → R),
      (∀ j, A *ᵥ ws j = cms j) → (∀ c, M.norm (ws 0 c) ≤ γ) →
      ∑ i : Fin n, pw β i * eval (Option.elim' u (Sum.elim (xs 0) (ws 0))) (fh i) = e →
      (∀ j : Fin k, (∀ c, M.norm (ws j.succ c) ≤ B) ∧
        ∀ i, eval (Sum.elim (xs j.succ) (ws j.succ)) (f i) = 0) →
      ∀ δ : R,
        let F : Polynomial R := ∑ i : Fin n,
          (∏ l : Fin t, if (i : ℕ).testBit l then
            Polynomial.C (β l) + Polynomial.X * Polynomial.C (δ ^ 2 ^ (l : ℕ)) else 1) *
          Polynomial.C (eval (Option.elim' u (Sum.elim (xs 0) (ws 0))) (fh i))
        F.natDegree ≤ t ∧ F.eval 0 = e ∧
        ∀ α : R,
          let βs : Fin t → R := fun l => β l + α * δ ^ 2 ^ (l : ℕ)
          let G : MvPolynomial (Fin k) R :=
            aeval (Option.elim' (C u + ∑ j : Fin k, X j) fun v =>
                C (Sum.elim (xs 0) (ws 0) v) +
                  ∑ j : Fin k, X j * C (Sum.elim (xs j.succ) (ws j.succ) v))
              (∑ i : Fin n, C (pw βs i) * fh i) - C (F.eval α)
          G.totalDegree ≤ d ∧ G.coeff 0 = 0 ∧ (∀ j, G.coeff (Finsupp.single j d) = 0) ∧
          ∀ c : Fin k → R, (∀ j, c j ∈ Ch.C) →
            let w : Fin m → R := ws 0 + ∑ j, c j • ws j.succ
            let x : Fin mRP → R := xs 0 + ∑ j, c j • xs j.succ
            A *ᵥ w = cms 0 + ∑ j, c j • cms j.succ ∧ (∀ i, M.norm (w i) ≤ γ + k * Ch.T * B) ∧
              ∑ i : Fin n, pw βs i * eval (Option.elim' (u + ∑ j, c j) (Sum.elim x w)) (fh i) =
                e + ∑ i : Fin t, F.coeff ((i : ℕ) + 1) * α ^ ((i : ℕ) + 1) + eval c G

/-- DR-001 completeness over `F_q[X]/(X^64 + 1)`: the norm model and challenge set of
`Nega64StrongChallenges` satisfy the conclusion of `HFoldComplete` (`HFoldCompleteAt`),
whose output bound is then `γ + 128 k B`. -/
def Nega64HFoldComplete : Prop :=
  ∃ (M : NormModel (PolyN (ZMod (2 ^ 64 - 59)) 64)) (Ch : ChallengeSet M),
    (∀ c, M.norm (elN (ZMod (2 ^ 64 - 59)) 64 c) = univ.sup fun i => (c i).valMinAbs.natAbs) ∧
    (∀ x, x ∈ Ch.C ↔ ∃ c : Fin 64 → ℤ, (∀ i, -2 ≤ c i ∧ c i ≤ 2) ∧
      x = elN (ZMod (2 ^ 64 - 59)) 64 fun i => (c i : ZMod (2 ^ 64 - 59))) ∧
    Ch.T = 128 ∧ HFoldCompleteAt (PolyN (ZMod (2 ^ 64 - 59)) 64) M Ch

theorem nega64HFoldComplete : Nega64HFoldComplete := by
  obtain ⟨M, Ch, hn, -, hC, hT, -⟩ := nega64StrongChallenges
  exact ⟨M, Ch, hn, hC, hT, SlackFold.hfoldComplete.{0} _ M Ch⟩

/-! ## DR-003's constant-term identity for `X^D + 1` -/

/-- SuperNeo's Lemma 6 for `X^D + 1`: with `ĉ = ∑_{i<D} t_i X^i`, `t_0 = c_0` and `t_i = −c_{D−i}`
for `0 < i < D`, the constant coefficient of `ĉ · a mod (X^D + 1)` is `∑_{t<D} c_t a_t` for every
`a` of degree below `D`. -/
def NegaConstantTermIdentity : Prop :=
  ∀ (E : Type u) [Field E] (D : ℕ), 0 < D → ∀ (c : ℕ → E) (a : Polynomial E),
    a.natDegree < D →
      (((∑ i ∈ range D, Polynomial.C (if i = 0 then c 0 else -c (D - i)) * Polynomial.X ^ i) *
        a) %ₘ (Polynomial.X ^ D + 1)).coeff 0 = ∑ t ∈ range D, c t * a.coeff t

theorem negaConstantTermIdentity : NegaConstantTermIdentity.{u} := by
  intro E _ D hD c a ha
  have : NeZero D := ⟨by omega⟩
  exact ct_negaTwist_mul c ha

/-! ## DR-003's range proof over `ℤ_q[X]/(X^D + 1)`

As in `tests/V1/Corollary1.lean`, whose paths `NCPathT`, grid `ncGridT` and Definition 7's
`RPComplete` and `RPSound` these targets reuse. Given a proof `hmon` that `X^D + 1` is monic,
`AdjoinRoot.modByMonicHom hmon x` is the representative of `x` of degree below `D`. `E` is
a field over `ℤ_q` with basis `e_0, …, e_{ν−1}` (`bE`), and `bE.repr z a` is the `a`-th coordinate
of `z ∈ E`. A fresh witness `w ∈ R_q^{n'}` has positions `pos : {0,1}^{ℓ₁} ≃ Fin n'` and
coefficient slots `idx : {0,1}^{ℓ₀} ≃ Fin M` with `M ≥ D`: a representative has degree below
`D`, so slots `D, …, M − 1` hold `0` and Π_NC runs on a zero-padded witness (at `D = 64` the
coefficients fill `M = 64` slots, `ℓ₀ = 6`). A path `(α, γ, r')` has `α, r' ∈ E^{ℓ₀+ℓ₁}`, and `r'_lo, r'_hi` are the first `ℓ₀`
and last `ℓ₁` coordinates of `r'`. For a bit string `j` and a point `r`,
`eq(r, j) = ∏_s (r_s if j_s, else 1 − r_s)`.

The range proof is Π_NC on the coefficient vector `cf(w)` (DR-003 items 1–2). A prover sends the
sumcheck messages, then `ŷ_0, …, ŷ_{ν−1} ∈ R_q`. The verifier checks the sumcheck rounds for the
claim `0` with degree bound `2b`, lifts `ŷ = ∑_a e_a rep(ŷ_a) ∈ E[X]`, derives
`y' = ct(ĉ · ŷ)` with `ct(p) = (p mod (X^D + 1))_0` and `ĉ = ∑_{i<D} t_i X^i` for
`c_t = eq(r'_lo, idx⁻¹(t))`, where `t_0 = c_0` and `t_i = −c_{D−i}` for `0 < i < D`
(`NegaConstantTermIdentity`), and runs Π_NC's step 4. Its output is
`x_RP = ((coord_a(r'_hi,s))_{s,a}, ŷ_0, …, ŷ_{ν−1})`, and the rows over `R_q` are
`f_RP,a = ŷ_a − ∑_j E_{j,a}(r'_hi) w_{pos j}` (DR-003 item 3). One witness per run, so Π_NC's
batching in `γ` is trivial. -/

/-- DR-003 item 3, the split of each claim over `R_E = E[X]/(X^D + 1)` into `ν` rows over `R_q`.
Representatives have degree below `D`, and for `ŷ_0, …, ŷ_{ν−1}, w_j ∈ R_q` and a
point `r_hi`: `∑_a e_a rep(ŷ_a) = ∑_j eq(r_hi, j) rep(w_j)` in `E[X]` iff
`ŷ_a = ∑_j coord_a(eq(r_hi, j)) w_j` in `R_q` for every `a < ν`. -/
def NCRowSplit : Prop :=
  ∀ (q D : ℕ) [Fact q.Prime] [NeZero D]
    (hmon : (Polynomial.X ^ D + 1 : Polynomial (ZMod q)).Monic)
    (E : Type v) [Field E] [Algebra (ZMod q) E] (ν : ℕ) (bE : Module.Basis (Fin ν) (ZMod q) E)
    (ℓ₁ : ℕ) (r₁ : Fin ℓ₁ → E) (y : Fin ν → PolyN (ZMod q) D)
    (w : (Fin ℓ₁ → Bool) → PolyN (ZMod q) D),
    let lift : PolyN (ZMod q) D → Polynomial E := fun x =>
      (AdjoinRoot.modByMonicHom hmon x).map (algebraMap (ZMod q) E)
    let eqv : (Fin ℓ₁ → Bool) → E := fun j => ∏ s, if j s then r₁ s else 1 - r₁ s
    (∀ x, (AdjoinRoot.modByMonicHom hmon x).natDegree < D) ∧
      (∑ a, Polynomial.C (bE a) * lift (y a) = ∑ j, Polynomial.C (eqv j) * lift (w j) ↔
        ∀ a, y a = ∑ j, algebraMap (ZMod q) (PolyN (ZMod q) D) (bE.repr (eqv j) a) * w j)

theorem ncRowSplit : NCRowSplit.{v} := by
  intro q D _ _ hmon E _ _ ν bE ℓ₁ r₁ y w lift eqv
  have heq : ∀ j, eqv j = eqVal (cube j) r₁ := fun j => (eqVal_cube j r₁).symm
  refine ⟨(negaCoeffRep q D).natDegree_lt, ?_⟩
  simp only [heq]
  exact liftECoeff_eq_ringEval_iff (negaCoeffRep q D) bE

/-- A prover for DR-003's range proof over `ℤ_q[X]/(X^D + 1)`: the sumcheck messages
`g(α, γ)`, with round `i` a function of `r'_0, …, r'_{i−1}`, and then `ŷ_0, …, ŷ_{ν−1}` as a
function of `(α, γ, r')`. -/
abbrev NCProverNega (q D : ℕ) (E : Type v) [Field E] (ℓ ν : ℕ) : Type v :=
  ((Fin ℓ → E) → E → (i : Fin ℓ) → (Fin i → E) → Polynomial E) ×
    ((Fin ℓ → E) → E → (Fin ℓ → E) → Fin ν → PolyN (ZMod q) D)

/-- DR-003 item 3: the rows `f_RP,a(x_RP, w) = ŷ_a − ∑_j E_{j,a}(r'_hi) w_{pos j}` over `R_q`,
where `E_{j,a}` expands `coord_a(eq(r'_hi, j))` in the coordinates of `r'_hi`. -/
noncomputable def ncFRPNega (q D : ℕ) {E : Type v} [Field E] [Algebra (ZMod q) E] {ν : ℕ}
    (bE : Module.Basis (Fin ν) (ZMod q) E) (ℓ₁ : ℕ) {n' : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin n')
    (a : Fin ν) : MvPolynomial (Fin (ℓ₁ * ν + ν) ⊕ Fin n') (PolyN (ZMod q) D) :=
  X (Sum.inl (Fin.natAdd (ℓ₁ * ν) a)) - ∑ j : Fin ℓ₁ → Bool,
    (∑ β : Fin ℓ₁ → Fin ν,
      C (algebraMap (ZMod q) (PolyN (ZMod q) D) (bE.repr (∏ s, bE (β s)) a)) *
      ∏ s, (if j s then X (Sum.inl (Fin.castAdd ν (finProdFinEquiv (s, β s))))
        else C (algebraMap (ZMod q) (PolyN (ZMod q) D) (bE.repr 1 (β s))) -
          X (Sum.inl (Fin.castAdd ν (finProdFinEquiv (s, β s)))))) * X (Sum.inr (pos j))

/-- DR-003's verifier over `ℤ_q[X]/(X^D + 1)` accepts the prover `P` on the path
`ρ = (α, γ, r')`: the sumcheck round checks and Π_NC's step 4 with the derived `y' = ct(ĉ · ŷ)`. -/
noncomputable def ncAcceptsNega (q D : ℕ)
    (hmon : (Polynomial.X ^ D + 1 : Polynomial (ZMod q)).Monic)
    {E : Type v} [Field E] [Algebra (ZMod q) E] {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
    (ℓ₀ ℓ₁ b : ℕ) {M : ℕ} (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {κ : ℕ}
    (_t : Fin κ → PolyN (ZMod q) D) (P : NCProverNega q D E (ℓ₀ + ℓ₁) ν)
    (ρ : NCPathT E (ℓ₀ + ℓ₁)) : Prop :=
  let gs : Fin (ℓ₀ + ℓ₁) → Polynomial E := fun i => P.1 ρ.1 ρ.2.1 i (Fin.take i i.isLt.le ρ.2.2)
  let c : Fin (ℓ₀ + ℓ₁ + 1) → E := Fin.cons 0 fun i => (gs i).eval (ρ.2.2 i)
  let e : ℕ → E := fun t => if h : t < M then ∏ s, (if idx.symm ⟨t, h⟩ s
    then ρ.2.2 (Fin.castAdd ℓ₁ s) else 1 - ρ.2.2 (Fin.castAdd ℓ₁ s)) else 0
  let ch : Polynomial E := ∑ i ∈ range D, Polynomial.C (if i = 0 then e 0 else -e (D - i)) *
    Polynomial.X ^ i
  let yhat : Polynomial E := ∑ a, Polynomial.C (bE a) *
    (AdjoinRoot.modByMonicHom hmon (P.2 ρ.1 ρ.2.1 ρ.2.2 a)).map (algebraMap (ZMod q) E)
  let y : E := ((ch * yhat) %ₘ (Polynomial.X ^ D + 1)).coeff 0
  (∀ i, (gs i).natDegree ≤ 2 * b ∧ (gs i).eval 0 + (gs i).eval 1 = c i.castSucc) ∧
    c (Fin.last _) = (∏ j, (ρ.1 j * ρ.2.2 j + (1 - ρ.1 j) * (1 - ρ.2.2 j))) *
      ∏ a ∈ Ioo (-(b : ℤ)) b, (y - a)

/-- DR-003's output `x_RP = ((coord_a(r'_hi,s))_{s,a}, ŷ_0, …, ŷ_{ν−1})` on the path `ρ`. -/
noncomputable def ncXRPNega (q D : ℕ) {E : Type v} [Field E] [Algebra (ZMod q) E] {ν : ℕ}
    (bE : Module.Basis (Fin ν) (ZMod q) E) (ℓ₀ ℓ₁ : ℕ) {κ : ℕ}
    (_t : Fin κ → PolyN (ZMod q) D) (P : NCProverNega q D E (ℓ₀ + ℓ₁) ν)
    (ρ : NCPathT E (ℓ₀ + ℓ₁)) : Fin (ℓ₁ * ν + ν) → PolyN (ZMod q) D :=
  Fin.append (fun i => algebraMap (ZMod q) (PolyN (ZMod q) D)
    (bE.repr (ρ.2.2 (Fin.natAdd ℓ₀ (finProdFinEquiv.symm i).1)) (finProdFinEquiv.symm i).2))
    (P.2 ρ.1 ρ.2.1 ρ.2.2)

/-- Π_NC's sumcheck polynomial for one witness and `α`:
`Q(X) = eq(X, α) ∏_{a=−b+1}^{b−1} (w̃(X) − a)`, with `cf(w)_x = rep(w_{pos x_hi})_{idx x_lo}`,
`0` in the padded slots. -/
noncomputable def ncQNega (q D : ℕ)
    (hmon : (Polynomial.X ^ D + 1 : Polynomial (ZMod q)).Monic)
    {E : Type v} [Field E] [Algebra (ZMod q) E] (ℓ₀ ℓ₁ b : ℕ) {M : ℕ}
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {n' : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin n')
    (w : Fin n' → PolyN (ZMod q) D) (α : Fin (ℓ₀ + ℓ₁) → E) : MvPolynomial (Fin (ℓ₀ + ℓ₁)) E :=
  (∏ j, (C (α j) * X j + (1 - C (α j)) * (1 - X j))) * ∏ a ∈ Ioo (-(b : ℤ)) b,
    ((∑ x : Fin (ℓ₀ + ℓ₁) → Bool, C (algebraMap (ZMod q) E ((AdjoinRoot.modByMonicHom hmon
      (w (pos fun s => x (Fin.natAdd ℓ₀ s)))).coeff (idx fun t => x (Fin.castAdd ℓ₁ t)))) *
        ∏ j, (if x j then X j else 1 - X j)) - C (a : E))

/-- DR-003's honest prover on `w`: round `i`'s sumcheck message sums `Q` over the remaining
bits, and then `ŷ_a = ∑_j coord_a(eq(r'_hi, j)) w_{pos j}`. -/
noncomputable def ncHonestNega (q D : ℕ)
    (hmon : (Polynomial.X ^ D + 1 : Polynomial (ZMod q)).Monic)
    {E : Type v} [Field E] [Algebra (ZMod q) E] {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
    (ℓ₀ ℓ₁ b : ℕ) {M : ℕ} (idx : (Fin ℓ₀ → Bool) ≃ Fin M) {n' : ℕ}
    (pos : (Fin ℓ₁ → Bool) ≃ Fin n') {κ : ℕ} (_t : Fin κ → PolyN (ZMod q) D)
    (w : Fin n' → PolyN (ZMod q) D) : NCProverNega q D E (ℓ₀ + ℓ₁) ν :=
  (fun α _ i pre => ∑ x ∈ univ.filter (fun x : Fin (ℓ₀ + ℓ₁) → Bool => ∀ j, j ≤ i → x j = false),
      aeval (fun j => if h : j < i then Polynomial.C (pre ⟨j, h⟩) else if j = i then Polynomial.X
          else Polynomial.C (if x j then 1 else 0)) (ncQNega q D hmon ℓ₀ ℓ₁ b idx pos w α),
    fun _ _ r a => ∑ j : Fin ℓ₁ → Bool, algebraMap (ZMod q) (PolyN (ZMod q) D)
      (bE.repr (∏ s, if j s then r (Fin.natAdd ℓ₀ s) else 1 - r (Fin.natAdd ℓ₀ s)) a) * w (pos j))

theorem ncAcceptsNega_iff {q D : ℕ} [Fact q.Prime] [NeZero D]
    (hmon : (Polynomial.X ^ D + 1 : Polynomial (ZMod q)).Monic)
    {E : Type v} [Field E] [Algebra (ZMod q) E] {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
    {ℓ₀ ℓ₁ n' M b κ : ℕ} (S : Finset E) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin n') (cm : Fin κ → PolyN (ZMod q) D)
    (P : NCProverNega q D E (ℓ₀ + ℓ₁) ν) (ρ : NCPathT E (ℓ₀ + ℓ₁)) :
    ncAcceptsNega q D hmon bE ℓ₀ ℓ₁ b idx cm P ρ ↔
      (ncCoeffVerifier (κ := κ) (negaCoeffRep q D) bE (negaCtTwist E D) b S idx pos).accepts cm
        ⟨P.1, P.2⟩ ρ := by
  obtain ⟨α, γ, r⟩ := ρ
  have he : eqLo idx (fun t => r (Fin.castAdd ℓ₁ t)) = fun t => if h : t < M then
      ∏ s, (if idx.symm ⟨t, h⟩ s then r (Fin.castAdd ℓ₁ s) else 1 - r (Fin.castAdd ℓ₁ s))
      else 0 :=
    funext fun t => by simp only [eqLo, eqVal_cube]
  have hθ : ∀ y : Fin 1 → E, ncTheta b γ y = ∏ a ∈ Ioo (-(b : ℤ)) b, (y 0 - a) := fun y => by
    simp [ncTheta]
  show _ ↔ ncAccepts b α γ (((⟨P.1, P.2⟩ : NCCoeffProver (NegaQ q D) E (ℓ₀ + ℓ₁) ν).sc α γ).msgs r)
    r fun _ => negaCt D (negaTwist D (eqLo idx fun t => r (Fin.castAdd ℓ₁ t)) *
      liftECoeff (negaCoeffRep q D) bE (P.2 α γ r))
  rw [he, ncAccepts, hθ]
  exact Iff.rfl

/-- DR-003's range proof is a folding range proof (Definition 7) over
`ℤ_q[X]/(X^D + 1)`, with a zero-padded layout of `M ≥ D` slots. Let `q` be prime, `D ≥ 1`,
`1 ≤ b` and `2b < |S|`. Then some norm model has
1. `‖x‖ = max_t |rep(x)_t|` with centred coefficients and `‖c‖_op ≤ ∑_i |c_i|`;
2. `deg f_RP,a ≤ ℓ₁ + 1` (DR-003 item 4);
3. the range proof is complete for `Ξ_{f,n,b−1}` with the honest prover `ncHonestNega`;
4. it is sound for `Ξ_{f,n,b−1}` on the grid `S^{ℓ₀+ℓ₁} × S × S^{ℓ₀+ℓ₁}` from
   `Ξ^fold_{B_ext,ϱ}`, for every `B_ext` and `ϱ`, every key `A` and every `f`. -/
def NegaNCFoldingRangeProof : Prop :=
  ∀ (q D : ℕ) [Fact q.Prime] [NeZero D]
    (hmon : (Polynomial.X ^ D + 1 : Polynomial (ZMod q)).Monic)
    (E : Type v) [Field E] [Algebra (ZMod q) E] (ν : ℕ) (bE : Module.Basis (Fin ν) (ZMod q) E)
    (S : Finset E) (ℓ₀ ℓ₁ n' M b κ n Bext ϱ : ℕ) (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin n') (A : Matrix (Fin κ) (Fin n') (PolyN (ZMod q) D))
    (f : Fin n → MvPolynomial (Fin n') (PolyN (ZMod q) D)),
    D ≤ M → 1 ≤ b → 2 * b < S.card →
    ∃ N : NormModel (PolyN (ZMod q) D),
      (∀ x, N.norm x = univ.sup fun t : Fin D =>
        ((AdjoinRoot.modByMonicHom hmon x).coeff t).valMinAbs.natAbs) ∧
      (∀ c, N.opNorm (elN (ZMod q) D c) ≤ ∑ i, (c i).valMinAbs.natAbs) ∧
      (∀ a, (ncFRPNega q D bE ℓ₁ pos a).totalDegree ≤ ℓ₁ + 1) ∧
      RPComplete N A f (ncFRPNega q D bE ℓ₁ pos) (b - 1)
        (ncAcceptsNega q D hmon bE ℓ₀ ℓ₁ b idx) (ncXRPNega q D bE ℓ₀ ℓ₁)
        (ncHonestNega q D hmon bE ℓ₀ ℓ₁ b idx pos) ∧
      RPSound N A f (ncFRPNega q D bE ℓ₁ pos) (b - 1) Bext ϱ (ncGridT (ℓ₀ + ℓ₁) S)
        (ncAcceptsNega q D hmon bE ℓ₀ ℓ₁ b idx) (ncXRPNega q D bE ℓ₀ ℓ₁)

/-- `RPComplete` for the range proof over `ℤ_q[X]/(X^D + 1)` at `negaNorm`. -/
theorem ncRPNega_complete {q D : ℕ} [Fact q.Prime] [NeZero D]
    (hmon : (Polynomial.X ^ D + 1 : Polynomial (ZMod q)).Monic)
    {E : Type v} [Field E] [Algebra (ZMod q) E] {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
    (S : Finset E) {ℓ₀ ℓ₁ n' M b κ n : ℕ} (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin n') (A : Matrix (Fin κ) (Fin n') (PolyN (ZMod q) D))
    (f : Fin n → MvPolynomial (Fin n') (PolyN (ZMod q) D)) (hM : D ≤ M) (hb : 1 ≤ b) :
    RPComplete (negaNorm q D) A f (ncFRPNega q D bE ℓ₁ pos) (b - 1)
      (ncAcceptsNega q D hmon bE ℓ₀ ℓ₁ b idx) (ncXRPNega q D bE ℓ₀ ℓ₁)
      (ncHonestNega q D hmon bE ℓ₀ ℓ₁ b idx pos) := by
  have hD : 1 ≤ D := Nat.pos_of_ne_zero (NeZero.ne D)
  intro cm w hA hn hf ρ
  obtain ⟨α, γ, r⟩ := ρ
  have hmle : mle (E := E) (cfVec idx fun j => (negaCoeffRep q D).rep (w (pos j))) =
      ∑ x : Fin (ℓ₀ + ℓ₁) → Bool, C (algebraMap (ZMod q) E ((AdjoinRoot.modByMonicHom hmon
        (w (pos fun s => x (Fin.natAdd ℓ₀ s)))).coeff (idx fun t => x (Fin.castAdd ℓ₁ t)))) *
          ∏ j, (if x j then X j else 1 - X j) := by
    simp only [mle, eqPoly_cube]
    rfl
  have hQ : ncQ b α γ (fun _ : Fin 1 => cfVec idx fun j => (negaCoeffRep q D).rep (w (pos j))) =
      ncQNega q D hmon ℓ₀ ℓ₁ b idx pos w α := by
    rw [ncQ, ncPoly, Fin.sum_univ_one, hmle, Fin.val_zero, pow_zero, map_one, one_mul]
    rfl
  have hmsgs : ((⟨(ncHonestNega q D hmon bE ℓ₀ ℓ₁ b idx pos cm w).1,
      (ncHonestNega q D hmon bE ℓ₀ ℓ₁ b idx pos cm w).2⟩ :
        NCCoeffProver (NegaQ q D) E (ℓ₀ + ℓ₁) ν).sc α γ).msgs r =
      ((ncCoeffHonest (negaCoeffRep q D) bE b idx pos w).sc α γ).msgs r := funext fun i => by
    have hsc : (ncCoeffHonest (negaCoeffRep q D) bE b idx pos w).sc α γ =
        RoK.honest (ncQ b α γ fun _ : Fin 1 =>
          cfVec idx fun j => (negaCoeffRep q D).rep (w (pos j))) := rfl
    rw [hsc, RoK.honest_msgs_eq, hQ]
    show ∑ x ∈ univ.filter (fun x : Fin (ℓ₀ + ℓ₁) → Bool => ∀ j, j ≤ i → x j = false),
        aeval (fun j => if h : j < i then Polynomial.C (Fin.take i i.isLt.le r ⟨j, h⟩)
          else if j = i then Polynomial.X else Polynomial.C (if x j then 1 else 0))
          (ncQNega q D hmon ℓ₀ ℓ₁ b idx pos w α) = _
    refine sum_congr rfl fun x _ => ?_
    congr 1
  have hyhat : (ncHonestNega q D hmon bE ℓ₀ ℓ₁ b idx pos cm w).2 α γ r =
      (ncCoeffHonest (negaCoeffRep q D) bE b idx pos w).yhat α γ r := funext fun a => by
    simp only [ncHonestNega, ncCoeffHonest, eqVal_cube]
  have hx : ncXRPNega q D bE ℓ₀ ℓ₁ cm (ncHonestNega q D hmon bE ℓ₀ ℓ₁ b idx pos cm w) (α, γ, r) =
      ncX bE (fun s => r (Fin.natAdd ℓ₀ s))
        ((ncCoeffHonest (negaCoeffRep q D) bE b idx pos w).yhat α γ r) := by
    rw [← hyhat]
    rfl
  obtain ⟨hacc, h2, h3, h4, h5⟩ := ncCoeff_complete (κ := κ) (negaCoeffRep q D) bE
    (negaCtTwist E D) hD hM negaNorm_norm_le_iff hb S idx pos A f cm w
    ⟨hA, (negaNorm q D).vecNorm_le_iff.mpr hn, hf⟩ (α, γ, r)
  refine ⟨?_, h2, h3, (negaNorm q D).vecNorm_le_iff.mp h4, ?_⟩
  · rw [ncAcceptsNega_iff hmon bE S idx pos]
    show ncAccepts b α γ (((⟨(ncHonestNega q D hmon bE ℓ₀ ℓ₁ b idx pos cm w).1,
        (ncHonestNega q D hmon bE ℓ₀ ℓ₁ b idx pos cm w).2⟩ :
          NCCoeffProver (NegaQ q D) E (ℓ₀ + ℓ₁) ν).sc α γ).msgs r) r fun _ =>
            negaCt D (negaTwist D (eqLo idx fun t => r (Fin.castAdd ℓ₁ t)) *
              liftECoeff (negaCoeffRep q D) bE
                ((ncHonestNega q D hmon bE ℓ₀ ℓ₁ b idx pos cm w).2 α γ r))
    rw [hmsgs, hyhat]
    exact hacc
  · rw [hx]
    exact h5

/-- `RPSound` for the range proof over `ℤ_q[X]/(X^D + 1)` at `negaNorm`. -/
theorem ncRPNega_sound {q D : ℕ} [Fact q.Prime] [NeZero D]
    (hmon : (Polynomial.X ^ D + 1 : Polynomial (ZMod q)).Monic)
    {E : Type v} [Field E] [Algebra (ZMod q) E] {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E)
    (S : Finset E) {ℓ₀ ℓ₁ n' M b κ n : ℕ} (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin n') (A : Matrix (Fin κ) (Fin n') (PolyN (ZMod q) D))
    (f : Fin n → MvPolynomial (Fin n') (PolyN (ZMod q) D)) (hM : D ≤ M) (hb : 1 ≤ b)
    (hcard : 2 * b < S.card) (Bext ϱ : ℕ) :
    RPSound (negaNorm q D) A f (ncFRPNega q D bE ℓ₁ pos) (b - 1) Bext ϱ (ncGridT (ℓ₀ + ℓ₁) S)
      (ncAcceptsNega q D hmon bE ℓ₀ ℓ₁ b idx) (ncXRPNega q D bE ℓ₀ ℓ₁) := by
  have hD : 1 ≤ D := Nat.pos_of_ne_zero (NeZero.ne D)
  intro cm P wbar s h
  obtain ⟨hA, hn, hf⟩ := ncCoeff_sound (κ := κ) (negaCoeffRep q D) bE (negaCtTwist E D) hD hM
    negaNorm_norm_le_iff hb hcard idx pos A f Bext ϱ cm ⟨P.1, P.2⟩ wbar s fun ρ hρ => by
      obtain ⟨h1, h2, h3, h4, h5⟩ := h ρ hρ
      exact ⟨(ncAcceptsNega_iff hmon bE S idx pos cm P ρ).mp h1, h2, h3,
        (negaNorm q D).vecNorm_le_iff.mpr h4, h5⟩
  exact ⟨hA, (negaNorm q D).vecNorm_le_iff.mp hn, hf⟩

theorem negaNCFoldingRangeProof : NegaNCFoldingRangeProof.{v} := by
  intro q D _ _ hmon E _ _ ν bE S ℓ₀ ℓ₁ n' M b κ n Bext ϱ idx pos A f hM hb hcard
  refine ⟨negaNorm q D, fun x => ?_, fun c => ?_, totalDegree_ncFRP_le bE pos,
    ncRPNega_complete hmon bE S idx pos A f hM hb,
    ncRPNega_sound hmon bE S idx pos A f hM hb hcard Bext ϱ⟩
  · rw [negaNorm_norm_eq]
    rfl
  · rw [elN_eq_cf_symm]
    have h := negaOpNorm_le ((Nega.cf (ZMod q) D).symm c)
    rwa [negaOneNorm_cf_symm] at h

/-- One step over `q = 2^64 − 59` with DR-003's range proof over `F_q[X]/(X^64 + 1)` (64 slots,
`ℓ₀ = 6`), then DR-001's fold at degree `d ≥ ℓ₁ + 1` with the challenges `[−2, 2]^64`: Corollary 1's
completeness claim with fresh bound `b − 1`, and its special-soundness claim with tight fresh
witnesses of norm at most `b − 1` and the accumulator reconstructed with bound
`γ + 128 k (b − 1)`. Here `1 ≤ b`, `2b < |S_E|` for the range proof's challenges `S_E ⊆ E`, and
the fold's challenges come from `S ⊆ C`. -/
def StepNC : Prop :=
  ∀ (hmon : (Polynomial.X ^ 64 + 1 : Polynomial (ZMod (2 ^ 64 - 59))).Monic)
    (E : Type v) [Field E] [Algebra (ZMod (2 ^ 64 - 59)) E] (ν : ℕ)
    (bE : Module.Basis (Fin ν) (ZMod (2 ^ 64 - 59)) E) (SE : Finset E)
    (ℓ₁ n' b κ n t k d γ : ℕ) (idx : (Fin 6 → Bool) ≃ Fin 64) (pos : (Fin ℓ₁ → Bool) ≃ Fin n')
    (S : Finset (PolyN (ZMod (2 ^ 64 - 59)) 64))
    (A : Matrix (Fin κ) (Fin n') (PolyN (ZMod (2 ^ 64 - 59)) 64))
    (f : Fin n → MvPolynomial (Fin n') (PolyN (ZMod (2 ^ 64 - 59)) 64)),
    1 ≤ b → 2 * b < SE.card → ℓ₁ + 1 ≤ d →
    ∃ (N : NormModel (PolyN (ZMod (2 ^ 64 - 59)) 64)) (Ch : ChallengeSet N),
      (∀ x, N.norm x = univ.sup fun t : Fin 64 =>
        ((AdjoinRoot.modByMonicHom hmon x).coeff t).valMinAbs.natAbs) ∧
      (∀ x, x ∈ Ch.C ↔ ∃ c : Fin 64 → ℤ, (∀ i, -2 ≤ c i ∧ c i ≤ 2) ∧
        x = elN (ZMod (2 ^ 64 - 59)) 64 fun i => (c i : ZMod (2 ^ 64 - 59))) ∧
      Ch.T = 128 ∧
      StepCompleteFor N Ch t k d γ (b - 1) A f (ncFRPNega (2 ^ 64 - 59) 64 bE ℓ₁ pos)
        (ncAcceptsNega (2 ^ 64 - 59) 64 hmon bE 6 ℓ₁ b idx)
        (ncXRPNega (2 ^ 64 - 59) 64 bE 6 ℓ₁)
        (ncHonestNega (2 ^ 64 - 59) 64 hmon bE 6 ℓ₁ b idx pos) ∧
      StepSoundFor N Ch S t k d γ (b - 1) A f (ncFRPNega (2 ^ 64 - 59) 64 bE ℓ₁ pos)
        (ncGridT (6 + ℓ₁) SE) (ncAcceptsNega (2 ^ 64 - 59) 64 hmon bE 6 ℓ₁ b idx)
        (ncXRPNega (2 ^ 64 - 59) 64 bE 6 ℓ₁)

theorem stepNC : StepNC.{v} := by
  rw [StepNC, ← v1Modulus_eq]
  intro hmon E _ _ ν bE SE ℓ₁ n' b κ n t k d γ idx pos S A f hb hcard hd
  have hdeg : ∀ a, (ncFRPNega v1Modulus 64 bE ℓ₁ pos a).totalDegree ≤ d := fun a =>
    (totalDegree_ncFRP_le bE pos a).trans hd
  have hRPc := ncRPNega_complete hmon bE SE idx pos A f (by norm_num) hb
  have hRPs := ncRPNega_sound hmon bE SE idx pos A f (by norm_num) hb hcard (2 * γ) (2 * 128)
  refine ⟨negaNorm v1Modulus 64, nega64ChallengeSet, fun x => ?_, fun x => ?_,
    nega64ChallengeSet_T,
    stepComplete _ _ nega64ChallengeSet κ n' n _ ν t k d γ (b - 1) A f _ _ _ _ _ _ hRPc hdeg,
    stepSound _ _ nega64ChallengeSet S κ n' n _ ν t k d γ (b - 1) (2 * γ) (2 * 128) A f _ _ _
      _ _ _ hRPs hdeg le_rfl le_rfl⟩
  · rw [negaNorm_norm_eq]
    rfl
  · rw [nega64ChallengeSet_C, elN_eq_cf_symm]
    exact mem_negaChallenges_iff_cf_symm

/-! ## Axiom audit: targets, helpers, and every library theorem of the ring -/

#audit_axioms ProtogaLattice.Tests.Nega64.elN_eq_cf_symm
#audit_axioms ProtogaLattice.Tests.Nega64.negaRing
#audit_axioms ProtogaLattice.Tests.Nega64.negaExpansion
#audit_axioms ProtogaLattice.Tests.Nega64.negaNormLaws
#audit_axioms ProtogaLattice.Tests.Nega64.negaSignedDigits
#audit_axioms ProtogaLattice.Tests.Nega64.v1Prime
#audit_axioms ProtogaLattice.Tests.Nega64.v1Nega_elN_isUnit
#audit_axioms ProtogaLattice.Tests.Nega64.nega64Units
#audit_axioms ProtogaLattice.Tests.Nega64.akitaRingUnits
#audit_axioms ProtogaLattice.Tests.Nega64.nega64StrongChallenges
#audit_axioms ProtogaLattice.Tests.Nega64.nega64HFoldComplete
#audit_axioms ProtogaLattice.Tests.Nega64.negaConstantTermIdentity
#audit_axioms ProtogaLattice.Tests.Nega64.ncRowSplit
#audit_axioms ProtogaLattice.Tests.Nega64.ncAcceptsNega_iff
#audit_axioms ProtogaLattice.Tests.Nega64.ncRPNega_complete
#audit_axioms ProtogaLattice.Tests.Nega64.ncRPNega_sound
#audit_axioms ProtogaLattice.Tests.Nega64.negaNCFoldingRangeProof
#audit_axioms ProtogaLattice.Tests.Nega64.stepNC
-- Foundations.Ring.Nega.Ring
#audit_axioms ProtogaLattice.Math.Nega.monic
#audit_axioms ProtogaLattice.Math.Nega.natDegree_eq
#audit_axioms ProtogaLattice.Math.Nega.θ_pow_self
#audit_axioms ProtogaLattice.Math.Nega.basis_apply
#audit_axioms ProtogaLattice.Math.Nega.cf_eq_repr
#audit_axioms ProtogaLattice.Math.Nega.cf_symm_apply
#audit_axioms ProtogaLattice.Math.Nega.cf_apply
#audit_axioms ProtogaLattice.Math.Nega.cf_θ_pow
#audit_axioms ProtogaLattice.Math.Nega.cf_one
#audit_axioms ProtogaLattice.Math.Nega.cf_θ_pow_of_lt
#audit_axioms ProtogaLattice.Math.Nega.cf_θ_pow_add
#audit_axioms ProtogaLattice.Math.Nega.cf_mul_eq_sum_negaSign
#audit_axioms ProtogaLattice.Math.Nega.natDegree_modByMonicHom_lt
#audit_axioms ProtogaLattice.Math.sum_natAbs_negaSign_left
-- Foundations.Ring.Nega.Norm
#audit_axioms ProtogaLattice.Math.negaNorm_norm
#audit_axioms ProtogaLattice.Math.negaNorm_opNorm
#audit_axioms ProtogaLattice.Math.negaInfNorm_le_iff
#audit_axioms ProtogaLattice.Math.cabs_le_negaInfNorm
#audit_axioms ProtogaLattice.Math.negaInfNorm_eq_zero
#audit_axioms ProtogaLattice.Math.negaInfNorm_cf_symm
#audit_axioms ProtogaLattice.Math.negaOneNorm_cf_symm
#audit_axioms ProtogaLattice.Math.negaCabs_cf_mul_le
#audit_axioms ProtogaLattice.Math.negaCabs_cf_θ_pow_le
#audit_axioms ProtogaLattice.Math.negaBasisRow_le_sum
#audit_axioms ProtogaLattice.Math.negaOpNorm_le
#audit_axioms ProtogaLattice.Math.negaInfNorm_mul_le
#audit_axioms ProtogaLattice.Math.negaOfIntCoeffs_eq_cf_symm
#audit_axioms ProtogaLattice.Math.cf_negaOfIntCoeffs
#audit_axioms ProtogaLattice.Math.negaOfIntCoeffs_sub
#audit_axioms ProtogaLattice.Math.negaInfNorm_ofIntCoeffs_le
#audit_axioms ProtogaLattice.Math.negaOneNorm_ofIntCoeffs_le
-- Foundations.Ring.Nega.Units
#audit_axioms ProtogaLattice.Math.cyclotomic_two_pow_eq
#audit_axioms ProtogaLattice.Math.pow_two_pow_of_mod_eight
#audit_axioms ProtogaLattice.Math.orderOf_two_pow_of_mod_eight
#audit_axioms ProtogaLattice.Math.X_pow_add_one_eq_mul
#audit_axioms ProtogaLattice.Math.add_mul_eq_zero_of_dvd
#audit_axioms ProtogaLattice.Math.irreducible_X_pow_sub_C
#audit_axioms ProtogaLattice.Math.exists_sq_eq_neg_one
#audit_axioms ProtogaLattice.Math.Nega.exists_dvd_of_not_isUnit
#audit_axioms ProtogaLattice.Math.eq_zero_of_add_mul_eq_zero
#audit_axioms ProtogaLattice.Math.negaIsUnit_of_infNorm_le
-- Foundations.Ring.Nega.Challenges
#audit_axioms ProtogaLattice.Math.mem_negaChallengeCoeffs
#audit_axioms ProtogaLattice.Math.natAbs_le_of_mem_negaChallengeCoeffs
#audit_axioms ProtogaLattice.Math.natAbs_sub_le_of_mem_negaChallengeCoeffs
#audit_axioms ProtogaLattice.Math.mem_negaChallenges
#audit_axioms ProtogaLattice.Math.mem_negaChallenges_iff_cf_symm
#audit_axioms ProtogaLattice.Math.mem_negaChallenges_iff
#audit_axioms ProtogaLattice.Math.negaOpNorm_le_of_mem
#audit_axioms ProtogaLattice.Math.negaInfNorm_sub_le_of_mem
#audit_axioms ProtogaLattice.Math.card_negaChallenges
#audit_axioms ProtogaLattice.Math.negaOfIntCoeffs_mod_mem
-- Foundations.Ring.Nega.Twist
#audit_axioms ProtogaLattice.Math.negaSign_zero
#audit_axioms ProtogaLattice.Math.sum_negaTwistCoeff_mul_negaSign
#audit_axioms ProtogaLattice.Math.coeff_negaTwist
#audit_axioms ProtogaLattice.Math.natDegree_negaTwist_lt
#audit_axioms ProtogaLattice.Math.Nega.cf_mk_of_natDegree_lt
#audit_axioms ProtogaLattice.Math.negaCt_eq_cf
#audit_axioms ProtogaLattice.Math.ct_negaTwist_mul
#audit_axioms ProtogaLattice.Math.cf_negaTwR_mul
-- Proofs.Folding.Range.Nega
#audit_axioms ProtogaLattice.Protocols.negaCoeffRep_coeff
#audit_axioms ProtogaLattice.Protocols.negaNorm_norm_le_iff
#audit_axioms ProtogaLattice.Protocols.negaNorm_norm_eq
-- Spec.Parameters.Modulus
#audit_axioms ProtogaLattice.Params.mem_of_prime_dvd_prod
#audit_axioms ProtogaLattice.Params.prime_of_lucas
#audit_axioms ProtogaLattice.Params.v1Modulus_eq
#audit_axioms ProtogaLattice.Params.prime_5594472617641
#audit_axioms ProtogaLattice.Params.v1_prime
#audit_axioms ProtogaLattice.Params.v1Modulus_mod_eight
#audit_axioms ProtogaLattice.Params.v1Modulus_mod_four
#audit_axioms ProtogaLattice.Params.v1_two_not_isSquare
#audit_axioms ProtogaLattice.Params.v1_coprime_seven
#audit_axioms ProtogaLattice.Params.v1_pow_inv_pow_seven
#audit_axioms ProtogaLattice.Params.v1_pow_seven_bijective
-- Spec.Parameters.Ring
#audit_axioms ProtogaLattice.Params.orderOf_v1Modulus
#audit_axioms ProtogaLattice.Params.v1Nega_isUnit_of_infNorm_le
#audit_axioms ProtogaLattice.Params.v1Nega_isUnit
#audit_axioms ProtogaLattice.Params.nega64_isUnit
#audit_axioms ProtogaLattice.Params.nega64ChallengeSet_T
#audit_axioms ProtogaLattice.Params.nega64ChallengeSet_C
#audit_axioms ProtogaLattice.Params.card_nega64Challenges

-- Foundations.Norms.BasisNorm
#audit_axioms ProtogaLattice.Math.valMinAbs_intCast_of_mem_Icc
#audit_axioms ProtogaLattice.Math.cabs_zero
#audit_axioms ProtogaLattice.Math.cabs_eq_zero
#audit_axioms ProtogaLattice.Math.cabs_neg
#audit_axioms ProtogaLattice.Math.cabs_add_le
#audit_axioms ProtogaLattice.Math.cabs_le_natAbs
#audit_axioms ProtogaLattice.Math.cabs_intCast_le
#audit_axioms ProtogaLattice.Math.cabs_one_le
#audit_axioms ProtogaLattice.Math.cabs_mul_le
#audit_axioms ProtogaLattice.Math.cabs_sum_le
#audit_axioms ProtogaLattice.Math.cabs_le_basisInfNorm
#audit_axioms ProtogaLattice.Math.basisInfNorm_le_iff
#audit_axioms ProtogaLattice.Math.basisRow_le_basisOpNorm
#audit_axioms ProtogaLattice.Math.repr_mul_eq_sum
#audit_axioms ProtogaLattice.Math.cabs_repr_mul_le
#audit_axioms ProtogaLattice.Math.basisInfNorm_mul_le
#audit_axioms ProtogaLattice.Math.basisInfNorm_add_le
#audit_axioms ProtogaLattice.Math.basisInfNorm_neg
#audit_axioms ProtogaLattice.Math.basisInfNorm_zero
#audit_axioms ProtogaLattice.Math.basisInfNorm_eq_zero
#audit_axioms ProtogaLattice.Math.basisRow_add_le
#audit_axioms ProtogaLattice.Math.basisOpNorm_add_le
#audit_axioms ProtogaLattice.Math.basisOpNorm_neg
#audit_axioms ProtogaLattice.Math.basisOpNorm_one_le
#audit_axioms ProtogaLattice.Math.basisOpNorm_mul_le
#audit_axioms ProtogaLattice.Math.basisNorm_norm
#audit_axioms ProtogaLattice.Math.basisNorm_opNorm
-- Math.Digits and Foundations.Norms.BasisDigits
#audit_axioms Nat.exists_digits
#audit_axioms Int.exists_signedDigits
#audit_axioms Int.abs_sum_signedDigits_le
#audit_axioms Int.mul_sum_range_succ_pow
#audit_axioms Int.exists_balancedDigits
#audit_axioms Int.abs_sum_balancedDigits_le
#audit_axioms ProtogaLattice.Math.repr_natCast_pow_mul
#audit_axioms ProtogaLattice.Math.repr_ofIntCoords
#audit_axioms ProtogaLattice.Math.basisInfNorm_ofIntCoords_le
#audit_axioms ProtogaLattice.Math.exists_digits_basis
#audit_axioms ProtogaLattice.Math.exists_signedDigits_basis
#audit_axioms ProtogaLattice.Math.exists_balancedDigits_basis
#audit_axioms ProtogaLattice.Math.exists_vec_signedDigits_basis
#audit_axioms ProtogaLattice.Math.exists_vec_balancedDigits_basis

end ProtogaLattice.Tests.Nega64

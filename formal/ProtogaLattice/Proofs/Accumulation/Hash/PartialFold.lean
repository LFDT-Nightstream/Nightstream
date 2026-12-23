import ProtogaLattice.Spec.Accumulation.Hash.PartialFold
import ProtogaLattice.Proofs.Accumulation.Hash.FirstRound

/-!
# Partial folds: one challenge at a time

Paper: ePrint 2025/753, proof of Lemma 6.6 and Claim 6.8. The agreement hypothesis
(`Code.MutualCorrelatedAgreement` at `Code.pairGen`) speaks of two words and one challenge. These
lemmas put each fold of the first sum-check in that shape.

Folding the first coordinate:

* `eqVal_cons`, `mlFold_cons`: `∑_i eq((c, γ), i) v_i` is the fold by `γ` of `foldHead c v`.
  `mlFold_zero`: a family on `{0,1}^0` folds to its one member. Together they say that folding
  one coordinate at a time, `λ` times, gives `mlFold γ v`, which is `∑_i eq(γ, i) v_i` by
  definition (`mlFold_apply` for one symbol).
* `foldHead_apply_pairGen`: a symbol of `foldHead c v i` is the combination `Code.pairGen c` of
  the pair `headPair v i`, the sum that `Code.AgreementFails` reads.
* `foldHead_mem`, `encode_foldHead`: a fold of codewords is a codeword, and a fold of encodings is
  the encoding of the fold.
* `levelSummand_cons`, `headRound_levelSummand`: binding the first coordinate of the first
  summand to `c` gives `eq(τ₀, c)` times the summand of the five folded families, and so the first
  round's true function at `c` is `eq(τ₀, c)` times the sum of that summand over the cube (the
  proof's `∑_i Smd_{j−1}[v, (γ_j, i)] = Sum_j[fold v]`). `levelSummand_zero`: with no coordinate
  left the summand is `Ĝ` of the five folded values.

Folding with a prefix of the challenges:

* `eqVal_update`, `mlFold_update`: `eq` and a fold are affine in each coordinate of the point.
* `prefixFold_nil`, `prefixFold_full`: with no challenge the family is itself, and with all of
  them every member is `mlFold γ v = ∑_i eq(γ, i) v_i`.
* `prefixFold_append`, `prefixFold_append_pairGen`: one more challenge `c` combines the two folds
  with the shorter prefix as `(1 − c) a + c b`, the combination `Code.pairGen c` of `prefixPair`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset ProtogaLattice.RoK ProtogaLattice.RoK.Code

variable {F K : Type*} [Field F] [Field K] [Algebra F K] {m κ k ν lam : ℕ}

section Head

theorem eqVal_cons (a c : K) (x γ : Fin lam → K) :
    eqVal (Fin.cons a x : Fin (lam + 1) → K) (Fin.cons c γ) =
      (a * c + (1 - a) * (1 - c)) * eqVal x γ := by
  simp only [eqVal, Fin.prod_univ_succ, Fin.cons_zero, Fin.cons_succ]

/-- Folding by `(c, γ)` is folding the first coordinate by `c` and the others by `γ`. -/
theorem mlFold_cons {V : Type*} [AddCommMonoid V] [Module K V] (c : K) (γ : Fin lam → K)
    (v : (Fin (lam + 1) → Bool) → V) :
    mlFold (Fin.cons c γ : Fin (lam + 1) → K) v = mlFold γ (foldHead c v) := by
  simp only [mlFold, foldHead]
  rw [← (Fin.consEquiv fun _ => Bool).sum_comp, Fintype.sum_prod_type, Fintype.sum_bool,
    ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [show (Fin.consEquiv fun _ => Bool) (true, i) = Fin.cons true i from rfl,
    show (Fin.consEquiv fun _ => Bool) (false, i) = Fin.cons false i from rfl, cube_cons,
    cube_cons, eqVal_cons, eqVal_cons, smul_add, smul_smul, smul_smul, add_comm]
  congr 2 <;> simp <;> ring

/-- A family on `{0,1}^0` folds to its one member. -/
theorem mlFold_zero {V : Type*} [AddCommMonoid V] [Module K V] (γ : Fin 0 → K)
    (v : (Fin 0 → Bool) → V) (i : Fin 0 → Bool) : mlFold γ v = v i := by
  rw [mlFold, Fintype.sum_eq_single i fun j hj => absurd (Subsingleton.elim j i) hj]
  simp [eqVal]

/-- A symbol of the fold of the first coordinate is the combination `pairGen c` of the pair
`headPair v i`, the sum in `Code.AgreementFails`. -/
theorem foldHead_apply_pairGen {ι : Type*} (c : K) (v : (Fin (lam + 1) → Bool) → ι → K)
    (i : Fin lam → Bool) (x : ι) :
    foldHead c v i x = ∑ b, pairGen c b * headPair v i b x := by
  simp [foldHead, headPair, pairGen, Fin.sum_univ_two]

/-- A fold of members of a submodule is in it: a fold of codewords is a codeword. -/
theorem foldHead_mem {V : Type*} [AddCommGroup V] [Module K V] (C : Submodule K V) (c : K)
    {v : (Fin (lam + 1) → Bool) → V} (hv : ∀ i, v i ∈ C) (i : Fin lam → Bool) :
    foldHead c v i ∈ C :=
  C.add_mem (C.smul_mem _ (hv _)) (C.smul_mem _ (hv _))

theorem encode_foldHead (C : LinearCode K k ν) (c : K) (w : (Fin (lam + 1) → Bool) → Fin k → K)
    (i : Fin lam → Bool) :
    C.encode (foldHead c w i) = foldHead c (fun i => C.encode (w i)) i := by
  simp only [foldHead, map_add, map_smul]

variable (S : EquationSystem F m κ k) (ω : K)

/-- Binding the first coordinate of the first summand to `c` gives `eq(τ₀, c)` times the summand
of the folded families. -/
theorem levelSummand_cons (f : (Fin (lam + 1) → Bool) → (Fin ν → Bool) → K)
    (w : (Fin (lam + 1) → Bool) → Fin k → K) (A : (Fin (lam + 1) → Bool) → Fin ν → K)
    (Bτ : (Fin (lam + 1) → Bool) → Fin m → K) (Bx : (Fin (lam + 1) → Bool) → Fin κ → K)
    (t c : K) (τ I : Fin lam → K) :
    levelSummand S ω f w A Bτ Bx (Fin.cons t τ) (Fin.cons c I) =
      (t * c + (1 - t) * (1 - c)) *
        levelSummand S ω (foldHead c f) (foldHead c w) (foldHead c A) (foldHead c Bτ)
          (foldHead c Bx) τ I := by
  simp only [levelSummand, mlFold_cons, eqVal_cons, mul_assoc]

/-- The first round's true function at `c` is `eq(τ₀, c)` times the sum over the cube of the
summand of the folded families (ePrint 2025/753, proof of Lemma 6.6:
`∑_i Smd_{j−1}[v, (γ_j, i)] = Sum_j[fold v]`). -/
theorem headRound_levelSummand (f : (Fin (lam + 1) → Bool) → (Fin ν → Bool) → K)
    (w : (Fin (lam + 1) → Bool) → Fin k → K) (A : (Fin (lam + 1) → Bool) → Fin ν → K)
    (Bτ : (Fin (lam + 1) → Bool) → Fin m → K) (Bx : (Fin (lam + 1) → Bool) → Fin κ → K)
    (t c : K) (τ : Fin lam → K) :
    headRound (levelSummand S ω f w A Bτ Bx (Fin.cons t τ)) c =
      (t * c + (1 - t) * (1 - c)) *
        ∑ i, levelSummand S ω (foldHead c f) (foldHead c w) (foldHead c A) (foldHead c Bτ)
          (foldHead c Bx) τ (cube i) := by
  simp only [headRound, levelSummand_cons, mul_sum]

/-- With no coordinate left the first summand is `Ĝ` of the five families' one member. -/
theorem levelSummand_zero (f : (Fin 0 → Bool) → (Fin ν → Bool) → K)
    (w : (Fin 0 → Bool) → Fin k → K) (A : (Fin 0 → Bool) → Fin ν → K)
    (Bτ : (Fin 0 → Bool) → Fin m → K) (Bx : (Fin 0 → Bool) → Fin κ → K) (τ I : Fin 0 → K)
    (i : Fin 0 → Bool) :
    levelSummand S ω f w A Bτ Bx τ I = gVal S ω (f i) (w i) (A i) (Bτ i) (Bx i) := by
  simp only [levelSummand, mlFold_zero _ _ i, eqVal, univ_eq_empty, prod_empty, one_mul]

end Head

section Prefix

/-- `eq(a, I)` is affine in each coordinate of `I`. -/
theorem eqVal_update (a I : Fin lam → K) (j : Fin lam) (c : K) :
    eqVal a (Function.update I j c) =
      (1 - c) * eqVal a (Function.update I j 0) + c * eqVal a (Function.update I j 1) := by
  have h : ∀ c : K, eqVal a (Function.update I j c) =
      (a j * c + (1 - a j) * (1 - c)) * ∏ x ∈ univ \ {j}, (a x * I x + (1 - a x) * (1 - I x)) := by
    intro c
    rw [eqVal, ← prod_update_of_mem (mem_univ j)]
    refine prod_congr rfl fun x _ => ?_
    by_cases hx : x = j
    · subst hx
      simp only [Function.update_self]
    · simp only [Function.update_of_ne hx]
  rw [h c, h 0, h 1]
  ring

/-- A fold is affine in each coordinate of its point. -/
theorem mlFold_update {V : Type*} [AddCommGroup V] [Module K V] (I : Fin lam → K) (j : Fin lam)
    (c : K) (v : (Fin lam → Bool) → V) :
    mlFold (Function.update I j c) v =
      (1 - c) • mlFold (Function.update I j 0) v + c • mlFold (Function.update I j 1) v := by
  simp only [mlFold, smul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  rw [eqVal_update, add_smul, mul_smul, mul_smul]

variable {V : Type*} [AddCommGroup V] [Module K V]

theorem mixPoint_nil (b : Fin lam → Bool) : mixPoint ([] : List K) b = cube b := by
  funext i
  simp [mixPoint]

theorem mixPoint_of_le {pre : List K} (h : lam ≤ pre.length) (b : Fin lam → Bool) :
    mixPoint pre b = listPoint pre := by
  funext i
  have hi : (i : ℕ) < pre.length := i.isLt.trans_le h
  simp [mixPoint, listPoint, hi]

theorem mixPoint_append (pre : List K) (c : K) (j : Fin lam) (hj : (j : ℕ) = pre.length)
    (b : Fin lam → Bool) (t : Bool) :
    mixPoint pre (Function.update b j t) =
      Function.update (mixPoint (pre ++ [c]) b) j (if t then 1 else 0) := by
  funext i
  by_cases hi : i = j
  · subst hi
    simp [mixPoint, hj, cube]
  · have hne : (i : ℕ) ≠ pre.length := fun he => hi (Fin.ext (he.trans hj.symm))
    rw [Function.update_of_ne hi]
    simp only [mixPoint, List.length_append, List.length_singleton]
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · simp [hlt, Nat.lt_succ_of_lt hlt, List.getElem_append_left]
    · have h1 : ¬ (i : ℕ) < pre.length := by omega
      have h2 : ¬ (i : ℕ) < pre.length + 1 := by omega
      simp [h1, h2, cube, Function.update_of_ne hi]

/-- With no challenge the folded family is the family. -/
theorem prefixFold_nil (v : (Fin lam → Bool) → V) (b : Fin lam → Bool) :
    prefixFold ([] : List K) v b = v b := by
  rw [prefixFold, mixPoint_nil, mlFold_cube]

/-- With all `λ` challenges every member of the folded family is the full fold
`∑_i eq(γ, i) v_i`. -/
theorem prefixFold_full {pre : List K} (h : lam ≤ pre.length) (v : (Fin lam → Bool) → V)
    (b : Fin lam → Bool) : prefixFold pre v b = mlFold (listPoint pre) v := by
  rw [prefixFold, mixPoint_of_le h]

/-- One more challenge `c` combines two folds with the shorter prefix as `(1 − c) a + c b`
(ePrint 2025/753, proof of Lemma 6.6: `f_{j,i} = ∑_b eq(γ_j, b) f_{j−1,(b,i)}`). -/
theorem prefixFold_append (pre : List K) (c : K) (j : Fin lam) (hj : (j : ℕ) = pre.length)
    (v : (Fin lam → Bool) → V) (b : Fin lam → Bool) :
    prefixFold (pre ++ [c]) v b =
      (1 - c) • prefixFold pre v (Function.update b j false) +
        c • prefixFold pre v (Function.update b j true) := by
  have hc : mixPoint (pre ++ [c]) b = Function.update (mixPoint (pre ++ [c]) b) j c := by
    symm
    rw [Function.update_eq_self_iff]
    simp [mixPoint, hj]
  simp only [prefixFold, mixPoint_append pre c j hj]
  rw [hc, mlFold_update]
  simp

/-- A symbol of the fold with one more challenge is the combination `pairGen c` of the pair
`prefixPair pre v j b`, the sum in `Code.AgreementFails`. -/
theorem prefixFold_append_pairGen {ι : Type*} (pre : List K) (c : K) (j : Fin lam)
    (hj : (j : ℕ) = pre.length) (v : (Fin lam → Bool) → ι → K) (b : Fin lam → Bool) (x : ι) :
    prefixFold (pre ++ [c]) v b x = ∑ t, pairGen c t * prefixPair pre v j b t x := by
  rw [prefixFold_append pre c j hj]
  simp [prefixPair, pairGen, Fin.sum_univ_two]

end Prefix

end ProtogaLattice.Protocols.HashAccumulation

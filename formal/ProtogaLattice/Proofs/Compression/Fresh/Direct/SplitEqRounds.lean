import ProtogaLattice.Proofs.Compression.Lib.Combination
import ProtogaLattice.Foundations.Sumcheck.Computation.SumCheckTab

/-!
# A sum with two half tables has rounds of one degree more than its combination

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 9. A bundled
sum is `∑_i eq(τ, i) · comb(rows at i)` on `m + m'` variables. With `τ` committed, `eq(τ, ·)`
is the product of a table `A` of the low `m` bits of the row and a table `B` of the high `m'`
bits. The combination with both factors has total degree two more than `comb`'s. But in each
round one of the two factors does not depend on the round's variable, so the round polynomial
has degree one more than `comb`'s: the degree of the sum-check does not grow.

* `splitComb`, `splitTables`: the combination and the tables with the two factors.
* `splitTruth_nil`, `splitTruth_final`: the sum at its start and at its end.
* `lineAt_flat`, `fold_high_flat`, `fold_low_flat`: a table of the high bits has a constant
  line before round `m`, and a table of the low bits from round `m` on.
* `splitEq_rounds`: **the rounds are true with degree `d + 1`.**
* `binEquiv_split`: a row of `m + m'` bits has the low `m` as its remainder and the high `m'`
  as its quotient by `2^m`.
-/

namespace ProtogaLattice.Compression.Lib

open Polynomial

variable {K : Type} [Field K] {σ : Type}

/-- **A combination with two leading factors.** -/
noncomputable def splitComb (comb : MvPolynomial σ K) : MvPolynomial (Option (Option σ)) K :=
  MvPolynomial.X none * MvPolynomial.X (some none) *
    MvPolynomial.rename (fun j => some (some j)) comb

/-- **The tables of a combination with two leading factors.** -/
def splitTables (A B : ℕ → K) (tables : σ → ℕ → K) : Option (Option σ) → ℕ → K
  | none => A
  | some none => B
  | some (some j) => tables j

theorem eval_splitComb (comb : MvPolynomial σ K) (v : Option (Option σ) → K) :
    MvPolynomial.eval v (splitComb comb) =
      v none * v (some none) * MvPolynomial.eval (fun j => v (some (some j))) comb := by
  unfold splitComb
  rw [map_mul, map_mul, MvPolynomial.eval_X, MvPolynomial.eval_X, MvPolynomial.eval_rename]
  rfl

theorem aeval_splitComb (comb : MvPolynomial σ K) (v : Option (Option σ) → K[X]) :
    MvPolynomial.aeval v (splitComb comb) =
      v none * v (some none) * MvPolynomial.aeval (fun j => v (some (some j))) comb := by
  unfold splitComb
  rw [map_mul, map_mul, MvPolynomial.aeval_X, MvPolynomial.aeval_X, MvPolynomial.aeval_rename]
  rfl

theorem splitComb_degree (comb : MvPolynomial σ K) :
    (splitComb comb).totalDegree ≤ comb.totalDegree + 2 := by
  unfold splitComb
  refine (MvPolynomial.totalDegree_mul _ _).trans ?_
  have factors := MvPolynomial.totalDegree_mul (MvPolynomial.X (R := K) (none : Option (Option σ)))
    (MvPolynomial.X (some none))
  rw [MvPolynomial.totalDegree_X, MvPolynomial.totalDegree_X] at factors
  have renamed := MvPolynomial.totalDegree_rename_le (fun j : σ => some (some j)) comb
  omega

/-- **The sum at its start**: the two factors times the combination, over the rows. -/
theorem splitTruth_nil (n : ℕ) (A B : ℕ → K) (tables : σ → ℕ → K) (comb : MvPolynomial σ K) :
    combTruth n (splitTables A B tables) (splitComb comb) [] =
      cubeSum n fun i => A i * B i * MvPolynomial.eval (fun j => tables j i) comb := by
  rw [combTruth_nil]
  congr 1
  funext i
  exact eval_splitComb comb _

/-- **The sum at its end**: the two factors' extensions times the combination of the
tables' extensions. -/
theorem splitTruth_final (A B : ℕ → K) (tables : σ → ℕ → K) (comb : MvPolynomial σ K)
    (point : List K) :
    combTruth point.length (splitTables A B tables) (splitComb comb) point =
      mle point A * mle point B * MvPolynomial.eval (fun j => mle point (tables j)) comb := by
  rw [combTruth_final]
  exact eval_splitComb comb _

/-- **A table whose two halves agree has a constant line.** -/
theorem lineAt_flat (t : ℕ → K) (i : ℕ) (flat : t (2 * i) = t (2 * i + 1)) :
    (lineAt t i).natDegree = 0 := by
  have constant : lineAt t i = C (t (2 * i)) := by
    unfold lineAt
    rw [← flat]
    ring
  rw [constant]
  exact natDegree_C _

/-- **A table of the high bits has agreeing halves before round `m`.** -/
theorem fold_high_flat (m : ℕ) (b : ℕ → K) (point : List K) (early : point.length < m)
    (i : ℕ) :
    fold point (fun x => b (x / 2 ^ m)) (2 * i) = fold point (fun x => b (x / 2 ^ m)) (2 * i + 1) := by
  rw [fold_shift, fold_shift]
  refine mle_congr _ fun y small => ?_
  obtain ⟨e, rest⟩ : ∃ e, m = point.length + 1 + e := ⟨m - point.length - 1, by omega⟩
  have block : ∀ z, z < 2 ^ (point.length + 1) →
      (z + 2 ^ (point.length + 1) * i) / 2 ^ m = i / 2 ^ e := fun z inside => by
    rw [rest, show 2 ^ (point.length + 1 + e) = 2 ^ (point.length + 1) * 2 ^ e from pow_add _ _ _,
      ← Nat.div_div_eq_div_mul, Nat.add_mul_div_left _ _ (Nat.two_pow_pos _),
      Nat.div_eq_of_lt inside, zero_add]
  have first := block y (by rw [pow_succ]; omega)
  have second := block (y + 2 ^ point.length) (by rw [pow_succ]; omega)
  rw [show y + 2 ^ point.length * (2 * i) = y + 2 ^ (point.length + 1) * i by rw [pow_succ]; ring,
    show y + 2 ^ point.length * (2 * i + 1) =
      y + 2 ^ point.length + 2 ^ (point.length + 1) * i by rw [pow_succ]; ring, first, second]

/-- **A table of the low bits has agreeing halves from round `m` on.** -/
theorem fold_low_flat (m : ℕ) (a : ℕ → K) (point : List K) (late : m ≤ point.length)
    (i j : ℕ) :
    fold point (fun x => a (x % 2 ^ m)) i = fold point (fun x => a (x % 2 ^ m)) j := by
  rw [fold_shift, fold_shift]
  refine mle_congr _ fun y _ => ?_
  obtain ⟨e, rest⟩ : ∃ e, point.length = m + e := ⟨point.length - m, by omega⟩
  have period : ∀ z, (y + 2 ^ point.length * z) % 2 ^ m = y % 2 ^ m := fun z => by
    rw [rest, show 2 ^ (m + e) = 2 ^ m * 2 ^ e from pow_add _ _ _, mul_assoc,
      Nat.add_mul_mod_self_left]
  rw [period i, period j]

/-- **The rounds of a sum with a factor of the low `m` bits and a factor of the high `m'`
bits are true with degree one more than the combination's.** -/
theorem splitEq_rounds (m m' d : ℕ) (a b : ℕ → K) (tables : σ → ℕ → K)
    (comb : MvPolynomial σ K) (degree : comb.totalDegree ≤ d) :
    RoundTruth (d + 1) (m + m')
      (combTruth (m + m')
        (splitTables (fun x => a (x % 2 ^ m)) (fun x => b (x / 2 ^ m)) tables) (splitComb comb))
      (combRound (m + m')
        (splitTables (fun x => a (x % 2 ^ m)) (fun x => b (x / 2 ^ m)) tables)
        (splitComb comb)) where
  degree point _ := by
    refine natDegree_cubeSum_le _ _ _ fun i => ?_
    rw [aeval_splitComb]
    have rest := (natDegree_aeval_le comb
      (fun j => lineAt (fold point (splitTables (fun x => a (x % 2 ^ m))
        (fun x => b (x / 2 ^ m)) tables (some (some j)))) i)
      fun j => lineAt_natDegree _ _).trans degree
    have low := lineAt_natDegree (fold point fun x => a (x % 2 ^ m)) i
    have high := lineAt_natDegree (fold point fun x => b (x / 2 ^ m)) i
    have bound := (natDegree_mul_le (p := lineAt (fold point fun x => a (x % 2 ^ m)) i *
        lineAt (fold point fun x => b (x / 2 ^ m)) i)
      (q := MvPolynomial.aeval (fun j => lineAt (fold point (splitTables
        (fun x => a (x % 2 ^ m)) (fun x => b (x / 2 ^ m)) tables (some (some j)))) i) comb))
    have factors := natDegree_mul_le (p := lineAt (fold point fun x => a (x % 2 ^ m)) i)
      (q := lineAt (fold point fun x => b (x / 2 ^ m)) i)
    refine bound.trans ?_
    by_cases early : point.length < m
    · have flat := lineAt_flat _ i (fold_high_flat m b point early i)
      omega
    · have flat := lineAt_flat _ i (fold_low_flat m a point (by omega) (2 * i) (2 * i + 1))
      omega
  halves := (combRound_truth (m + m') (d + 2) _ _
    ((splitComb_degree comb).trans (by omega))).halves
  binds := (combRound_truth (m + m') (d + 2) _ _
    ((splitComb_degree comb).trans (by omega))).binds

end ProtogaLattice.Compression.Lib

namespace ProtogaLattice.Exec

open Finset

/-- **A row of `m + m'` bits** is its low `m` bits plus `2^m` times its high `m'` bits. -/
theorem binEquiv_split (m m' : ℕ) (x : Fin (m + m') → Bool) :
    (binEquiv (m + m') x).val =
      (binEquiv m fun s => x (Fin.castAdd m' s)).val +
        2 ^ m * (binEquiv m' fun s => x (Fin.natAdd m s)).val := by
  rw [val_binEquiv, val_binEquiv, val_binEquiv, Fin.sum_univ_add, Finset.mul_sum]
  congr 1
  refine sum_congr rfl fun s _ => ?_
  rw [Fin.val_natAdd, pow_add]
  split_ifs <;> simp

/-- **The low bits of a row are its remainder by `2^m` and the high bits its quotient.** -/
theorem binEquiv_split_mod_div (m m' : ℕ) (x : Fin (m + m') → Bool) :
    (binEquiv (m + m') x).val % 2 ^ m = (binEquiv m fun s => x (Fin.castAdd m' s)).val ∧
      (binEquiv (m + m') x).val / 2 ^ m = (binEquiv m' fun s => x (Fin.natAdd m s)).val := by
  have low := (binEquiv m fun s => x (Fin.castAdd m' s)).isLt
  rw [binEquiv_split]
  exact ⟨by rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt low],
    by rw [Nat.add_mul_div_left _ _ (Nat.two_pow_pos m), Nat.div_eq_of_lt low, zero_add]⟩

end ProtogaLattice.Exec

import ProtogaLattice.Proofs.Compression.Fresh.Direct.EqTieRows
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SplitEqRounds
import ProtogaLattice.Proofs.Accumulation.Hash.BundleRounds
import ProtogaLattice.Proofs.Accumulation.Hash.EncodeWeights
import ProtogaLattice.Implementation.Compression.Verifier.Pass
import ProtogaLattice.Spec.Compression.Accumulator

/-!
# The sums that read a committed point through two tied trees

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 10. A point
`P` of `lo + hi` coordinates is committed with two tied trees (`EqTied`), one of its first `lo`
coordinates and one of its last `hi`. The product of a leaf of each is `eq(P, ·)`, so a sum
with the two leaf tables as its leading factors (`splitEq_rounds`) is a sum against
`eq(P, ·)`.

* `eqTied_eqAt`, `eqTied_split`: **the two trees' leaves multiply to `eq(P, ·)`.**
* `mle_window`: the extension of a table of a window of the row's bits reads the same window
  of the point.
* `splitBundle_start`, `splitBundle_rounds`, `splitBundle_final`: **the bundled sum with the
  two leaf tables**: it starts at the bundled sum, has true rounds of one degree more than the
  rows' combination, and ends in the two leaf tables' extensions times the combination.
* `padded_point`, `mle_geomWord`, `tied_evaluation`: **the evaluation claim**: against the
  trees of a point `α` padded with zeros, the sum of a word's symbols minus `µ` is the word's
  extension at `α` minus `µ`.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open MvPolynomial Finset ProtogaLattice.RoK ProtogaLattice.Protocols
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Exec ProtogaLattice.Compression.Lib
  ProtogaLattice.Exec.Compress

variable {K : Type} [Field K]

/-- **A leaf of a tied tree is `eq` of the point's list at the leaf's number.** -/
theorem eqTied_eqAt (n : ℕ) (τ : ℕ → K) (t : ℕ → ℕ → K) (tied : EqTied n τ t) (i : ℕ)
    (small : i < 2 ^ n) : t n i = eqAt (List.ofFn fun s : Fin n => τ s) i := by
  have leaf := eqTied_leaves n τ t tied ((binEquiv n).symm ⟨i, small⟩)
  have index := eqAt_binEquiv (fun s : Fin n => τ s) ((binEquiv n).symm ⟨i, small⟩)
  rw [Equiv.apply_symm_apply] at leaf index
  exact leaf.trans index.symm

/-- **The two trees' leaves multiply to `eq` of the whole point.** -/
theorem eqTied_split (lo hi : ℕ) (P : ℕ → K) (tlo thi : ℕ → ℕ → K) (low : EqTied lo P tlo)
    (high : EqTied hi (fun s => P (lo + s)) thi) (i : ℕ) (small : i < 2 ^ (lo + hi)) :
    tlo lo (i % 2 ^ lo) * thi hi (i / 2 ^ lo) =
      eqAt (List.ofFn (fun s : Fin lo => P s) ++ List.ofFn fun s : Fin hi => P (lo + s)) i := by
  have quotient : i / 2 ^ lo < 2 ^ hi := by
    rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos lo), mul_comm, ← pow_add]
    exact small
  rw [eqTied_eqAt lo P tlo low _ (Nat.mod_lt _ (Nat.two_pow_pos lo)),
    eqTied_eqAt hi _ thi high _ quotient]
  have split := ProtogaLattice.Compression.Verifier.eqAt_split lo
    (List.ofFn (fun s : Fin lo => P s) ++ List.ofFn fun s : Fin hi => P (lo + s)) i
  rwa [List.take_left' (List.length_ofFn ..), List.drop_left' (List.length_ofFn ..)] at split

/-- **The extension of a table of the bits `a` to `a + b` of the row** reads the coordinates
`a` to `a + b` of the point. -/
theorem mle_window (a b : ℕ) (point : List K) (long : a + b ≤ point.length) (t : ℕ → K) :
    mle point (fun x => t (x / 2 ^ a % 2 ^ b)) = mle ((point.drop a).take b) t := by
  have low := mle_append_split (point.take a) (point.drop a) fun x => t (x / 2 ^ a % 2 ^ b)
  rw [List.take_append_drop] at low
  have first : (point.take a).length = a := by
    rw [List.length_take]
    omega
  have inner : (fun j => mle (point.take a) fun y =>
      t ((y + 2 ^ (point.take a).length * j) / 2 ^ a % 2 ^ b)) = fun j => t (j % 2 ^ b) :=
    funext fun j => by
      rw [← mle_const (point.take a) (t (j % 2 ^ b))]
      refine mle_congr _ fun y small => ?_
      rw [first] at small ⊢
      rw [Nat.add_mul_div_left _ _ (Nat.two_pow_pos a), Nat.div_eq_of_lt small, zero_add]
  rw [low, inner]
  have high := mle_append_split ((point.drop a).take b) ((point.drop a).drop b)
    fun j => t (j % 2 ^ b)
  rw [List.take_append_drop] at high
  have second : ((point.drop a).take b).length = b := by
    rw [List.length_take, List.length_drop]
    omega
  have rest : (fun j => mle ((point.drop a).take b) fun y =>
      t ((y + 2 ^ ((point.drop a).take b).length * j) % 2 ^ b)) =
        fun _ => mle ((point.drop a).take b) t :=
    funext fun j => mle_congr _ fun y small => by
      rw [second] at small ⊢
      rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt small]
  rw [high, rest, mle_const]

variable {σ : Type} {m : ℕ}

/-- **The bundled sum with the two leaf tables starts at the bundled sum.** -/
theorem splitBundle_start (lo : ℕ) (τ : Fin m → K) (A B : ℕ → K)
    (leaves : ∀ i < 2 ^ m, A (i % 2 ^ lo) * B (i / 2 ^ lo) =
      onIndex (fun x => eqVal (cube x) τ) i)
    (T : σ → (Fin m → Bool) → K) (P : MvPolynomial σ K) :
    combTruth m (splitTables (fun x => A (x % 2 ^ lo)) (fun x => B (x / 2 ^ lo))
        fun j => onIndex (T j)) (splitComb P) [] =
      combTruth m (bundleTables τ T) (bundleComb P) [] := by
  rw [splitTruth_nil, combTruth_nil, cubeSum_eq_sum_range, cubeSum_eq_sum_range]
  refine sum_congr rfl fun i member => ?_
  rw [leaves i (mem_range.mp member), eval_bundleComb]
  rfl

/-- **The bundled sum with the two leaf tables has true rounds** of one degree more than the
rows' combination. -/
theorem splitBundle_rounds (lo hi d : ℕ) (split : lo + hi = m) (A B : ℕ → K)
    (tables : σ → ℕ → K) (comb : MvPolynomial σ K) (degree : comb.totalDegree ≤ d) :
    RoundTruth (d + 1) m
      (combTruth m (splitTables (fun x => A (x % 2 ^ lo)) (fun x => B (x / 2 ^ lo)) tables)
        (splitComb comb))
      (combRound m (splitTables (fun x => A (x % 2 ^ lo)) (fun x => B (x / 2 ^ lo)) tables)
        (splitComb comb)) :=
  split ▸ splitEq_rounds lo hi d A B tables comb degree

/-- **After the last challenge** the sum is the low leaf table's extension at the first `lo`
coordinates of the point, times the high leaf table's at the others, times the combination of
the tables' extensions. -/
theorem splitBundle_final (lo hi : ℕ) (split : lo + hi = m) (A B : ℕ → K)
    (tables : σ → ℕ → K) (comb : MvPolynomial σ K) (point : List K) (full : point.length = m) :
    combTruth m (splitTables (fun x => A (x % 2 ^ lo)) (fun x => B (x / 2 ^ lo)) tables)
        (splitComb comb) point =
      mle (point.take lo) A * mle (point.drop lo) B *
        eval (fun j => mle point (tables j)) comb := by
  subst full
  rw [splitTruth_final]
  have low := mle_window 0 lo point (by omega) A
  simp only [pow_zero, Nat.div_one, List.drop_zero] at low
  have high : mle point (fun x => B (x / 2 ^ lo)) = mle point fun x => B (x / 2 ^ lo % 2 ^ hi) :=
    mle_congr _ fun x small => by
      rw [← split, pow_add] at small
      rw [Nat.mod_eq_of_lt ((Nat.div_lt_iff_lt_mul (Nat.two_pow_pos lo)).mpr
        (by rwa [mul_comm]))]
  have whole : (point.drop lo).take hi = point.drop lo :=
    List.take_of_length_le (by rw [List.length_drop]; omega)
  rw [low, high, mle_window lo hi point (by omega) B, whole]

/-- **The list of a point `α` padded with zeros** is the two halves of a point that is `α` on
its first coordinates and zero after them. -/
theorem padded_point (lo hi ν k : ℕ) (split : lo + hi = ν + k) (P : ℕ → K) (α : Fin ν → K)
    (low : ∀ s : Fin ν, P s = α s) (zero : ∀ s, ν ≤ s → P s = 0) :
    List.ofFn (fun s : Fin lo => P s) ++ List.ofFn (fun s : Fin hi => P (lo + s)) =
      List.ofFn α ++ List.replicate k 0 := by
  refine List.ext_getElem (by simp [split]) fun i left right => ?_
  have value : ∀ (list : List K) (h : i < list.length), list = List.ofFn (fun s : Fin lo => P s) ++
      List.ofFn (fun s : Fin hi => P (lo + s)) → list[i] = P i := fun list h equal => by
    subst equal
    rw [List.getElem_append]
    split_ifs with first
    · rw [List.getElem_ofFn]
    · rw [List.getElem_ofFn]
      rw [List.length_ofFn] at first
      exact congrArg P (by simp only [List.length_ofFn]; omega)
  rw [value _ left rfl, List.getElem_append]
  split_ifs with first
  · rw [List.getElem_ofFn]
    rw [List.length_ofFn] at first
    exact low ⟨i, first⟩
  · rw [List.getElem_replicate]
    rw [List.length_ofFn] at first
    exact zero i (Nat.not_lt.mp first)

/-- **The extension at `α` of a word of symbols `∑_m c_m (g^i)^m`** is the coefficients against
the product forms. -/
theorem mle_geomWord {ν κ : ℕ} (g : K) (α : Fin ν → K) (c : Fin (2 ^ κ) → K) :
    mle (List.ofFn α) (fun i => ∑ m, c m * (g ^ i) ^ (m : ℕ)) =
      ∑ m, c m * powerWeight g α m := by
  rw [mle_finset_sum]
  refine sum_congr rfl fun m _ => ?_
  rw [mle_mul_left, ← mleVal_geomPowers, mle_eq_cubeSum, cubeSum_eq_sum_range,
    List.length_ofFn]
  unfold mleVal
  rw [← Fin.sum_univ_eq_sum_range (fun i => eqAt (List.ofFn α) i * (g ^ i) ^ (m : ℕ)) (2 ^ ν),
    ← (binEquiv ν).sum_comp]
  exact congrArg _ (sum_congr rfl fun b _ => by rw [eqAt_binEquiv]; rfl)

/-- **The evaluation claim against two tied trees.** For a point that is `α` on its first `ν`
coordinates and zero after them, the two trees' leaves against a table that holds a word's
symbols on its first `2^ν` rows, minus `µ`, sum to the word's extension at `α` minus `µ`. -/
theorem tied_evaluation {ν κ : ℕ} (lo hi k : ℕ) (split : lo + hi = ν + k) (P : ℕ → K)
    (α : Fin ν → K) (low : ∀ s : Fin ν, P s = α s) (zero : ∀ s, ν ≤ s → P s = 0)
    (tlo thi : ℕ → ℕ → K) (tiedLow : EqTied lo P tlo)
    (tiedHigh : EqTied hi (fun s => P (lo + s)) thi) (g : K) (c : Fin (2 ^ κ) → K)
    (F : ℕ → K) (word : ∀ i < 2 ^ ν, F i = ∑ m, c m * (g ^ i) ^ (m : ℕ)) (μ : K) :
    cubeSum (lo + hi) (fun i => tlo lo (i % 2 ^ lo) * thi hi (i / 2 ^ lo) * (F i - μ)) =
      ∑ m, c m * powerWeight g α m - μ := by
  have length : (List.ofFn α ++ List.replicate k (0 : K)).length = lo + hi := by
    rw [List.length_append, List.length_ofFn, List.length_replicate, split]
  have sum : cubeSum (lo + hi)
      (fun i => tlo lo (i % 2 ^ lo) * thi hi (i / 2 ^ lo) * (F i - μ)) =
        mle (List.ofFn α ++ List.replicate k 0) fun i => F i - μ := by
    rw [mle_eq_cubeSum, length, cubeSum_eq_sum_range, cubeSum_eq_sum_range]
    refine sum_congr rfl fun i member => ?_
    rw [eqTied_split lo hi P tlo thi tiedLow tiedHigh i (mem_range.mp member),
      padded_point lo hi ν k split P α low zero]
  rw [sum, mle_append_zeros, mle_sub, mle_const, ← mle_geomWord]
  exact congrArg (· - μ) (mle_congr _ fun i small => word i (by rwa [List.length_ofFn] at small))

end ProtogaLattice.Exec.IVC.DirectFresh

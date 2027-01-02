import ProtogaLattice.Spec.Accumulation.Hash.CCS
import ProtogaLattice.Proofs.Compression.Lib.Combination
import ProtogaLattice.Proofs.Compression.Lib.Cube

/-!
# The true rounds of a bundled system's sum

Paper: ePrint 2025/753, Definition 5.5 and Remark 5.4. Decision record:
`paper/decisions/DR-045-direct-close-compression.md`, section 9. The bundled sum
`P̂(τ, z) = ∑_i eq(τ, i) p̂_i(z)` of a system whose rows are one polynomial `P` of tables on the
cube is a sum over the cube of a combination of tables, so its true round polynomials are
`Compression.Lib.combRound` of that combination. A CCS is such a system, with one table a
matrix, `(M_l z)_i`, and `P = ∑_j c_j ∏_{l ∈ S_j} X_l`.

* `onIndex`, `bundleTables`, `bundleComb`: the tables by row number and the combination
  `X_eq · P`.
* `bundle_rounds`: **the true rounds**, of degree at most one more than `P`'s.
* `bundle_start`: before any challenge the sum is `EquationSystem.bundle`.
* `bundle_final`: after the last challenge it is the extension of `eq(τ, ·)` times `P` of the
  tables' extensions at the point.
* `FqCCS.termComb`, `FqCCS.termComb_degree`, `FqCCS.rowVal_toSystem`: a CCS's combination, its
  degree, and that its rows are the combination of the matrices' tables.
* `FqCCS.longest`, `FqCCS.bundle_roundTruth`: **the bundled sum of a CCS has true rounds**, with
  no hypothesis.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open Finset MvPolynomial ProtogaLattice.RoK ProtogaLattice.Exec ProtogaLattice.Compression.Lib

variable {F K : Type} [Field F] [Field K] [Algebra F K] {m κ k : ℕ} {σ : Type}

/-- A function on the cube as a table by row number, zero past the cube. -/
noncomputable def onIndex (f : (Fin m → Bool) → K) (i : ℕ) : K :=
  if h : i < 2 ^ m then f ((binEquiv m).symm ⟨i, h⟩) else 0

/-- The tables of a bundled sum: `eq(τ, ·)` and the tables of the rows. -/
noncomputable def bundleTables (τ : Fin m → K) (T : σ → (Fin m → Bool) → K) : Option σ → ℕ → K
  | none => onIndex fun i => eqVal (cube i) τ
  | some j => onIndex (T j)

/-- The combination of a bundled sum: the `eq` table times the rows' combination. -/
noncomputable def bundleComb (P : MvPolynomial σ K) : MvPolynomial (Option σ) K :=
  X none * rename some P

theorem bundleComb_degree {P : MvPolynomial σ K} {d : ℕ} (degree : P.totalDegree ≤ d) :
    (bundleComb P).totalDegree ≤ d + 1 := by
  refine (totalDegree_mul _ _).trans ?_
  rw [totalDegree_X]
  have := (totalDegree_rename_le (some : σ → Option σ) P).trans degree
  omega

/-- **The true rounds of a bundled sum**, of degree at most one more than the rows'
combination. -/
theorem bundle_rounds (τ : Fin m → K) (T : σ → (Fin m → Bool) → K) {P : MvPolynomial σ K}
    {d : ℕ} (degree : P.totalDegree ≤ d) :
    RoundTruth (d + 1) m (combTruth m (bundleTables τ T) (bundleComb P))
      (combRound m (bundleTables τ T) (bundleComb P)) :=
  combRound_truth m (d + 1) _ _ (bundleComb_degree degree)

theorem cubeSum_onIndex (f : (Fin m → Bool) → K) :
    cubeSum m (onIndex f) = ∑ i, f i := by
  rw [cubeSum_eq_sum_range, ← Fin.sum_univ_eq_sum_range (onIndex f) (2 ^ m),
    ← (binEquiv m).sum_comp]
  refine sum_congr rfl fun i _ => ?_
  simp only [onIndex, (binEquiv m i).isLt, ↓reduceDIte, Fin.eta, Equiv.symm_apply_apply]

theorem eval_bundleComb (P : MvPolynomial σ K) (v : Option σ → K) :
    eval v (bundleComb P) = v none * eval (fun j => v (some j)) P := by
  rw [bundleComb, eval_mul, eval_X, eval_rename]
  rfl

/-- **Before any challenge the sum is the bundled sum** of a system whose rows are the
combination `P` of the tables `T`. -/
theorem bundle_start (S : EquationSystem F m κ k) (τ : Fin m → K) (x : Fin κ → K)
    (w : Fin k → K) (T : σ → (Fin m → Bool) → K) (P : MvPolynomial σ K)
    (rows : ∀ i, S.rowVal x w i = eval (fun j => T j i) P) :
    combTruth m (bundleTables τ T) (bundleComb P) [] = S.bundle τ x w := by
  rw [combTruth_nil, EquationSystem.bundle, ← cubeSum_onIndex]
  congr 1
  funext i
  rw [eval_bundleComb]
  unfold bundleTables onIndex
  dsimp only
  split
  · rw [rows]
  · rw [zero_mul]

/-- **After the last challenge** the sum is the extension of `eq(τ, ·)` at the point times the
combination of the tables' extensions there. -/
theorem bundle_final (τ : Fin m → K) (T : σ → (Fin m → Bool) → K) (P : MvPolynomial σ K)
    (point : List K) (full : point.length = m) :
    combTruth m (bundleTables τ T) (bundleComb P) point =
      ProtogaLattice.Compression.Lib.mle point (onIndex fun i => eqVal (cube i) τ) *
        eval (fun j => ProtogaLattice.Compression.Lib.mle point (onIndex (T j))) P := by
  subst full
  rw [combTruth_final, eval_bundleComb]
  rfl

end ProtogaLattice.Protocols.HashAccumulation

namespace ProtogaLattice.Exec.FqCCS

open MvPolynomial ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.RoK ProtogaLattice.Exec ProtogaLattice.Protocols

variable {q : ℕ} [NeZero q] [Fact q.Prime] {M s m : ℕ} {K : Type} [Field K] [Algebra (ZMod q) K]

/-- Remark 5.4's combination of a CCS: `∑_j c_j ∏_{l ∈ S_j} X_l`. -/
noncomputable def termComb (C : FqCCS q (2 ^ m) M s) : MvPolynomial (Fin s) K :=
  (C.terms.map fun T => MvPolynomial.C (algebraMap (ZMod q) K (toZ T.1)) *
    (T.2.map fun l => X l).prod).sum

omit [NeZero q] [Fact q.Prime] in
theorem totalDegree_list_sum_le {σ : Type} (L : List (MvPolynomial σ K)) (d : ℕ)
    (each : ∀ p ∈ L, p.totalDegree ≤ d) : L.sum.totalDegree ≤ d := by
  induction L with
  | nil => simp
  | cons p L ih =>
      rw [List.sum_cons]
      exact (totalDegree_add _ _).trans
        (max_le (each p List.mem_cons_self) (ih fun p' h => each p' (List.mem_cons_of_mem _ h)))

omit [NeZero q] [Fact q.Prime] in
theorem totalDegree_list_X_prod_le {σ : Type} (L : List σ) :
    ((L.map fun l => (X l : MvPolynomial σ K)).prod).totalDegree ≤ L.length := by
  induction L with
  | nil => simp
  | cons l L ih =>
      rw [List.map_cons, List.prod_cons, List.length_cons]
      refine (totalDegree_mul _ _).trans ?_
      rw [totalDegree_X]
      omega

omit [NeZero q] in
/-- A CCS whose terms have at most `d` factors has a combination of degree at most `d`. -/
theorem termComb_degree (C : FqCCS q (2 ^ m) M s) (d : ℕ)
    (short : ∀ T ∈ C.terms, T.2.length ≤ d) :
    (C.termComb (K := K)).totalDegree ≤ d := by
  refine totalDegree_list_sum_le _ d fun p hp => ?_
  obtain ⟨T, hT, rfl⟩ := List.mem_map.mp hp
  refine (totalDegree_mul _ _).trans ?_
  rw [totalDegree_C, zero_add]
  exact (totalDegree_list_X_prod_le T.2).trans (short T hT)

omit [NeZero q] in
/-- **A CCS's rows are its combination of the matrices' tables** `(M_l z)_i`. -/
theorem rowVal_toSystem (C : FqCCS q (2 ^ m) M s) (x : Fin (C.w + C.w) → K) (w : Fin M → K)
    (i : Fin m → Bool) :
    C.toSystem.rowVal x w i =
      eval (fun l => aeval (Sum.elim x w) (C.linPoly l (binEquiv m i))) (C.termComb (K := K)) := by
  unfold EquationSystem.rowVal toSystem rowPoly termComb
  dsimp only
  rw [map_list_sum, map_list_sum, List.map_map, List.map_map]
  congr 1
  refine List.map_congr_left fun T _ => ?_
  simp only [Function.comp_apply, map_mul, aeval_C, eval_C, map_list_prod, List.map_map]
  congr 2
  refine List.map_congr_left fun l _ => ?_
  simp

/-- The largest number of factors of a term. -/
def longest (C : FqCCS q (2 ^ m) M s) : ℕ :=
  (C.terms.map fun T => T.2.length).foldr max 0

omit [NeZero q] [Fact q.Prime] in
theorem length_le_longest (C : FqCCS q (2 ^ m) M s) : ∀ T ∈ C.terms, T.2.length ≤ C.longest := by
  unfold longest
  induction C.terms with
  | nil => exact fun _ h => nomatch h
  | cons U L ih =>
      intro T hT
      rw [List.map_cons, List.foldr_cons]
      rcases List.mem_cons.mp hT with rfl | hT
      · exact le_max_left _ _
      · exact (ih T hT).trans (le_max_right _ _)

omit [NeZero q] in
/-- **The bundled sum of a CCS has true rounds** of degree at most one more than its longest
term: a sum over the cube that starts at `EquationSystem.bundle` and whose value after the last
challenge is the extension of `eq(τ, ·)` times the combination of the matrices' extensions. -/
theorem bundle_roundTruth (C : FqCCS q (2 ^ m) M s) (τ : Fin m → K)
    (x : Fin (C.w + C.w) → K) (w : Fin M → K) :
    ∃ (truth : List K → K) (round : List K → Polynomial K),
      Compression.Lib.RoundTruth (C.longest + 1) m truth round ∧
      truth [] = C.toSystem.bundle τ x w ∧
      ∀ point : List K, point.length = m → truth point =
        Compression.Lib.mle point (onIndex fun i => eqVal (cube i) τ) *
          eval (fun l => Compression.Lib.mle point
            (onIndex fun i => aeval (Sum.elim x w) (C.linPoly l (binEquiv m i))))
            (C.termComb (K := K)) :=
  ⟨_, _, bundle_rounds τ _ (C.termComb_degree _ C.length_le_longest),
    bundle_start C.toSystem τ x w _ _ (C.rowVal_toSystem x w),
    fun point full => bundle_final τ _ _ point full⟩

end ProtogaLattice.Exec.FqCCS

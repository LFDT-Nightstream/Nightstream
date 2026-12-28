import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.TieMembers
import ProtogaLattice.Proofs.Compression.Fresh.Direct.SplitEqSums
import ProtogaLattice.Proofs.Compression.Game.SubfieldSumCheck
import ProtogaLattice.Proofs.Compression.Game.CoordinateClaim

/-!
# The sums of a register that keeps a point committed, on the cells of the packed table

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 11. A sum of
the register's sum-check reads its tables from the packed table: at row `i` a table's value of
`F_{q^4}` is the table against two weights, one for each coordinate over `F_{q^2}`
(`rowValue`). A member of the batch that carries the same weights on a window of the row's
bits names the table's extension at the sum-check's point (`window_value`).

* `EqTied.congr`, `padPoint`, `split_leaves`: two tied trees of a point's two halves have
  leaves that multiply to `eq` of the point.
* `rowValue`, `mle_rowValue`, `rowValue_cell`, `rowValue_form`: **a table of `F_{q^4}` on the
  packed table**, its extension, and its value for the weights of an element's cells and of a
  form.
* `window_value`: **the named values of a windowed member are the table's extension.**
* `split_start`, `split_final`: the bundled sum with two leaf tables starts at the bundled sum
  and ends in named values.
* `evaluation_start`: **the evaluation claim's sum starts at the claim.**
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open MvPolynomial Finset ProtogaLattice.RoK ProtogaLattice.Protocols
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Exec ProtogaLattice.Compression.Lib
  ProtogaLattice.Exec.Compress ProtogaLattice.Compression.Game

section Tied

variable {K : Type} [Field K]

/-- A tied tree reads the first `n` coordinates of its point. -/
theorem EqTied.congr {n : ℕ} {τ τ' : ℕ → K} {t : ℕ → ℕ → K} (tied : EqTied n τ t)
    (same : ∀ s < n, τ s = τ' s) : EqTied n τ' t :=
  ⟨tied.1, fun k small j node => by
    rw [← same (n - 1 - k) (by omega)]
    exact tied.2 k small j node⟩

/-- A point by number, zero past its end. -/
def padPoint {m : ℕ} (τ : Fin m → K) (s : ℕ) : K :=
  if h : s < m then τ ⟨s, h⟩ else 0

/-- **The leaves of the tied trees of a point's two halves multiply to `eq` of the point.** -/
theorem split_leaves {m : ℕ} (lo hi : ℕ) (split : lo + hi = m) (τ : Fin m → K)
    (tlo thi : ℕ → ℕ → K) (tiedLow : EqTied lo (padPoint τ) tlo)
    (tiedHigh : EqTied hi (fun s => padPoint τ (lo + s)) thi) (i : ℕ) (small : i < 2 ^ m) :
    tlo lo (i % 2 ^ lo) * thi hi (i / 2 ^ lo) = onIndex (fun x => eqVal (cube x) τ) i := by
  subst split
  rw [eqTied_split lo hi (padPoint τ) tlo thi tiedLow tiedHigh i small,
    padded_point lo hi (lo + hi) 0 rfl (padPoint τ) τ (fun s => dite_eq_left s.isLt)
      (fun s past => dite_eq_right (Nat.not_lt.mpr past)),
    List.replicate_zero, List.append_nil]
  unfold onIndex
  rw [dite_eq_left small]
  have index := eqAt_binEquiv τ ((binEquiv (lo + hi)).symm ⟨i, small⟩)
  rwa [Equiv.apply_symm_apply] at index

/-- **The bundled sum with the leaves of two tied trees starts at the bundled sum.** -/
theorem split_start {m : ℕ} {σ : Type} (lo hi : ℕ) (split : lo + hi = m) (τ : Fin m → K)
    (tlo thi : ℕ → ℕ → K) (tiedLow : EqTied lo (padPoint τ) tlo)
    (tiedHigh : EqTied hi (fun s => padPoint τ (lo + s)) thi) (A B : ℕ → K)
    (leafA : ∀ j < 2 ^ lo, A j = tlo lo j) (leafB : ∀ j < 2 ^ hi, B j = thi hi j)
    (T : σ → (Fin m → Bool) → K) (P : MvPolynomial σ K) :
    combTruth m (splitTables (fun x => A (x % 2 ^ lo)) (fun x => B (x / 2 ^ lo))
        fun j => onIndex (T j)) (splitComb P) [] =
      combTruth m (bundleTables τ T) (bundleComb P) [] :=
  splitBundle_start lo τ A B (fun i small => by
    have quotient : i / 2 ^ lo < 2 ^ hi := by
      rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos lo), mul_comm, ← pow_add, split]
      exact small
    rw [leafA _ (Nat.mod_lt _ (Nat.two_pow_pos lo)), leafB _ quotient]
    exact split_leaves lo hi split τ tlo thi tiedLow tiedHigh i small) T P

/-- **The evaluation claim's sum starts at the claim.** Against the leaves of the tied trees
of `α` padded with zeros, the sum of a word's symbols minus `µ` is the word's extension at `α`
minus `µ`. -/
theorem evaluation_start {m ν κ : ℕ} (lo hi : ℕ) (split : lo + hi = m) (pad : ν ≤ m)
    (α : Fin ν → K) (tlo thi : ℕ → ℕ → K) (tiedLow : EqTied lo (padPoint α) tlo)
    (tiedHigh : EqTied hi (fun s => padPoint α (lo + s)) thi) (A B : ℕ → K)
    (leafA : ∀ j < 2 ^ lo, A j = tlo lo j) (leafB : ∀ j < 2 ^ hi, B j = thi hi j) (g : K)
    (c : Fin (2 ^ κ) → K) (F : ℕ → K) (word : ∀ i < 2 ^ ν, F i = ∑ n, c n * (g ^ i) ^ (n : ℕ))
    (μ : K) (C : ℕ → K) (const : ∀ i < 2 ^ m, C i = μ) :
    combTruth m (splitTables (fun x => A (x % 2 ^ lo)) (fun x => B (x / 2 ^ lo)) ![F, C])
        (splitComb (X 0 - X 1)) [] = ∑ n, c n * powerWeight g α n - μ := by
  subst split
  rw [splitTruth_nil]
  refine Eq.trans ?_ (tied_evaluation lo hi (lo + hi - ν) (by omega) (padPoint α) α
    (fun s => dite_eq_left s.isLt) (fun s past => dite_eq_right (Nat.not_lt.mpr past)) tlo thi
    tiedLow tiedHigh g c F word μ)
  rw [cubeSum_eq_sum_range, cubeSum_eq_sum_range]
  refine sum_congr rfl fun i member => ?_
  have small := mem_range.mp member
  have quotient : i / 2 ^ lo < 2 ^ hi := by
    rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos lo), mul_comm, ← pow_add]
    exact small
  rw [leafA _ (Nat.mod_lt _ (Nat.two_pow_pos lo)), leafB _ quotient]
  simp [const i small]

end Tied

variable {q r : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [Fact (TowerNonSquare q r)]

/-- **The value of `F_{q^4}` that two weights read at row `i`**: its coordinate `e` over
`F_{q^2}` is the table against `y e i`. -/
noncomputable def rowValue (w : ℕ) (T : ℕ → Fq2 q r) (y : Fin 2 → ℕ → ℕ → Fq2 q r) (i : ℕ) :
    Fq4 q r :=
  ∑ e : Fin 2, algebraMap (Fq2 q r) (Fq4 q r) (cubeSum w fun x => T x * y e i x) *
    (Fq4.towerBasis (q := q) (r := r)) e

/-- **The extension of a table that weights read** is, in each coordinate, the table against
the extension of the weights. -/
theorem mle_rowValue (w : ℕ) (T : ℕ → Fq2 q r) (y : Fin 2 → ℕ → ℕ → Fq2 q r)
    (pt : List (Fq2 q r)) :
    mle (embed (K := Fq4 q r) pt) (rowValue w T y) =
      ∑ e : Fin 2, algebraMap (Fq2 q r) (Fq4 q r)
          (cubeSum w fun x => T x * mle pt fun i => y e i x) *
        (Fq4.towerBasis (q := q) (r := r)) e := by
  unfold rowValue
  rw [mle_finset_sum]
  refine Finset.sum_congr rfl fun e _ => ?_
  have swap : (fun i => algebraMap (Fq2 q r) (Fq4 q r) (cubeSum w fun x => T x * y e i x) *
      (Fq4.towerBasis (q := q) (r := r)) e) =
        fun i => (Fq4.towerBasis (q := q) (r := r)) e *
          algebraMap (Fq2 q r) (Fq4 q r) (cubeSum w fun x => T x * y e i x) :=
    funext fun _ => mul_comm _ _
  rw [swap, mle_mul_left, mul_comm]
  refine congrArg (· * _) ?_
  refine (mle_map (algebraMap (Fq2 q r) (Fq4 q r)) pt _).trans (congrArg _ ?_)
  simp only [cubeSum_eq_sum_range]
  rw [mle_finset_sum]
  exact Finset.sum_congr rfl fun x _ => mle_mul_left pt (T x) _

/-- **The weights of an element's cells read the element.** -/
theorem rowValue_cell (w : ℕ) (W : ℕ → ZMod q) (addr : ℕ → Fin 4 → ℕ) (i : ℕ)
    (inside : ∀ b, addr i b < 2 ^ w) :
    rowValue w (fun x => algebraMap (ZMod q) (Fq2 q r) (W x))
      (fun e i x => cellWeight e (addr i) x) i = cellK W (addr i) := by
  unfold rowValue
  rw [Fin.sum_univ_two, Fq4.towerBasis_zero, Fq4.towerBasis_one, mul_one]
  exact pair_cells w W (addr i) inside

/-- **The weights of a form read the form's value.** -/
theorem rowValue_form {J : Type} [Fintype J] (w : ℕ) (W : ℕ → ZMod q) (addr : J → Fin 4 → ℕ)
    (coef : ℕ → J → Fq4 q r) (i : ℕ) (inside : ∀ j b, addr j b < 2 ^ w) :
    rowValue w (fun x => algebraMap (ZMod q) (Fq2 q r) (W x))
      (fun e i x => formWeight ((Fq4.towerBasis (q := q) (r := r)).coord e) addr (coef i) x) i =
        ∑ j, cellK W (addr j) * coef i j := by
  unfold rowValue
  simp only [cubeSum_formWeight _ _ _ _ _ inside]
  conv_rhs =>
    rw [← (Fq4.towerBasis (q := q) (r := r)).sum_repr (∑ j, cellK W (addr j) * coef i j)]
  exact Finset.sum_congr rfl fun e _ => by rw [Module.Basis.coord_apply, Algebra.smul_def]

/-- **The named values of a member that carries a table's weights on a window of the row's
bits are the table's extension** at the same window of the point. -/
theorem window_value (a b w : ℕ) (T : ℕ → Fq2 q r) (y : Fin 2 → ℕ → ℕ → Fq2 q r)
    (at' : List (Fq2 q r)) (long : a + b ≤ at'.length) :
    ∑ e : Fin 2, algebraMap (Fq2 q r) (Fq4 q r)
        (cubeSum w fun x => T x * mle at' fun i => y e (i / 2 ^ a % 2 ^ b) x) *
      (Fq4.towerBasis (q := q) (r := r)) e =
        mle (embed (K := Fq4 q r) ((at'.drop a).take b)) (rowValue w T y) := by
  have window : ∀ e x, (mle at' fun i => y e (i / 2 ^ a % 2 ^ b) x) =
      mle ((at'.drop a).take b) fun i => y e i x :=
    fun e x => mle_window a b at' long fun j => y e j x
  simp only [window]
  exact (mle_rowValue w T y _).symm

/-- **The bundled sum with two leaf tables ends in named values**: the two leaf members'
values and the combination of the tables' extensions. -/
theorem split_final {σ : Type} (lo hi m w : ℕ) (split : lo + hi = m) (T : ℕ → Fq2 q r)
    (yA yB : Fin 2 → ℕ → ℕ → Fq2 q r) (tables : σ → ℕ → Fq4 q r)
    (comb : MvPolynomial σ (Fq4 q r)) (at' : List (Fq2 q r)) (long : m ≤ at'.length) :
    combTruth m (splitTables (fun x => rowValue w T yA (x % 2 ^ lo))
        (fun x => rowValue w T yB (x / 2 ^ lo)) tables) (splitComb comb)
        (embed (at'.take m)) =
      (∑ e : Fin 2, algebraMap (Fq2 q r) (Fq4 q r)
          (cubeSum w fun x => T x * mle at' fun i => yA e (i / 2 ^ 0 % 2 ^ lo) x) *
        (Fq4.towerBasis (q := q) (r := r)) e) *
      (∑ e : Fin 2, algebraMap (Fq2 q r) (Fq4 q r)
          (cubeSum w fun x => T x * mle at' fun i => yB e (i / 2 ^ lo % 2 ^ hi) x) *
        (Fq4.towerBasis (q := q) (r := r)) e) *
      eval (fun j => mle (embed (at'.take m)) (tables j)) comb := by
  subst split
  have length : (embed (K := Fq4 q r) (at'.take (lo + hi))).length = lo + hi := by
    rw [embed_length, List.length_take]
    exact Nat.min_eq_left long
  have takeLo : (embed (K := Fq4 q r) (at'.take (lo + hi))).take lo =
      embed ((at'.drop 0).take lo) := by
    unfold embed
    rw [← List.map_take, List.take_take, List.drop_zero, Nat.min_eq_left (Nat.le_add_right ..)]
  have dropLo : (embed (K := Fq4 q r) (at'.take (lo + hi))).drop lo =
      embed ((at'.drop lo).take hi) := by
    unfold embed
    rw [← List.map_drop, List.drop_take, Nat.add_sub_cancel_left]
  rw [splitBundle_final lo hi rfl _ _ tables comb _ length, takeLo, dropLo,
    window_value 0 lo w T yA at' (by omega), window_value lo hi w T yB at' long]

end ProtogaLattice.Exec.IVC.DirectFresh

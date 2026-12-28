import ProtogaLattice.Proofs.Compression.Fresh.Direct.TowerCubeRows
import ProtogaLattice.Proofs.Compression.Fresh.Direct.CubeRows

/-!
# Tie rows over `E` for a tree of values of a quadratic extension

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 10. The tie
rows of a committed tree (`EqTied`) are `child₁ = parent · τ_c` and
`child₀ + child₁ = parent` on values of `K = E[g]` with `g² = ρ`. A lane of the direct
argument carries values of `E`, so a value of `K` is two columns and each row is two rows over
`E`:

`c₀ = p₀ t₀ + ρ p₁ t₁`, `c₁ = p₀ t₁ + p₁ t₀`, and each coordinate of the sum.

* `towerTieLo`, `towerTieHi`, `tieSum`: **the rows**, of degree 2, 2 and 1.
* `tower_product_of_rows`: **soundness**: where the two product rows vanish, the value
  `c₀ + c₁ g` is the product of `p₀ + p₁ g` and `t₀ + t₁ g`.
* `Extension.ties`: **the extension of a batch by two tie members** and members with no rows.
  The first holds a parent and a point's coordinate, the second the two children.
* `Extension.ties_known_root`, `Extension.ties_known_children`, `Extension.ties_known_leaves`,
  `Extension.ties_lane_product`, `Extension.ties_rows_product`, `Extension.ties_lane_sum`,
  `Extension.ties_rows_sum`, `Extension.ties_column`: its known parts, its rows and a tie
  member's values.
* `Extension.ties_degree`, `Extension.ties_product`, `Extension.ties_sum`: its rows have degree
  at most 2, and where the tie members' residuals vanish the columns satisfy the two rows
  over `K`.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open MvPolynomial ProtogaLattice.Compression.Lib

variable {E : Type} [Field E] {σ : Type}

/-- **The row of the first coordinate of a product**: `c₀ − (p₀ t₀ + ρ p₁ t₁)`. -/
noncomputable def towerTieLo (ρ : E) (p0 p1 t0 t1 c0 : σ) : MvPolynomial σ E :=
  X c0 - (X p0 * X t0 + C ρ * (X p1 * X t1))

/-- **The row of the second coordinate of a product**: `c₁ − (p₀ t₁ + p₁ t₀)`. -/
noncomputable def towerTieHi (p0 p1 t0 t1 c1 : σ) : MvPolynomial σ E :=
  X c1 - (X p0 * X t1 + X p1 * X t0)

/-- **The row of a coordinate of a sum**: `a + b − p`. -/
noncomputable def tieSum (a b p : σ) : MvPolynomial σ E :=
  X a + X b - X p

theorem eval_towerTieLo (ρ : E) (p0 p1 t0 t1 c0 : σ) (v : σ → E) :
    eval v (towerTieLo ρ p0 p1 t0 t1 c0) = v c0 - (v p0 * v t0 + ρ * (v p1 * v t1)) := by
  unfold towerTieLo
  simp only [map_sub, map_add, map_mul, eval_X, eval_C]

theorem eval_towerTieHi (p0 p1 t0 t1 c1 : σ) (v : σ → E) :
    eval v (towerTieHi (E := E) p0 p1 t0 t1 c1) = v c1 - (v p0 * v t1 + v p1 * v t0) := by
  unfold towerTieHi
  simp only [map_sub, map_add, map_mul, eval_X]

theorem eval_tieSum (a b p : σ) (v : σ → E) :
    eval v (tieSum (E := E) a b p) = v a + v b - v p := by
  unfold tieSum
  simp only [map_sub, map_add, eval_X]

theorem totalDegree_X_mul_X_le (x y : σ) : (X x * X y : MvPolynomial σ E).totalDegree ≤ 2 := by
  refine (totalDegree_mul _ _).trans ?_
  rw [totalDegree_X, totalDegree_X]

theorem towerTieLo_degree (ρ : E) (p0 p1 t0 t1 c0 : σ) :
    (towerTieLo ρ p0 p1 t0 t1 c0).totalDegree ≤ 2 := by
  unfold towerTieLo
  refine (totalDegree_sub _ _).trans (max_le ?_ ((totalDegree_add _ _).trans (max_le ?_ ?_)))
  · rw [totalDegree_X]
    norm_num
  · exact totalDegree_X_mul_X_le p0 t0
  · refine (totalDegree_mul _ _).trans ?_
    rw [totalDegree_C, zero_add]
    exact totalDegree_X_mul_X_le p1 t1

theorem towerTieHi_degree (p0 p1 t0 t1 c1 : σ) :
    (towerTieHi (E := E) p0 p1 t0 t1 c1).totalDegree ≤ 2 := by
  unfold towerTieHi
  refine (totalDegree_sub _ _).trans (max_le ?_ ((totalDegree_add _ _).trans (max_le ?_ ?_)))
  · rw [totalDegree_X]
    norm_num
  · exact totalDegree_X_mul_X_le p0 t1
  · exact totalDegree_X_mul_X_le p1 t0

theorem tieSum_degree (a b p : σ) : (tieSum (E := E) a b p).totalDegree ≤ 2 := by
  unfold tieSum
  refine (totalDegree_sub _ _).trans (max_le ((totalDegree_add _ _).trans (max_le ?_ ?_)) ?_) <;>
    · rw [totalDegree_X]
      norm_num

variable {K : Type} [Field K] [Algebra E K]

/-- **Soundness of the two product rows.** Where both vanish, the value `c₀ + c₁ g` of `K` is
the product of `p₀ + p₁ g` and `t₀ + t₁ g`, for `g^2 = ρ`. -/
theorem tower_product_of_rows (g : K) (ρ : E) (sq : g * g = algebraMap E K ρ)
    (p0 p1 t0 t1 c0 c1 : E) (lo : c0 - (p0 * t0 + ρ * (p1 * t1)) = 0)
    (hi : c1 - (p0 * t1 + p1 * t0) = 0) :
    algebraMap E K c0 + algebraMap E K c1 * g =
      (algebraMap E K p0 + algebraMap E K p1 * g) *
        (algebraMap E K t0 + algebraMap E K t1 * g) := by
  rw [sub_eq_zero.mp lo, sub_eq_zero.mp hi]
  simp only [map_add, map_mul]
  linear_combination (-(algebraMap E K p1 * algebraMap E K t1)) * sq

/-- **Soundness of the two sum rows.** -/
theorem tower_sum_of_rows (g : K) (a0 a1 b0 b1 p0 p1 : E) (lo : a0 + b0 - p0 = 0)
    (hi : a1 + b1 - p1 = 0) :
    (algebraMap E K a0 + algebraMap E K a1 * g) + (algebraMap E K b0 + algebraMap E K b1 * g) -
      (algebraMap E K p0 + algebraMap E K p1 * g) = 0 := by
  have first : p0 = a0 + b0 := by linear_combination -lo
  have second : p1 = a1 + b1 := by linear_combination -hi
  rw [first, second]
  simp only [map_add]
  ring

namespace Extension

variable {k : ℕ} (B : DirectBatch E k 4) (ρ : E) (leaves : ℕ) (root : ℕ → E)

/-- Value `e` of the first tie member: the parent on `0` and `1`, the point's coordinate on `2`
and `3`. -/
abbrev tieA (e : Fin 4) : Fin (B.members + (2 + leaves)) × Option (Fin 4) :=
  (Fin.natAdd B.members (Fin.castAdd leaves (0 : Fin 2)), some e)

/-- Value `e` of the second tie member: the odd child on `0` and `1`, the even child on `2`
and `3`. -/
abbrev tieB (e : Fin 4) : Fin (B.members + (2 + leaves)) × Option (Fin 4) :=
  (Fin.natAdd B.members (Fin.castAdd leaves (1 : Fin 2)), some e)

/-- **The extension by two tie members and `leaves` members with no rows.** The first tie
member's known part is `root` on its value `0`. The batch's own rows are kept. -/
noncomputable def ties : Extension B (2 + leaves) where
  known := Fin.append
    ![fun o i => if o = some 0 then root i else 0, fun _ _ => 0] fun _ _ _ => 0
  lane := Fin.append
    ![towerTieLo ρ (tieA B leaves 0) (tieA B leaves 1) (tieA B leaves 2) (tieA B leaves 3)
        (tieB B leaves 0),
      tieSum (tieB B leaves 2) (tieB B leaves 0) (tieA B leaves 0)] fun _ => 0
  rows := Fin.append
    ![towerTieHi (tieA B leaves 0) (tieA B leaves 1) (tieA B leaves 2) (tieA B leaves 3)
        (tieB B leaves 1),
      tieSum (tieB B leaves 3) (tieB B leaves 1) (tieA B leaves 1)] fun _ => 0
  ccs j := rename (fun p => (Fin.castAdd (2 + leaves) p.1, p.2)) (B.ccs j)
  agree j v _ := by
    rw [eval_rename]
    rfl

/-- **Every row of the extension has degree at most `d`**, from 2 on, where the batch's rows
have. -/
theorem ties_degree {d : ℕ} (two : 2 ≤ d) (ccs : ∀ j, (B.ccs j).totalDegree ≤ d) :
    (∀ j, ((ties B ρ leaves root).ccs j).totalDegree ≤ d) ∧
      (∀ t, ((ties B ρ leaves root).lane t).totalDegree ≤ d) ∧
      ∀ t, ((ties B ρ leaves root).rows t).totalDegree ≤ d := by
  refine ⟨fun j => (totalDegree_rename_le _ _).trans (ccs j), fun t => ?_, fun t => ?_⟩
  · induction t using Fin.addCases with
    | left t =>
      change (Fin.append _ _ (Fin.castAdd leaves t) : MvPolynomial _ E).totalDegree ≤ d
      rw [Fin.append_left]
      fin_cases t
      · exact (towerTieLo_degree ρ _ _ _ _ _).trans two
      · exact (tieSum_degree _ _ _).trans two
    | right t =>
      change (Fin.append _ _ (Fin.natAdd 2 t) : MvPolynomial _ E).totalDegree ≤ d
      rw [Fin.append_right, totalDegree_zero]
      exact Nat.zero_le d
  · induction t using Fin.addCases with
    | left t =>
      change (Fin.append _ _ (Fin.castAdd leaves t) : MvPolynomial _ E).totalDegree ≤ d
      rw [Fin.append_left]
      fin_cases t
      · exact (towerTieHi_degree _ _ _ _ _).trans two
      · exact (tieSum_degree _ _ _).trans two
    | right t =>
      change (Fin.append _ _ (Fin.natAdd 2 t) : MvPolynomial _ E).totalDegree ≤ d
      rw [Fin.append_right, totalDegree_zero]
      exact Nat.zero_le d

theorem ties_lane_product : (ties B ρ leaves root).lane (Fin.castAdd leaves 0) =
    towerTieLo ρ (tieA B leaves 0) (tieA B leaves 1) (tieA B leaves 2) (tieA B leaves 3)
      (tieB B leaves 0) :=
  Fin.append_left (n := leaves) ![towerTieLo ρ (tieA B leaves 0) (tieA B leaves 1)
    (tieA B leaves 2) (tieA B leaves 3) (tieB B leaves 0),
      tieSum (tieB B leaves 2) (tieB B leaves 0) (tieA B leaves 0)] (fun _ => 0) 0

theorem ties_rows_product : (ties B ρ leaves root).rows (Fin.castAdd leaves 0) =
    towerTieHi (tieA B leaves 0) (tieA B leaves 1) (tieA B leaves 2) (tieA B leaves 3)
      (tieB B leaves 1) :=
  Fin.append_left (n := leaves) ![towerTieHi (tieA B leaves 0) (tieA B leaves 1)
    (tieA B leaves 2) (tieA B leaves 3) (tieB B leaves 1),
      tieSum (tieB B leaves 3) (tieB B leaves 1) (tieA B leaves 1)] (fun _ => 0) 0

theorem ties_lane_sum : (ties B ρ leaves root).lane (Fin.castAdd leaves 1) =
    tieSum (tieB B leaves 2) (tieB B leaves 0) (tieA B leaves 0) :=
  Fin.append_left (n := leaves) ![towerTieLo ρ (tieA B leaves 0) (tieA B leaves 1)
    (tieA B leaves 2) (tieA B leaves 3) (tieB B leaves 0),
      tieSum (tieB B leaves 2) (tieB B leaves 0) (tieA B leaves 0)] (fun _ => 0) 1

theorem ties_rows_sum : (ties B ρ leaves root).rows (Fin.castAdd leaves 1) =
    tieSum (tieB B leaves 3) (tieB B leaves 1) (tieA B leaves 1) :=
  Fin.append_left (n := leaves) ![towerTieHi (tieA B leaves 0) (tieA B leaves 1)
    (tieA B leaves 2) (tieA B leaves 3) (tieB B leaves 1),
      tieSum (tieB B leaves 3) (tieB B leaves 1) (tieA B leaves 1)] (fun _ => 0) 1

theorem ties_known_root (o : Option (Fin 4)) (i : ℕ) :
    (ties B ρ leaves root).known (Fin.castAdd leaves 0) o i =
      if o = some 0 then root i else 0 := by
  change Fin.append (n := leaves) ![fun o i => if o = some 0 then root i else 0, fun _ _ => 0]
    (fun _ _ _ => 0) (Fin.castAdd leaves 0) o i = _
  rw [Fin.append_left]
  rfl

theorem ties_known_children (o : Option (Fin 4)) (i : ℕ) :
    (ties B ρ leaves root).known (Fin.castAdd leaves 1) o i = 0 := by
  change Fin.append (n := leaves) ![fun o i => if o = some 0 then root i else 0, fun _ _ => 0]
    (fun _ _ _ => 0) (Fin.castAdd leaves 1) o i = _
  rw [Fin.append_left]
  rfl

theorem ties_known_leaves (t : Fin leaves) (o : Option (Fin 4)) (i : ℕ) :
    (ties B ρ leaves root).known (Fin.natAdd 2 t) o i = 0 := by
  change Fin.append (n := leaves) ![fun o i => if o = some 0 then root i else 0, fun _ _ => 0]
    (fun _ _ _ => 0) (Fin.natAdd 2 t) o i = _
  rw [Fin.append_right]

variable (d w : ℕ) (W : ℕ → E) (A : Fin k → Fin 4 → ℕ → ℕ → E)
  (Y : Fin (2 + leaves) → Fin 4 → ℕ → ℕ → E)

/-- **A value of a tie member** on the table: its known part and the table against its
weights. -/
theorem ties_column (t : Fin 2) (e : Fin 4) (i : ℕ) :
    ((ties B ρ leaves root).extended d).columns w W ((ties B ρ leaves root).weights A Y)
        (Fin.natAdd B.members (Fin.castAdd leaves t), some e) i =
      (ties B ρ leaves root).known (Fin.castAdd leaves t) (some e) i +
        cubeSum w fun x => W x * Y (Fin.castAdd leaves t) e i x :=
  (ties B ρ leaves root).columns_new d w W A Y (Fin.castAdd leaves t) (some e) i

/-- **Where the first tie member's residuals vanish at a row, the odd child is the parent times
the point's coordinate**, as values of `K = E[g]` with `g² = ρ`. -/
theorem ties_product (g : K) (sq : g * g = algebraMap E K ρ) (i : ℕ)
    (lane : ((ties B ρ leaves root).extended d).residual
      (((ties B ρ leaves root).extended d).lane
        (Fin.natAdd B.members (Fin.castAdd leaves (0 : Fin 2))))
      (((ties B ρ leaves root).extended d).columns w W ((ties B ρ leaves root).weights A Y))
      i = 0)
    (rows : ((ties B ρ leaves root).extended d).residual
      (((ties B ρ leaves root).extended d).ccs
        (Fin.natAdd B.members (Fin.castAdd leaves (0 : Fin 2))))
      (((ties B ρ leaves root).extended d).columns w W ((ties B ρ leaves root).weights A Y))
      i = 0)
    (col : Fin (B.members + (2 + leaves)) × Option (Fin 4) → E)
    (column : ∀ s, col s =
      ((ties B ρ leaves root).extended d).columns w W ((ties B ρ leaves root).weights A Y) s i) :
    algebraMap E K (col (tieB B leaves 0)) + algebraMap E K (col (tieB B leaves 1)) * g =
      (algebraMap E K (col (tieA B leaves 0)) + algebraMap E K (col (tieA B leaves 1)) * g) *
        (algebraMap E K (col (tieA B leaves 2)) + algebraMap E K (col (tieA B leaves 3)) * g) := by
  have same : col = fun s =>
      ((ties B ρ leaves root).extended d).columns w W ((ties B ρ leaves root).weights A Y) s i :=
    funext column
  refine tower_product_of_rows g ρ sq _ _ _ _ _ _ ?_ ?_
  · rw [← eval_towerTieLo, same]
    refine Eq.trans (congrArg (eval _) ?_) lane
    exact (((ties B ρ leaves root).lane_new d (Fin.castAdd leaves 0)).trans
      (ties_lane_product B ρ leaves root)).symm
  · rw [← eval_towerTieHi, same]
    refine Eq.trans (congrArg (eval _) ?_) rows
    exact (((ties B ρ leaves root).ccs_new d (Fin.castAdd leaves 0)).trans
      (ties_rows_product B ρ leaves root)).symm

/-- **Where the second tie member's residuals vanish at a row, the two children sum to the
parent**, as values of `K`. -/
theorem ties_sum (g : K) (i : ℕ)
    (lane : ((ties B ρ leaves root).extended d).residual
      (((ties B ρ leaves root).extended d).lane
        (Fin.natAdd B.members (Fin.castAdd leaves (1 : Fin 2))))
      (((ties B ρ leaves root).extended d).columns w W ((ties B ρ leaves root).weights A Y))
      i = 0)
    (rows : ((ties B ρ leaves root).extended d).residual
      (((ties B ρ leaves root).extended d).ccs
        (Fin.natAdd B.members (Fin.castAdd leaves (1 : Fin 2))))
      (((ties B ρ leaves root).extended d).columns w W ((ties B ρ leaves root).weights A Y))
      i = 0)
    (col : Fin (B.members + (2 + leaves)) × Option (Fin 4) → E)
    (column : ∀ s, col s =
      ((ties B ρ leaves root).extended d).columns w W ((ties B ρ leaves root).weights A Y) s i) :
    (algebraMap E K (col (tieB B leaves 2)) + algebraMap E K (col (tieB B leaves 3)) * g) +
        (algebraMap E K (col (tieB B leaves 0)) + algebraMap E K (col (tieB B leaves 1)) * g) -
      (algebraMap E K (col (tieA B leaves 0)) + algebraMap E K (col (tieA B leaves 1)) * g) =
        0 := by
  have same : col = fun s =>
      ((ties B ρ leaves root).extended d).columns w W ((ties B ρ leaves root).weights A Y) s i :=
    funext column
  refine tower_sum_of_rows g _ _ _ _ _ _ ?_ ?_
  · rw [← eval_tieSum, same]
    refine Eq.trans (congrArg (eval _) ?_) lane
    exact (((ties B ρ leaves root).lane_new d (Fin.castAdd leaves 1)).trans
      (ties_lane_sum B ρ leaves root)).symm
  · rw [← eval_tieSum, same]
    refine Eq.trans (congrArg (eval _) ?_) rows
    exact (((ties B ρ leaves root).ccs_new d (Fin.castAdd leaves 1)).trans
      (ties_rows_sum B ρ leaves root)).symm

end Extension

end ProtogaLattice.Exec.IVC.DirectFresh

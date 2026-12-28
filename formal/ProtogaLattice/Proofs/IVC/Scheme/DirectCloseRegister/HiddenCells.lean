import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.TieHonest
import ProtogaLattice.Proofs.Compression.Fresh.Direct.CubedAccRegister
import ProtogaLattice.Proofs.Compression.Fresh.Direct.RegisterCubeCells
import Mathlib.Data.Nat.Nth

/-!
# The cells of the cubes of a register with a first table

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 12. The honest
table of a register of degree 4 with a first table holds, past the cells that its batch reads,
one cell for each cube of a value of `ℤ_q` (`Register.cubeCell`) and four cells for each cube
of a value of `F_{q^4}`: the cube of the form of the seventh power's matrix on an
accumulator's `(x, w)`, at each row that has a seventh power.

* `formWeight_off`, `formWeight_idle`, `cellWeight_off`, `cellK_congr`, `cubeSum_congr_free`:
  a form's weights are zero off its cells and for zero coefficients, and a sum against weights
  reads the cells where the weights are not zero.
* `towerCell`, `towerCube`, `towerTable`: **the cells of a kind's cubes over `F_{q^4}`**, the
  weights that read them, and the table with the cubes written.
* `towerTable_cell`, `towerCell_range`, `towerCube_off`, `towerCube_rows`: **the written
  cubes satisfy the two rows of a tower member** at every row.
* `AccRegister.cube_column`, `AccRegister.weights_free`: value `3` of a member of the batch
  with a first table is that of the batch without, and the batch's weights are zero on a cell
  that no slot reads, past the lane's columns and off the linear claims' cells.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset MvPolynomial ProtogaLattice.Exec ProtogaLattice.Exec.Circuit
  ProtogaLattice.Compression.Lib ProtogaLattice.Protocols.TwoSlot

section Forms

variable {q r : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] {J : Type} [Fintype J]

/-- **A form's weights are zero off its cells.** -/
theorem formWeight_off (ψ : Fq4 q r →ₗ[Fq2 q r] Fq2 q r) (addr : J → Fin 4 → ℕ)
    (coef : J → Fq4 q r) {x : ℕ} (off : ∀ j b, addr j b ≠ x) : formWeight ψ addr coef x = 0 :=
  sum_eq_zero fun j _ => sum_eq_zero fun b _ => ite_eq_right (off j b)

/-- **A form with zero coefficients has zero weights.** -/
theorem formWeight_idle (ψ : Fq4 q r →ₗ[Fq2 q r] Fq2 q r) (addr : J → Fin 4 → ℕ)
    (coef : J → Fq4 q r) (idle : ∀ j, coef j = 0) (x : ℕ) : formWeight ψ addr coef x = 0 :=
  sum_eq_zero fun j _ => sum_eq_zero fun b _ => by rw [idle j, mul_zero, map_zero, ite_self]

theorem cellWeight_off [Fact (TowerNonSquare q r)] (e : Fin 2) (addr : Fin 4 → ℕ) {x : ℕ}
    (off : ∀ b, addr b ≠ x) : cellWeight (q := q) (r := r) e addr x = 0 :=
  formWeight_off _ _ _ fun _ b => off b

omit [Fact q.Prime] [Fact (NonSquare q r)] in
theorem cellK_congr {W W' : ℕ → ZMod q} {addr : Fin 4 → ℕ} (same : ∀ b, W (addr b) = W' (addr b)) :
    cellK (r := r) W addr = cellK W' addr :=
  sum_congr rfl fun b _ => by rw [same b]

/-- **A sum against weights reads the cells where the weights are not zero.** -/
theorem cubeSum_congr_free {E : Type} [Field E] (w : ℕ) (T T' A : ℕ → E)
    (free : ∀ x, T x ≠ T' x → A x = 0) :
    cubeSum w (fun x => T x * A x) = cubeSum w (fun x => T' x * A x) :=
  congrArg (cubeSum w) (funext fun x => by
    by_cases same : T x = T' x
    · rw [same]
    · rw [free x same, mul_zero, mul_zero])

end Forms

section Tower

variable {q r : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [Fact (TowerNonSquare q r)]
  (P : ℕ → Prop) [DecidablePred P]

/-- **The four cells of the cube of row `p`**, the rows that `P` marks in order from `base`. -/
def towerCell (base p : ℕ) (b : Fin 4) : ℕ :=
  base + (4 * Nat.count P p + b.val)

/-- **The weights of coordinate `e` of the cube of row `p`**: its four cells at a marked row,
and nothing at any other. -/
noncomputable def towerCube (base : ℕ) (e : Fin 2) (p x : ℕ) : Fq2 q r :=
  if P p then cellWeight e (towerCell P base p) x else 0

/-- **The table with the cube of `D p` written** on the cells of each marked row `p < N`. -/
noncomputable def towerTable (base N : ℕ) (D : ℕ → Fq4 q r) (W : ℕ → ZMod q) : ℕ → ZMod q :=
  quadTable base (Nat.count P N) (fun n => D (Nat.nth P n) ^ 3) W

theorem towerTable_outside (base N : ℕ) (D : ℕ → Fq4 q r) (W : ℕ → ZMod q) {x : ℕ}
    (outside : x < base ∨ base + 4 * Nat.count P N ≤ x) :
    towerTable P base N D W x = W x :=
  quadTable_outside _ _ _ W outside

/-- **The cells of a marked row hold the cube.** -/
theorem towerTable_cell (base N : ℕ) (D : ℕ → Fq4 q r) (W : ℕ → ZMod q) {p : ℕ}
    (marked : P p) (small : p < N) :
    cellK (towerTable P base N D W) (towerCell P base p) = D p ^ 3 := by
  have written := quadTable_cellK base (Nat.count P N) (fun n => D (Nat.nth P n) ^ 3) W
    (Nat.count_strict_mono marked small)
  simp only [Nat.nth_count marked] at written
  exact written

theorem towerCell_range (base : ℕ) {N p : ℕ} (marked : P p) (small : p < N) (b : Fin 4) :
    base ≤ towerCell P base p b ∧ towerCell P base p b < base + 4 * Nat.count P N := by
  have rank := Nat.count_strict_mono marked small
  have coordinate := b.isLt
  unfold towerCell
  omega

/-- **The cubes' weights are zero off the cubes' cells.** -/
theorem towerCube_off (base : ℕ) (e : Fin 2) {N p x : ℕ} (small : p < N)
    (outside : x < base ∨ base + 4 * Nat.count P N ≤ x) :
    towerCube (q := q) (r := r) P base e p x = 0 := by
  unfold towerCube
  split_ifs with marked
  · refine cellWeight_off e _ fun b same => ?_
    have range := towerCell_range P base marked small b
    omega
  · rfl

/-- **The two rows of a tower member hold at a row.** Take a table whose cells of a marked row
`p` hold the cube of `D p`, and two values `d₀`, `d₁` of `F_{q^2}` with `d₀ + d₁ g = D p`,
both zero at a row that is not marked. Then the table against the cubes' weights is the cube
of `d₀ + d₁ g` in each coordinate. -/
theorem towerCube_rows (base N w : ℕ) (W : ℕ → ZMod q) (D : ℕ → Fq4 q r) {p : ℕ}
    (small : p < N) (inside : base + 4 * Nat.count P N ≤ 2 ^ w)
    (cells : P p → cellK W (towerCell P base p) = D p ^ 3) (d0 d1 : Fq2 q r)
    (value : algebraMap (Fq2 q r) (Fq4 q r) d0 + algebraMap (Fq2 q r) (Fq4 q r) d1 * Fq4.gen =
      D p)
    (idle : ¬P p → d0 = 0 ∧ d1 = 0) :
    cubeSum w (fun x => algebraMap (ZMod q) (Fq2 q r) (W x) * towerCube P base 0 p x) -
        (d0 ^ 3 + 3 * Fq2.root * (d0 * d1 ^ 2)) = 0 ∧
      cubeSum w (fun x => algebraMap (ZMod q) (Fq2 q r) (W x) * towerCube P base 1 p x) -
        (3 * (d0 ^ 2 * d1) + Fq2.root * d1 ^ 3) = 0 := by
  by_cases marked : P p
  · have square : (Fq4.towerBasis (q := q) (r := r)) 1 * (Fq4.towerBasis (q := q) (r := r)) 1 =
        algebraMap (Fq2 q r) (Fq4 q r) Fq2.root := by
      rw [Fq4.towerBasis_one]
      exact Fq4.gen_mul_gen
    have rows := tower_rows_of_cube (Fq4.towerBasis (q := q) (r := r)) Fq4.towerBasis_zero
      Fq2.root square d0 d1
    rw [Fq4.towerBasis_one, value] at rows
    have read : ∀ e : Fin 2,
        cubeSum w (fun x => algebraMap (ZMod q) (Fq2 q r) (W x) * towerCube P base e p x) =
          (Fq4.towerBasis (q := q) (r := r)).repr (D p ^ 3) e := fun e => by
      unfold towerCube
      simp only [ite_eq_left marked]
      rw [cubeSum_cellWeight e _ w W fun b =>
        Nat.lt_of_lt_of_le (towerCell_range P base marked small b).2 inside, cells marked,
        Module.Basis.coord_apply]
    rw [read 0, read 1]
    exact rows
  · obtain ⟨rfl, rfl⟩ := idle marked
    unfold towerCube
    simp only [ite_eq_right marked, mul_zero, cubeSum_zero]
    constructor <;> ring

end Tower

namespace AccRegister

variable {q : ℕ} [NeZero q] {E : Type} [Field E] [Algebra (ZMod q) E] {n M : ℕ}
  (C : CircuitKind → FqCCS q (2 ^ n) M 4) (count : CircuitKind → ℕ)
  (read : CircuitKind → ℕ → Fin M → Option ℕ) (L : RowLane q) (Z : Fin 4 → ℕ → ℕ → E)
  [Fact q.Prime] (index : ℕ) (clear : Prop) [Decidable clear]

/-- **Value `3` of a member of the batch with a first table is that of the batch without.** -/
theorem cube_column (t : Fin 3) (w : ℕ) (T : ℕ → E) (i : ℕ) :
    (batch (E := E) C count read L index clear).columns w T (weights C count read L Z)
        ((Fin.castLE (by norm_num) t : Fin 4), some 3) i =
      (Register.batch (E := E) C count read L index clear).columns w T
        (Register.weights C count read L) (t, some 3) i := by
  unfold DirectBatch.columns
  fin_cases t
  · exact rfl
  · exact rfl
  · exact rfl

omit [Fact q.Prime] in
/-- **The batch's weights are zero on a cell that no slot reads**, that is past the columns
that the lane of rows depends on, and that the linear claims' weights do not read. -/
theorem weights_free {m x : ℕ} (addr : ∀ c, L.addr c = c)
    (depends : ∀ r ∈ L.rows, r.DependsBelow m) (past : m ≤ x)
    (unread : ∀ kind, ∀ t < count kind, ∀ c, read kind t c ≠ some x)
    (linear : ∀ e i, Z e i x = 0) (j : Fin 8) (e : Fin 4) (i : ℕ) :
    weights (E := E) C count read L Z j e i x = 0 := by
  fin_cases j
  · exact SharedLane.weights_unread (C .light) (count .light) (read .light) e i (unread .light)
  · exact SharedLane.weights_unread (C .refresh) (count .refresh) (read .refresh) e i
      (unread .refresh)
  · exact L.weights_past addr depends e i past
  · exact linear e i
  all_goals rfl

end AccRegister

end ProtogaLattice.Exec.IVC.DirectFresh

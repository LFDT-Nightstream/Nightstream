import ProtogaLattice.Proofs.Compression.Fresh.Direct.CubeRows

/-!
# Cube cells: a table that holds the cubes of a table that clears a batch

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 2. The
extension of a batch by cube members (`Extension.ofCubes`) is complete for a table that holds
the cubes. Here the cube lanes read one cell of the table a row, or none at a row where the
source value is zero, and a table that clears the batch is changed on those cells alone into a
table that clears the extended batch.

* `cellWeights`: the weights of cube lanes that read the cell `cell t i` at row `i`.
* `cubeSum_cell`, `cubeSum_no_cell`: the table against those weights is the cell, or zero.
* `Extension.ofCubes_table`: **completeness with cube cells.** For cells inside the table,
  distinct, and that the batch's weights do not read, a table that clears the batch agrees
  outside the cells with a table that clears the extended batch.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset MvPolynomial ProtogaLattice.Compression.Lib

variable {E : Type} [Field E] {k eqs : ℕ}

/-- **The weights of cube lanes that read one cell a row**: value `y` of cube `t` at row `i`
reads the cell `cell t i`, and nothing where there is none. -/
def cellWeights {extra : ℕ} (cell : Fin extra → ℕ → Option ℕ) (y : Fin eqs) :
    Fin extra → Fin eqs → ℕ → ℕ → E :=
  fun t e i z => if e = y ∧ cell t i = some z then 1 else 0

theorem cubeSum_cell (w : ℕ) (W : ℕ → E) {c : ℕ} (inside : c < 2 ^ w) :
    (cubeSum w fun z => W z * if some c = some z then (1 : E) else 0) = W c := by
  rw [cubeSum_eq_sum_range]
  simp [inside]

theorem cubeSum_no_cell (w : ℕ) (W : ℕ → E) :
    (cubeSum w fun z => W z * if (none : Option ℕ) = some z then (1 : E) else 0) = 0 := by
  simp [cubeSum_zero]

/-- **Completeness with cube cells.** Take cells that are inside the table, that no two rows
or cubes share, and that the batch's weights do not read, and suppose the source value is zero
at each row with no cell. Then a table `W` that clears the batch agrees outside the cells with
a table that clears the batch extended by the cube members, with the weights `cellWeights`. -/
theorem Extension.ofCubes_table (B : DirectBatch E k eqs) {extra : ℕ}
    (src : Fin extra → Fin B.members) (y x : Fin eqs)
    (ccs : Fin B.members → MvPolynomial (Fin (B.members + extra) × Option (Fin eqs)) E)
    (agree : ∀ (j : Fin B.members) (v : Fin (B.members + extra) × Option (Fin eqs) → E),
      (∀ t, v (Fin.natAdd B.members t, some y) = v (Fin.castAdd extra (src t), some x) ^ 3) →
      eval v (ccs j) = eval (fun p => v (Fin.castAdd extra p.1, p.2)) (B.ccs j))
    (d w : ℕ) (W : ℕ → E) (A : Fin k → Fin eqs → ℕ → ℕ → E)
    (cell : Fin extra → ℕ → Option ℕ)
    (inside : ∀ t i c, cell t i = some c → c < 2 ^ w)
    (apart : ∀ t i t' i' c, cell t i = some c → cell t' i' = some c → t = t' ∧ i = i')
    (free : ∀ j e i' t i c, cell t i = some c → A j e i' c = 0)
    (empty : ∀ t i, i < 2 ^ B.n → cell t i = none → B.columns w W A (src t, some x) i = 0)
    (cleared : ∀ j, (∀ i < 2 ^ B.n, B.residual (B.lane j) (B.columns w W A) i = 0) ∧
      ∀ i < 2 ^ B.n, B.residual (B.ccs j) (B.columns w W A) i = 0) :
    ∃ W' : ℕ → E, (∀ z, (∀ t i, cell t i ≠ some z) → W' z = W z) ∧
      ∀ j, (∀ i < 2 ^ ((Extension.ofCubes B src y x ccs agree).extended d).n,
          ((Extension.ofCubes B src y x ccs agree).extended d).residual
            (((Extension.ofCubes B src y x ccs agree).extended d).lane j)
            (((Extension.ofCubes B src y x ccs agree).extended d).columns w W'
              ((Extension.ofCubes B src y x ccs agree).weights A (cellWeights cell y))) i = 0) ∧
        ∀ i < 2 ^ ((Extension.ofCubes B src y x ccs agree).extended d).n,
          ((Extension.ofCubes B src y x ccs agree).extended d).residual
            (((Extension.ofCubes B src y x ccs agree).extended d).ccs j)
            (((Extension.ofCubes B src y x ccs agree).extended d).columns w W'
              ((Extension.ofCubes B src y x ccs agree).weights A (cellWeights cell y))) i = 0 := by
  classical
  let W' : ℕ → E := fun z =>
    if h : ∃ p : Fin extra × ℕ, cell p.1 p.2 = some z then
      B.columns w W A (src h.choose.1, some x) h.choose.2 ^ 3
    else W z
  have same : B.columns w W' A = B.columns w W A := by
    funext p i
    obtain ⟨j, o⟩ := p
    cases o with
    | none => rfl
    | some e =>
      refine congrArg (B.known (j, some e) i + ·) (congrArg (cubeSum w) (funext fun z => ?_))
      by_cases h : ∃ p : Fin extra × ℕ, cell p.1 p.2 = some z
      · obtain ⟨p, hp⟩ := h
        rw [free (B.run j) e i p.1 p.2 z hp, mul_zero, mul_zero]
      · exact congrArg (· * A (B.run j) e i z) (dite_eq_right h)
  have cubes : ∀ t i, i < 2 ^ B.n →
      (cubeSum w fun z => W' z * cellWeights cell y t y i z) =
        B.columns w W' A (src t, some x) i ^ 3 := by
    intro t i row
    rw [same]
    rcases hc : cell t i with _ | c
    · rw [empty t i row hc, zero_pow (by norm_num)]
      simp only [cellWeights, hc, true_and]
      exact cubeSum_no_cell w W'
    · have chosen : ∃ p : Fin extra × ℕ, cell p.1 p.2 = some c := ⟨(t, i), hc⟩
      have value : W' c = B.columns w W A (src t, some x) i ^ 3 := by
        obtain ⟨first, second⟩ := apart _ _ t i c chosen.choose_spec hc
        change (if h : ∃ p : Fin extra × ℕ, cell p.1 p.2 = some c then
          B.columns w W A (src h.choose.1, some x) h.choose.2 ^ 3 else W c) = _
        rw [dite_eq_left chosen, first, second]
      simp only [cellWeights, hc, true_and]
      rw [cubeSum_cell w W' (inside t i c hc), value]
  refine ⟨W', fun z outside => dite_eq_right fun h => outside h.choose.1 h.choose.2 h.choose_spec, ?_⟩
  exact (Extension.ofCubes B src y x ccs agree).extended_of_cleared d w W' A (cellWeights cell y)
    (fun j => by rw [same]; exact cleared j)
    fun t i row => Extension.ofCubes_held B src y x ccs agree d w W' A _ t i (cubes t i row)

end ProtogaLattice.Exec.IVC.DirectFresh

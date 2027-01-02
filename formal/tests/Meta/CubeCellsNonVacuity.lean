import ProtogaLattice.Proofs.Compression.Fresh.Direct.CubeCells
import tests.Meta.AxiomAudit

/-!
# Non-vacuity of the cube members' completeness

`Extension.ofCubes_table` (`Proofs.Compression.Fresh.Direct.CubeCells`) changes a table that
clears a batch into a table that clears the batch with cube members, for cells that are inside
the table, distinct, and unread by the batch. It says nothing if those hypotheses cannot hold
together, or if every table clears the batch.

The instance is a batch over `ℚ` of one row and one member, whose row is `x^7 − 128` on the
cell `0` of a table of two cells. The table with `2` in the cell `0` clears it and the zero
table does not. The cube member reads the cell `1`, and the row with the cube is
`y · y · x − 128`.

* `toy_cleared`, `toy_zero_fails`: the table clears the batch, and the zero table does not.
* `toy_cube_table`: **a table with `2` in the cell `0` clears the batch with the cube
  member**, from `Extension.ofCubes_table`.
-/

namespace ProtogaLattice.Tests.CubeCellsNonVacuity

open MvPolynomial ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Compression.Lib

/-- The batch of one row and one member with the row `x^7 − 128`. -/
noncomputable def toy : DirectBatch ℚ 1 1 where
  n := 0
  d := 8
  members := 1
  run := id
  known _ _ := 0
  lane _ := 0
  ccs _ := X ((0 : Fin 1), some (0 : Fin 1)) ^ 7 - C 128

/-- The member's value is the cell `0`. -/
def toyWeights : Fin 1 → Fin 1 → ℕ → ℕ → ℚ := fun _ _ _ z => if z = 0 then 1 else 0

/-- The table with `2` in the cell `0`. -/
def toyTable : ℕ → ℚ := fun z => if z = 0 then 2 else 0

/-- The cube of row `0` is the cell `1`. -/
def toyCell : Fin 1 → ℕ → Option ℕ := fun _ i => if i = 0 then some 1 else none

/-- The row with the cube: `y · y · x − 128`. -/
noncomputable def toyRows :
    Fin toy.members → MvPolynomial (Fin (toy.members + 1) × Option (Fin 1)) ℚ :=
  fun _ => X (Fin.natAdd 1 (0 : Fin 1), some 0) ^ 2 * X (Fin.castAdd 1 (0 : Fin 1), some 0) -
    C 128

theorem cubedRow_eval (v : Fin (1 + 1) × Option (Fin 1) → ℚ)
    (cube : v (Fin.natAdd 1 (0 : Fin 1), some 0) = v (Fin.castAdd 1 (0 : Fin 1), some 0) ^ 3) :
    eval v (X (Fin.natAdd 1 (0 : Fin 1), some 0) ^ 2 * X (Fin.castAdd 1 (0 : Fin 1), some 0) -
        C 128 : MvPolynomial (Fin (1 + 1) × Option (Fin 1)) ℚ) =
      eval (fun p : Fin 1 × Option (Fin 1) => v (Fin.castAdd 1 p.1, p.2))
        (X ((0 : Fin 1), some (0 : Fin 1)) ^ 7 - C 128) := by
  simp only [map_sub, map_mul, map_pow, eval_X, eval_C, cube]
  ring

theorem row_eval (c : Fin 1 × Option (Fin 1) → ℚ) :
    eval c (X ((0 : Fin 1), some (0 : Fin 1)) ^ 7 - C 128) = c (0, some 0) ^ 7 - 128 := by
  simp only [map_sub, map_pow, eval_X, eval_C]

theorem toyRows_agree (j : Fin toy.members)
    (v : Fin (toy.members + 1) × Option (Fin 1) → ℚ)
    (held : ∀ t : Fin 1, v (Fin.natAdd toy.members t, some 0) =
      v (Fin.castAdd 1 ((fun _ => (0 : Fin 1)) t), some 0) ^ 3) :
    eval v (toyRows j) = eval (fun p => v (Fin.castAdd 1 p.1, p.2)) (toy.ccs j) :=
  cubedRow_eval v (held 0)

theorem toy_column (W : ℕ → ℚ) (i : ℕ) :
    toy.columns 1 W toyWeights ((0 : Fin 1), some (0 : Fin 1)) i = W 0 := by
  change 0 + cubeSum 1 (fun z => W z * toyWeights 0 0 i z) = W 0
  simp [cubeSum, toyWeights]

/-- **The table clears the batch.** -/
theorem toy_cleared (j : Fin toy.members) :
    (∀ i < 2 ^ toy.n, toy.residual (toy.lane j) (toy.columns 1 toyTable toyWeights) i = 0) ∧
      ∀ i < 2 ^ toy.n, toy.residual (toy.ccs j) (toy.columns 1 toyTable toyWeights) i = 0 := by
  refine ⟨fun i _ => ?_, fun i _ => ?_⟩
  · change eval _ (0 : MvPolynomial (Fin 1 × Option (Fin 1)) ℚ) = 0
    exact map_zero _
  · refine (row_eval fun s => toy.columns 1 toyTable toyWeights s i).trans ?_
    exact (congrArg (fun c : ℚ => c ^ 7 - 128) (toy_column toyTable i)).trans
      (by norm_num [toyTable])

/-- **The zero table does not clear the batch.** -/
theorem toy_zero_fails :
    ¬ ∀ i < 2 ^ toy.n,
      toy.residual (toy.ccs (0 : Fin 1)) (toy.columns 1 (fun _ => 0) toyWeights) i = 0 := by
  intro all
  have row := all 0 (by change 0 < 2 ^ 0; norm_num)
  have value := (row_eval fun s => toy.columns 1 (fun _ => 0) toyWeights s 0).symm.trans row
  have absurd := (congrArg (fun c : ℚ => c ^ 7 - 128)
    (toy_column (fun _ => 0) 0)).symm.trans value
  norm_num at absurd

/-- **A table with `2` in the cell `0` clears the batch with the cube member**, at any degree
`d` of the extended batch. -/
theorem toy_cube_table (d : ℕ) :
    ∃ W' : ℕ → ℚ, W' 0 = 2 ∧
      ∀ j, (∀ i < 2 ^ ((Extension.ofCubes toy (fun _ => (0 : Fin 1)) 0 0 toyRows
            toyRows_agree).extended d).n,
          ((Extension.ofCubes toy (fun _ => (0 : Fin 1)) 0 0 toyRows toyRows_agree).extended
              d).residual
            (((Extension.ofCubes toy (fun _ => (0 : Fin 1)) 0 0 toyRows toyRows_agree).extended
              d).lane j)
            (((Extension.ofCubes toy (fun _ => (0 : Fin 1)) 0 0 toyRows toyRows_agree).extended
              d).columns 1 W'
              ((Extension.ofCubes toy (fun _ => (0 : Fin 1)) 0 0 toyRows toyRows_agree).weights
                toyWeights (cellWeights toyCell 0))) i = 0) ∧
        ∀ i < 2 ^ ((Extension.ofCubes toy (fun _ => (0 : Fin 1)) 0 0 toyRows
            toyRows_agree).extended d).n,
          ((Extension.ofCubes toy (fun _ => (0 : Fin 1)) 0 0 toyRows toyRows_agree).extended
              d).residual
            (((Extension.ofCubes toy (fun _ => (0 : Fin 1)) 0 0 toyRows toyRows_agree).extended
              d).ccs j)
            (((Extension.ofCubes toy (fun _ => (0 : Fin 1)) 0 0 toyRows toyRows_agree).extended
              d).columns 1 W'
              ((Extension.ofCubes toy (fun _ => (0 : Fin 1)) 0 0 toyRows toyRows_agree).weights
                toyWeights (cellWeights toyCell 0))) i = 0 := by
  obtain ⟨W', outside, cleared⟩ := Extension.ofCubes_table toy (fun _ => (0 : Fin 1)) 0 0
    toyRows toyRows_agree d 1 toyTable toyWeights toyCell
    (fun t i c h => by
      unfold toyCell at h
      split_ifs at h
      obtain rfl := Option.some.inj h
      norm_num)
    (fun t i t' i' c h h' => by
      unfold toyCell at h h'
      split_ifs at h h' with first second
      exact ⟨Subsingleton.elim _ _, first.trans second.symm⟩)
    (fun j e i' t i c h => by
      unfold toyCell at h
      split_ifs at h
      obtain rfl := Option.some.inj h
      simp [toyWeights])
    (fun t i row h => by
      have zero : i = 0 := by
        change i < 2 ^ 0 at row
        omega
      unfold toyCell at h
      rw [ite_eq_left zero] at h
      cases h)
    toy_cleared
  refine ⟨W', (outside 0 fun t i h => ?_).trans (ite_eq_left rfl), cleared⟩
  unfold toyCell at h
  split_ifs at h
  cases h

end ProtogaLattice.Tests.CubeCellsNonVacuity

#audit_axioms ProtogaLattice.Tests.CubeCellsNonVacuity.cubedRow_eval
#audit_axioms ProtogaLattice.Tests.CubeCellsNonVacuity.row_eval
#audit_axioms ProtogaLattice.Tests.CubeCellsNonVacuity.toyRows_agree
#audit_axioms ProtogaLattice.Tests.CubeCellsNonVacuity.toy_column
#audit_axioms ProtogaLattice.Tests.CubeCellsNonVacuity.toy_cleared
#audit_axioms ProtogaLattice.Tests.CubeCellsNonVacuity.toy_zero_fails
#audit_axioms ProtogaLattice.Tests.CubeCellsNonVacuity.toy_cube_table

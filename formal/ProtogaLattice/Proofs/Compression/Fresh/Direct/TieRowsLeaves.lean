import ProtogaLattice.Proofs.Compression.Fresh.Direct.TowerTieRows

/-!
# The rows of a batch extended by tie members read no lane of a member without rows

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 13.
`Extension.ties` extends a batch by two tie members and `leaves` members that have no rows and
only name tables. No row of the extended batch reads a column of those members, so their
lanes' weights can change without changing a residual.

* `Extension.ties_residual_leaves`: **the residuals of the extended batch are the same for two
  families of weights of the new lanes that agree on the two tie members.**
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh.Extension

open MvPolynomial ProtogaLattice.Compression.Lib

variable {E : Type} [Field E] {k : ℕ} (B : DirectBatch E k 4) (ρ : E) (leaves : ℕ) (root : ℕ → E)
  (d w : ℕ) (W : ℕ → E) (A : Fin k → Fin 4 → ℕ → ℕ → E)

/-- **The residuals of the extended batch do not read the weights of the members without
rows.** -/
theorem ties_residual_leaves (Y Y' : Fin (2 + leaves) → Fin 4 → ℕ → ℕ → E)
    (same : ∀ t : Fin 2, Y (Fin.castAdd leaves t) = Y' (Fin.castAdd leaves t))
    (j : Fin ((ties B ρ leaves root).extended d).members) (i : ℕ) :
    ((ties B ρ leaves root).extended d).residual (((ties B ρ leaves root).extended d).lane j)
        (((ties B ρ leaves root).extended d).columns w W ((ties B ρ leaves root).weights A Y))
        i =
      ((ties B ρ leaves root).extended d).residual (((ties B ρ leaves root).extended d).lane j)
        (((ties B ρ leaves root).extended d).columns w W ((ties B ρ leaves root).weights A Y'))
        i ∧
    ((ties B ρ leaves root).extended d).residual (((ties B ρ leaves root).extended d).ccs j)
        (((ties B ρ leaves root).extended d).columns w W ((ties B ρ leaves root).weights A Y))
        i =
      ((ties B ρ leaves root).extended d).residual (((ties B ρ leaves root).extended d).ccs j)
        (((ties B ρ leaves root).extended d).columns w W ((ties B ρ leaves root).weights A Y'))
        i := by
  let v : Fin (B.members + (2 + leaves)) × Option (Fin 4) → E := fun s =>
    ((ties B ρ leaves root).extended d).columns w W ((ties B ρ leaves root).weights A Y) s i
  let v' : Fin (B.members + (2 + leaves)) × Option (Fin 4) → E := fun s =>
    ((ties B ρ leaves root).extended d).columns w W ((ties B ρ leaves root).weights A Y') s i
  have column : ∀ (t : Fin 2) (e : Fin 4),
      v (Fin.natAdd B.members (Fin.castAdd leaves t), some e) =
        v' (Fin.natAdd B.members (Fin.castAdd leaves t), some e) := fun t e =>
    (ties_column B ρ leaves root d w W A Y t e i).trans
      ((congrArg (fun y : Fin 4 → ℕ → ℕ → E => (ties B ρ leaves root).known
          (Fin.castAdd leaves t) (some e) i + cubeSum w fun x => W x * y e i x) (same t)).trans
        (ties_column B ρ leaves root d w W A Y' t e i).symm)
  induction j using Fin.addCases with
  | left j =>
    refine ⟨?_, ?_⟩
    · rw [(ties B ρ leaves root).residual_lane_old d w W A Y j i,
        (ties B ρ leaves root).residual_lane_old d w W A Y' j i]
    · exact ((congrArg (eval v) ((ties B ρ leaves root).ccs_old d j)).trans
        ((eval_rename _ _ _).trans (congrArg (fun u => eval u (B.ccs j)) (funext fun p =>
          ((ties B ρ leaves root).columns_old d w W A Y p i).trans
            ((ties B ρ leaves root).columns_old d w W A Y' p i).symm)))).trans
        ((congrArg (eval v') ((ties B ρ leaves root).ccs_old d j)).trans
          (eval_rename _ _ _)).symm
  | right t =>
    have reduce : ∀ {p p' : MvPolynomial (Fin (B.members + (2 + leaves)) × Option (Fin 4)) E},
        (ties B ρ leaves root).lane t = p → (ties B ρ leaves root).rows t = p' →
        eval v p = eval v' p → eval v p' = eval v' p' →
        eval v (((ties B ρ leaves root).extended d).lane (Fin.natAdd B.members t)) =
            eval v' (((ties B ρ leaves root).extended d).lane (Fin.natAdd B.members t)) ∧
          eval v (((ties B ρ leaves root).extended d).ccs (Fin.natAdd B.members t)) =
            eval v' (((ties B ρ leaves root).extended d).ccs (Fin.natAdd B.members t)) := by
      rintro p p' rfl rfl lane rows
      exact ⟨(congrArg (eval v) ((ties B ρ leaves root).lane_new d t)).trans
          (lane.trans (congrArg (eval v') ((ties B ρ leaves root).lane_new d t)).symm),
        (congrArg (eval v) ((ties B ρ leaves root).ccs_new d t)).trans
          (rows.trans (congrArg (eval v') ((ties B ρ leaves root).ccs_new d t)).symm)⟩
    induction t using Fin.addCases with
    | left t =>
      fin_cases t
      · refine reduce (ties_lane_product B ρ leaves root) (ties_rows_product B ρ leaves root)
          ?_ ?_
        · rw [eval_towerTieLo, eval_towerTieLo]
          simp only [column]
        · rw [eval_towerTieHi, eval_towerTieHi]
          simp only [column]
      · refine reduce (ties_lane_sum B ρ leaves root) (ties_rows_sum B ρ leaves root) ?_ ?_
        · rw [eval_tieSum, eval_tieSum]
          simp only [column]
        · rw [eval_tieSum, eval_tieSum]
          simp only [column]
    | right t =>
      exact reduce (p := 0) (p' := 0) (Fin.append_right (m := 2) _ (fun _ => 0) t)
        (Fin.append_right (m := 2) _ (fun _ => 0) t) (by simp only [map_zero])
        (by simp only [map_zero])

end ProtogaLattice.Exec.IVC.DirectFresh.Extension
